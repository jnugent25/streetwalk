"""Cut cars and people out of a panorama the way the street-splat repos do.

SAM 3 gets one concept at a time ("person", "car", ...). The masks are
dilated so the outline does not survive, then those pixels are filled.
mask.png is 0 on the removed pixels and 255 everywhere else, which is the
convention the 3DGS trainers use to ignore a moving object.

The repo is gated, so a Hugging Face token is required to download it. Put
HF_TOKEN in .env (gitignored). SAM_MODEL selects the repo; it must be one with
a Transformers layout (`model.safetensors` + config), which is `facebook/sam3`.
Do not use `facebook/sam3.1`: it ships only a .pt file and has no Transformers
integration, so `from_pretrained` cannot load it.
"""

import os

import numpy as np
from PIL import Image, ImageFilter

CONCEPTS = ("person", "car", "truck", "bus", "motorcycle", "bicycle")
SAM_MODEL = os.environ.get("SAM_MODEL", "facebook/sam3")
_MODEL = None
_PROCESSOR = None


def dynamic_validity_mask(image: Image.Image) -> Image.Image:
    """Return 0 for detected dynamic objects and 255 for usable pixels.

    Produces a mask without changing or inpainting the source photograph.
    """
    image = image.convert("RGB")
    wrapped, pad = _wrap(image, image.width // 20)
    small, scale = _fit(wrapped, 2048)
    mask = _segment(small)
    if scale != 1:
        mask = mask.resize(wrapped.size, Image.Resampling.NEAREST)
    mask = _unwrap(mask.filter(ImageFilter.MaxFilter(9)), pad)
    return Image.eval(mask, lambda value: 0 if value else 255)


def clean(image: Image.Image) -> tuple[Image.Image, Image.Image]:
    image = image.convert("RGB")
    valid = dynamic_validity_mask(image)
    remove = Image.eval(valid, lambda value: 255 if value == 0 else 0)
    return _inpaint(image, remove), valid


def _segment(image: Image.Image) -> Image.Image:
    model, processor = _sam()
    import torch

    combined = np.zeros((image.height, image.width), dtype=bool)
    for concept in CONCEPTS:
        inputs = processor(images=image, text=concept, return_tensors="pt")
        inputs = {key: value.to(model.device) if hasattr(value, "to") else value for key, value in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        results = processor.post_process_instance_segmentation(
            outputs,
            threshold=0.5,
            mask_threshold=0.5,
            target_sizes=inputs["original_sizes"].tolist(),
        )[0]
        # post_process returns masks as a tensor, so `results.get("masks") or []`
        # raises "Boolean value of Tensor ... is ambiguous". Test for None only.
        masks = results.get("masks")
        if masks is None:
            continue
        for mask in masks:
            combined |= np.squeeze(_numpy(mask)) > 0.5
    return Image.fromarray(combined.astype(np.uint8) * 255)


def _sam():
    global _MODEL, _PROCESSOR
    if _MODEL is not None:
        return _MODEL, _PROCESSOR
    try:
        import torch
        from transformers import Sam3Model, Sam3Processor
    except ImportError as exc:
        raise RuntimeError(
            "SAM 3 is not installed. pip install -r requirements-sam.txt"
        ) from exc

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise RuntimeError(
            f"{SAM_MODEL} is gated and no token was found. Set HF_TOKEN in .env "
            "(gitignored) with read access to the repo."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _MODEL = Sam3Model.from_pretrained(SAM_MODEL, token=token).to(device)
    _MODEL.eval()
    _PROCESSOR = Sam3Processor.from_pretrained(SAM_MODEL, token=token)
    return _MODEL, _PROCESSOR


def _numpy(mask):
    if hasattr(mask, "detach"):
        mask = mask.detach().float().cpu().numpy()
    return np.asarray(mask)


def _fit(image: Image.Image, longest: int) -> tuple[Image.Image, float]:
    scale = longest / max(image.size)
    if scale >= 1:
        return image, 1
    size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    return image.resize(size, Image.Resampling.BILINEAR), scale


def _wrap(image: Image.Image, pad: int) -> tuple[Image.Image, int]:
    if pad <= 0:
        return image, 0
    canvas = Image.new("RGB", (image.width + 2 * pad, image.height))
    canvas.paste(image.crop((image.width - pad, 0, image.width, image.height)), (0, 0))
    canvas.paste(image, (pad, 0))
    canvas.paste(image.crop((0, 0, pad, image.height)), (image.width + pad, 0))
    return canvas, pad


def _unwrap(mask: Image.Image, pad: int) -> Image.Image:
    if pad <= 0:
        return mask
    return mask.crop((pad, 0, mask.width - pad, mask.height))


def _inpaint(image: Image.Image, remove: Image.Image) -> Image.Image:
    hole = np.array(remove) > 127
    if not hole.any():
        return image
    import cv2

    source = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    flag = np.where(hole, 255, 0).astype(np.uint8)
    filled = cv2.inpaint(source, flag, 5, cv2.INPAINT_TELEA)
    return Image.fromarray(cv2.cvtColor(filled, cv2.COLOR_BGR2RGB))
