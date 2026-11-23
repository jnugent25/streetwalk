"""Reapply the HY-World edits this project depends on.

A fresh clone still loads gated SAM, writes checkpoints to the wrong cache,
and keeps the sky models on the GPU when Qwen needs that memory. The edits
are skipped when they are already present.
"""

import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/content/HY-World-2.0")
WORLD = ROOT / "hyworld2" / "worldgen"


def replace_once(path: Path, old: str, new: str, label: str) -> None:
    text = path.read_text()
    if new in text:
        print(f"already {label}")
        return
    if old not in text:
        raise SystemExit(f"{path.name}: missing pattern for {label}")
    path.write_text(text.replace(old, new, 1))
    print(f"patched {label}")


def main() -> None:
    if not WORLD.is_dir():
        raise SystemExit(f"missing checkout: {WORLD}")

    retrieval = WORLD / "src" / "retrieval_wm.py"
    replace_once(
        retrieval,
        """        rank0_log(f"Initializing SAM3 Model...")
        if sam3_model is None or sam3_processor is None:
            from transformers import Sam3VideoModel, Sam3VideoProcessor
            self.sam3_model = Sam3VideoModel.from_pretrained("facebook/sam3").to(device, dtype=torch.bfloat16)
            self.sam3_processor = Sam3VideoProcessor.from_pretrained("facebook/sam3")
        else:
            self.sam3_model = sam3_model
            self.sam3_processor = sam3_processor
""",
        """        rank0_log("SAM3 skipped")
        self.sam3_model = None
        self.sam3_processor = None
""",
        "retrieval sam",
    )
    replace_once(
        retrieval,
        'if self.meta_info["scene_type"] == "outdoor":',
        'if self.meta_info["scene_type"] == "outdoor" and self.sam3_model is not None:',
        "retrieval sky guard",
    )

    video = WORLD / "video_gen.py"
    video.write_text(video.read_text().replace("from transformers import Sam3VideoModel, Sam3VideoProcessor\n", ""))
    replace_once(
        video,
        """    sam3_model = Sam3VideoModel.from_pretrained(SAM3_REPO_ID).to(device, dtype=torch.bfloat16)
    sam3_processor = Sam3VideoProcessor.from_pretrained(SAM3_REPO_ID)
""",
        """    sam3_model = None
    sam3_processor = None
""",
        "video sam",
    )

    traj = WORLD / "traj_generate.py"
    traj.write_text(traj.read_text().replace("from transformers import Sam3Processor, Sam3Model\n", ""))
    replace_once(
        traj,
        """    sam3_model = Sam3Model.from_pretrained("facebook/sam3").to(device)
    sam3_processor = Sam3Processor.from_pretrained("facebook/sam3")
""",
        """    sam3_model = None
    sam3_processor = None
""",
        "traj sam",
    )
    replace_once(
        traj,
        "            if unique_objects:",
        "            if unique_objects and sam3_model is not None:",
        "traj object guard",
    )
    replace_once(
        traj,
        'HF_CACHE_DIR = os.path.expanduser("~/.cache/huggingface/hub")',
        'HF_CACHE_DIR = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")) + "/hub"',
        "traj cache dir",
    )
    replace_once(
        traj,
        'transforms.ToPILImage()(((~sky_mask).float() * 255).to(torch.uint8)).save(f"{scene_path}/render_results/sky_mask.png")\n',
        """transforms.ToPILImage()(((~sky_mask).float() * 255).to(torch.uint8)).save(f"{scene_path}/render_results/sky_mask.png")

        # The L4 cannot hold Qwen and the sky models together.
        del zim_predictor, gd_processor, gd_model
        torch.cuda.empty_cache()
""",
        "traj free sky models",
    )
    print("HYWORLD_PATCHED")


if __name__ == "__main__":
    main()
