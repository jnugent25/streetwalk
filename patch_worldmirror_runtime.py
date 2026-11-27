"""Use a CUDA-capable ONNX Runtime for WorldMirror's sky segmentation."""

import sys
from pathlib import Path


def patch(root: Path) -> None:
    path = root / "hyworld2/worldrecon/hyworldmirror/utils/inference_utils.py"
    source = path.read_text()
    old = "        session = onnxruntime.InferenceSession(path, providers=providers)"
    new = '''        session = onnxruntime.InferenceSession(path, providers=providers)
        print(f"[Sky mask] ONNX Runtime providers: {session.get_providers()}")'''
    if new in source:
        print("sky segmentation provider already patched")
    elif source.count(old) == 1:
        path.write_text(source.replace(old, new, 1))
        print("patched sky segmentation provider")
    else:
        raise SystemExit(f"{path}: expected the sky session from patch_hyworld.py")


if __name__ == "__main__":
    patch(Path(sys.argv[1]))
