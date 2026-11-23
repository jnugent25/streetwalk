import json
import sys
from pathlib import Path

sys.path.insert(0, "/content/HY-World-2.0/hyworld2/worldgen")
from src.vlm_utils import get_traj_caption

paths = sorted(Path("/content/streetwalk/champs").rglob("render.mp4"))
print("clips", len(paths), flush=True)
for i, path in enumerate(paths, 1):
    out = Path(str(path).replace("/render.mp4", "/traj_caption.json"))
    if out.exists():
        print("skip", i, flush=True)
        continue
    print("caption", i, path.parent.name, flush=True)
    text = get_traj_caption("127.0.0.1", 8000, "Qwen/Qwen3-VL-8B-Instruct", str(path))
    out.write_text(json.dumps({"prompt": text}, indent=2))
    print("ok", i, text[:80].replace("\n", " "), flush=True)
print("CAPTIONS_DONE", flush=True)
