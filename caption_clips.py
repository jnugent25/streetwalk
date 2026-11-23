import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/content/HY-World-2.0/hyworld2/worldgen")
from src.vlm_utils import get_traj_caption


def wait_until_listening() -> None:
    for _ in range(60):
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2)
            return
        except Exception:
            time.sleep(2)
    raise SystemExit("Qwen server is not listening on port 8000")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="/content/streetwalk/champs")
    args = parser.parse_args()
    wait_until_listening()
    paths = sorted(Path(args.target).rglob("render.mp4"))
    print("clips", len(paths), flush=True)
    failed = 0
    for i, path in enumerate(paths, 1):
        out = Path(str(path).replace("/render.mp4", "/traj_caption.json"))
        if out.exists():
            print("skip", i, flush=True)
            continue
        print("caption", i, path.parent.name, flush=True)
        try:
            text = get_traj_caption("127.0.0.1", 8000, "Qwen/Qwen3-VL-8B-Instruct", str(path))
        except Exception as exc:
            failed += 1
            print("fail", i, type(exc).__name__, exc, flush=True)
            continue
        out.write_text(json.dumps({"prompt": text}, indent=2))
        print("ok", i, text[:80].replace("\n", " "), flush=True)
    if failed:
        raise SystemExit(f"{failed} captions failed")
    print("CAPTIONS_DONE", flush=True)


if __name__ == "__main__":
    main()
