import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

LLM_NAME = os.environ.get("LLM_NAME", "Qwen/Qwen3-VL-8B-Instruct")
LLM_PORT = int(os.environ.get("LLM_PORT", "8000"))


def load_captioner():
    """Import the HY-World caption helper. The checkout path differs by machine."""
    root = os.environ.get("HYWORLD_ROOT", "/content/HY-World-2.0")
    sys.path.insert(0, root + "/hyworld2/worldgen")
    try:
        from src.vlm_utils import get_traj_caption
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"cannot import src.vlm_utils; is HYWORLD_ROOT={root} a HY-World checkout?"
        ) from exc
    return get_traj_caption


def wait_until_listening() -> None:
    for _ in range(60):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{LLM_PORT}/health", timeout=2)
            return
        except Exception:
            time.sleep(2)
    raise SystemExit(f"Qwen server is not listening on port {LLM_PORT}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="/content/streetwalk/champs")
    parser.add_argument("--wait", type=float, default=120, help="seconds to wait for the server")
    args = parser.parse_args()
    if args.wait:
        wait_until_listening()
    get_traj_caption = load_captioner()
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
            text = get_traj_caption("127.0.0.1", LLM_PORT, LLM_NAME, str(path))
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
