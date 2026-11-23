"""Pick a place, save its Street View 360, and expand that into a splat.

HY-Pano is skipped. The panorama is the Google one. WorldNav, WorldStereo,
and the splat trainer run only when HYWORLD_ROOT points at a checkout on a GPU.

  python3 -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt
  cp .env.example .env   # GOOGLE_API_KEY
  python server.py
"""

import json
import os
import shutil
import ssl
import sys
import threading
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

import pipeline  # noqa: E402
import scene_pack  # noqa: E402

JOBS = {}
PUBLIC = ROOT / "public"


def run_job(job: dict, query: str) -> None:
    scene = ROOT / "scenes" / job["id"]
    result = scene / "result"
    preview = PUBLIC / "jobs" / job["id"]
    try:
        job["status"] = "stitching the street view 360"
        info = scene_pack.pack(
            query,
            scene,
            zoom=int(os.environ.get("PANO_ZOOM", "2")),
            on_status=lambda text: job.update(status=text),
        )
        preview.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(scene / "panorama.png", preview / "panorama.png")
        nproc = int(os.environ.get("NPROC", "1"))
        script = pipeline.write_run_script(scene, result, nproc)
        job["pano"] = f"/jobs/{job['id']}/panorama.png"
        job["scene"] = str(scene)
        job["script"] = str(script)
        job["width"] = info["imageWidth"]
        job["height"] = info["imageHeight"]

        hyworld = os.environ.get("HYWORLD_ROOT", "")
        ready = Path(hyworld, "hyworld2/worldgen/traj_generate.py").is_file()
        if not ready:
            job["status"] = "scene ready"
            return

        job["status"] = "expanding the street on the GPU"
        spz = pipeline.run(scene, result, nproc)
        public_spz = preview / "world.spz"
        shutil.copyfile(spz, public_spz)
        job["spz"] = f"/jobs/{job['id']}/world.spz"
        job["status"] = "ready"
    except Exception as exc:
        job["status"] = "error"
        job["error"] = str(exc)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(PUBLIC), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_POST(self):
        if urlparse(self.path).path != "/api/walk":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self.send_error(400, "expected JSON")
            return
        query = str(body.get("query") or "").strip()
        if not query:
            self.send_error(400, "query required")
            return
        job_id = uuid.uuid4().hex
        job = {"id": job_id, "status": "starting", "query": query}
        JOBS[job_id] = job
        threading.Thread(target=run_job, args=(job, query), daemon=True).start()
        self._json(202, {"id": job_id})

    def do_GET(self):
        path = urlparse(self.path).path
        if path.startswith("/api/jobs/"):
            job = JOBS.get(path.removeprefix("/api/jobs/"))
            if not job:
                self.send_error(404)
                return
            self._json(200, job)
            return
        super().do_GET()

    def _json(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, fmt, *args):
        if str(args[0]).startswith("GET /api/jobs"):
            return
        super().log_message(fmt, *args)


def main():
    cert = ROOT / "certs" / "cert.pem"
    key = ROOT / "certs" / "key.pem"
    if not cert.exists() or not key.exists():
        sys.exit("missing certs/cert.pem — rerun the openssl command in the project notes")
    server = ThreadingHTTPServer(("0.0.0.0", 8081), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    print("open https://localhost:8081")
    print("on the Quest, open https://<this-mac-ip>:8081 and accept the certificate")
    server.serve_forever()


if __name__ == "__main__":
    main()
