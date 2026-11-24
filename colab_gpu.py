"""Rent a Colab GPU for this repo and prepare it.

Only one assignment is allowed at a time, so `up` tries the preference list in
order and records which machine it got. It keeps retrying with backoff by
default, because capacity frees up unpredictably.

  python3 colab_gpu.py up                 # A100, else L4, retrying
  python3 colab_gpu.py up --prefer G4     # ask for G4 only
  python3 colab_gpu.py probe              # what the machine really is
  python3 colab_gpu.py setup              # upload and run colab_setup.sh
  python3 colab_gpu.py check              # torch/extensions match this GPU
  python3 colab_gpu.py exec "nvidia-smi"  # shell on the runtime
  python3 colab_gpu.py down               # stop and release

`setup` detects the architecture and builds for it, so the same command is
correct on Ada, Ampere or Blackwell. See COLAB.md and WORLDMIRROR.md.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE = Path("/tmp/streetwalk-colab.json")
SESSIONS = Path.home() / ".config" / "colab-cli" / "sessions.json"

# Which machine to try first, and what to settle for. A100-40 is the default
# because everything here fits in 40 GB and Ampere has the most settled
# flash-attn and CuPy support. G4 has more memory but is frequently unavailable
# (repeated 503s) and its Blackwell kernels are newer. L4 is the cheap fallback.
# Measured rates: L4 1.5, A100-40 5.3, A100-80 8.9, G4 8.9 compute units an hour.
DEFAULT_PREFERENCE = ["A100", "L4"]


def colab(*args: str, check: bool = True, timeout: float | None = 300) -> subprocess.CompletedProcess:
    """Run the Colab CLI.

    A timeout matters for allocation: when the backend has no capacity the
    request can hang instead of returning an error, and without a bound the
    retry loop stalls on its first attempt forever.
    """
    cmd = [sys.executable, "-m", "colab_cli.cli", "--auth=adc", *args]
    try:
        result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        # Report it like a failed call so callers take the "unavailable" path.
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"timed out after {timeout:.0f}s")
    if check and result.returncode != 0:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise SystemExit(result.returncode)
    return result


def live_assignment(endpoint: str | None = None):
    """Fetch an assignment with a *fresh* proxy token from the API.

    Colab issues a short-lived token per assignment. The session file written by
    the CLI holds whatever token existed at creation time, and reusing it later
    produces a hang and then "No route to host" after ~12 minutes, rather than a
    clean auth error. So never trust the stored token: ask the API each time.
    """
    import google.auth
    from google.auth.transport.requests import AuthorizedSession
    from colab_cli.client import Client, Prod

    creds, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/colaboratory"]
    )
    assignments = Client(Prod(), AuthorizedSession(creds)).list_assignments()
    if not assignments:
        raise SystemExit("no active assignment; run `up` first")
    if endpoint:
        for assignment in assignments:
            if assignment.endpoint == endpoint:
                return assignment
        raise SystemExit(f"assignment {endpoint} is gone; run `up` again")
    return assignments[0]


def runtime(name: str):
    from colab_cli.runtime import ColabRuntime

    # Prefer the endpoint recorded locally so multi-session setups stay stable,
    # but take url and token from the live API.
    endpoint = None
    if SESSIONS.is_file():
        endpoint = (json.loads(SESSIONS.read_text()).get(name) or {}).get("endpoint")
    assignment = live_assignment(endpoint)
    info = assignment.runtime_proxy_info
    return ColabRuntime(info.url, info.token, session_name=name)


def refresh_session(name: str) -> dict:
    """Rewrite the stored token so the CLI's own commands keep working."""
    assignment = live_assignment()
    info = assignment.runtime_proxy_info
    data = json.loads(SESSIONS.read_text()) if SESSIONS.is_file() else {}
    entry = data.get(name) or {}
    entry.update(
        {
            "name": name,
            "url": info.url,
            "token": info.token,
            "endpoint": assignment.endpoint,
            "variant": "GPU",
            "accelerator": assignment.accelerator.value,
        }
    )
    data[name] = entry
    SESSIONS.parent.mkdir(parents=True, exist_ok=True)
    SESSIONS.write_text(json.dumps(data, indent=2))
    return entry


def stream(name: str, code: str, timeout: float | None = 120) -> None:
    """Run code on the runtime and print its output.

    A finite default timeout matters. `execute_code` treats None as "wait
    forever", so a wedged kernel hangs the caller indefinitely and leaves a
    connected kernel behind each time. The timeout is an idle limit (time since
    the last message), not a deadline for the whole run, so long jobs that keep
    printing still work; pass None explicitly for genuinely silent work.
    """
    rt = runtime(name)

    def hook(out):
        text = out.get("text")
        if text:
            print(text, end="" if text.endswith("\n") else "\n", flush=True)

    try:
        outputs = rt.execute_code(code, output_hook=hook, timeout=timeout)
    finally:
        close_runtime(rt)
    errors = [o for o in outputs if o.get("output_type") == "error"]
    if errors:
        first = errors[0]
        raise SystemExit(f"{first.get('ename')}: {str(first.get('evalue'))[:600]}")


def close_runtime(rt) -> None:
    """Release the kernel client so the process can exit.

    The websocket client keeps a non-daemon thread alive. Without closing it,
    every command prints its result and then hangs at interpreter shutdown, so
    the caller sees a hang even though the work finished.
    """
    client = getattr(rt, "_kernel_client", None)
    if client is None:
        return
    for attempt in ("close", "stop"):
        method = getattr(client, attempt, None)
        if callable(method):
            try:
                method()
                return
            except Exception:
                pass


def prune_kernels() -> None:
    """Close kernels left behind by dead clients.

    Each abandoned run leaves a kernel with connections=1. They accumulate and
    make subsequent attaches slow or confusing, so clear one out before work
    starts. The CLI's own session kernel (connections from a live client) is
    left alone.
    """
    import requests

    assignment = live_assignment()
    info = assignment.runtime_proxy_info
    headers = {"X-Colab-Runtime-Proxy-Token": info.token}
    base = info.url.rstrip("/")
    try:
        kernels = requests.get(f"{base}/api/kernels", headers=headers, timeout=15).json()
    except Exception:
        return
    for kernel in kernels:
        if kernel.get("execution_state") != "idle":
            continue
        try:
            requests.delete(f"{base}/api/kernels/{kernel['id']}", headers=headers, timeout=10)
        except Exception:
            pass


def existing(name: str) -> str | None:
    """Return the accelerator of a live session, or None."""
    result = colab("sessions", check=False)
    for line in result.stdout.splitlines():
        if f"[{name}]" in line:
            for accelerator in ("G4", "L4", "A100", "H100", "T4"):
                if accelerator in line:
                    return accelerator
            return "UNKNOWN"
    return None


def cmd_up(args) -> None:
    live = existing(args.session)
    if live:
        print(f"session {args.session} already up on {live}")
        return

    preference = args.prefer or DEFAULT_PREFERENCE
    attempt = 0
    while True:
        attempt += 1
        for accelerator in preference:
            print(f"[{time.strftime('%H:%M:%S')}] attempt {attempt}: requesting {accelerator}...", flush=True)
            result = colab("new", "-s", args.session, "--gpu", accelerator, check=False)
            if result.returncode == 0:
                # Record the endpoint and a fresh token so later commands do not
                # depend on whatever the CLI happened to persist.
                try:
                    entry = refresh_session(args.session)
                except SystemExit as exc:
                    print(f"allocated but could not read assignment: {exc}")
                    return
                print(f"up on {entry['accelerator']} ({entry['endpoint']})")
                STATE.write_text(json.dumps(
                    {"session": args.session, "accelerator": entry["accelerator"],
                     "endpoint": entry["endpoint"]}
                ))
                return
            message = (result.stdout + result.stderr).strip().splitlines()
            reason = message[-1] if message else "no detail"
            print(f"{accelerator} unavailable: {reason}", flush=True)
            # Only clean up a session this attempt actually created. Stopping
            # unconditionally is destructive: two watchers on the same session
            # name race, and the loser's cleanup unassigns the GPU the winner
            # just acquired. Check first, and say what was found.
            if existing(args.session):
                print(f"removing half-created session {args.session}", flush=True)
                colab("stop", "-s", args.session, check=False)
            if accelerator != preference[-1]:
                print("falling back", flush=True)

        # Keep waiting unless this was a one-shot request. Capacity frees up as
        # other people's assignments end, so retrying is the only lever.
        if args.once:
            raise SystemExit("no GPU available on this attempt")
        delay = args.interval * (2 ** min(attempt - 1, args.max_backoff_steps))
        delay = min(delay, args.max_interval)
        print(f"all accelerators busy; retrying in {delay:.0f}s "
              f"(attempt {attempt}, ctrl-c to stop)", flush=True)
        try:
            time.sleep(delay)
        except KeyboardInterrupt:
            raise SystemExit("\nstopped")


def cmd_reconnect(args) -> None:
    """Re-attach to a live assignment and refresh its stored token."""
    entry = refresh_session(args.session)
    print(f"attached to {entry['accelerator']} ({entry['endpoint']})")
    print(f"token valid for a new session; run `probe` to confirm")


def cmd_probe(args) -> None:
    code = r"""
import json, subprocess, torch
info = {"name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
    ).strip()
    info["smi"] = out
except Exception as exc:
    info["smi"] = str(exc)
if torch.cuda.is_available():
    info["capability"] = ".".join(str(n) for n in torch.cuda.get_device_capability(0))
    info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
print("PROBE " + json.dumps(info))
"""
    stream(args.session, code)


def cmd_setup(args) -> None:
    for script in ("colab_setup.sh", "patch_hyworld.py", "caption_clips.py", "qwen_server.py"):
        colab("upload", str(ROOT / script), f"/content/streetwalk/{script}")

    code = f"""
import os, subprocess
env = os.environ.copy()
{'env["HYWORLD_ARCH"] = ' + repr(args.arch) if args.arch else 'pass'}
print("arch override", env.get("HYWORLD_ARCH", "detect"), flush=True)

root = env.get("HYWORLD_ROOT", "/content/HY-World-2.0")
if not os.path.isdir(root + "/hyworld2/worldgen"):
    # Submodules matter: recastnavigation and gsplat are separate repos and a
    # plain clone leaves them empty.
    cmd = f"git clone --recursive https://github.com/Tencent-Hunyuan/HY-World-2.0 {{root}}"
    print("cloning", root, flush=True)
    r = subprocess.run(cmd, shell=True)
    if r.returncode:
        raise SystemExit(r.returncode)

r = subprocess.run("bash /content/streetwalk/colab_setup.sh", shell=True, env=env)
print("SETUP_EXIT", r.returncode, flush=True)
if r.returncode:
    raise SystemExit(r.returncode)
"""
    print("running colab_setup.sh", flush=True)
    stream(args.session, code, timeout=None)


def cmd_check(args) -> None:
    """Fail if torch or the compiled extensions do not belong to this GPU.

    Cheap enough to run before every stage. It catches the two silent cases:
    a cu126 torch on a G4, and gsplat built for the other architecture.
    """
    code = r"""
import importlib
import torch

cap = ".".join(str(n) for n in torch.cuda.get_device_capability(0))
name = torch.cuda.get_device_name(0)
tag = "cu" + torch.version.cuda.replace(".", "")
want = "cu128" if cap.startswith(("10", "12")) else "cu126"
print(f"gpu {name} sm_{cap.replace('.', '')} torch {torch.__version__} {tag}")
if tag != want:
    raise SystemExit(f"torch is {tag} but sm_{cap.replace('.', '')} needs {want}; run `colab_gpu.py setup`")
for module in ["gsplat", "pytorch3d", "recast"]:
    importlib.import_module(module)
torch.zeros(8, device="cuda").add_(1).sum().item()
print("CHECK_OK")
"""
    stream(args.session, code)


def cmd_exec(args) -> None:
    code = f"""
import subprocess
r = subprocess.run({args.command!r}, shell=True, text=True, capture_output=True)
print(r.stdout, end="")
if r.stderr:
    print(r.stderr, end="")
print("EXIT", r.returncode)
"""
    stream(args.session, code)


def cmd_down(args) -> None:
    colab("stop", "-s", args.session, check=False)
    if STATE.is_file():
        STATE.unlink()
    print(f"stopped {args.session}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", "-s", default="streetwalk")
    sub = parser.add_subparsers(dest="command", required=True)

    up = sub.add_parser("up", help="allocate a GPU, A100 then L4")
    up.add_argument("--prefer", nargs="*", help="accelerators to try in order")
    up.add_argument("--once", action="store_true", help="give up instead of retrying")
    up.add_argument("--interval", type=float, default=60, help="initial retry delay in seconds")
    up.add_argument("--max-interval", type=float, default=600, help="cap on the retry delay")
    up.add_argument("--max-backoff-steps", type=int, default=4,
                    help="doublings before the delay stops growing")
    up.set_defaults(func=cmd_up)

    sub.add_parser("probe", help="report the GPU and its memory").set_defaults(func=cmd_probe)
    sub.add_parser("reconnect", help="re-attach to a live assignment").set_defaults(
        func=cmd_reconnect
    )

    setup = sub.add_parser("setup", help="upload and run the setup script")
    setup.add_argument("--arch", help="force 8.9 or 12.0 instead of detecting")
    setup.set_defaults(func=cmd_setup)

    sub.add_parser("check", help="verify torch and extensions match the GPU").set_defaults(
        func=cmd_check
    )

    run = sub.add_parser("exec", help="run a shell command on the runtime")
    run.add_argument("command")
    run.set_defaults(func=cmd_exec)

    sub.add_parser("down", help="stop the session").set_defaults(func=cmd_down)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
