"""WorldMirror window pipeline on Modal. Replaces the Colab path.

The image is built once and cached by Modal: CUDA 12.6 devel, torch 2.7.1+cu126,
HY-World-2.0 with the streetwalk patches, and gsplat / pytorch3d / recast /
nerfview / fused_ssim compiled for sm_80 (A100). A build failure stops here, so
nothing reaches a GPU until the environment is complete.

Persistent data lives in the Modal Volume "streetwalk-data":
  /vol/<tag>/            panorama input (upload with `modal volume put`)
  /vol/hf/hub/           Hugging Face cache (WorldMirror weights)
  /vol/runs/<tag>/<run-id>/  views, reconstruction, stage-5 folder, trained splat
    gpu_metrics.csv      GPU utilization and memory sampled once per second

Usage:
  modal run modal_app.py::fetch_weights
  modal volume put streetwalk-data <local panos dir> /t24
  modal run modal_app.py::run --tag t24

spz is not built. Stage 5 imports it only when --convert_to_spz is set, so
training writes the .ply without it. The .spz export is skipped unless it is
importable at run time.
"""

import modal

APP = modal.App("streetwalk-worldmirror")
VOL = modal.Volume.from_name("streetwalk-data", create_if_missing=True)
VOL_PATH = "/vol"

HYWORLD_REPO = "https://github.com/Tencent-Hunyuan/HY-World-2.0"
# The patches and data interfaces are audited against this exact revision.
HYWORLD_REV = "df9988efb87bfc0f4947eb3889411cf957478b06"
HYWORLD = "/opt/HY-World-2.0"
REPO = "/opt/streetwalk"
GSPLAT = f"{HYWORLD}/hyworld2/worldgen/third_party/gsplat_maskgaussian"
RECAST_DIR = f"{HYWORLD}/hyworld2/worldgen/third_party/navmesh"

image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential", "cmake", "ninja-build", "libgl1", "libglib2.0-0")
    .add_local_file("patch_hyworld.py", f"{REPO}/patch_hyworld.py", copy=True)
    .add_local_file("patch_worldmirror_runtime.py", f"{REPO}/patch_worldmirror_runtime.py", copy=True)
    .env(
        {
            "CUDA_HOME": "/usr/local/cuda-12.6",
            "TORCH_CUDA_ARCH_LIST": "8.0",  # A100 is sm_80
            "FORCE_CUDA": "1",
            "MAX_JOBS": "12",
            "CMAKE_GENERATOR": "Ninja",
            "CC": "gcc",
            "CXX": "g++",
        }
    )
    .run_commands(
        "pip install uv",
        f"git clone --filter=blob:none --no-checkout {HYWORLD_REPO} {HYWORLD}",
        f"git -C {HYWORLD} checkout --detach {HYWORLD_REV}",
        f"git -C {HYWORLD} submodule update --init --recursive --depth 1",
        # Empty submodules after a plain clone; the colab setup fetches them too.
        f"git clone --depth 1 https://github.com/g-truc/glm.git {GSPLAT}/gsplat/cuda/csrc/third_party/glm",
        f"git clone --depth 1 https://github.com/recastnavigation/recastnavigation.git {HYWORLD}/hyworld2/third_party/recastnavigation",
        # cupy==13.6.0 compiles from source; the cuda12x wheel is prebuilt.
        f"sed -i 's/^cupy==/cupy-cuda12x==/' {HYWORLD}/requirements.txt",
        f"uv pip install --system -r {HYWORLD}/requirements.txt",
        # Torch last among the wheels, so the cu126 build wins over the default.
        "uv pip install --system --reinstall --index-url https://download.pytorch.org/whl/cu126 "
        "torch==2.7.1 torchvision==0.22.1",
        "uv pip install --system pybind11 rtree huggingface_hub",
        "uv pip install --system --no-deps --reinstall "
        "git+https://github.com/EasternJournalist/utils3d.git@c5daf6f6c244d251f252102d09e9b7bcef791a38",
        "uv pip install --system --no-deps "
        "git+https://github.com/microsoft/MoGe.git@0286b495230a074aadf1c76cc5c679e943e5d1c6",
        "uv pip install --system "
        "git+https://github.com/nerfstudio-project/nerfview@4538024fe0d15fd1a0e4d760f3695fc44ca72787",
        "uv pip install --system --no-build-isolation "
        "git+https://github.com/rahul-goel/fused-ssim@328dc9836f513d00c4b5bc38fe30478b4435cbb5",
        f"uv pip install --system --no-build-isolation -e {GSPLAT}",
        "uv pip install --system --no-build-isolation git+https://github.com/facebookresearch/pytorch3d.git",
        f"RECAST_PATH={HYWORLD}/hyworld2/third_party/recastnavigation "
        f"uv pip install --system --no-build-isolation {RECAST_DIR}",
        f"python {REPO}/patch_hyworld.py {HYWORLD}",
        f"python {REPO}/patch_worldmirror_runtime.py {HYWORLD}",
        f"python -c \"import site, pathlib; pathlib.Path(site.getsitepackages()[0], 'streetwalk_hyworld2.pth').write_text('{HYWORLD}/hyworld2\\n')\"",
        # Later dependency installs can otherwise upgrade NumPy past SciPy's
        # supported range (observed in the first successful Modal run).
        "uv pip install --system 'numpy==1.26.4' 'scipy==1.14.1'",
        # 1.27+ expects CUDA 13; 1.20.0 supports this CUDA 12.6 / cuDNN 9 image.
        "uv pip install --system --no-deps --reinstall 'onnxruntime-gpu==1.20.0'",
        "python -c 'import numpy, scipy, cv2, torch, worldrecon.pipeline, nerfview, fused_ssim; print(numpy.__version__, scipy.__version__, torch.__version__)'",
    )
    # Explicit allowlist: do not upload .env, credentials, or local datasets.
    .add_local_file("worldmirror_probe.py", f"{REPO}/worldmirror_probe.py")
    .add_local_file("worldmirror_to_gs.py", f"{REPO}/worldmirror_to_gs.py")
    .add_local_file("geometry.py", f"{REPO}/geometry.py")
    .add_local_file("camera_diagnostics.py", f"{REPO}/camera_diagnostics.py")
    .add_local_file("patch_trainer_rgb_masks.py", f"{REPO}/patch_trainer_rgb_masks.py")
)


@APP.function(image=image, timeout=120)
def check_image() -> str:
    """Build the image and check imports on CPU without starting reconstruction."""
    import numpy
    import onnxruntime
    import torch
    import worldrecon.pipeline

    return (f"Image ready: torch {torch.__version__}, numpy {numpy.__version__}, "
            f"ONNX Runtime {onnxruntime.__version__}")


@APP.function(
    image=modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub"),
    volumes={VOL_PATH: VOL}, timeout=3600,
)
def fetch_weights() -> str:
    """Download the WorldMirror weights into the volume. Run once."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        "tencent/HY-World-2.0",
        allow_patterns=["HY-WorldMirror-2.0/*"],
        cache_dir=f"{VOL_PATH}/hf/hub",
    )
    VOL.commit()
    return path


@APP.function(
    image=image,
    gpu="A100-80GB",
    volumes={VOL_PATH: VOL},
    timeout=6 * 3600,
)
def run(
    tag: str = "t24",
    panos: int = 24,
    headings: int = 8,
    target_size: int = 704,
    max_steps: int = 8000,
    max_camera_spread_m: float = 5.0,
    max_camera_rotation_deg: float = 1.0,
) -> str:
    """Split, reconstruct, convert, train. Mirrors run_all.sh without the Colab release step."""
    import importlib.util
    import csv
    import glob
    import os
    import re
    import subprocess
    import tarfile
    import threading
    import uuid
    from datetime import datetime, timezone
    from pathlib import Path

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", tag):
        raise ValueError("tag must contain only letters, numbers, underscores or hyphens")
    if panos < 1 or headings < 1 or target_size < 1 or max_steps < 1:
        raise ValueError("panos, headings, target_size and max_steps must be positive")
    if max_camera_spread_m < 0 or max_camera_rotation_deg < 0:
        raise ValueError("camera quality thresholds must be nonnegative; 0 disables a gate")
    if not (Path(VOL_PATH) / tag / "panos.json").is_file():
        raise FileNotFoundError(f"missing {VOL_PATH}/{tag}/panos.json; upload the scene root first")

    env = {
        **os.environ,
        "HF_HOME": f"{VOL_PATH}/hf",
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": f"{HYWORLD}/hyworld2:{HYWORLD}/hyworld2/worldgen",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "STREETWALK_SKIP_DEPTH_PNG": "1",
    }
    # The PyTorch wheels ship cuDNN and CUDA libraries in site-packages rather
    # than the system linker path. ONNX Runtime loads its CUDA provider via
    # dlopen, which otherwise cannot locate e.g. libcudnn_adv.so.9.
    nvidia_libs = glob.glob("/usr/local/lib/python3.11/site-packages/nvidia/*/lib")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(nvidia_libs + [env.get("LD_LIBRARY_PATH", "")])
    run_dir = f"{VOL_PATH}/runs/{tag}/{uuid.uuid4().hex[:12]}"
    os.makedirs(run_dir, exist_ok=True)
    log_path = f"{run_dir}/log.txt"
    metrics_path = f"{run_dir}/gpu_metrics.csv"
    print(f"Run directory: {run_dir}", flush=True)

    def step(stage, cmd, cwd=None):
        print(f"Running {stage}: {' '.join(cmd)}", flush=True)
        stop_monitor = threading.Event()

        def sample_gpu():
            fields = ("index", "utilization.gpu", "utilization.memory",
                      "memory.used", "memory.total", "power.draw")
            with open(metrics_path, "a", newline="") as metrics:
                writer = csv.writer(metrics)
                if metrics.tell() == 0:
                    writer.writerow(("timestamp_utc", "stage", "gpu_index", "gpu_util_pct",
                                     "memory_controller_util_pct", "memory_used_mib",
                                     "memory_total_mib", "power_w"))
                    metrics.flush()
                while not stop_monitor.is_set():
                    timestamp = datetime.now(timezone.utc).isoformat()
                    try:
                        sample = subprocess.run(
                            ["nvidia-smi", f"--query-gpu={','.join(fields)}",
                             "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=True, timeout=5,
                        )
                        for row in csv.reader(sample.stdout.splitlines(), skipinitialspace=True):
                            writer.writerow((timestamp, stage, *row))
                        metrics.flush()
                    except (OSError, subprocess.SubprocessError) as exc:
                        print(f"GPU telemetry unavailable during {stage}: {exc}", flush=True)
                        return
                    stop_monitor.wait(1)

        monitor = threading.Thread(target=sample_gpu, daemon=True)
        monitor.start()
        succeeded = False
        try:
            with open(log_path, "a") as log:
                log.write(f"[{datetime.now(timezone.utc).isoformat()}] {stage}: $ {' '.join(cmd)}\n")
                log.flush()
                subprocess.run(cmd, check=True, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
                succeeded = True
        finally:
            stop_monitor.set()
            monitor.join()
            with open(log_path, "a") as log:
                status = "succeeded" if succeeded else "failed or interrupted"
                log.write(f"\n[{datetime.now(timezone.utc).isoformat()}] {stage}: {status}\n")
            # Preserve diagnostics and partial outputs when a subprocess fails.
            VOL.commit()

    views = f"{run_dir}/views"
    recon = f"{run_dir}/recon"
    gs = f"{run_dir}/gs"
    train = f"{run_dir}/train"

    # 1. Split panoramas into pinhole views.
    step(
        "split",
        [
            "python", f"{REPO}/worldmirror_probe.py",
            "--root", f"{VOL_PATH}/{tag}", "--panos", str(panos),
            "--headings", str(headings), "--out", views,
        ],
    )

    # 2. Reconstruct with WorldMirror.
    step(
        "reconstruct",
        [
            "python", "-m", "worldrecon.pipeline",
            "--input_path", f"{views}/images",
            "--prior_cam_path", f"{views}/camera_params.json",
            "--strict_output_path", recon,
            # The converter rebuilds points from depth, so WorldMirror's own
            # point cloud and expensive voxel compression are never consumed.
            "--no_save_points", "--save_sky_mask", "--enable_bf16",
            "--target_size", str(target_size), "--no_interactive",
        ],
        cwd=f"{HYWORLD}/hyworld2",
    )

    # Check whether the predicted cameras agree with the known capture path
    # before committing time to training. Headings from one pano share a centre.
    step("camera_diagnostics", [
        "python", f"{REPO}/camera_diagnostics.py",
        "--priors", f"{views}/camera_params.json",
        "--reconstructed", f"{recon}/camera_params.json",
        "--headings", str(headings), "--out", f"{run_dir}/camera_diagnostics.json",
        "--max-median-spread-m", str(max_camera_spread_m),
        "--max-median-rotation-deg", str(max_camera_rotation_deg),
    ])

    # 3. Convert to the stage-5 layout.
    step(
        "convert",
        [
            "python", f"{REPO}/worldmirror_to_gs.py",
            "--src", recon, "--images", f"{views}/images", "--dst", gs,
            "--prior-cameras", f"{views}/camera_params.json",
        ],
    )

    # 4. Install the audited RGB mask fix in this disposable container.
    step("patch_trainer_masks", ["python", f"{REPO}/patch_trainer_rgb_masks.py", HYWORLD])

    # 5. Train. Hold out headings from several panorama groups for validation.
    train_cmd = [
        "python", "-m", "world_gs_trainer", "default",
        "--data_dir", gs, "--result_dir", train,
        "--disable_viewer", "--disable_video",
        "--max_steps", str(max_steps), "--batch_size", "4",
        "--save_steps", str(max_steps), "--eval_steps", str(max_steps),
        "--ply_steps", str(max_steps),
        "--save_ply", "--visible_adam",
        "--use_scale_regularization", "--antialiased",
        "--depth_loss", "--normal_loss", "--test_every", "7",
        "--strategy.refine-start-iter", "200",
        "--strategy.refine-stop-iter", "3000",
        "--strategy.refine-every", "150",
        "--strategy.refine-scale2d-stop-iter", "3000",
        "--strategy.reset-every", "99990",
        "--strategy.grow-grad2d", "0.0008",
        "--strategy.prune-scale3d", "0.05",
    ]
    if importlib.util.find_spec("spz") is not None:
        train_cmd.append("--convert_to_spz")
    step("train", train_cmd, cwd=f"{HYWORLD}/hyworld2/worldgen")
    if not list(Path(train).rglob("*.ply")):
        raise RuntimeError(f"training completed without a PLY in {train}; inspect {log_path}")

    # 5. Package the outputs.
    tarball = f"{run_dir}/results.tar.gz"
    with tarfile.open(tarball, "w:gz") as tar:
        tar.add(gs, arcname="gs")
        tar.add(train, arcname="train")
        tar.add(metrics_path, arcname="gpu_metrics.csv")
        tar.add(log_path, arcname="log.txt")
        tar.add(f"{run_dir}/camera_diagnostics.json", arcname="camera_diagnostics.json")
    VOL.commit()
    return tarball
