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

    # WorldMirror's attention has only one fallback level: it tries
    # flash_attn_interface (v3) and otherwise imports flash_attn (v2). If
    # flash_attn is not installed at all the import raises and the whole
    # package is unusable. Add a third level that uses torch's own SDPA, which
    # is slower but needs no build. Without this, a failed flash-attn compile
    # blocks the run instead of just making it slower.
    attn = ROOT / "hyworld2" / "worldrecon" / "hyworldmirror" / "models" / "layers" / "attention.py"
    if attn.is_file():
        text = attn.read_text()
        if "_HAS_FLASH" not in text:
            text = text.replace(
                """try:
    from flash_attn_interface import flash_attn_func as flash_attn_func_v3
    _USE_FLASH_ATTN_V3 = True
except ImportError:
    from flash_attn.flash_attn_interface import flash_attn_func as flash_attn_func_v2
    _USE_FLASH_ATTN_V3 = False""",
                """try:
    from flash_attn_interface import flash_attn_func as flash_attn_func_v3
    _USE_FLASH_ATTN_V3 = True
    _HAS_FLASH = True
except ImportError:
    try:
        from flash_attn.flash_attn_interface import flash_attn_func as flash_attn_func_v2
        _USE_FLASH_ATTN_V3 = False
        _HAS_FLASH = True
    except ImportError:
        # No flash-attn build available. Fall back to torch SDPA so the model
        # still runs; attention is slower and uses more memory.
        flash_attn_func_v2 = None
        _USE_FLASH_ATTN_V3 = False
        _HAS_FLASH = False""",
                1,
            )
            text = text.replace(
                """            if _USE_FLASH_ATTN_V3:
                x = flash_attn_func_v3(q, k, v)
            else:
                x = flash_attn_func_v2(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0)""",
                """            if _USE_FLASH_ATTN_V3:
                x = flash_attn_func_v3(q, k, v)
            elif _HAS_FLASH:
                x = flash_attn_func_v2(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0)
            else:
                x = F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                    dropout_p=self.attn_drop.p if self.training else 0.0,
                ).transpose(1, 2)""",
                1,
            )
            attn.write_text(text)
            print("patched worldrecon sdpa fallback")
        else:
            print("already worldrecon sdpa fallback")

    # Sky segmentation runs an ONNX model per image in a Python loop. The
    # session is created with no providers argument, so it silently uses the
    # CPU: measured 0.223s per image here, versus 0.011s on CUDA, and it is 16
    # sequential calls. That made masking the slowest part of a run whose model
    # forward pass takes 1.2s total.
    infer = ROOT / "hyworld2" / "worldrecon" / "hyworldmirror" / "utils" / "inference_utils.py"
    if infer.is_file():
        text = infer.read_text()
        if "_pick_providers" not in text:
            text = text.replace(
                "    session = onnxruntime.InferenceSession(skyseg_path)",
                "    session = onnxruntime.InferenceSession(\n"
                "        skyseg_path, providers=_pick_providers(onnxruntime)\n"
                "    )",
                1,
            )
            text = text.replace(
                "def compute_sky_mask(",
                "def _pick_providers(onnxruntime):\n"
                '    """Prefer CUDA for the sky model; fall back to CPU if absent."""\n'
                "    available = set(onnxruntime.get_available_providers())\n"
                "    chosen = [p for p in (\"CUDAExecutionProvider\",\n"
                "                          \"CPUExecutionProvider\") if p in available]\n"
                "    return chosen or [\"CPUExecutionProvider\"]\n"
                "\n"
                "\n"
                "def compute_sky_mask(",
                1,
            )
            infer.write_text(text)
            print("patched worldrecon sky mask providers")
        else:
            print("already worldrecon sky mask providers")

        # The session was created on every call, which reloads the ONNX graph
        # each time: measured ~2.4s per run versus ~0.42s of actual inference.
        # Cache it by path and provider list.
        text = infer.read_text()
        if "_SKY_SESSION" not in text:
            text = text.replace(
                "def _pick_providers(onnxruntime):",
                "_SKY_SESSIONS = {}\n"
                "\n"
                "\n"
                "def _sky_session(onnxruntime, path, providers):\n"
                '    """Reuse one ONNX session; building it costs seconds."""\n'
                "    key = (path, tuple(providers))\n"
                "    session = _SKY_SESSIONS.get(key)\n"
                "    if session is None:\n"
                "        session = onnxruntime.InferenceSession(path, providers=providers)\n"
                "        _SKY_SESSIONS[key] = session\n"
                "    return session\n"
                "\n"
                "\n"
                "def _pick_providers(onnxruntime):",
                1,
            )
            text = text.replace(
                "    session = onnxruntime.InferenceSession(\n"
                "        skyseg_path, providers=_pick_providers(onnxruntime)\n"
                "    )",
                "    session = _sky_session(\n"
                "        onnxruntime, skyseg_path, _pick_providers(onnxruntime)\n"
                "    )",
                1,
            )
            infer.write_text(text)
            print("patched worldrecon sky session cache")
        else:
            print("already worldrecon sky session cache")

        # The 8-bit PNG is written but never read: save_depth_png normalises to
        # 0-255, which destroys real depth, so the .npy is the usable copy.
        # A flag skips the redundant half.
        text = infer.read_text()
        if "_SKIP_DEPTH_PNG" not in text and "STREETWALK_SKIP_DEPTH_PNG" not in text:
            text = text.replace(
                "def _save_depth_parallel(depth_cpu, depth_dir, S):\n"
                "    def _save_one(i):\n"
                "        save_depth_png(depth_dir / f\"depth_{i:04d}.png\", depth_cpu[i, :, :, 0])\n"
                "        save_depth_npy(depth_dir / f\"depth_{i:04d}.npy\", depth_cpu[i, :, :, 0])",
                "_SKIP_DEPTH_PNG = os.environ.get(\"STREETWALK_SKIP_DEPTH_PNG\") == \"1\"\n"
                "\n"
                "\n"
                "def _save_depth_parallel(depth_cpu, depth_dir, S):\n"
                "    def _save_one(i):\n"
                "        if not _SKIP_DEPTH_PNG:\n"
                "            save_depth_png(depth_dir / f\"depth_{i:04d}.png\", depth_cpu[i, :, :, 0])\n"
                "        save_depth_npy(depth_dir / f\"depth_{i:04d}.npy\", depth_cpu[i, :, :, 0])",
                1,
            )
            infer.write_text(text)
            print("patched worldrecon depth png skip")
        else:
            print("already worldrecon depth png skip")

    # batch_size > 1 support. The train loop hardcoded batch 1 in two places:
    # `Ks` arrives from the DataLoader already shaped [B,3,3], and the normal
    # loss then repeated it by B again, producing [B*B,3,3] which failed with
    # "size of tensor a (4) must match the size of tensor b (16)". Use Ks as
    # given; only tile it when it really holds a single camera.
    train = WORLD / "world_gs_trainer.py"
    if train.is_file():
        text = train.read_text()
        if "STREETWALK_BATCH_FIX" not in text:
            text = text.replace(
                "                intrinsics = Ks.repeat(depths.shape[0], 1, 1)",
                "                # STREETWALK_BATCH_FIX: Ks is already [B,3,3] when\n"
                "                # batch_size > 1; repeating it there double-counts B.\n"
                "                intrinsics = (\n"
                "                    Ks if Ks.shape[0] == depths.shape[0]\n"
                "                    else Ks.repeat(depths.shape[0], 1, 1)\n"
                "                )",
                1,
            )
            train.write_text(text)
            print("patched trainer batch size")
        else:
            print("already trainer batch size")

    retrieval = WORLD / "src" / "retrieval_wm.py"
    # CuPy is imported unconditionally in panorama_utils.py, which gen_gs_data
    # and traj_generate both import. Its CUDA 12 wheels carry no sm_120 kernels,
    # so on a Blackwell card the import itself can fail before any stage runs.
    # Fall back to scipy's LSMR, which is the same solver on CPU.
    pano = WORLD / "src" / "panorama_utils.py"
    text = pano.read_text()
    if "_HAS_CUPY" not in text:
        text = text.replace(
            "import cupy as cp\nimport cv2",
            "try:\n"
            "    import cupy as cp\n"
            "    from cupyx.scipy.sparse import csr_matrix as cp_csr_matrix\n"
            "    from cupyx.scipy.sparse.linalg import lsmr as cp_lsmr\n"
            "    _HAS_CUPY = True\n"
            "except Exception:  # no CUDA, or a wheel without kernels for this arch\n"
            "    cp = None\n"
            "    _HAS_CUPY = False\n"
            "    from scipy.sparse import csr_matrix as cp_csr_matrix\n"
            "    from scipy.sparse.linalg import lsmr as cp_lsmr\n"
            "import cv2",
            1,
        )
        # The module-level cupyx imports must go, or the guard above is undone
        # by an unconditional import a few lines later.
        text = text.replace(
            "from cupyx.scipy.sparse import csr_matrix as cp_csr_matrix\n"
            "from cupyx.scipy.sparse.linalg import lsmr as cp_lsmr\n",
            "",
            1,
        )
        pano.write_text(text)
        print("patched panorama cupy import")
    else:
        print("already panorama cupy import")
    replace_once(
        pano,
        """    # Move to GPU.
    A_gpu = cp_csr_matrix(A)
    b_gpu = cp.asarray(b)
    x0_gpu = cp.asarray(x0) if x0 is not None else None

    # Solve on GPU.
    x_gpu, *_ = cp_lsmr(A_gpu, b_gpu, atol=1e-5, btol=1e-5, x0=x0_gpu)

    # Move back to CPU.
    return cp.asnumpy(x_gpu)""",
        """    if not _HAS_CUPY:
        # Same solver, CPU. Slower on a big panorama but correct.
        A_cpu = cp_csr_matrix(A)
        x_cpu, *_ = cp_lsmr(A_cpu, b, atol=1e-5, btol=1e-5, x0=x0)
        return np.asarray(x_cpu)

    A_gpu = cp_csr_matrix(A)
    b_gpu = cp.asarray(b)
    x0_gpu = cp.asarray(x0) if x0 is not None else None

    x_gpu, *_ = cp_lsmr(A_gpu, b_gpu, atol=1e-5, btol=1e-5, x0=x0_gpu)

    return cp.asnumpy(x_gpu)""",
        "panorama cupy lsmr fallback",
    )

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
        "    # Note: FP8 quantization is done INSIDE init_wan_from_cfg, BEFORE FSDP sharding\n",
        "    # Note: no FP8 quantization in this checkout; the transformer loads as BF16.\n",
        "video stale fp8 comment",
    )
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
    # Stage 3 shells out to `torchrun -m worldrecon.pipeline` from inside a
    # torchrun worker. The child inherits MASTER_PORT and tries to bind the
    # same store, which fails or joins the parent's rendezvous. Give it a free
    # port and a clean environment.
    replace_once(
        retrieval,
        """                color_print(f"[Rank0] Running World Mirror inference: {' '.join(wm_cmd)}", "info")
                result = subprocess.run(wm_cmd, cwd="..")""",
        """                import socket as _socket

                with _socket.socket() as _probe:
                    _probe.bind(("", 0))
                    _free_port = _probe.getsockname()[1]
                wm_cmd[2:2] = ["--master_port", str(_free_port), "--master_addr", "127.0.0.1"]
                wm_env = dict(os.environ)
                for _key in (
                    "MASTER_ADDR", "MASTER_PORT", "RANK", "LOCAL_RANK", "WORLD_SIZE",
                    "LOCAL_WORLD_SIZE", "GROUP_RANK", "ROLE_RANK", "ROLE_NAME",
                    "TORCHELASTIC_RUN_ID", "TORCHELASTIC_RESTART_COUNT",
                    "TORCHELASTIC_MAX_RESTARTS",
                ):
                    wm_env.pop(_key, None)
                color_print(f"[Rank0] Running World Mirror inference: {' '.join(wm_cmd)}", "info")
                result = subprocess.run(wm_cmd, cwd="..", env=wm_env)""",
        "retrieval nested torchrun",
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
