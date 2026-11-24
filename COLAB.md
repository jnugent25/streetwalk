# Colab runbook

HY-World 2.0 on one Colab GPU. Works on an L4 (22.5 GB, Ada) or a G4 (95.6 GB, Blackwell). Read this before the next GPU session. The runtime disk is wiped when the machine is deleted, so the weights and the Python environment have to be built again. The scene outputs are copied to this repo under `scenes/champs-elysees/colab/` before shutdown.

## Picking a machine

`colab_gpu.py` asks for a G4 first and falls back to an L4, because only one of them is usually free:

```bash
python3 colab_gpu.py up        # G4, else L4
python3 colab_gpu.py probe     # what was actually assigned
python3 colab_gpu.py setup     # upload and run colab_setup.sh
python3 colab_gpu.py check     # torch and extensions match the GPU
python3 colab_gpu.py down      # release it
```

The two machines disagree on three things, and `colab_setup.sh` reads the GPU and picks the matching set:

| | L4 | G4 |
|---|---|---|
| Capability | `sm_89` (Ada) | `sm_120` (Blackwell) |
| CUDA toolkit | 12.6 | 12.8 |
| torch wheel | `2.7.1+cu126` | `2.7.1+cu128` |
| Compute units/hour | about 1.5 | about 9 |

A `cu126` torch on a G4 imports and then fails at the first kernel with "no kernel image is available". A `cu128` wheel ships no `sm_89` binary. The arch, the toolkit, and the torch tag have to travel together, which is why the script detects rather than hardcodes. It also re-checks torch on every run, because a later `pip install -r requirements.txt` picks the plain cu126 wheel and quietly undoes it.

## Where the last run stopped

Account `jwnugent505@gmail.com`, Colab Pro, quota project `streetview-515617`. A100 and G4 returned `NO_RUNTIMES`. The machine that worked was an L4, about 23 GB, runtime id `champs`. It bills about 1.5 compute units an hour even when the GPU is idle, so delete the runtime when stopping.

The job was one Champs-Élysées panorama, April 2026, outdoor. On the VM it lived at `/content/streetwalk/champs/panorama.png` with `meta_info.json` `scene_type` set to `outdoor`. The other 176 frames of that walk are local in `scenes/champs-elysees/panos/` and were not part of this generation.

Five stages, from `pipeline.py`:

1. Plan the walk. `traj_generate.py`. Finished. Depth, mesh, navmesh, and `navmesh/exploration/paths.json` were saved.
2. Render the path. `traj_render.py`. Finished the 15 point-cloud clips. Captions are `traj_caption.json` next to each `render.mp4`.
3. Expand the street. `video_gen.py` with WorldStereo. Not started.
4. Build splat data. `gen_gs_data.py`. Not started.
5. Train the splat. `world_gs_trainer`. Not started.

Do not start stage 3 until every rendered clip has a caption. WorldStereo uses that text. `pipeline.py` now runs `caption_clips.py` between stages 2 and 3 for this reason; set `SKIP_CAPTIONS=1` only when the captions already exist.

## What stages 3 to 5 will hit

Read from the upstream code, not guessed. These are the failures waiting on a fresh machine.

**Stage 3 needs WorldMirror.** `video_gen.py` builds a `PanoramaMemoryBank`, which shells out to `torchrun -m worldrecon.pipeline` from inside the stage-3 rank. Two consequences:

- `worldrecon` is the sibling package `hyworld2/worldrecon`, not part of `worldgen`. It needs `worldrecon.pipeline` importable, so `PYTHONPATH` must include `hyworld2` and the checkout must be the full repo, not just `worldgen`.
- The nested `torchrun` inherits `MASTER_PORT` and `RANK` from the outer one. `patch_hyworld.py` gives the child a free port and strips the distributed env. Without that it either cannot bind the store or joins the parent's rendezvous and hangs.

**FlashAttention is optional.** `worldrecon`'s attention imports `flash_attn_interface`, falls back to `flash_attn`, and `patch_hyworld.py` adds a third fallback to torch's `scaled_dot_product_attention`. `flash-attn` publishes only an sdist so it compiles for a long time; if that fails or you skip it, the SDPA path runs. It is slower and uses more memory, which matters on an L4 more than a G4.

**Stage 5 imports three packages at module load**: `nerfview`, `fused_ssim`, and (for `--convert_to_spz`) `spz`. HY-World lists all three in `requirements_git.txt`, which the earlier setup skipped. `nerfview` and `fused_ssim` are pinned commits; `spz` has no cp311 wheel on PyPI, so it builds from the tagged source. All three are in `colab_setup.sh` now.

**The trainer hangs without `--disable_viewer`.** At the end of `main` it opens a viser server and sleeps for a million seconds. `pipeline.py` passed neither `--disable_viewer` nor `torchrun`, so on one GPU nothing turned it off. Both are fixed.

**Stage 5 needs `align_points.ply`.** `--use_anchor_protection` reads `points_is_align`, which the parser fills from `align_points.ply`. Stage 4 only writes that file with `--split_align`, which `pipeline.py` did not pass. Without it the align mask is all false and protection silently does nothing. Fixed in `pipeline.py`.

**Memory.** On an L4, stage 3 cannot hold the 35 GB WorldStereo transformer and the 23 GB FP32 UMT5 encoder at once. The code has no CPU offload for the text encoder; it moves it to the device. On a G4 both fit and stage 3 should run as written. That offload is still unwritten, and it is the only item here that is a design gap rather than a bug.

## Machine setup that actually worked

Colab's system Python is 3.13 and cannot install `open3d==0.18.0`. Use Python 3.11:

```bash
uv python install 3.11
uv venv /content/venv --python 3.11
```

The venv has no `pip` module. Install with `uv pip install --python /content/venv/bin/python`. Run every stage with `/content/venv/bin/python`, not the system `python`. `pipeline.py` now defaults `PY` to `/content/venv/bin/python` when it exists and calls every stage, including `torch.distributed.run`, through it.

`colab_setup.sh` applies the fixes below on a fresh machine: CUDA 12.6, the library headers, GLM, Recast, the CuPy pin, the Hugging Face cache link, the checkout patches in `patch_hyworld.py`, and the pinned utils3d, MoGe, gsplat, pytorch3d, recast, and rtree installs. Run it after the Python 3.11 venv exists. A second run skips work that is already in place.

```bash
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.9
```

The L4 is Ada, `sm_89`. System `nvcc` is CUDA 13 and must not be used. Torch in the venv was `2.7.1+cu126`. Do not let a later install upgrade it. gsplat was compiled against that torch and breaks if torch changes.

`requirements.txt` pins `cupy==13.6.0`. That has no wheel here and compiles from source for `compute_120` (Blackwell) because CUDA 13's default architecture is not this GPU. Change the pin to `cupy-cuda12x==13.6.0` before installing.

After `requirements.txt`:

- gsplat, from `hyworld2/worldgen/third_party/gsplat_maskgaussian`, with `uv pip install -e . --no-build-isolation` and the CUDA 12.6 env above. The GLM submodule is empty. Clone `https://github.com/g-truc/glm.git` into `gsplat/cuda/csrc/third_party/glm` so `glm/gtc/type_ptr.hpp` exists.
- pytorch3d from git, same CUDA env, `--no-build-isolation`. It needs `cusparse.h`, which comes from `cuda-libraries-dev-12-6`. Without that header the build fails in `CUDAContextLight.h`.
- Recast. `hyworld2/worldgen/third_party/navmesh/setup.py` looks for Recast at `hyworld2/third_party/recastnavigation`, or `RECAST_PATH`. The submodule is empty. Clone `https://github.com/recastnavigation/recastnavigation.git`, install `pybind11`, then `uv pip install --no-build-isolation .` from the navmesh directory with `RECAST_PATH` set. The import name is `recast`.
- MoGe at `git+https://github.com/microsoft/MoGe.git@0286b495230a074aadf1c76cc5c679e943e5d1c6`, installed `--no-deps` so it does not upgrade torch.
- utils3d at `git+https://github.com/EasternJournalist/utils3d.git@c5daf6f6c244d251f252102d09e9b7bcef791a38`, also `--no-deps`. The current main branch moved `icosahedron` and stage 1 crashes. The PyPI package named `utils3d` is the wrong project.
- `rtree`. The navmesh step exits with `No module named 'rtree'` without it. The error is caught, and the longer walk is then missing.

`traj_generate.py` downloads checkpoints to `~/.cache/huggingface/hub`, not to `HF_HOME`. Weights for this project were stored in `/content/hf`. Symlink before any stage:

```bash
mkdir -p ~/.cache/huggingface
ln -sfn /content/hf/hub ~/.cache/huggingface/hub
```

Set `HF_HUB_OFFLINE=1` only after that symlink exists. Offline mode will not see files that were downloaded into a different cache.

## Weights

Downloaded into `/content/hf`, about 78 GB. Skip these:

- HY-Pano, about 169 GB. The Street View panorama replaces it.
- The Wan transformer, about 66 GB. WorldStereo brings its own.
- `facebook/sam3`. It is gated. SAM is patched out of the Colab checkout.

Keep:

- `hanshanxue/WorldStereo` `worldstereo-memory-dmd`, 34.9 GB, BF16.
- Wan2.1-I2V-14B text encoder, image encoder, and VAE only. The text encoder is FP32, about 23 GB.
- `Qwen/Qwen3-VL-8B-Instruct`, about 17.5 GB, BF16.
- `tencent/HY-World-2.0` folder `HY-WorldMirror-2.0` only, about 5 GB.
- `Ruicheng/moge-2-vitl-normal`, about 1.3 GB.
- `naver-iv/zim-anything-vitl` subfolder `zim_vit_l_2092`, encoder 1.24 GB plus a small decoder. Used for the outdoor sky mask.
- `IDEA-Research/grounding-dino-tiny` `model.safetensors`, 0.69 GB. Used with ZIM. Skip the duplicate `pytorch_model.bin`.

One L4 cannot hold Qwen and the renderer together, and it cannot hold the 35 GB WorldStereo transformer fully resident. Stages run one at a time. Qwen stays unloaded until a request needs it, and it is stopped before point-cloud rendering.

## Qwen

`traj_generate.py` and `traj_render.py` call an OpenAI-compatible server at `127.0.0.1:8000`. vLLM is not installed. `qwen_server.py` serves the local snapshot with transformers. Load the model on the first request, under a lock. Fifteen parallel caption requests each tried to load the model and killed the server. Caption the clips one at a time with `caption_clips.py`.

The server's `apply_chat_template(..., tokenize=True)` returned text, and indexing that text as a batch crashed every planning call. Tokenize with the processor after the template, and accept `image_url` as either a string or `{"url": ...}`.

## Patches on the Colab checkout only

These are not in this repo. Reapply them on a fresh clone.

- SAM is removed in `retrieval_wm.py`, `video_gen.py`, and `traj_generate.py`. Sky and object-mask branches run only when the SAM model is not `None`.
- After the sky mask is saved, `traj_generate.py` deletes the ZIM and GroundingDINO models and empties the CUDA cache so Qwen can load afterward.

## Stage commands

From `/content/HY-World-2.0/hyworld2/worldgen`, with `PYTHONPATH` set to that directory, `HF_HOME=/content/hf`, and the symlink above.

Stage 1:

```bash
/content/venv/bin/python traj_generate.py \
  --target_path /content/streetwalk/champs \
  --llm_addr 127.0.0.1 --llm_port 8000 \
  --llm_name Qwen/Qwen3-VL-8B-Instruct \
  --apply_nav_traj --apply_up_route --apply_recon_iteration --force_vlm
```

Stage 2, only after Qwen is not on the GPU. The point renderer needs about 5 GB and fails if Qwen is still resident. Start the Qwen process first if it loads lazily and does not touch the GPU until a caption request. Rendering all clips happens before captions.

```bash
/content/venv/bin/torchrun --nproc_per_node 1 traj_render.py \
  --target_path /content/streetwalk/champs \
  --llm_addr 127.0.0.1 --llm_port 8000 \
  --llm_name Qwen/Qwen3-VL-8B-Instruct
```

If the renders already exist, do not rerun stage 2. It redraws every clip. Run `caption_clips.py` instead.

Stage 3 is `video_gen.py`. It loads WorldStereo, then builds a memory bank that shells out to WorldMirror. On a G4 the text encoder and the 35 GB transformer both fit. On an L4 they do not, and that offload is still unwritten.

Set `PYTHONPATH` to include `hyworld2` as well as `hyworld2/worldgen` for this stage, or the nested `worldrecon.pipeline` import fails:

```bash
export PYTHONPATH=/content/HY-World-2.0/hyworld2:/content/HY-World-2.0/hyworld2/worldgen
/content/venv/bin/python -m torch.distributed.run --nproc_per_node 1 video_gen.py \
  --target_path /content/streetwalk/champs
```

Stage 5 also needs `--disable_viewer` and `--split_align` on stage 4, both already in `pipeline.py`.

## Before starting a stage

```bash
python3 colab_gpu.py check
```

That fails fast if torch or the compiled extensions belong to the other GPU. It is cheaper than discovering it after the models load.
