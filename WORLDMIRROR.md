# WorldMirror path

Reconstruct the splat from real Street View panoramas instead of generating the
street. This replaces the five HY-World stages, which build their entire point
cloud from the depth of one panorama and invent everything off it.

## Why

Measured on the Champs scene: the HY-World point cloud is a single-origin shell
built from `panorama.png`'s depth (`traj_generate.py:342`). Clips that stay near
that origin (`view*`) have 6% holes at ground level. Clips that walk away
(`wonder_*`) have 44%, and WorldStereo fills those with generated pixels. That
hollow pavement is the thing that would make the splat look wrong, and it is
structural, not a bug.

Reconstructing from N real panoramas gives real geometry from N real viewpoints.

## The scripts

| Script | Runs on | Does |
|---|---|---|
| `clean_panos.py` | GPU (SAM 3) | Removes cars and people from every panorama before anything else |
| `worldmirror_probe.py` | CPU, locally | Splits N cleaned panoramas into perspective views plus known camera priors |
| `worldrecon.pipeline` | GPU | WorldMirror 2.0 forward pass: depth, normals, cameras, point cloud |
| `worldmirror_to_gs.py` | CPU, locally | Converts that output into the folder layout stage 5 trains on |

Order matters. Clean first, then split, then reconstruct:

```bash
# 0. remove moving objects from the whole capture set (SAM 3, GPU)
python3 clean_panos.py --scene scenes/champs-elysees --out /tmp/clean --run

# 1. pack views from the CLEANED panoramas (local, seconds)
python3 worldmirror_probe.py --root /tmp/clean --panos 4 --headings 4 --out /tmp/probe

# 2. reconstruct (GPU, needs flash-attn and ~20 GB)
cd /content/HY-World-2.0/hyworld2
PYTHONPATH=/content/HY-World-2.0/hyworld2:/content/HY-World-2.0/hyworld2/worldgen \
  /content/venv/bin/python -m worldrecon.pipeline \
  --input_path /tmp/probe/images \
  --prior_cam_path /tmp/probe/camera_params.json \
  --strict_output_path /tmp/probe/out \
  --enable_bf16 --target_size 448 \
  --no_save_gs

# 3. convert (local or GPU, seconds). --images is required: WorldMirror saves
# depth, normals, cameras and points, but never copies the input images.
python3 worldmirror_to_gs.py --src /tmp/probe/out --images /tmp/probe/images --dst /tmp/gs_data
```

Then stage 5 reads `/tmp/gs_data` directly. Stages 1 to 4 are not used.

`clean_panos.py` copies `panos.json` into its output, so `/tmp/clean` can be
passed straight to `worldmirror_probe.py --root`.

### Why cleaning comes first

Cars and pedestrians differ between panoramas captured minutes apart. Left in,
the reconstruction sees them as geometry that moves, and the splat gets ghosts
or hollow cars. Cleaning the panorama before splitting means every view of a
given car is already inpainted, so there is nothing to disagree about.

`clean()` was checked locally with a stubbed segmenter: it preserves image size,
changes only masked pixels (0.0 diff outside the mask), and handles a distractor
straddling the 360 degree seam symmetrically on both edges. SAM 3 itself is not
installed here, so the segmentation quality is untested.

## What is verified, and what is not

Verified locally without a GPU:

- **Camera convention.** A synthetic panorama with direction encoded into colour
  shows the split samples the intended ray to within 1.1 degrees at all headings.
  Without this check a transposed convention still produces plausible-looking
  photos and a scrambled reconstruction.
- **View orientation.** Views at different headings from the same panorama are
  genuinely different real crops, confirmed by eye.
- **Depth encoding.** Stage 5 reads depth by reinterpreting uint16 bits as
  float16 (`load_16bit_png_depth`). WorldMirror's own PNG writer normalises to
  8-bit, which would destroy real depth, so `worldmirror_to_gs.py` re-encodes
  from the `.npy`. Roundtrip error is 2.6e-04 relative, which is float16
  rounding, and invalid zeros stay zero.
- **Camera inversion.** WorldMirror emits camera-to-world and stage 5 inverts a
  world-to-camera itself. Our inversion matches `numpy.linalg.inv` to 1e-14 over
  200 random poses and keeps determinant +1, so nothing mirrors.

Not verified, because it needs the GPU:

- WorldMirror has never been run here.
- Whether the reconstruction is actually good. That is the open question.

**flash-attn is optional now.** Upstream only had one fallback level: try
`flash_attn_interface` (v3), else import `flash_attn` (v2). If neither exists the
import itself raised, so a failed compile blocked the run. `patch_hyworld.py`
adds a third level using `torch.nn.functional.scaled_dot_product_attention`,
which needs no build. The transpose round-trip was checked to match the flash
output layout exactly. Slower and more memory-hungry, but it runs.

## The scaling constraint

`normalize_poses` (`hyworldmirror/models/utils/priors.py`) recentres each batch
independently into a unit cube, and returns the scale and translation only when
`return_stats=True`, which the inference path never asks for. So two separate
runs land in two unrelated coordinate frames.

This matters because memory grows with the square of the token count, and tokens
grow linearly with view count:

| Views | Tokens at 448px | Attention alone |
|---|---|---|
| 8 | 8.2k | ~2.2 GB |
| 16 | 16.4k | ~8.8 GB |
| 24 | 24.6k | ~19.8 GB |
| 32 | 32.8k | ~35 GB |

So a long avenue can't be one call, and can't be split into independent calls
either, because the chunks would not share a frame. Options, in order of effort:

1. **One call, enough cards.** Sequence parallelism (`--use_fsdp`, `sp_size`)
   splits tokens across GPUs rather than batching, so 24 views fits a G4 and 48
   needs two. This is the path of least code.
2. **Chunk with pose carry-over.** Feed overlapping views between chunks and use
   the overlap to solve the similarity transform, then merge. Real work, and
   nothing in the repo does it yet.

Start with one call at 16 views. That is four panoramas at four headings, roughly
50 m of avenue, and it answers the only question that matters: does real
multi-view beat one panorama's depth.

## View selection

Panoramas alternate sides of the avenue at about 13 m spacing, which gives useful
baseline for free. `worldmirror_probe.py` takes the first N in `t` order, so
consecutive runs walk down the avenue rather than jumping. Eight headings with
120 degree FOV per panorama means heavy overlap, which matching needs.

## Known gaps

- **No trajectory planning.** Stage 5's `pano_only` and `video_only` options take
  whatever views exist. There is no navmesh and no walk path through the splat.
- **Moving objects.** Cars and pedestrians differ between panoramas captured
  minutes apart. HY-World ran a distractor remover (`remove_distractors.py`) for
  the single panorama; nothing equivalent is applied across the set yet.
- **Sky.** WorldMirror has `--no_sky_mask` as an inference flag, and its own sky
  handling. Whether that is enough for the splat's sky band is untested.
- **Moving objects are not cleaned yet.** `clean_panos.py` handles this but SAM 3
  is optional and currently not run, so the first reconstruction will have cars
  and pedestrians baked in as ghosting. Everything else works without it.
- **Use `facebook/sam3`, not `facebook/sam3.1`.** Both are gated and both are
  readable with a token, but 3.1 has **no Transformers integration** — it ships
  only `sam3.1_multiplex.pt` with no `model.safetensors` and its model card says
  so explicitly. `remove_distractors.py` calls `Sam3Model.from_pretrained`, which
  needs the Transformers layout, so 3.1 would require Meta's own loader.
  `facebook/sam3` is the one that works unchanged (3.44 GB safetensors).
- **SAM 3 is wired but off.** `remove_distractors.py` reads `SAM_MODEL` and
  `HF_TOKEN` from `.env`, and `colab_setup.sh` pre-fetches the weights when a
  token is present. Nothing runs it unless you call `clean_panos.py --run`.
  Two version traps, both checked against the transformers source:
  transformers **4.x has no `sam3` module at all** (404 for both 4.57 and 4.58),
  so the old `>=4.57` floor installed a version that could not import
  `Sam3Model`. It first appears in 5.0. And there is **no `Sam3VideoModel` or
  `Sam3VideoProcessor` in any release**, even though `facebook/sam3`'s config
  declares `architectures: ["Sam3VideoModel"]`; loading it through `Sam3Model`
  is the supported path, since the config docstring says the video weights are a
  superset of the image-only ones and the type-mismatch warning is ignorable.
  `requirements-sam.txt` now floors at `>=5.0`, which HY-World's own
  `transformers==5.2.0` pin already satisfies.
- **Street View nadir is handled.** The camera vehicle's blur sits from v=0.70
  down; `worldmirror_probe.py` fills it before splitting.

## Precision

Neither model is quantized. Both run in **BF16**, chosen at load time:

| Model | Precision | Where |
|---|---|---|
| WorldMirror | BF16 weights, critical layers kept FP32 | `pipeline.py` `_wrap_model_fsdp`, with `--enable_bf16` |
| WorldStereo (if used) | BF16 transformer and VAE, FP32 text encoder | `worldstereo_wrapper.py` `_get_half_dtype` |
| UMT5 / CLIP | FP32, deliberately | `_load_aux` |

`video_gen.py` had a comment saying FP8 quantization happens inside
`init_wan_from_cfg`. That function does not exist in this checkout, and there is
no other `fp8` reference in `worldgen`, so it was stale. `patch_hyworld.py` now
corrects the comment to say the transformer loads BF16. Nothing is quantized.

WorldMirror's `--enable_bf16` keeps certain layers FP32 on purpose (`fc2`,
`oc2`, and anything in the critical set), because casting them collapses
reconstruction quality.

## Blackwell (G4) findings

**gsplat.** Upstream requires `torch>=2.7` specifically because "Blackwell
(sm_120) support needs PyTorch >=2.7". Our pin is 2.7.1, so that is satisfied.
The fork HY-World ships uses the same build path and inherits the arch list from
`TORCH_CUDA_ARCH_LIST`, which `colab_setup.sh` sets to `12.0` on a G4.

**CuPy is the real risk, but only on the old path — and it is now patched.**
`src/panorama_utils.py` used to do a hard `import cupy as cp` at module top with
no fallback, and `gen_gs_data.py` and `traj_generate.py` both import that module,
so on a build without sm_120 kernels it failed at import. `patch_hyworld.py` now
wraps the import and falls back to `scipy.sparse.linalg.lsmr`, the same solver on
CPU. Verified by blocking `cupy` with an import hook and solving a 2x2 system:
the fallback matched `numpy.linalg.solve` to float tolerance.

This does not affect the WorldMirror path: `worldrecon` contains no CuPy
reference at all.

**`torch.compile` on Blackwell.** `worldstereo_wrapper.py` compiles both the text
encoder and the VAE. TorchInductor on sm_120 is newer than on Ada, and a compile
failure here surfaces as a long hang followed by a fallback rather than a clean
error. It only matters if you go back to stages 1-3.

**No hardcoded architecture checks** worth worrying about: the only capability
test in the code is `>= 7` for fp16, which a G4 passes.

## Verified on A100

The setup now completes end to end on an A100-SXM4-40GB, which is `sm_80` and
takes the CUDA 12.6 / cu126 branch of `colab_setup.sh`. All of these import and
a real CUDA kernel ran:

```
torch gsplat pytorch3d recast utils3d moge rtree nerfview fused_ssim viser
flash_attn worldrecon          — no failures
gpu: NVIDIA A100-SXM4-40GB (8, 0)
```

**flash-attn builds on Ampere** (2.8.3.post2), which was the main thing that
could not be checked without a GPU. The SDPA fallback stays in place for
machines where it fails.

Took about 20 minutes with the Python deps already cached, and about 25 CU.

**spz does not build here.** It links the system `libzstd.a`, which Ubuntu ships
without `-fPIC`, so the shared object link fails with "relocation R_X86_64_PC32
cannot be used when making a shared object". `colab_setup.sh` now passes
`-lzstd` to the linker and treats the build as optional. Only affects
`--convert_to_spz`; PLY output is unaffected.

**A `set -e` trap cost a full run.** Blocks written as
`if ! import x; then install x; fi` still abort the script when the inner
install fails, because the failure is the last command in the block. Any build
inside such a block needs its own `|| echo` guard. The first attempt died at
`spz` and never reached gsplat, pytorch3d or recast.

## Cost note: do CPU work on a CPU runtime

Measured: splitting 21 segments into 2536 views took **8.3 minutes on the A100**,
costing 0.93 CU. The same work on Colab's CPU high-memory runtime is 0.26 CU/hr
versus the A100's 6.73, so it would have cost 0.036 CU — about 26x cheaper, and
it frees the GPU to run the model immediately instead of waiting.

Splitting is pure PIL/OpenCV and never touches CUDA. Any step that only reads and
writes images belongs on a CPU runtime: `prep_scenes.py`, `worldmirror_probe.py`,
`clean_panos.py` (once its model is loaded elsewhere), and the tarball packaging.
Only `infinisplat` itself needs the GPU.
