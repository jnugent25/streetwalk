# WorldMirror path

Build the splat from real Street View panoramas instead of generating the street.
This replaces the five HY-World stages, which build their point cloud from the
depth of one panorama and invent everything beyond it.

## Pipeline

```bash
# 0. Moving objects (SAM 3, GPU, optional). Writes panos/ and masks/ (0 = removed).
python3 clean_panos.py --scene scenes/champs-elysees --out /tmp/clean --run

# 1. Split panoramas into perspective views with known camera priors (CPU, local).
#    Uses <root>/masks automatically when clean_panos has run.
python3 worldmirror_probe.py --root /tmp/clean --out prep/champs-elysees --panos 40

# 2. Chunked reconstruction (GPU, Colab). Windows of 24 views, overlapping by 8.
python3 worldmirror_chunks.py --seg prep/champs-elysees --out chunked \
    --window 24 --step 16 --long-side 704

# 3. Convert the merged scene for stage 5 and the refine/render tools (CPU, local).
python3 worldmirror_to_gs.py --src chunked/merged \
    --images prep/champs-elysees/images --dst gs_data
```

For a single window, skip step 2 and run `worldrecon.pipeline` directly on the
probe's images, then convert with `--src <raw output>`.

`--only-windows 0` runs and merges just the listed windows, for a quick check.

## What each step does

| Script | Runs on | Does |
|---|---|---|
| `clean_panos.py` | GPU (SAM 3) | Finds cars and people, writes masks and inpainted panoramas |
| `worldmirror_probe.py` | CPU | Splits panoramas into views. Writes `images/`, `camera_params.json`, `masks/` (views only where a mask removed something), `manifest.json` |
| `worldmirror_chunks.py` | GPU, then CPU | Runs WorldMirror per window, aligns windows in one frame, merges views |
| `worldmirror_to_gs.py` | CPU | Writes the stage-5 folder: images, 16-bit depth, normals, `cameras.json`, `cameras.npz`, `points.ply` |
| `geometry.py` | (library) | Alignment, unprojection, depth-edge filter, PLY writer. Shared by the three scripts above |

## How the windows are joined

WorldMirror's output for one window is consistent inside that window, but its
frame is set per call, so windows do not share coordinates. Each window is
placed by a similarity transform (scale, rotation, translation):

1. **Between neighbours.** Consecutive windows share views. For a shared view,
   the same pixel unprojected in both windows is the same surface, which gives
   dense correspondences. The two camera centres of that view are added too.
   A trimmed Umeyama fit (dropping the worst 30% of pairs, repeated) gives the
   transform.
2. **To the real world.** The first window is anchored to the capture priors
   (camera centres plus camera axes, so rotation is fully determined on a
   straight street). The merged scene is then in metres.
3. **Merge.** Each view contributes once, from the window where it is furthest
   from an edge. Its points are unprojected from its own depth.

The merge reports **drift**: the distance between each merged camera centre and
its prior. Error grows along the chain, so the last view is the one to watch.

## What the merged cloud excludes

- **Moving objects.** Where a mask removed a car or pedestrian, the depth is
  zeroed, so no geometry is built from the inpainted patch. The colour image
  keeps the inpainting; only the geometry is dropped.
- **Flying pixels.** Pixels where the depth jumps by more than 5% between
  neighbours are dropped on both sides of the jump. These sit on object edges
  and otherwise appear as ghost points between foreground and background.
- **Out-of-range depth.** Depths float16 cannot store (above 65000) count as
  invalid. The 16-bit depth PNG format cannot hold them.

## Verified

Without a GPU (`tests/test_geometry.py`, all pass):

- Umeyama recovers an exact similarity to 1e-14.
- Trimmed fit holds with 15% gross outliers (plain least squares does not).
- Depth-edge filter removes a step and keeps a flat plane.
- float16 depth range: out-of-range values read back as invalid, not inf.
- Seed `points.ply` round-trips exactly (positions and colours).
- Split centre samples the forward ray. This is self-consistency with the
  split's own equirect mapping. It does **not** prove the heading convention
  matches Street View; that needs a known landmark in a real panorama.
- Mask splitting stays binary.
- Corridor pair alignment recovers a known transform to 1e-13.

Without a GPU, on synthetic windows: the merge and converter run end to end,
the moving-object mask removes depth in the masked view only, and
`cameras.npz` has the shape refine and render expect.

On real panoramas (CPU): `worldmirror_probe.py` packs two adjacent Champs
panoramas into 8 views with the expected shapes, and a synthetic mask
produces mask files with values 0 and 255.

**Not verified.** WorldMirror has not been run in this version of the code.
Whether the windows line up on the real street, how far drift grows, and
whether the viewer shows the scene the right way up are all open until the
first real GPU run.

## Coordinates

Camera poses are camera-to-world, OpenCV axes (+x right, +y down, +z forward).
The splitter uses each panorama's heading to map compass directions into its
pixels. Previously it used heading for the camera pose but not for the image,
so the image and pose disagreed. A check on matching landmarks in four adjacent
Champs panoramas found lower epipolar error with the heading-aware mapping. The
exact convention and the improvement to the final splat still need visual and
GPU validation; regenerate existing views before running a new reconstruction.
Stage 5 reads world-to-camera, and `worldmirror_to_gs.py` inverts it and checks
the rotation is proper (determinant +1). The viewer's up axis is a separate
question: WorldMirror's frame is y-down, and SPAG4d needs to flip its output.
If the splat shows upside down in the headset, that is the first thing to check.

The Modal run saves `camera_diagnostics.json` before training. It aligns the
predicted camera centres to the capture priors and measures disagreement among
views from the same panorama. The default gate stops training when their median
spread exceeds 5 m, or their median relative-rotation error exceeds 1 degree.
These are heuristics rather than a visual-quality guarantee. The four-pano
run passed the position check but had a 1.99-degree median rotation error.
Adjust with `--max-camera-spread-m` and `--max-camera-rotation-deg`; set either
to 0 to disable that check. A single panorama has no metric baseline, so a
single-panorama run needs the position gate disabled.

## Known limits

- **Drift** along long streets is measured, not corrected. If it is large,
  anchor every window to the priors instead of only the first.
- **Priors are approximate.** The Street View positions carry GPS-level error,
  which the anchor and the drift figure both inherit.
- **Far field.** Stereo cannot place mountains from a 10 m baseline (depth error
  at 3.7 km is larger than the distance). Use this path for streets, not
  landscapes.
- **Two headings** per panorama (the Champs prep as first built) leave the side
  facades at grazing angles. The default is now four.
- **No trajectory planning**: the splat has no walk path. Stage 5's
  `pano_only` and `video_only` options take whatever views exist.
- **Use `facebook/sam3`**, not `facebook/sam3.1`. The 3.1 checkpoint has no
  Transformers layout, so `remove_distractors.py` cannot load it.
- **flash-attn is optional.** `patch_hyworld.py` adds a PyTorch SDPA fallback.
- **Colab only** for the run step: the chunk script hardcodes `/content` paths
  for the HY-World checkout and the Hugging Face cache (`--wm-root`, `--hf-home`).
- **Precision.** WorldMirror runs in BF16 (`--enable_bf16`), with some layers
  kept FP32 on purpose. Nothing is quantized.

### Reconstruction quality safeguards

The Modal converter writes separate `rgb_masks`: these exclude artificial or
inpainted pixels from RGB supervision, without treating missing sky depth as an
invalid sky color. `patch_trainer_rgb_masks.py` patches the pinned trainer at
runtime, so its color loss uses those masks and validation no longer blacks out
all pixels without depth. The next run holds out every seventh view, giving a
small run more than one validation image. Metrics and renders from older runs
are not directly comparable because the old validation renderer masked depth.

`worldmirror_to_gs.py --seed-wedge-headings 8` is an **experimental** way to
seed a single central angular wedge from each of eight same-panorama views; all
images and depth supervision remain available during training. This may reduce
duplicated seeds but is not a depth-consistency correction and has not been
validated in a trained run. Camera constraint experiments and reprojection
measurements are in `camera_constraint_probe.py`; constrained cameras are not
used automatically for training. Sky has no seed depth in this pipeline, so
sky appearance remains unresolved.

Two further local experiments are intentionally not wired into Modal training:

- `panorama_depth_consensus.py` reprojects depths between rigid views from the
  same panorama and takes a per-ray median, excluding sky. On the saved four-pano
  run it improved cross-pano median depth error in the first pair (6.1% to 5.6%)
  but worsened the other two (7.1% to 8.2%, 7.6% to 8.0%), so do not treat it
  as a validated fix for cross-panorama geometry.
- `make_sky_shell.py` creates a synthetic-radius `sky_points.ply` from one
  panorama's sky masks. It can populate HY-World's existing sky-point input,
  but the radius and single-panorama appearance are approximations, and the
  effect on trainer normalization and the rendered scene is not yet tested.

`refine_panorama_poses.py` fits a bounded rigid pose correction per panorama
using cross-panorama feature reprojections, while preserving exact within-pano
camera geometry. It writes a candidate camera file only if its held-out feature
checks pass for each neighboring panorama pair. These checks prefilter matches
against the starting cameras and do not establish surface or rendered quality.
`worldmirror_to_gs.py --camera-override <file>` accepts this experimental
model-frame, depth-resolution camera file for a separate candidate conversion.
The pinned trainer patch excludes sky points when choosing scene orientation,
so a distant experimental sky shell does not dominate that normalization.
Neither the refined cameras nor the sky shell is enabled automatically in Modal;
they need a trained render and visual evaluation first.

`depth_consistency_diagnostics.py` measures dense, model-dependent depth
agreement for matching view directions in neighboring panoramas, excluding sky
and depth edges. It is not a ground-truth measurement of panorama overlap:
occlusions, matching cameras, and predicted depth all affect the output.
In the saved four-pano scene, pose refinement improved the median depth error
for the first two neighboring pairs but worsened the third; the median across
view directions of the 90th-percentile error also rose for all three pairs.
This means the candidate must not be considered a proven quality fix.

`refine_depth_scales.py` experimentally fits one depth scale per panorama with
held-out checks and refuses to export corrected maps if those checks fail. On
the saved scene it reduced median held-out depth error (2.94% to 2.11%) but
raised the 90th-percentile error (6.94% to 7.64%), so it rejected the change.

`triangulate_depth_calibration.py` compares predicted depths with sparse
feature triangulation using the reconstructed panorama camera poses. It can fit
per-panorama or direction-dependent correction factors and exports corrected
maps only when every panorama passes held-out checks. On the saved scene, both
variants reduced typical errors but increased some 90th-percentile errors;
neither was accepted. The triangulation uses camera poses refined from the same
photographs, so the feature split is not fully independent ground truth.

### Alternative reconstruction paths

`da3_reconstruct.py` is an experimental adapter for panoramic-da3 commit
`14e11436922a7e9f1c82a9b3fd9b7ae9949e9bcf` (which pins DA3 commit
`41736238f5bced4debf3f2a12375d2466874866d`). It passes file paths to the
upstream loader, exports the upstream snapped world-to-camera matrices and
processed RGB/depth/intrinsics in matching order, and checks consensus. It
produces RGB and depth supervision, **no normals, no sky segmentation and no
moving-object masks**. Use `--depth_loss` without `--normal_loss` if testing;
this adapter has mock/synthetic tests only and has not completed a real DA3
inference or training run.

`prepare_splatanything.py` converts the splitter's matching images and
calibration to SplatAnything v3's pose-mode input layout, with image-stem camera
IDs. The 32-view saved run passed SplatAnything's own camera-format validator.
This does not validate GPS positions or absolute heading. SplatAnything's
exported depth NPY and Gaussian cloud have different scales; do not feed its
raw depth to the existing trainer as if they share units. SplatAnything has not
been run on this scene.
