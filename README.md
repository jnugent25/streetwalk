# Streetwalk

Streetwalk experiments with turning Street View panoramas into 3D Gaussian-splat scenes that can be explored on a screen or in a VR headset. The repository contains an early single-panorama web app and a separate, experimental multi-panorama reconstruction workflow. The latter is not yet integrated into the app as an automatic “choose a place and walk” pipeline.

## Multi-panorama reconstruction

The recent experiments use multiple nearby panoramas to reconstruct the same street. The workflow is assembled from scripts rather than a single end-to-end command:

1. Select adjacent panoramas from the same capture when possible. `worldmirror_probe.py` cuts calibrated views and creates camera priors from panorama headings and positions. Street View positions and headings between panoramas are approximate.
2. Optionally mask moving objects with the SAM workflow in `modal_sam_masks.py`. `prepare_pano_rig_v3.py` prepares crop images, camera matrices, and validity masks. Crops from one panorama share a camera position and have known relative directions.
3. Optionally estimate fixed-rig cameras with `rig_sfm.py` and inspect the result before using it. A low reprojection error does not by itself prove the cameras, scale, or dense geometry are correct.
4. The SplatAnything/InfiniSplat v3 experiments run on Modal. `modal_splatanything.py` prepares the environment and masks; `modal_shared_depth_probe.py` runs the shared-depth experiment. The latter selects a consistent crop depth for each ray within a panorama before generating splats. Different panoramas still produce separate estimates; this is not one globally fused depth map.
5. Review the splats from multiple positions. Source masks, approximate poses, occlusions, and inconsistent depth can leave gaps or duplicated geometry. Training and postprocessing have not consistently fixed these issues.

The Modal scripts require Modal setup, model weights, prepared inputs, and, for some masking workflows, access to the gated SAM model. The shared-depth run requests an A100 80 GB GPU and writes `gpu_metrics.csv`, including GPU utilization, memory-controller utilization, memory used, and power. Memory-controller utilization is not a direct measurement of theoretical bandwidth percentage. See [PANO24_EXPERIMENT.md](PANO24_EXPERIMENT.md), [RIG_SFM.md](RIG_SFM.md), and [SHARED_PANO_DEPTH_EXPERIMENT.md](SHARED_PANO_DEPTH_EXPERIMENT.md) for preparation details, measurements, and limitations.

## Viewing scenes

- **Desktop and Quest browser:** `quest_viewer/index.html` uses Spark to stream a prebuilt RAD level-of-detail hierarchy. `serve_quest_scene.py` serves it with HTTP byte-range support. The Quest preview targets fewer visible splats than the source contains; headset performance and appearance depend on the scene. See [QUEST_PREVIEW.md](QUEST_PREVIEW.md) for the existing USB forwarding setup.
- **Windows PC VR:** A local PLY can also be viewed with [RSR](https://github.com/warpgatelabs/RSR), a separate native Windows viewer using OpenXR and Meta Quest Link or Air Link. The Champs-Élysées scene was viewed this way on an RTX 3060. RSR’s `--scale` option can use the estimated metres-per-model-unit value from `make_pano_viewer_metadata.py`; starting height and orientation still need checking in the headset. Large scenes may need a smaller copy to fit available memory.
- **Sharpening:** `add_sharpen_preview.py` adds an optional screen-space sharpening pass to supported desktop viewer templates. It changes the rendered image, not the stored geometry or splats, and is not automatically applied in the native VR viewer. A local Kyoto sharpening preview was created under `scenes/`, which is ignored by Git.

Existing local experiments include a four-panorama Champs-Élysées shared-depth scene and an eight-panorama Kyoto Pontocho scene. The Kyoto source has 21,200,205 splats; a 9,000,000-splat sampled copy was made for a PC VR test. These counts describe source files, not guaranteed headset rendering performance. The `scenes/` directory, generated splats, downloaded panorama images, and scene-specific previews are excluded from Git and are not included in the GitHub repository.

## Early single-panorama app

The original `server.py` and `public/` app locate a panorama through Google’s APIs and prepare the older HY-World workflow described in [COLAB.md](COLAB.md). This path is separate from the multi-panorama experiments above. `pipeline.py` writes a run script for HY-World; the GPU stages require a configured `HYWORLD_ROOT`. Without it, the job stops after preparing the scene and script.

To run the local app:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # set GOOGLE_API_KEY
python server.py
```

The server prints its HTTPS address. The Google key needs the Map Tiles API and Places API (New); `.env` is ignored by Git. Immersive WebXR requires a secure context, such as trusted HTTPS or an appropriate localhost development setup.

## Checks

With the project’s local dependencies installed, run:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tests/test_geometry.py
```

The second command runs additional standalone geometry checks. GPU inference, real-scene geometry quality, and headset performance require separate validation.
