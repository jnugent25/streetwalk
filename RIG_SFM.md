# Experimental fixed-rig photogrammetry

This CPU prototype estimates one pose per panorama from cross-panorama SIFT matches. All crops in each panorama retain their known shared center, relative rotations, and calibrated pinhole intrinsics. Its output is sparse and is **not** a validated dense reconstruction.

Install `pycolmap==4.2.1` along with this project's existing NumPy, SciPy, Pillow, and OpenCV dependencies. Run with the exact original-resolution splitter cameras and views:

```sh
python rig_sfm.py --cameras /path/to/camera_params.json --images /path/to/images --out /path/to/new-empty-output --sky /path/to/sky_mask --valid-masks /path/to/valid_masks
```

The masks are optional. Sky masks are white for sky and black for other pixels; validity masks are white where image features may be used and black where excluded. Sky masks are resized using nearest-neighbor. Include moving-object masks in validity masks when available; nadir-only masks do not remove moving cars. COLMAP is configured to match crops from different panoramas, freeze relative rig transforms and focal lengths, and reconstruct with CPU SIFT. The output includes the COLMAP model and a report. `accepted: false` is deliberate: registration and low training reprojection error do not establish scene quality.

Export an experimental GPS-scale camera file only after inspecting registration and residuals:

```sh
python export_rig_sfm.py --model /path/to/output/sparse/0 --priors /path/to/camera_params.json --out /path/to/experimental-cameras.json --allow-unvalidated
python prepare_splatanything.py --images /path/to/images --cameras /path/to/experimental-cameras.json --out /path/to/new-v3-input
```

The exporter fits global orientation, position, and scale to the approximate GPS path. It does not adjust the recovered relative camera poses to GPS. Its current alignment assumes a predominantly horizontal path and the splitter's vertical axis. Cameras and sparse model depths remain experimental. Do **not** use the old WorldMirror depth maps with the new cameras; they are in a different reconstruction frame and have not been recalibrated.

For the four saved panoramas, a masked local run registered 32/32 views, with 415 sparse points and 0.466 px mean in-sample reprojection error. The approximate GPS alignment residual was 0.21–0.44 m per panorama. An exploratory check of different crop pairs has substantial outliers and overlapping image content, and is not a fully independent evaluation. The sparse point depth observations disagree with learned depth, but this comparison is not dense ground truth. No GPU scene or walking-view render has yet validated these cameras. `rig_sfm_diagnostics.py` is currently specific to the four-pano, eight-heading experiment and its saved 1328×768 images; it must not be used as a general quality gate.

`export_sparse_sfm_depth.py` can save metric z-depth only at triangulated observation pixels. It excludes low-parallax and high-reprojection-error tracks and writes zero for unknown depth. These files are sparse constraints, not complete depth maps and not currently connected to a trainer.
