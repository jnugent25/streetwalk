# Spherical depth and TSDF experiment

Four panoramas, 36 model crops per panorama, using the same masked images and
rig as `splatanything-pano36-sam-e93973bb5b89`. V3 normalized camera-space Z,
camera-to-world poses, intrinsics and masks were captured together during
`depth-316fd83b9197`, avoiding the incompatible raw-depth export scale.
The original result is unchanged.

`spherical_depth.py` reprojects same-center crops to radial distance on a
512 x 1024 sphere, saving median and most-central estimates, support and MAD.
Same-center crop agreement is not independent evidence of correct depth.
Approximately 29–38% of each full sphere had valid samples after source/sky
masking, including intentionally excluded sky and nadir. Results are in
`scenes/champs-elysees/spherical-depth-316fd83b9197`.

`spherical_depth_compare.py` projects depth to each neighboring panorama. For
median maps the median absolute differences among comparable projected samples
were approximately 0.58–1.03 m across directed pairs. These are **not** measured
ground-truth errors: they include occlusions, pose and sampling errors, dynamic
objects, and bias. Its nearer-surface category is only a possible occlusion.
The scale 10.468187753441827 m/unit is derived from the corresponding metric
rig; the capture's first camera matches the original export.

Two exploratory surfaces were created. The first is a colored surfel initializer
with 10 cm voxel averaging, not a TSDF. The second is an Open3D scalable TSDF
integrating the spherical median depths from every other crop in each pitch ring,
at 378 x 378, 10 cm voxels, 30 cm truncation and 45 m maximum depth. Its mesh has
1,458,407 vertices and 2,390,595 triangles. Its preview converts TSDF surface
points into fixed-size splats; it is not PanoGS optimization or its full method.
The TSDF and surfel previews have holes and are visibly blurrier than the
existing v3 scene; neither has demonstrated improvement in lamp geometry or
held-out view quality. Do not replace the existing scene with either.

`capture_normalized_depth.py`, `modal_capture_depth.py`, `spherical_depth.py`,
`spherical_depth_compare.py`, `spherical_surface_splats.py`, and
`tsdf_panorama_fusion.py` are research tools, not integrated into production.
The A100 inference took 210.93 s, peak recorded VRAM 45,495 MiB; telemetry is
stored with the Modal run. Modal reported no active containers afterward.
