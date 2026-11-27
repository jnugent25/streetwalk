# Shared per-panorama depth experiment

Run `shared-2e015478d3ea`: 4 panos, 36 crops per panorama, using the same
rig, imagery, sky and dynamic masks as `e93973bb5b89`. The hook in
`probe_pano36_shared_depth.py` selects the most central valid crop at each
original crop ray, then substitutes that depth after SplatAnything's joint
normalization but before decoding Gaussian centers. Nearest-neighbor samples
avoid blending depths at discontinuities but do not guarantee correct edges.
The four panoramas remain separate estimates. No view or splat is intentionally
discarded by the hook; the normal decoder's existing filters and voxel merge
still run afterward.

25,346,355 valid source samples selected another crop. The voxel-merged result
has 9,735,518 Gaussians versus 15,594,635 in the original. This does not prove
better geometry: merging changes opacity/coverage and can collapse details.
The previous TSDF hybrid was also based on the original, not an input to this run.

Sixteen masked source-photo views were rendered at 512 px using identical poses,
intrinsics and masks. Input-photo L1 and alpha>0.9 coverage averaged:

| Scene | L1 | coverage |
| --- | ---: | ---: |
| Original 144-crop scene | 0.10147 | 0.93580 |
| TSDF-guided hybrid | 0.10271 | 0.93507 |
| Hard shared-depth candidate | 0.10898 | 0.90571 |

The candidate shows noticeable new gaps, including in the overview, so it is
not a clear overall improvement. Its lamp midpoint image differs; it should be
judged alongside the hybrid, not treated as ground truth. The metrics are
input-view checks, since all photos were used for initial inference. Images and
full scores: `scenes/champs-elysees/shared-depth-2e015478d3ea/comparison`.
The viewer is served locally on port 8781; the hybrid remains on port 8780.

Synthetic tests in the Modal job check deterministic same-pose owner selection
and preservation of invalid pixels. The GPU capture and comparison finished;
Modal reported no active containers. GPU telemetry is saved in the scene folder.
