# Narrow-view panorama experiment

`prepare_pano_rig_v3.py` builds the 24-view per-panorama layout described by SplatAnything: eight yaw positions at each of 0, -45 and +45 degrees pitch, with a 60-degree square field of view. It preserves each panorama's solved rigid pose, projects pixels using the original Street View heading, and writes calibrated OpenCV camera-to-world priors and nadir-validity masks. It expects the existing solved eight-heading rig in the same selected panorama order. The reference camera's crop order and relative rotations are checked, but users must verify the panorama IDs correspond to the solved inputs.

For the first four panoramas from the eight-panorama fixed-rig solve:

```sh
python prepare_pano_rig_v3.py --root scenes/champs-elysees \
  --solved scenes/champs-elysees/splatanything-pano24-98bc69afa2be/solved_rig_cameras.json \
  --out /tmp/pano24-four --panos 4 --start 110
```

The exact saved layout and priors are in the output scene directory. `modal_splatanything.py::prepare_pano24_masks_v2` preprocesses sky and nadir masks on CPU; `run_pano24` applies them at model resolution in `run_pano24_v3.py`. The adapter restores high-sky-fraction masks after the upstream loader's 95% guard, because sky-dominated upward crops are expected for this layout. Segmentation can still miss sky or remove genuine content, and moving vehicles are not masked.

The 96-view 756×756 run succeeded on A100 80 GB, using approximately 33.7 GiB peak memory and producing 11,046,912 Gaussians. Compared on the same 16 source views with sky and nadir masked, the prior four-pano 32-view scene scored masked L1 0.09510 and this scene 0.11346; lower is better. These are source views, not independent held-out views, and the runs differ in masks and slightly in camera solutions as well as crop layout. The new version also has visible road holes and some unmasked sky artifacts. It is not enabled as the default. `comparison.json`, the logs, metrics, and the scene PLY are saved with the output.

## Six-panorama coverage experiment

The same 24-crop rig was expanded from four to six panoramas, keeping the first 96 input cameras and their intrinsics identical. Run `c117dfd74cf5` covered about 46 m and generated 16,265,101 splats; A100 inference took 242 s. `run_pano24_v3.py` and its Modal wrapper now accept complete 24-view panorama groups rather than hard-coding 96 inputs.

On 16 source views from the original four panoramas, using the same sky/nadir masks, average masked L1 rose from 0.10380 to 0.10904 while strong-alpha coverage rose from 93.67% to 95.44%. These views were inputs to both reconstructions, not independent validation. Three midpoint renders show that large nadir-related road holes remain, with additional conflicting or ghosted vehicles in places. The extra inputs also extend the scene to new locations, so the overlap-only comparison does not measure the new area. The six-panorama reconstruction is experimental and does not replace the four-panorama default. Files and comparisons are in `scenes/champs-elysees/splatanything-pano24-six-c117dfd74cf5/`.

## Duplicated lamp investigation

For the lamp visible in panorama 2, heading crops 50 and 51 contain the same physical lamp. Exporting contributions per panorama before the built-in merge showed that both visible copies are already present in panorama 2 alone. The saved model depth maps are in a pre-normalization frame and must not be converted using the exported splat scale. An earlier estimate of a 0.17–0.28 m discrepancy was invalid and is withdrawn.

`probe_lamp_consensus.py` tests a manual one-object correction: for a marked image region of crop 51 it moves overlapping depths to the more centrally observed crop 50, keeping the rest of the inference inputs untouched. The midpoint render collapses the double lamp into one. This is a localized proof of concept, not a general fix; the marked region contains other content, confidence and occlusion reasoning are absent, and the more central depth is not automatically ground truth. At the crop-50 source view, L1 over a rectangular lamp region changed from 0.06121 to 0.06289; at crop 51, the changed edge region changed from 0.06883 to 0.07402. Source views were part of inference. Thus the visual improvement at one novel position comes with a slight measured source-view cost and needs multi-view validation before enabling it generally. Assets are in `scenes/champs-elysees/lamp-consensus/`.

## 12-heading SAM-masked experiment

Four original panoramas were processed with the existing SAM 3 segmenter, saving validity masks without inpainting. `prepare_pano_rig_v3.py --yaw-count 12` projects the panorama masks into 60-degree crops spaced 30 degrees apart, and combines them with the nadir mask. The 36 crops per panorama include 12 each at level and +/-45 degree pitch. Original image pixels are still supplied to the feed-forward model; the masks exclude corresponding output contributions, so masked objects may still influence its internal features. SAM missed some small pedestrians and stroller parts and masked parked cars too.

A fixed-rig SfM run used the 48 masked horizon crops, 12 headings, +/-3 neighbor directions, and all three adjacent panorama intervals. It registered 4/4 frames, with 2,076 sparse points and mean in-sample reprojection error 0.338 px; the earlier four-pano solve used different crops and masks and reported 415 points and 0.466 px, so these are not controlled or independent comparisons. A global alignment to the prior solved rig moved centers by 0.021–0.041 m, not a fresh GPS-quality measurement. The regenerated 144-view SplatAnything run `e93973bb5b89` used the updated cameras and validity masks, and produced 15,594,635 splats in 211.46 s on an A100.

On 16 matched source-photo views using the intersection of the old sky/nadir mask and the new SAM/nadir mask, the original result had masked L1 0.101591 and alpha coverage 0.936384; the new result had 0.100546 and 0.935564. Both models saw the photographs during inference; crop layout, masks and rig changed together. At one intermediate viewpoint, the lamp post appears mostly single rather than doubled; its sign retains duplicated detail. Masked cars and people leave gaps where background was never observed. Files and viewer are in `scenes/champs-elysees/splatanything-pano36-sam-e93973bb5b89/`.

A separate COLMAP stereo run on the new narrow crops used feature tracks to select source views from different panorama positions, allowed a minimum of one source panorama, and applied the SAM/nadir mask at fusion. This produced 204,363 fused points, but allows weaker two-view estimates and differs from the earlier strict experiment. Stereo's PatchMatch stage still sees original image pixels; masks are applied at fusion, not to its pairwise photometric cost. In the key level lamp view `cam03/frame0002`, the geometric depth map had only two valid pixels in x=730:830,y=170:730; one selected source positioned the lamp at the edge. A follow-up choosing `cam05/frame0003`, where the lamp is central, still produced only three pixels in that region. This does not establish dense lamp geometry, and the stereo output was not used to generate the new SplatAnything scene. Artifacts: `scenes/champs-elysees/sam-rig12-stereo/`.
