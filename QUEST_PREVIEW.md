# Garden trail Quest preview

The input has 19,084,975 Gaussians. `gaussians-lod.rad` is a 454 MiB Spark
2.4.0 streaming hierarchy generated with `build-lod --quick --csplat --rad`.
Its 27,589,148 nodes include the original leaf splats and coarser levels; that
is not a count of independent original splats. The Quest viewer targets
500,000 drawn splats with a maximum 2,097,152-splat paging pool. Actual speed,
memory use, and visual quality must be measured on a headset.

The viewer is `quest_viewer/index.html`; the scene-specific copy is in
`scenes/garden-of-the-gods/shared-depth-eight-b0ac66714606/quest/`.
It uses the same normalized scene frame and metric scale as the desktop viewer,
with approximate metadata-derived camera positions. Sky artifacts, gaps,
and uncertain geometry from the reconstruction remain. The desktop's
screen-space sharpening pass is not applied in this XR viewer.

Run the byte-range server (local-only by default):

```sh
.venv/bin/python serve_quest_scene.py --directory scenes/garden-of-the-gods/shared-depth-eight-b0ac66714606/quest --host 127.0.0.1 --port 8783
```

With Quest developer mode and USB debugging enabled, connect and authorize the
headset, then forward the port using Android platform tools:

```sh
adb devices
adb reverse tcp:8783 tcp:8783
```

In Meta Quest Browser, open `http://localhost:8783/` and select the VR button.
The forwarding makes `localhost` refer to the Mac server for this port; Quest
Browser treats localhost as a secure development origin for WebXR. The
forwarding can be removed with `adb reverse --remove tcp:8783`. Keep the Mac
awake and the server running. USB authorization is a headset-side action.

For a non-USB path, immersive WebXR requires a trusted HTTPS origin. Plain LAN
HTTP may display the 2D page but cannot be assumed to enable VR.
