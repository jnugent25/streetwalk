# Streetwalk

Streetwalk takes a real place from Google Street View and turns that 360 photo into a scene you can walk through in a headset.

You pick a place on a map. The app downloads the Street View panorama for that spot, then a GPU fills in the street around it and trains a 3D Gaussian splat. The browser loads that splat with Spark and can open it in WebXR on a Quest.

## How a walk is made

1. **Find the panorama.** A place name goes through the Places API. A map click uses the latitude and longitude. The Map Tiles API returns the Street View tiles for that point, and those tiles are stitched into one equirectangular image, two pixels wide for every pixel of height.

2. **Clean the photo.** People, cars, and similar foreground objects can be masked out before generation. That step uses SAM. If SAM is unavailable, the panorama is used as it was stitched.

3. **Expand the street.** The stitched panorama is the input. HY-Pano is not used. [HY-World 2.0](https://github.com/Tencent-Hunyuan/HY-World-2.0) then runs five stages, written into `run.sh` by `pipeline.py`:

   - **Plan the walk.** WorldNav, with Qwen3-VL, proposes camera paths through the scene.
   - **Render the path.** Those paths are rendered as point-cloud views.
   - **Expand the street.** WorldStereo 2.0 paints the views the original panorama never saw.
   - **Build splat data.** Depth, normals, and cameras are saved for training.
   - **Train the splat.** A 3D Gaussian splat is trained and written as an `.spz` file.

4. **Look around.** `server.py` serves the page in `public/`. Spark draws the splat. Entering VR uses WebXR.

The local server always does the Street View stitch. The five GPU stages run only when `HYWORLD_ROOT` points at a checkout of HY-World 2.0. Otherwise the job stops at “scene ready” and leaves the panorama plus `run.sh`.

## Run it locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # set GOOGLE_API_KEY
python server.py
```

Open the HTTPS address the server prints. WebXR needs HTTPS.

`GOOGLE_API_KEY` needs the Map Tiles API and Places API (New). It stays in `.env`, which is not committed.

`colab_setup.sh` is for a fresh Colab GPU. It installs the CUDA 12.6 compiler that matches the PyTorch build, fills in the GLM headers gsplat needs, and avoids compiling CuPy from source.
