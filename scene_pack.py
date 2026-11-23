"""Turn a Google Street View 360 into the scene folder HY-World expects.

HY-Pano is not used. The stitched Street View panorama is the stage-1 input:
`<scene>/panorama.png`.
"""

import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
import extract_tiles  # noqa: E402


def _is_latlng(query: str) -> bool:
    parts = [part.strip() for part in query.split(",")]
    if len(parts) != 2:
        return False
    return all(part.replace(".", "").replace("-", "").isdigit() for part in parts)


def locate(query: str) -> tuple[str, dict]:
    if not extract_tiles.API_KEY:
        raise RuntimeError("Set GOOGLE_API_KEY in .env")
    session = extract_tiles._session()
    pano_id = None
    if "google.com/maps" in query or "goo.gl" in query:
        pano_id = extract_tiles._parse_pano_id_from_url(query)

    if pano_id:
        selected = extract_tiles._metadata(session, pano_id)
        if not selected:
            raise RuntimeError("pano not found")
    elif _is_latlng(query):
        lat_s, lng_s = query.split(",")
        panos = extract_tiles.discover(float(lat_s), float(lng_s), session)
        if not panos:
            raise RuntimeError("no panoramas found")
        selected = extract_tiles.pick_best(panos, session)
    else:
        place = extract_tiles.find_place(query)
        if not place:
            raise RuntimeError("place not found")
        loc = place["location"]
        panos = extract_tiles.discover(loc["latitude"], loc["longitude"], session)
        if not panos:
            raise RuntimeError("no panoramas found")
        selected = extract_tiles.pick_best(panos, session)

    if not selected:
        raise RuntimeError("no usable panorama found")
    return session, selected


def pack(query: str, scene_dir: Path, zoom: int = 2, on_status=None) -> dict:
    session, selected = locate(query)
    image = extract_tiles.stitch(selected["panoId"], session, zoom=zoom)
    image = _equirect(image)
    if on_status:
        on_status("removing cars and people")
    from remove_distractors import clean

    image, mask = clean(image)
    scene_dir.mkdir(parents=True, exist_ok=True)
    image.save(scene_dir / "panorama.png")
    mask.save(scene_dir / "mask.png")
    info = {
        "source": "google-street-view",
        "query": query,
        "panoId": selected.get("panoId"),
        "date": selected.get("date"),
        "copyright": selected.get("copyright"),
        "imageWidth": image.size[0],
        "imageHeight": image.size[1],
        "lat": (selected.get("pose") or {}).get("lat") or selected.get("lat"),
        "lng": (selected.get("pose") or {}).get("lng") or selected.get("lng"),
    }
    (scene_dir / "meta_info.json").write_text(json.dumps(info, indent=2))
    return info


def _equirect(image: Image.Image) -> Image.Image:
    """Street View tiles are already 2:1. Crop a stray extra row if the stitch padded one."""
    width, height = image.size
    target_h = width // 2
    if height > target_h:
        image = image.crop((0, 0, width, target_h))
    return image


if __name__ == "__main__":
    import os

    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
    extract_tiles.API_KEY = os.environ.get("GOOGLE_API_KEY")
    query = " ".join(sys.argv[1:]) or sys.exit("usage: python scene_pack.py <place or lat,lng>")
    out = Path("scenes") / "manual"
    info = pack(query, out)
    from pipeline import write_run_script

    script = write_run_script(out, out / "result", nproc=1)
    print(json.dumps(info, indent=2))
    print(script)
