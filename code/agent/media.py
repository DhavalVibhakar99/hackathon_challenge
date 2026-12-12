"""Creative inspection: extracts timestamped frames from videos with ffmpeg and
asks a vision model to describe what a viewer sees (scene, product, people,
exact on-screen text, buttons, addresses). Results are cached per media file,
so each asset is looked at once per run regardless of how many cases use it."""
from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

from . import llm

CODE_DIR = Path(__file__).resolve().parents[1]
FRAME_DIR = CODE_DIR / "cache" / "frames"
DESC_DIR = CODE_DIR / "cache" / "media"

VISION_SYSTEM = (
    "You are a meticulous ad-creative analyst. Describe exactly what a viewer sees. "
    "Transcribe all visible text verbatim (headlines, captions, prices, addresses, store names, buttons, "
    "UI labels, legal lines). Note products (model, colour, quantity), people, settings, logos and any "
    "app/phone screens. Do not guess about things you cannot see."
)


def ffprobe_duration(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True).stdout.strip()
    return float(out or 0)


def has_audio(path: Path) -> bool:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip()
    return bool(out)


def _b64(p: Path) -> str:
    return base64.standard_b64encode(p.read_bytes()).decode()


def extract_frames(path: Path) -> list[tuple[float, Path]]:
    dur = ffprobe_duration(path)
    step = 0.5 if dur <= 16 else 1.0
    out_dir = FRAME_DIR / path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, t = [], 0.0
    while t < dur - 0.05:
        fp = out_dir / f"t{int(t * 1000):06d}.jpg"
        if not fp.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1",
                            "-vf", "scale=448:-2", "-q:v", "5", str(fp)], check=True)
        if fp.exists():
            frames.append((t, fp))
        t += step
    return frames


def _mmss(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


def _image_block(p: Path) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _b64(p)}}


def _prepare_still(path: Path) -> Path:
    """Downscale a still to <=1024px for the vision call."""
    out = FRAME_DIR / f"{path.stem}_still.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-vf", "scale='min(1024,iw)':-2",
                        "-q:v", "4", str(out)], check=True)
    return out


def describe_media(rel_path: str, dataset_dir: Path) -> dict:
    """Return a cached structured description of one media asset."""
    DESC_DIR.mkdir(parents=True, exist_ok=True)
    cache = DESC_DIR / (Path(rel_path).stem + ".json")
    if cache.exists():
        return json.loads(cache.read_text())
    path = dataset_dir / rel_path
    if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
        still = _prepare_still(path)
        w_h = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=width,height", "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip()
        prompt = ("Describe this ad image as JSON with keys: summary (2 sentences), visible_text (list of exact strings, "
                  "top to bottom), people, products (list), setting, layout (where key elements sit: top/middle/bottom, "
                  "with approximate % from the top), buttons_or_cta (list), addresses_or_locations (list), notable_details (list). "
                  "Return only JSON.")
        msg = llm.call([{"role": "user", "content": [_image_block(still), {"type": "text", "text": prompt}]}],
                       system=VISION_SYSTEM, model=llm.FAST_MODEL, max_tokens=1500, tag="vision_image")
        desc = llm.parse_json(llm.text_of(msg))
        desc = {"media_path": rel_path, "type": "image", "pixel_size": w_h, **desc}
    else:
        dur = ffprobe_duration(path)
        frames = extract_frames(path)
        timeline = []
        for i in range(0, len(frames), 36):
            chunk = frames[i:i + 36]
            content = []
            for t, fp in chunk:
                content.append({"type": "text", "text": f"Frame at {_mmss(t)} ({t:.1f}s)"})
                content.append(_image_block(fp))
            content.append({"type": "text", "text": (
                f"These are frames from a {dur:.1f}s video ad, in order, labelled with timestamps from the start of the video. "
                "Return JSON: {\"timeline\": [{\"start_s\": number, \"end_s\": number, \"visual\": str, \"on_screen_text\": [exact strings], "
                "\"product_or_ui\": str}], \"summary\": str}. Merge consecutive frames that show the same shot; "
                "end_s of a shot is the start of the next different shot. Be precise about when key text, products, "
                "app screens, prices or CTAs first appear. Return only JSON.")})
            msg = llm.call([{"role": "user", "content": content}], system=VISION_SYSTEM, model=llm.FAST_MODEL,
                           max_tokens=3000, tag="vision_video")
            part = llm.parse_json(llm.text_of(msg))
            timeline.extend(part.get("timeline", []))
            summary = part.get("summary", "")
        desc = {"media_path": rel_path, "type": "video", "duration_s": round(dur, 3), "has_audio_track": has_audio(path),
                "audio_note": "Audio was not transcribed; judgements rely on visuals and on-screen text.",
                "summary": summary, "timeline": timeline}
    cache.write_text(json.dumps(desc, indent=1, ensure_ascii=False))
    return desc


def describe_all(ds, workers: int = 4) -> dict:
    from concurrent.futures import ThreadPoolExecutor
    paths = sorted({a["media_path"] for a in ds.ads.values() if a["media_path"]})
    res = {}
    with ThreadPoolExecutor(workers) as ex:
        for p, d in zip(paths, ex.map(lambda p: _safe(p, ds.dir), paths)):
            res[p] = d
    return res


def _safe(p, d):
    try:
        return describe_media(p, d)
    except Exception as e:  # keep going; planner sees the failure
        return {"media_path": p, "error": str(e)}


# --------------------------------------------------------------------------- planner tool helpers
def window_frames(path: Path, start_s: float, end_s: float, max_frames: int = 6) -> list[tuple[float, Path]]:
    """Up to ``max_frames`` evenly spaced frames from [start_s, end_s] of a video (seconds
    from the start of the original file), extracted at 768px for legibility of on-screen text."""
    dur = ffprobe_duration(path)
    start_s = max(0.0, min(start_s, dur))
    end_s = max(start_s, min(end_s, dur - 0.05))
    n = max(1, min(max_frames, 12))
    times = [start_s] if n == 1 or end_s - start_s < 0.05 else \
        [start_s + i * (end_s - start_s) / (n - 1) for i in range(n)]
    out_dir = FRAME_DIR / path.stem / "window"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for t in times:
        fp = out_dir / f"t{int(t * 1000):06d}.jpg"
        if not fp.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1",
                            "-vf", "scale=768:-2", "-q:v", "4", str(fp)], check=True)
        if fp.exists():
            frames.append((t, fp))
    return frames


def cropped_still(path: Path, top_pct: float = 0.0, bottom_pct: float = 100.0) -> Path:
    """The still image limited to the band between top_pct and bottom_pct of its height
    (e.g. 0-76 = what survives a crop to the top 76%), downscaled to <=1024px wide."""
    top_pct, bottom_pct = max(0.0, top_pct), min(100.0, bottom_pct)
    out = FRAME_DIR / f"{path.stem}_crop_{int(top_pct)}_{int(bottom_pct)}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        h = (bottom_pct - top_pct) / 100.0
        y = top_pct / 100.0
        vf = f"crop=iw:ih*{h:.4f}:0:ih*{y:.4f},scale='min(1024,iw)':-2"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-vf", vf, "-q:v", "4", str(out)], check=True)
    return out


def image_block(p: Path) -> dict:
    return _image_block(p)


def mmss(t: float) -> str:
    return _mmss(t)
