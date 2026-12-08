#!/usr/bin/env python3
"""Collect videos for one or more TikTok HASHTAGS, download them, and
transcribe with faster-whisper - using the PRE-ZENDRIVER pytok (0.0.1,
Playwright/patchright backend), which enumerates AND downloads without an
account pool.

  1. pytok enumerates each hashtag's videos (api.hashtag(name).videos(count)),
     collecting metadata only.
  2. a SECOND, FRESH pytok session downloads those ids one by one
     (api.video(id=...) -> info() -> bytes()) into <root>/<hashtag>/videos/.
     The two-session split matters: fetching bytes straight off the
     hashtag-yielded Video object mid-iteration gets 403 Forbidden from
     TikTok's CDN on most videos, while the id-based fetch from a clean
     session goes through.
  3. faster-whisper (large-v3) transcribes each download.

Results go to one JSON file per hashtag, <hashtag>_transcriptions.json, an
array with one object per video:

    {
      "video_id": "7123456789012345678",
      "url": "https://www.tiktok.com/@user/video/7123456789012345678",
      "length_sec": 84,
      "user": "user",
      "scraped_hashtag": "romania",
      "hashtags": ["romania", "stiri", "fyp"],
      "creation_date": "2026-07-14 09:31:02",
      "sound_id": "7123...",
      "sound_title": "original sound",
      "transcription": "..."
    }

"hashtags" are the tags used in the video's own description (TikTok returns
them pre-parsed in textExtra), which is a superset of - and generally differs
from - the "scraped_hashtag" the video was found under. "creation_date" and
"sound_id" are kept because the coordination analysis builds its temporal and
song networks from them.

faster-whisper is imported lazily, inside load_whisper(), so that
--download_only still runs in an image that has pytok but no ASR stack (which
is the case for the current pytok.sif).

Requires the pre-zendriver pytok (no accounts, no login):
    pip install "git+https://github.com/MEOMcGill/pytok.git@4c3bf44d4b912ae0d66fa69c72591be465f4c3d1"
    python -m patchright install chromium
    pip install faster-whisper
    (ffmpeg/ffprobe must be on PATH)

Usage:
    python download.py --hashtags romania --count 25
    python download.py --hashtags romania,alegeri,drona --count 50 --download_only
    python download.py --hashtags romania --headless --out_dir results
"""

import argparse
import asyncio
import json
import random
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from pytok.tiktok import PyTok

# Fallback for descriptions where TikTok didn't return a parsed textExtra.
HASHTAG_RE = re.compile(r"#([^\s#]+)")


def parse_hashtags(data):
    """Every hashtag used in the video's description.

    TikTok normally returns them pre-parsed in textExtra - the same field
    pytok's own utils.extract_video_features reads. "challenges" carries the
    same tags on some responses, and scanning the raw description is the last
    resort when neither is present.
    """
    tags = [e["hashtagName"] for e in (data.get("textExtra") or [])
            if e.get("hashtagName")]
    if not tags:
        tags = [c["title"] for c in (data.get("challenges") or []) if c.get("title")]
    if not tags:
        tags = HASHTAG_RE.findall(data.get("desc") or "")

    seen, unique = set(), []
    for tag in tags:
        key = tag.lower()
        if key not in seen:
            seen.add(key)
            unique.append(tag)
    return unique


def probe_duration(path):
    """Video length in whole seconds via ffprobe, or None if it fails."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            check=True, capture_output=True,
        )
        return round(float(out.stdout.decode().strip()))
    except (subprocess.CalledProcessError, ValueError, FileNotFoundError):
        return None


def build_record(video_id, author, info, scraped_hashtag):
    """One output object, built from a pytok Video's raw item dict."""
    create_time_raw = info.get("createTime")
    create_date = (
        datetime.fromtimestamp(int(create_time_raw), tz=timezone.utc)
        .strftime("%Y-%m-%d %H:%M:%S")
        if create_time_raw else ""
    )
    music = info.get("music") or {}
    duration = (info.get("video") or {}).get("duration")

    return {
        "video_id": video_id,
        "url": (f"https://www.tiktok.com/@{author}/video/{video_id}"
                if author else None),
        "length_sec": int(duration) if isinstance(duration, (int, float)) else None,
        "user": author or None,
        "scraped_hashtag": scraped_hashtag,
        "hashtags": parse_hashtags(info),
        "creation_date": create_date,
        "sound_id": music.get("id"),
        "sound_title": music.get("title"),
        "transcription": None,
        # local mp4 path; kept out of the JSON by write_json()
        "path": None,
    }


def write_json(out_path, records):
    """Serialize the records, dropping the internal 'path' field.

    ensure_ascii=False so Romanian diacritics stay readable in the file.
    """
    payload = [{k: v for k, v in r.items() if k != "path"} for r in records]
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


async def enumerate_hashtags(args, hashtags):
    """Phase 1: enumerate each hashtag's videos, collecting metadata only.

    No downloading happens here on purpose - see download_records()."""
    all_rows = {}
    async with PyTok(request_delay=args.request_delay,
                     headless=args.headless,
                     manual_captcha_solves=False) as api:
        for h in hashtags:
            print(f"[collect] scraping up to {args.count} videos for #{h}...")
            rows = []
            # TikTok's paginated hashtag feed overlaps between pages, so the
            # same id can be yielded more than once. Without this, a duplicate
            # is transcribed twice, deleted twice (the second delete fails),
            # and its claims are extracted twice.
            seen, n_dup = set(), 0
            try:
                hashtag = api.hashtag(name=h)
                async for video in hashtag.videos(count=args.count):
                    # pytok's videos(count=) over-yields a full scraped page.
                    if len(rows) >= args.count:
                        break
                    try:
                        info = await video.info()
                    except Exception as e:  # noqa: BLE001
                        print(f"[skip] info failed: {e}")
                        continue

                    vid = getattr(video, "id", None) or info.get("id")
                    author = (getattr(video, "username", None)
                              or (info.get("author") or {}).get("uniqueId"))
                    if not vid:
                        print("[skip] could not resolve a video id")
                        continue
                    if str(vid) in seen:
                        n_dup += 1
                        continue
                    seen.add(str(vid))

                    rows.append(build_record(str(vid), author or "", info, h))
            except Exception as e:  # noqa: BLE001
                print(f"[hashtag-fail] #{h}: {e}")

            all_rows[h] = rows
            print(f"[collect] #{h}: {len(rows)} videos enumerated"
                  + (f" ({n_dup} duplicates skipped)" if n_dup else ""))
            await asyncio.sleep(args.sleep * 2 if args.sleep else 3)
    return all_rows


async def download_records(args, all_rows, videos_dirs):
    """Phase 2: download every enumerated id in a FRESH PyTok session, the way
    try_pytok_download.py does it - api.video(id=...) -> info() -> bytes().

    This id-based fetch from a clean session is what gets past TikTok's CDN.
    Downloading straight off the hashtag-yielded Video object mid-iteration
    (which is what this script used to do) gets 403 Forbidden on most videos.
    Sets record["path"] in place for everything that lands."""
    async with PyTok(request_delay=args.request_delay,
                     headless=args.headless,
                     manual_captcha_solves=False) as api:
        for h, rows in all_rows.items():
            videos_dir = videos_dirs[h]
            for record in rows:
                vid = record["video_id"]
                out_path = videos_dir / f"{vid}.mp4"

                if out_path.exists() and out_path.stat().st_size > 1000:
                    print(f"[have-file] {out_path.name} already downloaded, reusing.")
                    record["path"] = out_path
                    continue

                try:
                    video = api.video(id=vid)
                    await video.info()
                    data = await video.bytes()
                    out_path.write_bytes(data)
                    record["path"] = out_path
                    print(f"[downloaded] {out_path.name} ({len(data)/1e6:.1f} MB)")
                except Exception as e:  # noqa: BLE001
                    print(f"[download-fail] {vid}: {e}")

                if args.sleep:
                    await asyncio.sleep(random.uniform(args.sleep, args.sleep + 7))
    return all_rows


async def collect_and_download(args, videos_dirs, hashtags):
    """Enumerate every hashtag, then download the resulting ids from a fresh
    session. Returns {hashtag: [record, ...]}."""
    all_rows = await enumerate_hashtags(args, hashtags)
    if not any(all_rows.values()):
        return all_rows
    return await download_records(args, all_rows, videos_dirs)


def load_whisper(args):
    """faster-whisper runner. Imported here, not at module level, so that
    --download_only works in an image without the ASR stack."""
    from faster_whisper import WhisperModel

    model = WhisperModel(args.whisper_model, device=args.device,
                         compute_type=args.compute_type)

    def run(video_path):
        # faster-whisper reads the mp4 directly via ffmpeg - no wav extraction.
        segments, _ = model.transcribe(
            str(video_path), language=args.language,
            beam_size=5, vad_filter=True,
        )
        return " ".join(seg.text.strip() for seg in segments)

    return run


def is_real_transcript(value):
    """A transcript counts as real unless it's an error marker. An empty string
    is real: that's a clip Whisper's VAD found no speech in."""
    return value is not None and not str(value).startswith("[Error")


def transcribe_video(video_path, run_whisper):
    """Transcribe one downloaded file, capturing failures into the field."""
    try:
        return run_whisper(video_path)
    except Exception as e:  # noqa: BLE001 - keep going on the next video
        print(f"[error] whisper on {video_path.name}: {e}")
        return f"[Error: {e}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hashtags", required=True,
                    help="hashtag name(s), no leading '#'. Separated by a single "
                         "comma. Ex: --hashtags romania,alegeri,drona")
    ap.add_argument("--count", type=int, default=25,
                    help="max number of videos to collect per hashtag")
    ap.add_argument("--root", default="dataset_export")
    ap.add_argument("--out_dir", default=".",
                    help="directory for the <hashtag>_transcriptions.json files")
    ap.add_argument("--download_only", action="store_true",
                    help="collect + download only, skip transcription (implies "
                         "the mp4s are kept, since nothing has been transcribed yet)")
    ap.add_argument("--keep_videos", action="store_true",
                    help="keep the mp4s after transcription instead of deleting "
                         "them (they are deleted by default: the transcript is "
                         "what the analysis needs, and disk is the binding limit)")
    # pytok / browser
    ap.add_argument("--request_delay", type=int, default=3,
                    help="seconds pytok waits before each request")
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="extra seconds to wait between videos")
    ap.add_argument("--headless", action="store_true",
                    help="run the browser headless (default: headed)")
    # whisper
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--whisper_model", default="large-v3")
    ap.add_argument("--compute_type", default="int8",
                    help="int8 (cpu) / float16 (gpu) / float32")
    ap.add_argument("--language", default="ro")
    args = ap.parse_args()

    hashtags = [h.strip().lstrip("#") for h in args.hashtags.split(",") if h.strip()]
    if not hashtags:
        ap.error("--hashtags is empty")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    videos_dirs, out_jsons = {}, {}
    for h in hashtags:
        videos_dir = Path(args.root) / h / "videos"
        videos_dir.mkdir(parents=True, exist_ok=True)
        videos_dirs[h] = videos_dir
        out_jsons[h] = out_dir / f"{h}_transcriptions.json"

    # --- 1. collect + download (pytok / browser phase) ---
    rows = asyncio.run(collect_and_download(args, videos_dirs, hashtags))

    downloaded = {}
    for h in hashtags:
        downloaded[h] = [r for r in rows[h] if r["path"] is not None]
        print(f"[collect] #{h}: {len(rows[h])} videos found, "
              f"{len(downloaded[h])} downloaded")

        # TikTok doesn't always return a duration; measure the file we just got.
        for record in downloaded[h]:
            if record["length_sec"] is None:
                record["length_sec"] = probe_duration(record["path"])

        # Persist metadata before the slow part, so a crash during
        # transcription still leaves a usable file.
        write_json(out_jsons[h], rows[h])

    if args.download_only:
        for h in hashtags:
            print(f"Videos: {videos_dirs[h]}\nResults: {out_jsons[h]}")
        return

    # --- 2. load Whisper (once, reused across every hashtag) ---
    print(f"[loading] Initializing whisper ({args.whisper_model}) on {args.device}...")
    run_whisper = load_whisper(args)

    # --- 3. transcribe each download, rewriting the JSON as we go ---
    for h in hashtags:
        n_done = 0
        for record in rows[h]:
            if record["path"] is None:
                continue
            print(f"[transcribing] #{h} {record['path'].name}")
            record["transcription"] = transcribe_video(record["path"], run_whisper)
            n_done += 1
            write_json(out_jsons[h], rows[h])  # persist after each video

        write_json(out_jsons[h], rows[h])

        # The transcript is what the analysis consumes, so the mp4s are dead
        # weight once the JSON is on disk - and disk is what caps how many
        # videos we can pull per hashtag. Deleting only happens AFTER the final
        # write_json above, so a crash never loses a video we hadn't recorded.
        n_removed = n_kept = 0
        if not args.keep_videos:
            for record in rows[h]:
                if record["path"] is None:
                    continue
                # A failed transcription leaves nothing usable behind, so
                # deleting the mp4 would destroy the only copy and make a retry
                # impossible. Keep those.
                if not is_real_transcript(record["transcription"]):
                    print(f"[keep] {record['path'].name}: transcription failed, "
                          f"keeping the video so it can be retried")
                    n_kept += 1
                    continue
                try:
                    record["path"].unlink()
                    n_removed += 1
                except OSError as e:  # keep going; a leftover file isn't fatal
                    print(f"[delete-fail] {record['path'].name}: {e}")
                record["path"] = None

        print(f"\nDone! #{h}: found={len(rows[h])}, "
              f"downloaded={len(downloaded[h])}, transcribed={n_done}, "
              f"videos deleted={n_removed}, kept after failure={n_kept}")
        print(f"Videos: {videos_dirs[h]}\nResults: {out_jsons[h]}")


if __name__ == "__main__":
    main()
