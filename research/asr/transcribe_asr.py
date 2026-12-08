#!/usr/bin/env python3
"""Transcribe rows of sample_videos.xlsx with the three ASR models compared in
the evaluation, writing each model's output back into its column:

    C (3)  faster-whisper large-v3          -> "Transcriere inițială (Whisper Large v3)"
    D (4)  NVIDIA Parakeet tdt-0.6b-v3      -> "Transcriere inițială (Parakeet)"
    E (5)  upb-nlp/ro-fast-conformer        -> "Transcriere inițială (ro-fast-conformer)"

Merged from transcribe_next40.py (all three models over local videos) and
transcribe_other_batch.py (rows whose ID cell is a TikTok URL: download with
yt-dlp first). Replaces the earlier single-model scripts transcribe_sample.py,
transcribe_parakeet.py and transcribe_romodel.py, which targeted an older column
layout.

Sheet "Sample" layout (row 1 headers):
    A ID video (or a TikTok URL) | B Length | C Whisper | D Parakeet
    E ro-fast-conformer | F Transcriere corectată | G class | H user

Row handling
------------
* ID cell is a numeric id: the video is read from
  <root>/<class>/videos/<id>.mp4 (class = column G, one of VALID_CLASSES).
* ID cell is a URL (class "other"): the video is downloaded with yt-dlp into
  <root>/other/videos/<id>.mp4 first, reusing a file that is already there.
  pytok was tried for this and dropped: TikTok's CDN 403s its byte fetches.
* INVALID videos are skipped: their corrected transcript (column F) is written
  fully in UPPERCASE (e.g. "NO SOUND", "SONG, NO LYRICS").
* A cell counts as done only if it holds a real transcript, not an "[Error"
  marker, so failed rows are retried. --overwrite re-transcribes everything.
* The workbook is saved after every row, so a crash never loses progress.

Whisper reads the .mp4 directly via ffmpeg; the two NeMo models need a 16 kHz
mono wav, which is extracted once per video and shared.

Install first:
    pip install faster-whisper "nemo_toolkit[asr]" openpyxl huggingface_hub yt-dlp
    (ffmpeg must be on PATH)

Usage (run from data/, where sample_videos.xlsx and dataset_export/ live):
    python3 ../research/asr/transcribe_asr.py                       # whole sheet, all 3 models
    python3 ../research/asr/transcribe_asr.py --start_row 56 --end_row 95 --device cuda
    python3 ../research/asr/transcribe_asr.py --models whisper
    python3 ../research/asr/transcribe_asr.py --start_row 98 --end_row 124 --download_only
"""

import argparse
import re
import subprocess
import tempfile
import time
from pathlib import Path

import openpyxl

# --- sheet layout (1-based) ---
ID_COLUMN = 1     # A
REFERENCE_COLUMN = 6  # F - corrected transcript (uppercase => invalid clip)
CLASS_COLUMN = 7  # G

# model key -> (output column, human label)
MODEL_OUTPUT = {
    "whisper": (3, "faster-whisper large-v3"),
    "parakeet": (4, "NVIDIA Parakeet tdt-0.6b-v3"),
    "ro": (5, "upb-nlp/ro-fast-conformer"),
}

VALID_CLASSES = {"dronagalati", "guvernbolojan", "justitiecapturata"}


# ---------------------------------------------------------------- helpers
def is_invalid_row(reference):
    """Invalid / non-speech clips have a corrected transcript written fully
    in uppercase (letters only; punctuation/whitespace ignored)."""
    if reference is None:
        return False
    letters = [c for c in str(reference) if c.isalpha()]
    return bool(letters) and all(c.isupper() for c in letters)


def find_video_file(root, cls, video_id):
    videos_dir = Path(root) / str(cls) / "videos"
    if not videos_dir.exists():
        return None
    for path in videos_dir.iterdir():
        if path.is_file() and video_id in path.stem:
            return path
    return None


def extract_wav(video_path, out_path):
    """NeMo models expect mono 16 kHz wav."""
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path),
         "-ac", "1", "-ar", "16000", str(out_path)],
        check=True, capture_output=True,
    )


# ---------------------------------------------------------------- model wrappers
def load_whisper(args):
    from faster_whisper import WhisperModel
    model = WhisperModel(args.whisper_model, device=args.device,
                         compute_type=args.compute_type)

    def run(video_path, wav_path):
        segments, _ = model.transcribe(
            str(video_path), language=args.language,
            beam_size=5, vad_filter=True,
        )
        return " ".join(seg.text.strip() for seg in segments)

    return run


def load_nemo(model_name, device):
    """Load a plain NeMo checkpoint (Parakeet)."""
    import nemo.collections.asr as nemo_asr
    model = nemo_asr.models.ASRModel.from_pretrained(model_name)
    if device == "cuda":
        model = model.cuda()
    return _nemo_runner(model)


def load_ro_conformer(model_name, device):
    """upb-nlp repos ship a single bundled .nemo file, which
    from_pretrained() misdetects. Download it and restore_from() directly."""
    import nemo.collections.asr as nemo_asr
    from huggingface_hub import HfApi, hf_hub_download

    files = HfApi().list_repo_files(model_name)
    nemo_files = [f for f in files if f.endswith(".nemo")]
    if not nemo_files:
        raise RuntimeError(f"No .nemo checkpoint found in {model_name}.")
    local_path = hf_hub_download(repo_id=model_name, filename=nemo_files[0])
    model = nemo_asr.models.ASRModel.restore_from(local_path)
    if device == "cuda":
        model = model.cuda()
    return _nemo_runner(model)


def _nemo_runner(model):
    def run(video_path, wav_path):
        hyps = model.transcribe([str(wav_path)])
        h = hyps[0]
        return h.text if hasattr(h, "text") else str(h)

    return run


OTHER_CLASS = "other"

# TikTok id straight out of a standard .../@user/video/<id> URL.
VIDEO_ID_RE = re.compile(r"/video/(\d+)")


def is_url(value):
    return isinstance(value, str) and value.strip().lower().startswith("http")


def is_real_transcript(value):
    """A cell counts as transcribed only if it has text and isn't an error
    marker (so previously-failed rows still get retried)."""
    return bool(value and str(value).strip()
                and not str(value).strip().startswith("[Error"))


def row_fully_transcribed(ws, row_idx, selected):
    """True if every selected model already has a real transcript for this row."""
    return all(
        is_real_transcript(ws.cell(row=row_idx, column=MODEL_OUTPUT[m][0]).value)
        for m in selected
    )


def parse_video_id(url):
    m = VIDEO_ID_RE.search(url)
    return m.group(1) if m else None


def download_video(url, videos_dir, cookies_from_browser=None):
    """Download a TikTok to videos_dir/<id>.mp4 with yt-dlp (reuse if present).
    Returns the local Path, or None on failure (deleted/private/unavailable)."""
    vid = parse_video_id(url)
    if vid:
        out_path = videos_dir / f"{vid}.mp4"
        if out_path.exists() and out_path.stat().st_size > 1000:
            print(f"[have-file] {out_path.name} already downloaded, reusing.")
            return out_path

    ydl_opts = {
        "outtmpl": str(videos_dir / "%(id)s.%(ext)s"),
        # TikTok's h265 (bytevc1) formats download silent despite advertising an
        # aac track, so prefer h264/avc (and the combined "download" format),
        # which reliably carry audio - what matters for transcription.
        "format": "best[vcodec^=h264]/best[vcodec^=avc]/download/best",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        # Ride out transient TikTok throttling / IP blocks.
        "retries": 5,
        "extractor_retries": 5,
        "sleep_interval_requests": 1,
    }
    if cookies_from_browser:
        # e.g. "chrome" / "safari" - reuse a logged-in browser's TikTok cookies,
        # which can get past some region/age/IP-flagged post restrictions.
        ydl_opts["cookiesfrombrowser"] = (cookies_from_browser,)
    import yt_dlp  # only needed for URL rows
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            path = Path(ydl.prepare_filename(info))
    except yt_dlp.utils.DownloadError as e:
        print(f"[download-fail] {vid or url}: {e}")
        return None

    if not path.exists():
        # postprocessing changed the extension; fall back to the id-based name
        alt = videos_dir / f"{info.get('id', vid)}.mp4"
        path = alt if alt.exists() else path
    if not path.exists():
        print(f"[download-fail] {vid or url}: file not found after download")
        return None
    print(f"[downloaded] {path.name} ({path.stat().st_size/1e6:.1f} MB)")
    return path


# ---------------------------------------------------------------- main
def load_models(selected, args):
    runners = {}
    for m in selected:
        print(f"[loading] Initializing '{m}' on {args.device}...")
        if m == "whisper":
            runners[m] = load_whisper(args)
        elif m == "parakeet":
            runners[m] = load_nemo(args.parakeet_model, args.device)
        elif m == "ro":
            runners[m] = load_ro_conformer(args.ro_model, args.device)
    return runners


def transcribe_row(ws, row_idx, video_path, runners, selected, overwrite):
    """Run the models this row still needs, writing C/D/E. Returns cells written."""
    todo = [m for m in selected
            if overwrite or not is_real_transcript(ws.cell(row=row_idx, column=MODEL_OUTPUT[m][0]).value)]
    if not todo:
        print(f"[have-all] Row {row_idx}: already transcribed by {selected}, skipping.")
        return 0

    print(f"[transcribing] Row {row_idx} ({video_path.name}) models={todo}")
    n_done = 0
    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = Path(tmp_dir) / f"{video_path.stem}.wav"
        if any(m in ("parakeet", "ro") for m in todo):
            try:
                extract_wav(video_path, wav_path)
            except subprocess.CalledProcessError as e:
                err = e.stderr.decode(errors="ignore")[-200:] if e.stderr else ""
                print(f"[error] Row {row_idx}: ffmpeg failed: {err}")
                for m in todo:
                    if m in ("parakeet", "ro"):
                        ws.cell(row=row_idx, column=MODEL_OUTPUT[m][0]).value = \
                            "[Error: audio extraction failed]"
                todo = [m for m in todo if m == "whisper"]

        for m in todo:
            col = MODEL_OUTPUT[m][0]
            try:
                ws.cell(row=row_idx, column=col).value = runners[m](video_path, wav_path)
                n_done += 1
            except Exception as e:  # noqa: BLE001 - keep going on next model/row
                print(f"[error] Row {row_idx} model '{m}': {e}")
                ws.cell(row=row_idx, column=col).value = f"[Error: {e}]"
    return n_done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default="sample_videos.xlsx")
    ap.add_argument("--root", default="dataset_export")
    ap.add_argument("--start_row", type=int, default=2)
    ap.add_argument("--end_row", type=int, default=None, help="default: last row of the sheet")
    ap.add_argument("--models", default="whisper,parakeet,ro",
                    help="comma-separated subset of: whisper,parakeet,ro")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-transcribe cells that already have text")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    # URL rows (yt-dlp)
    ap.add_argument("--download_only", action="store_true",
                    help="only download URL rows' videos, skip transcription")
    ap.add_argument("--sleep", type=float, default=3.0,
                    help="seconds between video downloads, against TikTok throttling")
    ap.add_argument("--cookies_from_browser", default=None,
                    help="reuse a browser's TikTok cookies for downloads, e.g. "
                         "'chrome' or 'safari'; can bypass some IP/region blocks")
    # whisper
    ap.add_argument("--whisper_model", default="large-v3")
    ap.add_argument("--compute_type", default="int8",
                    help="int8 (cpu) / float16 (gpu) / float32")
    ap.add_argument("--language", default="ro")
    # nemo
    ap.add_argument("--parakeet_model", default="nvidia/parakeet-tdt-0.6b-v3")
    ap.add_argument("--ro_model", default="upb-nlp/ro-fast-conformer")
    args = ap.parse_args()

    selected = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in selected if m not in MODEL_OUTPUT]
    if unknown:
        ap.error(f"unknown model(s): {unknown}; choose from {list(MODEL_OUTPUT)}")

    print(f"[loading] Opening {args.xlsx}...")
    wb = openpyxl.load_workbook(args.xlsx)
    ws = wb["Sample"]
    end_row = args.end_row or ws.max_row
    runners = {} if args.download_only else load_models(selected, args)

    n = dict(done=0, downloaded=0, have=0, invalid=0, nofile=0, dl_failed=0, blank=0)
    print(f"[processing] rows {args.start_row}-{end_row}, models={selected}, "
          f"overwrite={args.overwrite}, download_only={args.download_only}")
    try:
        for row_idx in range(args.start_row, end_row + 1):
            cell_id = ws.cell(row=row_idx, column=ID_COLUMN).value
            video_class = ws.cell(row=row_idx, column=CLASS_COLUMN).value
            reference = ws.cell(row=row_idx, column=REFERENCE_COLUMN).value
            if not cell_id:  # blank spacer row
                n["blank"] += 1
                continue
            if is_invalid_row(reference):
                print(f"[skip-invalid] Row {row_idx}: uppercase reference "
                      f"{str(reference)[:30]!r} - leaving empty.")
                n["invalid"] += 1
                continue
            if (not args.download_only and not args.overwrite
                    and row_fully_transcribed(ws, row_idx, selected)):
                n["have"] += 1
                continue

            if is_url(cell_id):
                if video_class != OTHER_CLASS:
                    print(f"[skip] Row {row_idx}: URL row with class {video_class!r} != {OTHER_CLASS!r}")
                    continue
                videos_dir = Path(args.root) / OTHER_CLASS / "videos"
                videos_dir.mkdir(parents=True, exist_ok=True)
                if n["downloaded"] or n["dl_failed"]:  # throttle between download attempts
                    time.sleep(args.sleep)
                video_path = download_video(cell_id.strip(), videos_dir, args.cookies_from_browser)
                if video_path is None:
                    n["dl_failed"] += 1
                    continue
                n["downloaded"] += 1
            else:
                if args.download_only:
                    continue
                video_id = str(cell_id).strip()
                if video_class not in VALID_CLASSES:
                    print(f"[skip] Row {row_idx} ({video_id}): class "
                          f"{str(video_class)[:40]!r} not in {VALID_CLASSES}")
                    continue
                video_path = find_video_file(args.root, video_class, video_id)
                if video_path is None:
                    print(f"[skip-nofile] Row {row_idx} ({video_id}): no file in {video_class}/videos")
                    n["nofile"] += 1
                    continue

            if not args.download_only:
                n["done"] += transcribe_row(ws, row_idx, video_path, runners, selected,
                                            args.overwrite)
                wb.save(args.xlsx)  # persist progress after each row
    finally:
        print(f"\n[saving] Writing results back to {args.xlsx}...")
        wb.save(args.xlsx)
        print("Done! " + ", ".join(f"{k}={v}" for k, v in n.items()))


if __name__ == "__main__":
    main()
