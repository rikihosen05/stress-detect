"""Download and prepare the selected MAS joint audiovisual clips.

Expected input:
    data/processed/mas/mas_joint_av_manifest.csv

Creates one sample directory per annotated clip containing:
    video.mp4
    audio.wav   (mono, 16 kHz)
    frames/frame_0001.jpg ... frame_0030.jpg

The binary target is deliberately named as an annotated stress-cue target:
    0 = no-stress annotation
    1 = joint facial-stress + prosodic-stress annotations

This is NOT a three-class stress-intensity dataset and must not be relabelled
as High Stress without additional evidence.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
from yt_dlp import YoutubeDL


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAS_DIR = PROJECT_ROOT / "data" / "processed" / "mas"
MANIFEST = MAS_DIR / "mas_joint_av_manifest.csv"

SOURCE_DIR = PROJECT_ROOT / "data" / "raw" / "mas_source_videos"
OUTPUT_DIR = MAS_DIR / "joint_av_dataset"
SAMPLES_DIR = OUTPUT_DIR / "samples"

FRAMES_PER_CLIP = 30
MAX_HEIGHT = 480
KEEP_SOURCE_VIDEOS = False  # retain only prepared clips to save disk space

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
MEDIA_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov"}


def safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")
    return value[:100] or "source_video"


def run_ffmpeg(args: list[str]) -> None:
    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        message = (result.stderr or "FFmpeg failed")[-3000:]
        raise RuntimeError(message)


def find_source_file(source_key: str) -> Path | None:
    candidates = [
        p for p in SOURCE_DIR.glob(source_key + ".*")
        if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS
        and not p.name.endswith(".part")
    ]
    if not candidates:
        return None
    # Prefer MP4, then the largest completed media file.
    candidates.sort(key=lambda p: (p.suffix.lower() == ".mp4", p.stat().st_size), reverse=True)
    return candidates[0]


def download_source(source_key: str, url: str) -> Path:
    existing = find_source_file(source_key)
    if existing and existing.stat().st_size > 100_000:
        print(f"  Reusing downloaded source: {existing.name}")
        return existing

    output_template = str(SOURCE_DIR / (source_key + ".%(ext)s"))

    # YouTube increasingly requires JavaScript challenge solving to expose
    # downloadable formats. Deno + yt-dlp-ejs must be installed (see setup
    # commands). web_safari commonly exposes HLS formats without GVS PO tokens;
    # fall back to yt-dlp's default client selection if that client fails.
    attempts = [
        {
            "name": "YouTube web_safari HLS",
            "extractor_args": {"youtube": {"player_client": ["web_safari"]}},
            "format": f"best[height<={MAX_HEIGHT}]/best",
        },
        {
            "name": "YouTube default clients",
            "extractor_args": {},
            "format": (
                f"best[height<={MAX_HEIGHT}]/"
                f"bestvideo[height<={MAX_HEIGHT}]+bestaudio/best"
            ),
        },
    ]

    last_error = None
    for attempt in attempts:
        print(f"  Download method: {attempt['name']}")
        options = {
            "format": attempt["format"],
            "outtmpl": output_template,
            "noplaylist": True,
            "quiet": False,
            # Keep warnings visible: they explain missing JS runtimes/EJS.
            "no_warnings": False,
            "retries": 5,
            "fragment_retries": 5,
            "socket_timeout": 45,
            "ffmpeg_location": FFMPEG,
            "overwrites": False,
            "continuedl": True,
            "extractor_args": attempt["extractor_args"],
            "js_runtimes": {"deno": {}},
        }
        try:
            with YoutubeDL(options) as ydl:
                ydl.download([url])
            downloaded = find_source_file(source_key)
            if downloaded is not None and downloaded.stat().st_size > 100_000:
                return downloaded
            last_error = RuntimeError(
                "yt-dlp completed without producing a usable source file."
            )
        except Exception as exc:
            last_error = exc
            print(f"  Method failed: {exc}")

    raise RuntimeError(
        f"All YouTube download methods failed. Last error: {last_error}. "
        "Check that Deno and yt-dlp-ejs are installed, then inspect the "
        "visible yt-dlp warnings above."
    )


def sample_is_complete(sample_dir: Path) -> bool:
    video = sample_dir / "video.mp4"
    audio = sample_dir / "audio.wav"
    frames = sample_dir / "frames"
    return (
        video.exists() and video.stat().st_size > 10_000
        and audio.exists() and audio.stat().st_size > 1_000
        and len(list(frames.glob("frame_*.jpg"))) == FRAMES_PER_CLIP
    )


def prepare_clip(source_path: Path, row: pd.Series, sample_id: str) -> dict:
    sample_dir = SAMPLES_DIR / sample_id
    frames_dir = sample_dir / "frames"
    sample_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    video_out = sample_dir / "video.mp4"
    audio_out = sample_dir / "audio.wav"

    if sample_is_complete(sample_dir):
        return {
            "status": "ready",
            "video_path": str(video_out.relative_to(PROJECT_ROOT)),
            "audio_path": str(audio_out.relative_to(PROJECT_ROOT)),
            "frames_dir": str(frames_dir.relative_to(PROJECT_ROOT)),
            "frame_count": FRAMES_PER_CLIP,
            "error": "",
        }

    start = float(row["start_seconds"])
    duration = float(row["duration_seconds"])
    if start < 0 or duration <= 0:
        raise ValueError(f"Invalid clip interval: start={start}, duration={duration}")

    # Re-encode the exact annotated interval so trim boundaries are accurate.
    run_ffmpeg([
        "-i", str(source_path),
        "-ss", f"{start:.3f}",
        "-t", f"{duration:.3f}",
        "-map", "0:v:0",
        "-map", "0:a:0",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "24",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "96k",
        "-movflags", "+faststart",
        str(video_out),
    ])

    if not video_out.exists() or video_out.stat().st_size <= 10_000:
        raise RuntimeError("Extracted video clip is missing or unexpectedly small.")

    # Standardize the audio branch input to mono 16 kHz PCM WAV.
    run_ffmpeg([
        "-i", str(video_out),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(audio_out),
    ])

    if not audio_out.exists() or audio_out.stat().st_size <= 1_000:
        raise RuntimeError("Audio extraction failed or produced an empty WAV file.")

    # Save 30 frames evenly across the annotated clip for facial processing.
    cap = cv2.VideoCapture(str(video_out))
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open the extracted clip.")

    try:
        frame_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_total < FRAMES_PER_CLIP:
            raise RuntimeError(
                f"Clip contains only {frame_total} frames; "
                f"{FRAMES_PER_CLIP} are required."
            )

        positions = np.linspace(
            0, frame_total - 1, FRAMES_PER_CLIP
        ).round().astype(int)

        saved = 0
        for index, frame_position in enumerate(positions, start=1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_position))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            frame_path = frames_dir / f"frame_{index:04d}.jpg"
            if cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                saved += 1
    finally:
        cap.release()

    if saved != FRAMES_PER_CLIP:
        raise RuntimeError(f"Saved {saved}/{FRAMES_PER_CLIP} facial frames.")

    return {
        "status": "ready",
        "video_path": str(video_out.relative_to(PROJECT_ROOT)),
        "audio_path": str(audio_out.relative_to(PROJECT_ROOT)),
        "frames_dir": str(frames_dir.relative_to(PROJECT_ROOT)),
        "frame_count": saved,
        "error": "",
    }


def main() -> int:
    if not MANIFEST.exists():
        print(f"ERROR: Joint MAS manifest not found: {MANIFEST}")
        print("Expected: data/processed/mas/mas_joint_av_manifest.csv")
        return 2

    df = pd.read_csv(MANIFEST)
    required = {
        "clip_filename", "source_video", "youtube_url",
        "start_seconds", "duration_seconds", "annotations", "binary_label"
    }
    missing = required - set(df.columns)
    if missing:
        print("ERROR: Manifest is missing columns:", sorted(missing))
        return 2

    df = df.sort_values(
        ["source_video", "start_seconds", "clip_filename"]
    ).reset_index(drop=True)

    # Restrict the target to the intended two documented annotation groups.
    allowed = {0, 1}
    if not set(df["binary_label"].dropna().astype(int)).issubset(allowed):
        print("ERROR: Unexpected binary labels in manifest.")
        return 2

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    df["sample_id"] = [f"mas_{i:04d}" for i in range(1, len(df) + 1)]
    df["label_name"] = df["binary_label"].astype(int).map({
        0: "No Stress annotation",
        1: "Joint facial + prosodic stress cue",
    })

    sources = (
        df[["source_video", "youtube_url"]]
        .drop_duplicates("source_video")
        .sort_values("source_video")
    )

    print("\nMAS SELECTIVE AUDIOVISUAL DATASET PREPARATION")
    print("=" * 60)
    print("Annotated clips:", len(df))
    print("Unique source videos:", len(sources))
    print("No-stress clips:", int((df["binary_label"] == 0).sum()))
    print("Joint stress-cue clips:", int((df["binary_label"] == 1).sum()))
    print("Frames per clip:", FRAMES_PER_CLIP)
    print("Maximum requested source resolution:", f"{MAX_HEIGHT}p")
    print("Output:", OUTPUT_DIR)

    source_to_rows = {
        source: group.copy()
        for source, group in df.groupby("source_video", sort=False)
    }

    records: dict[str, dict] = {}
    failed_sources: list[dict] = []

    for source_number, source_row in enumerate(sources.itertuples(index=False), start=1):
        source_key = safe_name(source_row.source_video)
        group = source_to_rows[source_row.source_video]
        print(f"\n[{source_number}/{len(sources)}] {source_row.source_video}")
        source_path = None

        try:
            # Avoid re-downloading a source if every requested clip is already prepared.
            all_done = all(
                sample_is_complete(SAMPLES_DIR / sample_id)
                for sample_id in group["sample_id"]
            )
            if all_done:
                print("  All clips already prepared; skipping source download.")
                for _, row in group.iterrows():
                    result = prepare_clip(
                        Path("unused"), row, row["sample_id"]
                    )
                    records[row["sample_id"]] = result
                continue

            source_path = download_source(source_key, source_row.youtube_url)
            print("  Source ready:", source_path.name)

            for _, row in group.iterrows():
                sample_id = row["sample_id"]
                try:
                    result = prepare_clip(source_path, row, sample_id)
                    records[sample_id] = result
                    print(f"  {sample_id}: prepared ({result['frame_count']} frames + WAV)")
                except Exception as exc:
                    records[sample_id] = {
                        "status": "failed",
                        "video_path": "",
                        "audio_path": "",
                        "frames_dir": "",
                        "frame_count": 0,
                        "error": str(exc),
                    }
                    print(f"  {sample_id}: FAILED: {exc}")

            source_success = all(
                records.get(row["sample_id"], {}).get("status") == "ready"
                for _, row in group.iterrows()
            )
            if source_success and not KEEP_SOURCE_VIDEOS and source_path.exists():
                source_path.unlink()
                print("  Temporary source video removed after successful extraction.")

            time.sleep(0.5)

        except Exception as exc:
            failed_sources.append({
                "source_video": source_row.source_video,
                "youtube_url": source_row.youtube_url,
                "error": str(exc),
            })
            print("  SOURCE FAILED:", exc)
            for _, row in group.iterrows():
                sample_id = row["sample_id"]
                if sample_id not in records:
                    records[sample_id] = {
                        "status": "failed",
                        "video_path": "",
                        "audio_path": "",
                        "frames_dir": "",
                        "frame_count": 0,
                        "error": str(exc),
                    }

    # Create final machine-readable dataset manifest in original clip order.
    output_rows = []
    for _, row in df.iterrows():
        result = records.get(row["sample_id"], {
            "status": "not_processed",
            "video_path": "",
            "audio_path": "",
            "frames_dir": "",
            "frame_count": 0,
            "error": "No processing result recorded.",
        })
        output_rows.append({
            "sample_id": row["sample_id"],
            "source_video": row["source_video"],
            "clip_filename": row["clip_filename"],
            "start_seconds": float(row["start_seconds"]),
            "duration_seconds": float(row["duration_seconds"]),
            "annotations": row["annotations"],
            "binary_label": int(row["binary_label"]),
            "label_name": row["label_name"],
            "status": result["status"],
            "video_path": result["video_path"],
            "audio_path": result["audio_path"],
            "frames_dir": result["frames_dir"],
            "frame_count": result["frame_count"],
            "error": result["error"],
        })

    output_manifest = OUTPUT_DIR / "mas_joint_av_dataset.csv"
    pd.DataFrame(output_rows).to_csv(output_manifest, index=False)

    failures_path = OUTPUT_DIR / "mas_download_failures.csv"
    pd.DataFrame(failed_sources, columns=[
        "source_video", "youtube_url", "error"
    ]).to_csv(failures_path, index=False)

    final = pd.DataFrame(output_rows)
    ready = final[final["status"] == "ready"]
    failed = final[final["status"] != "ready"]

    print("\nDATASET PREPARATION SUMMARY")
    print("=" * 60)
    print("Manifest clips:", len(final))
    print("Prepared clips:", len(ready))
    print("Failed/unavailable clips:", len(failed))
    print("Prepared no-stress clips:", int((ready["binary_label"] == 0).sum()))
    print("Prepared joint stress-cue clips:", int((ready["binary_label"] == 1).sum()))
    print("Saved facial frames:", int(ready["frame_count"].sum()))
    print("Dataset manifest:", output_manifest)
    print("Failure log:", failures_path)

    if len(failed):
        print("\nSome clips could not be retrieved or processed.")
        print("See mas_download_failures.csv and the manifest error column.")
        return 1

    print("\nALL SELECTED MAS AUDIOVISUAL CLIPS PREPARED SUCCESSFULLY")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run the script to resume; completed clips are retained.")
        raise SystemExit(130)
