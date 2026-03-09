#!/usr/bin/env python3
"""
Local audio/video transcription using faster-whisper.

Install:
    pip install faster-whisper

Single file:
    python transcribe.py meeting.m4a
    python transcribe.py video.mp4 small cpu --srt

Batch (whole folder):
    python transcribe.py --batch "C:/Users/you/Zoom"
    python transcribe.py --batch "C:/Users/you/Zoom" --model small --out "C:/transcripts" --srt

Supported formats: mp3, mp4, m4a, wav, mkv, mov, webm, ogg, flac
Skips files that already have a transcript (re-run safe).
"""

import argparse
from pathlib import Path

AUDIO_EXTENSIONS = {".mp3", ".mp4", ".m4a", ".wav", ".mkv", ".mov", ".webm", ".ogg", ".flac"}


def seconds_to_srt_time(s: float) -> str:
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = int(s % 60)
    ms = int((s % 1) * 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def load_model(model_size: str, device: str):
    from faster_whisper import WhisperModel
    compute_type = "float16" if device == "cuda" else "int8"
    print(f"Loading model: {model_size} on {device} ({compute_type})\n")
    return WhisperModel(model_size, device=device, compute_type=compute_type)


def transcribe_file(model, file_path: Path, out_dir: Path, language: str = None, srt: bool = False):
    txt_path = out_dir / (file_path.stem + "_transcript.txt")

    if txt_path.exists():
        print(f"  SKIP (already done): {file_path.name}")
        return

    print(f"  Transcribing: {file_path.name}")
    segments, info = model.transcribe(str(file_path), language=language, beam_size=5)
    print(f"  Language: {info.language} ({info.language_probability:.0%})")

    collected = list(segments)

    # Plain text
    with open(txt_path, "w", encoding="utf-8") as f:
        for seg in collected:
            f.write(f"[{seg.start:.2f}s – {seg.end:.2f}s]  {seg.text.strip()}\n")
    print(f"  Saved: {txt_path}")

    # SRT
    if srt:
        srt_path = out_dir / (file_path.stem + ".srt")
        with open(srt_path, "w", encoding="utf-8") as f:
            for i, seg in enumerate(collected, 1):
                f.write(f"{i}\n")
                f.write(f"{seconds_to_srt_time(seg.start)} --> {seconds_to_srt_time(seg.end)}\n")
                f.write(f"{seg.text.strip()}\n\n")
        print(f"  Saved: {srt_path}")


def batch(folder: Path, model_size: str, device: str, out_dir: Path,
          language: str, srt: bool, recursive: bool):
    files = []
    glob = folder.rglob("*") if recursive else folder.glob("*")
    for f in sorted(glob):
        if f.suffix.lower() in AUDIO_EXTENSIONS:
            files.append(f)

    if not files:
        print(f"No audio/video files found in {folder}")
        return

    print(f"Found {len(files)} file(s) in {folder}\n")
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(model_size, device)

    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}]")
        transcribe_file(model, f, out_dir, language, srt)
        print()

    print(f"Done. Transcripts in: {out_dir}")


def single(file_path: Path, model_size: str, device: str,
           out_dir: Path, language: str, srt: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(model_size, device)
    transcribe_file(model, file_path, out_dir, language, srt)


def main():
    parser = argparse.ArgumentParser(description="Transcribe audio/video locally with Whisper")

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("file", nargs="?", help="Single audio or video file to transcribe")
    mode.add_argument("--batch", "-b", metavar="FOLDER",
                      help="Transcribe all audio/video files in a folder")

    parser.add_argument("--model", "-m", default="small",
                        help="Model: tiny, base, small, medium, large-v2, large-v3, turbo, "
                             "distil-large-v3 (default: small)")
    parser.add_argument("--device", "-d", default="cpu",
                        help="Device: cpu or cuda (default: cpu)")
    parser.add_argument("--language", "-l", default=None,
                        help="Language code e.g. en, fr (auto-detect if omitted)")
    parser.add_argument("--out", "-o", default=None,
                        help="Output folder for transcripts (default: same as input)")
    parser.add_argument("--srt", action="store_true",
                        help="Also write SRT subtitle files")
    parser.add_argument("--recursive", "-r", action="store_true",
                        help="Search subfolders recursively (batch mode only)")

    args = parser.parse_args()

    if args.batch:
        folder = Path(args.batch)
        out_dir = Path(args.out) if args.out else folder / "transcripts"
        batch(folder, args.model, args.device, out_dir, args.language, args.srt, args.recursive)

    elif args.file:
        file_path = Path(args.file)
        out_dir = Path(args.out) if args.out else file_path.parent
        single(file_path, args.model, args.device, out_dir, args.language, args.srt)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
