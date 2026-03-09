#!/usr/bin/env python3
"""
Local audio/video transcription using faster-whisper.

Install:
    pip install faster-whisper

Usage:
    python transcribe.py <file> [model] [device] [--srt]

Examples:
    python transcribe.py video.mp4
    python transcribe.py audio.mp3 small cpu
    python transcribe.py lecture.mp4 distil-large-v3 cpu --srt
    python transcribe.py interview.mp4 large-v3 cuda --srt
"""

import sys
import argparse
from pathlib import Path


def seconds_to_srt_time(s: float) -> str:
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = int(s % 60)
    ms = int((s % 1) * 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def transcribe(file_path: str, model_size: str = "small", device: str = "cpu",
               language: str = None, srt: bool = False):
    from faster_whisper import WhisperModel

    compute_type = "float16" if device == "cuda" else "int8"

    print(f"Loading model: {model_size} on {device} ({compute_type})")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    print(f"Transcribing: {file_path}")
    segments, info = model.transcribe(
        file_path,
        language=language,
        beam_size=5,
    )

    print(f"Detected language: {info.language} (confidence {info.language_probability:.2f})\n")

    collected = list(segments)  # consume generator

    # Plain text output
    txt_path = Path(file_path).stem + "_transcript.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        for seg in collected:
            line = f"[{seg.start:.2f}s – {seg.end:.2f}s]  {seg.text.strip()}"
            print(line)
            f.write(line + "\n")
    print(f"\nSaved: {txt_path}")

    # Optional SRT output
    if srt:
        srt_path = Path(file_path).stem + ".srt"
        with open(srt_path, "w", encoding="utf-8") as f:
            for i, seg in enumerate(collected, 1):
                f.write(f"{i}\n")
                f.write(f"{seconds_to_srt_time(seg.start)} --> {seconds_to_srt_time(seg.end)}\n")
                f.write(f"{seg.text.strip()}\n\n")
        print(f"Saved: {srt_path}")


def main():
    parser = argparse.ArgumentParser(description="Transcribe audio or video locally with Whisper")
    parser.add_argument("file", help="Path to audio or video file")
    parser.add_argument("model", nargs="?", default="small",
                        help="Model size: tiny, base, small, medium, large-v2, large-v3, turbo, distil-large-v3 (default: small)")
    parser.add_argument("device", nargs="?", default="cpu",
                        help="Device: cpu or cuda (default: cpu)")
    parser.add_argument("--language", "-l", default=None,
                        help="Language code, e.g. en, fr, es (auto-detect if omitted)")
    parser.add_argument("--srt", action="store_true",
                        help="Also write an SRT subtitle file")
    args = parser.parse_args()

    transcribe(args.file, args.model, args.device, args.language, args.srt)


if __name__ == "__main__":
    main()
