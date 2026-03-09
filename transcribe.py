#!/usr/bin/env python3
"""
Local audio/video transcription using faster-whisper + optional pyannote speaker diarization.

Install (base):
    pip install faster-whisper

Install (diarization):
    pip install pyannote.audio torch torchaudio

First-time diarization setup:
    1. Create a free account at https://huggingface.co
    2. Accept model licenses at:
       - https://huggingface.co/pyannote/speaker-diarization-3.1
       - https://huggingface.co/pyannote/segmentation-3.0
    3. Create an access token at https://huggingface.co/settings/tokens
    4. Set environment variable:  set HF_TOKEN=your_token_here
       (or pass --hf-token your_token)

Single file:
    python transcribe.py meeting.m4a
    python transcribe.py meeting.m4a --device cuda --diarize

Batch (whole folder):
    python transcribe.py --batch "C:/Users/you/Zoom"
    python transcribe.py --batch "C:/Users/you/Zoom" --device cuda --diarize --out "C:/transcripts"

Notes:
    - When both .m4a and .mp4 exist with the same name, .m4a is preferred (faster)
    - Already-transcribed files are skipped (re-run safe)
    - Diarization labels speakers as SPEAKER_00, SPEAKER_01, etc.
"""

import argparse
import os
from pathlib import Path

# Audio preferred over video when both exist for same stem
PREFERRED_AUDIO = [".m4a", ".wav", ".mp3", ".ogg", ".flac"]
VIDEO_EXTENSIONS = [".mp4", ".mkv", ".mov", ".webm"]
ALL_EXTENSIONS = set(PREFERRED_AUDIO + VIDEO_EXTENSIONS)


def seconds_to_srt_time(s: float) -> str:
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = int(s % 60)
    ms = int((s % 1) * 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def deduplicate(files: list[Path]) -> list[Path]:
    """If both audio and video exist for the same stem, keep audio only."""
    by_stem: dict[str, list[Path]] = {}
    for f in files:
        by_stem.setdefault(f.stem, []).append(f)

    result = []
    for stem, candidates in by_stem.items():
        if len(candidates) == 1:
            result.append(candidates[0])
        else:
            # Prefer audio formats in priority order
            chosen = None
            for ext in PREFERRED_AUDIO:
                match = next((f for f in candidates if f.suffix.lower() == ext), None)
                if match:
                    chosen = match
                    skipped = [f.name for f in candidates if f != match]
                    print(f"  Dedup: keeping {match.name}, skipping {skipped}")
                    break
            result.append(chosen or candidates[0])

    return sorted(result)


def load_whisper(model_size: str, device: str):
    from faster_whisper import WhisperModel
    compute_type = "float16" if device == "cuda" else "int8"
    print(f"Loading Whisper: {model_size} on {device} ({compute_type})")
    return WhisperModel(model_size, device=device, compute_type=compute_type)


def load_diarizer(hf_token: str, device: str):
    from pyannote.audio import Pipeline
    import torch
    print("Loading pyannote diarization pipeline...")
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token
    )
    pipeline.to(torch.device(device))
    return pipeline


def diarize(pipeline, audio_path: Path) -> list[tuple[float, float, str]]:
    """Returns list of (start, end, speaker_label)."""
    diarization = pipeline(str(audio_path))
    segments = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append((turn.start, turn.end, speaker))
    return segments


def assign_speakers(whisper_segments, diarization_segments) -> list[dict]:
    """Match each Whisper segment to the speaker with most overlap."""
    result = []
    for seg in whisper_segments:
        best_speaker = "UNKNOWN"
        best_overlap = 0.0
        for d_start, d_end, speaker in diarization_segments:
            overlap = max(0, min(seg.end, d_end) - max(seg.start, d_start))
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = speaker
        result.append({
            "start": seg.start,
            "end": seg.end,
            "text": seg.text.strip(),
            "speaker": best_speaker
        })
    return result


def write_outputs(segments: list[dict], out_dir: Path, stem: str,
                  has_speakers: bool, srt: bool):
    # Plain text
    txt_path = out_dir / (stem + "_transcript.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        for seg in segments:
            if has_speakers:
                line = f"[{seg['start']:.2f}s – {seg['end']:.2f}s]  {seg['speaker']}:  {seg['text']}"
            else:
                line = f"[{seg['start']:.2f}s – {seg['end']:.2f}s]  {seg['text']}"
            f.write(line + "\n")
    print(f"  Saved: {txt_path}")

    # SRT
    if srt:
        srt_path = out_dir / (stem + ".srt")
        with open(srt_path, "w", encoding="utf-8") as f:
            for i, seg in enumerate(segments, 1):
                f.write(f"{i}\n")
                f.write(f"{seconds_to_srt_time(seg['start'])} --> {seconds_to_srt_time(seg['end'])}\n")
                text = f"{seg['speaker']}: {seg['text']}" if has_speakers else seg["text"]
                f.write(f"{text}\n\n")
        print(f"  Saved: {srt_path}")


def transcribe_file(whisper_model, diarizer, file_path: Path, out_dir: Path,
                    language: str, srt: bool):
    txt_path = out_dir / (file_path.stem + "_transcript.txt")
    if txt_path.exists():
        print(f"  SKIP (already done): {file_path.name}")
        return

    print(f"  Transcribing: {file_path.name}")
    raw_segments, info = whisper_model.transcribe(
        str(file_path), language=language, beam_size=5
    )
    print(f"  Language: {info.language} ({info.language_probability:.0%})")
    whisper_segs = list(raw_segments)

    if diarizer:
        print(f"  Diarizing speakers...")
        diar_segs = diarize(diarizer, file_path)
        segments = assign_speakers(whisper_segs, diar_segs)
        has_speakers = True
        speaker_count = len(set(s["speaker"] for s in segments))
        print(f"  Detected {speaker_count} speaker(s)")
    else:
        segments = [{"start": s.start, "end": s.end, "text": s.text.strip(), "speaker": None}
                    for s in whisper_segs]
        has_speakers = False

    write_outputs(segments, out_dir, file_path.stem, has_speakers, srt)


def collect_files(folder: Path, recursive: bool) -> list[Path]:
    glob = folder.rglob("*") if recursive else folder.glob("*")
    return [f for f in sorted(glob) if f.suffix.lower() in ALL_EXTENSIONS]


def main():
    parser = argparse.ArgumentParser(description="Transcribe audio/video locally with Whisper")

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("file", nargs="?", help="Single audio or video file")
    mode.add_argument("--batch", "-b", metavar="FOLDER",
                      help="Transcribe all audio/video files in a folder")

    parser.add_argument("--model", "-m", default="large-v3",
                        help="Whisper model: tiny, base, small, medium, large-v2, large-v3, "
                             "turbo, distil-large-v3 (default: large-v3)")
    parser.add_argument("--device", "-d", default="cuda",
                        help="Device: cpu or cuda (default: cuda)")
    parser.add_argument("--language", "-l", default=None,
                        help="Language code e.g. en (auto-detect if omitted)")
    parser.add_argument("--out", "-o", default=None,
                        help="Output folder for transcripts (default: same as input / 'transcripts' subfolder)")
    parser.add_argument("--srt", action="store_true",
                        help="Also write SRT subtitle files")
    parser.add_argument("--recursive", "-r", action="store_true",
                        help="Search subfolders recursively (batch mode only)")
    parser.add_argument("--diarize", action="store_true",
                        help="Enable speaker diarization via pyannote (requires HF token)")
    parser.add_argument("--hf-token", default=None,
                        help="HuggingFace token for pyannote (or set HF_TOKEN env var)")

    args = parser.parse_args()

    # Resolve HF token
    hf_token = args.hf_token or os.environ.get("HF_TOKEN")
    if args.diarize and not hf_token:
        print("ERROR: --diarize requires a HuggingFace token.")
        print("  Set env var:  set HF_TOKEN=your_token")
        print("  Or pass:      --hf-token your_token")
        print("  Get one at:   https://huggingface.co/settings/tokens")
        return

    # Load models
    whisper_model = load_whisper(args.model, args.device)
    diarizer = load_diarizer(hf_token, args.device) if args.diarize else None

    if args.batch:
        folder = Path(args.batch)
        out_dir = Path(args.out) if args.out else folder / "transcripts"
        out_dir.mkdir(parents=True, exist_ok=True)

        files = deduplicate(collect_files(folder, args.recursive))
        if not files:
            print(f"No audio/video files found in {folder}")
            return

        print(f"\nFound {len(files)} file(s) to process\n")
        for i, f in enumerate(files, 1):
            print(f"[{i}/{len(files)}]")
            transcribe_file(whisper_model, diarizer, f, out_dir, args.language, args.srt)
            print()

        print(f"Done. Transcripts saved to: {out_dir}")

    elif args.file:
        file_path = Path(args.file)
        out_dir = Path(args.out) if args.out else file_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        print()
        transcribe_file(whisper_model, diarizer, file_path, out_dir, args.language, args.srt)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
