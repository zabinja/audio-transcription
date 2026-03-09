# Audio / Video Transcription — Local Setup Reference

> **Research date:** March 2026
> **Platform:** Windows 11
> **Stack:** Python + faster-whisper / HuggingFace Transformers + Whisper

---

## Quick Recommendation

| Scenario | Package | Model | Notes |
|---|---|---|---|
| No GPU, general use | `faster-whisper` | `distil-large-v3` | Best speed/accuracy trade-off |
| No GPU, fastest | `faster-whisper` | `base` or `small` | Acceptable accuracy |
| GPU available | `transformers` pipeline | `large-v3` or `turbo` | Near-perfect accuracy |
| Word-level timestamps | `whisperx` | any | Best alignment quality |
| No Python | `whisper.cpp` binary | any GGML | Standalone exe, no deps |

---

## 1. Options Overview

### 1.1 `openai-whisper` (Original)
- Reference Python implementation by OpenAI, built on PyTorch
- Requires FFmpeg installed separately on Windows
- Auto-downloads models on first use
- Built-in SRT writer via `whisper.utils.get_writer()`

### 1.2 `faster-whisper` ⭐ Recommended
- Re-implementation using CTranslate2 (C++ inference engine)
- **4× faster** than original Whisper, same accuracy
- Bundles FFmpeg via PyAV — **no separate FFmpeg install needed**
- Supports int8 quantization for lower memory + faster CPU inference
- CUDA 12+ / cuDNN 9+ required for GPU mode

### 1.3 HuggingFace `transformers` Pipeline
- Clean `pipeline("automatic-speech-recognition")` API
- No HF token needed for public Whisper models
- Models cached to `~/.cache/huggingface/hub/`
- Best integration if you're already using the HF ecosystem
- Supports `device_map="auto"` for automatic GPU placement

### 1.4 `whisper.cpp` (C++ Binary)
- Standalone `.exe`, no Python required
- Uses GGML quantized models (32 MB – 2.9 GB)
- Supports OpenBLAS CPU acceleration
- Good for embedding in scripts or non-Python environments

---

## 2. Model Size vs Speed vs Accuracy

| Model | Params | Size | Relative Speed (CPU) | WER | VRAM |
|---|---|---|---|---|---|
| Tiny | 39M | 75 MB | ~40× | 7.5% | 273 MB |
| Base | 74M | 140 MB | ~20× | 5.8% | 370 MB |
| Small | 244M | 460 MB | ~8× | 5.0% | 1.0 GB |
| Medium | 769M | 1.4 GB | ~2× | 4.6% | 2.4 GB |
| Large-v2 | 1.55B | 2.9 GB | 1× | 4.1% | 3.9 GB |
| Large-v3 | 1.55B | 2.9 GB | 1× | 4.0% | 3.9 GB |
| **Turbo** | 809M | 1.5 GB | ~1.6× | 4.1% | 2.2 GB |
| **Distil-Large-v3** | 756M | 1.5 GB | **~6×** | 4.1% | 2.1 GB |

> **WER** = Word Error Rate (lower is better). Speed is relative to large-v3 baseline on CPU.

**Distil-Large-v3** is the sweet spot for Windows without a GPU:
- 6× faster than large-v3
- Only 1% WER difference
- 1.5 GB model fits in typical RAM easily

---

## 3. Setup

### Prerequisites

```bash
# Python 3.10+ recommended
python --version

# FFmpeg (only needed for openai-whisper; faster-whisper bundles it)
# Install via winget:
winget install Gyan.FFmpeg
# Then restart terminal and verify:
ffmpeg -version
```

### Option A — faster-whisper (recommended)

```bash
python -m venv .venv
.venv\Scripts\activate

# CPU only
pip install faster-whisper

# GPU (NVIDIA CUDA 12+)
pip install faster-whisper
# Also ensure CUDA Toolkit 12.1+ and cuDNN 9+ are installed
```

### Option B — HuggingFace transformers

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install transformers datasets[audio] accelerate librosa soundfile
```

### Option C — openai-whisper

```bash
pip install openai-whisper
# Requires FFmpeg on PATH (see Prerequisites above)
```

### Verify GPU (optional)

```python
import torch
print(torch.cuda.is_available())       # True if CUDA GPU detected
print(torch.cuda.get_device_name(0))   # GPU name
```

---

## 4. Usage Examples

### 4.1 faster-whisper — simple transcription

```python
from faster_whisper import WhisperModel

model = WhisperModel("small", device="cpu", compute_type="int8")

segments, info = model.transcribe("audio.mp3", language="en")

for segment in segments:
    print(f"[{segment.start:.2f}s – {segment.end:.2f}s]  {segment.text}")
```

### 4.2 faster-whisper — video file (works directly, no extraction step)

```python
from faster_whisper import WhisperModel

model = WhisperModel("small", device="cpu", compute_type="int8")

segments, info = model.transcribe("video.mp4")

for segment in segments:
    print(f"[{segment.start:.2f}s]  {segment.text}")
```

### 4.3 HuggingFace pipeline

```python
from transformers import pipeline
import torch

asr = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-small",
    device=0 if torch.cuda.is_available() else -1,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)

result = asr("audio.mp3", chunk_length_s=30, stride_length_s=5)
print(result["text"])
```

### 4.4 HuggingFace — distil-whisper (faster, same quality)

```python
from transformers import pipeline
import torch

asr = pipeline(
    "automatic-speech-recognition",
    model="distil-whisper/distil-large-v3",
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
)

result = asr("video.mp4", return_timestamps=True)
print(result["text"])

# Segments with timestamps
for chunk in result["chunks"]:
    print(f"{chunk['timestamp']}  {chunk['text']}")
```

### 4.5 SRT output — openai-whisper built-in writer

```python
import whisper
from whisper.utils import get_writer
from pathlib import Path

model = whisper.load_model("small")
result = model.transcribe("video.mp4")

writer = get_writer("srt", output_dir="./output")
writer(result, "video.mp4")
# Writes ./output/video.srt
```

### 4.6 SRT output — manual from faster-whisper

```python
from faster_whisper import WhisperModel

def seconds_to_srt_time(s):
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = int(s % 60)
    ms = int((s % 1) * 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"

model = WhisperModel("small", device="cpu", compute_type="int8")
segments, _ = model.transcribe("video.mp4")

with open("output.srt", "w", encoding="utf-8") as f:
    for i, seg in enumerate(segments, 1):
        f.write(f"{i}\n")
        f.write(f"{seconds_to_srt_time(seg.start)} --> {seconds_to_srt_time(seg.end)}\n")
        f.write(f"{seg.text.strip()}\n\n")

print("Saved output.srt")
```

### 4.7 Word-level timestamps — WhisperX

```bash
pip install whisperx
```

```python
import whisperx

device = "cuda" if torch.cuda.is_available() else "cpu"

model = whisperx.load_model("small", device, language="en")
audio = whisperx.load_audio("audio.mp3")
result = model.transcribe(audio, batch_size=16)

# Align for precise word-level timing
model_a, metadata = whisperx.load_align_model(language_code="en", device=device)
result = whisperx.align(result["segments"], model_a, metadata, audio, device)

for segment in result["segments"]:
    for word in segment["words"]:
        print(f"[{word['start']:.3f}s – {word['end']:.3f}s]  {word['word']}")
```

---

## 5. Video Handling

Whisper (all variants) can consume video files directly — it extracts the audio internally via FFmpeg. No manual extraction step needed in most cases.

If you need more control (e.g. specific sample rate, mono conversion):

```python
import subprocess

subprocess.run([
    "ffmpeg", "-i", "video.mp4",
    "-vn",           # strip video
    "-ar", "16000",  # 16 kHz sample rate (Whisper native)
    "-ac", "1",      # mono
    "-f", "wav",
    "audio.wav"
], check=True)
```

> **FFmpeg 8.0+** added native Whisper integration — you can transcribe directly in FFmpeg without Python. Cutting-edge but not yet widely adopted.

---

## 6. HuggingFace Model Caching

Models download automatically on first use to:

```
C:\Users\<you>\.cache\huggingface\hub\
```

**No HF account or token required** for any public OpenAI Whisper or distil-whisper model.

To use a custom cache location:

```python
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    "openai/whisper-small",
    cache_dir="D:/models"
)
```

To use offline after initial download, set:

```bash
set TRANSFORMERS_OFFLINE=1
```

---

## 7. Windows Gotchas

| Problem | Fix |
|---|---|
| `ffmpeg not found` | Add `C:\FFmpeg\bin` to PATH and restart terminal; or use `faster-whisper` (bundles it) |
| CUDA not detected despite GPU | Install CUDA Toolkit 12.1+ separately (drivers alone aren't enough); reinstall torch with `--index-url .../cu121` |
| OOM / out of memory | Use smaller model; add `compute_type="int8"` in faster-whisper |
| Slow on CPU | Switch from `openai-whisper` to `faster-whisper`; use `int8` quantization |
| Special chars in filename | Pass path as Python string, not CLI argument |
| Long files crash | Split with `ffmpeg -f segment -segment_time 600`; or use `chunk_length_s=30` in HF pipeline |
| Antivirus blocking download | Allow Python in Windows Defender; pre-download models on allowed network |

---

## 8. References

- [OpenAI Whisper GitHub](https://github.com/openai/whisper)
- [faster-whisper GitHub](https://github.com/SYSTRAN/faster-whisper)
- [distil-whisper GitHub](https://github.com/huggingface/distil-whisper)
- [WhisperX GitHub](https://github.com/m-bain/whisperX)
- [HuggingFace Whisper model card](https://huggingface.co/openai/whisper-large-v3)
- [Modal: Choosing between Whisper variants](https://modal.com/blog/choosing-whisper-variants)
- [FFmpeg 8.0 native Whisper integration](https://www.rendi.dev/post/ffmpeg-8-0-part-1-using-whisper-for-native-video-transcription-in-ffmpeg/)
