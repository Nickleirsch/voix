"""External tools and file I/O: ffmpeg decoding (cached), whisper.cpp transcription, WAV export."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections import deque
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import soundfile as sf

APP_DIR = Path(__file__).resolve().parent
WHISPER_DIR = APP_DIR / "vendor" / "whisper"
# Kept as "Clarity" so existing transcripts and edits stay found after the rename.
CACHE_DIR = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()) / "Clarity" / "cache"

PLAY_SR = 48000  # what the player and the exporter work with
ASR_SR = 16000   # whisper.cpp models are trained on 16 kHz mono

_PROGRESS_RE = re.compile(r"progress\s*=\s*(\d+)%")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _key(path: str) -> str:
    p = Path(path).resolve()
    st = p.stat()
    return hashlib.sha1(f"{p}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")).hexdigest()[:16]


def project_path(path: str) -> Path:
    return CACHE_DIR / f"{_key(path)}.project.json"


def _run(cmd) -> None:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                       encoding="utf-8", errors="replace", creationflags=_NO_WINDOW)
    if p.returncode != 0:
        raise RuntimeError(f"{Path(cmd[0]).name} failed (exit {p.returncode}):\n{p.stderr[-2000:]}")


def decode(path: str, sr: int) -> str:
    """Decode any ffmpeg-readable file to mono PCM WAV at sr. Cached on disk,
    keyed by path + size + mtime, so reopening a file is instant."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg was not found on PATH. Install ffmpeg and restart Voix.")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / f"{_key(path)}.{sr}.wav"
    if out.exists() and out.stat().st_size > 0:
        return str(out)
    tmp = out.with_name(out.name + ".part")
    _run([ffmpeg, "-y", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
          "-c:a", "pcm_s16le", "-f", "wav", str(tmp)])
    os.replace(tmp, out)
    return str(out)


def load_wav(path: str) -> Tuple[np.ndarray, int]:
    samples, sr = sf.read(path, dtype="float32", always_2d=False)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    return np.ascontiguousarray(samples, dtype=np.float32), int(sr)


def export_wav(path: str, samples: np.ndarray, sr: int) -> None:
    sf.write(path, samples, sr, subtype="PCM_16")


def _find_exe() -> str:
    for name in ("whisper-cli.exe", "main.exe"):
        p = WHISPER_DIR / name
        if p.exists():
            return str(p)
    raise FileNotFoundError(f"whisper-cli.exe not found in {WHISPER_DIR}.")


def _find_model() -> str:
    for sub in ("models", "model"):
        d = WHISPER_DIR / sub
        if d.is_dir():
            for name in ("ggml-base.en.bin", "ggml-base.bin", "ggml-small.en.bin", "ggml-tiny.en.bin"):
                if (d / name).exists():
                    return str(d / name)
            bins = sorted(d.glob("*.bin"))
            if bins:
                return str(bins[0])
    raise FileNotFoundError(f"No ggml model (.bin) found under {WHISPER_DIR}.")


def transcribe(wav_path: str, progress: Optional[Callable[[int], None]] = None, language: str = "en") -> dict:
    """Run whisper.cpp with word-level token output. Streams progress from its output."""
    exe = _find_exe()
    model = _find_model()
    out_base = str(Path(wav_path).with_suffix("")) + ".whisper"
    json_path = Path(out_base + ".json")
    json_path.unlink(missing_ok=True)

    cmd = [exe, "-m", model, "-f", wav_path, "-l", language, "-sow", "-ojf", "-pp", "-of", out_base]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", creationflags=_NO_WINDOW)
    tail: deque = deque(maxlen=40)
    assert proc.stdout is not None
    for line in proc.stdout:
        tail.append(line.rstrip())
        matches = _PROGRESS_RE.findall(line)
        if matches and progress:
            progress(int(matches[-1]))
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError("whisper-cli failed (exit %d):\n%s" % (rc, "\n".join(tail)))
    if not json_path.exists():
        raise RuntimeError("whisper-cli finished but wrote no JSON. Output:\n" + "\n".join(tail))
    return json.loads(json_path.read_text(encoding="utf-8"))
