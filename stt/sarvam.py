"""Sarvam STT (saaras:v3) + confidence gating."""

from __future__ import annotations

import asyncio
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import httpx

from config import get_settings
from models import STTInput, STTOutput

log = logging.getLogger(__name__)

_OK = ("wav", "mp3", "mpeg", "aac", "flac", "ogg", "m4a", "mp4", "aiff", "amr")


def _bcp47(code: str | None) -> str | None:
    if not code or code.lower() in {"unknown", "auto"}:
        return "unknown"
    if "-" in code:
        return code
    return f"{code.lower()}-IN"


def _needs_wav(audio: bytes, mime: str) -> bool:
    m = (mime or "").lower()
    if "webm" in m:
        return True
    if any(x in m for x in _OK):
        return False
    return audio[:4] == b"\x1a\x45\xdf\xa3"  # EBML / WebM


def _to_wav(audio: bytes, mime: str) -> tuple[bytes, str]:
    if not _needs_wav(audio, mime):
        return audio, mime or "audio/wav"
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Sarvam STT rejects WebM; install ffmpeg to convert mic audio")
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td) / "in.webm", Path(td) / "out.wav"
        src.write_bytes(audio)
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
             "-ar", "16000", "-ac", "1", str(dst)],
            capture_output=True, timeout=30,
        )
        if proc.returncode != 0 or not dst.is_file() or dst.stat().st_size == 0:
            raise RuntimeError(f"ffmpeg: {proc.stderr.decode(errors='replace')[:400]}")
        return dst.read_bytes(), "audio/wav"


async def transcribe(inp: STTInput) -> STTOutput:
    s = get_settings()
    if not s.sarvam_api_key:
        raise RuntimeError("SARVAM_API_KEY not set")

    audio = inp.audio_bytes
    if audio is None and inp.audio_path:
        with open(inp.audio_path, "rb") as f:
            audio = f.read()
    if not audio:
        raise ValueError("audio_bytes or audio_path required")

    audio, mime = await asyncio.to_thread(_to_wav, audio, inp.mime_type or "")
    data = {
        "model": s.sarvam_stt_model,
        "mode": s.sarvam_stt_mode,
        "language_code": _bcp47(inp.language_code),
    }
    ext = "wav" if "wav" in mime else "mp3" if "mp3" in mime or "mpeg" in mime else "audio"
    files = {"file": (f"audio.{ext}", audio, mime)}
    headers = {"api-subscription-key": s.sarvam_api_key}

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(s.sarvam_stt_url, headers=headers, data=data, files=files)
        if resp.is_error:
            raise RuntimeError(f"Sarvam STT {resp.status_code}: {resp.text[:500]}")
        body = resp.json()

    transcript = (body.get("transcript") or "").strip()
    language = body.get("language_code") or inp.language_code or "en"
    if body.get("language_probability") is not None:
        confidence = float(body["language_probability"])
    else:
        confidence = 1.0 if transcript else 0.0

    needs_repeat = confidence < s.stt_confidence_threshold or not transcript
    if needs_repeat:
        log.info("STT low confidence=%.3f — ask user to repeat", confidence)
    return STTOutput(
        transcript=transcript,
        language=str(language).split("-")[0],
        confidence=confidence,
        needs_repeat=needs_repeat,
    )


if __name__ == "__main__":
    assert _needs_wav(b"\x1a\x45\xdf\xa3xxxx", "audio/webm")
    assert _needs_wav(b"\x1a\x45\xdf\xa3xxxx", "application/octet-stream")
    assert not _needs_wav(b"RIFF....WAVE", "audio/wav")
    print("ok")
