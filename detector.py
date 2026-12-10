"""Find off-pitch windows in 8 kHz mono PCM calibration recordings.

One array path serves NumPy (CPU) and CuPy (GPU): pass the module as `xp`.
This file never imports CuPy, so a CPU install needs no CUDA stack.
"""
import base64
import hashlib
import io
import re
import struct
import wave

import numpy as np

SAMPLE_RATE = 8000
WINDOW = 800                      # 100 ms
MAX_SECONDS = 30                  # single-WAV event
CLIP_FRAMES = SAMPLE_RATE         # batch clips are exactly 1 s
MAX_BATCH = 256                   # 256 * 16 KiB as base64 stays under Lambda's 6 MB sync payload
MAX_WAV_BYTES = 525000            # decoded; same as the original 700000-char base64 cap
MAX_CLIP_BYTES = 16384            # decoded; a 1 s clip is 16044 bytes
QUIET_RMS = 100                   # existing threshold
EXPECTED_HZ, TOLERANCE_HZ = 1000, 20
TIE_RTOL = 1e-9                   # bins within this of the peak count as tied; lowest bin wins
ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}")

HANN = np.hanning(WINDOW)         # float64, symmetric; built once on host, same bits for both backends
BACKENDS = {"numpy": "NumPy/CPU", "cupy": "CuPy/CUDA"}


def read_pcm(encoded, max_bytes):
    """Decode base64 WAV to int16 PCM with one set of rules for every path. Errors never echo the payload."""
    if not isinstance(encoded, str) or len(encoded) > -(-max_bytes // 3) * 4:
        raise ValueError("Provide a short WAV file in wav_base64")
    try:
        raw = base64.b64decode(encoded, validate=True)
        with wave.open(io.BytesIO(raw), "rb") as wav:
            layout = (wav.getnchannels(), wav.getsampwidth(), wav.getframerate())
            count = wav.getnframes()
            data = wav.readframes(count)
    except (ValueError, EOFError, wave.Error, struct.error) as exc:   # binascii.Error is a ValueError
        raise ValueError(f"Malformed WAV: {str(exc) or type(exc).__name__}") from None
    if layout != (1, 2, SAMPLE_RATE):
        raise ValueError("Expected mono 16-bit PCM WAV at 8000 Hz")
    if len(data) != count * 2:
        raise ValueError("Truncated PCM audio")
    return np.frombuffer(data, dtype="<i2"), raw


def scan(pcm, xp):
    """pcm: host int16 array (clips, samples), samples a multiple of WINDOW -> flag list per clip.

    One host->device copy, one vectorized transform over clips x windows, small results copied back.
    """
    frames = xp.asarray(pcm).reshape(len(pcm), -1, WINDOW)
    energy = (frames.astype(xp.int64) ** 2).sum(axis=-1)                 # exact, order-independent
    quiet = energy < QUIET_RMS ** 2 * WINDOW                              # RMS < 100, no rounding
    spectrum = xp.abs(xp.fft.rfft(frames.astype(xp.float64) * xp.asarray(HANN), axis=-1))
    near_top = spectrum >= spectrum.max(axis=-1, keepdims=True) * (1 - TIE_RTOL)
    peak_bin = xp.where(near_top, xp.arange(spectrum.shape[-1]), spectrum.shape[-1]).min(axis=-1)
    peaks = (peak_bin * SAMPLE_RATE // WINDOW).tolist()
    quiet = quiet.tolist()
    return [
        [
            {
                "start_ms": w * 100,
                "end_ms": (w + 1) * 100,
                "peak_hz": None if q else hz,
                "reason": "quiet" if q else "off_pitch",
            }
            for w, (q, hz) in enumerate(zip(clip_quiet, clip_peaks))
            if q or abs(hz - EXPECTED_HZ) > TOLERANCE_HZ
        ]
        for clip_quiet, clip_peaks in zip(quiet, peaks)
    ]


def analyze(event, xp):
    """Single-WAV event: {"wav_base64": ...}, 0.1-30 s in whole 100 ms windows."""
    pcm, _ = read_pcm(event.get("wav_base64"), MAX_WAV_BYTES)
    if not WINDOW <= len(pcm) <= SAMPLE_RATE * MAX_SECONDS or len(pcm) % WINDOW:
        raise ValueError("Use 0.1 to 30 seconds in whole 100 ms windows")
    return {
        "window_ms": 100,
        "windows_checked": len(pcm) // WINDOW,
        "backend": BACKENDS[xp.__name__],
        "flags": scan(pcm[None], xp)[0],
    }


def analyze_batch(event, xp):
    """Batch event: {"clips": [{"id": ..., "wav_base64": ...}, ...]}, each clip exactly 1 s."""
    clips = event.get("clips")
    if not isinstance(clips, list) or not 1 <= len(clips) <= MAX_BATCH:
        raise ValueError(f"Provide 1 to {MAX_BATCH} clips")
    ids, pcm, hashes = [], [], []
    for position, clip in enumerate(clips):
        clip_id = clip.get("id") if isinstance(clip, dict) else None
        if not isinstance(clip_id, str) or not ID_PATTERN.fullmatch(clip_id):
            raise ValueError(f"clip #{position}: id must match {ID_PATTERN.pattern}")
        if clip_id in ids:
            raise ValueError(f"clip {clip_id}: duplicate id")
        try:
            samples, raw = read_pcm(clip.get("wav_base64"), MAX_CLIP_BYTES)
            if len(samples) != CLIP_FRAMES:
                raise ValueError("Batch clips must be exactly 1 second")
        except ValueError as exc:
            raise ValueError(f"clip {clip_id}: {exc}") from None
        ids.append(clip_id)
        pcm.append(samples)
        hashes.append(hashlib.sha256(raw).hexdigest())
    flags = scan(np.stack(pcm), xp)
    return {
        "window_ms": 100,
        "clips_checked": len(ids),
        "windows_checked": len(ids) * CLIP_FRAMES // WINDOW,
        "backend": BACKENDS[xp.__name__],
        "results": [{"id": i, "sha256": h, "flags": f} for i, h, f in zip(ids, hashes, flags)],
    }


def run(event, xp):
    """Route a Lambda event to the single-WAV or batch path."""
    if not isinstance(event, dict):
        raise ValueError("Event must be a JSON object")
    if "clips" in event and "wav_base64" in event:
        raise ValueError("Send either wav_base64 or clips, not both")
    return analyze_batch(event, xp) if "clips" in event else analyze(event, xp)
