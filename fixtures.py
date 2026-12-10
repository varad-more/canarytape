"""Generate original one-second audio, the Lambda events, and a seeded 256-clip batch.

The batch input (fixtures/batch_event.json) holds only ids and audio. Expected findings and
byte hashes live in fixtures/batch_manifest.json, which is never sent to the detector.
Expectations come from how each window was generated, not from running the detector.
"""
import base64
import hashlib
import io
import json
import math
import random
import struct
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEED = 20261209
BATCH_SIZE = 256
BASE = (1000, 3200)  # (hz, amplitude) of the reference tone

# Named single-clip fixtures: window index -> (hz, amplitude) override.
NAMED = {
    "clean": {},
    "glitch": {6: (3000, 3200)},
    "shifted": {8: (3000, 3200)},
    "quiet": {3: (1000, 100)},  # amplitude 100 -> RMS ~70.9, below the RMS 100 threshold
}


def render(tones):
    """tones: one (hz, amplitude) per 100 ms window -> 8 kHz mono 16-bit PCM WAV bytes."""
    pcm = bytearray()
    for i in range(800 * len(tones)):
        hz, amplitude = tones[i // 800]
        pcm += struct.pack("<h", round(amplitude * math.sin(2 * math.pi * hz * i / 8000)))
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return stream.getvalue()


def named(name):
    tones = [BASE] * 10
    for window, tone in NAMED[name].items():
        tones[window] = tone
    return render(tones)


def plan_clip(rng):
    """Random clip with wide margins: normal windows RMS >= ~424, quiet windows RMS <= ~78,
    off-pitch tones sit on exact 10 Hz bins >20 Hz from 1000, drift tones are within +-20 Hz."""
    tones = [(1000, rng.randrange(600, 12001))] * 10
    expected = []
    for window in sorted(rng.sample(range(10), rng.choice([0, 0, 1, 1, 2, 3]))):
        kind = rng.choice(["off_pitch", "quiet", "drift"])
        if kind == "quiet":
            tones[window] = (rng.choice([1000, rng.randrange(20, 381) * 10]), rng.randrange(0, 111))
            expected.append({"start_ms": window * 100, "end_ms": window * 100 + 100,
                             "peak_hz": None, "reason": "quiet"})
        elif kind == "drift":
            tones[window] = (rng.choice([980, 990, 1010, 1020]), rng.randrange(600, 12001))
        else:
            hz = rng.choice([h for h in range(200, 3801, 10) if abs(h - 1000) > 20])
            tones[window] = (hz, rng.randrange(600, 12001))
            expected.append({"start_ms": window * 100, "end_ms": window * 100 + 100,
                             "peak_hz": hz, "reason": "off_pitch"})
    return tones, expected


def batch(seed=SEED, size=BATCH_SIZE):
    """-> (detector input event, manifest). Same seed, same bytes."""
    rng = random.Random(seed)
    clips, manifest = [], []
    for index in range(size):
        tones, expected = plan_clip(rng)
        data = render(tones)
        clip_id = f"s{seed}-{index:03d}"
        clips.append({"id": clip_id, "wav_base64": base64.b64encode(data).decode("ascii")})
        manifest.append({"id": clip_id, "sha256": hashlib.sha256(data).hexdigest(),
                         "bytes": len(data), "tones": tones, "expected_flags": expected})
    return {"clips": clips}, {"seed": seed, "clips": manifest}


def dump(obj):
    return json.dumps(obj, sort_keys=True) + "\n"


if __name__ == "__main__":
    directory = ROOT / "fixtures"
    directory.mkdir(exist_ok=True)
    for name in NAMED:
        data = named(name)
        (directory / f"{name}.wav").write_bytes(data)
        event = {"wav_base64": base64.b64encode(data).decode("ascii")}
        (directory / f"{name}.json").write_text(json.dumps(event) + "\n")
    event, manifest = batch()
    (directory / "batch_event.json").write_text(dump(event))
    (directory / "batch_manifest.json").write_text(dump(manifest))
