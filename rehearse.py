"""Offline verification: `python rehearse.py`. No network, no AWS.

Always runs the NumPy/CPU path. Also runs and cross-checks the CuPy/CUDA path when CuPy and a
CUDA device are usable. Prints summaries only, never WAV bytes or base64.
"""
import base64
import hashlib
import io
import json
import platform
import random
import struct
import sys
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import cpu_handler
import detector
import fixtures
import s3_event

FIX = Path(__file__).resolve().parent / "fixtures"
SUPPLIED_SHA256 = {  # WAVs as supplied in the original kit
    "clean": "550e2ce635a5df1e44cbb80b450bffc3a99e118bcc33aaa5d20c311eb33938f9",
    "glitch": "3ef3e3f91bf40a51f65707c8b347189d70543f70b6f7352941226f2ee518ff5a",
    "shifted": "712070659118f6eb6a8bd3d0bac1d549bcfb456e3a4b3e73c47d47358395b0ba",
}
EXPECTED = {
    "clean": [],
    "glitch": [{"start_ms": 600, "end_ms": 700, "peak_hz": 3000, "reason": "off_pitch"}],
    "shifted": [{"start_ms": 800, "end_ms": 900, "peak_hz": 3000, "reason": "off_pitch"}],
    "quiet": [{"start_ms": 300, "end_ms": 400, "peak_hz": None, "reason": "quiet"}],
}
CTX = SimpleNamespace(aws_request_id="local-rehearsal")
WAV_B64_PREFIX = "UklGR"  # base64 of b"RIFF": every WAV payload starts with it


def check(condition, message):
    if not condition:
        raise SystemExit(f"FAIL  {message}")


def ok(message):
    print(f"ok    {message}")


def b64(data):
    return base64.b64encode(data).decode("ascii")


def wav_bytes(pcm, rate=8000, channels=1, width=2):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((channels, width, rate, 0, "NONE", "not compressed"))
        wav.writeframes(pcm if isinstance(pcm, bytes) else np.asarray(pcm, "<i2").tobytes())
    return stream.getvalue()


def call(adapter, event):
    """Invoke a Lambda adapter; the JSON response must never carry audio."""
    response = json.loads(json.dumps(adapter(event, CTX)))
    text = json.dumps(response)
    check(WAV_B64_PREFIX not in text and "wav_base64" not in text, "response contains audio payload")
    return response


def rejects(adapter, event, payload):
    try:
        adapter(event, CTX)
    except ValueError as exc:
        message = str(exc)
        leaked = isinstance(payload, str) and len(payload) > 8 and payload[:16] in message
        check(not leaked and WAV_B64_PREFIX not in message and len(message) < 200,
              "error message echoes payload")
        return message
    raise SystemExit("FAIL  malformed input was accepted")


# ---- environment -------------------------------------------------------------------------
print(f"python  {platform.python_version()} {platform.python_implementation()} ({platform.platform()})")
print(f"numpy   {np.__version__}")
check("cupy" not in sys.modules, "CPU imports pulled in cupy")
adapters = {"NumPy/CPU": cpu_handler.handler}
try:
    import cupy as cp
    if cp.cuda.runtime.getDeviceCount() < 1:
        raise RuntimeError("no CUDA device")
    import handler as gpu_handler
    adapters["CuPy/CUDA"] = gpu_handler.handler
    print(f"cupy    {cp.__version__} (CUDA runtime {cp.cuda.runtime.runtimeGetVersion()})")
except Exception as exc:  # missing module, driver or device all mean: no GPU run here
    print(f"cupy    MISSING ({type(exc).__name__}: {exc}); GPU path not exercised")
print(f"backends under test: {', '.join(adapters)}\n")

# ---- fixtures ----------------------------------------------------------------------------
for name in fixtures.NAMED:
    data = fixtures.named(name)
    check(data == (FIX / f"{name}.wav").read_bytes(), f"{name}.wav differs from regeneration")
    check(json.loads((FIX / f"{name}.json").read_text()) == {"wav_base64": b64(data)},
          f"{name}.json does not hold {name}.wav")
    if name in SUPPLIED_SHA256:
        check(hashlib.sha256(data).hexdigest() == SUPPLIED_SHA256[name], f"{name}.wav drifted from kit")
ok("fixtures regenerate byte-identically; clean/glitch/shifted match the supplied kit hashes")

event, manifest = fixtures.batch()
again_event, again_manifest = fixtures.batch()
event_text, manifest_text = fixtures.dump(event), fixtures.dump(manifest)
check(event_text == fixtures.dump(again_event) and manifest_text == fixtures.dump(again_manifest),
      "same seed produced different batch")
check(event_text == (FIX / "batch_event.json").read_text(), "batch_event.json differs from seed")
check(manifest_text == (FIX / "batch_manifest.json").read_text(), "batch_manifest.json differs from seed")
check(fixtures.dump(fixtures.batch(fixtures.SEED + 1, 4)[0]) != fixtures.dump({"clips": event["clips"][:4]}),
      "seed does not affect output")
check(all(set(clip) == {"id", "wav_base64"} for clip in event["clips"]), "batch input carries expectations")
ids = [clip["id"] for clip in event["clips"]]
check(len(set(ids)) == len(ids) == 256 and ids == [m["id"] for m in manifest["clips"]], "ids not stable/unique")
check(all(hashlib.sha256(base64.b64decode(c["wav_base64"])).hexdigest() == m["sha256"]
          for c, m in zip(event["clips"], manifest["clips"])), "manifest hash mismatch")
expected_by_id = {m["id"]: m for m in manifest["clips"]}
reasons = [f["reason"] for m in manifest["clips"] for f in m["expected_flags"]]
drift = sum(hz != 1000 and abs(hz - 1000) <= 20 for m in manifest["clips"] for hz, _ in m["tones"])
ok(f"seed {fixtures.SEED}: 256 clips reproduce identical bytes "
   f"(event sha256 {hashlib.sha256(event_text.encode()).hexdigest()[:16]}, "
   f"manifest sha256 {hashlib.sha256(manifest_text.encode()).hexdigest()[:16]})")
ok(f"mix: {sum(not m['expected_flags'] for m in manifest['clips'])} clips with no flags, "
   f"{reasons.count('off_pitch')} off_pitch + {reasons.count('quiet')} quiet windows expected, "
   f"{drift} in-tolerance drift windows expected unflagged, flags at "
   f"{len({f['start_ms'] for m in manifest['clips'] for f in m['expected_flags']})}/10 positions")

class StubS3:  # stands in for boto3's S3 client; honours the byte Range like S3 does
    def __init__(self, body):
        self.body = body

    def get_object(self, Bucket, Key, Range):
        return {"Body": io.BytesIO(self.body[: int(Range.rsplit("-", 1)[1]) + 1])}


s3_batch = {"clips": event["clips"][:32]}
s3_body = fixtures.dump(s3_batch).encode()
s3_ref = {"s3": {"bucket": "run-bucket", "key": "batch-032.json", "sha256": hashlib.sha256(s3_body).hexdigest()}}
check(s3_event.resolve(s3_ref, StubS3(s3_body)) == s3_batch, "S3 event did not resolve to its batch")
check(s3_event.resolve({"wav_base64": "x"}) == {"wav_base64": "x"}, "inline event altered by S3 resolver")
for bad_ref, body in [({"s3": {**s3_ref["s3"], "sha256": "0" * 64}}, s3_body),
                      (s3_ref, s3_body + b" " * s3_event.MAX_OBJECT_BYTES),
                      ({**s3_ref, "clips": []}, s3_body)]:
    try:
        s3_event.resolve(bad_ref, StubS3(body))
        raise SystemExit("FAIL  bad S3 event accepted")
    except ValueError:
        pass
ok("S3 batch event: hash-checked object resolves to the identical batch; wrong hash, >8 MiB, extra keys rejected")

real_client, s3_event.default_client = s3_event.default_client, lambda: StubS3(s3_body)  # stub what the handlers use
for label, adapter in adapters.items():
    out = call(adapter, s3_ref)
    check(out["clips_checked"] == 32 and [r["sha256"] for r in out["results"]] == [m["sha256"] for m in manifest["clips"][:32]]
          and 0 <= out["s3_read_ms"] and 0 < out["detector_ms"]
          and abs(out["s3_read_ms"] + out["detector_ms"] - out["handler_ms"]) < 0.01, f"{label}: S3 read time not reported separately")
s3_event.default_client = real_client
ok(f"handlers on an S3 event ({', '.join(adapters)}): s3_read_ms + detector_ms = handler_ms, 32 clips checked")

clean_pcm = np.frombuffer(fixtures.named("clean")[44:], "<i2")
tie_pcm = np.zeros(8000, "<i2")
tie_pcm[0::8], tie_pcm[4::8] = 3200, -3200  # exactly equal 1000 Hz and 3000 Hz components
tie_spectrum = np.abs(np.fft.rfft(tie_pcm[:800].astype(np.float64) * detector.HANN))
check(abs(tie_spectrum[100] - tie_spectrum[300]) <= detector.TIE_RTOL * tie_spectrum.max()
      and tie_spectrum.argmax() in (100, 300), "tie fixture is not a tie")
square = np.tile([1, 1, 1, 1, -1, -1, -1, -1], 1000)  # 1000 Hz square wave: RMS == |amplitude|
edge_pcm = square * np.repeat([100, 99] * 5, 800)       # even windows RMS exactly 100, odd 99
edge_expected = [{"start_ms": w * 100, "end_ms": w * 100 + 100, "peak_hz": None, "reason": "quiet"}
                 for w in range(1, 10, 2)]
renamed_dir = Path(tempfile.mkdtemp())
renamed = renamed_dir / "take-07-renamed.wav"
renamed.write_bytes((FIX / "glitch.wav").read_bytes())

malformed = {  # label -> wav_base64 value
    "not base64": "!!not-base64!!",
    "not RIFF": b64(b"plain text, not audio at all"),
    "header cut": b64(fixtures.named("clean")[:30]),
    "pcm cut": b64(fixtures.named("clean")[:-100]),
    "stereo": b64(wav_bytes(np.repeat(clean_pcm[:4000], 2), channels=2)),
    "16 kHz": b64(wav_bytes(clean_pcm, rate=16000)),
    "8-bit": b64(wav_bytes(bytes(8000), width=1)),
    "float tag": b64(fixtures.named("clean")[:20] + struct.pack("<H", 3) + fixtures.named("clean")[22:]),
    "not a string": 12345,
    "oversized": "A" * 700004,
}
length_rule = {  # valid WAVs that break the frame-count rules
    "partial window": b64(wav_bytes(clean_pcm[:850])),
    "empty": b64(wav_bytes(clean_pcm[:0])),
}
padded = fixtures.named("clean") + b"LIST" + struct.pack("<I", 1000) + bytes(1000)  # valid, 17052 bytes
two_seconds = b64(wav_bytes(np.concatenate([clean_pcm, clean_pcm])))

# ---- per backend -------------------------------------------------------------------------
order = list(range(256))
random.Random(1).shuffle(order)  # batch order differs from manifest order
shuffled = [event["clips"][i] for i in order]
by_backend = {}

for label, adapter in adapters.items():
    print(f"\n[{label}]")
    for name, expected in EXPECTED.items():
        result = call(adapter, json.loads((FIX / f"{name}.json").read_text()))
        check(result["backend"] == label and result["windows_checked"] == 10 and result["flags"] == expected,
              f"{name}: {result['flags']}")
        print(f"ok    {name:<8} {json.dumps({k: result[k] for k in ('backend', 'windows_checked', 'flags')})}")

    single = call(adapter, {"wav_base64": b64(renamed.read_bytes())})["flags"]
    batched = call(adapter, {"clips": [{"id": "take-07-renamed", "wav_base64": b64(renamed.read_bytes())}]})
    check(single == batched["results"][0]["flags"] == EXPECTED["glitch"], "renamed fixture changed finding")
    ok(f"renamed fixture {renamed.name} -> same finding as glitch.wav (single and batch)")

    tie = call(adapter, {"wav_base64": b64(wav_bytes(tie_pcm))})
    check(tie["flags"] == [], f"tie handling: {tie['flags']}")
    ok("tie: equal 1000/3000 Hz peaks resolve to the lowest bin (1000 Hz) -> no flag")

    edge = call(adapter, {"wav_base64": b64(wav_bytes(edge_pcm))})
    check(edge["flags"] == edge_expected, f"RMS threshold edge: {edge['flags']}")
    ok("RMS edge: exactly 100 is not quiet, 99 is quiet (exact integer energy test)")

    sizes = {}
    for size in (1, 32, 256):
        got, calls = {}, 0
        for start in range(0, 256, size):
            chunk = shuffled[start:start + size]
            response = call(adapter, {"clips": chunk})
            calls += 1
            check(response["backend"] == label and response["clips_checked"] == len(chunk)
                  and response["windows_checked"] == 10 * len(chunk)
                  and [r["id"] for r in response["results"]] == [c["id"] for c in chunk], "batch shape")
            got.update((r["id"], r) for r in response["results"])
        wrong = [i for i, m in expected_by_id.items()
                 if got[i]["sha256"] != m["sha256"] or got[i]["flags"] != m["expected_flags"]]
        check(len(got) == 256 and not wrong, f"batch size {size}: mismatched ids {wrong[:5]}")
        sizes[size] = got
        ok(f"batch size {size:>3}: {calls:>3} calls, 256/256 ids map to manifest hash + expected findings")
    check(sizes[1] == sizes[32] == sizes[256], "batch size changes results")

    mismatch = [c["id"] for c in event["clips"]
                if call(adapter, {"wav_base64": c["wav_base64"]})["flags"] != sizes[256][c["id"]]["flags"]]
    check(not mismatch, f"single vs batch differ: {mismatch[:5]}")
    ok("single-clip vs batch: 256/256 clips identical")
    by_backend[label] = sizes[256]

    good = event["clips"][:2]
    for name, value in malformed.items():
        single_error = rejects(adapter, {"wav_base64": value}, value)
        batch_error = rejects(adapter, {"clips": [good[0], {"id": "bad-1", "wav_base64": value}, good[1]]}, value)
        check(batch_error == f"clip bad-1: {single_error}", f"{name}: '{single_error}' vs '{batch_error}'")
    for name, value in length_rule.items():
        rejects(adapter, {"wav_base64": value}, value)
        check(rejects(adapter, {"clips": [{"id": "bad-1", "wav_base64": value}]}, value)
              == "clip bad-1: Batch clips must be exactly 1 second", name)
    ok(f"malformed: {len(malformed)} cases rejected with the same message on single and batch, "
       f"{len(length_rule)} length-rule cases rejected on both; no payload in errors")

    check(call(adapter, {"wav_base64": two_seconds})["windows_checked"] == 20, "2 s single WAV")
    check(call(adapter, {"wav_base64": b64(padded)})["flags"] == [], "padded single WAV")
    bounds = {
        "257 clips": {"clips": [good[0]] * 257},
        "0 clips": {"clips": []},
        "clips not a list": {"clips": "x"},
        "duplicate id": {"clips": [good[0], good[0]]},
        "bad id": {"clips": [{"id": "../etc/passwd", "wav_base64": good[0]["wav_base64"]}]},
        "long id": {"clips": [{"id": "x" * 65, "wav_base64": good[0]["wav_base64"]}]},
        "2 s clip": {"clips": [{"id": "long", "wav_base64": two_seconds}]},
        "clip > 16 KiB decoded": {"clips": [{"id": "padded", "wav_base64": b64(padded)}]},
        "both keys": {"clips": good, "wav_base64": good[0]["wav_base64"]},
    }
    for name, bad_event in bounds.items():
        rejects(adapter, bad_event, None)
    check(rejects(adapter, [], None) == "Event must be a JSON object", "non-object event")
    ok(f"bounds: {len(bounds) + 1} oversize/ambiguous batch events rejected; "
       f"valid 2 s and padded WAVs still accepted on the single path")

if len(by_backend) > 1:
    check(len({json.dumps(v, sort_keys=True) for v in by_backend.values()}) == 1, "backends disagree")
    ok("NumPy/CPU and CuPy/CUDA results identical for all 256 clips")

print(f"\nPASS  backend(s) exercised: {', '.join(adapters)}"
      + ("" if "CuPy/CUDA" in adapters else "; CuPy/CUDA NOT exercised (no CuPy/GPU here)"))
