"""GPU Lambda adapter (CuPy/CUDA). Same detector as the CPU adapter."""
import hashlib
import time
import uuid
from pathlib import Path

INIT_STARTED = time.time()
import cupy as cp  # noqa: E402

from detector import run  # noqa: E402
from s3_event import resolve  # noqa: E402

DETECTOR_SHA256 = hashlib.sha256((Path(__file__).parent / "detector.py").read_bytes()).hexdigest()
ENVIRONMENT = {"id": uuid.uuid4().hex[:12], "initialized_at": INIT_STARTED,
               "init_ms": round((time.time() - INIT_STARTED) * 1000, 1), "invocation": 0}


def handler(event, context):
    ENVIRONMENT["invocation"] += 1  # concurrency is 1 per environment
    start = time.perf_counter()
    batch = resolve(event)  # S3 events: GET + sha256 check; inline events: no-op
    read = time.perf_counter()
    result = run(batch, cp)
    cp.cuda.Device().synchronize()  # every queued kernel has finished before the timer stops
    end = time.perf_counter()
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
    return {
        **result,
        "device": device.decode() if isinstance(device, bytes) else device,
        "request_id": context.aws_request_id,
        "handler_ms": round((end - start) * 1000, 3),  # s3_read_ms + detector_ms
        "s3_read_ms": round((read - start) * 1000, 3),
        "detector_ms": round((end - read) * 1000, 3),
        "detector_sha256": DETECTOR_SHA256,
        "environment": dict(ENVIRONMENT),
    }
