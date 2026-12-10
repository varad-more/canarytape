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
    result = run(resolve(event), cp)
    cp.cuda.Device().synchronize()  # every queued kernel has finished before the timer stops
    handler_ms = round((time.perf_counter() - start) * 1000, 3)
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
    return {
        **result,
        "device": device.decode() if isinstance(device, bytes) else device,
        "request_id": context.aws_request_id,
        "handler_ms": handler_ms,
        "detector_sha256": DETECTOR_SHA256,
        "environment": dict(ENVIRONMENT),
    }
