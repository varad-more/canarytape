"""Runs INSIDE a built linux/amd64 image during `pilot.py build` (no network). Prints one JSON line.

Checks the image's own /var/task: layout, file hashes, imports, the NumPy path of the shared detector,
and the Lambda handler entry point (invoked on the CPU image; imported on the GPU image).
"""
import hashlib
import importlib
import json
import os
import platform
import sys
from types import SimpleNamespace

TASK = "/var/task"
sys.path.insert(0, TASK)
kind = sys.argv[1]
report = {
    "kind": kind,
    "python": platform.python_version(),
    "machine": platform.machine(),
    "files": sorted(os.listdir(TASK)),
    "sha256": {name: hashlib.sha256(open(os.path.join(TASK, name), "rb").read()).hexdigest()
               for name in os.listdir(TASK) if name.endswith(".py")},
}
event = json.load(open("/src/fixtures/glitch.json"))
try:
    import numpy
    import detector
    report["numpy"] = numpy.__version__
    report["numpy_path_flags"] = detector.run(event, numpy)["flags"]
except Exception as exc:
    report["detector_error"] = f"{type(exc).__name__}: {exc}"[:300]
try:
    import boto3
    report["boto3"] = boto3.__version__
except ImportError:
    report["boto3"] = None
try:
    module = importlib.import_module("cpu_handler" if kind == "cpu" else "handler")
    report["entry_point"] = callable(getattr(module, "handler", None))
    if kind == "cpu":
        result = module.handler(event, SimpleNamespace(aws_request_id="image-check"))
        report["handler_backend"], report["handler_flags"] = result["backend"], result["flags"]
        report["handler_detector_sha256"] = result.get("detector_sha256")
        report["handler_environment"] = result.get("environment", {}).get("invocation")
    else:
        report["cupy"] = sys.modules["cupy"].__version__
except Exception as exc:
    report["entry_error"] = f"{type(exc).__name__}: {exc}"[:300]
print(json.dumps(report))
