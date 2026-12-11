"""Recompute every number in draft.md and docs/index.html from the shared run evidence, then check both agree.

  python3 article/table.py        # stdlib only, no AWS access; exit 1 if either is stale
"""
import base64
import hashlib
import html
import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE / "evidence" / "ct-20261210-202216-f22c"
# us-east-2 list prices in USD from the AWS price files fetched 2026-12-10T00:34Z. No credits, no free tier.
EC2_HOUR, LMI_HOUR, GB_SECOND, REQUEST = 0.8048, 0.078468, 0.0000166667, 0.20 / 1e6


def load(name):
    return json.loads((RUN / name).read_text())


def when(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def spread(values):
    return f"{statistics.median(values):.3f} ({min(values):.3f}–{max(values):.3f})"


def usd(amount):
    return f"${amount:,.2f}" if amount >= 1 else f"${amount:.4f}"


manifest, summary = load("manifest.json"), load("summary.json")
calls = [json.loads(line) for line in (RUN / "results.jsonl").read_text().splitlines()]
cpu, gpu = ([c for c in calls if c["backend"] == b] for b in ("cpu", "gpu"))
warm = {b: [c for c in side if not c["first_in_environment"]] for b, side in (("cpu", cpu), ("gpu", gpu))}

# Correctness: same input bytes on every call, and the same finding from both backends in every pair.
event_sha = hashlib.sha256((RUN / "pilot_event.json").read_bytes()).hexdigest()
same_bytes = all(c["event_sha256"] == event_sha for c in calls)
pairs = [(a, b) for a in cpu for b in gpu if a["pair"] == b["pair"]]
failures = sum(bool(a["result"] != b["result"] or a["problem"] or b["problem"]) for a, b in pairs)
flag = cpu[0]["result"]["flags"][0]

# Lambda's own duration per request, from the saved CloudWatch logs.
reported = {}
for name in RUN.glob("logs/*.json"):
    for entry in json.loads(name.read_text()):
        line = re.search(r"REPORT RequestId: (\S+)\s+Duration: ([\d.]+) ms", entry["message"])
        if line:
            reported[line[1]] = float(line[2])
        elif '"platform.report"' in entry["message"]:
            record = json.loads(entry["message"])["record"]
            reported[record["requestId"]] = record["metrics"]["durationMs"]
reported_warm = {b: statistics.median(reported[c["request_id"]] for c in warm[b]) for b in warm}

# The GPU instance's life, from CloudTrail, and the end of teardown, from the run's own clock.
trail = load("cloudtrail-instance.json")["events"]
launch = next(e for e in trail if e["event"] == "RunInstances" and e["state"] == "pending")
stops = [e for e in trail if e["event"] == "TerminateInstances"]
running_s = round((when(stops[0]["event_time"]) - when(launch["event_time"])).total_seconds())
gone_s = round((when(summary["timestamps"]["teardown-done"]) - when(launch["event_time"])).total_seconds())

# Dollars. CPU: billed time x memory + requests. GPU: instance time x (EC2 + management fee) + requests.
gb = manifest["settings"]["cpu"]["MemorySize"] / 1024
gpu_second = (EC2_HOUR + LMI_HOUR) / 3600
cpu_run = sum(c["billed_ms"] for c in cpu) / 1000 * gb * GB_SECOND + len(cpu) * REQUEST
gpu_run = [seconds * gpu_second + len(gpu) * REQUEST for seconds in (running_s, gone_s)]
cpu_busy = statistics.median(c["billed_ms"] for c in warm["cpu"]) / 1000 * gb * GB_SECOND + REQUEST
gpu_busy = reported_warm["gpu"] / 1000 * gpu_second + REQUEST
per_1000 = lambda dollars, clips=1: usd(dollars / clips * 1000)
gpu_range = f"{per_1000(gpu_run[0], len(gpu))} to {per_1000(gpu_run[1], len(gpu))}"

rows = [
    "| 1 | 5, measured | " + spread([c["handler_ms"] for c in warm["cpu"]]) + ", measured | "
    + spread([c["handler_ms"] for c in warm["gpu"]]) + f", measured | {failures} of {len(pairs)} pairs, measured | "
    + f"{per_1000(cpu_run, len(cpu))}, modeled | {gpu_range}, modeled |",
    "| 32 | 0 | unverified | unverified | unverified | unverified | unverified |",
    "| 256 | 0 | unverified | unverified | unverified | unverified | unverified |",
    f"| This run, one-off (6 clips per backend) | {per_1000(cpu_run, len(cpu))} | {gpu_range} |",
    f"| Always busy, one clip per call | {per_1000(cpu_busy)} | {per_1000(gpu_busy)} |",
]
quoted = [  # numbers the prose uses
    f"{flag['start_ms']}–{flag['end_ms']} ms", f"{flag['peak_hz']:,} Hz",
    f"{summary['setup_seconds']['gpu_ready']:.0f} seconds", f"{running_s} seconds", f"{gone_s} seconds",
    f"{sum(c['handler_ms'] for c in gpu):,.0f} ms", f"{gpu[0]['handler_ms']:,.0f} ms",
    f"{sum(c['billed_ms'] for c in cpu):,.0f} ms", f"{cpu[0]['billed_ms']:,.0f} ms",
    f"{cpu[0]['init_duration_ms']:,.0f} ms", f"{reported_warm['cpu']:.2f} ms", f"{reported_warm['gpu']:.2f} ms",
    usd(cpu_run), usd(gpu_run[0]), usd(gpu_run[1]), gpu[1]["device"], gpu[1]["backend_label"],
]

print(f"same input bytes on all {len(calls)} calls: {same_bytes}; GPU device: {sorted({c['device'] for c in gpu})}")
print("\n".join(rows))
print("quoted in the text:", ", ".join(quoted))
draft = (HERE / "draft.md").read_text()
stale = [text for text in rows + quoted if text not in draft]
print("draft.md agrees" if not stale else f"draft.md is stale: {stale}")

# The page: same table cells, quoted numbers and individual warm samples, as visible text.
page_html = (HERE.parent / "docs" / "index.html").read_text()
page = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page_html)))
page = re.sub(r" ([,)])", r"\1", page)  # "5, measured" stays one string when the label is wrapped in a tag
cells = [cell.strip() for row in rows for cell in row.strip("| ").split(" | ")]
samples = [f"{b.upper()} {c['handler_ms']:.3f} ms" for b in warm for c in warm[b]]
page_stale = [text for text in cells + quoted + samples if text not in page]
print("docs/index.html agrees" if not page_stale else f"docs/index.html is stale: {page_stale}")

# The listening clips: the draft's copies and the page's embedded audio are the fixture bytes.
fixtures = [(HERE.parent / "fixtures" / name).read_bytes() for name in ("clean.wav", "glitch.wav")]
embedded = [base64.b64decode(data) for data in re.findall(r'src="data:audio/wav;base64,([^"]+)"', page_html)]
clips_ok = [(HERE / n).read_bytes() for n in ("clip-a.wav", "clip-b.wav")] == fixtures == embedded
print(f"clip A = clean.wav, clip B = glitch.wav in draft and page: {clips_ok}")
sys.exit(bool(stale or page_stale) or not (same_bytes and clips_ok))
