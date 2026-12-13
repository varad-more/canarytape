"""Recompute every number in draft.md and docs/index.html from the shared run evidence, then check both agree.

  python3 article/table.py        # stdlib only, no AWS access; exit 1 if either is stale
"""
import base64
import hashlib
import html
import math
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

def durations(run):
    """Lambda's own duration per request, from the saved CloudWatch logs (CPU REPORT lines, GPU platform.report)."""
    found = {}
    for name in run.glob("logs/*.json"):
        for entry in json.loads(name.read_text()):
            line = re.search(r"REPORT RequestId: (\S+)\s+Duration: ([\d.]+) ms", entry["message"])
            if line:
                found[line[1]] = float(line[2])
            elif '"platform.report"' in entry["message"]:
                record = json.loads(entry["message"])["record"]
                found[record["requestId"]] = record["metrics"]["durationMs"]
    return found


reported = durations(RUN)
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
per_1000 = lambda dollars, clips=1: usd(dollars / clips * 1000)  # noqa: E731


def money(x):
    """Two significant digits, never fewer than two decimals: $9.36, $0.031, $0.000052."""
    return f"${x:,.{max(2, 1 - math.floor(math.log10(x)))}f}"


def ms(v):
    return f"{v:.2f}" if v < 10 else f"{v:.1f}"


def mr(values):
    return f"{ms(statistics.median(values))} ({ms(min(values))}–{ms(max(values))})"


def bill_of(path, cpu_calls, memory_gb):
    """One day's bill (one Cost Explorer request, $0.01; daily, us-east-2 rows, credits excluded): billed g6.xlarge
    seconds, billed GPU dollars, and whether the bill's Lambda GB-seconds equal the run's CPU billed time."""
    rows = {row["usage_type"]: row for row in json.loads(path.read_text())["rows"]}
    gpu_rows = ("USE2-BoxUsage:g6.xlarge", "USE2-Lambda-Managed-Instances-Request",
                "USE2-Lambda-Managed-Instances-g6.xlarge-Management-Hours")
    return (round(rows["USE2-BoxUsage:g6.xlarge"]["quantity"] * 3600), sum(rows[k]["unblended_usd"] for k in gpu_rows),
            rows["USE2-Lambda-GB-Second"]["quantity"] == round(sum(c["billed_ms"] for c in cpu_calls) / 1000 * memory_gb, 3))


billed_s, gpu_billed, bill_matches_cpu = bill_of(RUN / "bill-2026-12-10.json", cpu, gb)

# ---- Batch study: run ct-20261211-213643-f0e7, one S3 object per size, read by both backends ----
STUDY = HERE / "evidence" / "ct-20261211-213643-f0e7"
s_manifest = json.loads((STUDY / "manifest.json").read_text())
s_calls = [json.loads(line) for line in (STUDY / "results.jsonl").read_text().splitlines()]
corpus = json.loads((HERE.parent / "fixtures" / "batch_event.json").read_text())["clips"]
truth = {c["id"]: c for c in json.loads((HERE.parent / "fixtures" / "batch_manifest.json").read_text())["clips"]}
batches = {b["size"]: b for b in s_manifest["batch_study"]["batches"]}
study = [c for c in s_calls if c.get("phase") == "study"]
s_gb = s_manifest["settings"]["cpu"]["MemorySize"] / 1024

# Inputs: each object is the first N clips of the seeded corpus, and every call at that size sent that object's event.
inputs_ok = all(hashlib.sha256((json.dumps({"clips": corpus[:n]}, sort_keys=True) + "\n").encode()).hexdigest() == b["sha256"]
                and b["clip_ids"] == [c["id"] for c in corpus[:n]] for n, b in batches.items()) and all(
                c["event_sha256"] == batches[c["size"]]["event_sha256"] for c in study)


def answer(c):
    name = "-".join([c["phase"], *(str(c[k]) for k in ("size", "pair") if k in c), c["backend"]])
    return [(r["id"], r["sha256"], r["flags"]) for r in json.loads((STUDY / "responses" / f"{name}.json").read_text())["results"]]


# Every returned clip against the independent ground truth, and CPU against GPU, from the saved responses.
got = {(c["size"], c["pair"], c["backend"]): answer(c) for c in study}
truth_ok = all(v == [(i, truth[i]["sha256"], truth[i]["expected_flags"]) for i in batches[k[0]]["clip_ids"]] for k, v in got.items())
s_pairs = {n: sorted({k[1] for k in got if k[0] == n}) for n in batches}
s_failures = {n: sum(got[(n, p, "cpu")] != got[(n, p, "gpu")] for p in s_pairs[n]) for n in batches}
warm_pairs = {n: [p for p in s_pairs[n] if p >= 0 and all(c["warm"] for c in study if c["size"] == n and c["pair"] == p)]
              for n in batches}
s_reported = durations(STUDY)


def side(n, kind, key):
    found = [c for c in study if c["size"] == n and c["backend"] == kind and c["pair"] in warm_pairs[n]]
    return [s_reported[c["request_id"]] if key == "reported_ms" else c[key] for c in found]


busy = {n: (statistics.median(side(n, "cpu", "billed_ms")) / 1000 * s_gb * GB_SECOND + REQUEST,
            statistics.median(side(n, "gpu", "reported_ms")) / 1000 * gpu_second + REQUEST) for n in batches}
busy = {n: (cpu_call / n * 1000, gpu_call / n * 1000) for n, (cpu_call, gpu_call) in busy.items()}  # per 1,000 clips

s_trail = sorted(json.loads((STUDY / "cloudtrail-instance.json").read_text())["events"], key=lambda e: e["event_time"])
s_launch = next(e for e in s_trail if e["event"] == "RunInstances" and e["state"] == "pending")
s_running = round((when(next(e for e in s_trail if e["event"] == "TerminateInstances")["event_time"])
                   - when(s_launch["event_time"])).total_seconds())
s_clips = {k: sum(c["clips_checked"] for c in s_calls if c["backend"] == k) for k in ("cpu", "gpu")}
s_count = {k: sum(c["backend"] == k for c in s_calls) for k in ("cpu", "gpu")}
s_cpu_run = sum(c["billed_ms"] for c in s_calls if c["backend"] == "cpu") / 1000 * s_gb * GB_SECOND + s_count["cpu"] * REQUEST
s_billed_s, s_gpu_billed, s_bill_matches_cpu = bill_of(STUDY / "bill-2026-12-11.json",
                                                      [c for c in s_calls if c["backend"] == "cpu"], s_gb)


def first_clear(key):
    """First size where every warm GPU sample beats every warm CPU sample; returns (size, margin in ms)."""
    for n in sorted(batches):
        c, g = side(n, "cpu", key), side(n, "gpu", key)
        if max(g) < min(c):
            return n, min(c) - max(g)
    return None, None


clear = {key: first_clear(key) for key in ("detector_ms", "handler_ms", "client_ms")}
cheaper = next((n for n in sorted(batches) if busy[n][1] < busy[n][0]), None)
ratio = lambda key, n=256: statistics.median(side(n, "cpu", key)) / statistics.median(side(n, "gpu", key))  # noqa: E731
s_first_gpu = next(c for c in s_calls if c["backend"] == "gpu" and c["first_in_environment"])

rows = [  # results table, where-the-time-goes table, cost table
    *(f"| {n} | {len(warm_pairs[n])}, measured | {mr(side(n, 'cpu', 'handler_ms'))}, measured | "
      f"{mr(side(n, 'gpu', 'handler_ms'))}, measured | {s_failures[n]} of {len(s_pairs[n])} pairs "
      f"({len(s_pairs[n]) * n:,} clips), measured | {money(busy[n][0])}, modeled | {money(busy[n][1])}, modeled |"
      for n in sorted(batches)),
    *(f"| {n} | {mr(side(n, 'cpu', 'client_ms'))} | {mr(side(n, 'gpu', 'client_ms'))} | {mr(side(n, 'cpu', 's3_read_ms'))} | "
      f"{mr(side(n, 'gpu', 's3_read_ms'))} | {mr(side(n, 'cpu', 'detector_ms'))} | {mr(side(n, 'gpu', 'detector_ms'))} |"
      for n in sorted(batches)),
    f"| Pilot, one-off, 6 clips sent inline | {per_1000(cpu_run, len(cpu))}, modeled | {money(gpu_billed / len(gpu) * 1000)}, measured (bill) |",
    f"| Batch study, one-off, {s_clips['cpu']:,} clips checked per backend | {money(s_cpu_run / s_clips['cpu'] * 1000)}, modeled | "
    f"{money(s_gpu_billed / s_clips['gpu'] * 1000)}, measured (bill) |",
    f"| Always busy, 256 clips per call | {money(busy[256][0])}, modeled | {money(busy[256][1])}, modeled |",
]
quoted = [  # numbers the prose uses
    f"{flag['start_ms']}–{flag['end_ms']} ms", f"{flag['peak_hz']:,} Hz",
    f"{summary['setup_seconds']['gpu_ready']:.0f} seconds", f"{running_s} seconds", f"{gone_s} seconds",
    f"{sum(c['handler_ms'] for c in gpu):,.0f} ms", f"{gpu[0]['handler_ms']:,.0f} ms",
    f"{sum(c['billed_ms'] for c in cpu):,.0f} ms", f"{cpu[0]['billed_ms']:,.0f} ms",
    f"{cpu[0]['init_duration_ms']:,.0f} ms", f"{reported_warm['cpu']:.2f} ms", f"{reported_warm['gpu']:.2f} ms",
    usd(cpu_run), usd(gpu_run[0]), usd(gpu_run[1]), usd(gpu_billed), f"{billed_s} seconds",
    gpu[1]["device"], gpu[1]["backend_label"],
    spread([c["handler_ms"] for c in warm["cpu"]]), spread([c["handler_ms"] for c in warm["gpu"]]),
    f"{s_running} seconds", f"{s_first_gpu['handler_ms']:,.0f} ms", f"{s_clips['cpu']:,} clips",
    f"{clear['client_ms'][1]:.1f} ms", f"{ratio('detector_ms'):.1f} times", f"{ratio('handler_ms'):.1f} times",
    f"{busy[256][1] / busy[256][0]:.1f} times",
    f"{statistics.median(side(256, 'gpu', 's3_read_ms')):.1f} of {statistics.median(side(256, 'gpu', 'handler_ms')):.1f} ms",
    f"{s_count['cpu'] + s_count['gpu']} calls", f"{s_billed_s} seconds", usd(s_gpu_billed), s_launch["event_time"][11:19],
    next(e for e in s_trail if e["event"] == "TerminateInstances")["event_time"][11:19],
]
print(f"study: inputs match the corpus and events: {inputs_ok}; every clip matches the ground truth: {truth_ok}; "
      f"clips compared: {sum(len(v) for v in got.values()):,}; CPU usage on both bills matches: {bill_matches_cpu and s_bill_matches_cpu}")
print(f"first size with a clear GPU advantage: {clear}; cheaper when always busy: {cheaper}")
same_bytes = same_bytes and inputs_ok and truth_ok and bill_matches_cpu and s_bill_matches_cpu

print(f"same input bytes on all {len(calls)} calls: {same_bytes}; GPU device: {sorted({c['device'] for c in gpu})}")
print("\n".join(rows))
print("quoted in the text:", ", ".join(quoted))
draft = (HERE / "draft.md").read_text()
stale = [text for text in rows + quoted if text not in draft]
print("draft.md agrees" if not stale else f"draft.md is stale: {stale}")

# The page: same table cells and quoted numbers, as visible text.
page_html = (HERE.parent / "docs" / "index.html").read_text()
page = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page_html)))
page = re.sub(r" ([,)])", r"\1", page)  # "5, measured" stays one string when the label is wrapped in a tag
cells = [cell.strip() for row in rows for cell in row.strip("| ").split(" | ")]
page_stale = [text for text in cells + quoted if text not in page]
print("docs/index.html agrees" if not page_stale else f"docs/index.html is stale: {page_stale}")

# The listening clips: the draft's copies and the page's embedded audio are the fixture bytes.
fixtures = [(HERE.parent / "fixtures" / name).read_bytes() for name in ("clean.wav", "glitch.wav")]
embedded = [base64.b64decode(data) for data in re.findall(r'src="data:audio/wav;base64,([^"]+)"', page_html)]
clips_ok = [(HERE / n).read_bytes() for n in ("clip-a.wav", "clip-b.wav")] == fixtures == embedded
print(f"clip A = clean.wav, clip B = glitch.wav in draft and page: {clips_ok}")
sys.exit(bool(stale or page_stale) or not (same_bytes and clips_ok))
