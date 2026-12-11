#!/usr/bin/env python3
"""Local validation of the pilot workflow: `python pilot_check.py`. No AWS, no network.

1. Runs pilot.py end to end against fake_aws.py: a passing run, failed GPU publication, a wrong instance type,
   a GPU handler error, a CPU/GPU parity mismatch, a silent CPU fallback, a throttled invoke, no GPU quota,
   a GPU instance already running, a GPU function that will not delete, SIGTERM mid-run and during teardown,
   and SIGKILL mid-run (then the watchdog fires and `recover` cleans up). The batch study (--study): a passing study,
   one GPU environment change plus one throttle, a GPU finding that differs for one clip, and corrupt S3 objects.
   Guards no scenario reaches
   (invocation stop time, ownership by run name) are called directly.
2. Checks policies, GPU settings, digest pins and region binding statically.
3. Replays every AWS CLI call the scenarios issued through the real AWS CLI's own parameter
   validator, with no credentials, an empty config and a dead endpoint, so nothing can be sent.
"""
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pilot as workflow

ROOT = Path(__file__).resolve().parent
PY = sys.executable
ENV = {**os.environ, "CANARY_POLL_SECONDS": "0"}
ACCOUNT = "123456789012"  # placeholder: dry runs never contact AWS


def check(condition, message):
    if not condition:
        raise SystemExit(f"FAIL  {message}")


def ok(message):
    print(f"ok    {message}")


def plan(*extra):  # default: the run creates its own security group; pass ("--security-group", ID) for an existing one
    out = subprocess.run([PY, "pilot.py", "plan", "--account", ACCOUNT, "--subnets", "subnet-0aaa1111,subnet-0bbb2222", *extra],
                         cwd=ROOT, env=ENV, capture_output=True, text=True, check=True).stdout
    return re.search(r"Planned run (\S+)", out).group(1)


def pilot(command, run_id, fault=None):
    env = {**ENV, **({"CANARY_FAULT": fault} if fault else {})}
    proc = subprocess.run([PY, "pilot.py", command, "--run-id", run_id], cwd=ROOT, env=env, capture_output=True, text=True)
    (ROOT / "runs" / run_id / "dryrun" / f"{command}.log").write_text(proc.stdout + proc.stderr)
    return proc


def world(run_id):
    sim = ROOT / "runs" / run_id / "dryrun"
    state = json.loads((sim / "fake" / "state.json").read_text())
    manifest = json.loads((sim / "manifest.json").read_text())
    owned = [k for k, v in state["resources"].items() if run_id in k + json.dumps(v)]
    live = [i["InstanceId"] for i in state["ec2"] if i["State"]["Name"] != "terminated"]
    shared = [k for k, v in state["resources"].items() if v.get("shared")]
    ops = [c["op"] for c in state["calls"] if "op" in c]
    return sim, state, manifest, owned, live, shared, ops


def assert_clean(run_id, label):
    _, state, manifest, owned, live, shared, _ = world(run_id)
    check(not owned, f"{label}: run resources left: {owned}")
    check(not live, f"{label}: GPU instances left: {live}")
    expected_shared = 4 + len(manifest["shared"]["subnet_ids"]) + len(manifest["shared"]["security_group_ids"])
    check(not state["violations"] and len(shared) == expected_shared, f"{label}: violations: {state['violations']}")
    check(all(r["status"] in ("planned", "deleted") for r in manifest["resources"]), f"{label}: manifest not reconciled")
    return manifest


def provider_groups(run_id):
    request = next((ROOT / "runs" / run_id / "dryrun" / "requests").glob("*-lambda-create-capacity-provider.json"))
    return json.loads(request.read_text())["VpcConfig"]["SecurityGroupIds"]


def failure(manifest):
    return next((e["error"] for e in manifest["events"] if e["step"] == "run-failed"), "")


# ---- scenarios -----------------------------------------------------------------------------------
runs = {}

run_id = runs["pass"] = plan()
proc = pilot("run", run_id)
sim, state, manifest, owned, live, shared, ops = world(run_id)
check(proc.returncode == 0 and "result=PASS" in proc.stdout, f"passing run failed:\n{proc.stdout[-1500:]}")
manifest = assert_clean(run_id, "passing run")
records = [json.loads(line) for line in (sim / "results.jsonl").read_text().splitlines()]
check(len(records) == 12 and not any(r["problem"] for r in records), "pilot records")
check([r["backend"] for r in records[:4]] == ["cpu", "gpu", "gpu", "cpu"], "pairs must alternate which backend goes first")
check({r["executed_version"] for r in records if r["backend"] == "gpu"} == {"1"}
      and manifest["versions"]["gpu"]["invoked_qualifier"] == "1", "GPU qualifier not captured")
check({(r["event_sha256"], r["clip_id"], r["clip_sha256"]) for r in records}
      == {(manifest["fixture"]["event_sha256"], "glitch", manifest["fixture"]["clip_sha256"])}
      and manifest["fixture"]["clip_sha256"] == hashlib.sha256((ROOT / "fixtures" / "glitch.wav").read_bytes()).hexdigest(),
      "both sides must get the identical glitch.wav bytes and report clip ID and hash")
check({r["detector_sha256"] for r in records} == {manifest["artifacts"]["detector_sha256"]}, "detector revision not recorded")
check(all(r["status_code"] == 200 and r["function_error"] is None for r in records), "raw invoke metadata must be recorded per call")
check(all(r["environment_id"] and r["handler_ms"] is not None and r["attempts"] == 1 and not r["throttled"] for r in records)
      and all(r["billed_ms"] for r in records if r["backend"] == "cpu"), "per-call measurements missing")
firsts = {r["backend"]: r for r in records if r["pair"] == 0}
check(firsts["cpu"]["cold_start_verified"] and firsts["gpu"]["first_in_environment"] and not firsts["gpu"]["cold_start_verified"]
      and not any(r["first_in_environment"] for r in records if r["pair"] > 0),
      "first invocation vs verified cold start not distinguished")
summary = json.loads((sim / "summary.json").read_text())
check(summary["result"] == "PASS" and summary["invocations"] == {"total": 12, "retries": 0, "throttles": 0, "failed": 0}
      and summary["timing"]["gpu"]["repeats"] == 5 and summary["residual_resources"] == []
      and summary["estimated_charges_usd"]["gpu_billable_minutes_upper_bound"] >= 0
      and manifest["gpu_instances"][0]["type"] == "g6.xlarge", "summary.json incomplete")
scaling = sorted((sim / "requests").glob("*-lambda-put-function-scaling-config.json"))
check(len(scaling) == 1 and json.loads(scaling[0].read_text())["FunctionScalingConfig"]
      == {"MinExecutionEnvironments": 1, "MaxExecutionEnvironments": 1}
      and ops.index("lambda put-function-scaling-config") < ops.index("lambda invoke")
      and len(manifest["gpu_instances"]) == 1, "GPU version must be held to one environment before any call")
check(ops.index("service-quotas get-service-quota") < min(i for i, o in enumerate(ops) if " create-" in o),
      "quota must be rechecked before anything is created")
check(ops.count("lambda publish-version") == 2, "exactly one published version per function")
check(ops.index("scheduler create-schedule") < ops.index("lambda create-capacity-provider"), "watchdog must be armed before the GPU clock")
watchdog_targets = {}
for request in (sim / "requests").glob("*-scheduler-create-schedule.json"):
    target = json.loads(request.read_text())["Target"]
    watchdog_targets[target["Arn"].rsplit(":", 1)[-1]] = json.loads(target["Input"])
check(watchdog_targets == {
    "putFunctionScalingConfig": {"FunctionName": f"{run_id}-gpu", "Qualifier": "1",
                                 "FunctionScalingConfig": {"MinExecutionEnvironments": 0, "MaxExecutionEnvironments": 0}},
    "deleteFunction": {"FunctionName": f"{run_id}-gpu"}}, "watchdog must scale this run's GPU version to zero, then delete that function")
check(ops.index("ecr describe-images") < ops.index("lambda create-capacity-provider"), "artifacts must be pushed before the GPU clock")
check(ops.index("logs filter-log-events") < ops.index("logs delete-log-group")
      and len(list((sim / "logs").glob("*.json"))) == 3, "logs (cpu, gpu, capacity provider) must be saved before log groups are deleted")
images = manifest["artifacts"]["images"]
check(all(re.fullmatch(rf"{ACCOUNT}\.dkr\.ecr\.{manifest['region']}\.amazonaws\.com/{run_id}@sha256:[0-9a-f]{{64}}", i["uri"])
          for i in images.values()), "deployed images must be digest-pinned in the run's region")
check(ACCOUNT not in proc.stdout, "account ID printed to the terminal")
responses = list((sim / "requests").glob("*.response.json"))
check(any('"ActiveNonInvocable"' in f.read_text() for f in responses if "-get-function-configuration." in f.name)
      and not any(ACCOUNT in f.read_text() for f in responses) and not list((sim / "requests").glob("*get-login-password*")),
      "AWS replies must be saved (account masked, no ECR password), incl. the unpublished GPU function's ActiveNonInvocable")
sg = next(r for r in manifest["resources"] if r["key"] == "sg")
check(ops.index("ec2 create-security-group") < ops.index("lambda create-capacity-provider")
      and not any("authorize-security-group" in o for o in ops) and provider_groups(run_id) == [sg["id"]],
      "GPU provider must use the run's own security group, created before the GPU clock with no inbound rules")
check(ops.index("ec2 delete-security-group") > max(i for i, o in enumerate(ops) if o == "ec2 describe-instances"),
      "security group deleted before the GPU instance was confirmed gone")
ok(f"passing run: PASS, 12 interleaved calls, GPU qualifier '1' captured, watchdog armed and images pinned before the GPU clock, "
   f"logs saved before deletion, run-owned security group (no inbound rules), operator role and security group deleted only "
   f"after the instance terminated, all {len(manifest['resources'])} run resources deleted, 0 shared touched")

run_id = runs["publish"] = plan()
proc = pilot("run", run_id, "publish-failed")
manifest = assert_clean(run_id, "failed publication")
check(proc.returncode == 1 and "InsufficientCapacityException" in failure(manifest)
      and "lambda invoke" not in world(run_id)[6], "failed publication handling")
ok("failed GPU publication (InsufficientCapacityException): FAIL, no invocations, no fallback type, everything deleted")

run_id = runs["type"] = plan()
proc = pilot("run", run_id, "wrong-instance-type")
manifest = assert_clean(run_id, "wrong instance type")
check(proc.returncode == 1 and "never expanding" in failure(manifest) and "lambda invoke" not in world(run_id)[6],
      "an instance that is not g6.xlarge must stop the run before any invocation")
ok("provider launched a g6.2xlarge: stopped before any invocation, everything deleted")

run_id = runs["handler"] = plan("--security-group", "sg-0ccc3333")
proc = pilot("run", run_id, "handler-error")
manifest = assert_clean(run_id, "handler error")
last = json.loads((ROOT / "runs" / run_id / "dryrun" / "results.jsonl").read_text().splitlines()[-1])
check(proc.returncode == 1 and last["backend"] == "gpu" and (last["problem"] or "").startswith("FunctionError Unhandled")
      and (last["status_code"], last["function_error"]) == (200, "Unhandled"), "handler error")
check(provider_groups(run_id) == ["sg-0ccc3333"] and "ec2 create-security-group" not in world(run_id)[6],
      "--security-group must use the existing group and create none")
ok("GPU handler error (existing --security-group): FunctionError detected despite status 200, result persisted, run stopped, "
   "everything deleted, the existing group left untouched")

run_id = runs["parity"] = plan()
proc = pilot("run", run_id, "parity-mismatch")
manifest = assert_clean(run_id, "parity mismatch")
last = json.loads((ROOT / "runs" / run_id / "dryrun" / "results.jsonl").read_text().splitlines()[-1])
check(proc.returncode == 1 and last["backend"] == "gpu" and (last["problem"] or "").startswith("finding")
      and json.loads((ROOT / "runs" / run_id / "dryrun" / "summary.json").read_text())["result"] == "FAIL", "parity mismatch")
ok("GPU finding differs from CPU: stopped at the first mismatching call, result persisted, everything deleted")

run_id = runs["fallback"] = plan()
proc = pilot("run", run_id, "cpu-fallback")
manifest = assert_clean(run_id, "CPU fallback")
last = json.loads((ROOT / "runs" / run_id / "dryrun" / "results.jsonl").read_text().splitlines()[-1])
check(proc.returncode == 1 and last["backend"] == "gpu" and "silent fallback refused" in (last["problem"] or ""),
      "a GPU function that answers from NumPy/CPU must be refused")
ok("GPU function answers from NumPy/CPU: refused as a silent fallback at the first GPU call, everything deleted")

run_id = runs["throttle"] = plan()
proc = pilot("run", run_id, "throttle")
manifest = assert_clean(run_id, "throttle")
last = json.loads((ROOT / "runs" / run_id / "dryrun" / "results.jsonl").read_text().splitlines()[-1])
calls = [c for c in json.loads((ROOT / "runs" / run_id / "dryrun" / "fake" / "state.json").read_text())["calls"]
         if c.get("op") == "lambda invoke"]
check(proc.returncode == 1 and last["throttled"] and len(calls) == 2, "throttle must be recorded and never retried")
ok("throttled GPU invoke: recorded as a throttle, no retry or extra call, everything deleted")

run_id = runs["quota"] = plan()
proc = pilot("run", run_id, "quota-0")
manifest = assert_clean(run_id, "no quota")
check(proc.returncode == 1 and "quota" in failure(manifest) and not any(" create-" in o for o in world(run_id)[6]), "quota gate")
ok("no unused G/VT quota: refused before creating anything")

run_id = runs["busy"] = plan()
proc = pilot("run", run_id, "gpu-busy")
manifest = assert_clean(run_id, "GPU instance already running")
check(proc.returncode == 1 and "with 1 G/VT instances running" in failure(manifest)
      and not any(" create-" in o for o in world(run_id)[6]), "a running G/VT instance (hidden, Lambda-managed) must stop the run")
ok("another G instance already running (Lambda-managed, hidden by default): refused before creating anything")

run_id = runs["netflap"] = plan()
proc = pilot("run", run_id, "net-flap")
manifest = assert_clean(run_id, "network flap")
steps = [e["step"] for e in manifest["events"]]
check(proc.returncode == 0 and "push-retry" in steps and "teardown-blocked" not in steps
      and "network error; retrying" in proc.stdout, f"network flap:\n{proc.stdout[-800:]}")
ok("network drop during image push and at teardown: push resumed, teardown waited for the network, PASS, everything deleted")

run_id = runs["gpu-delete"] = plan()
proc = pilot("run", run_id, "gpu-delete-fails")
_, state, manifest, owned, live, _, ops = world(run_id)
watchdog = {r["name"] for r in manifest["resources"] if r["key"] in ("sched-deactivate", "sched-delete", "role-watchdog")}
check(proc.returncode == 1 and "clean=False" in proc.stdout and live and f"function:{run_id}-gpu" in owned
      and all(any(name in k for k in owned) for name in watchdog), "watchdog must stay armed while the GPU function remains")
subprocess.run([PY, "fake_aws.py", "--state", str(ROOT / "runs" / run_id / "dryrun" / "fake"), "fire-schedules"], cwd=ROOT, check=True)
_, state, _, owned, _, _, _ = world(run_id)
check(all(i["State"]["Name"] != "running" for i in state["ec2"]) and f"function:{run_id}-gpu" not in owned,
      "kept watchdog did not stop the GPU")
proc = pilot("recover", run_id)
assert_clean(run_id, "recover after failed GPU delete")
check(proc.returncode == 0 and "clean=True" in proc.stdout, f"recover failed:\n{proc.stdout[-800:]}")
ok(f"GPU function will not delete: teardown reports clean=False and keeps the watchdog, operator role and security group; "
   f"the watchdog stops the GPU; `recover` then deletes the rest")

run_id = runs["sigterm"] = plan()
proc = pilot("run", run_id, "term-at:publish-version:-gpu")
manifest = assert_clean(run_id, "SIGTERM")
check(proc.returncode == 1 and "KeyboardInterrupt" in failure(manifest), "SIGTERM handling")
ok("SIGTERM mid-run (after GPU publish): interrupted run still tore everything down itself")

run_id = runs["sigterm-teardown"] = plan()
proc = pilot("run", run_id, "term-at:delete-capacity-provider:-gpu-cp")
manifest = assert_clean(run_id, "SIGTERM during teardown")
check(proc.returncode == 0 and "result=PASS" in proc.stdout, f"SIGTERM during teardown abandoned cleanup:\n{proc.stdout[-800:]}")
ok("SIGTERM during teardown: cleanup ran to completion, PASS")

run_id = runs["sigkill"] = plan()
proc = pilot("run", run_id, "kill-at:publish-version:-gpu")
sim, state, manifest, owned, live, shared, ops = world(run_id)
check(proc.returncode == -9 and owned and live, "SIGKILL should leave resources and a running GPU instance behind")
check(any(r["key"] == "fn-gpu" and r["status"] == "created" for r in manifest["resources"]), "planned ids not recorded")
subprocess.run([PY, "fake_aws.py", "--state", str(sim / "fake"), "fire-schedules"], cwd=ROOT, check=True)
_, state, _, owned_after_watchdog, live, _, _ = world(run_id)
check(all(i["State"]["Name"] != "running" for i in state["ec2"]) and state.get("fired") == [f"putFunctionScalingConfig {run_id}-gpu", f"deleteFunction {run_id}-gpu"],
      "watchdog did not stop the GPU on its own")
proc = pilot("recover", run_id)
assert_clean(run_id, "recover")
check(proc.returncode == 0 and "clean=True" in proc.stdout, f"recover failed:\n{proc.stdout[-800:]}")
ok(f"SIGKILL mid-run: {len(owned)} resources and {len(live)} GPU instances left; watchdog alone stopped the GPU; "
   f"`recover` deleted the other {len(owned_after_watchdog)} from the manifest")

run_id = runs["fresh"] = plan()
proc = pilot("teardown", run_id)
check(proc.returncode == 0 and not [o for o in world(run_id)[6] if "delete" in o], "teardown of an unstarted plan deleted something")
ok("teardown of a plan that never ran: identity check only, nothing deleted")

run_id = runs["guards"] = plan()
guard = workflow.open_run(run_id, execute=False, fresh=True)
guard.deadline = 0.0  # the stop time has passed
try:
    guard.pilot()
    stopped = False
except Exception as exc:
    stopped = isinstance(exc, TimeoutError)
check(stopped and "lambda invoke" not in world(run_id)[6], "no invocation may start after the stop time")
try:
    guard.delete([{"key": "x", "kind": "role", "name": "approved-shared-role", "status": "created"}])
    refused = False
except RuntimeError as exc:
    refused = "refusing to delete" in str(exc)
check(refused and not world(run_id)[1]["violations"], "delete() must refuse a resource that is not named for this run")
ok("called directly: no invocation after the stop time; delete() refuses a resource not named for this run")

def study_records(run_id):
    lines = (ROOT / "runs" / run_id / "dryrun" / "results.jsonl").read_text().splitlines()
    return [r for r in map(json.loads, lines) if r["phase"] == "study"]


run_id = runs["study"] = plan("--study")
proc = pilot("run", run_id)
sim, state, manifest, owned, live, shared, ops = world(run_id)
check(proc.returncode == 0 and "result=PASS" in proc.stdout, f"study run failed:\n{proc.stdout[-1500:]}")
manifest = assert_clean(run_id, "study run")
study = study_records(run_id)
batches = {b["size"]: b for b in manifest["batch_study"]["batches"]}
check(len(study) == 36 and all(not r["problem"] and r["event_sha256"] == batches[r["size"]]["event_sha256"]
                               and r["clips_checked"] == r["clips_sent"] == r["size"] for r in study),
      "every study call: its size's S3 event, every clip matching the ground truth")
check(all(r["s3_read_ms"] is not None and r["detector_ms"] is not None and r["reported_ms"] for r in study
          if r["backend"] == "cpu") and all(r["s3_read_ms"] is not None for r in study), "S3 read time must be reported separately")
for size in batches:
    rows = [r for r in study if r["size"] == size]
    check(sorted(r["backend"] for r in rows if r["pair"] == -1) == ["cpu", "gpu"]
          and [next(r for r in rows if r["pair"] == p)["backend"] for p in range(5)] == ["cpu", "gpu", "cpu", "gpu", "cpu"],
          f"size {size}: one warm-up per backend, then pairs alternating which backend goes first")
puts = [json.loads(f.read_text()) for f in sorted((sim / "requests").glob("*-s3api-put-object.json"))]
created = json.loads(next((sim / "requests").glob("*-s3api-create-bucket.json")).read_text())
check(sorted(p["Key"] for p in puts) == sorted(b["key"] for b in batches.values()) and {p["Bucket"] for p in puts} == {f"{run_id}-batches"}
      and created["CreateBucketConfiguration"]["LocationConstraint"] == manifest["region"]
      and ops.index("s3api put-bucket-tagging") < ops.index("lambda invoke"), "three tagged objects in a run bucket in the run's region")
reads = [s for s in manifest["policies"]["execution"]["Statement"] if "s3:" in json.dumps(s["Action"])]
check([(s["Action"], s["Resource"]) for s in reads] == [("s3:GetObject", f"arn:aws:s3:::{run_id}-batches/*")],
      "the functions may only read objects in this run's bucket")
last_invoke = max(i for i, c in enumerate(state["calls"]) if c.get("op") == "lambda invoke")
first_change = next(c for c in state["calls"][last_invoke + 1:] if c.get("op") not in ("sts get-caller-identity", None))
request = first_change["argv"][first_change["argv"].index("--cli-input-json") + 1].removeprefix("file://")
check(first_change["op"] == "lambda delete-function" and json.loads(Path(request).read_text())["FunctionName"] == f"{run_id}-gpu",
      "the GPU function (and with it the capacity) must be the first thing removed after the last call")
summary = json.loads((sim / "summary.json").read_text())
st = summary["study"]
check(summary["invocations"]["invalid_input"] == 0 and all(
    z["warm_pairs"] == 5 and z["enough_warm_pairs"] and all(
        len(z[k]["timing_ms"]["client_ms"]["samples"]) == 5 and z[k]["timing_ms"]["s3_read_ms"] and z[k]["timing_ms"]["reported_ms"]
        and z[k]["clips_per_second"]["end_to_end"] and z[k]["modeled_usd_per_1000_clips"] for k in ("cpu", "gpu"))
    for z in st["sizes"]), "summary: warm samples, median/range, S3 read, Lambda-reported duration, clips/s, modeled cost per size")
check(all(st["one_off"][k]["clips_checked"] == 6 + 6 * (1 + 32 + 256) for k in ("cpu", "gpu"))
      and st["one_off"]["gpu"]["usd_per_1000_checked_clips"]["until_teardown_done"]
      and "utilization" in st["modeled_assumption"] and set(st["conclusions"]) >= {
          "first_size_gpu_faster_end_to_end", "first_size_gpu_cheaper_modeled"}
      and st["inputs"]["ground_truth"]["sha256"] == hashlib.sha256((ROOT / "fixtures" / "batch_manifest.json").read_bytes()).hexdigest(),
      "summary: one-off cost per 1,000 checked clips, labelled model, conclusions, input digests")
ok("batch study: 3 tagged S3 objects, read-only grant on this bucket, one warm-up + 5 alternating warm pairs per size, "
   "every clip of 1/32/256 matches the ground truth on both backends, S3 read time separate, GPU removed first after the "
   "last call, bucket deleted, summary complete")

run_id = runs["study-noise"] = plan("--study")
proc = pilot("run", run_id, "study-noise")
manifest = assert_clean(run_id, "study noise")
study = study_records(run_id)
summary = json.loads((ROOT / "runs" / run_id / "dryrun" / "summary.json").read_text())
noisy = sorted(r["not_warm_because"] for r in study if not r["warm"] and r["pair"] >= 0)
check(proc.returncode == 0 and noisy == ["first call in this environment", "throttled"]
      and [z["measured_pairs"] for z in summary["study"]["sizes"]] == [6, 6, 5]
      and all(z["warm_pairs"] == 5 for z in summary["study"]["sizes"]) and summary["invocations"]["throttles"] == 1,
      f"environment change / throttle must be marked not warm and replaced by one extra pair: {noisy}")
ok("study with a GPU environment change and a throttle: both recorded as not warm, one extra pair each, PASS")

run_id = runs["study-mismatch"] = plan("--study")
proc = pilot("run", run_id, "study-mismatch")
manifest = assert_clean(run_id, "study mismatch")
last = study_records(run_id)[-1]
check(proc.returncode == 1 and (last["backend"], last["size"]) == ("gpu", 32) and (last["problem"] or "").startswith("finding differs")
      and "s20261209-017" in (last["problem"] or ""), f"one wrong clip in 32 must stop the study: {last.get('problem')}")
ok("one GPU clip of 32 differs from the ground truth: study stopped, clip named, everything deleted")

run_id = runs["s3-corrupt"] = plan("--study")
proc = pilot("run", run_id, "s3-corrupt")
manifest = assert_clean(run_id, "corrupt S3 object")
last = study_records(run_id)[-1]
summary = json.loads((ROOT / "runs" / run_id / "dryrun" / "summary.json").read_text())
check(proc.returncode == 1 and last["invalid_input"] and (last["problem"] or "").startswith("invalid input")
      and summary["invocations"]["invalid_input"] == 1, "a corrupt batch object must be reported as invalid input")
ok("corrupt S3 object: rejected by the handler's sha256 check, reported as invalid input, everything deleted")

# ---- static checks -------------------------------------------------------------------------------
m = json.loads((ROOT / "runs" / runs["pass"] / "manifest.json").read_text())
p, rid = m["policies"], m["run_id"]
for name in ("execution", "watchdog"):
    for s in p[name]["Statement"]:
        resources = s["Resource"] if isinstance(s["Resource"], list) else [s["Resource"]]
        check(all(rid in r for r in resources) and "*" not in json.dumps(s["Action"]), f"{name} policy not run-scoped")
for s in p["caller_minimum_for_review"]["Statement"]:
    check("*" not in json.dumps(s["Action"]), f"wildcard action in {s['Sid']}")
    check(s["Resource"] != "*" or s["Sid"] in ("ReadOnlyNoResourceLevel", "FirstCapacityProviderOnly"), f"unscoped {s['Sid']}")
check(p["scheduler_trust"]["Statement"][0]["Condition"]["StringEquals"]["aws:SourceAccount"] == ACCOUNT, "scheduler trust")
check(all(rid in r["name"] for r in m["resources"]) and not set(m["shared"]["subnet_ids"]) & {r["name"] for r in m["resources"]},
      "a shared resource is listed as run-owned")
s = m["settings"]
check(2048 <= s["gpu"]["MemorySize"] <= 32768 and s["gpu"]["AcceleratorConfig"]["AcceleratorMemorySize"] in (3, 6, 12, 16, 24, 48)
      and 2 <= s["gpu_environment"]["ExecutionEnvironmentMemoryGiBPerVCpu"] <= 8
      and 1 <= s["gpu_environment"]["PerExecutionEnvironmentMaxConcurrency"] <= 48, "GPU settings outside the AWS GPU guide")
check(s["provider"]["InstanceRequirements"] == {"Architectures": ["x86_64"], "AllowedInstanceTypes": ["g6.xlarge"]}
      and s["provider"]["CapacityProviderScalingConfig"]["MaxVCpuCount"] == 12, "provider must sit at AWS's 12-vCPU floor (3 x g6.xlarge)")
check(s["cpu"] == {"MemorySize": 2048, "Timeout": 60, "Architectures": ["x86_64"]}, "CPU settings")
for dockerfile in ("Dockerfile", "Dockerfile.cpu"):
    check(re.search(r"^FROM \S+@sha256:[0-9a-f]{64}$", (ROOT / dockerfile).read_text(), re.M), f"{dockerfile} base not pinned")
batches = m["batch_study"]["batches"]
check([b["size"] for b in batches] == [1, 32, 256] and all(
    hashlib.sha256((ROOT / "runs" / rid / "batches" / b["key"].split("/")[1]).read_bytes()).hexdigest() == b["sha256"]
    for b in batches), "batch-study objects do not match their manifest hashes")
ok("policies run-scoped (wildcards only where AWS has no resource-level control), GPU settings inside the guide's limits, "
   "provider at the AWS 12-vCPU floor (<= 3 g6.xlarge), both bases digest-pinned, batch-study objects hash-match")

# ---- every AWS CLI call, through the real CLI's validator, with no way to send it ----------------
calls = {}
for run_id in runs.values():
    for call in json.loads((ROOT / "runs" / run_id / "dryrun" / "fake" / "state.json").read_text())["calls"]:
        if "argv" in call:
            argv = list(call["argv"])
            i = argv.index("--profile")
            del argv[i:i + 2]  # the sandbox has no profiles at all
            calls[json.dumps(argv)] = argv
sandbox = Path(tempfile.mkdtemp())
(sandbox / "empty").write_text("")
cli_env = {"PATH": os.environ["PATH"], "HOME": str(sandbox), "AWS_CONFIG_FILE": str(sandbox / "empty"),
           "AWS_SHARED_CREDENTIALS_FILE": str(sandbox / "empty"), "AWS_EC2_METADATA_DISABLED": "true",
           "AWS_ENDPOINT_URL": "http://127.0.0.1:9", "AWS_MAX_ATTEMPTS": "1"}


def validate(argv):
    proc = subprocess.run(["aws", *argv], capture_output=True, text=True, env=cli_env, cwd=ROOT)
    return argv, (proc.stderr.strip().splitlines() or [proc.stdout.strip()])[-1]


with concurrent.futures.ThreadPoolExecutor(8) as pool:
    results = list(pool.map(validate, calls.values()))
shutil.rmtree(sandbox)
bad = [(a[:2], last) for a, last in results if "Unable to locate credentials" not in last]
check(not bad, "AWS CLI rejected request shapes:\n" + "\n".join(f"  {a}: {msg}" for a, msg in bad))
operations = sorted({" ".join(a[:2]) for a, _ in results})
version = subprocess.run(["aws", "--version"], capture_output=True, text=True).stdout.split()[0]
ok(f"{len(calls)} distinct AWS CLI calls ({len(operations)} operations) pass {version} parameter validation offline")
for run_id in runs.values():  # scratch plans; on FAIL they stay for inspection
    shutil.rmtree(ROOT / "runs" / run_id)
print("\nPASS  workflow validated locally: dry runs only, no AWS calls, no network")
