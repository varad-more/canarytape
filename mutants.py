#!/usr/bin/env python3
"""Checks the checks: `python mutants.py`. Breaks one safety rule of pilot.py at a time in a temporary copy
and expects pilot_check.py to fail. Local only, no AWS. Takes about 10 minutes. Exit 1 if any break goes unnoticed.

Not listed: removing the CPU/GPU pair comparison in pilot(). It cannot be observed, because every call is
already compared with the expected finding, clip ID and hash. Likewise either half of the warm test alone (first call
in the environment, same environment ID as before) catches an environment change, so the mutant removes both.
"""
import concurrent.futures
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MUTANTS = {  # name: (text in pilot.py, replacement)
    "watchdog scales up instead of to zero": ('{"MinExecutionEnvironments": 0, "MaxExecutionEnvironments": 0}}),',
                                              '{"MinExecutionEnvironments": 5, "MaxExecutionEnvironments": 50}}),'),
    "watchdog targets a version that does not exist": ('"Qualifier": m["versions"]["gpu"]["planned"],', '"Qualifier": "999",'),
    "EC2 cleanup check filters on the wrong tag": ('tag = [{"Name": "tag:canarytape:run-id"', 'tag = [{"Name": "tag:canarytape:wrong"'),
    "EC2 cleanup check cannot see managed instances": ('managed = {"IncludeManagedResources": True}', 'managed = {}'),
    "capacity check cannot see managed instances": (
        'for r in self.aws("ec2", "describe-instances", {"IncludeManagedResources": True, "Filters": [\n            {"Name": "instance-type"',
        'for r in self.aws("ec2", "describe-instances", {"Filters": [\n            {"Name": "instance-type"'),
    "run starts while a GPU instance is running": ('if quota < needed or running:', 'if quota < needed:'),
    "instance type and count not checked": ('if len(instances) > MAX_INSTANCES or any(i["InstanceType"] != "g6.xlarge" for i in instances):', 'if False:'),
    "invocations continue after the stop time": ('if time.monotonic() > self.deadline:', 'if False:'),
    "FunctionError ignored": ('if meta.get("FunctionError")', 'if False'),
    "CPU fallback accepted": ('if body.get("backend") != BACKEND[kind]', 'if False'),
    "delete() accepts resources of other owners": ('if self.m["run_id"] not in resource["name"]:', 'if False:'),
    "security groups deleted without a filter": ('"describe-security-groups", {"Filters": filters})', '"describe-security-groups", {})'),
    "logs deleted without saving them": ('saved.write_text(json.dumps(events, indent=1))', 'pass'),
    "provider log group not recorded": ('self.create("log-provider", lambda r: None)', 'pass'),
    "SIGTERM abandons a running teardown": ('signal.signal(signum, signal.SIG_IGN)', 'pass'),
    'execution role may read any bucket': ('statement("ReadStudyBatchesOnly", "s3:GetObject", f"arn:aws:s3:::{bucket}/*")',
        'statement("ReadStudyBatchesOnly", "s3:GetObject", "arn:aws:s3:::*")'),
    'clips not checked against the ground truth': ('else f"finding differs from ground truth for {len(wrong)} clip(s): {wrong[:3]}" if wrong',
        'else f"finding differs from ground truth for {len(wrong)} clip(s): {wrong[:3]}" if False'),
    'environment changes counted as warm': ('bool(not record["problem"] and not record["first_in_environment"]\n                              and record["environment_id"] and record["environment_id"] == last)',
        'bool(not record["problem"])'),
    'study bucket left behind': ('"bucket": lambda r, res: r.delete_bucket(res),',
        '"bucket": lambda r, res: None,'),
    'invalid input not reported separately': ('if body.get("errorType") == "ValueError"',
        'if False'),
    'teardown does not remove the GPU first': ('ordered = list(reversed(self.m["resources"]))',
        'ordered = list(self.m["resources"])'),
}


def run(item):
    number, (name, (old, new)) = item
    copy = Path(tempfile.mkdtemp()) / f"m{number:02d}"
    shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns(".venv", "runs", "__pycache__", "tasks"))
    source = (copy / "pilot.py").read_text()
    if old is not None:  # None = the unmodified baseline
        if source.count(old) != 1:
            return name, "STALE", f"pattern found {source.count(old)} times in pilot.py; update mutants.py"
        (copy / "pilot.py").write_text(source.replace(old, new))
    proc = subprocess.run([sys.executable, "pilot_check.py"], cwd=copy, capture_output=True, text=True)
    lines = [line for line in (proc.stdout + proc.stderr).splitlines() if line.strip()]
    shutil.rmtree(copy.parent)
    return name, "CAUGHT" if proc.returncode else "MISSED", next((x for x in reversed(lines) if x.startswith("FAIL")), lines[-1])[:160]


if __name__ == "__main__":
    # A mutant only counts as caught if the unmodified copy passes; otherwise a broken setup (e.g. no NumPy) "catches" all.
    _, verdict, detail = run((0, ("baseline", (None, None))))
    if verdict != "MISSED":
        sys.exit(f"FAIL  the unmodified copy fails pilot_check.py, so mutant results mean nothing: {detail}")
    print("ok     baseline: the unmodified copy passes pilot_check.py")
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        results = list(pool.map(run, enumerate(MUTANTS.items())))
    for name, verdict, detail in results:
        print(f"{verdict:<7} {name}: {detail}")
    caught = sum(verdict == "CAUGHT" for _, verdict, _ in results)
    print(f"\n{'PASS' if caught == len(results) else 'FAIL'}  {caught}/{len(results)} breaks detected by pilot_check.py")
    sys.exit(caught != len(results))
