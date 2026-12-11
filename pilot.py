#!/usr/bin/env python3
"""CanaryTape CPU/GPU pilot for ONE personal AWS account. Every command is a local dry run unless --execute.

  python pilot.py plan --account 123456789012 --subnets subnet-a,subnet-b [--security-group sg-x] [--study]
  python pilot.py build                               # build + verify both linux/amd64 images locally
  python pilot.py run      --run-id RUN [--execute]   # push, CPU, watchdog, GPU, pilot pairs [+ batch study]; always tears down
  python pilot.py teardown --run-id RUN [--execute]   # delete only this run's resources (idempotent)
  python pilot.py recover  --run-id RUN [--execute]   # the same cleanup, for a crashed or restarted run

Without --execute the identical code runs against fake_aws.py: local state only, no network, no AWS.
Account, profile and region always come from runs/RUN/manifest.json, never from the environment.
"""
import argparse
import base64
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
BUILD = ROOT / "build" / "artifacts.json"
CLIP = ROOT / "fixtures" / "glitch.wav"  # the same bytes go to both functions as a one-clip batch event
CLIP_ID = "glitch"
EXPECTED_FLAGS = [{"start_ms": 600, "end_ms": 700, "peak_hz": 3000, "reason": "off_pitch"}]
BACKEND = {"cpu": "NumPy/CPU", "gpu": "CuPy/CUDA"}
HANDLER_FILE = {"cpu": "cpu_handler.py", "gpu": "handler.py"}
OPERATOR_POLICY = "arn:aws:iam::aws:policy/AWSLambdaManagedEC2ResourceOperator"
POLL = float(os.environ.get("CANARY_POLL_SECONDS", "10"))
NETWORK_ERRORS = ("Could not connect to the endpoint URL", "Connection was closed", "Read timeout on endpoint",
                  "Connect timeout on endpoint")
THROTTLES = {"TooManyRequestsException", "ThrottlingException", "Throttling"}
GONE = {"ResourceNotFoundException", "NoSuchEntity", "RepositoryNotFoundException", "ResourceNotFound", "InvalidGroup.NotFound",
        "NoSuchBucket"}
SCRUBBED_ENV = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE",
                "AWS_DEFAULT_PROFILE", "AWS_REGION", "AWS_DEFAULT_REGION", "AWS_ENDPOINT_URL")

# Checked against the Lambda Managed Instances GPU guide (read 2026-12-10) and the AWS CLI 2.43.2 API model.
CPU_CONFIG = {"MemorySize": 2048, "Timeout": 60, "Architectures": ["x86_64"]}
GPU_CONFIG = {"MemorySize": 4096, "Timeout": 300, "Architectures": ["x86_64"],
              "AcceleratorConfig": {"AcceleratorMemorySize": 3}}
GPU_ENVIRONMENT = {"ExecutionEnvironmentMemoryGiBPerVCpu": 4, "PerExecutionEnvironmentMaxConcurrency": 1}
PROVIDER_CONFIG = {"InstanceRequirements": {"Architectures": ["x86_64"], "AllowedInstanceTypes": ["g6.xlarge"]},
                   "CapacityProviderScalingConfig": {"ScalingMode": "Auto", "MaxVCpuCount": 12}}
# 12 vCPUs is AWS's floor for a g6.xlarge provider (probe 2026-12-10: 4 and 8 rejected as "below the recommended
# minimum", 12 accepted, with 1 or 3 subnets). So up to 3 instances; the GPU version is then held to one environment.
MAX_INSTANCES = PROVIDER_CONFIG["CapacityProviderScalingConfig"]["MaxVCpuCount"] // 4  # g6.xlarge = 4 vCPUs
GPU_SCALING = {"MinExecutionEnvironments": 1, "MaxExecutionEnvironments": 1}
INSTANCE_EXTRAS_HOUR = 0.005 + 100 * 0.08 / 730  # public IPv4 + 100 GB gp3 root if billed
STUDY_SIZES = (1, 32, 256)
STUDY_EXTRA_PAIRS = 2  # a size may take up to 2 more pairs when a sample is not warm (environment change, throttle)
# Measured in the passing pilot ct-20261210-202216-f22c: GPU clock -> version Active, 12 calls, teardown start -> done
# (includes ~6 min of instance shutdown). Study calls are an assumption: CLI start + up to 5.5 MB S3 read + 256 clips.
PILOT_SECONDS = {"to_active": 211, "per_call": 16 / 12, "teardown": 495}
STUDY_CALL_SECONDS = 2.0


def now():
    return datetime.now(timezone.utc)


def stamp(moment=None):
    return (moment or now()).isoformat(timespec="seconds")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class AwsError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


# ---- plan: everything is named, tagged and priced before anything exists ----------------------
def plan(args):
    if not re.fullmatch(r"\d{12}", args.account):
        sys.exit("--account must be the owner-confirmed 12-digit personal account ID")
    subnets, sg = args.subnets.split(","), args.security_group  # no --security-group: the run creates its own
    if not all(re.fullmatch(r"subnet-[0-9a-f]+", s) for s in subnets) or (sg and not re.fullmatch(r"sg-[0-9a-f]+", sg)):
        sys.exit("--subnets/--security-group must be existing approved IDs (subnet-..., sg-...)")
    if args.watchdog_minutes + 3 + args.reserve_minutes > args.window_minutes:
        sys.exit("watchdog + 3 min + termination reserve must fit inside the GPU window")
    if args.study_pairs < 5:
        sys.exit("--study-pairs must be at least 5 (runbook: at least five measured warm pairs per size)")
    run_id = f"ct-{now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
    account, region = args.account, args.region
    arn = lambda service, rest: f"arn:aws:{service}:{region}:{account}:{rest}"  # noqa: E731
    role_arn = lambda name: f"arn:aws:iam::{account}:role/{name}"  # noqa: E731
    entry = lambda key, kind, name, resource_arn: {"key": key, "kind": kind, "name": name,  # noqa: E731
                                                   "arn": resource_arn, "status": "planned"}
    log = {k: f"/aws/lambda/{run_id}-{k}" for k in ("cpu", "gpu")}
    bucket = f"{run_id}-batches"
    fn = {k: arn("lambda", f"function:{run_id}-{k}") for k in ("cpu", "gpu")}
    resources = [  # creation order; teardown walks it backwards
        entry("log-cpu", "log-group", log["cpu"], arn("logs", f"log-group:{log['cpu']}")),
        entry("log-gpu", "log-group", log["gpu"], arn("logs", f"log-group:{log['gpu']}")),
        *([entry("bucket", "bucket", bucket, f"arn:aws:s3:::{bucket}")] if args.study else []),  # identical objects for both
        *([] if sg else [entry("sg", "security-group", f"{run_id}-sg", None)]),  # AWS assigns the ID; recorded at creation
        entry("role-exec", "role", f"{run_id}-exec", role_arn(f"{run_id}-exec")),
        entry("role-operator", "role", f"{run_id}-operator", role_arn(f"{run_id}-operator")),
        entry("repo", "ecr-repo", run_id, arn("ecr", f"repository/{run_id}")),
        entry("fn-cpu", "function", f"{run_id}-cpu", fn["cpu"]),
        entry("role-watchdog", "role", f"{run_id}-watchdog", role_arn(f"{run_id}-watchdog")),
        entry("sched-deactivate", "schedule", f"{run_id}-wd-deactivate", arn("scheduler", f"schedule/default/{run_id}-wd-deactivate")),
        entry("sched-delete", "schedule", f"{run_id}-wd-delete", arn("scheduler", f"schedule/default/{run_id}-wd-delete")),
        entry("log-provider", "log-group", f"/aws/lambda/capacity-provider/{run_id}-gpu-cp",  # AWS creates it with the provider
              arn("logs", f"log-group:/aws/lambda/capacity-provider/{run_id}-gpu-cp")),
        entry("provider", "capacity-provider", f"{run_id}-gpu-cp", arn("lambda", f"capacity-provider:{run_id}-gpu-cp")),
        entry("fn-gpu", "function", f"{run_id}-gpu", fn["gpu"]),
    ]
    names = {r["key"]: r for r in resources}
    trust = lambda service, condition=None: {"Version": "2012-10-17", "Statement": [{  # noqa: E731
        "Effect": "Allow", "Principal": {"Service": service}, "Action": "sts:AssumeRole",
        **({"Condition": condition} if condition else {})}]}
    statement = lambda sid, actions, resource, condition=None: {  # noqa: E731
        "Sid": sid, "Effect": "Allow", "Action": actions, "Resource": resource, **({"Condition": condition} if condition else {})}
    ec2 = lambda rest: f"arn:aws:ec2:{region}:{account}:{rest}"  # noqa: E731
    roles = [names[k]["arn"] for k in ("role-exec", "role-operator", "role-watchdog")]
    functions = [*fn.values(), *(f"{f}:*" for f in fn.values())]
    policies = {
        "lambda_trust": trust("lambda.amazonaws.com"),
        "scheduler_trust": trust("scheduler.amazonaws.com", {"StringEquals": {"aws:SourceAccount": account}}),
        "execution": {"Version": "2012-10-17", "Statement": [statement(
            "RunLogStreamsOnly", ["logs:CreateLogStream", "logs:PutLogEvents"],
            [f"{names['log-cpu']['arn']}:*", f"{names['log-gpu']['arn']}:*"]),
            *([statement("ReadStudyBatchesOnly", "s3:GetObject", f"arn:aws:s3:::{bucket}/*")] if args.study else [])]},
        "watchdog": {"Version": "2012-10-17", "Statement": [statement(
            "StopThisRunsGpuOnly", ["lambda:PutFunctionScalingConfig", "lambda:DeleteFunction"],
            [fn["gpu"], f"{fn['gpu']}:*"])]},
        "caller_minimum_for_review": {"Version": "2012-10-17", "Statement": [  # documented, never applied by this tool
            statement("ReadOnlyNoResourceLevel", ["sts:GetCallerIdentity", "ecr:GetAuthorizationToken",
                      "ec2:DescribeInstances", "ec2:DescribeVolumes", "ec2:DescribeNetworkInterfaces",
                      "ec2:DescribeSubnets", "ec2:DescribeSecurityGroups"], "*"),
            *([] if sg else [
                statement("RunSecurityGroupInVpc", "ec2:CreateSecurityGroup", ec2("vpc/*")),
                statement("RunSecurityGroupTagged", ["ec2:CreateSecurityGroup", "ec2:CreateTags"], ec2("security-group/*"),
                          {"StringEquals": {"aws:RequestTag/canarytape:run-id": run_id}}),
                statement("DeleteRunSecurityGroupOnly", "ec2:DeleteSecurityGroup", ec2("security-group/*"),
                          {"StringEquals": {"aws:ResourceTag/canarytape:run-id": run_id}})]),
            statement("RunLogGroups", ["logs:CreateLogGroup", "logs:PutRetentionPolicy", "logs:TagResource",
                      "logs:FilterLogEvents", "logs:DeleteLogGroup"],
                      [names["log-cpu"]["arn"], names["log-gpu"]["arn"], *(f"{names[k]['arn']}:*" for k in ("log-cpu", "log-gpu"))]),
            statement("RunRoles", ["iam:CreateRole", "iam:TagRole", "iam:GetRole", "iam:PutRolePolicy",
                      "iam:ListRolePolicies", "iam:ListAttachedRolePolicies", "iam:DeleteRolePolicy",
                      "iam:DetachRolePolicy", "iam:DeleteRole"], roles),
            statement("OperatorPolicyOnly", "iam:AttachRolePolicy", names["role-operator"]["arn"],
                      {"ArnEquals": {"iam:PolicyARN": OPERATOR_POLICY}}),
            statement("PassRunRolesToLambda", "iam:PassRole", roles[:2], {"StringEquals": {"iam:PassedToService": "lambda.amazonaws.com"}}),
            statement("PassWatchdogRole", "iam:PassRole", roles[2], {"StringEquals": {"iam:PassedToService": "scheduler.amazonaws.com"}}),
            statement("RunRepository", ["ecr:CreateRepository", "ecr:TagResource", "ecr:DescribeImages",
                      "ecr:DeleteRepository", "ecr:BatchCheckLayerAvailability", "ecr:InitiateLayerUpload",
                      "ecr:UploadLayerPart", "ecr:CompleteLayerUpload", "ecr:PutImage", "ecr:BatchGetImage",
                      "ecr:GetDownloadUrlForLayer"], names["repo"]["arn"]),
            statement("RunFunctions", ["lambda:CreateFunction", "lambda:TagResource", "lambda:GetFunction",
                      "lambda:GetFunctionConfiguration", "lambda:PublishVersion", "lambda:ListVersionsByFunction",
                      "lambda:InvokeFunction", "lambda:DeleteFunction", "lambda:PutFunctionScalingConfig"], functions),
            statement("RunCapacityProvider", ["lambda:CreateCapacityProvider", "lambda:GetCapacityProvider",
                      "lambda:DeleteCapacityProvider", "lambda:PassCapacityProvider", "lambda:TagResource"],
                      names["provider"]["arn"]),
            statement("RunSchedules", ["scheduler:CreateSchedule", "scheduler:GetSchedule", "scheduler:DeleteSchedule"],
                      [names[k]["arn"] for k in ("sched-deactivate", "sched-delete")]),
            statement("FirstCapacityProviderOnly", "iam:CreateServiceLinkedRole", "*",
                      {"StringEquals": {"iam:AWSServiceName": "lambda.amazonaws.com"}}),
            *([statement("RunBucket", ["s3:CreateBucket", "s3:PutBucketTagging", "s3:ListBucket", "s3:DeleteBucket"],
                         f"arn:aws:s3:::{bucket}"),
               statement("RunBucketObjects", ["s3:PutObject", "s3:DeleteObject"], f"arn:aws:s3:::{bucket}/*")] if args.study else []),
        ]},
    }
    directory = RUNS / run_id
    (directory / "batches").mkdir(parents=True)
    clip = CLIP.read_bytes()
    event_path = directory / "pilot_event.json"
    event_path.write_text(json.dumps({"clips": [{"id": CLIP_ID, "wav_base64": base64.b64encode(clip).decode()}]}))
    manifest = {
        "run_id": run_id, "account": account, "profile": args.profile, "region": region,
        "created_at": stamp(), "status": "planned",
        "tags": {"canarytape:run-id": run_id, "canarytape:owner": "canarytape-pilot"},
        "shared": {"subnet_ids": subnets, "security_group_ids": [sg] if sg else [],
                   "rule": "existing and approved; never created, modified or deleted by this tool"},
        "window_minutes": args.window_minutes, "watchdog_minutes": args.watchdog_minutes,
        "reserve_minutes": args.reserve_minutes, "pairs": args.pairs,
        "settings": {"cpu": CPU_CONFIG, "gpu": GPU_CONFIG, "gpu_environment": GPU_ENVIRONMENT, "provider": PROVIDER_CONFIG},
        "fixture": {"clip": str(CLIP.relative_to(ROOT)), "clip_id": CLIP_ID, "clip_sha256": sha256(clip),
                    "event": str(event_path.relative_to(ROOT)), "event_sha256": sha256(event_path.read_bytes()),
                    "expected_flags": EXPECTED_FLAGS},
        "versions": {"cpu": {"planned": "1", "published": None},
                     "gpu": {"planned": "1", "published": None, "invoked_qualifier": None}},
        "artifacts": None,
        "policies": policies,
        "batch_study": batch_plan(directory, run_id, bucket, args.study, args.study_pairs),
        "resources": resources,
        "events": [],
    }
    manifest["estimate_usd"] = estimate(manifest)
    manifest["expected"] = expected(manifest)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Planned run {run_id} for account ...{account[-4:]}, profile {args.profile}, region {region}.")
    print(f"Ownership manifest: {directory / 'manifest.json'} ({len(resources)} run-owned resources, all 'planned').")
    for r in resources:
        print(f"  {r['kind']:<18} {r['name']}")
    print_estimate(manifest)
    print(f"\nNext: python pilot.py run --run-id {run_id}            (dry run, no AWS)")
    return 0


def batch_plan(directory, run_id, bucket, study, pairs):
    """Batch study: one S3 object per size, read by both backends through the identical event file."""
    corpus_path = ROOT / "fixtures" / "batch_event.json"
    expected_path = ROOT / "fixtures" / "batch_manifest.json"
    corpus = json.loads(corpus_path.read_text())["clips"]
    batches = []
    for size in STUDY_SIZES:
        body = (json.dumps({"clips": corpus[:size]}, sort_keys=True) + "\n").encode()
        path = directory / "batches" / f"batch-{size:03d}.json"
        path.write_bytes(body)
        key = f"{run_id}/batch-{size:03d}.json"
        event = directory / "batches" / f"event-{size:03d}.json"
        event.write_text(json.dumps({"s3": {"bucket": bucket, "key": key, "sha256": sha256(body)}}))
        batches.append({"size": size, "key": key, "path": str(path.relative_to(ROOT)), "sha256": sha256(body),
                        "bytes": len(body), "event": str(event.relative_to(ROOT)), "event_sha256": sha256(event.read_bytes()),
                        "clip_ids": [c["id"] for c in corpus[:size]]})
    return {"status": "planned for this run" if study else "not created in the pilot; needs its own approved run",
            "pairs": pairs, "extra_pairs_max": STUDY_EXTRA_PAIRS,
            "bucket": bucket, "region_rule": "same region as functions and ECR",
            "corpus": {"path": str(corpus_path.relative_to(ROOT)), "sha256": sha256(corpus_path.read_bytes())},
            "expected_findings": {"path": str(expected_path.relative_to(ROOT)), "sha256": sha256(expected_path.read_bytes())},
            "event_shape": {"s3": {"bucket": "<bucket>", "key": "<key>", "sha256": "<sha256>"}},
            "batches": batches}


def rates():
    """Ohio list prices from the refreshed price files in prices/ (credits and free tier excluded)."""
    ec2 = json.loads((ROOT / "prices" / "ohio-ec2-linux-prices.json").read_text())
    hourly = next(float(v["price"]) for region in ec2["regions"].values() for v in region.values()
                  if v.get("Instance Type") == "g6.xlarge")
    lam = json.loads((ROOT / "prices" / "ohio-lambda-prices.json").read_text())
    by_usage = {p["attributes"].get("usagetype"): sku for sku, p in lam["products"].items()}

    def unit(usage):
        dimensions = [d for t in lam["terms"]["OnDemand"][by_usage[usage]].values() for d in t["priceDimensions"].values()]
        return float(next(d for d in dimensions if d["beginRange"] == "0")["pricePerUnit"]["USD"])
    return {"ec2_hour": hourly, "management_hour": unit("USE2-Lambda-Managed-Instances-g6.xlarge-Management-Hours"),
            "gb_second": unit("USE2-Lambda-GB-Second"), "request": unit("USE2-Request")}


def estimate(manifest):
    return round(sum(usd for _, usd in estimate_lines(manifest)), 4)


def study_calls(manifest):
    """Most calls per backend the study can make: per size one warm-up plus pairs (+ extras)."""
    s = manifest["batch_study"]
    return len(s["batches"]) * (1 + s["pairs"] + s["extra_pairs_max"]) if s["status"] == "planned for this run" else 0


def expected(manifest):
    """Most likely cost: one g6.xlarge for the pilot's measured phases plus the study calls."""
    r, calls = rates(), manifest["pairs"]
    seconds = (PILOT_SECONDS["to_active"] + 2 * calls * PILOT_SECONDS["per_call"]
               + 2 * study_calls(manifest) * STUDY_CALL_SECONDS + PILOT_SECONDS["teardown"])
    usd = seconds / 3600 * (r["ec2_hour"] + r["management_hour"] + INSTANCE_EXTRAS_HOUR) + manifest["estimate_usd"] - sum(
        usd for label, usd in estimate_lines(manifest) if label.startswith(("EC2", "Lambda Managed", "Public IPv4", "EBS")))
    return {"usd": round(usd, 4), "gpu_minutes": round(seconds / 60, 1), "instances": 1,
            "basis": "pilot ct-20261210-202216-f22c: 211 s to Active, 495 s teardown incl. ~6 min shutdown; "
                     f"{STUDY_CALL_SECONDS:g} s per study call (assumed)"}


def estimate_lines(manifest):
    r, minutes, pairs = rates(), manifest["window_minutes"], manifest["pairs"]
    n, calls = MAX_INSTANCES, manifest["pairs"] + study_calls(manifest)
    study = study_calls(manifest) > 0
    lines = [
        (f"EC2 g6.xlarge x{n} (provider cap), up to {minutes} min", n * r["ec2_hour"] * minutes / 60),
        (f"Lambda Managed Instances management fee x{n}", n * r["management_hour"] * minutes / 60),
        (f"CPU Lambda: {calls} calls x 2 GiB x <=10 s", calls * 2 * 10 * r["gb_second"]),
        (f"{2 * calls} synchronous requests", 2 * calls * r["request"]),
        ("ECR storage ~2.13 GB for <= 1 day", 2.13 * 0.10 / 30),
        ("CloudWatch Logs <= 1 MB (1-day retention)", 0.0005),
        ("Watchdog: EventBridge Scheduler, <= 2 invocations", 2 * 1.00 / 1e6),
        (f"Public IPv4 x{n} (IGW-only egress)", n * 0.005 * minutes / 60),
        (f"EBS root 100 GB gp3 x{n}, only if billed (docs: included)", n * 100 * 0.08 / 730 * minutes / 60),
        ("IAM roles, log groups, schedules, provider, SG", 0.0),
        *([("S3 Standard: 3 PUT, <=%d GET, 6 MB for <= 1 day" % (2 * study_calls(manifest)),
            3 * 0.005 / 1000 + 2 * study_calls(manifest) * 0.0004 / 1000 + 0.006 * 0.023 / 30)] if study else []),
        ("NAT, VPC endpoints, CodeBuild (none created)" if study else "S3, NAT, VPC endpoints, CodeBuild (none created)", 0.0),
    ]
    return lines


def print_estimate(manifest):
    lines = estimate_lines(manifest)
    print(f"\nList-price estimate, {manifest['region']}, no credits (rates from prices/):")
    for label, usd in lines:
        print(f"  {label:<52} ${usd:.4f}")
    print(f"  {'Total upper bound':<52} ${sum(u for _, u in lines):.4f}")
    e = manifest.get("expected") or expected(manifest)
    print(f"  {'Expected: 1 x g6.xlarge for about %.1f min' % e['gpu_minutes']:<52} ${e['usd']:.4f}")
    print(f"  (expected from {e['basis']}; window cap {manifest['window_minutes']} min, at most {MAX_INSTANCES} instances)")


# ---- one run, bound to its manifest -----------------------------------------------------------
class Run:
    def __init__(self, directory, execute):
        self.dir, self.execute = directory, execute
        self.m = json.loads((directory / "manifest.json").read_text())
        fake = [sys.executable, str(ROOT / "fake_aws.py"), "--state", str(directory / "fake")]
        self.aws_bin = ["aws"] if execute else fake
        self.docker_bin = ["docker"] if execute else [*fake, "docker"]
        self.env = {k: v for k, v in os.environ.items() if k not in SCRUBBED_ENV}
        self.env.update(AWS_CLI_AUTO_PROMPT="off", AWS_PAGER="", AWS_MAX_ATTEMPTS="3")
        self.requests = directory / "requests"
        self.requests.mkdir(exist_ok=True)
        self.count = sum(not f.name.endswith(".response.json") for f in self.requests.glob("*.json"))

    def save(self):
        tmp = self.dir / "manifest.json.tmp"
        tmp.write_text(json.dumps(self.m, indent=2))
        os.replace(tmp, self.dir / "manifest.json")

    def show(self, line):
        print(line.replace(self.m["account"], "<account>"))  # keep the account ID out of pasted terminal output

    def log(self, step, **info):
        self.m["events"].append({"at": stamp(), "step": step, **info})
        self.save()
        self.show(f"-- {step}" + "".join(f"  {k}={v}" for k, v in info.items()))

    def res(self, key):
        return next(r for r in self.m["resources"] if r["key"] == key)

    def has(self, key):
        return any(r["key"] == key for r in self.m["resources"])

    def tag_list(self):
        return [{"Key": k, "Value": v} for k, v in self.m["tags"].items()]

    def aws(self, service, op, params=None, *extra, raw=False, attempts=None):
        command = [service, op, "--profile", self.m["profile"], "--region", self.m["region"], "--output", "json"]
        if params is not None:
            self.count += 1
            request = self.requests / f"{self.count:03d}-{service}-{op}.json"
            request.write_text(json.dumps(params, indent=2))
            command += ["--cli-input-json", f"file://{request}"]
        command += extra
        self.show("   $ aws " + " ".join(command))
        env = {**self.env, "AWS_MAX_ATTEMPTS": str(attempts)} if attempts else self.env
        for attempt in range(1 if op == "invoke" else 6):  # a dropped connection is retried, never an invoke
            proc = subprocess.run([*self.aws_bin, *command], capture_output=True, text=True, env=env)
            if not (proc.returncode and any(e in proc.stderr for e in NETWORK_ERRORS)) or attempt == 5:
                break
            print(f"   network error; retrying ({attempt + 1}/5)")
            time.sleep(POLL)
        if proc.returncode:
            stderr = proc.stderr.strip().replace(self.m["account"], "<account>")
            with (self.dir / "errors.log").open("a") as log:  # the full CLI error, kept for diagnosis
                log.write(f"{stamp()} aws {service} {op}\n{stderr}\n\n")
            found = re.search(r"An error occurred \(([\w.]+)\)[^\n]*", stderr)  # CLI v2.43 appends "Type: User" lines
            message = (found.group(0) if found else (stderr.splitlines() or [f"exit {proc.returncode}"])[-1])[:400]
            raise AwsError(found.group(1) if found else "Unknown", message)
        if raw:  # never saved: get-login-password returns a credential
            return proc.stdout
        if params is not None:
            request.with_suffix(".response.json").write_text(proc.stdout.replace(self.m["account"], "<account>"))
        return json.loads(proc.stdout) if proc.stdout.strip() else {}

    def docker(self, *args, stdin=None):
        self.show("   $ docker " + " ".join(args))
        proc = subprocess.run([*self.docker_bin, *args], input=stdin, capture_output=True, text=True, env=self.env)
        if proc.returncode:
            raise RuntimeError(f"docker {args[0]} failed: {(proc.stderr.strip().splitlines() or ['?'])[-1][:300]}")
        return proc.stdout

    def wait(self, what, probe, timeout):
        deadline = time.monotonic() + timeout
        while True:
            done, info = probe()
            if done:
                return info
            if time.monotonic() > deadline:
                raise TimeoutError(f"{what}: not ready within {max(timeout, 0):.0f}s (last: {info})")
            time.sleep(POLL)

    def create(self, key, make):
        resource = self.res(key)
        resource["status"] = "creating"  # recorded before the call, so recover can find it
        self.save()
        make(resource)
        resource["status"] = "created"
        self.save()

    def retry_role(self, call, tries=8):
        for attempt in range(tries):  # a new IAM role takes a few seconds to become assumable
            try:
                return call()
            except AwsError as exc:
                transient = exc.code in ("InvalidParameterValueException", "ValidationException") and any(
                    word in str(exc).lower() for word in ("role", "security group"))  # new IAM roles / SGs propagate slowly
                if not transient or attempt == tries - 1:
                    raise
                time.sleep(POLL)

    def identity_ok(self):
        try:
            self.check_identity()
            return True, "verified"
        except AwsError as exc:
            if any(e in str(exc) for e in NETWORK_ERRORS) or exc.code == "Unknown":
                return False, str(exc)[:120]
            raise

    def check_identity(self):
        account = self.aws("sts", "get-caller-identity")["Account"]
        if account != self.m["account"]:
            raise RuntimeError(f"STS account ...{account[-4:]} is not this run's account ...{self.m['account'][-4:]}; nothing changed")
        self.log("identity-verified", account=f"...{account[-4:]}", profile=self.m["profile"], region=self.m["region"])

    # ---- run ----------------------------------------------------------------------------------
    def run(self):
        if self.execute and self.m["status"] != "planned":
            sys.exit(f"Run {self.m['run_id']} already started ({self.m['status']}). Use: python pilot.py recover --run-id {self.m['run_id']} --execute")
        for signum in (signal.SIGTERM, signal.SIGHUP):  # a closed terminal must tear down too
            signal.signal(signum, interrupted)
        self.m["status"] = "running"
        self.log("run-start", mode="EXECUTE" if self.execute else "dry run (fake_aws.py)")
        passed = False
        try:
            self.log("recovery-command", command=f"python pilot.py recover --run-id {self.m['run_id']} --execute")
            self.load_artifacts()
            self.check_identity()
            self.check_caps()
            self.deploy_cpu()
            self.arm_watchdog()
            self.deploy_gpu()
            self.pilot()
            if self.has("bucket"):
                self.study()  # same GPU window; teardown deletes the GPU function first, right after the last call
            passed = True
        except (Exception, KeyboardInterrupt) as exc:
            self.log("run-failed", error=f"{type(exc).__name__}: {exc}"[:400])
        finally:
            clean = self.teardown()
        self.m["status"] = "passed" if passed and clean else "failed"
        self.log("verdict", result="PASS" if passed and clean else "FAIL", pilot=passed, cleanup_verified=clean)
        self.summarize(passed, clean)
        return 0 if passed and clean else 1

    def check_caps(self):
        quota = self.aws("service-quotas", "get-service-quota", {"ServiceCode": "ec2", "QuotaCode": "L-DB2E81BA"})["Quota"]["Value"]
        running = [i["InstanceType"] for r in self.aws("ec2", "describe-instances", {"IncludeManagedResources": True, "Filters": [
            {"Name": "instance-type", "Values": ["g*", "vt*"]},
            {"Name": "instance-state-name", "Values": ["pending", "running"]}]})["Reservations"] for i in r["Instances"]]
        needed = PROVIDER_CONFIG["CapacityProviderScalingConfig"]["MaxVCpuCount"]
        if quota < needed or running:
            raise RuntimeError(f"G/VT quota {quota:g} vCPUs with {len(running)} G/VT instances running; "
                               f"need {needed} unused vCPUs and none running. Nothing was created.")
        self.log("caps-verified", gvt_quota_vcpus=f"{quota:g}", running_gvt=0, gpu_window_minutes=self.m["window_minutes"],
                 estimate_usd=self.m["estimate_usd"], instance_types="g6.xlarge only", max_instances=MAX_INSTANCES,
                 gpu_environments=1)

    def load_artifacts(self):
        if BUILD.exists():
            artifacts = json.loads(BUILD.read_text())
        elif self.execute:
            raise RuntimeError("no build/artifacts.json: run `python pilot.py build` before any AWS change")
        else:
            artifacts = {"detector_sha256": sha256((ROOT / "detector.py").read_bytes()),
                         "images": {k: {"tag": f"canarytape-{k}:unbuilt", "image_id": "sha256:" + "0" * 64} for k in BACKEND}}
            self.log("artifacts-placeholder", note="no local build yet; --execute will refuse")
        stale = [f for f, h in artifacts.get("sources", {"detector.py": artifacts["detector_sha256"]}).items()
                 if sha256((ROOT / f).read_bytes()) != h]
        if stale:
            raise RuntimeError(f"{', '.join(stale)} changed since the images were built; run `python pilot.py build`")
        for kind in BACKEND:
            info = json.loads(self.docker("image", "inspect", artifacts["images"][kind]["image_id"]))[0]
            if (info.get("Os"), info.get("Architecture")) != ("linux", "amd64"):
                raise RuntimeError(f"{kind} image is {info.get('Os')}/{info.get('Architecture')}, not linux/amd64")
        self.m["artifacts"] = artifacts
        self.save()

    def deploy_cpu(self):
        m, policies = self.m, self.m["policies"]
        tag_list = self.tag_list()
        for key in ("log-cpu", "log-gpu"):
            self.create(key, lambda r: (
                self.aws("logs", "create-log-group", {"logGroupName": r["name"], "tags": m["tags"]}),
                self.aws("logs", "put-retention-policy", {"logGroupName": r["name"], "retentionInDays": 1})))
        if self.has("bucket"):
            self.create("bucket", self.create_bucket)
        if self.has("sg"):
            self.create("sg", self.create_security_group)
        self.create("role-exec", lambda r: (
            self.aws("iam", "create-role", {"RoleName": r["name"], "Tags": tag_list,
                                            "AssumeRolePolicyDocument": json.dumps(policies["lambda_trust"])}),
            self.aws("iam", "put-role-policy", {"RoleName": r["name"], "PolicyName": "run-log-streams-only",
                                                "PolicyDocument": json.dumps(policies["execution"])})))
        self.create("role-operator", lambda r: (
            self.aws("iam", "create-role", {"RoleName": r["name"], "Tags": tag_list,
                                            "AssumeRolePolicyDocument": json.dumps(policies["lambda_trust"])}),
            self.aws("iam", "attach-role-policy", {"RoleName": r["name"], "PolicyArn": OPERATOR_POLICY})))
        self.create("repo", lambda r: self.aws("ecr", "create-repository", {
            "repositoryName": r["name"], "imageTagMutability": "IMMUTABLE", "tags": tag_list}))
        self.push()
        self.create("fn-cpu", lambda r: self.create_function(r, "cpu", CPU_CONFIG))
        self.ready("cpu", timeout=600)

    def create_bucket(self, r):
        """Private by default (Block Public Access, no ACLs); same region as the functions; deleted at teardown."""
        self.aws("s3api", "create-bucket", {"Bucket": r["name"],
                                             "CreateBucketConfiguration": {"LocationConstraint": self.m["region"]}})
        self.aws("s3api", "put-bucket-tagging", {"Bucket": r["name"], "Tagging": {"TagSet": self.tag_list()}})
        for b in self.m["batch_study"]["batches"]:
            if sha256((ROOT / b["path"]).read_bytes()) != b["sha256"]:
                raise RuntimeError(f"{b['path']} changed since the plan")
            self.aws("s3api", "put-object", {"Bucket": r["name"], "Key": b["key"]}, "--body", str(ROOT / b["path"]))
        self.log("batches-uploaded", bucket=r["name"], objects=len(self.m["batch_study"]["batches"]))

    def create_security_group(self, r):
        """No inbound rules; AWS adds the default allow-all outbound rule (logs and image pulls need egress)."""
        subnets = self.aws("ec2", "describe-subnets", {"SubnetIds": self.m["shared"]["subnet_ids"]})["Subnets"]
        vpcs = {s["VpcId"] for s in subnets}
        if len(vpcs) != 1:
            raise RuntimeError(f"approved subnets span {len(vpcs)} VPCs; expected one")
        r["id"] = self.aws("ec2", "create-security-group", {
            "GroupName": r["name"], "Description": "CanaryTape run: no inbound rules", "VpcId": vpcs.pop(),
            "TagSpecifications": [{"ResourceType": "security-group", "Tags": self.tag_list()}]})["GroupId"]
        r["arn"] = f"arn:aws:ec2:{self.m['region']}:{self.m['account']}:security-group/{r['id']}"

    def push(self):
        m, artifacts = self.m, self.m["artifacts"]
        registry = f"{m['account']}.dkr.ecr.{m['region']}.amazonaws.com"  # same region as the functions
        repo = self.res("repo")["name"]
        self.docker("login", "--username", "AWS", "--password-stdin", registry,
                    stdin=self.aws("ecr", "get-login-password", raw=True))
        for kind in BACKEND:
            tag = f"{kind}-{artifacts['detector_sha256'][:12]}"
            self.docker("tag", artifacts["images"][kind]["image_id"], f"{registry}/{repo}:{tag}")
            for attempt in range(3):  # ECR keeps uploaded layers, so a retry resumes the push
                try:
                    self.docker("push", f"{registry}/{repo}:{tag}")
                    break
                except RuntimeError as exc:
                    if attempt == 2:
                        raise
                    self.log("push-retry", attempt=attempt + 1, error=str(exc)[:160])
                    time.sleep(POLL)
            digest = self.aws("ecr", "describe-images", {"repositoryName": repo, "imageIds": [{"imageTag": tag}]}
                              )["imageDetails"][0]["imageDigest"]
            artifacts["images"][kind].update(digest=digest, uri=f"{registry}/{repo}@{digest}")
        self.log("artifacts-pinned", cpu=artifacts["images"]["cpu"]["digest"][:19], gpu=artifacts["images"]["gpu"]["digest"][:19])

    def create_function(self, resource, kind, config):
        params = {"FunctionName": resource["name"], "PackageType": "Image",
                  "Code": {"ImageUri": self.m["artifacts"]["images"][kind]["uri"]},
                  "Role": self.res("role-exec")["arn"], "Tags": self.m["tags"], **config}
        self.retry_role(lambda: self.aws("lambda", "create-function", params))

    def function_state(self, name, qualifier=None, ready=("Active",)):
        config = self.aws("lambda", "get-function-configuration",
                          {"FunctionName": name, **({"Qualifier": qualifier} if qualifier else {})})
        if "Failed" in (config.get("State"), config.get("LastUpdateStatus")):
            raise RuntimeError(f"{name}:{qualifier or '$LATEST'} Failed: "
                               f"{config.get('StateReasonCode')} {config.get('StateReason', '')}"[:300])
        return config.get("State") in ready and config.get("LastUpdateStatus", "Successful") == "Successful", config.get("State")

    def ready(self, kind, timeout):
        """Wait for the function, check the pinned digest, publish exactly the planned version, wait for it."""
        name, plan_ = self.res(f"fn-{kind}")["name"], self.m["versions"][kind]
        end = time.monotonic() + timeout
        # Lambda Managed Instances keeps an unpublished $LATEST in ActiveNonInvocable; only the published version turns Active
        unpublished = ("Active", "ActiveNonInvocable") if kind == "gpu" else ("Active",)
        self.wait(f"{name} ready to publish", lambda: self.function_state(name, ready=unpublished), end - time.monotonic())
        resolved = self.aws("lambda", "get-function", {"FunctionName": name})["Code"].get("ResolvedImageUri", "")
        if not resolved.endswith(self.m["artifacts"]["images"][kind]["digest"]):
            raise RuntimeError(f"{name} does not resolve to the pinned image digest")
        plan_["published"] = self.aws("lambda", "publish-version", {"FunctionName": name})["Version"]  # numbered, both kinds
        self.save()
        if plan_["published"] != plan_["planned"]:
            raise RuntimeError(f"{kind} published version {plan_['published']}, planned {plan_['planned']}")
        active = lambda: self.function_state(name, plan_["published"])  # noqa: E731
        self.wait(f"{name}:{plan_['published']} active", active, end - time.monotonic())
        if kind == "gpu":  # AWS starts 3 environments by default before Active; then hold this version to exactly one
            self.aws("lambda", "put-function-scaling-config", {"FunctionName": name, "Qualifier": plan_["published"],
                                                               "FunctionScalingConfig": GPU_SCALING})
            self.wait(f"{name}:{plan_['published']} scaled to one environment", active, end - time.monotonic())
        self.log("version-active", function=name, version=plan_["published"])

    def arm_watchdog(self):
        """Independent, time-limited cleanup in AWS itself: fires even if this process or laptop stops."""
        m, gpu = self.m, self.res("fn-gpu")["name"]
        self.create("role-watchdog", lambda r: (
            self.aws("iam", "create-role", {"RoleName": r["name"], "Tags": [{"Key": k, "Value": v} for k, v in m["tags"].items()],
                                            "AssumeRolePolicyDocument": json.dumps(m["policies"]["scheduler_trust"])}),
            self.aws("iam", "put-role-policy", {"RoleName": r["name"], "PolicyName": "stop-this-runs-gpu-only",
                                                "PolicyDocument": json.dumps(m["policies"]["watchdog"])})))
        fire = now() + timedelta(minutes=m["watchdog_minutes"])
        actions = {"sched-deactivate": (fire, "putFunctionScalingConfig", {
                       "FunctionName": gpu, "Qualifier": m["versions"]["gpu"]["planned"],
                       "FunctionScalingConfig": {"MinExecutionEnvironments": 0, "MaxExecutionEnvironments": 0}}),
                   "sched-delete": (fire + timedelta(minutes=3), "deleteFunction", {"FunctionName": gpu})}
        for key, (when, action, payload) in actions.items():
            self.create(key, lambda r, when=when, action=action, payload=payload: self.retry_role(lambda: self.aws(
                "scheduler", "create-schedule", {
                    "Name": r["name"], "ScheduleExpression": f"at({when:%Y-%m-%dT%H:%M:%S})",
                    "ScheduleExpressionTimezone": "UTC", "FlexibleTimeWindow": {"Mode": "OFF"},
                    "ActionAfterCompletion": "DELETE", "State": "ENABLED",
                    "Target": {"Arn": f"arn:aws:scheduler:::aws-sdk:lambda:{action}",
                               "RoleArn": self.res("role-watchdog")["arn"], "Input": json.dumps(payload),
                               "RetryPolicy": {"MaximumRetryAttempts": 10, "MaximumEventAgeInSeconds": 3600}}})))
        m["watchdog"] = {"armed_at": stamp(), "deactivate_at": stamp(fire), "delete_function_at": stamp(fire + timedelta(minutes=3))}
        self.log("watchdog-armed", **m["watchdog"])

    def deploy_gpu(self):
        m = self.m
        m["gpu_clock_started_at"] = stamp()
        self.log("gpu-clock-start", window_minutes=m["window_minutes"])
        deadline = self.deadline = time.monotonic() + (m["window_minutes"] - m["reserve_minutes"]) * 60
        provider = self.res("provider")
        self.create("log-provider", lambda r: None)  # AWS makes it; recorded first so teardown deletes it
        self.create("provider", lambda r: r.update(arn=self.retry_role(lambda: self.aws("lambda", "create-capacity-provider", {
            "CapacityProviderName": r["name"],
            "VpcConfig": {"SubnetIds": m["shared"]["subnet_ids"],
                          "SecurityGroupIds": [self.res("sg")["id"]] if self.has("sg") else m["shared"]["security_group_ids"]},
            "PermissionsConfig": {"CapacityProviderOperatorRoleArn": self.res("role-operator")["arn"]},
            **PROVIDER_CONFIG,
            "PropagateTags": {"Mode": "Explicit", "ExplicitTags": m["tags"]},
            "Tags": m["tags"]}))["CapacityProvider"]["CapacityProviderArn"]))
        if provider["arn"] != f"arn:aws:lambda:{m['region']}:{m['account']}:capacity-provider:{provider['name']}":
            raise RuntimeError("capacity provider ARN differs from the planned identifier")
        self.wait("capacity provider active", lambda: self.provider_state(provider["name"]), deadline - time.monotonic())
        self.create("fn-gpu", lambda r: self.create_function(r, "gpu", {**GPU_CONFIG, "CapacityProviderConfig": {
            "LambdaManagedInstancesCapacityProviderConfig": {"CapacityProviderArn": provider["arn"], **GPU_ENVIRONMENT}}}))
        self.ready("gpu", deadline - time.monotonic())
        name = self.res("fn-gpu")["name"]
        versions = [v["Version"] for v in self.aws("lambda", "list-versions-by-function", {"FunctionName": name})["Versions"]
                    if v["Version"] != "$LATEST"]
        if versions != [m["versions"]["gpu"]["published"]]:
            raise RuntimeError(f"expected exactly one published GPU version, found {versions}")
        instances = [i for r in self.aws("ec2", "describe-instances", {"IncludeManagedResources": True, "Filters": [
            {"Name": "tag:canarytape:run-id", "Values": [m["run_id"]]},
            {"Name": "instance-state-name", "Values": ["pending", "running"]}]})["Reservations"] for i in r["Instances"]]
        if len(instances) > MAX_INSTANCES or any(i["InstanceType"] != "g6.xlarge" for i in instances):
            raise RuntimeError(f"expected <= {MAX_INSTANCES} g6.xlarge, found {[i['InstanceType'] for i in instances]}; never expanding")
        m["gpu_instances"] = [{"id": i["InstanceId"], "type": i["InstanceType"], "launch_time": i.get("LaunchTime")} for i in instances]
        self.log("gpu-instance", count=len(instances), **({"id": instances[0]["InstanceId"], "launch_time": instances[0].get("LaunchTime")}
                                    if instances else {"note": "no run-tagged instance visible; billing start = gpu-clock-start"}))

    def provider_state(self, name):
        state = self.aws("lambda", "get-capacity-provider", {"CapacityProviderName": name})["CapacityProvider"]["State"]
        if state == "Failed":
            raise RuntimeError("capacity provider Failed (quota, stock, IAM or network); no other type, size or region is tried")
        return state == "Active", state

    def pilot(self):
        """Identical inline fixture on both sides, interleaved pairs, alternating which backend goes first."""
        m = self.m
        m["versions"]["gpu"]["invoked_qualifier"] = m["versions"]["gpu"]["published"]
        fixture = m["fixture"]
        expected = [{"id": CLIP_ID, "sha256": fixture["clip_sha256"], "flags": EXPECTED_FLAGS}]
        for pair in range(m["pairs"]):  # pair 0 = first invocation per backend, then repeats; no extra calls
            findings = {}
            for order, kind in enumerate(("cpu", "gpu") if pair % 2 == 0 else ("gpu", "cpu")):
                record = self.call(kind, {"phase": "pilot", "pair": pair, "order": order}, fixture["event"],
                                   fixture["event_sha256"], expected)
                if record["problem"]:
                    raise RuntimeError(f"{kind} pair {pair}: {record['problem']}")
                findings[kind] = record["result"]
            if findings["cpu"] != findings["gpu"]:
                raise RuntimeError(f"parity mismatch in pair {pair}")
        self.log("pilot-passed", pairs=m["pairs"], gpu_qualifier=m["versions"]["gpu"]["published"], results="results.jsonl")

    def study(self):
        """Per size: one warm-up per backend, then alternating pairs until `pairs` are warm (at most 2 extra).
        Every clip is checked against the independent ground truth; a throttle or a new environment is recorded and the
        sample is not counted as warm; any other problem stops the study."""
        s = self.m["batch_study"]
        truth_path = ROOT / s["expected_findings"]["path"]
        if sha256(truth_path.read_bytes()) != s["expected_findings"]["sha256"]:
            raise RuntimeError("ground-truth manifest changed since the plan")
        truth = {c["id"]: c for c in json.loads(truth_path.read_text())["clips"]}
        for b in s["batches"]:
            expected = [{"id": i, "sha256": truth[i]["sha256"], "flags": truth[i]["expected_flags"]} for i in b["clip_ids"]]
            ask = lambda kind, pair, order: self.call(kind, {"phase": "study", "size": b["size"], "pair": pair,  # noqa: E731
                                                             "order": order}, b["event"], b["event_sha256"], expected)
            for order, kind in enumerate(BACKEND):
                self.study_ok(ask(kind, -1, order), b["size"])  # warm-up: correctness checked, never timed as warm
            warm = measured = 0
            while warm < s["pairs"] and measured < s["pairs"] + s["extra_pairs_max"]:
                pair = {kind: self.study_ok(ask(kind, measured, order), b["size"])
                        for order, kind in enumerate(("cpu", "gpu") if measured % 2 == 0 else ("gpu", "cpu"))}
                if not any(r["problem"] for r in pair.values()) and pair["cpu"]["result"] != pair["gpu"]["result"]:
                    raise RuntimeError(f"study size {b['size']}: CPU/GPU parity mismatch in pair {measured}")
                warm += all(r["warm"] for r in pair.values())
                measured += 1
            self.log("study-size-done", size=b["size"], warm_pairs=warm, measured_pairs=measured,
                     **({} if warm >= s["pairs"] else {"note": "fewer warm pairs than planned; this size stays unverified"}))
        self.log("study-passed", sizes=len(s["batches"]))

    @staticmethod
    def study_ok(record, size):
        if record["problem"] and not record["throttled"]:
            raise RuntimeError(f"study size {size} {record['backend']} pair {record['pair']}: {record['problem']}")
        return record

    def call(self, kind, fields, event, event_sha256, expected):
        """One invocation: stop-time check, invoke, warm classification, persisted before anything can be torn down."""
        if time.monotonic() > self.deadline:
            raise TimeoutError("invocation stop time reached; remaining calls refused")
        record = self.invoke(kind, self.m["versions"][kind]["published"], fields, event, event_sha256, expected)
        last = getattr(self, "last_environment", {}).get(kind)
        record["warm"] = bool(not record["problem"] and not record["first_in_environment"]
                              and record["environment_id"] and record["environment_id"] == last)
        record["not_warm_because"] = None if record["warm"] else (
            "throttled" if record["throttled"] else "failed" if record["problem"] else "first call in this environment"
            if record["first_in_environment"] else "environment changed" if last else "first call")
        if record["environment_id"]:
            self.last_environment = {**getattr(self, "last_environment", {}), kind: record["environment_id"]}
        with (self.dir / "results.jsonl").open("a") as out:
            out.write(json.dumps(record) + "\n")
        return record

    def invoke(self, kind, qualifier, fields, event, event_sha256, expected):
        m, name = self.m, self.res(f"fn-{kind}")["name"]
        label = "-".join(str(fields[k]) for k in ("size", "pair") if k in fields)
        out = self.dir / "responses" / f"{fields['phase']}-{label}-{kind}.json"
        out.parent.mkdir(exist_ok=True)
        tail = ("--log-type", "Tail") if kind == "cpu" else ()  # LMI bills instance time, not duration
        record = {**fields, "backend": kind, "qualifier": qualifier, "at": stamp(),
                  "event_sha256": event_sha256, "attempts": 1, "throttled": False}
        sent = time.time()
        start = time.perf_counter()
        try:  # one attempt: the CLI must not retry silently, so every call stays inside the envelope
            meta = self.aws("lambda", "invoke", None, "--function-name", name, "--qualifier", qualifier,
                            "--payload", f"fileb://{ROOT / event}", *tail, str(out), attempts=1)
        except AwsError as exc:
            return {**record, "throttled": exc.code in THROTTLES, "problem": f"invoke refused: {exc.code}", "result": None,
                    "environment_id": None, "first_in_environment": False, "clips_checked": 0, "billed_ms": None}
        client_ms = round((time.perf_counter() - start) * 1000, 1)
        try:
            body = json.loads(out.read_text() or "{}")
        except ValueError:
            body = {}
        results, env = body.get("results") or [], body.get("environment") or {}
        clip = results[0] if len(results) == 1 else {}
        log = base64.b64decode(meta.get("LogResult", "")).decode("utf-8", "replace")
        billed, init, reported = (re.search(rf"{label}: ([\d.]+) ms", log)
                                  for label in ("Billed Duration", "Init Duration", "\tDuration"))
        ids_ok = [(r.get("id"), r.get("sha256")) for r in results] == [(e["id"], e["sha256"]) for e in expected]
        wrong = [e["id"] for r, e in zip(results, expected) if r.get("flags") != e["flags"]]  # timestamps, reason, peak_hz
        problem = (("invalid input: " + str(body.get("errorMessage"))[:160] if body.get("errorType") == "ValueError"
                    else f"FunctionError {meta['FunctionError']}: {body.get('errorType')}") if meta.get("FunctionError")
                   else f"status {meta.get('StatusCode')}" if meta.get("StatusCode") != 200
                   else f"executed version {meta.get('ExecutedVersion')} is not {qualifier}" if meta.get("ExecutedVersion") != qualifier
                   else f"backend {body.get('backend')}: silent fallback refused" if body.get("backend") != BACKEND[kind]
                   else "no CUDA device reported" if kind == "gpu" and not body.get("device")
                   else f"clip ids/hashes differ from the input ({len(results)} returned, {len(expected)} sent)" if not ids_ok
                   else "deployed detector revision differs" if body.get("detector_sha256") != m["artifacts"]["detector_sha256"]
                   else f"finding differs from ground truth for {len(wrong)} clip(s): {wrong[:3]}" if wrong
                   else None)
        first = env.get("invocation") == 1
        return {**record, "status_code": meta.get("StatusCode"), "function_error": meta.get("FunctionError"),  # raw invoke metadata
                "executed_version": meta.get("ExecutedVersion"), "request_id": body.get("request_id"),
                "backend_label": body.get("backend"), "device": body.get("device"), "clip_id": clip.get("id"),
                "clip_sha256": clip.get("sha256"), "detector_sha256": body.get("detector_sha256"),
                "client_ms": client_ms, "handler_ms": body.get("handler_ms"),
                "s3_read_ms": body.get("s3_read_ms"), "detector_ms": body.get("detector_ms"),
                "reported_ms": float(reported.group(1)) if reported else None,  # GPU: from the saved logs at summary time
                "billed_ms": float(billed.group(1)) if billed else None,
                "invalid_input": bool(problem and problem.startswith("invalid input")),
                "clips_sent": len(expected), "clips_checked": 0 if problem else len(expected),
                "init_duration_ms": float(init.group(1)) if init else None,
                "environment_id": env.get("id"), "environment_invocation": env.get("invocation"),
                "environment_init_ms": env.get("init_ms"),
                "environment_age_s": round(sent - env["initialized_at"], 1) if env.get("initialized_at") else None,
                "first_in_environment": first, "cold_start_verified": bool(first and init),
                "result": ({"id": clip["id"], "sha256": clip.get("sha256"), "flags": clip.get("flags")} if clip
                           else {"clips": len(results), "results_sha256": sha256(json.dumps(results, sort_keys=True).encode())}),
                "problem": problem}

    def summarize(self, passed, clean):
        """Local record of the run: timestamps, artifact IDs, raw measurements, cleanup and estimated charges."""
        m, results = self.m, self.dir / "results.jsonl"
        records = [json.loads(line) for line in results.read_text().splitlines()] if results.exists() else []
        at = {}
        for e in m["events"]:
            at.setdefault(e["step"] + (f":{e['function'][-3:]}" if "function" in e else ""), e["at"])
        seconds = lambda a, b: (round((datetime.fromisoformat(at[b]) - datetime.fromisoformat(at[a])).total_seconds(), 1)  # noqa: E731
                                if a in at and b in at else None)
        gpu_end = at.get("verified-no-run-ec2") or (stamp() if "gpu-clock-start" in at else None)
        gpu_minutes = (datetime.fromisoformat(gpu_end) - datetime.fromisoformat(at["gpu-clock-start"])).total_seconds() / 60 \
            if "gpu-clock-start" in at else 0.0
        r = rates()
        timing = {}
        for kind in BACKEND:
            ok = [x for x in records if x["backend"] == kind and not x["problem"] and x.get("phase", "pilot") == "pilot"]
            repeats = [x for x in ok if x["pair"] > 0]
            timing[kind] = {
                "first": {k: ok[0][k] for k in ("client_ms", "handler_ms", "billed_ms", "init_duration_ms",
                                                 "first_in_environment", "cold_start_verified")} if ok else None,
                "repeats": len(repeats),
                **{f"repeat_median_{k}": statistics.median(x[k] for x in repeats) if repeats and all(x[k] is not None for x in repeats)
                   else None for k in ("client_ms", "handler_ms", "billed_ms")},
                "environments": sorted({x["environment_id"] for x in ok if x["environment_id"]}),
            }
        summary = {
            "run_id": m["run_id"], "mode": "EXECUTE" if self.execute else "dry run", "result": "PASS" if passed and clean else "FAIL",
            "parity_verified": passed, "cleanup_verified": clean,
            "timestamps": at,
            "setup_seconds": {"push": seconds("caps-verified", "artifacts-pinned"),
                              "cpu_ready": seconds("artifacts-pinned", "version-active:cpu"),
                              "gpu_ready": seconds("gpu-clock-start", "version-active:gpu"),
                              "teardown_to_verified": seconds("teardown-start", "verified-no-run-ec2")},
            "artifacts": {k: {f: v.get(f) for f in ("image_id", "digest", "uri", "base", "python", "numpy", "cupy", "boto3")} for k, v in
                          ((m.get("artifacts") or {}).get("images") or {}).items()},
            "detector_sha256": (m.get("artifacts") or {}).get("detector_sha256"),
            "versions": m["versions"], "gpu_instances": m.get("gpu_instances"),
            "invocations": {"total": len(records), "retries": 0, "throttles": sum(x["throttled"] for x in records),
                            "failed": sum(bool(x["problem"]) for x in records),
                            **({"invalid_input": sum(x.get("invalid_input", False) for x in records)} if self.has("bucket") else {})},
            "timing": timing,
            "estimated_charges_usd": {
                "gpu_billable_minutes_upper_bound": round(gpu_minutes, 1),
                "gpu_instances_seen_after_activation": len(m.get("gpu_instances") or []),
                "gpu_if_one_instance": round(gpu_minutes / 60 * (r["ec2_hour"] + r["management_hour"] + INSTANCE_EXTRAS_HOUR), 4),
                "gpu_upper_bound_all_instances": round(MAX_INSTANCES * gpu_minutes / 60 * (
                    r["ec2_hour"] + r["management_hour"] + INSTANCE_EXTRAS_HOUR), 4),
                "other_lines_upper_bound": round(m["estimate_usd"] - MAX_INSTANCES * m["window_minutes"] / 60 * (
                    r["ec2_hour"] + r["management_hour"] + INSTANCE_EXTRAS_HOUR), 4),
                "note": "list-price estimate from local timestamps; the AWS bill is final and can lag"},
            "residual_resources": [x["name"] for x in m["resources"] if x["status"] not in ("planned", "deleted")],
            "scope": "Correctness and preliminary timings only; this pilot does not establish a GPU speedup or crossover point.",
        }
        if self.has("bucket"):
            summary["study"] = study_summary(m, records, reported_durations(self.dir / "logs"), at, r)
            summary["scope"] = "Pilot plus batch study; see study.conclusions for what the measurements support."
        (self.dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"   summary: {self.dir / 'summary.json'}")

    # ---- teardown / recover ---------------------------------------------------------------------
    def teardown(self):
        print("== teardown: only resources recorded in this run's manifest")
        for signum in (signal.SIGTERM, signal.SIGHUP):  # cleanup must finish once started; Ctrl-C still stops it
            signal.signal(signum, signal.SIG_IGN)
        self.log("teardown-start")
        try:  # keep trying for ~10 min: teardown matters most when the network is flaky
            self.wait("identity for teardown", lambda: self.identity_ok(), 60 * POLL)
        except Exception as exc:
            self.log("teardown-blocked", error=str(exc)[:300],
                     next=f"python pilot.py recover --run-id {self.m['run_id']} --execute")
            return False
        # Lambda needs the operator role to terminate instances, whose ENIs pin the SG; the watchdog stays armed until
        # the GPU function and provider are gone, so a failed delete here still gets stopped by AWS itself. The provider's
        # log group goes last too: AWS writes to it until the instances are gone (events arrive ~10 s late)
        late = ("log-provider", "sched-delete", "sched-deactivate", "role-watchdog", "role-operator", "sg")
        ordered = list(reversed(self.m["resources"]))
        clean = self.delete([r for r in ordered if r["key"] not in late])
        gone = all(self.res(k)["status"] in ("planned", "deleted") for k in ("fn-gpu", "provider")) and self.verify_ec2_gone()
        if gone:
            clean = self.delete([r for r in ordered if r["key"] in late]) and clean
        else:
            self.log("kept-for-termination", resources="watchdog, operator role, security group",
                     next=f"python pilot.py recover --run-id {self.m['run_id']} --execute")
        clean = clean and gone
        self.m["teardown"] = {"at": stamp(), "clean": clean}
        self.log("teardown-done", clean=clean)
        return clean

    def delete(self, resources):
        clean = True
        for resource in resources:
            if resource["status"] in ("planned", "deleted"):
                continue
            if self.m["run_id"] not in resource["name"]:  # shared roles, subnets, buckets and log groups never qualify
                raise RuntimeError(f"refusing to delete {resource['name']}: not named for this run")
            try:
                DELETE[resource["kind"]](self, resource)
                resource["status"] = "deleted"
            except AwsError as exc:
                if exc.code in GONE:
                    resource["status"] = "deleted"
                else:
                    resource["status"] = "delete-failed"
                    clean = False
                    self.log("delete-failed", resource=resource["name"], error=str(exc)[:200])
            self.save()
        return clean

    def delete_bucket(self, resource):
        for item in self.aws("s3api", "list-objects-v2", {"Bucket": resource["name"]}).get("Contents", []):
            self.aws("s3api", "delete-object", {"Bucket": resource["name"], "Key": item["Key"]})
        self.aws("s3api", "delete-bucket", {"Bucket": resource["name"]})

    def delete_log_group(self, resource):
        events = self.aws("logs", "filter-log-events", {"logGroupName": resource["name"]}).get("events", [])
        saved = self.dir / "logs" / (resource["name"].strip("/").replace("/", "_") + ".json")
        saved.parent.mkdir(exist_ok=True)
        saved.write_text(json.dumps(events, indent=1))  # persisted before the log group is disposed of
        self.aws("logs", "delete-log-group", {"logGroupName": resource["name"]})

    def delete_role(self, resource):
        name = resource["name"]
        for policy in self.aws("iam", "list-role-policies", {"RoleName": name})["PolicyNames"]:
            self.aws("iam", "delete-role-policy", {"RoleName": name, "PolicyName": policy})
        for policy in self.aws("iam", "list-attached-role-policies", {"RoleName": name})["AttachedPolicies"]:
            self.aws("iam", "detach-role-policy", {"RoleName": name, "PolicyArn": policy["PolicyArn"]})
        self.until_free(lambda: self.aws("iam", "delete-role", {"RoleName": name}), ("DeleteConflict",), tries=12)

    def until_free(self, call, codes, tries=60):
        for attempt in range(tries):  # dependents (function versions, network interfaces) detach asynchronously
            try:
                return call()
            except AwsError as exc:
                if exc.code not in codes or attempt == tries - 1:
                    raise
                time.sleep(POLL)

    def delete_security_group(self, resource):
        """By name and run tag, so a crash between create and recording the ID still gets cleaned up."""
        filters = [{"Name": "group-name", "Values": [resource["name"]]},
                   {"Name": "tag:canarytape:run-id", "Values": [self.m["run_id"]]}]
        for group in self.aws("ec2", "describe-security-groups", {"Filters": filters})["SecurityGroups"]:
            self.until_free(lambda: self.aws("ec2", "delete-security-group", {"GroupId": group["GroupId"]}),
                            ("DependencyViolation",))

    def verify_ec2_gone(self, timeout=900):
        if self.res("provider")["status"] == "planned":
            return True  # no GPU capacity was ever requested
        tag = [{"Name": "tag:canarytape:run-id", "Values": [self.m["run_id"]]}]
        managed = {"IncludeManagedResources": True}  # Lambda-launched EC2 is HiddenByDefault
        live = [{"Name": "instance-state-name", "Values": ["pending", "running", "stopping", "stopped", "shutting-down"]}]

        def probe():
            left = {
                "instances": [i["InstanceId"] for r in self.aws("ec2", "describe-instances", {**managed, "Filters": tag + live})["Reservations"]
                              for i in r["Instances"]],
                "volumes": [v["VolumeId"] for v in self.aws("ec2", "describe-volumes", {**managed, "Filters": tag})["Volumes"]],
                "interfaces": [n["NetworkInterfaceId"] for n in
                               self.aws("ec2", "describe-network-interfaces", {**managed, "Filters": tag})["NetworkInterfaces"]],
                "elastic_ips": [a.get("AllocationId") for a in self.aws("ec2", "describe-addresses", {"Filters": tag})["Addresses"]],
            }
            return not any(left.values()), left
        try:
            self.wait("run-tagged instances, volumes and interfaces gone", probe, timeout)
        except TimeoutError as exc:
            self.log("residual-ec2", error=str(exc)[:300])
            return False
        self.log("verified-no-run-ec2", note="no run-tagged instances, volumes or network interfaces remain")
        return True


# ---- study summary ---------------------------------------------------------------------------
def reported_durations(logs):
    """request id -> Lambda-reported duration (ms): CPU REPORT lines, GPU (LMI) platform.report records."""
    found = {}
    for path in logs.glob("*.json"):
        for entry in json.loads(path.read_text()):
            line = re.search(r"REPORT RequestId: (\S+)\s+Duration: ([\d.]+) ms", entry.get("message", ""))
            if line:
                found[line.group(1)] = float(line.group(2))
            elif '"platform.report"' in entry.get("message", ""):
                record = json.loads(entry["message"])["record"]
                found[record["requestId"]] = record["metrics"]["durationMs"]
    return found


def spread(values):
    values = [v for v in values if v is not None]
    return {"samples": values, "median": statistics.median(values), "min": min(values), "max": max(values)} if values else None


def study_summary(m, records, reported, at, r):
    """Measured: per-sample timings of warm pairs. One-off: whole-session cost per 1,000 checked clips, failed calls
    included. Modeled: steady-state cost, labelled with its utilization assumption."""
    s, gb = m["batch_study"], m["settings"]["cpu"]["MemorySize"] / 1024
    for x in records:
        x["reported_ms"] = x.get("reported_ms") or reported.get(x.get("request_id"))
    gpu_hour = r["ec2_hour"] + r["management_hour"]
    instances = max(1, len(m.get("gpu_instances") or []))
    span = lambda a, b: (datetime.fromisoformat(at[b]) - datetime.fromisoformat(at[a])).total_seconds() if a in at and b in at else None  # noqa: E731
    gpu_seconds = {"until_capacity_off_requested": span("gpu-clock-start", "teardown-start"),
                   "until_teardown_done": span("gpu-clock-start", "teardown-done")}
    one_off = {}
    for kind in BACKEND:
        mine = [x for x in records if x["backend"] == kind]
        checked = sum(x.get("clips_checked", 0) for x in mine)
        requests = len(mine) * r["request"]
        usd = ({k: v and instances * v / 3600 * gpu_hour + requests for k, v in gpu_seconds.items()} if kind == "gpu" else
               {"billed": sum(x.get("billed_ms") or 0 for x in mine) / 1000 * gb * r["gb_second"] + requests})
        one_off[kind] = {"calls": len(mine), "failed_calls": sum(bool(x["problem"]) for x in mine), "clips_checked": checked,
                         "usd": {k: v and round(v, 6) for k, v in usd.items()},
                         "usd_per_1000_checked_clips": {k: round(v / checked * 1000, 6) if v and checked else None
                                                        for k, v in usd.items()}}
    sizes = []
    for b in s["batches"]:
        rows = [x for x in records if x.get("phase") == "study" and x.get("size") == b["size"] and x["pair"] >= 0]
        pairs = sorted({x["pair"] for x in rows})
        warm_pairs = [p for p in pairs if sum(x["warm"] for x in rows if x["pair"] == p) == 2]
        per = {}
        for kind in BACKEND:
            warm = [x for x in rows if x["backend"] == kind and x["pair"] in warm_pairs]
            stats = {k: spread([x[k] for x in warm]) for k in ("client_ms", "handler_ms", "s3_read_ms", "detector_ms",
                                                               "reported_ms", "billed_ms")}
            median = lambda k: stats[k] and stats[k]["median"]  # noqa: E731
            busy_ms = median("reported_ms") or median("handler_ms")
            per[kind] = {
                "warm_samples": len(warm), "timing_ms": stats,
                "clips_per_second": {"end_to_end": median("client_ms") and round(b["size"] / median("client_ms") * 1000, 1),
                                     "handler": median("handler_ms") and round(b["size"] / median("handler_ms") * 1000, 1)},
                "modeled_usd_per_1000_clips": busy_ms and round(1000 / b["size"] * (
                    (median("billed_ms") or busy_ms) / 1000 * gb * r["gb_second"] if kind == "cpu"
                    else busy_ms / 1000 / 3600 * gpu_hour) + 1000 / b["size"] * r["request"], 6),
            }
        sizes.append({"size": b["size"], "object_key": b["key"], "object_sha256": b["sha256"], "object_bytes": b["bytes"],
                      "event_sha256": b["event_sha256"], "measured_pairs": len(pairs), "warm_pairs": len(warm_pairs),
                      "enough_warm_pairs": len(warm_pairs) >= s["pairs"],
                      "not_warm": [{k: x[k] for k in ("backend", "pair", "not_warm_because")} for x in rows if not x["warm"]],
                      **per})
    ready = [z for z in sizes if z["enough_warm_pairs"]]
    faster = lambda k: next((z["size"] for z in ready if z["gpu"]["timing_ms"][k] and z["cpu"]["timing_ms"][k]  # noqa: E731
                             and z["gpu"]["timing_ms"][k]["max"] < z["cpu"]["timing_ms"][k]["min"]), None)
    cheaper = next((z["size"] for z in ready if z["gpu"]["modeled_usd_per_1000_clips"] is not None
                    and z["gpu"]["modeled_usd_per_1000_clips"] < z["cpu"]["modeled_usd_per_1000_clips"]), None)
    return {
        "bucket": s["bucket"], "region": m["region"], "planned_warm_pairs": s["pairs"],
        "inputs": {"corpus": s["corpus"], "ground_truth": s["expected_findings"]},
        "settings": m["settings"],
        "disclosure": "CPU: standard Lambda, 2,048 MB (Lambda allots CPU in proportion to memory). GPU: Lambda Managed "
                      "Instances, 4,096 MB at 4 GiB per vCPU, 3 GB accelerator memory, one execution environment with "
                      "concurrency 1 on a g6.xlarge (4 vCPUs, 16 GiB, one NVIDIA L4). Same region, client, event files "
                      "and S3 objects for both; calls are sequential.",
        "timing_boundaries": {"client_ms": "AWS CLI invoke round trip on the operator's machine (end to end, incl. S3 read)",
                              "handler_ms": "s3_read_ms + detector_ms inside the handler (GPU: after device synchronize)",
                              "reported_ms": "Lambda-reported duration from the saved logs", "billed_ms": "CPU only"},
        "sizes": sizes,
        "one_off": one_off,
        "modeled_assumption": "Modeled: back-to-back calls of one size; the GPU instance is busy 100% of the time with one "
                              "call at a time (utilization 1.0), billed for reported duration only. Warm throughput is "
                              "not continuous occupancy; at utilization u the GPU figure divides by u.",
        "conclusions": {
            "first_size_gpu_faster_end_to_end": faster("client_ms"),
            "first_size_gpu_faster_in_handler": faster("handler_ms"),
            "first_size_gpu_cheaper_modeled": cheaper,
            "rule": "faster = GPU warm maximum below CPU warm minimum (ranges do not overlap); cheaper = modeled at "
                    "utilization 1.0; only sizes with enough warm pairs count; null = no tested size shows it",
        },
    }


DELETE = {
    "function": lambda r, res: r.aws("lambda", "delete-function", {"FunctionName": res["name"]}),
    "bucket": lambda r, res: r.delete_bucket(res),
    "capacity-provider": lambda r, res: r.until_free(lambda: r.aws("lambda", "delete-capacity-provider", {
        "CapacityProviderName": res["name"]}), ("ResourceConflictException", "ResourceInUseException")),
    "security-group": lambda r, res: r.delete_security_group(res),
    "schedule": lambda r, res: r.aws("scheduler", "delete-schedule", {"Name": res["name"]}),
    "ecr-repo": lambda r, res: r.aws("ecr", "delete-repository", {"repositoryName": res["name"], "force": True}),
    "role": lambda r, res: r.delete_role(res),
    "log-group": lambda r, res: r.delete_log_group(res),
}


def interrupted(signum, _frame):
    raise KeyboardInterrupt(f"signal {signum}")


def open_run(run_id, execute, fresh):
    """--execute uses runs/RUN/manifest.json. A dry run works on runs/RUN/dryrun/, a disposable copy."""
    real = RUNS / run_id
    if not (real / "manifest.json").exists():
        sys.exit(f"No plan at {real / 'manifest.json'}. Run `python pilot.py plan ...` first.")
    if execute:
        shutil.rmtree(real / "dryrun", ignore_errors=True)  # a stale simulation must never shadow real state
        return Run(real, execute=True)
    sim = real / "dryrun"
    if fresh or not (sim / "manifest.json").exists():  # recover/teardown continue an existing simulation
        shutil.rmtree(sim, ignore_errors=True)
        sim.mkdir()
        shutil.copy(real / "manifest.json", sim / "manifest.json")
        subprocess.run([sys.executable, str(ROOT / "fake_aws.py"), "--state", str(sim / "fake"), "seed",
                        str(sim / "manifest.json")], check=True)
    return Run(sim, execute=False)


# ---- build: both artifacts, linux/amd64, verified before any AWS change -----------------------
def build():
    if not shutil.which("docker"):
        sys.exit("BLOCKED: no docker/buildx here. Install Docker Desktop, OrbStack or Colima, or build in CodeBuild (PREFLIGHT.md).")
    run = lambda *cmd: subprocess.run(cmd, check=True, capture_output=True, text=True).stdout  # noqa: E731
    run("docker", "buildx", "version")
    local = {name: sha256((ROOT / name).read_bytes()) for name in ("detector.py", "s3_event.py", *HANDLER_FILE.values())}
    images = {}
    for kind, dockerfile in (("cpu", "Dockerfile.cpu"), ("gpu", "Dockerfile")):
        tag = f"canarytape-{kind}:{local['detector.py'][:12]}"
        print(f"building {tag} from {dockerfile} for linux/amd64 ...")
        run("docker", "buildx", "build", "--platform", "linux/amd64", "--provenance=false", "--sbom=false",
            "--load", "-f", str(ROOT / dockerfile), "-t", tag, str(ROOT))
        info = json.loads(run("docker", "image", "inspect", tag))[0]
        report = json.loads(run("docker", "run", "--rm", "--platform", "linux/amd64", "--network", "none",
                                "--entrypoint", "python3", "-v", f"{ROOT}:/src:ro", tag,
                                "-I", "/src/image_check.py", kind).strip().splitlines()[-1])
        own, other = HANDLER_FILE[kind], HANDLER_FILE["gpu" if kind == "cpu" else "cpu"]
        problems = [
            *(["not linux/amd64"] if (info["Os"], info["Architecture"]) != ("linux", "amd64") else []),
            *(["CMD is not the handler entry point"] if info["Config"]["Cmd"] != [f"{own[:-3]}.handler"] else []),
            *(["no Lambda entrypoint"] if not info["Config"].get("Entrypoint") else []),
            *([f"{f} differs from local file" for f in ("detector.py", "s3_event.py", own) if report["sha256"].get(f) != local[f]]),
            *([f"{other} must not ship in the {kind} image"] if other in report["files"] else []),
            *(["numpy path of the detector disagrees"] if report.get("numpy_path_flags") != EXPECTED_FLAGS else []),
            *([report["detector_error"]] if "detector_error" in report else []),
        ]
        if kind == "cpu" and (report.get("handler_flags") != EXPECTED_FLAGS or report.get("handler_backend") != "NumPy/CPU"
                              or report.get("handler_detector_sha256") != sha256((ROOT / "detector.py").read_bytes())
                              or report.get("handler_environment") != 1):
            problems.append(f"CPU handler entry point failed: {report.get('entry_error')}")
        if kind == "gpu" and not report.get("entry_point"):
            error = report.get("entry_error", "handler not callable")
            if "cuda" not in error.lower():
                problems.append(f"GPU handler import failed: {error}")
            print(f"  note: GPU handler import needs a CUDA driver here: {error}")
        if problems:
            sys.exit(f"{kind} image FAILED verification: " + "; ".join(problems))
        images[kind] = {"tag": tag, "image_id": info["Id"], "base": (ROOT / dockerfile).read_text().split("FROM ", 1)[1].split()[0],
                        **{k: report.get(k) for k in ("python", "numpy", "cupy", "boto3", "files")}}
        print(f"  ok {kind}: linux/amd64, {info['Config']['Cmd'][0]}, python {report['python']}, numpy {report.get('numpy')}"
              + (f", cupy {report.get('cupy')}" if kind == "gpu" else "") + f", boto3 {report.get('boto3')}")
    BUILD.parent.mkdir(exist_ok=True)
    BUILD.write_text(json.dumps({"built_at": stamp(), "detector_sha256": local["detector.py"], "sources": local,
                                 "images": images}, indent=2))
    print(f"wrote {BUILD}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan", help="name, tag and price a run; writes runs/RUN/manifest.json (local only)")
    p.add_argument("--account", required=True, help="owner-confirmed 12-digit personal account ID")
    p.add_argument("--subnets", required=True, help="existing approved subnet IDs, comma separated")
    p.add_argument("--security-group", help="existing approved security group ID (default: the run creates one "
                   "with no inbound rules and deletes it at teardown)")
    p.add_argument("--profile", default="canarytape-personal")
    p.add_argument("--region", default="us-east-2")
    p.add_argument("--window-minutes", type=int, default=30, help="approved total GPU window incl. cleanup")
    p.add_argument("--watchdog-minutes", type=int, default=19, help="watchdog deactivates the GPU version after this")
    p.add_argument("--reserve-minutes", type=int, default=8, help="window kept free for teardown and termination")
    p.add_argument("--pairs", type=int, default=6, help="CPU/GPU invocation pairs (first + repeats)")
    p.add_argument("--study", action="store_true", help="also run the batch study (1/32/256 clips from S3) in the same GPU window")
    p.add_argument("--study-pairs", type=int, default=5, help="measured warm pairs per batch size (at least 5)")
    sub.add_parser("build", help="build and verify both linux/amd64 images locally")
    for name in ("run", "teardown", "recover"):
        s = sub.add_parser(name)
        s.add_argument("--run-id", required=True)
        s.add_argument("--execute", action="store_true", help="act on AWS (default: local dry run)")
    args = parser.parse_args()
    if args.command == "plan":
        return plan(args)
    if args.command == "build":
        return build()
    run = open_run(args.run_id, args.execute, fresh=args.command == "run")
    if args.command == "run":
        return run.run()
    clean = run.teardown()
    run.summarize(any(e["step"] == "pilot-passed" for e in run.m["events"]), clean)
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main())
