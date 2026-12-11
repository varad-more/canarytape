#!/usr/bin/env python3
"""CanaryTape CPU/GPU pilot for ONE personal AWS account. Every command is a local dry run unless --execute.

  python pilot.py plan --account 123456789012 --subnets subnet-a,subnet-b [--security-group sg-x]
  python pilot.py build                               # build + verify both linux/amd64 images locally
  python pilot.py run      --run-id RUN [--execute]   # push, CPU, watchdog, GPU, pilot pairs; always tears down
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
GONE = {"ResourceNotFoundException", "NoSuchEntity", "RepositoryNotFoundException", "ResourceNotFound", "InvalidGroup.NotFound"}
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
    run_id = f"ct-{now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
    account, region = args.account, args.region
    arn = lambda service, rest: f"arn:aws:{service}:{region}:{account}:{rest}"  # noqa: E731
    role_arn = lambda name: f"arn:aws:iam::{account}:role/{name}"  # noqa: E731
    entry = lambda key, kind, name, resource_arn: {"key": key, "kind": kind, "name": name,  # noqa: E731
                                                   "arn": resource_arn, "status": "planned"}
    log = {k: f"/aws/lambda/{run_id}-{k}" for k in ("cpu", "gpu")}
    fn = {k: arn("lambda", f"function:{run_id}-{k}") for k in ("cpu", "gpu")}
    resources = [  # creation order; teardown walks it backwards
        entry("log-cpu", "log-group", log["cpu"], arn("logs", f"log-group:{log['cpu']}")),
        entry("log-gpu", "log-group", log["gpu"], arn("logs", f"log-group:{log['gpu']}")),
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
            [f"{names['log-cpu']['arn']}:*", f"{names['log-gpu']['arn']}:*"])]},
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
        "batch_study": batch_plan(directory, run_id),
        "resources": resources,
        "events": [],
    }
    manifest["estimate_usd"] = estimate(manifest)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Planned run {run_id} for account ...{account[-4:]}, profile {args.profile}, region {region}.")
    print(f"Ownership manifest: {directory / 'manifest.json'} ({len(resources)} run-owned resources, all 'planned').")
    for r in resources:
        print(f"  {r['kind']:<18} {r['name']}")
    print_estimate(manifest)
    print(f"\nNext: python pilot.py run --run-id {run_id}            (dry run, no AWS)")
    return 0


def batch_plan(directory, run_id):
    """Later batch study: identical S3 objects for both backends, one hash manifest per batch (created locally now)."""
    corpus_path = ROOT / "fixtures" / "batch_event.json"
    expected_path = ROOT / "fixtures" / "batch_manifest.json"
    corpus = json.loads(corpus_path.read_text())["clips"]
    batches = []
    for size in (1, 32, 256):
        body = (json.dumps({"clips": corpus[:size]}, sort_keys=True) + "\n").encode()
        (directory / "batches" / f"batch-{size:03d}.json").write_bytes(body)
        batches.append({"size": size, "key": f"{run_id}/batch-{size:03d}.json", "sha256": sha256(body),
                        "bytes": len(body), "clip_ids": [c["id"] for c in corpus[:size]]})
    return {"status": "not created in the pilot; needs its own approved run",
            "bucket": f"{run_id}-batches", "region_rule": "same region as functions and ECR",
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


def estimate_lines(manifest):
    r, minutes, pairs = rates(), manifest["window_minutes"], manifest["pairs"]
    n = MAX_INSTANCES
    lines = [
        (f"EC2 g6.xlarge x{n} (provider cap), up to {minutes} min", n * r["ec2_hour"] * minutes / 60),
        (f"Lambda Managed Instances management fee x{n}", n * r["management_hour"] * minutes / 60),
        (f"CPU Lambda: {pairs} calls x 2 GiB x <=10 s", pairs * 2 * 10 * r["gb_second"]),
        (f"{2 * pairs} synchronous requests", 2 * pairs * r["request"]),
        ("ECR storage ~2.13 GB for <= 1 day", 2.13 * 0.10 / 30),
        ("CloudWatch Logs <= 1 MB (1-day retention)", 0.0005),
        ("Watchdog: EventBridge Scheduler, <= 2 invocations", 2 * 1.00 / 1e6),
        (f"Public IPv4 x{n} (IGW-only egress)", n * 0.005 * minutes / 60),
        (f"EBS root 100 GB gp3 x{n}, only if billed (docs: included)", n * 100 * 0.08 / 730 * minutes / 60),
        ("IAM roles, log groups, schedules, provider, SG", 0.0),
        ("S3, NAT, VPC endpoints, CodeBuild (none created)", 0.0),
    ]
    return lines


def print_estimate(manifest):
    lines = estimate_lines(manifest)
    print(f"\nList-price estimate, {manifest['region']}, no credits (rates from prices/):")
    for label, usd in lines:
        print(f"  {label:<52} ${usd:.4f}")
    print(f"  {'Total upper bound':<52} ${sum(u for _, u in lines):.4f}")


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
        qualifiers = {k: m["versions"][k]["published"] for k in BACKEND}
        m["versions"]["gpu"]["invoked_qualifier"] = qualifiers["gpu"]
        results = self.dir / "results.jsonl"
        for pair in range(m["pairs"]):  # pair 0 = first invocation per backend, then repeats; no extra calls
            findings = {}
            for order, kind in enumerate(("cpu", "gpu") if pair % 2 == 0 else ("gpu", "cpu")):
                if time.monotonic() > self.deadline:
                    raise TimeoutError("invocation stop time reached; remaining calls refused")
                record = self.invoke(kind, qualifiers[kind], pair, order)
                with results.open("a") as out:  # persisted locally before anything can be torn down
                    out.write(json.dumps(record) + "\n")
                if record["problem"]:
                    raise RuntimeError(f"{kind} pair {pair}: {record['problem']}")
                findings[kind] = record["result"]
            if findings["cpu"] != findings["gpu"]:
                raise RuntimeError(f"parity mismatch in pair {pair}")
        self.log("pilot-passed", pairs=m["pairs"], gpu_qualifier=qualifiers["gpu"], results=str(results.name))

    def invoke(self, kind, qualifier, pair, order):
        m, name = self.m, self.res(f"fn-{kind}")["name"]
        out = self.dir / "responses" / f"{pair:02d}-{kind}.json"
        out.parent.mkdir(exist_ok=True)
        tail = ("--log-type", "Tail") if kind == "cpu" else ()  # LMI bills instance time, not duration
        record = {"pair": pair, "order": order, "backend": kind, "qualifier": qualifier, "at": stamp(),
                  "event_sha256": m["fixture"]["event_sha256"], "attempts": 1, "throttled": False}
        sent = time.time()
        start = time.perf_counter()
        try:  # one attempt: the CLI must not retry silently, so every call stays inside the envelope
            meta = self.aws("lambda", "invoke", None, "--function-name", name, "--qualifier", qualifier,
                            "--payload", f"fileb://{ROOT / m['fixture']['event']}", *tail, str(out), attempts=1)
        except AwsError as exc:
            return {**record, "throttled": exc.code in THROTTLES, "problem": f"invoke refused: {exc.code}", "result": None}
        client_ms = round((time.perf_counter() - start) * 1000, 1)
        try:
            body = json.loads(out.read_text() or "{}")
        except ValueError:
            body = {}
        results, env = body.get("results") or [], body.get("environment") or {}
        clip = results[0] if len(results) == 1 else {}
        log = base64.b64decode(meta.get("LogResult", "")).decode("utf-8", "replace")
        billed, init = (re.search(rf"{label}: ([\d.]+) ms", log) for label in ("Billed Duration", "Init Duration"))
        problem = (f"FunctionError {meta['FunctionError']}: {body.get('errorType')}" if meta.get("FunctionError")
                   else f"status {meta.get('StatusCode')}" if meta.get("StatusCode") != 200
                   else f"executed version {meta.get('ExecutedVersion')} is not {qualifier}" if meta.get("ExecutedVersion") != qualifier
                   else f"backend {body.get('backend')}: silent fallback refused" if body.get("backend") != BACKEND[kind]
                   else "no CUDA device reported" if kind == "gpu" and not body.get("device")
                   else f"expected exactly clip {CLIP_ID}, got {[r.get('id') for r in results]}" if clip.get("id") != CLIP_ID
                   else "clip hash differs from glitch.wav" if clip.get("sha256") != m["fixture"]["clip_sha256"]
                   else "deployed detector revision differs" if body.get("detector_sha256") != m["artifacts"]["detector_sha256"]
                   else f"finding {clip.get('flags')}" if clip.get("flags") != EXPECTED_FLAGS
                   else None)
        first = env.get("invocation") == 1
        return {**record, "status_code": meta.get("StatusCode"), "function_error": meta.get("FunctionError"),  # raw invoke metadata
                "executed_version": meta.get("ExecutedVersion"), "request_id": body.get("request_id"),
                "backend_label": body.get("backend"), "device": body.get("device"), "clip_id": clip.get("id"),
                "clip_sha256": clip.get("sha256"), "detector_sha256": body.get("detector_sha256"),
                "client_ms": client_ms, "handler_ms": body.get("handler_ms"),
                "billed_ms": float(billed.group(1)) if billed else None,
                "init_duration_ms": float(init.group(1)) if init else None,
                "environment_id": env.get("id"), "environment_invocation": env.get("invocation"),
                "environment_init_ms": env.get("init_ms"),
                "environment_age_s": round(sent - env["initialized_at"], 1) if env.get("initialized_at") else None,
                "first_in_environment": first, "cold_start_verified": bool(first and init),
                "result": clip and {"id": clip["id"], "sha256": clip.get("sha256"), "flags": clip.get("flags")},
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
            ok = [x for x in records if x["backend"] == kind and not x["problem"]]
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
            "artifacts": {k: {f: v.get(f) for f in ("image_id", "digest", "uri", "base")} for k, v in
                          ((m.get("artifacts") or {}).get("images") or {}).items()},
            "detector_sha256": (m.get("artifacts") or {}).get("detector_sha256"),
            "versions": m["versions"], "gpu_instances": m.get("gpu_instances"),
            "invocations": {"total": len(records), "retries": 0, "throttles": sum(x["throttled"] for x in records),
                            "failed": sum(bool(x["problem"]) for x in records)},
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


DELETE = {
    "function": lambda r, res: r.aws("lambda", "delete-function", {"FunctionName": res["name"]}),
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
