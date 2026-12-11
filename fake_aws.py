#!/usr/bin/env python3
"""Local stand-in for the `aws` and `docker` commands used by pilot.py dry runs. No network, no AWS.

  fake_aws.py --state DIR seed MANIFEST      start a simulated account (shared decoys + manifest resources)
  fake_aws.py --state DIR fire-schedules     run the watchdog schedules as EventBridge Scheduler would
  fake_aws.py --state DIR docker ARGS...     docker login/tag/push/image inspect
  fake_aws.py --state DIR SERVICE OP ...     the AWS CLI calls pilot.py makes

Shared decoys (a role, a log group, a bucket, the subnets) exist so a stray delete is caught.
Faults (env CANARY_FAULT): publish-failed | handler-error | parity-mismatch | cpu-fallback | throttle | quota-0 | gpu-busy |
wrong-instance-type | net-flap | gpu-delete-fails | study-mismatch | study-noise | s3-corrupt | kill-at:OP:TEXT | term-at:OP:TEXT
(study-mismatch: GPU flags differ for one clip of the 32-clip batch; study-noise: one GPU environment change and one GPU
throttle during the study; s3-corrupt: stored batch objects lose a byte, so the handlers' sha256 check rejects them.)
(kill/term signal pilot.py right after OP completes on a request whose parameters contain TEXT).
"""
import base64
import fnmatch
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SHARED = ["role:approved-shared-role", "log-group:/aws/lambda/approved-shared", "bucket:approved-shared-bucket"]


class Fail(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def need(state, key, code="ResourceNotFoundException"):
    if key not in state["resources"]:
        raise Fail(code, f"{key} not found")
    return state["resources"][key]


def add(state, key, value, code="ResourceConflictException"):
    if key in state["resources"]:
        raise Fail(code, f"{key} already exists")
    state["resources"][key] = value
    return value


def remove(state, key, code="ResourceNotFoundException"):
    if key in SHARED or key.startswith(("subnet:", "sg:")) or state["resources"].get(key, {}).get("shared"):
        state["violations"].append(key)
        raise Fail("AccessDenied", f"dry run refused to delete shared {key}")
    need(state, key, code)
    del state["resources"][key]


def role_exists(state, arn, code, message):
    if f"role:{arn.rsplit('/', 1)[-1]}" not in state["resources"]:
        raise Fail(code, message)


def launch(state, function, provider):
    n = len(state["ec2"])
    state["ec2"].append({"InstanceId": f"i-dryrun{n:04d}", "VolumeId": f"vol-dryrun{n:04d}",
                         "NetworkInterfaceId": f"eni-dryrun{n:04d}",
                         "InstanceType": "g6.2xlarge" if os.environ.get("CANARY_FAULT") == "wrong-instance-type" else "g6.xlarge",
                         "function": function, "State": {"Name": "running"}, "groups": provider["groups"],
                         "LaunchTime": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
                         "Tags": [{"Key": k, "Value": v} for k, v in provider["tags"].items()]})


def stop_instances(state, function=None):
    for instance in state["ec2"]:
        if function in (None, instance["function"]):
            if instance["State"]["Name"] != "terminated":
                instance["State"]["Name"] = "shutting-down"  # terminated after a describe-instances that sees it


def delete_function(state, name):
    remove(state, f"function:{name}")
    stop_instances(state, name)
    for key, value in state["resources"].items():
        if key.startswith("capacity-provider:"):
            value["detaching"] = 1  # versions detach asynchronously: the next provider delete conflicts once


def tagged(state, p, live_only):
    if not p.get("IncludeManagedResources"):
        return  # every fake instance is Lambda-launched, which AWS marks HiddenByDefault (seen 2026-12-10)
    filters = p.get("Filters", [])
    wanted = {f["Name"][4:]: set(f["Values"]) for f in filters if f["Name"].startswith("tag:")}
    states = next((set(f["Values"]) for f in filters if f["Name"] == "instance-state-name"), None)
    types = next((f["Values"] for f in filters if f["Name"] == "instance-type"), ["*"])
    for instance in state["ec2"]:
        tags = {t["Key"]: t["Value"] for t in instance["Tags"]}
        if all(tags.get(k) in v for k, v in wanted.items()) and any(fnmatch.fnmatch(instance["InstanceType"], t) for t in types):
            alive = instance["State"]["Name"] != "terminated"
            if (states is None or instance["State"]["Name"] in states) and (alive or not live_only):
                yield instance


class FakeS3:  # what the handlers' boto3 client returns, read from the fake bucket
    def __init__(self, state):
        self.state = state

    def get_object(self, Bucket, Key, Range):
        stored = need(self.state, f"bucket:{Bucket}", "NoSuchBucket")["objects"][Key]
        body = Path(stored["path"]).read_bytes()
        if stored.get("corrupt"):
            body = body[:-2] + body[-1:]
        return {"Body": __import__("io").BytesIO(body[: int(Range.rsplit("-", 1)[1]) + 1])}


def invoke(state, opts):
    name, qualifier = opts["--function-name"], opts.get("--qualifier", "$LATEST")
    function = need(state, f"function:{name}")
    if qualifier not in function["versions"]:
        raise Fail("ResourceNotFoundException", f"{name}:{qualifier} not found")
    gpu = "CapacityProviderConfig" in function["config"]
    fault = os.environ.get("CANARY_FAULT")
    event = json.loads(Path(opts["--payload"].removeprefix("fileb://")).read_bytes())
    study_calls = state.setdefault("study_gpu_calls", 0) + 1 if gpu and "s3" in event else 0
    if study_calls:
        state["study_gpu_calls"] = study_calls
    if gpu and (fault == "throttle" or fault == "study-noise" and study_calls == 9):
        raise Fail("TooManyRequestsException", "Rate exceeded")
    if fault == "study-noise" and study_calls == 5:
        function.pop("environment", None)  # Lambda replaced the GPU execution environment
    env = function.setdefault("environment", {"id": f"dry{len(state['calls']):09d}", "initialized_at": time.time() - 30,
                                              "init_ms": 812.4 if gpu else 95.1, "invocation": 0})
    env["invocation"] += 1
    request_id = f"dryrun-{len(state['calls']):04d}"
    state.setdefault("invocations", []).append({"function": name, "request_id": request_id, "gpu": gpu})
    if gpu and fault == "handler-error":
        body, error = {"errorType": "CUDARuntimeError", "errorMessage": "dry-run injected handler error"}, "Unhandled"
    else:
        sys.path.insert(0, str(ROOT))
        import numpy
        from detector import run
        from s3_event import resolve
        try:
            start = time.perf_counter()
            batch = resolve(event, FakeS3(state))
            read = time.perf_counter()
            result = run(batch, numpy)
            end = time.perf_counter()
        except ValueError as exc:  # what Lambda returns when the handler raises
            body, error = {"errorType": "ValueError", "errorMessage": str(exc)}, "Unhandled"
        else:
            if gpu and fault == "parity-mismatch":
                result["results"][0]["flags"][0]["start_ms"] += 100
            if gpu and fault == "study-mismatch" and len(result["results"]) == 32:
                result["results"][17]["flags"] = [{"start_ms": 0, "end_ms": 100, "peak_hz": 1010, "reason": "off_pitch"}]
            body = {**result, "backend": "CuPy/CUDA" if gpu and fault != "cpu-fallback" else "NumPy/CPU",
                    "device": "dry-run stand-in for NVIDIA L4" if gpu else "dry-run x86_64", "request_id": request_id,
                    "handler_ms": round((end - start) * 1000, 3), "s3_read_ms": round((read - start) * 1000, 3),
                    "detector_ms": round((end - read) * 1000, 3),
                    "detector_sha256": hashlib.sha256((ROOT / "detector.py").read_bytes()).hexdigest(), "environment": dict(env)}
            error = None
    Path(opts["outfile"]).write_text(json.dumps(body))
    meta = {"StatusCode": 200, "ExecutedVersion": qualifier, **({"FunctionError": error} if error else {})}
    if opts.get("--log-type") == "Tail":
        meta["LogResult"] = base64.b64encode(report_line(request_id, env["invocation"] == 1).encode()).decode()
    return meta


def report_line(request_id, first):
    """The CPU REPORT line as AWS writes it (tab separated)."""
    return (f"REPORT RequestId: {request_id}\tDuration: 9.10 ms\tBilled Duration: 10 ms\tMemory Size: 2048 MB\t"
            + ("Init Duration: 120.00 ms\t" if first else ""))


def aws(state, service, op, p, opts):
    r, account, region = state["resources"], state["account"], state["region"]
    if (service, op) == ("sts", "get-caller-identity") and sum(c.get("op") == "sts get-caller-identity" for c in state["calls"]) == 2 \
            and flap(state, "teardown-sts"):  # the teardown identity check hits a dropped connection once
        raise Fail("Network", 'Could not connect to the endpoint URL: "https://sts.us-east-2.amazonaws.com/"')
    if (service, op) == ("sts", "get-caller-identity"):
        return {"Account": account, "UserId": "DRYRUN", "Arn": f"arn:aws:sts::{account}:assumed-role/dry-run/session"}
    if (service, op) == ("service-quotas", "get-service-quota"):
        return {"Quota": {"QuotaCode": p["QuotaCode"], "Value": 0.0 if os.environ.get("CANARY_FAULT") == "quota-0" else 24.0}}
    if service == "logs":
        key = f"log-group:{p['logGroupName']}"
        if op == "create-log-group":
            return add(state, key, {"tags": p.get("tags", {})}, "ResourceAlreadyExistsException") and {}
        if op == "put-retention-policy":
            need(state, key)["retention"] = p["retentionInDays"]
            return {}
        if op == "filter-log-events":
            need(state, key)
            reports = [report_line(c["request_id"], False) if not c["gpu"] else json.dumps(
                {"type": "platform.report", "record": {"requestId": c["request_id"], "metrics": {"durationMs": 4.2}}})
                for c in state.get("invocations", []) if p["logGroupName"] == f"/aws/lambda/{c['function']}"]
            return {"events": [{"timestamp": 0, "message": m} for m in ["dry-run log line", *reports]]}
        if op == "delete-log-group":
            return remove(state, key) or {}
    if service == "iam":
        key = f"role:{p['RoleName']}"
        if op == "create-role":
            return {"Role": add(state, key, {"inline": {}, "attached": [], "trust": p["AssumeRolePolicyDocument"]},
                                "EntityAlreadyExists") and {"RoleName": p["RoleName"]}}
        role = need(state, key, "NoSuchEntity")
        if op == "put-role-policy":
            role["inline"][p["PolicyName"]] = p["PolicyDocument"]
        elif op == "attach-role-policy":
            role["attached"].append(p["PolicyArn"])
        elif op == "list-role-policies":
            return {"PolicyNames": list(role["inline"])}
        elif op == "list-attached-role-policies":
            return {"AttachedPolicies": [{"PolicyArn": a, "PolicyName": a.rsplit("/", 1)[-1]} for a in role["attached"]]}
        elif op == "delete-role-policy":
            del role["inline"][p["PolicyName"]]
        elif op == "detach-role-policy":
            role["attached"].remove(p["PolicyArn"])
        elif op == "delete-role":
            if role["inline"] or role["attached"]:
                raise Fail("DeleteConflict", "role still has policies")
            if p["RoleName"].endswith("-operator") and any(i["State"]["Name"] != "terminated" for i in state["ec2"]):
                state["violations"].append(f"{key} deleted before its GPU instances terminated")
            remove(state, key, "NoSuchEntity")
        return {}
    if service == "ecr":
        if op == "get-login-password":
            return "dry-run-password-not-real"
        key = f"ecr-repo:{p['repositoryName']}"
        if op == "create-repository":
            add(state, key, {"images": {}}, "RepositoryAlreadyExistsException")
            return {"repository": {"repositoryName": p["repositoryName"]}}
        repo = need(state, key, "RepositoryNotFoundException")
        if op == "describe-images":
            tag = p["imageIds"][0]["imageTag"]
            if tag not in repo["images"]:
                raise Fail("ImageNotFoundException", f"{tag} not pushed")
            return {"imageDetails": [{"imageDigest": repo["images"][tag], "imageTags": [tag]}]}
        if op == "delete-repository":
            if repo["images"] and not p.get("force"):
                raise Fail("RepositoryNotEmptyException", "repository has images")
            return remove(state, key, "RepositoryNotFoundException") or {}
    if service == "lambda":
        if op == "create-capacity-provider":
            role_exists(state, p["PermissionsConfig"]["CapacityProviderOperatorRoleArn"],
                        "InvalidParameterValueException", "The operator role cannot be assumed")
            if p["InstanceRequirements"] != {"Architectures": ["x86_64"], "AllowedInstanceTypes": ["g6.xlarge"]}:
                raise Fail("ValidationException", "dry run only models the approved g6.xlarge provider")
            vcpus = p.get("CapacityProviderScalingConfig", {}).get("MaxVCpuCount", 400)
            if vcpus < 12:  # observed in us-east-2 for g6.xlarge, 1 or 3 subnets (probe 2026-12-10)
                raise Fail("InvalidParameterValueException", f"The requested maximum vCPU count {vcpus} is below the "
                           "recommended minimum. Increase the vCPU count or reduce current usage and try again.")
            groups = p["VpcConfig"]["SecurityGroupIds"]
            if not groups or not all({f"sg:{g}", f"security-group:{g}"} & set(r) for g in groups):
                raise Fail("InvalidParameterValueException", f"security groups {groups} not found")
            arn = f"arn:aws:lambda:{region}:{account}:capacity-provider:{p['CapacityProviderName']}"
            add(state, f"log-group:/aws/lambda/capacity-provider/{p['CapacityProviderName']}", {"tags": {}})  # AWS-made
            add(state, f"capacity-provider:{p['CapacityProviderName']}",
                {"arn": arn, "tags": p.get("PropagateTags", {}).get("ExplicitTags", {}), "detaching": 0, "groups": groups})
            return {"CapacityProvider": {"CapacityProviderArn": arn, "State": "Pending"}}
        if op == "get-capacity-provider":
            provider = need(state, f"capacity-provider:{p['CapacityProviderName']}")
            return {"CapacityProvider": {"CapacityProviderArn": provider["arn"], "State": "Active"}}
        if op == "delete-capacity-provider":
            key = f"capacity-provider:{p['CapacityProviderName']}"
            provider = need(state, key)
            attached = [k for k, v in r.items() if k.startswith("function:") and provider["arn"] in json.dumps(v["config"])]
            if attached or provider["detaching"]:
                provider["detaching"] = 0
                raise Fail("ResourceConflictException", "function versions are still attached")
            return remove(state, key) or {}
        if op == "invoke":
            return invoke(state, opts)
        name = p["FunctionName"]
        key = f"function:{name}"
        if op == "create-function":
            role_exists(state, p["Role"], "InvalidParameterValueException",
                        "The role defined for the function cannot be assumed by Lambda.")
            repo, _, digest = p["Code"]["ImageUri"].split("/", 1)[1].partition("@")
            if digest not in need(state, f"ecr-repo:{repo}", "InvalidParameterValueException")["images"].values():
                raise Fail("InvalidParameterValueException", "image digest not found in repository")
            if "CapacityProviderConfig" in p:
                provider_arn = p["CapacityProviderConfig"]["LambdaManagedInstancesCapacityProviderConfig"]["CapacityProviderArn"]
                need(state, f"capacity-provider:{provider_arn.rsplit(':', 1)[-1]}", "InvalidParameterValueException")
            add(state, key, {"config": p, "versions": ["$LATEST"]})
            return {"FunctionName": name, "State": "Pending"}
        function = need(state, key)
        gpu = "CapacityProviderConfig" in function["config"]
        if op == "get-function-configuration":
            qualifier = p.get("Qualifier", "$LATEST")
            if qualifier not in function["versions"]:
                raise Fail("ResourceNotFoundException", f"{name}:{qualifier} not found")
            if gpu and qualifier != "$LATEST" and os.environ.get("CANARY_FAULT") == "publish-failed":
                return {"State": "Failed", "LastUpdateStatus": "Successful", "Version": qualifier,
                        "StateReasonCode": "InsufficientCapacityException", "StateReason": "dry-run injected: no g6.xlarge capacity"}
            if gpu and qualifier == "$LATEST":  # as observed on AWS 2026-12-10: never invocable until published
                return {"State": "ActiveNonInvocable", "LastUpdateStatus": "Successful", "Version": qualifier}
            return {"State": "Active", "LastUpdateStatus": "Successful", "Version": qualifier}
        if op == "get-function":
            uri = function["config"]["Code"]["ImageUri"]
            return {"Configuration": {"FunctionName": name}, "Code": {"ImageUri": uri, "ResolvedImageUri": uri}}
        if op == "publish-version":
            version = "$LATEST.PUBLISHED" if p.get("PublishTo") else str(len(function["versions"]))  # as AWS returns
            function["versions"].append(version)
            if gpu and os.environ.get("CANARY_FAULT") != "publish-failed":
                provider_arn = function["config"]["CapacityProviderConfig"]["LambdaManagedInstancesCapacityProviderConfig"]["CapacityProviderArn"]
                for _ in range(3):  # pessimistic: AWS's default three instances for AZ resiliency
                    launch(state, name, r[f"capacity-provider:{provider_arn.rsplit(':', 1)[-1]}"])
            return {"FunctionName": name, "Version": version}
        if op == "put-function-scaling-config":
            if p["Qualifier"] not in function["versions"]:
                raise Fail("ResourceNotFoundException", f"{name}:{p['Qualifier']} not found")
            keep = p["FunctionScalingConfig"].get("MaxExecutionEnvironments", 50)
            for instance in [i for i in state["ec2"] if i["function"] == name and i["State"]["Name"] == "running"][keep:]:
                instance["State"]["Name"] = "shutting-down"  # one environment per g6.xlarge here
            return {"FunctionState": "Active"}
        if op == "list-versions-by-function":
            return {"Versions": [{"Version": v} for v in function["versions"]]}
        if op == "delete-function":
            if gpu and os.environ.get("CANARY_FAULT") == "gpu-delete-fails":
                raise Fail("ServiceException", "dry-run injected: the function could not be deleted")
            delete_function(state, name)
            return {}
    if service == "s3api":
        key = f"bucket:{p['Bucket']}"
        if op == "create-bucket":
            if p.get("CreateBucketConfiguration", {}).get("LocationConstraint") != region:
                raise Fail("IllegalLocationConstraintException", "bucket must be in the run's region")
            add(state, key, {"objects": {}, "tags": {}}, "BucketAlreadyOwnedByYou")
            return {"Location": f"/{p['Bucket']}"}
        bucket = need(state, key, "NoSuchBucket")
        if op == "put-bucket-tagging":
            bucket["tags"] = {t["Key"]: t["Value"] for t in p["Tagging"]["TagSet"]}
            return {}
        if op == "put-object":
            bucket["objects"][p["Key"]] = {"path": opts["--body"], "corrupt": os.environ.get("CANARY_FAULT") == "s3-corrupt"}
            return {"ETag": '"dryrun"'}
        if op == "list-objects-v2":
            return {"Contents": [{"Key": k} for k in bucket["objects"]]} if bucket["objects"] else {}
        if op == "delete-object":
            bucket["objects"].pop(p["Key"], None)
            return {}
        if op == "delete-bucket":
            if bucket["objects"]:
                raise Fail("BucketNotEmpty", "The bucket you tried to delete is not empty")
            return remove(state, key, "NoSuchBucket") or {}
    if service == "scheduler":
        key = f"schedule:{p['Name']}"
        if op == "create-schedule":
            role_exists(state, p["Target"]["RoleArn"], "ValidationException",
                        "The execution role you provide must allow AWS EventBridge Scheduler to assume the role.")
            add(state, key, {"target": p["Target"], "at": p["ScheduleExpression"]}, "ConflictException")
            return {"ScheduleArn": f"arn:aws:scheduler:{region}:{account}:schedule/default/{p['Name']}"}
        if op == "delete-schedule":
            return remove(state, key) or {}
    if service == "ec2":
        filters = p.get("Filters", [])
        if op == "describe-instances":
            seen = list(tagged(state, p, False))
            found = [json.loads(json.dumps({k: i[k] for k in ("InstanceId", "InstanceType", "State", "Tags", "LaunchTime")}))
                     for i in seen]
            for instance in seen:  # terminates once a caller has seen it shutting down, so a blind check cannot pass early
                if instance["State"]["Name"] == "shutting-down":
                    instance["State"]["Name"] = "terminated"
            if os.environ.get("CANARY_FAULT") == "gpu-busy" and p.get("IncludeManagedResources") \
                    and not any(f["Name"].startswith("tag:") for f in filters):  # someone else's managed GPU instance, also hidden
                found.append({"InstanceId": "i-notthisrun01", "InstanceType": "g6.xlarge", "State": {"Name": "running"}, "Tags": []})
            return {"Reservations": [{"Instances": found}] if found else []}
        if op == "describe-addresses":
            return {"Addresses": []}  # the run never allocates Elastic IPs
        if op == "describe-subnets":
            return {"Subnets": [{"SubnetId": s, "VpcId": need(state, f"subnet:{s}", "InvalidSubnetID.NotFound")["vpc"]}
                                for s in p["SubnetIds"]]}
        if op == "create-security-group":
            if any(v.get("name") == p["GroupName"] for v in r.values()):
                raise Fail("InvalidGroup.Duplicate", f"security group {p['GroupName']} already exists")
            group_id = f"sg-dryrun{len(state['calls']):04d}"
            tags = {t["Key"]: t["Value"] for spec in p.get("TagSpecifications", []) for t in spec["Tags"]}
            add(state, f"security-group:{group_id}", {"name": p["GroupName"], "vpc": p["VpcId"], "tags": tags})
            return {"GroupId": group_id}
        if op == "describe-security-groups":
            want = {f["Name"]: set(f["Values"]) for f in filters}
            return {"SecurityGroups": [
                {"GroupId": k.split(":", 1)[1], "GroupName": v["name"]} for k, v in r.items() if k.startswith("security-group:")
                and v["name"] in want.get("group-name", {v["name"]})
                and v["tags"].get("canarytape:run-id") in want.get("tag:canarytape:run-id", {v["tags"].get("canarytape:run-id")})]}
        if op == "delete-security-group":
            key = f"security-group:{p['GroupId']}"
            need(state, key, "InvalidGroup.NotFound")
            if any(p["GroupId"] in i["groups"] and i["State"]["Name"] != "terminated" for i in state["ec2"]):
                raise Fail("DependencyViolation", "resource has a dependent object")
            return remove(state, key) or {}
        if op == "describe-volumes":
            return {"Volumes": [{"VolumeId": i["VolumeId"]} for i in tagged(state, p, True)]}
        if op == "describe-network-interfaces":
            return {"NetworkInterfaces": [{"NetworkInterfaceId": i["NetworkInterfaceId"]} for i in tagged(state, p, True)]}
    raise Fail("NotModelled", f"dry run does not model {service} {op}")


def flap(state, what):
    """net-flap fault: the first `what` fails as if the network dropped, later ones succeed."""
    if os.environ.get("CANARY_FAULT") == "net-flap" and what not in state.setdefault("flapped", []):
        state["flapped"].append(what)
        return True
    return False


def docker(state, args, stdin):
    if args[:2] == ["image", "inspect"]:
        return json.dumps([{"Id": args[2], "Os": "linux", "Architecture": "amd64"}])
    if args[0] == "login":
        if not stdin:
            raise Fail("DockerLogin", "no password on stdin")
        return "Login Succeeded"
    if args[0] == "tag":
        state.setdefault("docker_tags", {})[args[2]] = args[1]
        return ""
    if args[0] == "push":
        if flap(state, "push"):
            raise Fail("DockerPush", "failed to copy: failed to do request: write tcp: broken pipe")
        registry_repo, _, tag = args[1].rpartition(":")
        repo = need(state, f"ecr-repo:{registry_repo.split('/', 1)[1]}", "RepositoryNotFoundException")
        source = state.get("docker_tags", {}).get(args[1])
        if source is None:
            raise Fail("DockerPush", "tag does not exist locally")
        repo["images"][tag] = "sha256:" + hashlib.sha256(f"{source}{tag}".encode()).hexdigest()
        return f"{tag}: digest: {repo['images'][tag]} size: 1234"
    raise Fail("NotModelled", f"dry run does not model docker {args[0]}")


def seed(state_dir, manifest_path):
    m = json.loads(Path(manifest_path).read_text())
    state = {"account": m["account"], "profile": m["profile"], "region": m["region"], "calls": [], "violations": [],
             "ec2": [], "resources": {key: {"shared": True, "inline": {}, "attached": []} for key in SHARED}}
    for subnet in m["shared"]["subnet_ids"]:
        state["resources"][f"subnet:{subnet}"] = {"shared": True, "vpc": "vpc-dryrun0001"}
    for group in m["shared"]["security_group_ids"]:
        state["resources"][f"sg:{group}"] = {"shared": True, "vpc": "vpc-dryrun0001"}
    state["resources"]["security-group:sg-decoy0001"] = {"shared": True, "name": "default", "vpc": "vpc-dryrun0001", "tags": {}}
    for res in m["resources"]:  # mirror whatever a real run may have left behind
        if res["status"] in ("creating", "created", "delete-failed"):
            kind = res["kind"]
            value = {"role": {"inline": {"policy": "{}"}, "attached": []}, "ecr-repo": {"images": {"x": "sha256:0"}},
                     "capacity-provider": {"arn": res["arn"], "tags": m["tags"], "detaching": 0, "groups": []},
                     "function": {"config": {"Code": {"ImageUri": ""}}, "versions": ["$LATEST", "1"]},
                     "bucket": {"objects": {}, "tags": m["tags"]}}.get(kind, {})
            if kind == "security-group":
                key, value = f"security-group:{res.get('id') or 'sg-seeded0001'}", {
                    "name": res["name"], "vpc": "vpc-dryrun0001", "tags": {"canarytape:run-id": m["run_id"]}}
            else:
                key = f"{kind}:{res['name']}"
            state["resources"][key] = value
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "state.json").write_text(json.dumps(state, indent=1))


def fire_schedules(state):
    """What EventBridge Scheduler does at the deadline, without this tool running."""
    for key in [k for k in state["resources"] if k.startswith("schedule:")]:
        target = state["resources"].pop(key)["target"]  # ActionAfterCompletion=DELETE
        action, payload = target["Arn"].rsplit(":", 1)[-1], json.loads(target["Input"])
        if action == "putFunctionScalingConfig":
            function = state["resources"].get(f"function:{payload['FunctionName']}")
            if not function or payload["Qualifier"] not in function["versions"]:  # Scheduler's target call fails
                state.setdefault("fired", []).append(f"FAILED putFunctionScalingConfig {payload['FunctionName']}:{payload['Qualifier']}")
                continue
            if payload["FunctionScalingConfig"].get("MaxExecutionEnvironments") == 0:  # only scaling to zero stops instances
                stop_instances(state, payload["FunctionName"])
        elif action == "deleteFunction" and f"function:{payload['FunctionName']}" in state["resources"]:
            delete_function(state, payload["FunctionName"])
        state.setdefault("fired", []).append(f"{action} {payload['FunctionName']}")


def main(argv):
    state_dir = Path(argv[argv.index("--state") + 1])
    args = argv[argv.index("--state") + 2:]
    if args[0] == "seed":
        return seed(state_dir, args[1]) or 0
    path = state_dir / "state.json"
    state = json.loads(path.read_text())
    if args[0] == "fire-schedules":
        fire_schedules(state)
        path.write_text(json.dumps(state, indent=1))
        return 0
    try:
        if args[0] == "docker":
            state["calls"].append({"docker": args[1:3]})
            out = docker(state, args[1:], sys.stdin.read() if args[1] == "login" else None)
        else:
            service, op, opts, params, i = args[0], args[1], {}, {}, 2
            while i < len(args):
                if args[i].startswith("--") and args[i] not in ("--no-cli-pager",):
                    opts[args[i]], i = args[i + 1], i + 2
                else:
                    opts["outfile"], i = args[i], i + 1
            if "--cli-input-json" in opts:
                params = json.loads(Path(opts["--cli-input-json"].removeprefix("file://")).read_text())
            if (opts.get("--profile"), opts.get("--region")) != (state["profile"], state["region"]):
                raise Fail("BindingError", "call not bound to the run's profile and region")
            state["calls"].append({"argv": args, "op": f"{service} {op}"})
            out = aws(state, service, op, params, opts)
    except Fail as exc:
        path.write_text(json.dumps(state, indent=1))
        operation = args[1] if args[0] != "docker" else "docker"
        print(f"aws: [ERROR]: An error occurred ({exc.code}) when calling the {operation} operation: {exc}\n\n"
              "Additional error details:\nType: User", file=sys.stderr)  # aws-cli 2.43 layout
        return 254
    path.write_text(json.dumps(state, indent=1))
    print(out if isinstance(out, str) else json.dumps(out))
    fault = os.environ.get("CANARY_FAULT", "")
    if fault.startswith(("kill-at:", "term-at:")) and args[0] != "docker":
        _, op, text = fault.split(":", 2)
        if op == args[1] and text in json.dumps(params) + opts.get("--function-name", ""):  # never argv: it holds file paths
            sys.stdout.flush()
            os.kill(os.getppid(), signal.SIGKILL if fault.startswith("kill") else signal.SIGTERM)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
