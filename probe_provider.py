#!/usr/bin/env python3
"""$0 probe: which MaxVCpuCount / subnet count does AWS accept for a g6.xlarge capacity provider?

Creates only a probe operator role, a no-inbound security group and capacity providers with NO function,
so no instance launches. Deletes everything in `finally`, then verifies nothing tagged with the probe ID remains.
  python probe_provider.py --profile default --region us-east-2 --subnets subnet-a,subnet-b,subnet-c
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

OPERATOR_POLICY = "arn:aws:iam::aws:policy/AWSLambdaManagedEC2ResourceOperator"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--region", required=True)
    ap.add_argument("--subnets", required=True)
    args = ap.parse_args()
    subnets = args.subnets.split(",")
    pid = f"ct-probe-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    tags = {"canarytape:run-id": pid, "canarytape:owner": "canarytape-probe"}
    out_dir = Path(__file__).resolve().parent / "runs" / pid
    out_dir.mkdir(parents=True)
    account = None

    def aws(*cmd):
        proc = subprocess.run(["aws", *cmd, "--profile", args.profile, "--region", args.region, "--output", "json",
                               "--no-cli-pager"], capture_output=True, text=True, env={**os.environ, "AWS_MAX_ATTEMPTS": "2"})
        if proc.returncode:
            err = re.search(r"An error occurred \(([\w.]+)\)[^\n]*", proc.stderr)
            raise RuntimeError((err.group(0) if err else proc.stderr.strip()[-300:]).replace(account or "~", "<account>"))
        return json.loads(proc.stdout) if proc.stdout.strip() else {}

    account = aws("sts", "get-caller-identity")["Account"]
    print(f"probe {pid}: account ...{account[-4:]}, {args.region}, {len(subnets)} subnets available")
    results, made = [], {"providers": []}
    try:
        role = aws("iam", "create-role", "--role-name", f"{pid}-operator", "--tags",
                   *[f"Key={k},Value={v}" for k, v in tags.items()], "--assume-role-policy-document",
                   json.dumps({"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {
                       "Service": "lambda.amazonaws.com"}, "Action": "sts:AssumeRole"}]}))["Role"]["Arn"]
        made["role"] = f"{pid}-operator"
        aws("iam", "attach-role-policy", "--role-name", made["role"], "--policy-arn", OPERATOR_POLICY)
        vpc = aws("ec2", "describe-subnets", "--subnet-ids", *subnets)["Subnets"][0]["VpcId"]
        made["sg"] = aws("ec2", "create-security-group", "--group-name", f"{pid}-sg", "--description",
                         "CanaryTape probe: no inbound rules", "--vpc-id", vpc, "--tag-specifications",
                         json.dumps([{"ResourceType": "security-group", "Tags": [{"Key": k, "Value": v} for k, v in tags.items()]}]))["GroupId"]
        cases = [(1, 4), (3, 4), (1, 8), (1, 12), (3, 8), (3, 12)]
        for n, vcpus in cases:
            name = f"{pid}-cp{len(results)}"
            request = {"CapacityProviderName": name,
                       "VpcConfig": {"SubnetIds": subnets[:n], "SecurityGroupIds": [made["sg"]]},
                       "PermissionsConfig": {"CapacityProviderOperatorRoleArn": role},
                       "InstanceRequirements": {"Architectures": ["x86_64"], "AllowedInstanceTypes": ["g6.xlarge"]},
                       "CapacityProviderScalingConfig": {"ScalingMode": "Auto", "MaxVCpuCount": vcpus},
                       "Tags": tags}
            outcome = None
            for attempt in range(8):  # a new role takes a few seconds to become assumable
                try:
                    aws("lambda", "create-capacity-provider", "--cli-input-json", json.dumps(request))
                    made["providers"].append(name)
                    for _ in range(30):
                        state = aws("lambda", "get-capacity-provider", "--capacity-provider-name", name)["CapacityProvider"]["State"]
                        if state != "Pending":
                            break
                        time.sleep(5)
                    outcome = f"accepted ({state})"
                    break
                except RuntimeError as exc:
                    if "role" in str(exc).lower() and attempt < 7:
                        time.sleep(5)
                        continue
                    outcome = f"rejected: {exc}"
                    break
            results.append({"subnets": n, "max_vcpu": vcpus, "outcome": outcome})
            print(f"  {n} subnet(s), MaxVCpuCount {vcpus:>2}: {outcome[:160]}")
            if (n, vcpus) == (1, 4) and outcome.startswith("accepted"):
                break  # one g6.xlarge is possible; no need to learn more
    finally:
        for name in made["providers"]:
            for _ in range(36):
                try:
                    aws("lambda", "delete-capacity-provider", "--capacity-provider-name", name)
                    break
                except RuntimeError as exc:
                    if "ResourceNotFound" in str(exc):
                        break
                    time.sleep(5)
            for _ in range(36):
                try:
                    aws("lambda", "get-capacity-provider", "--capacity-provider-name", name)
                    time.sleep(5)
                except RuntimeError:
                    break
        steps = ([("ec2", "delete-security-group", "--group-id", made["sg"])] if made.get("sg") else []) + (
            [("iam", "detach-role-policy", "--role-name", made["role"], "--policy-arn", OPERATOR_POLICY),
             ("iam", "delete-role", "--role-name", made["role"])] if made.get("role") else [])
        for step in steps:  # each one attempted even if an earlier one failed; verification below catches leftovers
            try:
                aws(*step)
            except RuntimeError as exc:
                print(f"  cleanup step {step[1]} failed: {exc}")
        tag = f"Name=tag:canarytape:run-id,Values={pid}"
        left = {
            "providers": [p for p in aws("lambda", "list-capacity-providers")["CapacityProviders"] if pid in p["CapacityProviderArn"]],
            "instances": [i["InstanceId"] for r in aws("ec2", "describe-instances", "--filters", tag)["Reservations"] for i in r["Instances"]],
            "security_groups": aws("ec2", "describe-security-groups", "--filters", tag)["SecurityGroups"],
            "roles": [r["RoleName"] for r in aws("iam", "list-roles")["Roles"] if pid in r["RoleName"]],
        }
        clean = not any(left.values())
        (out_dir / "probe.json").write_text(json.dumps({"probe_id": pid, "region": args.region, "results": results,
                                                         "cleanup_verified": clean, "left": left}, indent=2))
        print(f"cleanup verified: {clean}  (saved {out_dir / 'probe.json'})")
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main())
