# CanaryTape AWS preflight: 2026-12-10 (read-only, nothing launched)

Region: us-east-2 (Ohio). Account and network IDs are redacted for git (2026-12-11); the local run manifests in `runs/` keep them. Profile: `default` (static IAM-user keys in `~/.aws/credentials`; config region us-east-1, so every command binds `--region us-east-2`). Account: **[account redacted], confirmed personal by the owner 2026-12-09**. Authenticated checks run 2026-12-09.

## Prerequisites

| # | Prerequisite | Status | Evidence / blocker |
|---|---|---|---|
| 1 | AWS CLI v2 | Verified | aws-cli/2.43.2, Darwin arm64 |
| 2 | Credential chain | Verified | Only profile `default`. No `AWS_*` env vars, no SSO/login cache. |
| 3 | STS identity = personal account | Verified | Account [account redacted], IAM user (not root), management account of a 2-account AWS Organization; owner confirmed it is personal |
| 4 | G and VT On-Demand quota (L-DB2E81BA) ≥ 4 vCPUs | Verified | 24 vCPUs |
| 5 | ≥ 4 *unused* G/VT vCPUs | Verified | 0 instances of any type running in us-east-2 → 24 unused |
| 6 | g6.xlarge offering zone IDs | Verified | use2-az1, use2-az2, use2-az3 (an offering is not live stock) |
| 7 | Eligible subnets | Verified | Default VPC `vpc-REDACTED`, one subnet per zone ID: `subnet-REDACTED` (az1), `subnet-REDACTED` (az2), `subnet-REDACTED` (az3); 4,091 free IPs each, public IP on launch |
| 8 | Network path for CloudWatch Logs | **Partly verified** | Main route table 0.0.0.0/0 → `igw-REDACTED`. No NAT, no VPC endpoints. Works only if LMI instances get a public IPv4 (not documented; $0.005/h each if so). |
| 9 | ECR pull path for LMI instances | **Unknown** | Docs don't say whether pulls use customer subnets. Same-Region ECR transfer is $0. |
| 10 | Security group | Resolved | Default `sg-REDACTED` allows TCP 22 from 0.0.0.0/0, so it is not used. `pilot.py` creates a run-owned group with no inbound rules and deletes it after the instance is gone. |
| 11 | Execution / operator roles | Verified absent | `pilot.py` creates run-scoped roles and deletes them at teardown |
| 12 | `iam:PassRole`, `lambda:PassCapacityProvider`, `iam:CreateServiceLinkedRole` | Verified | Caller has `AdministratorAccess` (broader than `caller_minimum_for_review`). LMI service-linked role not present yet; first provider creates it, and it stays. |
| 13 | ECR create/push | Verified | `AdministratorAccess`; no repositories exist |
| 14 | Name collisions | Verified none | us-east-2: 0 Lambda functions, 0 capacity providers, 0 schedules, 0 ECR repos |
| 15 | S3 access path | Verified: not needed | Pilot events are inline. The 256-clip batch event is 5.49 MB, under the 6 MB sync limit. |
| 16 | linux/amd64 builder | Verified | colima 0.10.3 + docker 29.10.1 + buildx 0.39.1 (QEMU); `pilot.py build` PASS for both images |
| 17 | Disk for CUDA image | Verified | 404 GiB free |
| 18 | Detector artifacts | Verified (CPU only) | `rehearse.py` PASS on NumPy/CPU. CuPy path not exercised. |
| 19 | Ohio price files refreshed | Verified | `prices/`, fetched 2026-12-10T00:34:18Z |

Builder options (Colima chosen and installed 2026-12-09):
- **Local, $0:** Docker Desktop (free for personal use), OrbStack or Colima. The Dockerfile only `COPY`s two files onto the amd64 base, so a cross-platform build on Apple silicon needs no emulation.
- **Remote:** CodeBuild general1.small at $0.005/min (100 free min/month). A ~15 min build is ≈ $0.075.

## Rates (us-east-2, list price, no credits, no free tier)

| Rate | USD | Source |
|---|---|---|
| EC2 g6.xlarge Linux On-Demand | 0.8048 / h | EC2 file, published 2026-12-08T22:57:38Z |
| LMI g6.xlarge management (`USE2-Lambda-Managed-Instances-g6.xlarge-Management-Hours`) | 0.078468 / h (= 9.75 % of EC2) | Lambda file v20261125205755, effective 2026-11-01 |
| Lambda CPU x86 duration (tier 1) | 0.0000166667 / GB-s | Lambda file |
| Lambda requests / LMI requests | 0.20 / 1M | Lambda file |
| ECR private storage | 0.10 / GB-month | assumed list price (not on fetched page) |
| CloudWatch Logs ingest / store | 0.50 / GB, 0.03 / GB-month | pricing page (N. Virginia figure) |
| Public IPv4 | 0.005 / h | VPC pricing |
| NAT gateway (Ohio) | 0.045 / h + 0.045 / GB | VPC pricing |
| EBS gp3 (only if billed) | 0.08 / GB-month | assumed list price |

## Cost model

| Line | 15 GPU-min | 30 GPU-min | 60 GPU-min | Assumption |
|---|---|---|---|---|
| EC2 g6.xlarge | 0.2012 | 0.4024 | 0.8048 | Total billed instance minutes incl. provisioning, idle and termination |
| LMI management fee | 0.0196 | 0.0392 | 0.0785 | 9.75 % of EC2 |
| CPU Lambda, 6 calls × 2 GiB | 0.0020 | 0.0020 | 0.0020 | ≤ 10 s billed per call incl. init (1 s/call = $0.0002) |
| 12 sync requests | 0.0000024 | 0.0000024 | 0.0000024 | 6 CPU + 6 GPU |
| ECR storage, 2.13 GB | 0.0071 | 0.0071 | 0.0071 | 1.88 GB GPU + ~0.25 GB CPU image, kept 1 day (7 d $0.050, 30 d $0.213) |
| CloudWatch Logs | 0.0005 | 0.0005 | 0.0005 | ≤ 1 MB ingested |
| S3 | 0 | 0 | 0 | Not used (inline payloads) |
| EBS | 0 | 0 | 0 | Docs: NVMe "included at no additional charge". If a 100 GB gp3 root were billed: +0.003 / 0.006 / 0.011 |
| Public IPv4 | 0.0013 | 0.0025 | 0.0050 | Account's only egress is IGW + auto-assigned public IP, so assume one IP on the GPU instance |
| NAT gateway | 0 | 0 | 0 | Not created. If a new NAT were needed: +0.011 / 0.023 / 0.045 + 0.085 per 1.88 GB image pull |
| Build | 0 | 0 | 0 | Local builder. CodeBuild alternative ≈ 0.075 |
| Watchdog (EventBridge Scheduler, 2 one-time schedules) | 0.000002 | 0.000002 | 0.000002 | $1.00 per million invocations at list price; 14M/month free. IAM role is free. |
| **Baseline total** | **0.2317** | **0.4537** | **0.8979** | Credits excluded. `pilot.py plan` also adds EBS-if-billed: 30 min ≤ $0.4592 |
| Worst listed add-ons | +0.17 | +0.19 | +0.22 | EBS + IPv4 + new NAT + 1 pull + CodeBuild |

Caveats: billing granularity and minimum for LMI instances aren't stated in the docs. Publishing a GPU version launches an instance (the GPU default minimum is 1 execution environment). Charges run until termination, which "typically takes a few minutes". Quota and offerings say nothing about live g6.xlarge stock.

## Run once credentials exist (read-only; stop on mismatch)

```sh
P=canarytape-personal R=us-east-2 EXPECTED_ACCOUNT=<owner-confirmed 12 digits>
ACCT=$(aws sts get-caller-identity --profile "$P" --region "$R" --query Account --output text) \
  && [ "$ACCT" = "$EXPECTED_ACCOUNT" ] && echo "account match" || echo "STOP: account mismatch"
python3 ~/Documents/Codex/2026-12-07/re/outputs/canarytape-preflight.py --profile "$P" --region "$R"
aws ec2 describe-instances --profile "$P" --region "$R" --include-managed-resources --filters Name=instance-state-name,Values=pending,running \
  --query 'Reservations[].Instances[?starts_with(InstanceType,`g`)||starts_with(InstanceType,`vt`)].[InstanceType,CpuOptions.CoreCount,CpuOptions.ThreadsPerCore]' --output text
aws ec2 describe-subnets --profile "$P" --region "$R" --query 'Subnets[].[VpcId,SubnetId,AvailabilityZoneId,MapPublicIpOnLaunch,AvailableIpAddressCount]' --output table
aws ec2 describe-route-tables --profile "$P" --region "$R" --query 'RouteTables[].[VpcId,Associations[0].SubnetId,Routes[?DestinationCidrBlock==`0.0.0.0/0`].[GatewayId,NatGatewayId]]' --output json
aws ec2 describe-vpc-endpoints --profile "$P" --region "$R" --query 'VpcEndpoints[].[VpcId,ServiceName,VpcEndpointType]' --output table
aws iam list-roles --profile "$P" --query 'Roles[].RoleName' --output text
aws ecr describe-repositories --profile "$P" --region "$R" --query 'repositories[].repositoryName' --output text
```

## Update 2026-12-10: capacity provider floor

Run ct-20261210-044201-9f4b failed at CreateCapacityProvider: `MaxVCpuCount` 4 is "below the recommended minimum". A $0 probe (provider only, no function) found that 8 is rejected and 12 is accepted, with 1 or 3 subnets. That makes 3 × g6.xlarge the smallest cap AWS allows. The pilot now uses 12 and holds the GPU version to one execution environment (`put-function-scaling-config` Min=Max=1). Upper bound for 30 min: **$1.3584** (3 instances). Expected cost if only one instance runs: about $0.46.

## Update 2026-12-11: what the passing pilot settled

Run ct-20261210-202216-f22c (2026-12-10) answers the open rows above.

- **Row 8, network path for logs:** works. The GPU function's 13 log events reached CloudWatch from the default-VPC subnets with no NAT gateway or VPC endpoint. Whether the instance had a public IPv4 address was not observed.
- **Row 9, ECR pull path:** works with the run-owned security group (no inbound rules, default egress). The path itself was not identified.
- **Row 18, detector artifacts:** the CuPy path ran on an NVIDIA L4 (CuPy 14.0.1) for one clip, and 6 of 6 CPU/GPU pairs were identical. Batches of 32 and 256 have not run on a GPU.
- **Observed cost:** one g6.xlarge ran for 235 seconds (CloudTrail), about $0.06 at list price against the $1.3584 upper bound. It then spent about 6 minutes shutting down. The Lambda scaling page says instance charges continue until termination completes, which would make it about $0.16 (639 seconds). These are estimates; the bill has not been reconciled.
- **Hidden instances:** Lambda-launched instances do not appear in `describe-instances`, `describe-volumes` or `describe-network-interfaces` unless `--include-managed-resources` is passed. The read-only command above now passes it.
