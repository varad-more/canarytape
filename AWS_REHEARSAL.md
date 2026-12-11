# AWS GPU rehearsal by hand

From the original kit README, corrected on 2026-12-11 with what the paid pilot runs found. Those places are marked "Observed". The corrected commands use the same API calls as the passing pilot (`ct-20261210-202216-f22c`), but this walkthrough has not been re-run by hand. `pilot.py` automates the same steps with cleanup, so prefer it for anything that costs money. Run `python rehearse.py` locally first.

## Prepare the AWS rehearsal

Use AWS CLI v2 with Lambda GPU support and a Docker buildx environment with space for the CUDA base image. Pick a commercial Region and subnets in zones offering g6.xlarge. For the dedicated example below, you need at least 12 available EC2 On-Demand G and VT vCPUs (see the provider step). The quota often starts at zero. Account permissions must cover the demo resources and passing its roles. Use the AWS guide to create an operator role, a function execution role with logging, and suitable subnet/security group connectivity. Use a dedicated provider in this walkthrough.

- [Lambda Managed Instances prerequisites and IAM](https://docs.aws.amazon.com/lambda/latest/dg/lambda-managed-instances-getting-started.html)
- [GPU launch walkthrough](https://docs.aws.amazon.com/lambda/latest/dg/lambda-managed-instances-gpu-getting-started.html)
- [Instance requirements and quotas](https://docs.aws.amazon.com/lambda/latest/dg/lambda-managed-instances-gpu.html)
- [AWS pricing](https://aws.amazon.com/lambda/pricing/)

Run the commands in one Bash session from this directory. Set your own AWS credentials/profile and the following variables first. AWS_REGION is the chosen Region. SUBNET_A and SUBNET_B are subnet IDs in the chosen VPC. SG is its security group ID. OPERATOR_ROLE and EXEC_ROLE are the full IAM role ARNs. Stop on any failed command and keep the names of resources already created for cleanup.

```bash
: "${AWS_REGION:?set AWS_REGION}" "${SUBNET_A:?}" "${SUBNET_B:?}" "${SG:?}"
: "${OPERATOR_ROLE:?}" "${EXEC_ROLE:?}"
export AWS_REGION
NAME="tone-check-$(date -u +%Y%m%d%H%M%S)"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGISTRY="$ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com"
IMAGE="$REGISTRY/$NAME:demo"
echo "Demo resource name: $NAME"
aws ec2 describe-instance-type-offerings --location-type availability-zone \
  --filters Name=instance-type,Values=g6.xlarge --query 'InstanceTypeOfferings[].Location'
aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA \
  --query Quota.Value
```

Build and push the single-platform image first. The unique repository name is also used for this demo's function and provider. The Dockerfile uses the AWS-published CuPy base image. Save the deployed image digest with your rehearsal results.

```bash
aws ecr create-repository --repository-name "$NAME"
aws ecr get-login-password | docker login --username AWS --password-stdin "$REGISTRY"
docker buildx build --platform linux/amd64 --provenance=false --sbom=false \
  --push -t "$IMAGE" .
aws ecr describe-images --repository-name "$NAME" --image-ids imageTag=demo \
  --query 'imageDetails[0].imageDigest' --output text
```

Create a provider limited to g6.xlarge. Observed 2026-12-10 in us-east-2: `MaxVCpuCount` 4 and 8 are rejected as "below the recommended minimum", and 12 is accepted. So the provider may launch up to three g6.xlarge; the function version is held to one execution environment after publishing. Capacity in at least one selected zone must be available.

```bash
aws lambda create-capacity-provider --capacity-provider-name "$NAME" \
  --vpc-config "SubnetIds=$SUBNET_A,$SUBNET_B,SecurityGroupIds=$SG" \
  --permissions-config "CapacityProviderOperatorRoleArn=$OPERATOR_ROLE" \
  --instance-requirements '{"Architectures":["x86_64"],"AllowedInstanceTypes":["g6.xlarge"]}' \
  --capacity-provider-scaling-config 'ScalingMode=Auto,MaxVCpuCount=12'
aws lambda get-capacity-provider --capacity-provider-name "$NAME" \
  --query 'CapacityProvider.[State,CapacityProviderArn]' --output table
```

Repeat the read until the provider is Active. If it reports Failed, inspect the provider details before proceeding. Create a 4 GiB host-memory function requesting a minimum of 3 GB accelerator memory. The selected instance supplies a whole L4. A small memory request alone does not reduce the instance price.

```bash
PROVIDER=$(aws lambda get-capacity-provider --capacity-provider-name "$NAME" \
  --query CapacityProvider.CapacityProviderArn --output text)
aws lambda create-function --function-name "$NAME" --package-type Image \
  --code "ImageUri=$IMAGE" --role "$EXEC_ROLE" --architectures x86_64 \
  --memory-size 4096 --timeout 300 --accelerator-config AcceleratorMemorySize=3 \
  --capacity-provider-config "LambdaManagedInstancesCapacityProviderConfig={CapacityProviderArn=$PROVIDER,ExecutionEnvironmentMemoryGiBPerVCpu=4,PerExecutionEnvironmentMaxConcurrency=1}"
aws lambda wait function-updated-v2 --function-name "$NAME"   # $LATEST stays ActiveNonInvocable until published
VERSION=$(aws lambda publish-version --function-name "$NAME" --query Version --output text)   # a numbered version, "1"
aws lambda get-function-configuration --function-name "$NAME" --qualifier "$VERSION" \
  --query '[State,LastUpdateStatus,StateReason]' --output table
aws lambda put-function-scaling-config --function-name "$NAME" --qualifier "$VERSION" \
  --function-scaling-config MinExecutionEnvironments=1,MaxExecutionEnvironments=1
```

Wait for the published version to become Active, then hold it to one execution environment with the last command. Publishing provisions billable capacity: in the pilot one g6.xlarge launched about 35 seconds after publishing, and the version was Active about 3.5 minutes after the provider was created. If the waiter times out, inspect state and reason. GPU capacity, quota, IAM, container image access, and networking are the first checks.

## Five-minute live demo

1. Play clean.wav and glitch.wav. Ask the audience where the pitch changes.
2. Invoke each event on the already active, published version. Check that each invocation's CLI metadata omits FunctionError. A 200 status alone can accompany a handler error.
3. Show the flags, device and distinct request ID for each result. Play shifted.wav, then reveal its result. The original event carries no expected answer.
4. Show the function's Monitor tab and the GPU metrics if enough activity has accumulated. A short transform can fall below the dashboard's sampling resolution. The returned CUDA device and completed GPU array calculation give immediate evidence.
5. Save the real output before tearing down. For a warm latency comparison, take a separate set of repeated calls, disclose batch size, and measure both end-to-end latency and backend time using synchronized operations. `pilot.py plan ... --study` does this as the batch study: batches of 1, 32 and 256 clips in one run bucket, read by both functions from the same S3 object, one warm-up and at least five alternating warm pairs per size, S3 read time reported apart from detector time, and the bucket deleted at teardown.

```bash
for sample in clean glitch shifted; do
  aws lambda invoke --function-name "$NAME" --qualifier "$VERSION" \
    --payload "fileb://fixtures/$sample.json" "$sample-result.json"
  cat "$sample-result.json"
done
```

## Cleanup and idle cost

In this one-off run, delete the demo function as soon as the last response is saved. Then delete the dedicated provider after Lambda releases its association. The provider name and function name must match the unique name printed at setup. Only remove resources created for this demonstration.

```bash
aws lambda delete-function --function-name "$NAME"
aws lambda delete-capacity-provider --capacity-provider-name "$NAME"
aws ecr delete-repository --repository-name "$NAME" --force
aws ec2 describe-instances --include-managed-resources --filters Name=instance-type,Values=g6.xlarge \
  --query 'Reservations[].Instances[].[InstanceId,State.Name]' --output text
aws logs delete-log-group --log-group-name "/aws/lambda/$NAME"
aws logs delete-log-group --log-group-name "/aws/lambda/capacity-provider/$NAME"
```

If provider deletion reports a resource conflict, wait for function deletion to finish and retry (three retries over 30 seconds in the pilot). In EC2, verify the provider's instances terminate. Observed: Lambda-launched instances are hidden from `describe-instances` unless `--include-managed-resources` is passed, and the instance stayed in `shutting-down` for about six minutes. Observed: AWS also creates the log group `/aws/lambda/capacity-provider/<provider name>`, so delete both log groups after saving any logs you want. Remove any dedicated networking or IAM resources created for the lab. If you keep the published function, configure scaling on that version with minimum 0 and a positive maximum. A live presentation is easier when its version is already warm. For billing details see [Lambda Managed Instances scaling](https://docs.aws.amazon.com/lambda/latest/dg/lambda-managed-instances-scaling.html).

The local rehearsal used NumPy on a CPU. The pilot's AWS results are in `runs/ct-20261210-202216-f22c/summary.json`. Cloud latency, observed GPU model, capacity wait, and final cost depend on your AWS run.
