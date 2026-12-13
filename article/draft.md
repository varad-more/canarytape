# Can you hear the glitch? One detector on a CPU Lambda and a GPU Lambda

*Draft for review. Serverless 4x4 submission by Varad More.*

**Clip A** <audio controls preload="none" src="clip-a.wav"></audio> ([file](clip-a.wav))

**Clip B** <audio controls preload="none" src="clip-b.wav"></audio> ([file](clip-b.wav))

One of these one-second clips has a glitch in it. Can you hear which one, and when it happens?

Both clips are a steady 1 kHz tone, so turn the volume down before you press play.

The answer is Clip B. For a tenth of a second, starting 600 ms in, the tone jumps from 1,000 Hz to 3,000 Hz and then goes back.

I put the same question to two AWS Lambda functions, one on a CPU and one on a GPU. Each got Clip B six times, and each answered `600–700 ms, 3,000 Hz, off pitch` every time. Then I sent both the same batches of 1, 32 and 256 synthetic clips from S3, and all 1,740 clips each function checked matched the expected answers. The GPU analysed batches of 32 or more clips faster, but at no batch size I tested was it the cheaper choice. This post covers how the two functions are built, started and billed, and what the numbers show.

Every result below carries one of three labels. **Measured** means it comes from the runs' saved records or the AWS bill. **Modeled** means I calculated it from measurements and list prices. **Unverified** means it has not been shown yet.

## The detector

[`detector.py`](../detector.py) cuts 8 kHz mono 16-bit audio into 100 ms windows. It flags a window that is quiet (RMS below 100) or off pitch (the strongest frequency is more than 20 Hz away from 1,000 Hz). The CPU function runs it with NumPy. The GPU function runs the same file with CuPy: one FFT over an array of clips × windows × 800 samples. The clips are synthetic and come from [`fixtures.py`](../fixtures.py), so no recorded audio is involved.

## Two ways to run the same code on Lambda

| | CPU Event Function | GPU Event Function on Lambda Managed Instances |
|---|---|---|
| Where the code runs | On Lambda's own fleet | On EC2 GPU instances that Lambda launches in my account and my subnets |
| What I create | A function from a container image | A capacity provider (allowed instance types, a vCPU cap, subnets, a security group), then a container-image function with an accelerator memory size, then a published version |
| When capacity starts | At the first invocation | When the version is published. Lambda launches an instance, pulls the image and starts an execution environment before any request arrives. The default minimum is 1 environment for GPU functions and 3 for other functions on Managed Instances |
| Handler | [`cpu_handler.py`](../cpu_handler.py) imports NumPy | [`handler.py`](../handler.py) imports CuPy and waits for the GPU to finish before it stops its timer |
| What I pay for | Requests, plus memory × duration for each millisecond a request runs. Nothing while idle | Requests, plus the EC2 instance price and a 9.75% management fee for as long as the instance runs. No duration charge per request |
| Scaling to zero | Automatic | Opt-in, by setting the minimum to 0. With a minimum of 1, as in these runs, an instance stays up until the version is deactivated or deleted. The scaling page says instance charges "continue until termination completes, which typically takes a few minutes"; my bill below shows only the running time |

The right-hand column is from the AWS documentation on [GPU functions](https://docs.aws.amazon.com/lambda/latest/dg/lambda-managed-instances-gpu.html), [setup and publishing](https://docs.aws.amazon.com/lambda/latest/dg/lambda-managed-instances-gpu-getting-started.html), [GPU base images](https://docs.aws.amazon.com/lambda/latest/dg/lambda-managed-instances-gpu-base-images.html), [scaling](https://docs.aws.amazon.com/lambda/latest/dg/lambda-managed-instances-scaling.html) and [Lambda pricing](https://aws.amazon.com/lambda/pricing/), as they read on 2026-12-11. I did not test scaling to zero.

Here is what billing for instance lifetime looked like in the pilot. All of it is **measured**. Times are UTC on 2026-12-10.

| Time | What happened |
|---|---|
| 22:52:21 | I start creating the GPU side |
| 22:53:44 | Lambda launches one g6.xlarge |
| 22:55:52 | The GPU version is active, 211 seconds after I started |
| 22:55:58 to 22:56:07 | Six GPU invocations. Their handler time adds up to 2,192 ms, and 2,188 ms of that is the first call |
| 22:57:39 | Lambda terminates the instance, 235 seconds after launch |
| 23:03:35 | The instance is still shutting down |
| 23:04:23 | Teardown is complete, 639 seconds after launch |

About two seconds of work kept a GPU instance running for 235 seconds, and the bill for that day shows 229 seconds of g6.xlarge time. The CPU function handled the same six calls and was billed for 2,936 ms in total. The cold first call accounts for 2,921 ms of that, including 2,591 ms of start-up, and each of the other five was billed 3 ms. With one clip sent inline, the five warm calls took 0.502 (0.485–0.543) ms in the CPU handler and 0.930 (0.847–1.169) ms in the GPU handler, and Lambda reported 2.33 ms and 4.71 ms (medians and ranges, **measured**).

The batch study repeated the pattern on 2026-12-11. Lambda launched the instance at 21:42:29, the 48 calls took under a minute, I deleted the GPU function right after the last one, and Lambda began terminating the instance at 21:46:07, 218 seconds after launch.

Three things I only learned by running it:

- The capacity provider rejected a vCPU cap of 4 and of 8, and accepted 12. That cap allows three g6.xlarge instances, so I pinned the version to exactly one execution environment.
- Instances that Lambda launches are hidden from a normal `aws ec2 describe-instances`. A cleanup check needs `--include-managed-resources`, or it reports nothing left while the instance is still running.
- The first GPU call spends about two seconds in the handler: 2,188 ms in the pilot and 2,180 ms in the batch study, although the execution environment had started well before. I have not found the cause, so it is **unverified**.

## Results

The batch study ran on 2026-12-11 (run `ct-20261211-213643-f0e7`). For each batch size, both functions read the same S3 object, which holds the first 1, 32 or 256 clips of a seeded 256-clip corpus. Each size got one warm-up call per backend, then five pairs of calls, alternating which backend went first. Every clip in every response was compared with its expected answer in [`batch_manifest.json`](../fixtures/batch_manifest.json), and all of them matched on both backends.

| Batch size | Warm samples per backend | CPU handler ms, median (range) | GPU handler ms, median (range) | Parity failures | CPU $ per 1,000 clips | GPU $ per 1,000 clips |
|---|---|---|---|---|---|---|
| 1 | 5, measured | 28.1 (23.8–30.8), measured | 25.4 (23.3–31.8), measured | 0 of 6 pairs (6 clips), measured | $0.0012, modeled | $0.0072, modeled |
| 32 | 5, measured | 41.8 (32.2–45.0), measured | 31.0 (23.7–38.3), measured | 0 of 6 pairs (192 clips), measured | $0.000052, modeled | $0.00026, modeled |
| 256 | 5, measured | 169.7 (152.6–172.8), measured | 78.9 (78.6–83.7), measured | 0 of 6 pairs (1,536 clips), measured | $0.000023, modeled | $0.000081, modeled |

- **Timing boundary.** Handler time is a timer inside the function. It covers reading the S3 object and checking its hash, then decoding the clips and running the detector. On the GPU it also covers the copy to the device and a device synchronize, so queued GPU work has finished before the timer stops. It leaves out Lambda's own overhead, the network to the caller and start-up.
- **Samples.** Five warm pairs per size. A pair counts as warm only if neither call failed or was throttled and both reused the execution environment that served the warm-up. No call failed, was throttled or was retried.
- **Parity failure.** A pair counts as a failure if the two functions return different findings for the same object. The six pairs per size include the warm-up pair.
- **Dollars.** What 1,000 clips would cost if one execution environment handled calls of that size back to back, with no idle time. The CPU figure uses the billed duration at 2 GB; the GPU figure uses Lambda's reported duration at the instance's price. I did not run that load. What the actual runs cost is in the Cost section.

Where the time goes, in warm milliseconds, median (range) of five (**measured**):

| Batch size | End to end, CPU | End to end, GPU | S3 read, CPU | S3 read, GPU | Detector, CPU | Detector, GPU |
|---|---|---|---|---|---|---|
| 1 | 776.0 (763.9–1181.9) | 783.2 (641.0–2071.6) | 27.6 (23.3–30.4) | 24.5 (22.5–30.8) | 0.47 (0.46–0.50) | 0.95 (0.80–0.97) |
| 32 | 603.2 (582.2–630.2) | 587.9 (563.9–592.4) | 32.5 (22.8–35.0) | 28.9 (21.5–35.9) | 9.35 (9.29–10.7) | 2.21 (2.14–2.43) |
| 256 | 883.9 (878.4–969.9) | 845.5 (801.5–878.3) | 85.3 (84.5–89.6) | 67.1 (66.6–71.8) | 84.4 (68.1–86.8) | 11.9 (11.8–12.0) |

End to end is the AWS CLI `invoke` round trip from my laptop, so it includes the CLI starting up, the network and Lambda's overhead. Detector time is everything in the handler after the S3 read.

What the numbers support:

- **Latency.** I set the rule before the run: a clear advantage means every GPU sample beats every CPU sample. The GPU detector was clearly faster from 32 clips, and the whole handler, S3 read included, from 256 clips. At 256 clips the detector was 7.1 times faster on the GPU and the handler 2.2 times faster. Most of the GPU handler's time was the S3 read, 67.1 of 78.9 ms. With one clip per call the CPU detector was faster.
- **End to end**, the 256-clip ranges are separated by 0.1 ms. That passes the rule, but with five samples and the AWS CLI's start-up in every call it is too thin to rely on, so I count no clear end-to-end advantage at any tested size.
- **Cost.** At no tested batch size was the GPU cheaper. Even always busy, it cost 3.5 times as much per clip as the CPU at 256 clips. For the actual runs the gap is far larger, because the instance is paid for while it starts and waits.
- **Not covered:** batches larger than 256, more than one request at a time per environment, other GPU instance types, and a GPU function that reads S3 faster.

## Cost

| Dollars per 1,000 clips | CPU | GPU |
|---|---|---|
| Pilot, one-off, 6 clips sent inline | $0.0165, modeled | $9.36, measured (bill) |
| Batch study, one-off, 1,740 clips checked per backend | $0.000056, modeled | $0.030, measured (bill) |
| Always busy, 256 clips per call | $0.000023, modeled | $0.000081, modeled |

- **Pilot, one-off.** I read the bill for 2026-12-10 with one Cost Explorer request (daily granularity, credits excluded). It shows 229 seconds of g6.xlarge and the same time of management fee, $0.0562 with the six requests. Before reading it I had modeled $0.0577 if the instance was charged until Lambda began terminating it, or $0.1568 if it was charged until it was gone, because the [EC2 lifecycle page](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-lifecycle.html) and the Lambda scaling page read differently. The bill matches running time only. For the CPU, 2,936 ms at 2 GB plus six requests is about $0.0001 at list price. The bill shows exactly those GB-seconds, charged $0 under the free tier, which I leave out.
- **Batch study, one-off.** The whole run's compute charges divided by the clips each backend checked, with failed calls counted (there were none). The GPU figure is from the bill for 2026-12-11, read the same way: 212 seconds of g6.xlarge and of management fee, $0.0520 with the 24 requests. CloudTrail shows 218 seconds from launch until Lambda began terminating the instance, so again only running time was billed, and the bill's CPU usage again equals the run's billed time exactly.
- **Always busy.** Explained under the Results table.
- **Prices.** List prices for us-east-2 from the AWS price files for [EC2](<https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ec2-ondemand-without-sec-sel/US%20East%20(Ohio)/Linux/index.json>) and [Lambda](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AWSLambda/current/us-east-2/index.json), fetched 2026-12-10 00:34 UTC. g6.xlarge is $0.8048 per hour. The Managed Instances management fee for g6.xlarge is $0.078468 per hour. Lambda duration is $0.0000166667 per GB-second. Requests are $0.20 per million on both. Credits and the free tier are excluded.
- **Ancillary costs left out of the per-clip figures.** They come to under one cent per run. Each day's bill shows about 0.17 hours of public IPv4 address (under $0.001) and a little EBS ($0.0002) in us-east-2, consistent with the instance having an address and a root volume. The rest are [ECR storage](https://aws.amazon.com/ecr/pricing/) for the two images (about 2.1 GB at $0.10 per GB-month, deleted the same day), CloudWatch Logs (under 1 MB), two EventBridge Scheduler invocations for the safety timer, and, for the batch study, three S3 objects (about 6 MB for under an hour) and their reads. Image pulls from ECR in the same Region are free. The runs used no NAT gateway and no VPC endpoint.

## Conditions

| | |
|---|---|
| Region | us-east-2 (Ohio) |
| Runs | Pilot `ct-20261210-202216-f22c`, 2026-12-10 22:47 to 23:04 UTC ([manifest](evidence/ct-20261210-202216-f22c/manifest.json)). Batch study `ct-20261211-213643-f0e7`, 2026-12-11 21:37 to 21:55 UTC ([manifest](evidence/ct-20261211-213643-f0e7/manifest.json)) |
| Input | Pilot: Clip B sent inline as base64, the same event bytes on all 12 calls. Batch study: three objects in a run-owned S3 bucket in us-east-2, holding the first 1, 32 and 256 clips of the seeded corpus. Both backends sent the same event file for each size |
| CPU function | 2,048 MB, x86_64, Python 3.12.16, NumPy 2.2.6, labelled NumPy/CPU. Lambda allots CPU in proportion to memory |
| GPU function | g6.xlarge with an NVIDIA L4 (as reported by the handler), 4,096 MB function memory, 3 GB accelerator memory, Python 3.13.18, NumPy 2.4.2, CuPy 14.0.1, labelled CuPy/CUDA |
| Images | Both pinned by digest. The GPU image is AWS's CuPy base image plus three source files, so its Python and NumPy versions differ from the CPU image. The batch study's images add the S3 timing; the detector file is unchanged |
| Calls | One request at a time from one laptop, through the AWS CLI. The GPU default is 4 per environment; I used 1. Pilot: six pairs, alternating which backend went first. Batch study: per size one warm-up per backend, then five pairs, alternating. Both functions at published version 1 |
| Cleanup | All run resources deleted in both runs, checked afterwards with read-only sweeps ([pilot](evidence/ct-20261210-202216-f22c/post-run-verification.txt), [batch study](evidence/ct-20261211-213643-f0e7/post-run-verification.txt)) |

## Reproduce it

```sh
# Local detector check on CPU. No AWS account needed.
uv venv -p 3.12 .venv && uv pip install -p .venv -r requirements.txt
.venv/bin/python rehearse.py

# Recompute every table and number above from the saved runs, and re-check every clip against the ground truth.
# Fails if this post disagrees.
python3 article/table.py
```

| Result | Label | Evidence | Command |
|---|---|---|---|
| Clean clip has no flags. Glitch clip has one flag, 600–700 ms at 3,000 Hz | measured, local CPU | [`fixtures/`](../fixtures) | `.venv/bin/python rehearse.py` |
| Pilot: both functions got the same bytes and agreed in 6 of 6 pairs, on an NVIDIA L4 for the GPU | measured | [`results.jsonl`](evidence/ct-20261210-202216-f22c/results.jsonl), [`pilot_event.json`](evidence/ct-20261210-202216-f22c/pilot_event.json) | `python3 article/table.py` |
| Pilot timeline, 235 and 639 seconds | measured | [`cloudtrail-instance.json`](evidence/ct-20261210-202216-f22c/cloudtrail-instance.json), [`summary.json`](evidence/ct-20261210-202216-f22c/summary.json) | `python3 article/table.py` |
| Pilot GPU cost from the bill, 229 seconds and $0.0562 | measured | [`bill-2026-12-10.json`](evidence/ct-20261210-202216-f22c/bill-2026-12-10.json) | `python3 article/table.py` |
| Batch study: S3 objects are the seeded corpus, and every returned clip matches the ground truth on both backends | measured | [`manifest.json`](evidence/ct-20261211-213643-f0e7/manifest.json), [`responses/`](evidence/ct-20261211-213643-f0e7/responses), [`batch_manifest.json`](../fixtures/batch_manifest.json) | `python3 article/table.py` |
| Batch study timings, both tables | measured | [`results.jsonl`](evidence/ct-20261211-213643-f0e7/results.jsonl), [`logs/`](evidence/ct-20261211-213643-f0e7/logs) | `python3 article/table.py` |
| Batch study instance time, 218 seconds, and GPU cost from the bill, 212 seconds and $0.0520 | measured | [`cloudtrail-instance.json`](evidence/ct-20261211-213643-f0e7/cloudtrail-instance.json), [`bill-2026-12-11.json`](evidence/ct-20261211-213643-f0e7/bill-2026-12-11.json) | `python3 article/table.py` |
| Dollars per 1,000 clips, except the two one-off GPU figures | modeled | The records above and the list prices in [`table.py`](table.py) | `python3 article/table.py` |
| No run resources left in the account | measured | [pilot](evidence/ct-20261210-202216-f22c/post-run-verification.txt), [batch study](evidence/ct-20261211-213643-f0e7/post-run-verification.txt) | None. It needs access to my account |
| Cause of the slow first GPU call, batches above 256, more than one request per environment | unverified | None yet | Pending |

To run your own, start with the [README](../README.md). `.venv/bin/python pilot_check.py` rehearses the whole deployment against a local stand-in for AWS, with no account and no cost. `pilot.py plan --study`, `build` and `run --execute` do a paid run like the batch study and always tear it down. I approved an upper bound of $1.37 for its 30-minute window.

---

## Review notes (delete before publishing)

1. **End-to-end timing is dominated by the AWS CLI** (about 0.6 s per call). A client that keeps one connection open would show the handler differences more directly. More repetitions at 256 clips would settle the 0.1 ms margin; that needs a new paid run.
2. **Links are relative to this folder.** The code is in the public GitHub repo varad-more/canarytape, under the MIT license. `runs/` is not in it (it holds the account ID), and the account and network IDs in `PREFLIGHT.md` and `tasks/` were redacted before the first commit. Before posting this anywhere else, point the links at a commit on GitHub so they keep working. `article/evidence/` is the redacted copy, made with `python3 article/share.py RUN`.
3. **Audio players are HTML `<audio>` tags.** Whether they play depends on where this is published. GitHub removes them and leaves only the file links. `docs/index.html` is a single self-contained page with the clips embedded, for hosts that take HTML.
4. **AWS statements were re-read on 2026-12-11.** GPU functions on Managed Instances are new and the pages may change.
