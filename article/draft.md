# Can you hear the glitch? One detector on a CPU Lambda and a GPU Lambda

*Draft for review. Serverless 4x4 submission by Varad More. Not published anywhere.*

**Clip A** <audio controls preload="none" src="clip-a.wav"></audio> ([file](clip-a.wav))

**Clip B** <audio controls preload="none" src="clip-b.wav"></audio> ([file](clip-b.wav))

One of these one-second clips has a glitch in it. Can you hear which one, and when it happens?

Both clips are a steady 1 kHz tone, so turn the volume down before you press play.

The answer is Clip B. For a tenth of a second, starting 600 ms in, the tone jumps from 1,000 Hz to 3,000 Hz and then goes back.

I put the same question to two AWS Lambda functions, one on a CPU and one on a GPU. Each got Clip B six times, and each answered `600–700 ms, 3,000 Hz, off pitch` every time. The answers match. What differs is how the two functions are built, started and billed, and that is what this post covers. I do not yet have the data to say which one is cheaper for large batches, so that conclusion is marked pending.

Every result below carries one of three labels. **Measured** means it comes from the run's saved records. **Modeled** means I calculated it from measurements and list prices. **Unverified** means it has not been shown yet.

## The detector

[`detector.py`](../detector.py) cuts 8 kHz mono 16-bit audio into 100 ms windows. It flags a window that is quiet (RMS below 100) or off pitch (the strongest frequency is more than 20 Hz away from 1,000 Hz). The CPU function runs it with NumPy. The GPU function runs the same file with CuPy: one FFT over an array of clips × windows × 800 samples. The clips are synthetic and come from [`fixtures.py`](../fixtures.py), so no recorded audio is involved.

## Two ways to run the same code on Lambda

| | CPU Event Function | GPU Event Function on Lambda Managed Instances |
|---|---|---|
| Where the code runs | On Lambda's own fleet | On EC2 GPU instances that Lambda launches in my account and my subnets |
| What I create | A function from a container image | A capacity provider (allowed instance types, a vCPU cap, subnets, a security group), then a container-image function with an accelerator memory size, then a published version |
| When capacity starts | At the first invocation | When the version is published. Lambda launches an instance, pulls the image and starts an execution environment before any request arrives. The default minimum is 1 environment for GPU functions and 3 for other functions on Managed Instances |
| Handler | [`cpu_handler.py`](../cpu_handler.py) imports NumPy | [`handler.py`](../handler.py) imports CuPy and waits for the GPU to finish before it stops its timer |
| What I pay for | Requests, plus memory × duration for each millisecond a request runs. Nothing while idle | Requests, plus the EC2 instance price and a 9.75% management fee for as long as the instance exists. No duration charge per request |
| Scaling to zero | Automatic | Opt-in, by setting the minimum to 0. With a minimum of 1, as in this run, an instance stays up until the version is deactivated or deleted. Instance charges "continue until termination completes, which typically takes a few minutes" |

The right-hand column is from the AWS documentation on [GPU functions](https://docs.aws.amazon.com/lambda/latest/dg/lambda-managed-instances-gpu.html), [setup and publishing](https://docs.aws.amazon.com/lambda/latest/dg/lambda-managed-instances-gpu-getting-started.html), [GPU base images](https://docs.aws.amazon.com/lambda/latest/dg/lambda-managed-instances-gpu-base-images.html), [scaling](https://docs.aws.amazon.com/lambda/latest/dg/lambda-managed-instances-scaling.html) and [Lambda pricing](https://aws.amazon.com/lambda/pricing/), as they read on 2026-12-11. I did not test scaling to zero.

Here is what billing for instance lifetime looked like in my run. All of it is **measured**. Times are UTC on 2026-12-10.

| Time | What happened |
|---|---|
| 22:52:21 | I start creating the GPU side |
| 22:53:44 | Lambda launches one g6.xlarge |
| 22:55:52 | The GPU version is active, 211 seconds after I started |
| 22:55:58 to 22:56:07 | Six GPU invocations. Their handler time adds up to 2,192 ms, and 2,188 ms of that is the first call |
| 22:57:39 | Lambda terminates the instance, 235 seconds after launch |
| 23:03:35 | The instance is still shutting down |
| 23:04:23 | Teardown is complete, 639 seconds after launch |

About two seconds of work kept a GPU instance alive for at least 235 seconds. The CPU function handled the same six calls and was billed for 2,936 ms in total. The cold first call accounts for 2,921 ms of that, including 2,591 ms of start-up, and each of the other five was billed 3 ms.

Three things I only learned by running it (observed on 2026-12-10, not taken from the docs):

- The capacity provider rejected a vCPU cap of 4 and of 8, and accepted 12. That cap allows three g6.xlarge instances, so I pinned the version to exactly one execution environment.
- Instances that Lambda launches are hidden from a normal `aws ec2 describe-instances`. My first cleanup check reported nothing left while the instance was still running, which is why `summary.json` lists no GPU instances. The check needs `--include-managed-resources`.
- The first GPU call spent 2,188 ms in the handler, although its execution environment had started about a minute earlier. I have not found the cause, so GPU cold-start time is **unverified**.

## Results

| Batch size | Warm samples per backend | CPU handler ms, median (range) | GPU handler ms, median (range) | Parity failures | CPU $ per 1,000 clips | GPU $ per 1,000 clips |
|---|---|---|---|---|---|---|
| 1 | 5, measured | 0.502 (0.485–0.543), measured | 0.930 (0.847–1.169), measured | 0 of 6 pairs, measured | $0.0165, modeled | $9.61 to $26.13, modeled |
| 32 | 0 | unverified | unverified | unverified | unverified | unverified |
| 256 | 0 | unverified | unverified | unverified | unverified | unverified |

- **Timing boundary.** The handler time is a timer inside the function around decoding the base64 WAV, checking it and running the detector. On the GPU it also covers the copy to the device and a device synchronize, so queued GPU work has finished before the timer stops. It leaves out Lambda's own overhead, the network and start-up. Lambda's reported duration for the same warm requests was 2.33 ms on the CPU and 4.71 ms on the GPU (median, **measured**). Client-side times were about 0.7 seconds per call, which is mostly the AWS CLI starting up and the network round trip, so I do not use them.
- **Samples.** Each backend was called six times. The first call is left out of the median and reported in the timeline above.
- **Parity failure.** A pair counts as a failure if the two functions return different findings for the same bytes, or if either call errors.
- **Dollars.** The row shows what this one run cost per clip. The next section explains the range.

What the numbers support: with one clip per call, both backends return the same finding, and the GPU handler was not faster. One clip is 8,000 samples, so I did not expect it to be.

What they do not support: anything about batches of 32 or 256 clips, or about whether and where the GPU becomes the cheaper choice. **Price/performance conclusions are pending the batch study, which has not run.** The plan is batch sizes 1, 32 and 256 from one seeded 256-clip corpus, read from identical S3 objects, with at least five warm pairs per size. The runner for it is built and tested against a local stand-in for AWS; the paid run has not happened. On my laptop, on CPU only, all 256 clips give the same findings at batch sizes 1, 32 and 256 (**measured**). On a GPU that is **unverified**.

## Cost

| Dollars per 1,000 clips at batch size 1, modeled | CPU | GPU |
|---|---|---|
| This run, one-off (6 clips per backend) | $0.0165 | $9.61 to $26.13 |
| Always busy, one clip per call | $0.0003 | $0.0014 |

- **This run, one-off.** The whole run's compute charges divided by six clips. For the CPU that is 2,936 ms at 2 GB plus six requests, about $0.0001. For the GPU it is the instance plus six requests: $0.0577 if the instance is charged for the 235 seconds until it started shutting down, or $0.1568 if it is charged for the 639 seconds until teardown finished. I show both because two AWS pages read differently. The [EC2 lifecycle page](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-instance-lifecycle.html) says charges stop when an instance enters `shutting-down`. The Lambda scaling page says they continue until termination completes. I have not reconciled the bill yet, so no dollar figure here is a billed amount.
- **Always busy.** A what-if in which one environment handles requests back to back, one at a time, with no idle time. It uses 3 ms billed per request on the CPU and Lambda's reported 4.71 ms per request on the GPU instance. I have not run this load, and it says nothing about batches.
- **Prices.** List prices for us-east-2 from the AWS price files for [EC2](<https://b0.p.awsstatic.com/pricing/2.0/meteredUnitMaps/ec2/USD/current/ec2-ondemand-without-sec-sel/US%20East%20(Ohio)/Linux/index.json>) and [Lambda](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AWSLambda/current/us-east-2/index.json), fetched 2026-12-10 00:34 UTC. g6.xlarge is $0.8048 per hour. The Managed Instances management fee for g6.xlarge is $0.078468 per hour. Lambda duration is $0.0000166667 per GB-second. Requests are $0.20 per million on both. Credits and the free tier are excluded.
- **Ancillary costs left out of the per-clip figures.** They are modeled at under one cent for the whole run: [ECR storage](https://aws.amazon.com/ecr/pricing/) for the two images (about 2.1 GB at $0.10 per GB-month, deleted the same day), CloudWatch Logs (under 1 MB), two EventBridge Scheduler invocations for the run's safety timer, and a public IPv4 address at $0.005 per hour if the instance had one, which I did not observe. Image pulls from ECR in the same Region are free. The run used no NAT gateway, no VPC endpoint and no S3 bucket.

## Conditions

| | |
|---|---|
| Region | us-east-2 (Ohio) |
| Date | 2026-12-10, 22:47 to 23:04 UTC |
| Run | `ct-20261210-202216-f22c`, [run manifest](evidence/ct-20261210-202216-f22c/manifest.json) |
| Input | `fixtures/glitch.wav` sent inline as base64. All 12 calls received the same event bytes |
| CPU function | 2,048 MB, x86_64, Python 3.12.16, NumPy 2.2.6, labelled NumPy/CPU |
| GPU function | g6.xlarge with an NVIDIA L4 (as reported by the handler), 4,096 MB function memory, 3 GB accelerator memory, Python 3.13.18, NumPy 2.4.2, CuPy 14.0.1, labelled CuPy/CUDA |
| Images | Both pinned by digest. The GPU image is AWS's CuPy base image plus three source files, so its Python and NumPy versions differ from the CPU image |
| Calls | Six CPU/GPU pairs. The backend that goes first alternates. One request at a time (the GPU default is 4 per environment). Both functions at published version 1 |
| Cleanup | All run resources deleted, checked afterwards with a read-only sweep ([notes](evidence/ct-20261210-202216-f22c/post-run-verification.txt)) |

## Reproduce it

```sh
# Local detector check on CPU. No AWS account needed.
uv venv -p 3.12 .venv && uv pip install -p .venv -r requirements.txt
.venv/bin/python rehearse.py

# Recompute both tables and every number quoted above from the saved run. Fails if this post disagrees.
python3 article/table.py
```

| Result | Label | Evidence | Command |
|---|---|---|---|
| Clean clip has no flags. Glitch clip has one flag, 600–700 ms at 3,000 Hz | measured, local CPU | [`fixtures/`](../fixtures) | `.venv/bin/python rehearse.py` |
| 256 seeded clips give the same findings at batch sizes 1, 32 and 256 | measured, local CPU | [`batch_manifest.json`](../fixtures/batch_manifest.json) | `.venv/bin/python rehearse.py` |
| Both Lambda functions got the same bytes and agreed in 6 of 6 pairs | measured | [`results.jsonl`](evidence/ct-20261210-202216-f22c/results.jsonl), [`pilot_event.json`](evidence/ct-20261210-202216-f22c/pilot_event.json) | `python3 article/table.py` |
| The GPU function ran CuPy/CUDA on an NVIDIA L4 | measured | [`results.jsonl`](evidence/ct-20261210-202216-f22c/results.jsonl) | `python3 article/table.py` |
| Warm handler medians and ranges | measured | [`results.jsonl`](evidence/ct-20261210-202216-f22c/results.jsonl) | `python3 article/table.py` |
| Lambda-reported durations | measured | [`logs/`](evidence/ct-20261210-202216-f22c/logs) | `python3 article/table.py` |
| Instance life of 235 and 639 seconds | measured | [`cloudtrail-instance.json`](evidence/ct-20261210-202216-f22c/cloudtrail-instance.json), [`summary.json`](evidence/ct-20261210-202216-f22c/summary.json) | `python3 article/table.py` |
| Dollars per 1,000 clips | modeled | The records above and the list prices in [`table.py`](table.py) | `python3 article/table.py` |
| No run resources left in the account | measured | [`post-run-verification.txt`](evidence/ct-20261210-202216-f22c/post-run-verification.txt) | None. It needs access to my account |
| Batches of 32 and 256 on Lambda, GPU cold start, the billed amount | unverified | None yet | Pending |

To run your own, start with the [README](../README.md). `.venv/bin/python pilot_check.py` rehearses the whole deployment against a local stand-in for AWS, with no account and no cost. `pilot.py plan`, `build` and `run --execute` do the paid run and always tear it down. I approved an upper bound of $1.36 for a 30-minute window. What the run actually cost is the modeled figure above.

---

## Review notes (delete before publishing)

1. **The batch study is missing.** Rows 32 and 256 are unverified and the price/performance conclusion is pending. The runner is built and tested offline (`pilot.py plan --study`); the paid run needs its own authorization. Expected cost $0.22 at list price, upper bound $1.37.
2. **The GPU dollars are a range** until someone reads the bill. The billing console is free. The Cost Explorer API costs $0.01 per request, so I did not call it.
3. **Links are relative to this folder.** The code is in the private GitHub repo varad-more/canarytape (created 2026-12-11). `runs/` is not in it (it holds the account ID), and the account and network IDs in `PREFLIGHT.md` and `tasks/` were redacted before the first commit. Links can point at a commit once the repo is public. `article/evidence/` is the redacted copy, made with `python3 article/share.py ct-20261210-202216-f22c`. It keeps the ID of the terminated instance.
4. **Audio players are HTML `<audio>` tags.** Whether they play depends on where this is published. GitHub removes them and leaves only the file links. `docs/index.html` is a single self-contained page with the clips embedded, for hosts that take HTML. I could not find the Serverless 4x4 submission format, so the embed may need changing.
5. **AWS statements were re-read on 2026-12-11.** GPU functions on Managed Instances are new and the pages may change.
