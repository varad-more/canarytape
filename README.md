# CanaryTape: one audio-glitch detector on a CPU Lambda and a GPU Lambda

CanaryTape flags 100 ms glitches in 8 kHz mono audio. The same `detector.py` runs on NumPy in a CPU AWS Lambda function and on CuPy in a GPU function on Lambda Managed Instances (g6.xlarge, NVIDIA L4). The repo holds the detector, both container images, a deploy/run/teardown tool that is a dry run unless told otherwise, and the measured results of two paid runs.

**Write-up:** [`docs/index.html`](docs/index.html) is a single self-contained page (the audio is embedded) that explains the project and its results. [`article/draft.md`](article/draft.md) has the same content as Markdown.

## Results at a glance

Two paid runs in us-east-2: a pilot (`ct-20261210-202216-f22c`, one clip sent inline, 2026-12-10) and a batch study (`ct-20261211-213643-f0e7`, batches of 1, 32 and 256 clips read from S3, 2026-12-11). Every number is recomputed from the saved records by `python3 article/table.py`, which also re-checks every returned clip against the ground truth and fails if the page or the draft disagrees.

| Batch study, warm medians, 5 pairs per size | CPU (2,048 MB, NumPy) | GPU (g6.xlarge, CuPy) | Label |
|---|---|---|---|
| Clips checked against the ground truth, mismatches | 1,740, 0 | 1,740, 0 | measured |
| Detector time, 32 / 256 clips | 9.35 / 84.4 ms | 2.21 / 11.9 ms | measured |
| Handler time incl. S3 read, 32 / 256 clips | 41.8 / 169.7 ms | 31.0 / 78.9 ms | measured |
| End to end through the AWS CLI, 256 clips | 883.9 ms | 845.5 ms | measured |
| Cost per 1,000 clips, always busy, 256 clips per call | $0.000023 | $0.000081 | modeled |
| Cost per 1,000 clips, the batch study as run | $0.000056 | $0.030 (from the bill) | measured for the GPU |
| Cost per 1,000 clips, the pilot as run | $0.0165 | $9.36 (from the bill) | measured for the GPU |

The GPU is clearly faster at analysing 32 or more clips, but at no tested batch size is it cheaper. Both days' bills show the GPU instance billed only for its running time (229 and 212 seconds), not for the minutes it spent shutting down. The write-up explains the boundaries and assumptions behind each figure.

## Quick start (offline, no AWS account)

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/) (or plain `venv` and `pip`).

```sh
uv venv -p 3.12 .venv && uv pip install -p .venv -r requirements.txt
.venv/bin/python rehearse.py        # detector checks on CPU; also on GPU if CuPy and CUDA are present
python3 article/table.py            # recompute every published number from article/evidence/
.venv/bin/python pilot_check.py     # rehearse the whole AWS workflow against a local fake (needs AWS CLI v2, no credentials)
.venv/bin/python mutants.py         # break each safety rule in turn and confirm pilot_check.py catches it
```

`rehearse.py` always runs NumPy on the CPU. If CuPy and a CUDA device are usable, it also runs CuPy and checks that both give identical results. It prints the Python, NumPy and CuPy versions and which backend ran. It makes no network or AWS calls, and it prints no WAV or base64 data.

## How the detector works

Each 100 ms window (800 samples) is flagged if it is **quiet** (RMS below 100) or **off pitch** (the strongest frequency is more than 20 Hz from 1,000 Hz). A flag looks like `{"start_ms", "end_ms", "peak_hz", "reason": "quiet" | "off_pitch"}`.

The numerics are identical on both backends:

- Input is `<i2`. There is one host-to-device copy, then one `rfft` over a `(clips, windows, 800)` array.
- Quiet is an exact `int64` energy test, `sum(x²) < 100² × 800`. An RMS of exactly 100 is not quiet.
- The spectrum is `float64` times a symmetric Hann window (`np.hanning(800)`), built on the host so both backends use the same one.
- The peak is the lowest bin within a relative 1e-9 of the maximum, so exact ties go to the lower frequency on both backends. `peak_hz = bin × 10`.

### Events

| Event | Limits | Response |
|---|---|---|
| `{"wav_base64": "..."}` | 0.1–30 s, whole 100 ms windows, ≤ 525,000 decoded bytes | `window_ms`, `windows_checked`, `backend`, `flags` |
| `{"clips": [{"id": "...", "wav_base64": "..."}]}` | 1–256 clips, each exactly 1 s, ≤ 16,384 decoded bytes. IDs must be unique and match `[A-Za-z0-9][A-Za-z0-9._:-]{0,63}` | `clips_checked`, `windows_checked`, `backend`, `results: [{id, sha256, flags}]` in input order |

Every path uses the same WAV checks in `read_pcm`, and the base64 length is checked before decoding. A malformed clip raises `ValueError`, which Lambda reports as a FunctionError, and the whole batch is rejected. Error messages name the clip ID and never include the payload.

`cpu_handler.handler` imports NumPy only and is built by `Dockerfile.cpu` on the AWS Lambda Python 3.12 base image. `handler.handler` uses CuPy and is built by `Dockerfile` on AWS's CuPy GPU base image. Both base images are pinned by digest.

### Fixtures

`python fixtures.py` regenerates everything in `fixtures/`. All clips are synthetic.

- `clean`, `glitch` and `shifted` are byte-identical to the supplied kit.
- `quiet.wav` has window 3 (300–400 ms) at amplitude 100, which gives an RMS of about 70.9 and an expected quiet flag.
- The seeded batch (seed 20261209) has two files. `batch_event.json` is the detector input: IDs and audio only. `batch_manifest.json` holds each clip's sha256, its generating tones and its expected flags, and is never sent to the detector.

## Running on AWS

`pilot.py` drives the AWS CLI. **Every command is a local dry run unless you pass `--execute`.** A dry run executes the identical code against `fake_aws.py`, a local stand-in for AWS and Docker, so it needs no credentials and no network.

Requirements for a real run:

- AWS CLI v2 and docker buildx. On macOS, Colima works.
- One AWS account you are allowed to spend money in.
- A G and VT On-Demand vCPU quota in the Region; the pilot account had 24.
- Subnets for the capacity provider. The pilot used the default VPC's three public subnets, one per zone.

Account, profile and Region are fixed at `plan` time in `runs/RUN/manifest.json`. Later commands read them only from there, and they always check STS against that account first.

| Command | What it changes | Cost |
|---|---|---|
| `pilot.py plan --account ID --profile P --subnets subnet-a,subnet-b [--security-group sg-x] [--study]` | Writes the ownership manifest (names, ARNs, tags, policies, planned versions) and the input hashes, and prints the cost estimate. Local only | $0 |
| `pilot.py build` | Builds both linux/amd64 images locally, then runs layout, hash, import and handler checks inside them | $0 |
| `pilot.py run --run-id RUN` | Dry run of the whole run, then teardown, on a copy in `runs/RUN/dryrun/` | $0 |
| `pilot.py run --run-id RUN --execute` | Creates log groups, a security group with no inbound rules (unless `--security-group` names an existing one), roles and an ECR repo. Then it pushes the images and pins them by digest, creates the CPU function and version 1, arms the watchdog, creates the g6.xlarge capacity provider and the GPU function, publishes version 1, and runs 6 interleaved CPU/GPU pairs. With `--study` it then runs the batch study in the same GPU window. Teardown always runs afterwards | Up to $1.37 at list price for a 30-minute window if all 3 allowed instances run. Expected with `--study`: $0.22 (one instance for about 14 minutes). The pilot's instance was billed $0.0562 for 229 seconds |
| `pilot.py recover --run-id RUN [--execute]` | After a crash or restart, deletes whatever the manifest says this run started creating | $0, and it stops GPU billing |
| `pilot.py teardown --run-id RUN [--execute]` | The same cleanup, used at the end of a normal run. It saves the logs locally first and deletes only run-named resources. It then confirms that no run-tagged instances, volumes or network interfaces remain, asking for Lambda-managed resources explicitly, because EC2 hides them from a normal listing | $0 |

**Batch study (`--study`).** Batches of 1, 32 and 256 clips from the seeded corpus go into a run-named S3 bucket, and both functions read the identical object for each size (`s3:GetObject` on that bucket only). For each size there is one warm-up call per backend, then alternating CPU/GPU pairs until 5 pairs are warm. A pair is warm only if neither call failed or was throttled and both reused their execution environment. Up to 2 extra pairs are allowed. Every clip in every response is checked against `fixtures/batch_manifest.json`: timestamps, reason and peak frequency. Invalid input is reported separately, and any other mismatch stops the run. The handlers report S3 read time and detector time separately. `summary.json` gets per-sample timings, median and range, clips per second, Lambda-reported durations, one-off cost per 1,000 checked clips with failed calls counted, a modeled steady-state cost labelled with its utilization assumption, and the first size, if any, where the GPU is clearly faster or cheaper. The GPU function is deleted right after the last call.

**Safety net.** The watchdog is two EventBridge Scheduler one-time schedules. The first deactivates the GPU version (minimum and maximum set to 0) 19 minutes after it is armed, and the second deletes the GPU function 3 minutes later. They run inside AWS, so they still fire if the laptop or the process stops. They cost about $0.000002 per run.

**Outputs.** Each run saves two files:
- `runs/RUN/results.jsonl` has one record per call. It holds the clip ID and hash, detector revision, backend, device, function version, request ID, invoke status and FunctionError, client/handler/S3-read/detector/billed ms, environment ID, cold-start evidence and whether the call counted as warm.
- `runs/RUN/summary.json` holds timestamps, artifact digests and library versions, setup times, cleanup status and estimated charges, plus a `study` section for `--study` runs.

`runs/` is not in git because it holds the account ID and raw AWS responses. `python3 article/share.py RUN` makes a copy with account, subnet, security group and VPC IDs removed, and it refuses to finish if any remain.

`AWS_REHEARSAL.md` is the manual walkthrough of the same steps. `PREFLIGHT.md` records the read-only account checks made before the first paid run.

## Testing

| Check | What it covers | Time |
|---|---|---|
| `.venv/bin/python rehearse.py` | Detector results for every fixture, batch sizes 1/32/256 against the seeded manifest, single vs batch equality | seconds |
| `.venv/bin/python pilot_check.py` | 20 scenarios against `fake_aws.py`: a passing run, 15 failure and edge cases, and 4 batch-study cases. The failure cases include failed GPU publication, wrong instance type, handler error, parity mismatch, CPU fallback, throttle, no quota, a GPU instance already running, a network drop, a function that will not delete, SIGTERM mid-run and during teardown, and SIGKILL followed by the watchdog and `recover`. The study cases add an environment change, a throttle, a clip that differs from the ground truth, and a corrupt S3 object. It then checks that the IAM policies are run-scoped, and replays every AWS CLI call through the real CLI's parameter validator, with no credentials | about 2 min |
| `.venv/bin/python mutants.py` | First confirms an unmodified copy passes `pilot_check.py`. Then it breaks 21 safety rules in `pilot.py` one at a time, each in a temporary copy, and expects `pilot_check.py` to fail every time | about 10 min |
| `python3 article/table.py` | Recomputes every number in the write-up from `article/evidence/`, and checks the embedded audio is the fixture bytes | seconds |

## Repository layout

| Path | Contents |
|---|---|
| `detector.py`, `s3_event.py` | Shared detector and event parsing |
| `cpu_handler.py`, `handler.py`, `Dockerfile.cpu`, `Dockerfile` | CPU and GPU Lambda adapters and images |
| `pilot.py`, `fake_aws.py`, `pilot_check.py`, `mutants.py` | AWS workflow, its local stand-in and its checks |
| `fixtures.py`, `fixtures/` | Synthetic clips and the seeded 256-clip corpus |
| `prices/` | us-east-2 price files used by the cost model, fetched 2026-12-10 |
| `article/` | Markdown write-up, the redacted run evidence and the scripts that check them |
| `docs/index.html` | Single-page write-up |
| `tasks/` | Working notes: plan, verification report, lessons |
| `LICENSE` | MIT |

## Limitations

- The spectral peak is read in 10 Hz bins. A tone 21 to 24 Hz off pitch (for example 1,024 Hz) lands in the 1,020 Hz bin and is not flagged.
- Windows do not overlap. A glitch that covers only half of a window can lose the peak to the 1,000 Hz tone and go unflagged.
- The batch study used one request at a time per environment, one GPU instance type and batches up to 256 clips. The first GPU call takes about two seconds in the handler in both runs; the cause is not known.
- GPU functions on Lambda Managed Instances are new. The AWS statements here were checked on 2026-12-11 and may change.

## License

MIT. See [`LICENSE`](LICENSE).
