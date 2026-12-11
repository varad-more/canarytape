# 100 ms audio glitch detector: CPU + GPU batch

Flags 100 ms windows of 8 kHz mono 16-bit PCM that are quiet (RMS < 100) or off-pitch (spectral peak more than 20 Hz from 1,000 Hz). NumPy (CPU) and CuPy (GPU) run the same array code in `detector.py`.

## Setup and verify (offline)

```sh
uv venv -p 3.12 .venv && uv pip install -p .venv -r requirements.txt   # or: python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python rehearse.py
```

`rehearse.py` always runs NumPy/CPU. If CuPy and a CUDA device are usable, it also runs CuPy/CUDA and checks that both give identical results. It prints the Python, NumPy and CuPy versions, says which backend ran, and names any missing dependency. It prints no WAV or base64 data. It makes no network or AWS calls.

## Events

| Event | Limits | Response |
|---|---|---|
| `{"wav_base64": "..."}` (unchanged) | 0.1–30 s, whole 100 ms windows, ≤ 525,000 decoded bytes | `window_ms`, `windows_checked`, `backend`, `flags` |
| `{"clips": [{"id": "...", "wav_base64": "..."}]}` | 1–256 clips, each exactly 1 s, ≤ 16,384 decoded bytes; ids unique, `[A-Za-z0-9][A-Za-z0-9._:-]{0,63}` | `clips_checked`, `windows_checked`, `backend`, `results: [{id, sha256, flags}]` in input order |

Each flag looks like `{"start_ms", "end_ms", "peak_hz", "reason": "quiet" | "off_pitch"}`. Every path uses the same WAV checks in `read_pcm`. Base64 length is checked before decoding. A malformed clip raises `ValueError`, which Lambda reports as a FunctionError, and the whole batch is rejected. Error messages name the clip id and never include the payload.

Adapters: `cpu_handler.handler` imports NumPy only. `handler.handler` uses CuPy and is what the `Dockerfile` builds.

## Numerics (identical on both backends)

- Input is `<i2`. One host-to-device copy, then one `rfft` over a `(clips, windows, 800)` array.
- Quiet: an exact `int64` energy test, `sum(x²) < 100² × 800`. RMS of exactly 100 is not quiet.
- Spectrum: `float64` × symmetric Hann (`np.hanning(800)`, built on the host so both backends get the same window).
- Peak: the lowest bin within a relative 1e-9 of the maximum, so exact ties go to the lower frequency on both backends. `peak_hz = bin × 10`.

## Fixtures

`python fixtures.py` rewrites everything in `fixtures/`. `clean`, `glitch` and `shifted` come out byte-identical to the supplied kit. `quiet.wav` has window 3 (300–400 ms) at amplitude 100, which gives RMS ≈ 70.9 and an expected quiet flag. The seeded batch (seed 20261209) has two files. `batch_event.json` is the detector input: ids and audio only. `batch_manifest.json` holds the per-clip sha256, the generating tones and the expected flags, and is never sent to the detector.

## Pilot workflow (one personal AWS account, dry run by default)

`pilot.py` drives the AWS CLI, the same tooling as the original walkthrough. Every command is a local dry run unless you pass `--execute`. A dry run executes the identical code against `fake_aws.py`, a local stand-in for AWS and Docker, so it needs no credentials and no network. Account, profile and region are fixed at `plan` time in `runs/RUN/manifest.json`. Later commands read them only from there, and they always check STS against that account first.

| Command | Changes | Cost |
|---|---|---|
| `pilot.py plan --account ID --profile P --subnets subnet-a,subnet-b [--security-group sg-x]` | Writes the ownership manifest (names, ARNs, tags, policies, planned versions), batch-study objects and hashes. Local only. | $0 |
| `pilot.py build` | Builds both linux/amd64 images locally, then runs layout, hash, import and handler checks inside them. Needs docker buildx. | $0 |
| `pilot.py run --run-id RUN` | Dry run of the whole run, then teardown, on a copy in `runs/RUN/dryrun/` | $0 |
| `pilot.py run --run-id RUN --execute` | Creates log groups, a security group with no inbound rules (unless `--security-group` names an existing one), roles and the ECR repo; pushes images and pins them by digest; creates the CPU function and version 1; arms the watchdog; creates the g6.xlarge provider and GPU function and publishes version 1; runs 6 interleaved pairs. Teardown always runs afterwards. | ≤ $1.3584 list price for a 30 min window if all 3 g6.xlarge run; about $0.46 with one (PREFLIGHT.md) |
| `pilot.py recover --run-id RUN [--execute]` | After a crash or restart: deletes whatever the manifest says this run started creating | $0. It stops GPU billing. |
| `pilot.py teardown --run-id RUN [--execute]` | Same cleanup, used at the end of a normal run. Saves logs locally first. Deletes only run-named resources, including the log group AWS creates for the capacity provider. Then confirms no run-tagged instances, volumes or network interfaces remain. It asks for Lambda-managed resources explicitly, because EC2 hides them from a normal listing. | $0 |

Each run saves `runs/RUN/results.jsonl` (one record per call: clip ID and hash, detector revision, backend, device, version, request ID, invoke status and FunctionError, client/handler/billed ms, environment ID and cold-start evidence) and `runs/RUN/summary.json` (timestamps, artifact digests, setup times, cleanup status, estimated charges). It shows correctness and preliminary timings only, not a GPU speedup.

The watchdog is two EventBridge Scheduler one-time schedules. One deactivates the GPU version (Min/Max 0) 19 minutes after it is armed. The other deletes the GPU function 3 minutes later. They run inside AWS, so they still fire if the laptop or this process stops. Cost is about $0.000002 per run.

`python pilot_check.py` validates the workflow locally. It takes about 2 minutes and needs AWS CLI v2 on the PATH, but no credentials. It runs a passing run and 13 failure cases against `fake_aws.py`: failed GPU publication, wrong instance type, handler error, parity mismatch, CPU fallback, throttle, no quota, a GPU instance already running, a network drop, a function that will not delete, SIGTERM mid-run and during teardown, and SIGKILL followed by the watchdog and `recover`. It then replays every AWS CLI call through the real CLI's parameter validator with no credentials.

`python mutants.py` checks the checks. It breaks 15 safety rules in `pilot.py` one at a time, each in a temporary copy, and expects `pilot_check.py` to fail every time.

## Detector limits

- The spectral peak is read in 10 Hz bins. A tone 21 to 24 Hz off pitch (for example 1,024 Hz) lands in the 1,020 Hz bin and is not flagged.
- Windows do not overlap. A glitch that covers only half of a window can lose the peak to the 1,000 Hz tone and go unflagged in that window.

## Status (2026-12-11)

- **Local, CPU:** verified. `rehearse.py` passes on Python 3.12.14, NumPy 2.2.6, macOS arm64. CuPy and CUDA are missing locally, so it does not run the GPU path.
- **AWS pilot:** passed on 2026-12-10 (run `ct-20261210-202216-f22c`, us-east-2). Both functions got the same `glitch.wav` bytes six times and returned the same finding. The GPU side ran CuPy 14.0.1 on an NVIDIA L4. One g6.xlarge ran for 235 seconds and then took about 6 minutes to shut down. That is $0.06 at list price, or $0.16 if the shutdown is billed too (AWS's Lambda scaling page says charges continue until termination completes). Both are estimates; the bill is final. All run resources are deleted.
- **Not shown yet:** batches of 32 and 256 clips have not run on a GPU, and the batch study has not run. The pilot's timings are five warm single-clip calls per backend. They support no speedup, cost or crossover claim.
- **Article draft:** `article/draft.md`, not published. `python3 article/table.py` recomputes its numbers from `article/evidence/`, a copy of the run's records with account, subnet, security group and VPC IDs removed (`article/share.py`).
- **Repository:** private, github.com/varad-more/canarytape. `runs/` stays local.
- **Manual walkthrough:** `AWS_REHEARSAL.md`. `pilot.py` runs the same steps with cleanup and is the safer way to spend money.
