# CanaryTape: independent local verification

Verifier environment: macOS 27.2 arm64, uv 0.12.16, uv-managed CPython 3.12.14, NumPy 2.2.6. aws-cli 2.43.2 was used only by pilot_check.py's credential-less validator. Nothing ran against AWS, Docker/colima or CUDA. The original `runs/` was not read. Every pilot result here is **SIMULATED** (fake_aws.py).

Work dir: `/private/tmp/claude-502/s/093995781581/scratchpad/verify/`. It holds `checkout/` (the copy), `tools/` (my scripts), `*.log` (raw output) and `work/` (generated WAVs, mutants, simulations).

## Task 0: checkout identity

```
rsync -a --exclude runs --exclude .venv --exclude __pycache__ <orig>/ verify/checkout/
cd verify/checkout && find . -type f -print0 | sort -z | xargs -0 shasum -a 256 > ../checkout_manifest.txt
```
- 33 files (7.0 MB, so nothing was excluded for size). The manifest is `verify/checkout_manifest.txt`, sha256 **cc0ee94e2178c7f352a32c511690936aecfc80dd4ca46f4593b4da66d6b9b623**.
- detector.py `34b1d5c3…`, cpu_handler.py `89b5dd15…`, handler.py `6ba738d1…` and s3_event.py `0b303bd0…` all equal `build/artifacts.json` `sources`. The checkout matches the recorded image build.

## Task 1: detector on unseen audio

Commands. These are the README commands with only the venv path moved into verify/:
```
cd verify && uv venv -p 3.12 .venv && uv pip install -p .venv -r checkout/requirements.txt   # Using CPython 3.12.14; + numpy==2.2.6
cd checkout && ../.venv/bin/python rehearse.py                                               # exit 0, 0.74 s
cd verify && .venv/bin/python tools/task1.py checkout work/task1
```
Key rehearse.py lines: `cupy MISSING (ModuleNotFoundError…)`, `backends under test: NumPy/CPU`, `ok clean … "flags": []`, `ok glitch … [{"start_ms": 600, "end_ms": 700, "peak_hz": 3000, "reason": "off_pitch"}]`, `ok shifted … [{"start_ms": 800, "end_ms": 900, "peak_hz": 3000, …}]`, `PASS backend(s) exercised: NumPy/CPU; CuPy/CUDA NOT exercised`.

tools/task1.py builds its WAVs with stdlib `wave`/`struct`/`math` only and imports no project code. It writes 1 s of 8000 Hz mono 16-bit PCM, the only layout `read_pcm` accepts (detector.py:43), at amplitude 9000 and phase 0.37, which differs from the fixtures. Each file goes through `cpu_handler.handler` (→ `detector.run(resolve(event), numpy)`) as `{"wav_base64": …}` and again as a 1-clip `{"clips": […]}` batch.

| Check | Expected | Observed | Result |
|---|---|---|---|
| fixtures/clean.wav | no flags | `[]` | PASS |
| fixtures/glitch.wav | only 600–700 ms, 3000 Hz | `[{600,700,3000,off_pitch}]` | PASS |
| fixtures/shifted.wav | only 800–900 ms, 3000 Hz | `[{800,900,3000,off_pitch}]` | PASS |
| sample_a.wav (own, 1 kHz with 3 kHz at 200–300 ms), single and batch | exactly one flag 200–300, 3000, off_pitch | `[{200,300,3000,off_pitch}]` on both | PASS |
| sample_b.wav (own, silence at 700–800 ms) | exactly one flag 700–800, quiet, peak null | `[{700,800,null,quiet}]` on both | PASS |
| sample_c.wav (valid header, data cut to 1000 B) | clean ValueError, no payload | `ValueError('Truncated PCM audio')`; batch: `'clip u3: Truncated PCM audio'` | PASS |
| sample_d.wav (non-RIFF bytes) | clean ValueError, no payload | `'Malformed WAV: file does not start with RIFF id'` (+ `clip u3:` prefix in batch) | PASS |

Informational sweep (window 5 only; spec is "peak more than 20 Hz from 1000" on 10 Hz bins): a true 975 Hz tone peaks at 980 and is **not** flagged, while 1025 Hz peaks at 1030 and **is** flagged. 979, 1019 and 1021 Hz are not flagged; 1031 Hz is. Half-bin tones split on int16 rounding noise (bins 97 and 98 differ by about 1 part in 1.5e6). That is far above float error, so it should not cause CPU/GPU divergence.

## Task 2: batching preserves the answer (CPU/NumPy)

```
.venv/bin/python tools/task2.py checkout work/task1 7310          # shuffle seed 7310
work/np242/bin/python tools/task2.py checkout work/task1 7310     # same, NumPy 2.4.2 (the GPU image's NumPy)
```
How the corpus works: `fixtures.batch(seed=20261209)` makes 256 one-second clips. `batch_event.json` carries only `{id, wav_base64}`. `batch_manifest.json` carries `{id, sha256, bytes, tones[10×(hz,amp)], expected_flags}`.

Independent ground truth: I re-synthesised every clip from the manifest `tones` with my own code and got byte-identical audio (256/256). I derived the expected flags with my own rule: quiet if amp/√2 < 100, otherwise off-pitch if |hz−1000| > 20. That matched the manifest's `expected_flags` 256/256.

| Run | Calls | Order kept | sha256 | batch == single (start, end, reason, peak_hz) | batch == truth |
|---|---|---|---|---|---|
| manifest order, size 1 / 32 / 256 | 256 / 8 / 1 | all | 256/256 | 256/256 | 256/256 |
| shuffled (seed 7310), size 1 / 32 / 256 | 256 / 8 / 1 | all | 256/256 | 256/256 | 256/256 |
| 254 corpus + 2 own clips, shuffled, size 256 | 1 | yes | 256/256 | 256/256 | 256/256 |
| 256 copies of sample_a, distinct ids | 1 | – | – | all identical to single | – |
| everything above on NumPy 2.4.2 | | | | ALL PASS | |

CPU batching parity: **PASS**. Coverage limit: every corpus tone sits on an exact 10 Hz bin with wide margins (quiet amplitude ≤ 107, normal ≥ 609), so the corpus does not stress either threshold. rehearse.py's separate RMS-edge and tie cases do.

### GPU path (inspection only; execution parity **UNVERIFIED**)

| Question | Finding | Evidence |
|---|---|---|
| Does the batched transform run on CuPy/CUDA? | Yes by inspection. `xp.asarray(pcm)` → int64 energy → float64 × Hann → `xp.fft.rfft` (cuFFT) → max/where/min all on device | detector.py:55-60; handler.py:21 passes `cp` |
| Host copies | H2D pcm (detector.py:55) and **a second H2D for HANN on every call** (detector.py:58). README:27 says "one". D2H via `.tolist()` (detector.py:61-62). Host-side work by design: base64 and WAV decode (31-47), `np.stack` (112), flag-list building (63-75). No heavy compute falls to the CPU | |
| Silent CPU fallback | None. cupy is imported unconditionally (handler.py:8), xp is hard-wired to `cp` (handler.py:21), and there is no try/except. Note the `backend` label comes from `xp.__name__` (detector.py:86,117), so it is not execution evidence. `device` (handler.py:24) is | |
| CUDA failure surfaces? | Yes. Any CuPy/CUDA exception propagates, Lambda returns FunctionError "Unhandled", and pilot.py:636 treats FunctionError as a failure even with status 200. An import failure becomes a Lambda init error | (handler-error scenario, simulated) |
| Synchronize before timer stops | Yes. `cp.cuda.Device().synchronize()` at handler.py:22 runs before the `perf_counter` read at handler.py:23, and `.tolist()` at detector.py:61-62 already blocks | |
| Image | Base pinned by digest (Dockerfile:2). Per build/artifacts.json the GPU image is Python 3.13.18 / NumPy 2.4.2 / CuPy 14.0.1 and the CPU image is 3.12.16 / 2.2.6. I verified `np.hanning(800)` is bit-identical on 2.2.6 and 2.4.2 (sha256 prefix 4492241bb160732f). The build ran the GPU handler as an import only, never executed it (image_check.py:46-47; pilot.py:881-885) | |

## Task 3: cleanup and limits (pilot.py, fake_aws.py, pilot_check.py)

```
cd checkout && ../.venv/bin/python pilot_check.py      # exit 0, 43.7 s wall
```
Output (**SIMULATED**): 10 scenario lines `ok`, then `ok 552 distinct AWS CLI calls (39 operations) pass aws-cli/2.43.2 parameter validation offline`, then `PASS workflow validated locally`.

Further simulated probes, each in its own copy (`tools/mutants.py`, `tools/signals.py`, `tools/wd_teardown.py`):

| Probe (simulated) | Result |
|---|---|
| Mutant: watchdog payload changed to Qualifier "999", Min 5 / Max 50 | pilot_check **PASS** (not detected) |
| Mutant: verify_ec2_gone filters on a wrong tag key | **PASS** (not detected) |
| Mutant: delete_security_group with no filters (would delete every SG it can see) | **PASS** (not detected) |
| Mutant: invocation deadline removed | **PASS** (not detected) |
| Mutant: ≤3-instance check removed | **PASS** (not detected) |
| Mutant: "no G/VT instances running" gate removed | **PASS** (not detected) |
| Unmodified pilot_check run from a checkout path containing "-gpu" | **FAIL** `SIGKILL should leave resources…`. The kill fired at the CPU publish |
| SIGTERM delivered during teardown (after GPU delete-function) | exit -2 (`KeyboardInterrupt: signal 15`). Teardown aborted: 11 run resources left including the capacity provider; no summary.json. A later `recover` cleans everything |
| SIGHUP after GPU publish | exit -1, no teardown at all: 12 resources and 3 instances left. A later `recover` cleans everything |
| GPU delete-function keeps failing during teardown | fn-gpu and provider end `delete-failed`, but **sched-deactivate, sched-delete and role-watchdog are `deleted`**. The watchdog is removed while the GPU function is still live. Captured state: the GPU function, provider, operator role and SG remain, 1 instance is `running`, no schedules exist (`wd_teardown.log`; job stopped during the 900 s verify wait) |

### Review findings

**Single-instance limit.** The pilot does not enforce one instance. It allows up to 3 g6.xlarge: MaxVCpuCount=12 (pilot.py:51-55). One *environment* is requested (pilot.py:56, 521-523) with concurrency 1 (pilot.py:50). A one-time snapshot check after activation fails the run only if it sees more than 3 tagged instances or a non-g6.xlarge (pilot.py:577-581). Seeing 0 tagged instances is accepted with a note (pilot.py:583-584). If AWS runs 2 or 3 instances, the run continues and pays for them. The fake launches 3 at publish and kills the extras the moment Max=1 is set (fake_aws.py:255-263), and pilot_check then asserts exactly one (pilot_check.py:113). That assertion tests the fake's model, not AWS.

**Deadline.** The window clock starts at deploy_gpu (pilot.py:556). It is checked only before each invoke (pilot.py:601) and as the wait limit for the provider and GPU readiness (568, 571). Teardown is unbounded by the window: up to 600 s waiting for identity (pilot.py:720), up to 60×POLL s for provider deletion (pilot.py:774-781, 818-819), and 900 s verifying EC2 (pilot.py:791). No pilot_check scenario exercises the deadline.

**Watchdog.**
- It is armed before the GPU clock starts (pilot.py:527-550; pilot_check asserts the order). Its role is scoped to the run's GPU function (pilot.py:124-126).
- The deactivate schedule targets `Qualifier: "$LATEST.PUBLISHED"` (pilot.py:537), while the pilot pins scaling on version "1" (pilot.py:522). The local CLI model allows both values (`PublishedFunctionQualifier` pattern `(\$LATEST\.PUBLISHED|[0-9]+)`), but whether one overrides the other is unverified.
- The schedule payload lives inside `Target.Input`, a string, so the CLI validator never checks it. The fake ignores it too (fake_aws.py:374-383).
- The watchdog never deletes the capacity provider. The claim that deleting the function terminates its instances is modelled only by the fake (fake_aws.py:76-81).

**Failed deployment.** try/finally always reaches teardown (pilot.py:385-398). Each resource is marked `creating` before its create call (pilot.py:343-349). Deletion runs in reverse order in one pass, with no dependency gating (pilot.py:725-727), which is why the watchdog gets deleted after a GPU delete fails (simulated above).

**Interruption.**
- SIGTERM sets a KeyboardInterrupt handler (pilot.py:381, 828-829), but it stays active during teardown, so a second signal aborts cleanup (simulated).
- SIGHUP is not handled (simulated).
- After SIGKILL, recovery depends on the watchdog plus `recover`. Both were simulated only.
- `run --execute` refuses a manifest that is not in `planned` state (pilot.py:379-380), which prevents an accidental second run.

**Delete targeting.** Every delete goes by a manifest name that contains the run_id, and pilot.py:744 refuses any other name.
- Security groups are deleted by name AND run tag (pilot.py:785-789). A shared `--security-group` is never added as a resource.
- Roles: inline policies are deleted and managed policies only detached (766-772).
- The ECR repo is deleted with force but is run-named (822).
- STS is checked against the manifest account before any create (388) and before teardown (720). AWS_* env vars are scrubbed (43-44, 271).
- **I found no path that deletes a shared or default resource.** Two caveats:
  - Post-teardown verification is only as good as tag propagation (pilot.py:794-806). A wrong or missing tag makes it pass vacuously, and the mutant above was not caught.
  - The fake's shared SG decoys are stored as `sg:` keys but `describe-security-groups` lists only `security-group:` keys (fake_aws.py:300-305 vs 355-357). The "0 shared touched" check therefore cannot catch an over-broad SG delete.

**What pilot_check claims but does not test.**
- The watchdog's real effect (payload ignored).
- That instances are tagged.
- Real AWS behaviour on scale-in and on termination after function delete.
- Deadlines.
- The instance cap and the running-instance gate.
- Signals during teardown, and SIGHUP.
- Server-side API constraints. The validator only proves CLI shape: the MaxVCpuCount=4 floor that failed paid run ct-20261210-044201-9f4b (tasks/todo.md) would have passed it.
- Its outcome also depends on the checkout path, because fault matching searches argv including file paths (fake_aws.py:425).

## Task 4: reproducibility from README alone

- **The local result reproduced.** The README's uv command plus rehearse.py gave PASS with output identical in substance to README "Status".
- **Machine state it relied on:**
  - `uv venv -p 3.12` found an already-installed uv-managed CPython 3.12.14. A fresh machine would download one.
  - The README fallback `python3.12 -m venv` fails here (`python3.12` is not on PATH).
  - `python fixtures.py` and `python pilot_check.py` (README:34, 53) fail here because `python` is not on PATH. They must run under the venv interpreter, since fake_aws.py imports numpy through `sys.executable`.
- **Missing prerequisites in the README:**
  - pilot_check needs the AWS CLI v2 with the Lambda Managed Instances API model (2.43.2 here).
  - `build` needs Docker buildx plus amd64 emulation. The original used colima/QEMU (PREFLIGHT.md:16).
  - The checkout path must not contain "-gpu".
- **Pins:** only `numpy==2.2.6` (no hashes, no lockfile; the Python patch version is not pinned). Base images are digest-pinned. `build/artifacts.json` holds local Docker image IDs from the owner's machine. Dry runs accept it without the images existing (fake `docker image inspect`), but `--execute` needs those exact local images.
- **Platform:** verified only on macOS arm64. Lambda runs linux/amd64 on other Python versions (3.12.16 CPU, 3.13.18 GPU). Fixture regeneration uses `math.sin` + `round`, which is unverified on Linux libm (low risk; rehearse would flag drift against the kit hashes).
- **Outside the repo:** PREFLIGHT.md:67 runs `~/Documents/Codex/2026-12-07/re/outputs/canarytape-preflight.py`, which is not in the repo. tasks/todo.md cites a source kit under ~/Documents. Neither is needed for the local result.
- **Stale doc:** README:45 still says "≤ $0.4592". `pilot.py plan` now prints **$1.3584** (3 × g6.xlarge for 30 min; matches PREFLIGHT.md:86).

## Defects (findings; severity)

1. **High.** Teardown deletes the watchdog schedules and role even when deleting the GPU function or provider failed. pilot.py:725-727 does a single reverse pass with no gating; the order comes from pilot.py:103-107. Simulated: fn-gpu and provider `delete-failed`, watchdog `deleted`.
2. **High/Medium.** EC2 "verified gone" depends entirely on tag propagation to LMI instances, volumes and ENIs. It passes vacuously if tags are absent (pilot.py:794-806), and 0 visible instances after activation is accepted (pilot.py:583-584). Not caught by pilot_check (mutant).
3. **Medium.** Watchdog effectiveness is unvalidated anywhere:
   - The deactivate payload's `$LATEST.PUBLISHED` (pilot.py:537) differs from the pinned version "1" (pilot.py:522).
   - Scheduler universal-target support for `putFunctionScalingConfig` is unverified.
   - The watchdog leaves the capacity provider in place.
   - The fake ignores the payload (fake_aws.py:374-383).
4. **Medium.** A signal during teardown aborts it (pilot.py:381, 828-829; teardown is not shielded), and SIGHUP is not handled at all. Both simulated. README:45 says "Teardown always runs afterwards".
5. **Medium.** The cost figure is stale and is not a bound. README:45 says $0.4592, the code says $1.3584. Teardown waits (pilot.py:720, 774-781, 791) sit outside the 30-minute window, and the deadline only gates invokes (pilot.py:601).
6. **Medium.** "Single instance" is not enforced; ≤3 is (pilot.py:51-56, 577-581). pilot_check.py:113 asserts the fake's own scale-in model (fake_aws.py:255-263).
7. **Medium.** pilot_check misses all 6 mutants (watchdog payload, EC2 tag filter, unfiltered SG delete, deadline, instance cap, running-GPU gate). Shared SG decoys are invisible to describe (fake_aws.py:300-305, 355-357).
8. **Medium (timing validity).** `handler_ms` includes S3 GET plus per-call `boto3.client` creation (s3_event.py:18-22), base64/WAV decode, and on GPU the first-call kernel JIT and cuFFT plan (handler.py:20-23; CUPY_CACHE_DIR in /tmp at Dockerfile:4). It is not GPU compute time.
9. **Medium (evidence scope).** The paid pilot checks parity on one clip (glitch) in a 1-clip batch, 6 times (pilot.py:32-34, 598-610). A passing run will not show batched (32/256) GPU parity.
10. **Low/Medium.** The pilot_check outcome depends on the checkout path. fake_aws.py:425 matches fault text against argv, including file paths; demonstrated FAIL with "-gpu" in the path.
11. **Low.** The CLI read timeout (default 60 s, not overridden) is shorter than the GPU function Timeout of 300 s (pilot.py:48, 623-624). A slow call would be logged as a "Unknown" failure while it keeps running.
12. **Low.** README:27 says "One host-to-device copy"; there are two per call (detector.py:55, 58).
13. **Low.** README setup assumes `python3.12` and `python` on PATH (README:8, 34, 53) and does not list the AWS CLI as a pilot_check prerequisite.
14. **Low.** The CPU `device` field, `platform.processor() or platform.machine()` (cpu_handler.py:26), is weak hardware evidence.
15. **Low.** probe_provider.py acts on real AWS with no dry-run mode and no expected-account check (probe_provider.py:41-42 prints the suffix only).
16. **Info.** The off-pitch tolerance is quantised to 10 Hz bins and is asymmetric at half-bins (975 Hz not flagged, 1025 Hz flagged). The batch corpus does not stress either threshold.

## Fixes (after findings)

- (1) Delete the watchdog schedules and role only after fn-gpu reaches `deleted`, or after the provider is gone and EC2 is verified.
- (2) Also verify untagged instances: none were running at start (pilot.py:404-412), so in verify_ec2_gone check account-wide G/VT instances by type. Fail rather than note when 0 tagged instances are seen after activation.
- (3) Use the same concrete qualifier ("1") in the watchdog. Rehearse one real schedule against a $0 target before relying on it.
- (4) Set SIGTERM and SIGHUP to ignore, or defer them, once teardown starts, and handle SIGHUP like SIGTERM.
- (5) Update README:45 and state that cleanup can exceed the window.
- (7) Make describe-security-groups return the shared decoys in the fake, add deadline and wrong-tag scenarios, and assert the watchdog payload.
- (10) Match faults against params only.
- (8) Time `run()` separately from `resolve()`, and report a device-only time.

---

# Paid-run audit (read-only; local files only, no AWS calls)

`/Users/varad/workspace/personal/serverless_comp/runs/` was copied to `verify/runs_copy/`: 306 files, manifest `verify/runs_manifest.txt`, sha256 `c5c6963223176c2909df07806008891e80c960426e5487d3e3ff4f8af56f303d`. A re-hash after the audit matched, so runs/ did not change during it. The original checkout's code is byte-identical to my copy. Only `tasks/todo.md` changed and `tasks/lessons.md` was added since then. pilot.py was last modified 2026-12-10T09:22:33Z. Run 3 (10:39Z) therefore ran the current code, and runs 1 and 2 ran older revisions: run 1's summary schema, `max_instances=1` and error text "Type: User" all differ from today's code. The run directories record no pilot.py hash. Tools used: `tools/cost_recompute.py` plus inline hash checks.

## Timeline per run (from execute.log / recover.log / manifest events)

| Run | Authorized cap | Got to | Failure | GPU resources ever created | Invocations |
|---|---|---|---|---|---|
| ct-20261210-044201-9f4b | $0.4592, MaxVCpuCount 4 | CPU v1 Active 04:50:48; watchdog armed; GPU clock 04:51:01 | CreateCapacityProvider rejected 04:51:02. The log shows only `AwsError: Type: User` (old parser); the "MaxVCpuCount 4 below minimum" text exists only in todo.md, from CloudTrail | none (provider rejected) | 0 |
| ct-20261210-051406-c66f | $1.3584, MaxVCpuCount 12 | caps verified 09:13:38; CPU image pushed | GPU `docker push` lost TCP at 09:15:50. Teardown blocked on STS (09:17:20); `recover` clean at 09:22:01 | none (provider `planned`) | 0 |
| ct-20261210-092330-315d | $1.3584, MaxVCpuCount 12 | CPU v1 Active 10:42:38; watchdog armed 10:42:51; provider created and Active at the first poll; GPU function created | `TimeoutError: …-gpu active: not ready within 1316s (last: Deleting)` after 125 get-function-configuration polls (requests 030–154). The watchdog's deleteFunction was due 11:04:39 and the run failed at 11:04:58 | provider and GPU function ($LATEST only; never published) | 0 |
| ct-probe-20261210-051137 | ($0 probe) | 6 provider creates | MaxVCpuCount 4 (1 and 3 subnets) rejected for **"security group IDs are invalid"**, so the probe never tested the vCPU floor at 4. 8 rejected (below minimum), 12 accepted | providers only, no function | – |

## Task 3: pilot evidence per backend

None of the runs has `results.jsonl` or `responses/`. All six saved log-group exports (`logs/*-cpu.json`, `logs/*-gpu.json`) contain **0 events**.

| Evidence item | CPU | GPU |
|---|---|---|
| Input hash | `pilot_event.json` sha256 `b2dee7b1…` matches the manifest in all 3 runs; its single clip `glitch` is byte-identical to fixtures/glitch.wav (verified). **Never sent** | same file, never sent |
| Deployed version | Runs 1 and 3: function created from `…@sha256:f9865f586c9b…` (request 016) and version 1 published and Active | Run 3 only: created from `…@sha256:582b0f129545…` (request 029) with AcceleratorMemorySize 3 and the LMI config. **Never Active, never published** (`versions.gpu.published = null`) |
| Request ID / handler result / raw timing | none | none |
| CUDA device identity / detector ran on GPU | n/a | **none**. The GPU code path has never executed anywhere |
| FunctionError handling | not exercised in AWS (simulated only) | not exercised in AWS (simulated only) |
| Identical bytes and findings across backends | same event prepared for both, never invoked | – |
| **Usable calls of the planned 6 (1 first + 5 repeat)** | **0/6 in every run** | **0/6 in every run** |

GPU readiness cause: the local files show only that `State == "Active"` was never seen in 125 polls and that the last observed state was `Deleting`. Responses are not persisted (pilot.py:299-324 writes request params only), so the `ActiveNonInvocable` explanation in tasks/todo.md and tasks/lessons.md cannot be confirmed from runs/. It is consistent with pilot.py:507 requiring `Active`, and with the fake always returning `Active` for $LATEST (fake_aws.py:246).

## Task 4: benchmark and cost

- **Medians, ranges, clips/s, $/1,000 clips:** none can be recomputed because there are zero raw records. Every `timing.*` field in all three summary.json files is null/0, which is consistent. None of README, PREFLIGHT or AWS_REHEARSAL reports a measured median, throughput or $/clip.
- **Corpus and batch sizes:** the pilot only ever planned the 1-clip glitch event. The 1/32/256 batch objects exist locally and hash-match their manifests in all 3 runs, but are marked `"not created in the pilot; needs its own approved run"`. No batch reached AWS.
- **Timing boundaries:** client_ms includes the AWS CLI process. handler_ms includes resolve and decode (defect 8), with GPU sync at handler.py:22. billed_ms comes from the CPU log tail only. Warm/cold: `first_in_environment` comes from the handler's invocation counter, and `cold_start_verified` needs Init Duration, so it is always false on GPU. All of this is design only; no data exists.
- **Concurrency:** GPU Min=Max=1 environments with PerExecutionEnvironmentMaxConcurrency 1 was never applied (requires a publish). CPU calls are sequential.
- **setup_seconds:** recomputed from timestamps and they match. Run 1: push 280, cpu_ready 15, teardown_to_verified 14. Run 3: 202, 14, 14. "push" actually spans caps-verified → artifacts-pinned, so it includes log group, SG, role and repo creation.
- **estimated_charges_usd recomputed** (own price parser: g6.xlarge $0.8048/h, LMI management $0.078468/h, IPv4 + EBS-if-billed $0.015959/h, so $0.899227 per instance-hour; window = gpu-clock-start → first verified-no-run-ec2):

| Run | GPU minutes | Reported | Recomputed | Note |
|---|---|---|---|---|
| 9f4b | 0.25 | 0.2 min; $0.0037; other $0.0151 | 0.25 min; $0.0037; other $0.0096 | "other" came from an older summarize formula. The provider was rejected, so actual GPU cost is $0 |
| c66f | 0 | all 0; other $0.0096 | same | no GPU clock |
| 315d | 22.35 | 22.4 min; 1 inst $0.335; 3 inst $1.0049; other $0.0096 | 22.35; $0.335; $1.0049; $0.0096 | **arithmetic matches** |

- **Consistency with what launched:** the 315d figures assume instances billed for the whole 22.35 min. The logs show no observation of any instance. There was no describe-instances between create-capacity-provider (10:42:5x) and teardown, and none was ever published, so `gpu_instances_seen_after_activation: 0` means "never looked", not "zero". Tag-based verification saw nothing at 11:05:12. The run SG deleted on the first try at the end (no DependencyViolation), so no ENI was using it then. If the external CloudTrail note (only DryRun RunInstances) holds, actual GPU EC2 and management cost is about $0. The 1-instance $0.335 and 3-instance $1.0049 are then upper bounds, not estimates of what happened. Actual "other" cost is also far below $0.0096: no Lambda invocations happened, and ECR held about 2.13 GB for about 25 min, roughly $0.0001.
- **One-off vs steady state:** the plan estimate is a flat 30-min × 3-instance window with no separate startup, idle or termination lines. The per-run figure folds them into clock-start → tag-verified-gone, which depends on tags (defect 2) and can exceed the window (defect 5). **No modeled steady-state cost** (warm $/hour or $/1,000 clips) exists anywhere.
- **Claims vs evidence:**
  - README:45 "≤ $0.4592" is stale. Runs 2 and 3 were authorized at $1.3584.
  - README:46 "recover … stops GPU billing" is unverified; no GPU instance was ever observed.
  - README:51, watchdog fires without the process: **partly supported.** In run 3 both schedules no longer existed at teardown (11:05:00–01, ResourceNotFound, consistent with ActionAfterCompletion=DELETE after firing), and the GPU function was `Deleting` at the last poll, after the 11:04:39 delete time. deleteFunction via Scheduler is therefore evidenced once. The deactivate action's effect is not evidenced: it targeted `$LATEST.PUBLISHED` (request 024/025) while no version existed.
  - README:59 "CuPy/GPU path has not run yet" is **still true**.
  - PREFLIGHT:86: "8 rejected, 12 accepted" is supported by probe.json. "4 rejected" is supported only by an unsaved CloudTrail lookup. "Expected ≈$0.46 if one instance" has no instance-count evidence.
  - PREFLIGHT "Publishing a GPU version launches an instance": never reached.
- **Crossover / speedup:** not establishable. There are zero CPU and zero GPU measurements. The data supports only these conclusions:
  1. The CPU image deploys and version 1 is Active about 14–15 s after push (2 runs).
  2. A g6.xlarge LMI provider with MaxVCpuCount 12 is accepted and Active within one poll in us-east-2 (run 3 + probe). MaxVCpuCount 8 is rejected.
  3. With this pilot's wait-for-`Active`-before-publish sequence, the GPU function did not become invocable within about 22 min.
  4. Run start to GPU clock takes about 4 min (images, roles, CPU).
  5. Manifest-scoped cleanup completed in all three runs.

## Task 5 addition: termination and residual evidence (logs only)

| Run | GPU capacity existed? | EC2 evidence | Residuals per manifest |
|---|---|---|---|
| 9f4b | No: CreateCapacityProvider rejected; recover's delete got ResourceNotFound (errors.log 04:53:10) | verify (tag filter) 04:51:16 and 04:53:12: no run-tagged instances, volumes, ENIs or EIPs. Instances are impossible without a provider | all 11 created resources `deleted`; fn-gpu `planned`. First teardown clean=False (parser bug), recover clean=True |
| c66f | No: provider `planned` | no EC2 check needed or done (pilot.py:792-793) | log groups, SG `sg-REDACTED`, 2 roles and the repo (with the pushed CPU image) deleted by recover 09:21:50–09:22:01; the rest `planned` |
| 315d | Provider and $LATEST GPU function, about 10:42:5x → 11:05 | The only EC2 check is post-teardown, tag-based (requests 173–176, filter `tag:canarytape:run-id`, states pending → shutting-down): empty at 11:05:12. SG `sg-REDACTED` deleted first try at about 11:05:15, so no ENI remained in it. **Nothing local shows whether any instance ran 10:42–11:05.** Untagged instances are not checked (defect 2) | all 12 `deleted`; provider and fn-gpu deletes succeeded first try; schedules already gone (fired) |

Suggested live-sweep checks:
- CloudTrail RunInstances/TerminateInstances 10:40–11:10Z.
- Any g6.* instance in us-east-2 regardless of tags.
- ENIs referencing sg-REDACTED, sg-REDACTED or sg-REDACTED.
- `lambda list-capacity-providers`.
- ECR repos, log groups and schedules matching `ct-20261210-*`.
- IAM roles `ct-20261210-*`.
- Cost Explorer EC2 g6 and LMI usage for 2026-12-10.

## Additional defects from the run audit

17. **Medium.** The GPU readiness gate waits for `$LATEST` `State == Active` before publishing (pilot.py:507-512, 571). Run 3 burned the whole 22-min window in 125 polls. The fake returns Active (fake_aws.py:246), so pilot_check could not catch it.
18. **Medium.** API responses are not persisted, only request params (pilot.py:299-324). State/StateReason during the wait, describe-instances results and create responses are lost, so the run 3 failure cannot be diagnosed from runs/.
19. **Low/Medium.** No orchestration code revision (pilot.py hash) is recorded in manifest or summary. Runs 1 and 2 ran older code, detectable only from output shape and mtimes.
20. **Low/Medium.** `gpu_instances_seen_after_activation: 0` and the 22.4-min billable figure in run 3 look like observations but none was made during the window.
21. **Low.** Run 1's error was logged as `AwsError: Type: User` (old parser, since fixed). The real rejection reason is not in the run directory.
22. **Low.** probe_provider.py retries only "role" errors, so SG propagation consumed both MaxVCpuCount=4 cases (probe.json).
23. **Process.** Run 3's authorization.txt records the owner's reply "can you retry?" as the authorization for up to $1.3584. It is worth confirming that this meets the "explicit OK" rule.

## Live AWS evidence gathered by the main session (read-only, 2026-12-10)
- 11:01:16Z `aws lambda get-function-configuration --function-name ct-20261210-092330-315d-gpu`: State=ActiveNonInvocable, LastUpdateStatus=Successful (unpublished LMI function; pilot.py:507 waits for Active). Not saved in runs/ because pilot.py stores requests only.
- 11:01:36Z `describe-instances` filter instance-type g6.*: none.
- 11:05:46Z sweep: 0 ct- functions, 0 capacity providers, 0 ct- ECR repos, 0 ct- IAM roles, 0 /aws/lambda/ct- log groups, 0 ct- schedules, 0 ct-* SGs, 0 non-terminated G/VT instances, 0 available EBS volumes, 0 EIPs, 0 NAT gateways.
- `describe-instances` filter instance-type g* (any state, incl. terminated, which stay listed ~1 h): 0.
- CloudTrail RunInstances since 2026-12-10T00:00Z: 3 events, all errorCode Client.DryRunOperation by scaler.lambda.amazonaws.com, g6.xlarge (10:42:53Z run 3 provider create; 05:11:50Z/05:11:53Z probe). No GPU instance has ever launched → GPU charge ≈ $0; summary.json $1.0049 is an upper bound, not an observation. Billing not reconciled (Cost Explorer: $0.01/request, ~24 h lag, daily granularity).
