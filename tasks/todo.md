# Stage: CPU adapter + shared NumPy/CuPy batch path (no AWS)

Source kit: ~/Documents/Codex/2026-12-07/re/work/audio-kit (copied here unchanged first; original untouched).

- [x] Inspect detector.py, handler.py, fixtures.py, rehearse.py, Dockerfile, .dockerignore, fixtures; run original rehearsal (passes)
- [x] detector.py: shared `scan()` core (clips × windows × 800, one H2D/D2H), exact int64 energy for RMS threshold, float64 + host-built symmetric Hann, lowest-bin tie rule; `read_pcm()` used by both paths; `run()` dispatch
- [x] Bounds: ≤256 clips, ≤16 KiB decoded per clip (encoded length checked before decode), id charset/length, duplicate ids
- [x] cpu_handler.py (NumPy only); handler.py stays the CuPy adapter
- [x] fixtures.py: byte-identical clean/glitch/shifted, new quiet.wav, seeded 256-clip input + separate manifest
- [x] rehearse.py: single offline verification (fixtures, quiet, renamed, tie, seed reproducibility, batch 1/32/256 id mapping, single-vs-batch, malformed, bounds, no payload in output, versions/backend)
- [x] README (short) + AWS walkthrough moved to AWS_REHEARSAL.md; requirements.txt
- [x] Run verification, record output

## Review
- `rehearse.py` PASS on NumPy/CPU (Python 3.12.14, NumPy 2.2.6). CuPy missing, so the GPU path was not run.
- Deliberate breakage checks were caught: highest-bin tie rule, reversed batch results, `<=` quiet threshold.

# Stage: read-only AWS preflight + offline price model
- [x] Credential chain inspected: no profiles or creds. Blocked on owner `aws login`.
- [x] Price files refreshed into `prices/`; cost model in PREFLIGHT.md
- [x] Local builder (none) and disk (404 GiB) checked; base image 1.88 GB linux/amd64
- [x] Authenticated checks (STS, quota 24, offerings az1-3, subnets, roles, ECR) run 2026-12-09 on profile `default`
- [x] Owner confirmed account [account redacted] is personal (2026-12-09); run-owned SG with no inbound rules (default SG has SSH open)
- [x] Teardown deletes operator role + SG only after run EC2 verified gone (mutation-tested)
- [x] Runbook gates: caps recheck, amd64 + all-source-hash artifact check, clip ID/hash, detector revision, handler_ms after GPU sync,
      cold-start evidence, per-pair parity, invocation deadline, no CLI retries (throttle = stop), instance launch time, EIP check, summary.json
- [x] pilot_check.py PASS: 10 scenarios (+ parity mismatch, throttle, no quota); images rebuilt (one transient QEMU segfault, 3/3 reruns clean)
- [x] Re-planned ct-20261210-044201-9f4b (old unexecuted plan removed); identity/quota/clean slate reconfirmed read-only; dry run PASS
- [x] Paid run ct-20261210-044201-9f4b authorized 2026-12-10T04:45Z; FAIL at create-capacity-provider (04:51:02): InvalidParameterValueException "requested maximum vCPU count 4 is below the recommended minimum" (CloudTrail). No provider, no GPU instance; recover verified clean; est. < $0.02
- [x] Fixed: CLI 2.43 multi-line errors (code parsed from full stderr, errors.log kept); fake mimics format (mutation-tested); teardown/recover rewrite summary.json
- [x] $0 probe ct-probe-20261210-051137 (provider only, no function): MaxVCpuCount 8 rejected, 12 accepted, 1 or 3 subnets; cleanup verified
- [x] Corrected: MaxVCpuCount=12 (AWS floor, <= 3 x g6.xlarge) + GPU version scaling Min=Max=1 right after publish; caps need 12 vCPUs; estimate x3
- [x] Planned ct-20261210-051406-c66f (<= $1.3584 upper bound); dry run PASS
- [x] Paid retry ct-20261210-051406-c66f authorized 09:13Z; FAIL pre-GPU: docker push lost TCP to ECR, then teardown could not reach STS (local network drop). recover verified clean (6 free resources); ~$0
- [x] Fixed: push retries x3 (resumes layers), CLI calls retry dropped connections (~1 min, never invoke), teardown waits ~10 min for STS; net-flap scenario added (11 scenarios PASS)
- [x] Re-planned ct-20261210-092330-315d (<= $1.3584); AWS sweep empty; dry run PASS
- [x] Paid retry of ct-20261210-092330-315d (authorized 10:38Z): FAIL at GPU readiness. pilot.py:507 waits for State=Active, but an unpublished LMI function stays ActiveNonInvocable; watchdog deleted it at 11:04Z, teardown clean=True. CloudTrail: only Lambda-scaler DryRun RunInstances; no GPU instance ever launched. Fix pending (verification says leave implementation untouched).

# Stage: dry-run-by-default deploy/run/teardown (local validation only)
- [x] GPU settings checked against the current LMI GPU guide and the CLI 2.43.2 API model
- [x] Base images pinned by digest (cupy:cuda ad7ba3e2…, python:3.12 amd64 e5fa8e8f…); deployed images pinned by ECR digest at push
- [x] pilot.py plan/build/run/teardown/recover; manifest records planned ids before creation; watchdog via EventBridge Scheduler
- [x] s3_event.py: hash-checked S3 batch events (later batch study); per-batch objects and hashes written at plan time
- [x] pilot_check.py PASS: 5 scenarios + static checks + 281 CLI calls through the real CLI's offline validator
- [x] Installed colima 0.10.3 + docker 29.10.1 + buildx 0.39.1 (QEMU amd64 emulation); `pilot.py build` PASS for both images

## Independent verification (runbook 6, started 2026-12-10 10:45Z)
- [x] Record checkout identity (no git → sha256 manifest)
- [x] 1. Detector on fixtures + independent unseen WAV (200–300 ms @ 3 kHz), quiet window, malformed WAV
- [x] 2. CPU batch parity at 1/32/256 + shuffled; GPU path code inspection (execution parity UNVERIFIED until run evidence)
- [x] 3. Audit pilot run evidence (hash, version, request ID, result, timing, CUDA device, FunctionError, 6 calls/backend)
- [x] 4. Recompute timing/cost from raw records; one-off vs modeled steady state
- [x] 5. Cleanup/limits review, EC2 termination evidence, README reproducibility
- [x] Three verdicts with evidence + smallest next action
- Result: see tasks/verification-2026-12-10.md. Verdicts: paid-pilot readiness FAIL, CPU/GPU parity UNVERIFIED, performance claims FAIL.

## Fixes from verification (2026-12-10 19:1xZ)
- [x] GPU readiness: unpublished LMI `$LATEST` may be `ActiveNonInvocable`; publish then require the version `Active` (pilot.py ready/function_state). Fake returns ActiveNonInvocable.
- [x] Teardown keeps watchdog schedules + role (with operator role, SG) until the GPU function and provider are deleted and EC2 is verified gone. New fault `gpu-delete-fails` + scenario.
- [x] AWS replies saved as `requests/NNN-*.response.json`, account masked, ECR password never saved.
- [x] README cost cell: <= $1.3584 (3 x g6.xlarge), ~$0.46 with one.
- [x] pilot_check PASS (12 scenarios, 692 CLI calls valid). Each fix reverted alone → pilot_check does not pass (mutants detected).
- [x] New plan ct-20261210-191150-7f02 (same settings, estimate $1.3584); dry run PASS.
- [x] Paid run of ct-20261210-191150-7f02 (authorized 20:10Z): FAIL at GPU publish. `--publish-to LATEST_PUBLISHED` returns Version "$LATEST.PUBLISHED" (saved response 036), pilot planned "1". Teardown clean=True; no g* instance in any state; CloudTrail only the Lambda-scaler DryRun RunInstances (20:14:44Z). Cost ≈ $0.
- [x] Fix: GPU uses a plain numbered publish (AWS getting-started), waits Active, then sets Min/Max 1 and waits again; watchdog targets version "1"; fake returns "$LATEST.PUBLISHED" for PublishTo and the watchdog fails on an unknown qualifier. AWS_REHEARSAL waiter → function-updated-v2. pilot_check PASS; 5/5 single-fix reverts detected.
- [x] New plan ct-20261210-202216-f22c ($1.3584), dry run PASS.
- [x] Paid run of ct-20261210-202216-f22c: authorized 22:47Z ("yes", runs/…/authorization.txt). **PASS**: 6/6 CPU/GPU pairs match (CuPy/CUDA on NVIDIA L4, qualifier 1), 12 calls, 0 retries/throttles. 1× g6.xlarge i-06451517bc0e51031 running 22:53:44–22:57:39Z (CloudTrail). Est. ≈ $0.07 list (EC2 $0.053 + LMI fee $0.005 + other ≤ $0.010) vs $1.3584 authorized.
- [x] Post-run sweep found what the pilot's own check missed: (a) LMI EC2 is `HiddenByDefault`, so the tag-filtered describe calls saw nothing and `verified-no-run-ec2` passed blind; (b) AWS-made log group `/aws/lambda/capacity-provider/<run>-gpu-cp` left behind. Saved its 16 events to runs/…/logs/, deleted it. Re-sweep: zero ct- resources; instance terminated (by id and `--include-managed-resources`).
- [x] Fix: `IncludeManagedResources` on every describe-instances/volumes/ENIs call; provider log group recorded in manifest and deleted in teardown; fake hides managed EC2 and terminates an instance only after a caller saw it. pilot_check PASS (13); 3/3 mutation reverts caught.
- [ ] Batch study (runbook 5): see "Next stage" at the end. Not started.
- Closed 2026-12-11: missed mutants, SIGTERM during teardown, SIGHUP. Still true by design: the instance limit is 3 (AWS floor), and teardown waits can run past the window.

## Independent verification 2 + completeness check (runbook 6 re-run, 2026-12-11, after the passing pilot)
- [x] Checkout identity (no git; sha256 of 35 files before/after: unchanged), clean-environment rebuild from README
- [x] 1. Detector on unseen audio (own WAV writer), quiet window, malformed WAV
- [x] 2. CPU batch 1/32/256 vs single clip, 4 input orders, 2 corpora; GPU path inspection (stub CuPy = simulated)
- [x] 3. Pilot ct-20261210-202216-f22c: 12/12 records audited against responses and CloudWatch logs
- [x] 4. Medians/ranges/clips per second/$ per 1,000 clips recomputed from raw records
- [x] 5. Cleanup code review, 14 mutants on scratch copies, read-only AWS sweep + CloudTrail
- Verdicts: paid pilot PASS (done; cleanup confirmed by sweep + CloudTrail), CPU/GPU parity PASS for the pilot's one clip (batch 32/256 on GPU UNVERIFIED), performance claims FAIL (no batch study).
- Fixed 2026-12-11 (user: "verify it and make it better"); detector, handlers, fixtures and images untouched:
  - [x] fake_aws.py: kill/term faults match request parameters, never file paths (pilot_check passes from a "-gpu" path)
  - [x] pilot_check.py: 4 new scenarios (wrong instance type, CPU fallback, GPU instance already running, SIGTERM during teardown), watchdog payload check, direct checks of the stop time and the ownership guard, decoy security group in the fake
  - [x] mutants.py (new): 15 single-rule breaks of pilot.py, 15/15 detected (was 5/14)
  - [x] pilot.py: raw StatusCode/FunctionError saved per call; SIGHUP handled; SIGTERM/SIGHUP ignored once teardown starts; provider log group deleted last (after EC2 is verified gone)
  - [x] Docs: README status + detector limits, AWS_REHEARSAL.md (MaxVCpuCount 12, numbered publish, hidden instances, provider log group), PREFLIGHT.md pilot update
  - [x] Re-verified on a fresh copy in a "-gpu" path: rehearse PASS, own unseen-audio tests 13/13, batch 24/24 comparisons, pilot_check PASS (18 lines), AWS sweep empty at 05:36Z
- Still open:
  - [ ] pilot.py changes above are simulator-verified only; first real use is the next paid run
  - [ ] Bill not reconciled (Cost Explorer API costs $0.01 per request). Article draft: done, see the end of this file
  - [x] Before sharing: runs/ kept out of git; account and network IDs redacted in PREFLIGHT.md and tasks/ (2026-12-11)

## Next stage: batch study (runbook 5) - built and tested offline 2026-12-11 (owner go-ahead: "do 1"); paid run needs its own authorization
- [x] Handlers report S3 read time and detector time separately (rebuild both images)
- [x] pilot.py plan --study: run-named bucket, 3 batch objects, s3:GetObject on that bucket only, bucket in the manifest and teardown
- [x] Study phase after the pilot pairs: per size 1/32/256 one warm-up call and 5 measured pairs per backend, alternating order, every clip checked against fixtures/batch_manifest.json
- [x] Summary: individual samples, median, range, clips per second, one-off and modeled cost per 1,000 clips, Lambda-reported duration from the saved logs
- [x] fake_aws.py S3 + pilot_check scenarios + mutants for the new rules
- Preliminary estimate (from the pilot, not from code): about $0.10 list for one g6.xlarge for 5 to 6 minutes; upper bound unchanged at about $1.36 (3 instances, 30-minute window)

## Article draft for the Serverless 4x4 submission (2026-12-11, from the pasted brief)
- [x] Re-read the four AWS docs pages and the pricing pages for the CPU-vs-GPU section
- [x] Save the instance launch/terminate events from CloudTrail next to the run (read-only lookup)
- [x] article/share.py: redacted copy of the run evidence in article/evidence/ (no account, subnet, SG or VPC IDs)
- [x] article/table.py: recompute every number in the draft from that copy and fail if the draft disagrees
- [x] article/draft.md: clips and question first, CPU vs GPU, results table, conditions, cost, reproduce, review notes
- [x] Check: identifiers scan, table.py passes, links resolve
- Review: draft delivered for review, nothing published. Batch rows 32/256 are unverified and the price/performance conclusion is pending.
- Finding: the GPU one-off cost is now a range, $0.0577 (235 s, running only) to $0.1568 (639 s, until teardown finished). EC2 docs say shutting-down is not billed; the Lambda scaling page says charges continue until termination completes. Earlier reports used only the 235 s figure.
- [ ] Owner: read the bill for 2026-12-10 to settle the range; decide where the article is published (audio embed)

## GitHub repo (2026-12-11, owner asked: personal account, commits from Wednesday)
- [x] Private repo varad-more/canarytape; no git history existed, so commits are rebuilt from file modification times (Wed 2026-12-09 to Thu 2026-12-10, PST). A file edited on Thursday appears only in Thursday's commit; its Wednesday version was not kept.
- [x] Not in git: runs/ (account ID, raw AWS responses), .venv/, __pycache__/
- [x] Account digits and VPC/subnet/IGW/SG IDs redacted in PREFLIGHT.md and tasks/ before the first commit, so no commit contains them
- [x] Check: history scanned for the account ID and 17-hex network IDs; fresh clone runs article/table.py

## Submission polish + improvements (2026-12-11, owner: "do 1,2 4-6, skip github actions"; then README, description, single-page HTML)
- [x] 1/5/6 Batch-study runner, offline at $0: one GPU window for all sizes, GPU function deleted first right after the last call, every clip of 1/32/256 checked against the ground truth on both backends. Estimate: expected $0.2220 (1 x g6.xlarge, ~13.6 min), upper bound $1.3665 (3 instances, 30 min)
- [x] 1 Paid batch-study run ct-20261211-213643-f0e7 (owner: "ya do it", 2026-12-11 ~21:35Z; personal account, us-east-2, expected $0.22, cap $1.37): PASS. 6 pilot pairs + 5 warm pairs at 1/32/256, 1,740 clips per backend all match the ground truth, no throttles/retries/invalid input. Cleanup verified by the run and by an independent read-only sweep (21:55:48Z). GPU instance 218 s launch->terminate (CloudTrail)
- [x] 2 Bill (one Cost Explorer request, $0.01, owner OK): 2026-12-10 g6.xlarge 0.063611 h = 229 s, management fee same hours; GPU $0.0562 billed. Shutdown is not billed; the article's range is replaced by the billed figure ($9.36 per 1,000 clips). Saved as runs/ct-20261210-202216-f22c/bill-2026-12-10.json
- [x] 4 Clips under neutral names: article/clip-a.wav, clip-b.wav (copies of fixtures/clean.wav, glitch.wav); table.py checks the bytes
- [x] README rewritten (results at a glance, quick start, AWS workflow, testing, layout, limitations); GitHub description and topics set
- [x] docs/index.html: single self-contained page (audio embedded, inline SVG, no scripts); table.py checks every table cell, quoted number and warm sample on it; rendered light/dark/desktop/390 px
- [x] Checks (venv Python): rehearse.py PASS; pilot_check.py PASS, 20 scenarios + 1,400 CLI calls validated; table.py exit 0
- [x] mutants.py now requires the unmodified copy to pass first (a run without NumPy had reported 21/21 caught because the baseline itself failed)
- [x] Commit and push

## Batch study results into the write-up (2026-12-11)
- [x] share.py: both runs shared, incl. responses/ and bill-*.json; request IDs ending in 12 digits no longer trip the account check
- [x] table.py recomputes the study tables and conclusions, re-checks all 3,468 returned clips against the ground truth and the S3 objects against the corpus, and checks the pilot's CPU usage against the bill
- [x] draft.md, docs/index.html (new "where the handler time goes" chart), README results at a glance
- Result: GPU clearly faster in detector time from 32 clips and in handler time (incl. S3 read) at 256; end to end only by a 0.1 ms range gap at 256 (not counted as clear); never cheaper (always busy at 256: GPU 3.5x the CPU)
- [x] 2026-12-11 bill (one Cost Explorer request, $0.01; owner: "add license, and everything", 2026-12-13): g6.xlarge 0.058889 h = 212 s vs 218 s launch->terminate in CloudTrail; GPU $0.0520 billed ($0.030 per 1,000 clips). CloudTrail: the study's instance is the only g6.xlarge launched that day. Bill's Lambda GB-s 5.536 = the run's 2,768 ms x 2 GB. S3/ECR storage rows left out (grouped by usage type they mix with other storage in the account)
- [ ] Optional repeat at 256 with more pairs to settle end to end: new paid run, needs its own authorization

## Release (2026-12-13)
- [x] MIT LICENSE, README License section, page footer links the repo
- [x] Draft/README/page wording updated for a public repo
- [x] Full-history scan of all 11 commits: 0 account IDs, last-four forms, network IDs, keys, ARNs/ECR URIs with accounts, work-email traces; every commit is the personal identity. Pushed b364bda; repo made PUBLIC 2026-12-13; GitHub detects MIT; all 23 GitHub links on the page/README return 200 anonymously; anonymous fresh clone: table.py, rehearse.py, pilot_check.py all PASS
