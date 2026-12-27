# ST-AI-2026-A2-Group14-PhaseCert

PhaseCert studies mixed-precision LLM quantization on a CPU. PhaseCert-DE uses a custom discrete Differential Evolution search to minimize a TRAIN KL proxy under a packed-byte cap. SciPy/HiGHS is the independent exact reference for the surrogate and drove the original P1–P5 sign-off. PhaseCert computes byte and quality costs, packs verified maps and checks observed memory feasibility. M1 and M2 profiled matrix-type × depth-group units and reported one-sided bounds on benchmark means. M3 compared two orderings of paired unit changes using request-level latency means for acceptance. That run found no latency-feasible repair within its budget. Held-out P6 remains pending.

## Group Member Roster & Contribution Matrix

| No. | Full Student Name | Student ID | Assigned Task / Focus Area | Contrib. (%) |
| --- | --- | --- | --- | --- |
| 1 | Betanya Addisalem | UGR/8996/15 | Prepared the pinned Windows setup and dataset loaders, verified the original and expanded validation panels | 20% |
| 2 | Bethlehem Woldekidan | UGR/1866/15 | Measured CPU timing, resident memory and process commit, and verified the packed OpenVINO GPTQ backend. | 20% |
| 3 | Meron Sisay | UGR/0752/15 | Built the custom discrete DE allocator and the independent MILP comparator, and verified the activation-sensitivity control, packing and memory acceptance logic. | 20% |
| 4 | Tsega Ephrem | UGR/7925/15 | Verified the profiling and run provenance and the 588 profile records, and prepared the 840 prospective optimizer traces. | 20% |
| 5 | Tselot Million | UGR/0522/15 | Verified the matched-size KL ablation, paired statistics, three-budget and robustness results and Q5_K diagnostics, and reconciled the evidence with the paper's tables. | 20% |

## Setup on Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = (Join-Path $PWD 'src')
$release = & .\tools\install_runtime.ps1 -Build b12900
.\.venv\Scripts\python.exe tools/prepare.py $release
.\.venv\Scripts\python.exe src/validate_config.py
```

`-Build b12900` reproduces the M1 release. Omit `-Build` to select the newest official Windows CPU x64 asset. `prepare.py` checks the runtime flags, invokes the installed Hugging Face `hf download` CLI for the FP16 model, assembles WikiText-2 from the Parquet rows, and writes `configs/phasecert.json`. The config pins the input revisions for subsequent setup runs. A verified local model is reused. For a stalled Xet transfer, set `$env:HF_HUB_DISABLE_XET = '1'` before retrying or use the HTTP range utility with the exact repo, revision and filename.

## Tests and M1

```powershell
$env:PYTHONPATH = (Join-Path $PWD 'src')
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m phasecert.m1
```

The tests use synthetic inputs. Run the foundation commands with the laptop on AC, the system awake and other apps closed. M1 checks all six packs, benchmarks uniform Q4_K with one retry when required, builds 20-chunk FP16 references for TRAIN and TEST, checks TRAIN KL, and benchmarks the remaining foundation maps if the gates pass. Use `--pack-only` to finish the untimed checks before preparing the laptop. Use `--resume` to continue from a completed packing checkpoint or an interrupted run with a completed packing gate. The evidence and manifest are under `runs/evidence/` and `runs/manifests/`. Raw outputs are under `runs/raw/m1-foundation/`.

## M2 profiling

```powershell
$env:PYTHONPATH = (Join-Path $PWD 'src')
.\.venv\Scripts\python.exe -m phasecert.m2
```

Run on AC with other apps closed. Repeat the same command to resume verified checkpoints. `--through 0` stops after the measurement gate. `--summarize` regenerates the CSV, evidence and M2 paper section from saved results. Raw M2 logs and independent receipts are under `runs/raw/m2/`. The timed phases use `--load-mode none`, the no-mmap syntax of b12900. The full run includes 42 scheduled timing visits and 87 new TRAIN quality measurements, with packing and timing in separate windows.

## P1–P5 block-wise acceptance

```powershell
$env:PYTHONPATH = (Join-Path $PWD 'src')
.\.venv\Scripts\python.exe -m phasecert.block_acceptance
.\.venv\Scripts\python.exe -m phasecert.block_report
.\.venv\Scripts\python.exe -m phasecert.block_report --verify-evidence-only
```

The evidence-only replay verifies the archived tables and raw measurements after the original comparison table moved out of the current manuscript. Use the report writer only when regenerating that original manuscript section.

The block configuration gives each of the 28 transformer blocks an independent Q4_K, Q5_K, Q6_K or Q8_0 assignment across its seven eligible matrices. The packer uses pure, data-free quantization. Fixed tensors retain their recorded formats. The allocator uses isolated whole-block WikiText-2 TRAIN KL profiles from a uniform Q8_0 base. The legacy configuration remains available for the M1–M3 allocation layout. Repeat the command after an interruption to resume verified measurements. The configurations, manifest, paper comparison and raw receipts use the run name `p1-p5-blocks`.

This acceptance run selects a mixed GGUF on measured peak commit and actual packed size. Request latency and TRAIN perplexity describe its development comparison. The finalizer rechecks the selected file, tensor readback and raw visits before any eligible handoff, including resume. A repair winner also needs the applicable latency, repeatability and TRAIN quality gates. The original M3 records remain historical evidence. Their receipts predate the current run and map binding, so the current runner treats them as read-only and never promotes a historical map ID.

## PhaseCert-DE CPU study

```powershell
$env:PYTHONPATH = (Join-Path $PWD 'src')
.\.venv\Scripts\python.exe -B -m phasecert.cpu_de_study
.\.venv\Scripts\python.exe -B -m phasecert.cpu_de_study --verify
.\.venv\Scripts\python.exe -B -m phasecert.cpu_de_report
```

The optimizer study verifies the 84 archived TRAIN profiles for draw 2026121201. It runs 30 distinct optimizer seeds per stochastic arm at the same encoded-byte cap and records the MILP optimum separately. Each stochastic run scores 32 initial proposals and 100 generations of 32 trials. No model inference is needed. Results and the comparison settings are in `runs/manifests/cpu-de-optimizer.json`.

The later `phasecert.cpu_calibration deploy-de` command uses the predeclared first optimizer seed, the existing packing and request runtime, and the CPU study's 1,600 MB working-set threshold. It requires AC power and the pinned local artifacts. It collects deployment and independent memory-ablation receipts under a new run ID. For additional calibration draws, the existing `phasecert.cpu_study_batch --execute-random-draws 3 --phasecert-de` command shares verified profile assembly and holds the DE seed fixed across draws. These commands perform hardware measurements.

The final study uses draws 2026121201–2026121203. The old fixed TRAIN prefix is descriptive. Run the calibration batch before scoring validation artifacts. Repeat an interrupted command to recover verified receipts.
After a lid-triggered standby exhausts the KL retry allowance, use `--recover-standby` with the same draw batch once the lid is open and AC is connected. It preserves both rejected receipts and opens one recovery slot for the exact interrupted KL score.

```powershell
.\.venv\Scripts\python.exe -B -m phasecert.cpu_de_final --freeze
.\.venv\Scripts\python.exe -B -m phasecert.cpu_study_batch --execute-random-draws 3 --phasecert-de
.\.venv\Scripts\python.exe -B -m phasecert.cpu_study_validation --phasecert-de-final
.\.venv\Scripts\python.exe -B -m phasecert.cpu_study_validation --phasecert-de-final --verify-only
.\.venv\Scripts\python.exe -B -m phasecert.cpu_de_final --verify
```

The final receipt verifier checks the raw process decision, packed artifact, and frozen workload. Running `phasecert.cpu_de_final` without a flag writes new `cpu-de-final-verified` artifacts while preserving the original report. Its optional `--update-paper` adds one reproducibility link to the existing Open Science section. It can be rerun without inserting a duplicate section.

### Corrective CPU study

The corrective run reuses the three saved calibration profiles, applies the frozen development-calibrated soft penalty and PhaseCert-DE to separate candidate searches, and runs paired fresh CPU visits. The Windows live-ceiling probe has its own manifest. Its configured maximum did not act as an exact bound on the reported lifetime peak, so the common-budget results use post-measurement acceptance. A completed over-cap run remains an infeasible reference.

```powershell
.\.venv\Scripts\python.exe -B -m phasecert.cpu_corrective verify
.\.venv\Scripts\python.exe -B tools/evaluate_cpu_gptq_packed.py --backend aten --stage parity --verify-only
.\.venv\Scripts\python.exe -B tools/evaluate_cpu_gptq_packed.py --backend openvino --verify-only
.\.venv\Scripts\python.exe -B -m phasecert.cpu_corrective_report --verify
```

The corrective protocol is recorded in `runs/manifests/cpu-de-corrective-plan.json`. To resume saved native work, use `phasecert.cpu_corrective all` before the frozen deadline. Packed vendor stages have separate receipts. The OpenVINO 2025.4.1 wheel belongs under `runs/raw/cpu-gptq-packed/openvino-deps`. The vendor checkpoint and the Torch CPU environment are the ones pinned by the original GPTQ run. `phasecert.cpu_corrective_report --update-paper` updates only its marked corrective section.

For CPU GPTQ, the pinned vendor snapshot and CPU Torch environment must pass their own verification. The checkpoint-only fetcher preserves verified HTTP ranges. The historical Torch evaluator reconstructs FP32 weights. The corrective OpenVINO evaluator preserves the original GPTQ codes, verifies compressed AVX-512 dispatch and parity, and keeps independent post-exit memory receipts. Both vendor paths record in-process latency separately from the native llama-server measurements.

When the Windows virtual environment launches a separate Python worker, attach `tools/capture_process_peak.py WORKER_PID LAUNCHER_PID DEPLOYMENT_STDOUT` using the project environment while the deployment stage is active. Identify the leaf `--worker ... deployment` process and its Python launcher. The final report binds the worker's lifetime counters to the deployment stdout checksum before classifying it against the cap. Launcher counters remain in the raw manifest for provenance.

### Prospective seven-draw CPU study

The fixed schedule, cost model, and analysis rules are in [the prospective protocol](runs/evidence/cpu-de-prospective-plan.md). It reuses the corrected PhaseCert-DE and competitive ablation. Each batch shares one verified profile GGUF across its fresh TRAIN draws. The runner keeps raw receipts and calibration references. It archives a newly packed candidate only after its saved outcomes and exact reconstruction from the pinned uniform sources are verified.

`dry-run` checks the frozen source hashes and tokenizer-only receipts. `preflight` checks the seven disjoint TRAIN samples with the pinned tokenizer. These commands perform tokenization and verification. The following `run` commands are for the three future overnight sessions.

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -B -m phasecert.cpu_prospective dry-run
.\.venv\Scripts\python.exe -B -m phasecert.cpu_prospective run --night 1
.\.venv\Scripts\python.exe -B -m phasecert.cpu_prospective run --night 2
.\.venv\Scripts\python.exe -B -m phasecert.cpu_prospective run --night 3
.\.venv\Scripts\python.exe -B -m phasecert.cpu_prospective analyze
```

Reissue the same night command to resume within its original deadline. A later night finishes pending earlier batches before its own. Use `--recover-standby` on the applicable night command for the documented case of two standby-invalid profile receipts. An interrupted or missing draw stays explicit. The analysis releases inferential results once all seven draws resolve or the third night expires.