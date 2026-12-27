# PhaseCert matched CPU RAM pilot

Status **complete**.

The exploratory working-set cap is **1,600,000,000 bytes (1,600 MB)**. It was rounded from the archived Q5_K working-set peak before the pilot. It classifies completed runs after exit.
Windows counters are process-lifetime peaks. Post-exit working set and commit are reported separately. The runs were unconstrained by the reporting cap.

One fresh Windows CPU llama.cpp b12900 process per method, eight generation and batch threads, one slot, no mmap, no GPU layers, context 1,280, batch/microbatch 2,048/512, and F16 KV cache. Two synthetic prompts per workload, two full warm-ups per visit, two measured requests per prompt, and 64 generated tokens per request. The harness checks the signed-off prompt token IDs and settings.
Each workload cell gives client TTFT in ms, client TPOT in ms/token, and mean server decode in tokens/s. Means use four measured requests. MB is decimal.

| Model | Outcome | Peak WS B | Peak WS MB | Peak commit B | Cap headroom B | 128 TTFT / TPOT / tok/s | 1,024 TTFT / TPOT / tok/s | Command | Server s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q5_k | completed within cap | 1,597,542,400.00 | 1,597.54 | 1,655,246,848.00 | 2,457,600.00 | 419.81 / 55.40 / 18.05 | 2,812.39 / 59.09 / 16.92 | 3 | 54.87 |
| phasecert | completed within cap | 1,562,439,680.00 | 1,562.44 | 1,620,033,536.00 | 37,560,320.00 | 440.47 / 55.75 / 17.94 | 3,074.15 / 59.70 / 16.76 | 4 | 56.02 |
| q4_k | completed within cap | 1,430,261,760.00 | 1,430.26 | 1,487,020,032.00 | 169,738,240.00 | 507.96 / 55.08 / 18.39 | 3,938.36 / 55.58 / 18.01 | 5 | 58.85 |
| q8_0 | completed over cap | 2,084,823,040.00 | 2,084.82 | 2,142,679,040.00 | -484,823,040.00 | 969.77 / 65.21 / 15.34 | 7,159.26 / 69.31 / 14.44 | 6 | 86.24 |
| fp16 | completed over cap | 3,747,254,272.00 | 3,747.25 | 3,808,391,168.00 | -2,147,254,272.00 | 1,436.43 / 95.17 / 10.51 | 12,157.15 / 99.34 / 10.07 | 7 | 134.14 |

Total llama-server wall time 390.12 s, including recorded retry time.

Exact artifact paths, hashes, arguments and raw log paths are in the comparison CSV and the run manifest. Failed and invalid attempts retain their separate receipts.
