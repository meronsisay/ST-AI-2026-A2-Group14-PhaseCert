# Plan: Experiment 4, Linux

Written on 26 December 2026, after Experiments 1 to 3 and before any Linux memory reading. It adds the exact order and conditions promised in `PLAN.md` and changes no prediction.

- **System:** Ubuntu 24.04 in WSL 2 on the same computer, official Linux build of llama.cpp b12900 (commit 441d04598, the same as the Windows build). Archive SHA-256 `a2030e4080284c345ff31209ca4db1221ff31c3e9fa418a326f5740682d73ed2`.
- **Files:** the saved uniform Q4_K, Q5_K, Q6_K and Q8_0 files. Each hash is checked before every visit.
- **Workload and settings:** the same requests, prompt tokens, context (1,280) and server options as the Windows visits, with 8 threads.
- **Order (12 visits):** q4_k, q5_k, q6_k, q8_0; then q5_k, q6_k, q8_0, q4_k; then q6_k, q8_0, q4_k, q5_k. A fresh process for each. An invalid visit is retried once. Every attempt is kept.
- **Peak:** `VmHWM` from `/proc`, read after the last response. It must agree with `ru_maxrss` within 2 MB. Overhead is `VmHWM` minus file size.
- **Predictions, against Q4_K:** Q8_0 0 MB, Q5_K +3.3 MB, Q6_K +3.3 MB. Each holds if the gap between means is within 1.5 MB. The absolute overhead is not predicted, because Linux counts memory differently.
- **Also recorded:** the CPU library that was loaded and the CPU features in the log.
- **Limits known in advance:** WSL is set to 4 virtual processors here, and that setting was not changed. Eight threads therefore share four processors, so the speeds are much lower and are not compared with Windows. Files are read from the Windows disk. This is a virtual machine on the same processor, not a second computer.
- **Rehearsal:** one Q4_K run tested the code and took 2.5 minutes. It did not read memory. It loaded `libggml-cpu-zen4.so`.
- Nothing starts after 11:49 local time on 26 December. Unfinished visits are reported as not run.
