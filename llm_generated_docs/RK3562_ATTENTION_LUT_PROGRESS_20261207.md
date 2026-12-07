# RK3562 Attention/LUT implementation checkpoint

## Goal and current limit

Goal: RK3562-specific resident QK -> stable softmax/LUT -> PV task chain,
checked against CPU across sequence lengths, masks and numerical boundaries,
with complete call timing. This goal is **not complete**. The generic fused
Attention implementation remains disabled for RK3562. TRM supports the
hardware blocks; the current software lacks a parameterized full DPU reduction
and normalization chain.

## Changes in this worktree

- Added a single-submit, table-once LUT tile-chain API.
- Added hardware probability and chaining acceptance tests, including tails,
  all-masked rows, causal/sparse masks, equal large inputs, and invalid arguments.
- Added opt-in mixed CPU/LUT Attention route; no default change.
- Added cached native Attention benchmark with a scalar FP64 reference and
  causal/sparse/all-masked modes. Timing includes staging, allocation, sync,
  submit/wait, CPU centering and normalization. KV load is outside timing.
- Fixed a benchmark include that referred to another developer's absolute path.
- Earlier uncommitted batched GQA/profiling and Rust CPU/NPU route controls remain.

## Hardware results

Board: adb 02ff53f6bf9eb5cd, RK3562, Linux 6.1.141. NPU 1 GHz read back;
product services absent, NPU idle before tests. No new NPU timeout/reset lines
were found. CPU/DDR were not sampled for this run, so these are diagnostic
comparisons, not publication benchmark figures.

32 LUT/mask combinations pass. Chained output equals sequential tile output
bit for bit. Worst normalized probability L1 error about 0.000235. Raw carrier
relative error near its floor is larger; subtracting +16 and excluding masked
values is required. Tail x<-16 still uses CPU exp in the experimental route.

Whole cached native Attention (14 query heads, 2 KV heads, D=64, Q=1;
10 timed repetitions, profile output enabled; averages, not medians):

| KV length | NPU QK/PV + CPU softmax | NPU QK/PV + mixed LUT softmax |
|---|---:|---:|
|128|0.252 ms|0.951 ms|
|512|0.610 ms|1.672 ms|
|1024|1.095 ms|2.565 ms|
|1912|2.011 ms|4.130 ms|
|2048|2.126 ms|4.322 ms|

These are **not all-CPU versus all-NPU** results. The mixed LUT path is slower.
26 further cached Attention cases passed scalar-reference RMS <=0.002:
Q=1/7/33, K=257, four mask modes, both routes, plus Q=33 K=2048 causal.
Worst observed RMS about 0.00149 in the Q=1 length sweep.

The existing broad stateful suite is not clean: expanded MLA cache equivalence
failed at equal_prefix checks (lines 92 and 94). Absorbed MLA, GQA cache/masks
and GDN cases passed. Do not claim all regressions pass or ready to merge;
these failures still need comparison against the pre-change library.

## Next implementation work

1. Recover or regenerate complete RK3562 vendor row-max/sum/normalize task
   packets. Existing doc has distinguishing registers, not a complete reusable
   emitter. Do not transplant RK3588 register programs.
2. Parameterize and independently verify max/subtract, sum and division for
   exact layouts, masks, padding and all-masked rows.
3. Join QK, softmax and PV without host score/probability round trips; reuse
   command, task and scratch allocations.
4. Re-run real all-CPU Attention baseline and complete model benchmarks only
   after the resident route passes correctness and complete-call timing.
5. Resolve the expanded MLA stateful failures before committing.

Logs: /home/jordan/rk/3562/llm-opt-artifacts-20261207/attention-lut/.
Build: /tmp/rk3562-attention-chain-build (gcc-arm 10.3 aarch64-none-linux-gnu,
RK_NPU_SOC=rk3562). Board staging: /data/local/tmp/attention-chain/.
No commits or pushes performed.
