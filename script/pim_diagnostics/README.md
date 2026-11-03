# Fermat ALU diagnostic

This SDK-only diagnostic isolates the byte-select multiply instructions from
GEMV indexing, DMA input buffers, modular reduction, and batching. It does not
modify or invoke the production benchmark.

Each tasklet executes the exact failing tail register assignment (inputs
`r4,r11`, outputs `r12..r15`) and the unrolled control assignment (inputs
`r11,r12`, outputs `r13..r16`). It stores all four partial products and explicit
source-register readbacks. The host checks every observation using native CPU
arithmetic, prints physical rank/slice/member and per-tasklet/per-opcode error
counts, and returns 1 on a mismatch. The DPU also records counts and first
failures using a shift-and-add reference; the host checks those summaries.

The default is 256 cases beginning at case 32768: A=0x8080 with all
repeated-byte B values. This small range triggers the observed fault. The full
65,792-case space includes all 65,536 pairs of 8-bit operands replicated into
both input bytes, then 256 patterns with distinct bytes and nonzero upper halves. MRAM output occupies approximately 38 MB per DPU at 12
tasklets. The host reads one tasklet at a time; its buffer is about 12 KiB for the
default range or 3 MB for the full range, regardless of DPU count.

```bash
# Compile without allocating or launching a DPU.
bash script/pim_diagnostics/run_alu_probe.sh --build-only

# Short simulator check, including varied high bytes and upper halves.
UPMEM_PROFILE='backend=simulator,chipId=0x42' \
  bash script/pim_diagnostics/run_alu_probe.sh --dpus 1 --first-case 65536 --cases 256

# Known failing device: rank2, slice4, member2 (expected exit status 1).
UPMEM_PROFILE='rankPath=/dev/dpu_rank2' \
  bash script/pim_diagnostics/run_alu_probe.sh --dpus 64
```

Set `PIM_DIAG_OUTPUT` to choose the binary/assembly directory and
`PIM_DIAG_TASKLETS` to rebuild with a different tasklet count (default 12).
`--first-case N --cases N` selects a contiguous range within `[0, 65792)`.
Omitting `UPMEM_PROFILE` uses the SDK default backend. All fields in `RESULT`
are error counts, so a clean run ends with `PASS total_field_errors=0
summary_mismatches=0`. A diagnostic pass rules out faults triggered by these
isolated instruction sequences; it does not establish GEMV correctness.

The runner limits execution to 30 seconds with a 5-second termination grace;
`PIM_DIAG_TIMEOUT` overrides the limit. A timeout is an incomplete diagnostic,
never a pass. Host output is line buffered so progress survives interruption.
The full range requires explicit `--first-case 0 --cases 65792`; an attempted
full run on the faulty rank did not complete before interruption. It has no
validated result.

`build_kernel_variants.py` builds equivalent batch-tail register and instruction
controls. See `src/emvp/pim/BATCH_EXPERIMENT.md` for their measured outcomes.
