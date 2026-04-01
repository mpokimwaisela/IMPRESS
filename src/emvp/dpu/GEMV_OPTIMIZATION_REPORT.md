# UPMEM DPU GEMV Kernel Optimization Report

## Target: Fermat-Prime Modular Dot Product (F_{65537})

**Files:** `dpu/dpu_gemv.c` (production), `dpu/dpu_gemv_profile.c` (profiling)
**Final result:** 684 → 225.3 cycles/MAC (67.1% reduction)

---

## 1. Why Optimization Is Necessary

### The DPU Architecture

UPMEM DPUs are 32-bit in-order processors with barrel-threaded execution
(up to 16 hardware tasklets share a single pipeline). Each tasklet sees
an effective throughput of **one instruction every ~16.1 clock cycles**
because the pipeline round-robins across all 16 tasklets. There is no
branch misprediction penalty (barrel threading absorbs the branch slot),
but every wasted instruction costs 16+ cycles of wall-clock time.

Key hardware constraints:

| Resource | Value |
|---|---|
| Native multiply | 8x8 → 16-bit only |
| General-purpose registers | 24 (r0-r23) |
| WRAM per tasklet | ~4 KB (64 KB / 16) |
| MRAM bandwidth | ~800 MB/s peak |
| Clock | ~350-400 MHz |

A 16x16 multiply requires **four** 8x8 multiplies plus recombination.
A modular multiply over F_{65537} adds reduction on top. The compiler has
no awareness of the Fermat-prime structure, so it cannot exploit any of
the algebraic shortcuts available.

### The DPU Compiler Problem

The DPU toolchain (`dpu-upmem-dpurte-clang`) is an LLVM/Clang-based
cross-compiler targeting a niche ISA. While it produces correct code,
its optimizer has significant deficiencies compared to mature targets
(x86, ARM):

1. **No 16x16 multiply recognition.** The compiler does not fuse four
   8x8 multiplies into an optimized 16x16 sequence. Without manual
   byte-select builtins (`mul_ul_uh`, `mul_uh_ul`, etc.), it emits
   explicit shift-and-mask instructions to extract byte lanes — 11
   instructions instead of the 7 achievable with builtins.

2. **Unnecessary zero-extension (`move.u`).** When accumulating 32-bit
   values into a 64-bit variable, the compiler inserts a `move.u`
   (zero-extend) instruction before every `add`/`addc` pair, even though
   the DPU `addc` instruction supports an immediate operand of `0` that
   makes the zero-extension unnecessary. This adds 1 wasted instruction
   per MAC operation.

3. **Poor register allocation under pressure.** With 24 GPRs and a loop
   that loads 8 values, computes 4 products, and maintains 2 accumulator
   halves plus loop state, the register allocator frequently generates
   redundant `move` instructions to copy pointer values into scratch
   registers before loading clobbers the originals — even when
   alternative register assignments could avoid the copies entirely.

4. **Suboptimal loop control.** For a simple `for (k = 0; k + 3 < N; k += 4)`
   loop, the compiler emits a 5-instruction sequence: compute `k+4`,
   compute `k+7`, copy `k`, compare, branch. A countdown loop
   (`for (; n > 0; n--)`) compiles to just 2 instructions: decrement,
   branch-if-nonzero.

5. **No fused decrement-and-branch.** The DPU ISA supports
   `add rd, ra, imm, nz, target` — a single instruction that decrements
   and branches. The compiler uses this form inconsistently (it appears
   in some code paths but not the hot loop).

These deficiencies compound in a tight inner loop. Each wasted
instruction costs ~16 cycles, and the inner MAC loop executes millions
of times per kernel invocation.

---

## 2. The Optimization Journey

### Phase 0: Baseline (Original Code)

The original kernel used a straightforward implementation:
- Scalar `fermat_mul` per element with **two** `fermat_reduce` calls
  (one inside `fermat_mul`, one to accumulate)
- No unrolling
- Naive 16x16 multiply using explicit shifts and masks (11 instructions)
- No exploitation of value-range statistics

**Result: 684 cycles/MAC**

---

### Phase 1: Single Fermat Reduce

**Insight:** The `fermat_mul` function was calling `fermat_reduce` twice:
once on the raw product, once on the accumulated sum. By adding a bias
of `3p = 196611` before the final subtraction, the intermediate value
stays in `[6, 262147]` — within 32-bit range — so a single
`fermat_reduce` suffices.

**Change:** Rewrote `fermat_mul` to use one `fermat_reduce` instead of
two, with a `3p` bias to keep intermediates non-negative.

**Result: 608 cycles/MAC (−11.1%)**

---

### Phase 2: Lazy Reduction + 4x Unrolling + Pre-Bias

Three changes combined:

1. **Lazy `fermat_mul`:** Since F_{65537} elements are in `[0, 65536]`,
   the high bit (`a >> 16`) is only `1` with probability `1/65537 ≈ 0.0015%`.
   A branch skips the full cross-term computation for the 99.997% fast
   path. DPU barrel threading means branches cost exactly 1 slot
   regardless of taken/not-taken — no misprediction penalty.

2. **4x loop unrolling:** Processes 4 elements per iteration, reducing
   loop overhead per MAC.

3. **Deferred bias:** Accumulated partial products before reducing,
   applying `fermat_reduce` once per chunk instead of per element.

**Result: 460.5 cycles/MAC (−24.3%)**

---

### Phase 3: Byte-Select Multiply Builtins + Fast-Path Branch

**Insight:** The compiler's 16x16 multiply used explicit `>> 8` shifts
and masks to extract byte lanes. The DPU ISA has byte-select multiply
variants (`mul_ul_uh`, `mul_uh_ul`, `mul_uh_uh`) that select the byte
lane as part of the instruction encoding, and `lsl_add` that fuses a
left-shift with an add.

**Change:** Rewrote `dpu_mul_u16_u16` using four byte-select builtins
and two `lsl_add` recombinations:

```c
__builtin_mul_ul_ul_rrr(p00, a, b);   // a[7:0]  * b[7:0]
__builtin_mul_ul_uh_rrr(p01, a, b);   // a[7:0]  * b[15:8]
__builtin_mul_uh_ul_rrr(p10, a, b);   // a[15:8] * b[7:0]
__builtin_mul_uh_uh_rrr(p11, a, b);   // a[15:8] * b[15:8]
cross = p01 + p10;
__builtin_lsl_add_rrri(prod, p00, cross, "8");
__builtin_lsl_add_rrri(prod, prod, p11, "16");
```

**7 instructions** instead of 11 for the 16x16 multiply.

**Result: 291.7 cycles/MAC (−36.7%)**

---

### Phase 4: Pointer Iteration + 64-bit Raw Accumulation + Batch Check

Three micro-architectural optimizations:

1. **Pointer iteration:** Replaced indexed access (`a_ptr[k]`) with
   pointer-based iteration (`*ap++`). On DPU, `lw rd, ra, 0` followed
   by `add ra, ra, 4` is cheaper than computing `base + k*4` each time
   (the ISA has no register+register addressing mode).

2. **64-bit raw product accumulation:** Instead of calling `fermat_reduce`
   on each product before accumulating, we accumulate raw 32-bit products
   into a 64-bit `(acc_lo, acc_hi)` pair and reduce once at the end of
   each column chunk. Mathematically valid because
   `(A + B mod p) mod p = (A + B) mod p`. A 64-bit accumulator can hold
   up to `2^32` products of 32-bit values without overflow; our chunks
   are at most 256 elements.

3. **Batch check:** Instead of checking each element's high bit
   individually, OR all 8 loaded values (4 from A, 4 from B) and test
   once. This amortizes the check to 2 instructions/MAC (7 ORs + 1
   branch over 4 MACs) instead of 2 instructions per element.

**Result: 257.7 cycles/MAC (−11.7%)**

---

### Phase 5: Carry-Chain `ACC64_ADD` Inline Assembly

**Problem:** When accumulating 32-bit products into a split 64-bit
accumulator `(lo, hi)`, the compiler generated:

```asm
move.u  r_tmp, r_product    ; zero-extend to 64-bit (UNNECESSARY)
add     r_lo, r_lo, r_tmp   ; lo += product
addc    r_hi, r_hi, 0       ; hi += carry
```

The `move.u` zero-extension is unnecessary because the `add` instruction
sets the carry flag as a side effect, and `addc rd, ra, 0` adds only
the carry — no zero-extension needed.

**Fix:** Inline assembly macro:

```c
#define ACC64_ADD(lo, hi, val)                                    \
    __asm__("add %0, %0, %2\n\taddc %1, %1, 0"                  \
            : "+r"(lo), "+r"(hi) : "r"(val) :)
```

This eliminates 1 instruction per MAC (4 `move.u` per iteration of 4 MACs).

Named asm operands (`%[lo]`) failed inside a `#define` macro because
the C preprocessor does not substitute macro parameters inside string
literals — the constraint `[lo]` expands to `[acc_lo]` after macro
expansion but the asm string still references `%[lo]`, causing a name
mismatch. Positional operands (`%0`, `%1`, `%2`) work correctly.

**Result: 241.4 cycles/MAC (−6.3%)**

---

### Phase 6: Inline-ASM Loads + Countdown Loop

**Problem:** Assembly analysis of the fast-path inner loop revealed
60 instructions per 4-MAC iteration (15.0 insn/MAC), of which **3 were
redundant register copies** inserted by the register allocator:

```asm
move r13, r4     ; copy bp — r4 gets clobbered by a2 load
move r0,  r3     ; copy ap — r3 gets clobbered by b3 load
move r2,  r1     ; copy k  — compiler used temp for k+4
```

The compiler allocated the same physical registers for pointers (`ap`,
`bp`) and loaded values (`a2`, `b3`). It defended against the collision
with explicit copies at the top of each iteration. Additionally, the
loop-counter management required 5 instructions: compute `k+4`, compute
`k+7`, compare against `chunk_elems`, copy `k`, branch.

**Fix 1 — Inline asm load block with early-clobber constraints:**

```c
uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
__asm__ volatile (
    "lw %2, %0, 0\n\t"
    "lw %3, %0, 4\n\t"
    "lw %4, %0, 8\n\t"
    "lw %5, %0, 12\n\t"
    "lw %6, %1, 0\n\t"
    "lw %7, %1, 4\n\t"
    "lw %8, %1, 8\n\t"
    "lw %9, %1, 12\n\t"
    "add %0, %0, 16\n\t"
    "add %1, %1, 16"
    : "+r"(ap), "+r"(bp),
      "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3),
      "=&r"(b0), "=&r"(b1), "=&r"(b2), "=&r"(b3)
    ::);
```

The `=&r` (early-clobber) constraint tells the register allocator that
outputs `a0`–`b3` are written before inputs `ap`/`bp` are fully consumed
(because the `add` instructions that update `ap`/`bp` come after the
loads). This forces the allocator to put loaded values in different
physical registers from the pointers, eliminating the need for copies.
Pointer advances happen in-place inside the asm block.

**Fix 2 — Countdown loop:**

```c
// Before: for (; k + 3 < chunk_elems; k += 4) { ... }
// After:
uint32_t n4 = chunk_elems >> 2;
for (; n4 > 0; n4--) { ... }
for (uint32_t rem = chunk_elems & 3u; rem > 0; rem--) { ... }
```

Counting down to zero produces:

```asm
add  r6, r6, -1            ; decrement
jneq r6, 0, .loop          ; branch if non-zero
```

**2 instructions** vs the previous 5. The DPU ISA even supports a fused
form (`add r6, r6, -1, nz, .loop`) that would reduce this to 1
instruction, though the compiler only uses it on some code paths.

**Result: 225.3 cycles/MAC (−6.7%)**

---

## 3. Final Assembly Profile

The hot inner loop (fast path, 4 MACs per iteration) now contains
**56 instructions** with zero redundant moves and zero stack spills:

| Category | Instructions | Per MAC |
|---|---|---|
| Loads (`lw` for a0–a3, b0–b3) | 8 | 2.00 |
| Pointer advance (`add ap/bp`) | 2 | 0.50 |
| Batch check (OR chain + branch) | 8 | 2.00 |
| Multiply (4x `mul_*_*`) | 16 | 4.00 |
| Cross-add + recombine (`lsl_add`) | 12 | 3.00 |
| Accumulate (`add` + `addc`) | 8 | 2.00 |
| Loop control (decrement + branch) | 2 | 0.50 |
| **Total** | **56** | **14.00** |

Register allocation in the final version:

| Register | Role |
|---|---|
| r10, r11 | `acc_lo`, `acc_hi` (64-bit accumulator) |
| r12 | `ap` (A-matrix pointer, advanced in-place) |
| r13 | `bp` (B-vector pointer, advanced in-place) |
| r6 | `n4` (countdown loop counter) |
| r19, r20, r1, r17 | `a0`, `a1`, `a2`, `a3` (loaded values) |
| r16, r14, r18, r2 | `b0`, `b1`, `b2`, `b3` (loaded values) |
| r4, r15, r21 | Temporaries (reused across MACs) |

---

## 4. Summary Table

| # | Optimization | cycles/MAC | Step Reduction | Cumulative |
|---|---|---|---|---|
| 0 | Original (baseline) | 684.0 | — | — |
| 1 | Single Fermat reduce | 608.0 | −11.1% | −11.1% |
| 2 | Lazy reduction + 4x unroll + pre-bias | 460.5 | −24.3% | −32.7% |
| 3 | Byte-select multiply builtins + fast-path | 291.7 | −36.7% | −57.4% |
| 4 | Pointer iteration + 64-bit accum + batch check | 257.7 | −11.7% | −62.3% |
| 5 | Carry-chain `ACC64_ADD` inline asm | 241.4 | −6.3% | −64.7% |
| 6 | Inline-asm loads + countdown loop | 225.3 | −6.7% | **−67.1%** |

---

## 5. Techniques Used

### Algebraic

- **Fermat-prime identity:** `2^16 ≡ −1 (mod 65537)` enables cheap
  modular reduction via split-and-subtract instead of division.
- **3p bias:** Adding `3 * 65537 = 196611` before subtraction keeps
  intermediates non-negative, eliminating a conditional correction step
  and allowing a single `fermat_reduce` instead of two.
- **64-bit Fermat reduction:** For a 64-bit value
  `S = s3*2^48 + s2*2^32 + s1*2^16 + s0`, the identity gives
  `S mod p = (s0 − s1 + s2 − s3) mod p`. Bias of `2p` ensures the result
  is non-negative.
- **Deferred reduction:** Raw 32-bit products are accumulated into a
  64-bit integer; `fermat_reduce64` is called once per chunk (~256
  elements) instead of per element.

### ISA-Level

- **Byte-select multiply builtins:** `mul_ul_uh`, `mul_uh_ul`,
  `mul_uh_uh` select byte lanes at the instruction level, avoiding
  explicit shift-and-mask.
- **Fused shift-add:** `lsl_add(rd, ra, rb, shift)` computes
  `ra + (rb << shift)` in one instruction.
- **Carry-chain accumulation:** `add` sets the carry flag; `addc rd, ra, 0`
  adds only the carry with immediate zero, eliminating the compiler's
  spurious `move.u` zero-extension.
- **Barrel-threading branch model:** Branches cost exactly 1 slot
  regardless of taken/not-taken, making value-range branches free.

### Compiler Workarounds (Inline Assembly)

- **`ACC64_ADD` macro:** Forces `add`/`addc` pair without `move.u`
  zero-extension.
- **Load+advance asm block:** Uses `=&r` early-clobber constraints to
  prevent the register allocator from aliasing pointer registers with
  loaded-value registers, eliminating 2 redundant `move` instructions
  per iteration.
- **Countdown loop:** Restructuring `k < N` as `n4 > 0; n4--` produces
  a 2-instruction loop tail (decrement + `jneq` against zero), vs. 5
  instructions for the compiler's `k+7 < chunk_elems` formulation.

### Profiling Infrastructure

The `dpu_gemv_profile.c` variant adds per-tasklet cycle counters
(`perfcounter_get()`) around each phase (MRAM reads for A, MRAM reads
for B, compute, MRAM writes) and prints a summary including:

- Load balance (max/min cycle ratio across tasklets)
- Effective MRAM bandwidth vs. peak
- Compute vs. memory time split
- Per-MAC cycle count

This was essential for identifying that the kernel is **compute-bound**
(~97% of time in the MAC inner loop), confirming that instruction-count
reduction was the correct optimization strategy.

---

## 6. Remaining Opportunities

1. **Fused decrement-and-branch.** The DPU ISA supports
   `add rd, ra, imm, nz, target` — the slow-path exit already uses this
   form. If the compiler emitted it for the fast-path loop back-edge,
   the loop overhead would drop from 2 instructions to 1 (0.25 insn/MAC
   saving, ~3.6 cycles/MAC).

2. **Larger BLOCK_SIZE.** Increasing from `BL=10` (1 KB) to `BL=11`
   (2 KB) would halve the number of column chunks and reduce per-chunk
   overhead (B-vector reads, reduction code). However, this exceeds the
   ~4 KB per-tasklet WRAM budget (2 KB for `cache_A` + 2 KB for
   `cache_B` alone).

3. **MRAM double-buffering.** Reading the next A-row while computing on
   the current one could hide MRAM latency. Currently irrelevant since
   the kernel is 97% compute-bound, but would matter if compute time
   decreases further.
