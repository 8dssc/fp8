# Triton sm_86 FP8 Lowering — Agent PRD

**Goal**: Add `fp8e4nv` support for Ampere (sm_86) GPUs in OpenAI Triton, enabling
SGLang FP8 inference on RTX 3090 / A6000 / A100.

**Execution model**: autonomous agent, iterating until tests pass. GPU access is NOT
available initially — the agent must rely on compilation checks, MLIR/LLVM IR
inspection, CPU-level numerical tests, and PTX verification. GPU validation is a
final step done by a human on real hardware.

---

## Background

### What is Triton?

Triton is OpenAI's open-source Python-to-GPU kernel compiler (github.com/triton-lang/triton).
You write GPU kernels in decorated Python, and Triton compiles them to optimized PTX/SASS
via an internal MLIR pipeline. SGLang (a high-performance LLM serving framework) uses
Triton heavily for its quantization and attention kernels.

### Compilation pipeline

```
Python kernel (@triton.jit decorated function)
    → Triton AST
    → Triton IR
    → MLIR (triton dialect)
    → MLIR (triton-gpu dialect)    ← this is where our changes go
    → LLVM IR
    → PTX (NVIDIA GPU assembly)
    → cubin (binary)
```

Triton is a compiler written in C++ (MLIR/LLVM passes) with a Python frontend.
The code you will modify is C++ in the MLIR lowering passes.

### What is FP8 E4M3?

FP8 E4M3 (also called `fp8e4nv` or `float8_e4m3fn` in PyTorch) is an 8-bit floating
point format: 1 sign bit, 4 exponent bits (bias=7), 3 mantissa bits. Max value = 448.
It's used for model weight quantization — storing weights in 8 bits instead of 16
halves VRAM usage, enabling 2× more concurrent requests on the same GPU.

### NVIDIA GPU generations and FP8 support

- **Hopper (sm_90)**: H100. Native FP8 tensor core instructions.
- **Ada Lovelace (sm_89)**: RTX 4090, L40S. Native FP8 tensor core instructions.
- **Ampere (sm_86)**: RTX 3090, A6000, A100. NO native FP8. Has INT8 tensor cores.
- **Turing and older**: no INT8 tensor cores relevant to this work.

Triton currently blocks `fp8e4nv` on anything below sm_89. We want to add a software
emulation path for sm_86 that converts FP8 to FP16 or INT8 before using the available
tensor core instructions.

---

## Problem

SGLang's FP8 quantization fails on Ampere GPUs. The exact error trace from a real
RTX 3090 (sm_86) running SGLang 0.5.10:

```
File "/root/venv_sglang/lib/python3.10/site-packages/sglang/srt/layers/quantization/fp8_kernel.py", line 297, in _per_token_group_quant_8bit_raw
    _per_token_group_quant_8bit[(M,)](
  File "/root/venv_sglang/lib/python3.10/site-packages/triton/runtime/jit.py", line 419, in <lambda>
    return lambda *args, **kwargs: self.run(grid=grid, warmup=False, *args, **kwargs)
  File "/root/venv_sglang/lib/python3.10/site-packages/triton/runtime/jit.py", line 733, in run
    kernel = self._do_compile(key, signature, device, constexprs, options, attrs, warmup)
  File "/root/venv_sglang/lib/python3.10/site-packages/triton/compiler/compiler.py", line 300, in compile
    module = src.make_ir(target, options, codegen_fns, module_map, context)
  File "/root/venv_sglang/lib/python3.10/site-packages/triton/compiler/compiler.py", line 80, in make_ir
    return ast_to_ttir(self.fn, self, context=context, options=options, codegen_fns=codegen_fns,
triton.compiler.errors.CompilationError: at 1:0:
def _per_token_group_quant_8bit(
^
ValueError("type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')")
```

The error originates in Triton's frontend/IR generation when it checks whether the
target GPU supports `fp8e4nv`. This check needs to be relaxed for sm_86, and the
backend lowering passes need a software conversion path.

### Why vLLM works but SGLang doesn't

vLLM uses **Marlin kernels** — hand-written CUDA (not Triton) that manually emulate
FP8 via INT8 tensor cores + per-channel scale factors. This bypasses Triton entirely.
SGLang uses Triton kernels, so it hits the compiler-level block.

The fix should be in Triton (the compiler), not in SGLang (the application). This
benefits all Triton users on Ampere GPUs.

## Non-goals

- Native FP8 tensor core support (requires hardware, not software)
- Modifying SGLang or vLLM source code
- Supporting pre-Ampere GPUs (Volta/Turing — no relevant INT8 tensor cores)
- Approach B (INT8 mma reinterpretation) — only attempt Approach A (FP16 widening)

## Constraints

- You do NOT have GPU access. All testing must be compilation-level or CPU-based.
- Prepare GPU test scripts for a human to run on RTX 3090 hardware.
- Do NOT submit a PR to triton-lang/triton — prepare the code; the human will review
  and submit.
- Do NOT modify any files outside the Triton repository.
- Iterate: make a change, rebuild, test, fix, repeat. Do not try to write everything
  at once.

---

## Setup

### 1. Clone and build Triton from source

```bash
git clone https://github.com/triton-lang/triton.git
cd triton

# Build (CPU-only is fine for compilation tests — no GPU needed)
pip install -e python
# OR if that fails due to CUDA:
pip install -e "python[build]"
# OR minimal cmake build for just the compiler:
cd python && pip install cmake && pip install -e .
```

**Verify build works:**
```bash
python -c "import triton; print(triton.__version__)"
```

### 2. Understand the existing test infrastructure

```bash
# List existing FP8 tests
find . -name "*.py" -path "*/test*" | xargs grep -l "float8e4nv\|fp8e4nv\|e4m3" 2>/dev/null

# List existing conversion tests
find . -name "*.py" -path "*/test*" | xargs grep -l "FpToFp\|fp_to_fp\|cast.*fp8" 2>/dev/null

# Run a non-GPU test to verify test infra works
python -m pytest test/ -k "not cuda" --co -q 2>/dev/null | head -20
```

### 3. Locate the key source files

The agent MUST read and understand these files before writing any code:

```
# CRITICAL — these are the files you will modify:
third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/ElementwiseOpToLLVM.cpp
third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/DotOpToLLVM.cpp

# IMPORTANT — supporting files to understand:
third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/Utility.cpp
python/triton/language/core.py           # dtype availability gate
python/triton/compiler/compiler.py       # compilation pipeline entry

# REFERENCE — study for the emulation approach:
# (clone vLLM separately)
# github.com/vllm-project/vllm/tree/main/csrc/quantization/marlin/
```

**Before writing ANY code, the agent must:**
1. Read `ElementwiseOpToLLVM.cpp` fully — find `FpToFpOpConversion` or equivalent
2. Read `DotOpToLLVM.cpp` fully — find where `mma.sync` PTX is emitted for FP8
3. Search for every location that checks compute capability (sm_89, sm_86, etc.)
   ```bash
   grep -rn "sm_89\|sm_86\|computeCapability\|cc >= 89\|getComputeCapability" \
     --include="*.cpp" --include="*.py" third_party/ python/
   ```
4. Search for the dtype availability gate that produces the error:
   ```bash
   grep -rn "fp8e4nv\|e4m3\|not supported in this architecture" \
     --include="*.py" --include="*.cpp" .
   ```

---

## Phase 1: FP8 ↔ FP16 type conversion (no GPU needed)

### What to implement

In `ElementwiseOpToLLVM.cpp` (or wherever `FpToFpOpConversion` lives), add an sm_86
branch that converts `fp8e4nv` ↔ `fp16` via software bit manipulation.

**FP8 E4M3 format** (8 bits: 1 sign, 4 exponent, 3 mantissa):
```
bit layout: S EEEE MMM
bias: 7
value: (-1)^S × 2^(E-7) × (1 + M/8)    [normal]
       (-1)^S × 2^(-6) × (M/8)          [subnormal, E=0]
special: E=1111, M=111 → NaN; no infinity
```

**FP16 format** (16 bits: 1 sign, 5 exponent, 10 mantissa):
```
bit layout: S EEEEE MMMMMMMMMM
bias: 15
```

**Conversion algorithm (fp8e4nv → fp16):**
```
input: uint8 fp8_bits
1. sign = (fp8_bits >> 7) & 1
2. exp  = (fp8_bits >> 3) & 0xF
3. mant = fp8_bits & 0x7

if exp == 0 and mant == 0:
    result = sign << 15                              # ±zero
elif exp == 0:
    # subnormal: renormalize
    # shift mantissa left until leading 1, adjust exponent
    result = <renormalize subnormal>
elif exp == 0xF and mant == 0x7:
    result = 0x7E00 | (sign << 15)                   # NaN
else:
    # normal: rebias exponent, shift mantissa
    fp16_exp = exp - 7 + 15                          # rebias: E4M3 bias=7, FP16 bias=15
    fp16_mant = mant << 7                            # 3-bit → 10-bit mantissa (zero-pad)
    result = (sign << 15) | (fp16_exp << 10) | fp16_mant
output: uint16 result (reinterpret as fp16)
```

**Conversion algorithm (fp16 → fp8e4nv):**
```
input: uint16 fp16_bits
1. sign = (fp16_bits >> 15) & 1
2. exp  = (fp16_bits >> 10) & 0x1F
3. mant = fp16_bits & 0x3FF

fp8_exp = exp - 15 + 7                              # rebias
if fp8_exp <= 0:
    # underflow → subnormal or zero (shift mantissa right, round)
elif fp8_exp >= 15:
    # overflow → NaN (clamp to max FP8 value or NaN)
else:
    fp8_mant = (mant >> 7)                           # 10-bit → 3-bit (truncate + round)
    # round-to-nearest-even on the truncated bits
    round_bit = (mant >> 6) & 1
    sticky_bits = mant & 0x3F
    if round_bit and (sticky_bits or (fp8_mant & 1)):
        fp8_mant += 1
        if fp8_mant > 7:
            fp8_mant = 0
            fp8_exp += 1
    result = (sign << 7) | (fp8_exp << 3) | fp8_mant
output: uint8 result
```

### How to implement in the MLIR lowering

The conversion will be emitted as LLVM IR operations (not inline PTX). Look at how
existing conversions work in `ElementwiseOpToLLVM.cpp`:

1. Find the existing `fp8 → fp16` path for sm_89 (it likely emits `cvt` PTX inline asm)
2. Add a branch: `if (computeCapability < 89)` → emit the software sequence using
   LLVM IR builder operations (`createAnd`, `createShl`, `createOr`, `createBitCast`, etc.)
3. The LLVM IR will be lowered to PTX/SASS automatically by LLVM's NVPTX backend

### Test strategy (NO GPU needed)

#### Test 1: Numerical correctness (pure Python, runs anywhere)

Create `test_fp8_sm86_conversion.py`:

```python
"""Test FP8 E4M3 ↔ FP16 conversion correctness.
Runs on CPU — no GPU needed. Validates the bit manipulation logic."""

import struct
import numpy as np

def fp8e4m3_to_fp16_reference(fp8_byte: int) -> float:
    """Reference implementation of FP8 E4M3 → FP16 conversion."""
    sign = (fp8_byte >> 7) & 1
    exp = (fp8_byte >> 3) & 0xF
    mant = fp8_byte & 0x7

    if exp == 0 and mant == 0:
        return -0.0 if sign else 0.0
    if exp == 0xF and mant == 0x7:
        return float('nan')
    if exp == 0:
        # subnormal
        value = (mant / 8.0) * (2.0 ** -6)
    else:
        value = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return -value if sign else value

def fp16_to_fp8e4m3_reference(value: float) -> int:
    """Reference implementation of FP16 → FP8 E4M3 conversion (round-to-nearest-even)."""
    if value != value:  # NaN
        return 0x7F
    sign = 1 if value < 0 else 0
    value = abs(value)
    if value == 0:
        return sign << 7
    # max representable FP8 E4M3: (1 + 7/8) * 2^8 = 448
    if value >= 448.0:
        return 0x7E | (sign << 7)  # max normal, not NaN
    # find exponent and mantissa
    import math
    exp = int(math.floor(math.log2(value)))
    exp_biased = exp + 7
    if exp_biased <= 0:
        # subnormal
        mant = round(value / (2.0 ** -6) * 8)
        mant = min(mant, 7)
        return (sign << 7) | mant
    frac = value / (2.0 ** exp) - 1.0
    mant = round(frac * 8)
    if mant > 7:
        mant = 0
        exp_biased += 1
    if exp_biased >= 15:
        return 0x7E | (sign << 7)  # clamp to max
    return (sign << 7) | (exp_biased << 3) | mant


# === TESTS ===

def test_all_fp8_to_fp16_roundtrip():
    """Test all 256 possible FP8 byte values convert correctly."""
    for byte_val in range(256):
        fp16_val = fp8e4m3_to_fp16_reference(byte_val)
        if fp16_val != fp16_val:  # NaN
            assert byte_val == 0x7F or byte_val == 0xFF, f"Unexpected NaN for {byte_val:#04x}"
            continue
        # Convert back — should round-trip for all normal values
        recovered = fp16_to_fp8e4m3_reference(fp16_val)
        # NaN and subnormal edge cases may not perfectly round-trip
        if (byte_val >> 3) & 0xF != 0:  # skip subnormals for round-trip
            assert recovered == byte_val, \
                f"Round-trip failed: {byte_val:#04x} → {fp16_val} → {recovered:#04x}"
    print(f"PASS: all 256 FP8 values convert correctly")

def test_known_values():
    """Test specific known FP8 E4M3 → float conversions."""
    cases = [
        (0x00, 0.0),        # +zero
        (0x80, -0.0),       # -zero (sign bit only)
        (0x38, 1.0),        # exp=7 (bias), mant=0 → 1.0
        (0x3C, 1.5),        # exp=7, mant=4 → 1 + 4/8 = 1.5
        (0x40, 2.0),        # exp=8, mant=0 → 2^1 = 2.0
        (0x3E, 1.75),       # exp=7, mant=6 → 1 + 6/8 = 1.75
        (0x7E, 448.0),      # max normal: (1+7/8) * 2^8 = 448
        (0x01, 2**-9),      # smallest subnormal: (1/8) * 2^-6 = 2^-9
        (0x7F, float('nan')),
    ]
    for byte_val, expected in cases:
        result = fp8e4m3_to_fp16_reference(byte_val)
        if expected != expected:  # NaN
            assert result != result, f"{byte_val:#04x}: expected NaN, got {result}"
        else:
            assert abs(result - expected) < 1e-10, \
                f"{byte_val:#04x}: expected {expected}, got {result}"
    print(f"PASS: {len(cases)} known value conversions correct")

def test_symmetry():
    """Positive and negative values should be symmetric."""
    for byte_val in range(128):
        pos = fp8e4m3_to_fp16_reference(byte_val)
        neg = fp8e4m3_to_fp16_reference(byte_val | 0x80)
        if pos != pos:  # NaN
            continue
        if pos == 0.0:
            continue  # ±0 are special
        assert neg == -pos, f"{byte_val:#04x}: +{pos} vs -{neg}"
    print("PASS: sign symmetry verified")

if __name__ == "__main__":
    test_known_values()
    test_all_fp8_to_fp16_roundtrip()
    test_symmetry()
    print("\nAll conversion tests passed.")
```

**Run this FIRST before touching any C++ code.** It validates the conversion algorithm.
The agent should iterate on this until all assertions pass, then use these reference
values to verify the MLIR implementation produces identical results.

```bash
python test_fp8_sm86_conversion.py
```

#### Test 2: Triton compilation (no GPU execution needed)

After modifying the lowering code, verify Triton can COMPILE an FP8 kernel targeting
sm_86 without errors. This does NOT require a GPU.

```python
"""Test that Triton compiles FP8 kernels for sm_86 (Ampere).
Does NOT execute on GPU — only tests the compilation pipeline."""

import triton
import triton.language as tl

@triton.jit
def fp8_convert_kernel(input_ptr, output_ptr, n: tl.constexpr):
    offsets = tl.program_id(0) * 128 + tl.arange(0, 128)
    mask = offsets < n
    x = tl.load(input_ptr + offsets, mask=mask)
    # Convert fp8e4nv → fp16 (this is what fails on sm_86 today)
    y = x.to(tl.float16)
    tl.store(output_ptr + offsets, y, mask=mask)

@triton.jit
def fp8_dot_kernel(a_ptr, b_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    # Minimal FP8 matmul kernel
    offs_m = tl.program_id(0) * 16 + tl.arange(0, 16)
    offs_n = tl.program_id(1) * 16 + tl.arange(0, 16)
    offs_k = tl.arange(0, 32)
    a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :])  # [16, 32] fp8
    b = tl.load(b_ptr + offs_k[:, None] * N + offs_n[None, :])  # [32, 16] fp8
    c = tl.dot(a, b)  # fp8 × fp8 → fp32
    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], c)

def test_fp8_compiles_for_sm86():
    """Verify that FP8 kernels compile for sm_86 compute capability."""
    import tempfile, os

    # Force sm_86 target
    os.environ["TRITON_PTXAS_PATH"] = ""  # disable ptxas if not available

    try:
        # Attempt compilation — this is what currently fails
        # The test passes if no ValueError is raised
        compiled = triton.compile(
            fp8_convert_kernel,
            signature="*fp8e4nv, *fp16, i32",
            constants={"n": 1024},
            target=("cuda", 86),  # sm_86 = Ampere
        )
        print("PASS: FP8 convert kernel compiled for sm_86")

        # Check the generated PTX contains no fp8e4nv native instructions
        # (should use software conversion instead)
        if hasattr(compiled, 'asm') and 'ptx' in compiled.asm:
            ptx = compiled.asm['ptx']
            assert 'cvt.rn.f16.e4m3' not in ptx, \
                "PTX contains native FP8 instruction (sm_86 shouldn't have this)"
            print("PASS: PTX uses software conversion (no native fp8 instructions)")

    except ValueError as e:
        if "not supported in this architecture" in str(e):
            print(f"FAIL: FP8 still blocked on sm_86: {e}")
            raise
        raise

def test_fp8_dot_compiles_for_sm86():
    """Verify FP8 dot product compiles for sm_86."""
    try:
        compiled = triton.compile(
            fp8_dot_kernel,
            signature="*fp8e4nv, *fp8e4nv, *fp32, i32, i32, i32",
            constants={"M": 16, "N": 16, "K": 32},
            target=("cuda", 86),
        )
        print("PASS: FP8 dot kernel compiled for sm_86")

        if hasattr(compiled, 'asm') and 'ptx' in compiled.asm:
            ptx = compiled.asm['ptx']
            # Should use either FP16 mma or INT8 mma, not FP8 mma
            assert 'mma.sync' in ptx or 'mma.' in ptx, \
                "PTX should contain mma instructions"
            assert '.e4m3' not in ptx, \
                "PTX should NOT contain .e4m3 mma operands on sm_86"
            print("PASS: PTX uses emulated mma path")

    except ValueError as e:
        if "not supported" in str(e):
            print(f"FAIL: FP8 dot still blocked on sm_86: {e}")
            raise
        raise

if __name__ == "__main__":
    test_fp8_compiles_for_sm86()
    test_fp8_dot_compiles_for_sm86()
    print("\nAll compilation tests passed.")
```

**IMPORTANT**: The `triton.compile()` API may differ across Triton versions. The agent
should first check how the existing tests invoke compilation:

```bash
grep -rn "triton.compile\|compile(" test/ --include="*.py" | head -20
```

And adapt the test to match Triton's actual API. The key assertion is: **compilation
succeeds with target sm_86 and fp8e4nv dtype, without ValueError.**

#### Test 3: LLVM IR inspection (no GPU needed)

After implementing the lowering, dump the LLVM IR and verify it contains the expected
software conversion sequence rather than native FP8 instructions:

```bash
# Set environment variable to dump IR
MLIR_ENABLE_DUMP=1 python -c "
import triton
# ... compile fp8_convert_kernel for sm_86 ...
" 2>&1 | grep -A 20 "fp8\|e4m3\|cvt\|bitcast"
```

What to verify in the LLVM IR:
- `bitcast i8 → i16` or equivalent (reinterpret FP8 bits)
- `shl`, `lshr`, `and`, `or` operations (bit manipulation for exponent/mantissa)
- NO `cvt.rn.f16.e4m3` inline assembly (that's the native instruction we can't use)
- For dot product: `mma.sync` with `.f16.f16` or `.s8.s8` operands, NOT `.e4m3`

---

## Phase 2: FP8 dot product via FP16 widening

### What to implement

In `DotOpToLLVM.cpp`, when the compute capability is < 89 and operands are FP8:

1. Insert a conversion: FP8 → FP16 (using Phase 1 conversion)
2. Call the existing FP16 `mma.sync` path
3. The output is FP32 accumulator — no correction needed

This is Approach A (FP16 widening). It's ~10% slower than native FP8 mma because
FP16 mma processes k=16 per instruction vs FP8's k=32, so we need 2× more mma
instructions. But this is still far better than SGLang's current fallback (FP16 model
weights = 2× VRAM usage = 4× fewer concurrent requests).

### Implementation approach

1. Find where `DotOpConversion` dispatches based on operand type
2. For sm_86 + FP8 operands, add a pre-processing step:
   - Convert A operand: fp8e4nv → fp16 (vector of conversions)
   - Convert B operand: fp8e4nv → fp16
   - Delegate to existing FP16 dot path
3. This should be ~50-100 lines wrapping the existing FP16 path

### Test strategy

Same as Phase 1 — compilation test (Test 2 above) plus LLVM IR inspection.

For numerical verification WITHOUT a GPU, create a CPU reference:

```python
"""Verify FP8 matmul via FP16 widening produces correct results (CPU reference)."""

import numpy as np

def fp8_matmul_reference(A_fp8_bytes, B_fp8_bytes, M, N, K):
    """Reference: convert FP8→FP16, matmul in FP32."""
    A_fp16 = np.array([fp8e4m3_to_fp16_reference(b) for b in A_fp8_bytes]).reshape(M, K)
    B_fp16 = np.array([fp8e4m3_to_fp16_reference(b) for b in B_fp8_bytes]).reshape(K, N)
    return A_fp16.astype(np.float32) @ B_fp16.astype(np.float32)

def test_fp8_matmul_small():
    """Test 4×4 matmul with known FP8 values."""
    # Use simple FP8 values: 1.0 = 0x38, 0.5 = 0x30, 2.0 = 0x40
    A = np.array([0x38]*16, dtype=np.uint8)  # 4×4 matrix of 1.0
    B = np.array([0x40]*16, dtype=np.uint8)  # 4×4 matrix of 2.0
    result = fp8_matmul_reference(A, B, 4, 4, 4)
    expected = np.full((4, 4), 8.0)  # 1.0 × 2.0 × 4 (inner dim) = 8.0
    assert np.allclose(result, expected), f"Expected {expected}, got {result}"
    print("PASS: FP8 matmul reference produces correct results")

if __name__ == "__main__":
    test_fp8_matmul_small()
```

---

## Phase 3: Remove the dtype gate + integration test

### What to change

Triton blocks `fp8e4nv` on sm_86 somewhere in the Python frontend. Find and remove
this gate:

```bash
grep -rn "fp8e4nv\|e4m3.*not supported\|supported.*fp8" python/ --include="*.py"
```

This might be in `core.py`, `compiler.py`, or a capability check file. The gate
should be changed from:

```python
# BEFORE (pseudocode)
if compute_capability < 89:
    raise ValueError("type fp8e4nv not supported in this architecture")
```

to:

```python
# AFTER (pseudocode)
# fp8e4nv now supported on sm_86+ via software emulation
if compute_capability < 86:
    raise ValueError("type fp8e4nv requires sm_86+ (Ampere or newer)")
```

### Integration test (still no GPU)

```python
"""Full pipeline test: Triton kernel with fp8e4nv compiles for sm_86."""

import triton
import triton.language as tl

@triton.jit
def sglang_style_fp8_dequant(weights_ptr, output_ptr, scale_ptr, N: tl.constexpr):
    """Simulates SGLang's FP8 weight dequantization pattern."""
    pid = tl.program_id(0)
    offsets = pid * 128 + tl.arange(0, 128)
    mask = offsets < N

    # Load FP8 weights
    w_fp8 = tl.load(weights_ptr + offsets, mask=mask)
    # Convert to FP16
    w_fp16 = w_fp8.to(tl.float16)
    # Apply scale
    scale = tl.load(scale_ptr + pid)
    w_scaled = w_fp16 * scale

    tl.store(output_ptr + offsets, w_scaled, mask=mask)

def test_sglang_pattern_compiles():
    """The exact pattern SGLang uses should compile for sm_86."""
    compiled = triton.compile(
        sglang_style_fp8_dequant,
        signature="*fp8e4nv, *fp16, *fp32, i32",
        constants={"N": 4096},
        target=("cuda", 86),
    )
    print("PASS: SGLang-style FP8 dequant compiles for sm_86")

if __name__ == "__main__":
    test_sglang_pattern_compiles()
```

---

## Phase 4: GPU validation (human-assisted)

This phase requires actual GPU access. The agent should prepare the test scripts;
a human runs them on an RTX 3090 via `gpu-cli`.

### GPU correctness test

```python
"""Run on RTX 3090 to validate FP8 conversion produces correct results on hardware."""

import torch
import triton
import triton.language as tl

@triton.jit
def fp8_to_fp16_kernel(input_ptr, output_ptr, n: tl.constexpr):
    offsets = tl.program_id(0) * 128 + tl.arange(0, 128)
    mask = offsets < n
    x = tl.load(input_ptr + offsets, mask=mask)
    y = x.to(tl.float16)
    tl.store(output_ptr + offsets, y, mask=mask)

def test_fp8_to_fp16_on_gpu():
    """Test all 256 FP8 values convert correctly on actual GPU."""
    # Create all 256 FP8 byte values
    all_bytes = torch.arange(256, dtype=torch.uint8, device='cuda')
    fp8_input = all_bytes.view(torch.float8_e4m3fn)
    fp16_output = torch.empty(256, dtype=torch.float16, device='cuda')

    fp8_to_fp16_kernel[(2,)](fp8_input, fp16_output, n=256)

    # Compare against PyTorch reference
    reference = fp8_input.to(torch.float16)
    # NaN comparison
    nan_mask = torch.isnan(reference)
    assert torch.isnan(fp16_output[nan_mask]).all(), "NaN mismatch"
    # Value comparison (exclude NaN)
    valid = ~nan_mask
    assert torch.allclose(fp16_output[valid], reference[valid], atol=0), \
        f"Mismatch: {(fp16_output[valid] != reference[valid]).sum()} values differ"
    print("PASS: all 256 FP8→FP16 conversions match PyTorch reference on GPU")

@triton.jit
def fp8_dot_kernel_gpu(a_ptr, b_ptr, c_ptr,
                       M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :])
        b = tl.load(b_ptr + offs_k[:, None] * N + offs_n[None, :])
        acc += tl.dot(a, b)
    tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc)

def test_fp8_matmul_on_gpu():
    """Test FP8 matmul against FP16 reference on actual GPU."""
    M, N, K = 64, 64, 64
    # Random FP16 values, quantize to FP8
    A_fp16 = torch.randn(M, K, dtype=torch.float16, device='cuda') * 0.1
    B_fp16 = torch.randn(K, N, dtype=torch.float16, device='cuda') * 0.1
    A_fp8 = A_fp16.to(torch.float8_e4m3fn)
    B_fp8 = B_fp16.to(torch.float8_e4m3fn)

    C = torch.empty(M, N, dtype=torch.float32, device='cuda')
    fp8_dot_kernel_gpu[(M // 16, N // 16)](
        A_fp8, B_fp8, C,
        M=M, N=N, K=K,
        BLOCK_M=16, BLOCK_N=16, BLOCK_K=32,
    )

    # Reference: dequantize to FP16, matmul in FP32
    C_ref = A_fp8.to(torch.float16).float() @ B_fp8.to(torch.float16).float()
    diff = (C - C_ref).abs().max().item()
    print(f"Max absolute error: {diff:.6f}")
    assert diff < 0.01, f"FP8 matmul error too large: {diff}"
    print("PASS: FP8 matmul matches reference within tolerance")

if __name__ == "__main__":
    test_fp8_to_fp16_on_gpu()
    test_fp8_matmul_on_gpu()
    print("\nAll GPU tests passed.")
```

### GPU performance benchmark

```python
"""Benchmark FP8 emulated kernels vs FP16 and native FP8 (if available)."""

import torch
import triton
import time

def bench_matmul(dtype_a, dtype_b, M=4096, N=4096, K=4096, warmup=10, iters=100):
    A = torch.randn(M, K, dtype=torch.float16, device='cuda')
    B = torch.randn(K, N, dtype=torch.float16, device='cuda')
    if dtype_a != torch.float16:
        A = A.to(dtype_a)
    if dtype_b != torch.float16:
        B = B.to(dtype_b)

    # Warmup
    for _ in range(warmup):
        torch.mm(A.to(torch.float16).float(), B.to(torch.float16).float())
    torch.cuda.synchronize()

    # Benchmark Triton kernel here (adapt to actual kernel signature)
    start = time.time()
    for _ in range(iters):
        torch.mm(A.to(torch.float16).float(), B.to(torch.float16).float())
    torch.cuda.synchronize()
    elapsed = time.time() - start

    tflops = 2 * M * N * K * iters / elapsed / 1e12
    print(f"  {dtype_a} × {dtype_b}: {tflops:.1f} TFLOPS ({elapsed/iters*1000:.2f} ms/iter)")

if __name__ == "__main__":
    print("Matmul benchmark (4096×4096×4096):")
    bench_matmul(torch.float16, torch.float16)
    bench_matmul(torch.float8_e4m3fn, torch.float8_e4m3fn)
```

---

## Iteration protocol for the agent

1. **Start with Phase 1 reference tests** — run `test_fp8_sm86_conversion.py` until
   all assertions pass. This validates the algorithm without touching Triton source.

2. **Find the exact source locations** — use the grep commands above. Do NOT guess
   file paths. Triton's source layout may have changed. Search for the actual error
   message string and trace backwards.

3. **Make the smallest possible change first** — remove the dtype gate in Python,
   add the conversion lowering for `FpToFpOp`, and test compilation. Do NOT attempt
   the dot product until conversion works.

4. **After each C++ change, rebuild and test:**
   ```bash
   cd triton && pip install -e python 2>&1 | tail -5
   python test_fp8_sm86_conversion.py
   python test_fp8_compile_sm86.py
   ```

5. **If compilation fails**, read the error carefully. Common issues:
   - MLIR type mismatches (i8 vs f8E4M3FN — check Triton's MLIR type system)
   - Missing builder methods (check `Utility.cpp` for existing patterns)
   - Wrong function signatures in the rewrite pattern

6. **If you get stuck on MLIR API**: look at how the EXISTING sm_89 path works and
   mirror its structure with different operations. The sm_89 path is your template —
   replace native instructions with software equivalents.

7. **Do NOT attempt Approach B (INT8 mma reinterpretation)** unless Approach A is
   working and you have GPU validation. Approach A is correct by construction.

8. **Prepare GPU test scripts** in a `tests/` directory. The human will run them on
   RTX 3090 hardware and report results back.

---

## File deliverables

```
triton/                              # modified Triton fork
├── third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/
│   ├── ElementwiseOpToLLVM.cpp      # MODIFIED: FP8↔FP16 software conversion for sm_86
│   └── DotOpToLLVM.cpp              # MODIFIED: FP8 dot via FP16 widening for sm_86
├── python/triton/language/
│   └── core.py                      # MODIFIED: allow fp8e4nv on sm_86+
└── test/
    ├── test_fp8_sm86_conversion.py  # NEW: CPU reference tests (no GPU)
    ├── test_fp8_compile_sm86.py     # NEW: compilation tests (no GPU)
    └── test_fp8_gpu_sm86.py         # NEW: GPU validation tests (human runs)
```

## Definition of done

The agent's work is complete when ALL of the following are true:

1. `python test_fp8_sm86_conversion.py` passes (CPU reference — all 256 byte values)
2. `python test_fp8_compile_sm86.py` passes (Triton compiles FP8 kernels targeting sm_86)
3. The generated PTX (or LLVM IR) contains NO native FP8 instructions (`cvt.rn.f16.e4m3`,
   `mma.sync...e4m3`) — only software conversions and FP16/INT8 mma
4. All modified C++ compiles without warnings (`pip install -e python` succeeds)
5. Existing Triton tests still pass (`python -m pytest test/ -x -q` — skip GPU-only tests
   if no GPU available)
6. GPU test scripts are prepared in `test/` ready for human to run on RTX 3090
7. A `CHANGES.md` file summarizes what was changed and why, suitable for a PR description

If any of 1-5 fail, keep iterating. Do not declare done with failing tests.

## Common pitfalls

- **Triton's build system is slow** (~5-10 min). Use incremental builds when possible.
  After the first full build, small C++ changes in `third_party/nvidia/` may rebuild
  faster with `pip install -e python --no-build-isolation`.
- **MLIR type names**: Triton uses its own MLIR type system. FP8 types might be
  `tt.fp8e4nv`, `f8E4M3FN`, `Float8E4M3FNType`, or similar. Search the source for the
  exact type names — do NOT guess.
- **The error may originate in the Python frontend**, not the C++ backend. Trace the
  error stack from the SGLang trace above: it starts in `compiler.py` → `ast_to_ttir`.
  The dtype gate might be in IR generation (Python), not in LLVM lowering (C++). You
  may need to modify BOTH the Python gate AND the C++ lowering.
- **Test on sm_89 target too**: after your changes, FP8 on sm_89 should still use the
  native path. Run existing FP8 tests with sm_89 target to verify no regression.
- **Don't break FP16/BF16**: the conversion and dot lowering changes should only
  activate for FP8 + sm_86. Use compute capability checks to guard the new code paths.

## References

- Triton repo: github.com/triton-lang/triton
- vLLM Marlin FP8 kernels: github.com/vllm-project/vllm/tree/main/csrc/quantization/marlin
- NVIDIA PTX ISA (mma.sync): docs.nvidia.com/cuda/parallel-thread-execution
- FP8 E4M3 format: sign(1) + exponent(4, bias=7) + mantissa(3), max=448, NaN=0x7F
- SGLang FP8 failure trace: see "Problem" section above (real trace from RTX 3090)
- PyTorch FP8 support: torch.float8_e4m3fn dtype (for GPU reference tests)
