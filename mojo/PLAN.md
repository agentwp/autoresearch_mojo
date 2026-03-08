# Mojo Port Plan — autoresearch

## Overview

Port the autoresearch training codebase from Python/CUDA to Mojo, targeting Apple Metal (MPS) on Mac.
The port stays close to 1:1 with the Python original, differing only where the platform demands it.

## Key Constraints & Findings

- **MAX Python API** (`docs.modular.com`) is inference-focused, not training. No optimizer, autograd, or
  nn.Module equivalents. Cannot replicate PyTorch training with MAX alone.
- **Mojo** is a systems language. Custom kernels can target Metal via MAX's graph compiler, but the
  training infrastructure (autograd, optimizer state) must be handled separately.
- **Flash Attention 3** (`varunneal/flash-attention-3` / `kernels-community/flash-attn3`) is CUDA-only.
  Must be replaced for Apple Silicon.
- **`torch.compile`** works on MPS with limitations; fused adamw/muon kernels need adjustments.
- **MPS** (Metal Performance Shaders) is the PyTorch Metal backend — available via `torch.device("mps")`.
- The `miolini/autoresearch-macos` fork (referenced in README) provides prior art for MPS adaptation.

---

## Phase 1 — Mac MPS Port (Python, 1:1 with original)

**Goal**: Get training running on Apple Silicon using Metal, preserving the exact same model
architecture, optimizer logic, and evaluation metric.

### Files to create

| File | Mirrors | Notes |
|------|---------|-------|
| `mojo/prepare.py` | `prepare.py` | Replace `device="cuda"` → `"mps"`, drop CUDA pin_memory |
| `mojo/train.py`   | `train.py`   | Replace FA3, fix MPS-incompatible ops, adjust compile flags |
| `mojo/pyproject.toml` | `pyproject.toml` | Remove CUDA PyTorch index, use default (MPS-capable) torch |

### Changes from original

#### `prepare.py` changes
1. `get_token_bytes`: change `device="cuda"` → `device="mps"` (or `"cpu"` and move later).
2. `make_dataloader`:
   - Remove `pin_memory=True` (MPS doesn't support pinned memory).
   - Replace `gpu_buffer = torch.empty(..., device="cuda")` → `device="mps"`.
   - Replace `gpu_buffer.copy_(cpu_buffer, non_blocking=True)` → synchronous copy (MPS limitation).
3. `evaluate_bpb`: change `device="cuda"` → `"mps"`.

#### `train.py` changes
1. **Remove Flash Attention 3** — replace with `torch.nn.functional.scaled_dot_product_attention` (SDPA).
   MPS supports SDPA with causal masking natively since PyTorch 2.x.
   - `CausalSelfAttention.forward`: replace `fa3.flash_attn_func(q, k, v, causal=True, window_size=...)`
     with SDPA. Window/sliding attention: implement with manual masking or use `is_causal=True` for full.
2. **Device**: replace `device = torch.device("cuda")` → `"mps"`.
3. **autocast**: change `torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)` →
   `device_type="mps"`. Note: MPS bfloat16 support varies; fallback to `float16` if needed.
4. **`torch.compile`**: MPS support is partial. Attempt compile with `backend="aot_eager"` or disable
   entirely if it causes errors. The fused adamw/muon steps use `@torch.compile(fullgraph=True)` —
   test each; wrap in `try/except` or guard with `if device.type == "mps"`.
5. **`torch.cuda.synchronize()`** → `torch.mps.synchronize()`.
6. **`torch.cuda.max_memory_allocated()`** → `torch.mps.current_allocated_memory()` (reports bytes).
7. **`torch.manual_seed` / `torch.cuda.manual_seed`** → keep `torch.manual_seed`, drop cuda seed.
8. **`torch.set_float32_matmul_precision("high")`** — no-op on MPS, safe to keep.
9. **MFU reference**: H100 BF16 peak is irrelevant on Mac. Replace `H100_BF16_PEAK_FLOPS` with an
   approximate M-series peak (e.g., M3 Max GPU: ~14.2 TFLOPS FP16). Make it a variable or just report
   tok/sec without MFU.
10. **`torch.tensor(doc, dtype=torch.long)` inside dataloader**: MPS tensors created in background
    threads can cause issues. Build tensors on CPU and move to MPS in the main loop.
11. **Gradient accumulation**: MPS does not support `loss.backward()` across micro-steps with
    `non_blocking` transfers. Keep accumulation but remove non-blocking.

#### `pyproject.toml` changes
- Remove `[tool.uv.sources]` CUDA torch index.
- Use `torch>=2.4.0` (MPS stable, SDPA, bfloat16 improvements).
- Keep all other deps.

### Sliding window attention (FA3 replacement)
FA3 supported `window_size=(short, 0)` for sliding window. SDPA does not natively.
Options (in order of simplicity):
1. **Phase 1**: ignore window sizes, use full causal attention everywhere (slight quality regression, OK
   for getting it running).
2. **Phase 2**: implement sliding window mask manually: `attn_bias = torch.full(..., -inf); attn_bias.triu(-window+1).tril(0)` — pass as `attn_mask` to SDPA.

Start with option 1 for Phase 1.

---

## Phase 2 — Mojo Custom Kernels

**Goal**: Port the most compute-intensive custom ops to Mojo, callable from Python via MAX or ctypes.

### Candidates
1. **Muon optimizer step** (`muon_step_fused`) — matrix orthogonalization (polar express) is the hot loop.
2. **AdamW step** (`adamw_step_fused`) — simpler, lower priority.
3. **RMS norm** (`F.rms_norm`) — simple kernel, good starter.
4. **Rotary embeddings** (`apply_rotary_emb`) — element-wise, straightforward.

### Approach
- Write Mojo kernels using `max.graph` custom ops or raw Mojo with Metal dispatch.
- Expose via Python bindings (Mojo supports this via `python_utils` or `ctypes` interop).
- Drop-in replace the `@torch.compile` decorated functions with Mojo equivalents.

### Mojo kernel structure (per op)
```
mojo/kernels/
  rms_norm.mojo
  rotary_emb.mojo
  adamw.mojo
  muon.mojo
```

---

## Phase 3 — MAX Graph Model (Inference)

**Goal**: Compile the GPT forward pass as a MAX graph for fast inference/evaluation.

- Use `max.graph` to build GPT forward pass as a static computation graph.
- Run `evaluate_bpb` through MAX engine (Metal-accelerated).
- Training still uses PyTorch MPS; MAX handles eval.

---

## File Layout

```
mojo/
  PLAN.md              ← this file
  prepare.py           ← Phase 1: MPS-adapted data prep and utilities
  train.py             ← Phase 1: MPS-adapted training loop
  pyproject.toml       ← Phase 1: Mac-compatible dependencies
  kernels/
    rms_norm.mojo      ← Phase 2
    rotary_emb.mojo    ← Phase 2
    adamw.mojo         ← Phase 2
    muon.mojo          ← Phase 2
```

---

## Phase 1 Acceptance Criteria

- [ ] `uv run mojo/prepare.py` completes without error on Mac (data already downloaded)
- [ ] `uv run mojo/train.py` trains for 5 minutes on Apple Metal (MPS)
- [ ] `val_bpb` is reported at end of run
- [ ] Memory usage reported (MPS allocated)
- [ ] No CUDA-specific code paths in `mojo/` files

## Known Risks

| Risk | Mitigation |
|------|------------|
| MPS bfloat16 unstable on older macOS | Fallback to float16 with env flag |
| `torch.compile` broken on MPS | Disable compile, accept perf hit |
| Sliding window attn → full attn quality gap | Document delta; fix in Phase 2 |
| MPS memory reporting differs from CUDA | Use `torch.mps.driver_allocated_memory()` |
| Non-blocking copies unsupported on MPS | Use synchronous copies |

---

## References

- [miolini/autoresearch-macos](https://github.com/miolini/autoresearch-macos) — prior MPS fork
- [PyTorch MPS backend docs](https://pytorch.org/docs/stable/notes/mps.html)
- [MAX Python API](https://docs.modular.com/llms-python.txt) — inference-only; Phase 3
- [Mojo docs](https://docs.modular.com/mojo/) — Phase 2 kernels
