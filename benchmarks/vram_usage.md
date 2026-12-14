# VRAM Usage Benchmarks

Tested on NVIDIA RTX 5090 (32GB VRAM) with CUDA 12.8, PyTorch 2.9.1

## Wan 2.2 TI2V-5B

| Component | Original (BF16) | INT4 Quantized |
|-----------|-----------------|----------------|
| T5 Text Encoder | ~11 GB | ~11 GB (not quantized) |
| VAE | ~3 GB | ~3 GB (not quantized) |
| DiT Transformer | ~11 GB | ~3 GB |
| **Reading during inference** | ~25 GB | ~16 GB |
| **Reading during VAE decode** | - | ~15 GB (after offload) |

### Generation Settings
- Resolution: 1280x704 (landscape)
- Frames: 33
- Steps: 30
- Time: ~50 seconds

## LTX-2 19B

| Component | Original (BF16) | INT4 Quantized |
|-----------|-----------------|----------------|
| Gemma-3 Text Encoder | ~27 GB | ~8 GB |
| Transformer | ~40 GB | ~10 GB |
| VAE + Audio | ~5 GB | ~5 GB (not quantized) |
| **Reading during inference** | ~67 GB | ~22 GB |

### Generation Settings
- Resolution: 640x448 (reduced)
- Frames: 33
- Steps: 25
- Time: ~60 seconds

## Estimate: weight size by bit width

This is arithmetic, not a measurement. bf16 stores a weight in 16 bits, INT8 in 8 and INT4
in 4, so the weights alone take about 50% (INT8) or 25% (INT4) of their bf16 size, plus the
scales `quanto` stores. The component rows above agree for the quantised parts (Wan 2.2
transformer ~11 GB to ~3 GB; LTX-2 transformer ~40 GB to ~10 GB). The whole-run readings fall
by less (Wan 2.2 ~25 GB to ~16 GB, about 36%) because the text encoder and VAE are not
quantised there. No INT8 reading was recorded, and output quality was not measured for any
setting.

## Other GPUs

Only the RTX 5090 was used. No reading exists for a 24 GB or 16 GB card, so no claim is made
for them.

---

## Measurement caveats

The figures above predate `benchmarks/benchmark.py` and should be re-measured with it.
Two known issues with how they were produced:

- **The "reading" rows are not peaks.** They were read via `utils.memory.get_vram_usage`,
  which calls `torch.cuda.memory_allocated()` — the allocation at the instant of the
  call, not the maximum. Transient spikes (notably VAE decode) are undercounted. The
  new harness uses `max_memory_allocated()` and `max_memory_reserved()`; the latter is
  what actually decides whether a run OOMs.

- **The generation times have no baseline.** There is no bf16 time on the same
  hardware and settings to compare against, so they do not support any claim that
  quantization made generation faster. It very likely did not: quanto INT4 is
  weight-only, so every matmul still runs in bf16 after dequantizing. It is a memory
  optimization.

To regenerate with a real baseline:

```bash
python benchmarks/benchmark.py --model wan22 \
    --checkpoint-dir /models/Wan2.2-TI2V-5B --wan-repo /repos/Wan2.2 \
    --configs bf16 int4 nvfp4 nvfp4+cache \
    --repeats 3 --output benchmarks/results.md
```
