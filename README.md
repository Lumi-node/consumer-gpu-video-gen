# Consumer GPU video generation

Python pipelines that run two open video generation models, Wan 2.2 TI2V-5B and LTX-2 19B, on a
single consumer GPU by storing the weights of their largest parts as 4-bit integers, without
ComfyUI.

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-purple.svg" alt="MIT License"></a>
</p>

**Status:** working code with approximate memory readings from one RTX 5090 (32 GB), in
[`benchmarks/vram_usage.md`](benchmarks/vram_usage.md). Output quality against the
unquantised models has not been measured, and no other GPU has been tried.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/components-dark.svg">
    <img src="docs/assets/figures/components-light.svg" alt="The parts of each video model in the order they run, and which are stored as 4-bit integers. Wan 2.2 TI2V-5B: the T5 text encoder stays in bf16, the 5-billion-parameter DiT transformer gets INT4 weights, and the VAE decoder stays in bf16. LTX-2: the Gemma-3 text encoder and the 19-billion-parameter transformer get INT4 weights; the text connectors and the video VAE, audio VAE and vocoder stay in bf16. The INT4 parts are quantised on the CPU before they move to the GPU." width="792">
  </picture>
</p>

A video model's largest part is its transformer. LTX-2's has 19 billion parameters; at two bytes
each in bf16 that is about 38 GB, more than a 32 GB card holds. These pipelines load each
large part on the CPU, convert its weights to 4-bit integers (INT4) with Hugging Face's `quanto`
library, and only then move it to the GPU, so the full-size weights never have to fit in GPU
memory. The INT4 weights are widened back to bf16 for every matrix multiplication, so this saves
memory, not time. On an RTX 5090 the author read about 16 GB allocated for Wan 2.2 and about
22 GB for LTX-2 at the settings below ([memory readings](#memory-readings)).

## Try it

Wan 2.2 is the smaller model and the one to start with. It needs a CUDA GPU, this repository,
the Wan 2.2 code and the TI2V-5B weights.

```bash
git clone https://github.com/Lumi-node/consumer-gpu-video-gen
cd consumer-gpu-video-gen
pip install -r requirements.txt

git clone https://github.com/Wan-Video/Wan2.2
huggingface-cli download Wan-AI/Wan2.2-TI2V-5B --local-dir ./Wan2.2-TI2V-5B

python generate.py --model wan22 \
    --prompt "A fluffy cat walking through a sunny garden" \
    --checkpoint ./Wan2.2-TI2V-5B \
    --wan-repo ./Wan2.2
```

The Wan 2.2 code is imported from the clone; its own dependencies are listed in
`Wan2.2/requirements.txt`. The command loads the three parts, printing the memory allocated
after each, quantises the transformer, runs 30 denoising steps with a progress bar, and writes
33 frames at 1280×704 (about 1.4 seconds at 24 fps) to `output_wan22_<timestamp>.mp4`.

For LTX-2, put the diffusers-format folders of
[Lightricks/LTX-2](https://huggingface.co/Lightricks/LTX-2) that the code loads (`text_encoder`,
`tokenizer`, `transformer`, `vae`, `audio_vae`, `connectors`, `vocoder`, `scheduler`) in one
directory and pass it as the checkpoint. The single-file checkpoints in that repository are not
used.

```bash
python generate.py --model ltx2 \
    --prompt "A majestic eagle soaring through golden clouds" \
    --checkpoint ./LTX-2
```

LTX-2 runs at 640×448 from the command line. Its audio parts are loaded because the diffusers
pipeline needs them, but only the frames are saved.

## How it works

1. **Load large parts on the CPU.** The Wan 2.2 DiT transformer, and LTX-2's Gemma-3 text encoder
   and transformer, are read from disk into CPU memory in bf16.
2. **Quantise them there.** `quanto` replaces their weights with INT4 values plus scales
   (`quantize(model, weights=qint4)`, then `freeze`). This is weight-only quantisation: the
   activations and the arithmetic stay in bf16.
3. **Move them to the GPU.** The smaller parts (Wan 2.2's T5 text encoder and VAE; LTX-2's text
   connectors, video VAE, audio VAE and vocoder) are loaded straight to the GPU in bf16.
4. **Free memory during the run.** Wan 2.2 moves the transformer and the text encoder back to the
   CPU before the VAE decodes the frames. LTX-2 encodes the prompt first and moves the text encoder
   back to the CPU for the denoising loop (it keeps it on the GPU if the installed diffusers
   version's `encode_prompt` does not match), and turns on the diffusers VAE tiling and attention
   slicing. `generate.py` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to reduce
   fragmentation.

The code is in [`models/wan22.py`](models/wan22.py), [`models/ltx2.py`](models/ltx2.py) and
[`utils/fp4.py`](utils/fp4.py) (which applies the chosen precision). `--quantization int8` uses
8-bit weights instead, and `none` loads everything in bf16.

## Memory readings

The author's readings on one NVIDIA RTX 5090 (32 GB), CUDA 12.8, PyTorch 2.9.1, from
[`benchmarks/vram_usage.md`](benchmarks/vram_usage.md). The values are approximate, as written
there.

| Model and settings | bf16, not quantised | INT4 | Time with INT4 |
|---|---|---|---|
| Wan 2.2 TI2V-5B: 1280×704, 33 frames, 30 steps | ~25 GB | ~16 GB | ~50 s |
| LTX-2 19B: 640×448, 33 frames, 25 steps | ~67 GB (not a reading on this card) | ~22 GB | ~60 s |

How to read them:

- **They are readings, not peaks.** They come from `torch.cuda.memory_allocated()` at points in
  the run ([`utils/memory.py`](utils/memory.py)), not from the maximum. Short spikes, notably the
  VAE decode, are missed. Nor do they show the memory PyTorch reserves, which is at least as
  large and is what decides whether a run fails for lack of memory.
- **LTX-2 in bf16 does not fit on a 32 GB card,** so its ~67 GB cannot be a reading on this one.
  The file does not say how it was obtained.
- **The times have no baseline.** There is no bf16 time at the same settings on the same card.
  Weight-only INT4 is not expected to be faster than bf16.

<details>
<summary>By component, as recorded in benchmarks/vram_usage.md</summary>

Wan 2.2 TI2V-5B

| Part | bf16 | INT4 |
|---|---|---|
| T5 text encoder | ~11 GB | ~11 GB (not quantised) |
| VAE | ~3 GB | ~3 GB (not quantised) |
| DiT transformer | ~11 GB | ~3 GB |
| Reading during inference | ~25 GB | ~16 GB |
| Reading during VAE decode | | ~15 GB (after the offload) |

LTX-2 19B

| Part | bf16 | INT4 |
|---|---|---|
| Gemma-3 text encoder | ~27 GB | ~8 GB |
| Transformer | ~40 GB | ~10 GB |
| VAE and audio parts | ~5 GB | ~5 GB (not quantised) |
| Reading during inference | ~67 GB | ~22 GB |

</details>

**Not measured:** output quality against bf16 (there is no sample video or quality score in the
repository); any GPU other than the RTX 5090; the NVFP4, FP8 and step-caching options below;
LTX-2's text-encoder offload against a real LTX-2 checkout, which the code marks as still to be
checked. [`benchmarks/benchmark.py`](benchmarks/benchmark.py) measures time, peak memory and
PSNR against a bf16 run at the same seed; it has not been run for the numbers above.

## Reference

### Command line

`python generate.py` options, from [`generate.py`](generate.py):

| Option | Meaning | Default |
|---|---|---|
| `--model`, `-m` | `wan22` or `ltx2` | required |
| `--checkpoint`, `-c` | Model directory | required |
| `--wan-repo` | Path to the Wan 2.2 clone | required for `wan22` |
| `--prompt`, `-p` | Text prompt | required |
| `--negative-prompt` | What to avoid | Wan 2.2's default; `blurry, low quality` for LTX-2 |
| `--output`, `-o` | Output path | `output_<model>_<timestamp>.mp4` |
| `--frames` | Number of frames (4n+1 for Wan 2.2) | 33 |
| `--steps` | Denoising steps | 30 |
| `--guidance` | Guidance scale | 5.0 |
| `--seed` | Random seed, -1 for random | -1 |
| `--size` | `landscape` or `portrait` (Wan 2.2: 1280×704; LTX-2: 640×448) | `landscape` |
| `--fps` | Frames per second of the file | 24 |
| `--quantization`, `-q` | `int4`, `int8` or `none` | `int4` |
| `--device` | CUDA device | `cuda:0` |
| `--quiet` | Less output | off |

### Python API

Run from the repository root, so that `models` can be imported.

```python
from models.wan22 import Wan22Pipeline

pipeline = Wan22Pipeline(checkpoint_dir="./Wan2.2-TI2V-5B", wan_repo_path="./Wan2.2")
pipeline.load(quantization="int4")
video = pipeline.generate("A cat playing in a garden", num_frames=33, seed=42)
pipeline.save_video(video, "output.mp4")
```

```python
from models.ltx2 import LTX2Pipeline

pipeline = LTX2Pipeline(model_path="./LTX-2")
pipeline.load(quantization="int4")
frames = pipeline.generate("An eagle soaring through clouds", height=448, width=640, seed=42)
pipeline.save_video(frames, "eagle.mp4")
```

Complete scripts are in [`examples/`](examples/).

**Experimental, not measured.** `load(precision=...)` also accepts `"nvfp4"` and `"fp8"`, which
use `torchao` (commented out in `requirements.txt`) to run the matrix multiplications in 4-bit
or 8-bit floating point on cards that support it (NVFP4: RTX 50-series; FP8: RTX 40-series or
newer), and `"auto"`, which takes the first one the card and the installed libraries support,
in an order set by `goal` (`"memory"` or `"speed"`). `generate(cache=True)` reuses the
previous step's result on steps judged redundant. The hardware checks are in
[`utils/precision.py`](utils/precision.py).

### Benchmark harness

```bash
python benchmarks/benchmark.py --model wan22 \
    --checkpoint-dir ./Wan2.2-TI2V-5B --wan-repo ./Wan2.2 \
    --configs bf16 int4 --repeats 3 --output benchmarks/results.md
```

Every configuration runs the same prompt at the same seed; the report gives the median time,
peak memory and PSNR against the baseline. bf16 LTX-2 will not fit on a 32 GB card; compare
quantised configurations with each other, or lower the resolution or frame count.

### Repository layout

```
generate.py            command line
models/                Wan22Pipeline, LTX2Pipeline
utils/                 quantisation, precision selection, memory, step caching, profiling
benchmarks/            benchmark.py and the recorded memory readings (vram_usage.md)
examples/              one script per model
tests/                 unit tests for the precision, caching and benchmark helpers
docs/assets/figures/   README figure and the script that draws it
```

## Acknowledgements

- [Wan 2.2](https://github.com/Wan-Video/Wan2.2) by Alibaba's Wan team
- [LTX-2](https://github.com/Lightricks/LTX-2) by Lightricks
- [quanto](https://github.com/huggingface/optimum-quanto) by Hugging Face
- NVIDIA: the optimisations in its ComfyUI implementations inspired this code

## License

MIT. See [LICENSE](LICENSE).
