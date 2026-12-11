#!/usr/bin/env python3
"""README figures for consumer-gpu-video-gen. Run: python3 figures.py (writes into ..).

Which component is quantised comes from the code, not from the old README:
  - Wan 2.2: models/wan22.py, Wan22Pipeline.load(): T5 and VAE are loaded in bf16;
    only the DiT goes through apply_precision().
  - LTX-2: models/ltx2.py, LTX2Pipeline.load(): text encoder and transformer go
    through _prepare_component(); VAE, audio VAE, connectors and vocoder do not.
  - Quantised on the CPU before .to(device): utils/fp4.py, quantizes_on_cpu().
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from figkit import Fig  # noqa: E402

OUT = HERE.parent


def components() -> Fig:
    """The parts of each model, with the INT4 ones lit, in pipeline order."""
    f = Fig(
        760, 330,
        "The parts of each video model in the order they run, and which are stored as 4-bit "
        "integers. Wan 2.2 TI2V-5B: the T5 text encoder stays in bf16, the 5-billion-parameter "
        "DiT transformer gets INT4 weights, and the VAE decoder stays in bf16. LTX-2: the "
        "Gemma-3 text encoder and the 19-billion-parameter transformer get INT4 weights; the "
        "text connectors and the video VAE, audio VAE and vocoder stay in bf16. The INT4 parts "
        "are quantised on the CPU before they move to the GPU.",
    )
    xs = [24, 210, 396, 582]
    w, h = 154, 70

    f.tag(24, 22, "Wan 2.2 TI2V-5B")
    y1 = 34
    f.box(xs[0], y1, w, h, "T5 text encoder", "bf16, not quantised", id="w_te")
    f.box(xs[2], y1, w, h, "DiT transformer", "5B, INT4 weights", kind="accent", id="w_tr")
    f.box(xs[3], y1, w, h, "VAE decoder", "bf16, not quantised", id="w_vae")
    f.link("w_te", "w_tr")
    f.link("w_tr", "w_vae")

    f.tag(24, 140, "LTX-2 19B")
    y2 = 152
    f.box(xs[0], y2, w, h, "Gemma-3 encoder", "text encoder, INT4 weights", kind="accent",
          id="l_te")
    f.box(xs[1], y2, w, h, "Text connectors", "bf16, not quantised", id="l_con")
    f.box(xs[2], y2, w, h, "Transformer", "19B, INT4 weights", kind="accent", id="l_tr")
    f.box(xs[3], y2, w, h, "Decoders", "video VAE, audio VAE, vocoder: bf16", id="l_dec")
    f.link("l_te", "l_con")
    f.link("l_con", "l_tr")
    f.link("l_tr", "l_dec")

    f.text(24, 252, "The text encoder runs once per video, the transformer at every denoising "
           "step, the decoders once at the end.", "q")
    for x, kind, label in ((24, "accent", "INT4 weights, quantised on the CPU with quanto"),
                           (400, "plain", "bf16, not quantised")):
        f.raw(f'<rect class="b-{kind}" x="{x}" y="270" width="14" height="14" rx="3"/>')
        f.text(x + 22, 281.5, label, "label")
    f.text(24, 316, "The full-size weights of the INT4 parts never have to fit in GPU memory.",
           "say")
    return f


if __name__ == "__main__":
    print(components().save(OUT / "components"))
