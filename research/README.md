# Research tools: why another GLM-5.3 Flash quant scores better

These scripts came out of trying to match the KL of another 4 bpw EXL3 build of GLM-5.3 Flash with stock exllamav3.
They work on one MoE layer at a time (layer 3, the first one) and run inside the quant image with the work folder
mounted at `/q` and the FP8 source at `/fp8`, e.g.

```bash
docker run --rm --gpus all --ipc host --entrypoint python -v ~/models/GLM-5.3-Flash-FP8-eb9eb208:/fp8:ro \
  -v ~/quant:/q -v "$PWD/research":/r:ro glm53-exl3-quant:8c593e4e /r/capture.py /fp8 3 --cal trace=/q/traces/big/cal_trace.safetensors:350
```

Each needs a whole GB10 (about 50 GB while capturing).

| Order | Script | What it does |
|---|---|---|
| 1 | `capture.py` | Records what layer 3's experts receive in normal inference (inputs, router picks and weights) into `/q/inverse/cap-3.pt` |
| 2 | `inverse.py` | Scores finished quants' layer-3 experts under four "rulers": all tokens equally, the expert's own tokens, own tokens weighted by router strength, and the whole expert's answer weighted by p² |
| 3 | `lab.py` | Quantises single expert matrices with exllamav3's own `quantize_exl3` under an exact Hessian and compares them with finished quants |
| 4 | `mkhess.py` | Writes exact layer-3 expert Hessians (one shared input table, a per-expert table for down) for `convert.py --hessians` |
| 5 | `lab2.py`, `mkhess2.py` | The same for per-expert Hessians blended from the shared table and each expert's routed tokens; `lab2.py` picks the mix on held-out text |
| – | `compareH.py`, `scramble.py` | Compare the converter's captured Hessian (dumped with a one-line hook in `finalize_capture_H`) with the exact one; check exllamav3's packed Hessian kernel |
| – | `tune.py` | Scale tuning: adjusts a finished quant's `suh`/`svh` per expert so its answers match the original on routed tokens |

What they found (layer 3, pinned layer-swap test, KL against FP8; seed luck alone moves this test by about 0.0013):

| Layer 3 quantised with | KL |
|---|---|
| stock exllamav3 1.6.7, two seeds | 0.0154, 0.0167 |
| exact Hessians (`mkhess.py`) | 0.0161 |
| blended per-expert Hessians (`mkhess2.py`, 80% own tokens) | 0.0157 |
| scale tuning on top of stock (`tune.py`) | 0.0164 |
| the other build | 0.0129 |

- exllamav3 1.6.7's converter captures a Hessian for the routed experts' inputs that does not match what the model
  sends them in normal inference (layer 3: diagonals correlate at 0.14). The packed accumulation kernel is exact,
  so the difference comes from the capture pass's inputs. Fixing it halves the error on the converter's own
  objective but moves KL only within seed noise.
- On the whole expert's answer, the other build's error is 0.28× ours on stock text; the blended Hessians reach
  0.475× (vs its 0.41×) on held-out text, yet KL barely moves. Its edge is in something these error measures don't
  capture.
