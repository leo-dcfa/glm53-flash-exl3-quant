# EXL3 quants of GLM-5.3 Flash, made and measured from scratch

Scripts for making an [EXL3](https://github.com/turboderp-org/exllamav3) quant of a model on one GPU, and for
measuring honestly how close it stays to the original. Built for GLM-5.3 Flash at 4 bits per weight on its routed
experts (everything else unquantised), on GB10 machines (DGX Spark class, 128 GB), but nothing here is specific to
that model: `SRC`, `TAG`, `BITS` or `RECIPE` point it at another.

Status: **work in progress.** The tooling works and is what produced the numbers below; the quant itself is still
being improved, and no weights are published yet.

## Why make your own

An EXL3 checkpoint is billions of rounded numbers that nobody can audit by eye. Starting from the model maker's
official release, with a pinned converter, your own calibration text and your own scripts, you know exactly what
went into the weights you serve.

## What you need

- A CUDA GPU with enough memory for one layer of the model plus its calibration activations (a GB10 does GLM-5.3
  Flash comfortably), Docker with the NVIDIA runtime, and disk for the source model and the quant.
- About 20 minutes per MoE layer on one GB10 for GLM-5.3 Flash: 14 to 20 hours for a full quant.

## Quick start

```bash
docker build -t exl3-quant:8c593e4e .                    # exllamav3 at a pinned commit (see Dockerfile)
./fetch.sh zai-org/GLM-5.3-Flash-FP8 <revision>          # the source model, pinned, into ~/models
cp local.env.example local.env                           # optional: your paths and image tag
nohup ./convert.sh base > ~/quant/logs/convert-base.log 2>&1 &   # quantise; rerun to resume
./qbench.sh wiki                                         # score against the source model
```

## The scripts

| Script | What it does |
|---|---|
| `convert.sh <variant>` | Quantise `SRC` into `~/models/<TAG>-<variant>`. Variants change one setting at a time (list in the script). |
| `qbench.sh [sets]` | Score every finished quant, plus any in `COMPARE`, against the source: KL divergence, perplexity, noise floor. |
| `layerdiff.sh <layer> <label> <dir>` | The layer swap test: one quantised layer in the otherwise untouched source model, about 45 minutes. |
| `traces.sh cal\|eval` | Calibration and test text from the model's own answers, through any OpenAI-compatible server. |
| `make-mix.py` | A calibration file of the bundled text followed by the model's own answers. |
| `coverage.sh [name=file ...]` | How many calibration tokens the router sends to each expert, per layer. |
| `fetch.sh`, `status.sh` | Pinned downloads; one progress line per machine. |
| `patches/` | Optional converter changes (pooled input scales, no refit, seed offset), built from the image's own files. |

## Things we learned the hard way

- **A resumed exllamav3 job can change codebook.** `--codebook` defaults to `mul1`, so `--resume` without it
  silently swaps a saved `mcg` for `mul1`, with one warning line. `convert.sh` passes the saved codebook back.
- **The layer swap test was not reproducible until pinned.** Triton autotunes kernels per process, so the reference
  itself drifted between runs, and EXL3 experts sum their outputs with atomics. `layerdiff.sh` sets
  `EXL3_MOE_RECON_DET=1` and caches Triton's choices on disk (`TRITON_CACHE_AUTOTUNING=1`); the same file now scores
  the same to every digit.
- **One layer's score moves a lot with the random seed.** On GLM-5.3 Flash layer 3, two seeds of the same method
  gave KL 0.0156 and 0.0236. Gaps smaller than that need several seeds, or the whole model, to mean anything.
- **Short options can end a conversion early.** NVIDIA's CUTLASS DSL in the PyTorch image parses `sys.argv` and reads
  `-hb` as `-h`; the converter then exits 0 at the first MoE layer, looking finished. Use long option names.
- **Per-expert Hessians need far more calibration text than the default.** Each expert's own Hessian is
  hidden-size wide (4,096 for GLM-5.3 Flash), and with the default 512,000 tokens the rarest experts are routed only
  a few hundred. `coverage.sh` shows the spread for your own calibration files.

## Results so far (GLM-5.3 Flash, 4 bpw routed experts)

Mean KL divergence against the official FP8 release, whole model, exllamav3's `qbench`. Lower is better; the noise
floor is the reference's own score with tiny arithmetic noise added, the best any quant could reach. A published
quant of the same format and size is shown for scale.

| Test set | Noise floor | `base` (bundled calibration) | `trace` (own answers) | [Mia-AiLab 4bpw](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold) |
|---|---|---|---|---|
| wikitext | 0.0179 | 0.0518 | 0.0606 | 0.0477 |
| general (chat, code, maths) | 0.0102 | 0.0325 | 0.0325 | 0.0280 |
| tools (tool calls) | 0.0039 | 0.0119 | 0.0126 | 0.0114 |

`base` here used the `mul1` codebook (the resume issue above); `trace` and the published quant use `mcg`.

## Licence and credits

Apache License 2.0 for this repository's own scripts ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). The converter and
evaluation tools are exllamav3's, the model is Z.ai's: see [`CREDITS.md`](CREDITS.md). No model weights are in this
repository.
