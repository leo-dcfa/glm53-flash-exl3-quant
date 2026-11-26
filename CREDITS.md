# Credits

This repository is a thin layer of scripts. The work that makes it possible was done by others.

## Model

- **[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)** by [Z.ai](https://huggingface.co/zai-org): the
  model, its training and its official FP8 release, which every quant here starts from. Its licence, on the model
  card, governs any use of the weights. No weights are part of this repository; `fetch.sh` downloads them.

## Quantisation and evaluation

- **[exllamav3](https://github.com/turboderp-org/exllamav3)** by turboderp (MIT): the EXL3 format, the converter
  (`convert.py`), and the evaluation tools these scripts call (`eval/qbench.py`, `eval/model_diff.py`,
  `sc_trace.py`, `eval/qbench_prompts.py`). The patches in `patches/` modify two of its files; see `NOTICE`.
- **NVIDIA's [PyTorch container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch)**, the base image,
  under NVIDIA's own terms.
- **[Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold)**
  by Mia's AI Lab: a published quant of the same model and format, used here only as a yardstick when scoring.
