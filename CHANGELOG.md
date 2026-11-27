# Shifter changelog

## 0.1.0

Shifter runs SQ and SHI quantized language models on local NVIDIA GPUs and
serves them through an OpenAI-compatible API with streaming.

- Support Qwen3.5-family dense and MoE models with native CUDA.
- Load the six published Shifter GGUF checkpoints by Hugging Face repository
  ID or local path. Upgrade Shifter and the checkpoint together when
  replacing an earlier download.
- Enable MTP on compatible checkpoints and configure context size and
  concurrent requests.
- Save and reuse prepared weights with the optional `--prepared-cache` flag.
- Install Engine and Quant together with one source install and the `shifter` CLI.
