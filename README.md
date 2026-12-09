# Nosia v4 · Qwen4 on one NVIDIA DGX Spark

Run four local coding sessions side by side. Nosia v4 serves [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) with [TensorFold](https://github.com/ashhart/TensorFold), giving each session **524,288 tokens** for prompt and reply combined.

[Measured on one Spark](docs/benchmarks/nosia-v4/CARD.md): **177 tokens/s** generating code for one request; **239 tokens/s total** across four short code requests.

## Quick start

You’ll need Git, Python 3, curl, the [Hugging Face CLI (`hf`)](https://huggingface.co/docs/huggingface_hub/guides/cli) and [Docker with NVIDIA GPU support](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). On the 128 GB Spark, allow 94 GiB of available memory at startup and about 57 GiB of disk for weights, plus space for the image.

Pull the v4 image from GHCR. If the package is private, first run `docker login ghcr.io` with an account that has read access. For offline installs, [transfer the image archive](docs/qwen4-fp8.md#nosia-v4-image-and-verification); a [source-built profile with two 1,048,576-token windows](docs/serving.md#source-built-profiles) is also available.

```bash
git clone https://github.com/nosia-ai/nosia-qwen4-spark.git
cd nosia-qwen4-spark

docker pull ghcr.io/nosia-ai/qwen4-tensorfold:v4
hf download Qwen/Qwen4-35B-A3B-FP8 \
  --revision 4d35041fcd017a5608bd83bb65388757919d029c \
  --local-dir "$HOME/models/hf/Qwen/Qwen4-35B-A3B-FP8"
hf download RadixArk/Qwen4-35B-A3B-Dflash2 config.json model.safetensors \
  --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7

./start.sh
curl -fsS http://127.0.0.1:8888/v1/models  # lists Qwen4-35B-A3B-FP8
```

Once installed, `./start.sh` starts v4 by default; no `.env` is needed. Run `opencode` from this directory to start coding, or point an OpenAI-compatible client at `http://127.0.0.1:8888/v1` with model `Qwen4-35B-A3B-FP8`.

[Serving guide](docs/serving.md) · [Benchmarks and public submissions](docs/qwen4-fp8.md#nosia-v4-benchmark) · [Changelog](CHANGELOG.md)

Maintained by [Nosia AI](https://github.com/nosia-ai), based on [MiaAI-Lab’s Qwen3.8-Flash-Next recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold). [MIT license for the recipe](LICENSE) · [Credits and third-party licenses](CREDITS.md).
