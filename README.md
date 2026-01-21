# MAIN: Mutual Alignment with INstructions

MAIN is a framework for improving instruction-following capabilities of Large Language Models (LLMs) through mutual alignment training. The approach iteratively trains forward (instruction-to-response) and reverse (response-to-instruction) models to generate high-quality synthetic instruction-response pairs for instruction tuning.

## Project Status

This project is currently in active development.

## Features

- **Mutual Alignment Training**: Iteratively train forward and reverse models to improve data quality
- **Synthetic Data Generation**: Generate high-quality instruction-response pairs from unlabeled text
- **Distributed Training**: Support for multi-GPU training with DeepSpeed
- **Efficient Inference**: Fast inference with vLLM for large-scale data generation

## Requirements

- Python 3.8+
- PyTorch
- CUDA-compatible GPU(s) with at least 80GB VRAM (A100 recommended)
- See `requirements.txt` for full dependencies

## Installation

```bash
git clone https://github.com/microsoft/MAIN.git
cd MAIN
pip install -r requirements.txt
```

## Quick Start

### 1. Prepare Seed Data

```bash
bash data/seed/download.sh
python data/seed/convert.py
```

### 2. Run Mutual Alignment Training

```bash
sh -x run_MAIN.sh
```

### 3. Process Unlabeled Data (Optional)

```bash
python data/unlabelled/falcon_refinedweb.py
```

## Third-Party Code and Dependencies

This project uses the following third-party libraries and tools:

| Library | License | Description |
|---------|---------|-------------|
| [Transformers](https://github.com/huggingface/transformers) | Apache 2.0 | Hugging Face Transformers library for model training |
| [DeepSpeed](https://github.com/microsoft/DeepSpeed) | Apache 2.0 | Deep learning optimization library for distributed training |
| [vLLM](https://github.com/vllm-project/vllm) | Apache 2.0 | High-throughput LLM serving engine |
| [PyTorch](https://github.com/pytorch/pytorch) | BSD-3-Clause | Deep learning framework |
| [FastChat](https://github.com/lm-sys/FastChat) | Apache 2.0 | Training and serving framework for LLMs |
| [PEFT](https://github.com/huggingface/peft) | Apache 2.0 | Parameter-efficient fine-tuning |
| [TRL](https://github.com/huggingface/trl) | Apache 2.0 | Transformer Reinforcement Learning |

## Contributing

This project welcomes contributions and suggestions. Most contributions require you to agree to a
Contributor License Agreement (CLA) declaring that you have the right to, and actually do, grant us
the rights to use your contribution. For details, visit [https://cla.opensource.microsoft.com](https://cla.opensource.microsoft.com).

When you submit a pull request, a CLA bot will automatically determine whether you need to provide
a CLA and decorate the PR appropriately (e.g., status check, comment). Simply follow the instructions
provided by the bot. You will only need to do this once across all repos using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft
trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/en-us/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship.
Any use of third-party trademarks or logos are subject to those third-party's policies.

## License

This project is licensed under the MIT License - see the [LICENSE.txt](LICENSE.txt) file for details.
