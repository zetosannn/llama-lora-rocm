# llama-lora-rocm

Minimal LoRA fine-tuning of [Llama](https://huggingface.co/meta-llama) models on AMD GPUs (Instinct / Radeon) using PyTorch ROCm + 🤗 [PEFT](https://github.com/huggingface/peft).

This is the smallest reproducible setup I keep around to fine-tune a 7B/8B Llama on a single MI300X or RX 7900 XTX without any ROCm-incompatible deps. Mostly an excuse to learn PEFT internals; not optimized for throughput.

## What's inside

```
.
├── train.py            # SFT training loop with PEFT LoRA
├── infer.py            # Load base + LoRA adapter and generate
├── data/
│   └── alpaca_mini.jsonl  # Tiny instruction-tuning sample (200 rows)
├── configs/
│   └── llama3-8b-lora.yaml
├── requirements.txt
└── README.md
```

## Hardware tested

- AMD Instinct MI300X (192 GB HBM3) — Llama-3-8B fits in fp16 with batch 8 + grad accum 4
- AMD Radeon RX 7900 XTX (24 GB) — Llama-3-8B in 4-bit needs `bitsandbytes-rocm` fork; fp16 OOMs

## Setup

```bash
# PyTorch with ROCm wheels (6.1)
pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/rocm6.1
pip install -r requirements.txt
```

Quick GPU sanity check:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If `bitsandbytes` import fails (it usually does on ROCm), you have two options:

1. Skip 4-bit and run fp16 (`--dtype float16` in `train.py`)
2. Build [bitsandbytes-rocm](https://github.com/ROCm/bitsandbytes) from source

## Train

```bash
python train.py \
  --model meta-llama/Meta-Llama-3-8B \
  --dataset data/alpaca_mini.jsonl \
  --output ./checkpoints/llama3-8b-alpaca-lora \
  --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
  --epochs 1 --batch-size 4 --grad-accum 4 \
  --lr 2e-4 --max-seq-len 1024
```

## Inference with adapter

```bash
python infer.py \
  --base meta-llama/Meta-Llama-3-8B \
  --adapter ./checkpoints/llama3-8b-alpaca-lora \
  --prompt "Explain LoRA in one paragraph."
```

## Notes / caveats

- ROCm + Flash Attention: I currently fall back to PyTorch SDPA on Radeon (FA-2 ROCm only stable on MI300X for me). Speed loss is around 1.3-1.5x for long contexts.
- `gradient_checkpointing=True` is the easiest VRAM win; expect ~30% slowdown.
- The included `alpaca_mini.jsonl` is a 200-row toy sample for smoke-testing only. Swap in your dataset for real runs.

## License

MIT.
