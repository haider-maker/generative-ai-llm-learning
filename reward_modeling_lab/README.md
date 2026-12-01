# GPT-2 Reward Modeling with LoRA

## Overview
Implemented a GPT-2 reward model using LoRA and Hugging Face TRL to learn preferences between chosen and rejected responses.

## Dataset
[Dahoas/synthetic-instruct-gptj-pairwise](https://huggingface.co/datasets/Dahoas/synthetic-instruct-gptj-pairwise)

- Training samples: 26,433
- Evaluation samples: 6,609

## Configuration
- Base model: GPT-2
- Fine-tuning: LoRA (r=8, alpha=32)
- Trainer: TRL RewardTrainer
- Epochs: 3
- GPU: NVIDIA Tesla T4

## Results

| Metric | Result |
|---|---:|
| Training loss | 0.0144 |
| Evaluation loss | 0.0234 |
| Evaluation accuracy | 99.09% |
| Reward margin | 14.37 |

