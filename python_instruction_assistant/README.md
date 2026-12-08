
# Python Instruction-Following Assistant

## Project Overview

A practical Generative AI project exploring supervised fine-tuning (SFT) of a pretrained Large Language Model using Parameter-Efficient Fine-Tuning (PEFT) and Low-Rank Adaptation (LoRA).

The objective is to adapt a pretrained language model to follow Python programming instructions, generate Python code, explain programming concepts, and assist with simple debugging tasks.

## Project Objectives

- Understand the instruction fine-tuning workflow.
- Establish a pretrained model as a baseline.
- Fine-tune the model using LoRA.
- Understand completion-only loss.
- Compare the original and fine-tuned models.
- Evaluate the generated responses.

## Model and Dataset

| Component | Configuration |
|---|---|
| Base model | facebook/opt-350m |
| Dataset | CodeAlpaca 20K |
| Dataset examples | 20,022 |
| Training examples | 16,017 |
| Evaluation examples | 4,005 |
| Training platform | Google Colab |
| GPU | NVIDIA Tesla T4 |
| Framework | PyTorch |
| Fine-tuning | Supervised Fine-Tuning |
| Adaptation | LoRA |
| Training framework | Hugging Face TRL |

## Dataset Preparation

The CodeAlpaca dataset contains three fields:

- `instruction`: Task or instruction.
- `input`: Optional additional context.
- `output`: Expected response.

The dataset was formatted into prompt-completion pairs.

Prompt format:

```text
### Instruction:
{instruction}

### Input:
{input}

### Response:
```

The input section is included only when additional context is available.

The dataset was divided into training and evaluation sets using an 80/20 split with random seed 42.

## LoRA Configuration

```python
LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.1,
    task_type=TaskType.CAUSAL_LM
)
```

Trainable parameters:

- Trainable: 1,572,864
- Total: 332,769,280
- Trainable percentage: 0.4727%

## Training Configuration

| Parameter | Value |
|---|---:|
| Epochs | 1 |
| Training batch size | 2 |
| Evaluation batch size | 2 |
| Gradient accumulation | 4 |
| Learning rate | 0.0002 |
| Maximum sequence length | 512 |
| Precision | FP16 |
| Gradient checkpointing | Enabled |
| Completion-only loss | Enabled |

Completion-only loss ensures that prompt tokens are masked and only completion tokens contribute to the training loss.

## Training Results

| Metric | Result |
|---|---:|
| Training loss (epoch log) | 1.300744 |
| Validation loss | 1.377841 |
| Trainer-reported training loss | 1.447891 |
| Mean token accuracy | 69.9741% |
| Training steps | 2,003 |
| Training runtime | 1,648.79 seconds |

## Model Evaluation

The original OPT-350M model and the LoRA fine-tuned model were compared using identical generation settings.

Initial observations:

- The baseline model frequently repeated the input prompt.
- The fine-tuned model showed better response formatting and some improvement in instruction following.
- Generated Python code was not consistently logically correct.
- Explanations could contain factual inaccuracies.
- Debugging performance remained limited.

These observations are qualitative and based on three initial test instructions. They do not establish general performance improvement.

See [Model Comparison](evaluation/model_comparison.md).

## Technology Stack

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Hugging Face TRL
- PEFT
- LoRA
- Google Colab
- Google Drive

## Project Storage

The project code and notebook are maintained in this GitHub repository.

The following artifacts are stored separately in Google Drive:

- Processed training and evaluation datasets.
- Fine-tuned LoRA adapter.
- Model checkpoints and training outputs.

The base model can be downloaded again from Hugging Face.

## Future Development

This project is intended to be extended after studying human preference learning and reward modelling.

Potential future extensions:

- Human preference data collection.
- Reward model training.
- Preference-based alignment.
- Comparison of SFT and preference-aligned models.

These extensions have not yet been implemented.

## Current Status

**Phase 1: Baseline model — Completed**

**Phase 2: LoRA-based supervised fine-tuning — Completed**

**Phase 3: Human preference and reward modelling — Planned**

---

This project is part of my practical learning journey in Generative AI and Large Language Models.
