"""
finetune.py
QLoRA fine-tuning via Unsloth.

Usage:
    python finetune.py                  # full 3-epoch run on qwen
    python finetune.py --model gemma    # fallback if qwen OOMs (~7 GB footprint)
    python finetune.py --epochs 1       # quick 1-epoch validation run
"""

import json
import logging
import argparse
from pathlib import Path

from config import AVAILABLE_MODELS

# Import heavy training deps lazily inside train() so this module is importable
# by the test suite without requiring unsloth/trl/torch to be installed.
FastLanguageModel = None  # populated inside train()
SFTTrainer = None
TrainingArguments = None
Dataset = None

FINETUNE_CONFIG: dict = {
    "base_model":    "qwen",
    "data_path":     "./training_data.json",
    "output_dir":    "./finetuned_adapter",
    "r":             8,           # LoRA rank — lower = less RAM; 8 safe for 12 GB
    "lora_alpha":    16,          # scaling = 2× rank is standard
    "lora_dropout":  0.05,
    "target_modules": ["q_proj", "v_proj"],
    "max_seq_length": 1024,       # covers 95% of samples; keeps RAM low
    "batch_size":    1,           # must be 1 on 12 GB shared RAM
    "grad_accum":    8,           # effective batch = 8
    "epochs":        3,
    "learning_rate": 2e-4,
    "warmup_steps":  5,
    "save_steps":    50,
    "logging_steps": 10,
    "gradient_checkpointing": True,  # required to fit in 12 GB
}

ALPACA_TEMPLATE = (
    "Below is an instruction that describes a task, paired with input "
    "that provides further context. Write a response that appropriately "
    "completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n{output}"
)

ALPACA_TEMPLATE_NO_INPUT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n{output}"
)


def load_training_data(path: str) -> list[dict]:
    """Load and validate Alpaca-format training samples from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    required = {"instruction", "input", "output"}
    for i, sample in enumerate(data):
        missing = required - set(sample.keys())
        if missing:
            raise ValueError(f"Sample {i} missing keys: {missing}")
    logging.info("Loaded %d training samples from %s", len(data), path)
    return data


def format_prompt(sample: dict) -> str:
    """Format a single Alpaca sample into a prompt string for training."""
    if sample.get("input", "").strip():
        return ALPACA_TEMPLATE.format(**sample)
    return ALPACA_TEMPLATE_NO_INPUT.format(
        instruction=sample["instruction"], output=sample["output"]
    )


def train(config: dict | None = None) -> str:
    """Run QLoRA fine-tuning via Unsloth. Returns the adapter output directory."""
    global FastLanguageModel, SFTTrainer, TrainingArguments, Dataset

    if config is None:
        config = FINETUNE_CONFIG

    # Lazy imports — only pulled in when actually training.
    from unsloth import FastLanguageModel as _FLM
    from trl import SFTTrainer as _SFT
    from transformers import TrainingArguments as _TA
    from datasets import Dataset as _DS

    FastLanguageModel = _FLM
    SFTTrainer = _SFT
    TrainingArguments = _TA
    Dataset = _DS

    model_path = AVAILABLE_MODELS[config["base_model"]]
    logging.info("Loading base model: %s from %s", config["base_model"], model_path)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=config["max_seq_length"],
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=config["r"],
        target_modules=config["target_modules"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        bias="none",
        use_gradient_checkpointing=config["gradient_checkpointing"],
    )

    raw = load_training_data(config["data_path"])
    prompts = [format_prompt(s) for s in raw]
    dataset = Dataset.from_dict({"text": prompts})

    Path(config["output_dir"]).mkdir(parents=True, exist_ok=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=config["max_seq_length"],
        args=TrainingArguments(
            output_dir=config["output_dir"],
            num_train_epochs=config["epochs"],
            per_device_train_batch_size=config["batch_size"],
            gradient_accumulation_steps=config["grad_accum"],
            learning_rate=config["learning_rate"],
            warmup_steps=config["warmup_steps"],
            save_steps=config["save_steps"],
            logging_steps=config["logging_steps"],
            fp16=False,
            bf16=False,
            optim="adamw_torch",
        ),
    )

    logging.info("Starting training…")
    trainer.train()
    model.save_pretrained(config["output_dir"])
    tokenizer.save_pretrained(config["output_dir"])
    logging.info("Adapter saved to %s", config["output_dir"])
    return config["output_dir"]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="Override base_model (e.g. gemma)")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    args = parser.parse_args()

    cfg = FINETUNE_CONFIG.copy()
    if args.model:
        cfg["base_model"] = args.model
    if args.epochs:
        cfg["epochs"] = args.epochs

    adapter_dir = train(cfg)
    print(f"\nTraining complete. Adapter: {adapter_dir}")
    print("Next: python merge_and_export.py")
