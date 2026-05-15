"""
finetune.py
QLoRA fine-tuning via HuggingFace SFTTrainer + peft (no Unsloth).

On CUDA: loads model in 4-bit (NF4) via bitsandbytes — fits 9B in ~6 GB VRAM.
On CPU:  loads model in float16 — RAM requirement ~18 GB for 9B parameters.
         For 12 GB RAM, use --model nemotron (4B, ~8 GB in float16) or add swap.

Usage:
    python finetune.py                  # full 3-epoch run
    python finetune.py --model nemotron # lighter model for 12 GB RAM
    python finetune.py --epochs 1       # quick 1-epoch validation run

IMPORTANT — hf_model_id:
    GGUF files (used by llama.cpp for inference) cannot be loaded by
    AutoModelForCausalLM. Training needs the original HuggingFace safetensors
    weights. Set hf_model_id in FINETUNE_CONFIG to the HF Hub repo ID
    matching your model before running.
    Example: "Qwen/Qwen2.5-7B-Instruct" or "nvidia/Nemotron-3-Nano-4B-Instruct"
"""

import json
import logging
import argparse
from pathlib import Path

FINETUNE_CONFIG: dict = {
    # HuggingFace Hub model ID — NOT the GGUF path from config.py.
    # Training requires HF safetensors weights. Set this before running.
    "hf_model_id":  "Qwen/Qwen2.5-0.5B-Instruct",
    "data_path":    "./training_data.json",
    "output_dir":   "./finetuned_adapter",
    "r":            8,      # LoRA rank — lower = less RAM; 8 safe for 12 GB
    "lora_alpha":   16,     # scaling = 2× rank is standard
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "v_proj"],
    "max_seq_length": 1024,  # covers 95% of samples; keeps RAM low
    "batch_size":   1,       # must be 1 on 12 GB shared RAM
    "grad_accum":   8,       # effective batch = 8
    "epochs":       3,
    "learning_rate": 2e-4,
    "warmup_steps": 5,
    "save_steps":   50,
    "logging_steps": 1,
    "gradient_checkpointing": False,  # True saves RAM but is unusably slow on CPU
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
    """Run QLoRA fine-tuning via HuggingFace SFTTrainer. Returns adapter output dir."""
    if config is None:
        config = FINETUNE_CONFIG

    # Lazy imports — pulled in only when training runs, so the module stays
    # importable by the test suite without a GPU or large model download.
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
    from peft import LoraConfig, get_peft_model, TaskType
    from trl import SFTTrainer, SFTConfig
    from datasets import Dataset

    hf_model_id = config["hf_model_id"]
    logging.info("Loading base model: %s", hf_model_id)

    use_cuda = torch.cuda.is_available()

    if use_cuda:
        # 4-bit NF4 quantization — fits 9B in ~6 GB VRAM
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            hf_model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
        )
        logging.info("Loaded in 4-bit NF4 (CUDA)")
    else:
        # CPU path: float16 reduces RAM vs float32; no 4-bit (requires CUDA).
        # 9B model needs ~18 GB — add swap or use a smaller hf_model_id.
        model = AutoModelForCausalLM.from_pretrained(
            hf_model_id,
            torch_dtype=torch.float16,
            device_map="cpu",
            low_cpu_mem_usage=True,
        )
        logging.info("Loaded in float16 (CPU) — ensure enough RAM + swap")

    tokenizer = AutoTokenizer.from_pretrained(hf_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora_cfg = LoraConfig(
        r=config["r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        target_modules=config["target_modules"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_cfg)

    if config["gradient_checkpointing"]:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()

    raw = load_training_data(config["data_path"])
    prompts = [format_prompt(s) for s in raw]
    dataset = Dataset.from_dict({"text": prompts})

    Path(config["output_dir"]).mkdir(parents=True, exist_ok=True)

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            output_dir=config["output_dir"],
            num_train_epochs=config["epochs"],
            per_device_train_batch_size=config["batch_size"],
            gradient_accumulation_steps=config["grad_accum"],
            learning_rate=config["learning_rate"],
            warmup_steps=config["warmup_steps"],
            save_steps=config["save_steps"],
            logging_steps=config["logging_steps"],
            max_length=config["max_seq_length"],
            dataset_text_field="text",
            fp16=False,
            bf16=False,
            optim="adamw_torch",
            dataloader_pin_memory=False,  # required on CPU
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
    parser.add_argument("--model", default=None,
                        help="Override hf_model_id (HF Hub repo ID, not GGUF key)")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = FINETUNE_CONFIG.copy()
    if args.model:
        cfg["hf_model_id"] = args.model
    if args.epochs:
        cfg["epochs"] = args.epochs

    adapter_dir = train(cfg)
    print(f"\nTraining complete. Adapter: {adapter_dir}")
    print("Next: python merge_and_export.py")
