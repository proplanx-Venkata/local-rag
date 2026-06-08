"""
merge_and_export.py
Merge LoRA adapter into the base model, then export to GGUF.
Run AFTER finetune.py completes.

Usage:
    python merge_and_export.py

Before running, update MERGE_CONFIG["convert_script"] to the absolute path of
convert_hf_to_gguf.py inside your local llama.cpp clone. Example:
    r"C:\Users\YOUR_USERNAME\llama.cpp\convert_hf_to_gguf.py"
"""

import os
import subprocess
import logging
from pathlib import Path

from config import AVAILABLE_MODELS

MERGE_CONFIG: dict = {
    "base_model":    "qwen",
    "adapter_dir":   "./finetuned_adapter",
    "merged_dir":    "./finetuned_merged",
    "gguf_dir":      "./models_finetuned",
    "gguf_filename": "qwen3.5-9b-rag-finetuned-Q4_K_M.gguf",
    "quant_type":    "q4_k_m",
    # UPDATE THIS to your local llama.cpp path before running
    "convert_script": r"C:\path\to\llama.cpp\convert_hf_to_gguf.py",
}


def merge_adapter(config: dict) -> None:
    """Merge LoRA adapter weights into the base model and save as HF format."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_path = AVAILABLE_MODELS[config["base_model"]]
    logging.info("Loading base model for merge: %s", base_path)

    base = AutoModelForCausalLM.from_pretrained(
        base_path, torch_dtype="auto", device_map="cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(config["adapter_dir"])
    model = PeftModel.from_pretrained(base, config["adapter_dir"])
    model = model.merge_and_unload()

    Path(config["merged_dir"]).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(config["merged_dir"])
    tokenizer.save_pretrained(config["merged_dir"])
    logging.info("Merged model saved to %s", config["merged_dir"])


def convert_to_gguf(config: dict) -> str:
    """Convert merged HF model to GGUF via llama.cpp convert script. Returns GGUF path."""
    Path(config["gguf_dir"]).mkdir(parents=True, exist_ok=True)
    out_path = os.path.join(config["gguf_dir"], config["gguf_filename"])

    cmd = [
        "python", config["convert_script"],
        config["merged_dir"],
        "--outfile", out_path,
        "--outtype", config["quant_type"],
    ]
    logging.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    logging.info("GGUF saved to %s", out_path)
    return out_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    convert_script = MERGE_CONFIG["convert_script"]
    if "path\\to\\llama.cpp" in convert_script:
        raise SystemExit(
            "ERROR: Update MERGE_CONFIG['convert_script'] to your local llama.cpp path "
            "before running merge_and_export.py"
        )

    merge_adapter(MERGE_CONFIG)
    gguf_path = convert_to_gguf(MERGE_CONFIG)

    print(f"\nExport complete: {gguf_path}")
    print("Add 'qwen_finetuned' to AVAILABLE_MODELS in config.py")
    print("Then: python rag_query.py --model qwen_finetuned")
