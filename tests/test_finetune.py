"""
tests/test_finetune.py
TDD tests for finetune.py — all heavy dependencies mocked.
"""

import json
import os
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock


# ── Helpers ──────────────────────────────────────────────────────────────────

def _make_mock_train_fn(config):
    """Return a callable that exercises train() with unsloth mocked out."""
    mock_model = MagicMock()
    mock_tokenizer = MagicMock()
    mock_peft_model = MagicMock()

    with patch.dict("sys.modules", {
        "unsloth": MagicMock(),
        "trl": MagicMock(),
        "datasets": MagicMock(),
        "transformers": MagicMock(TrainingArguments=MagicMock()),
    }):
        import importlib
        import finetune as ft
        importlib.reload(ft)

        with patch("finetune.FastLanguageModel") as mock_flm, \
             patch("finetune.SFTTrainer") as mock_trainer_cls, \
             patch("finetune.TrainingArguments") as mock_ta, \
             patch("finetune.Dataset") as mock_ds:

            mock_flm.from_pretrained.return_value = (mock_model, mock_tokenizer)
            mock_flm.get_peft_model.return_value = mock_peft_model
            mock_trainer_cls.return_value = MagicMock()
            mock_ds.from_dict.return_value = MagicMock()

            result = ft.train(config)
            return result


# ── Test: load_training_data ──────────────────────────────────────────────────

def test_load_training_data_returns_list(tmp_path):
    data = [{"instruction": "Q", "input": "", "output": "A"}]
    p = tmp_path / "data.json"
    p.write_text(json.dumps(data))

    import finetune
    result = finetune.load_training_data(str(p))
    assert isinstance(result, list)
    assert len(result) == 1


def test_training_data_has_required_keys():
    import finetune
    data = finetune.load_training_data("training_data.json")
    required = {"instruction", "input", "output"}
    for i, sample in enumerate(data):
        assert required.issubset(set(sample.keys())), \
            f"Sample {i} missing keys: {required - set(sample.keys())}"


def test_training_data_minimum_samples():
    import finetune
    data = finetune.load_training_data("training_data.json")
    assert len(data) >= 50, f"Expected ≥50 samples, got {len(data)}"


# ── Test: format_prompt ───────────────────────────────────────────────────────

def test_format_prompt_includes_instruction():
    import finetune
    sample = {"instruction": "Explain yoga", "input": "", "output": "Yoga is..."}
    result = finetune.format_prompt(sample)
    assert "Explain yoga" in result


def test_format_prompt_includes_input_when_present():
    import finetune
    sample = {"instruction": "Answer this", "input": "What is RAG?", "output": "RAG is..."}
    result = finetune.format_prompt(sample)
    assert "What is RAG?" in result


def test_format_prompt_excludes_input_when_empty():
    import finetune
    sample = {"instruction": "Summarize", "input": "", "output": "Summary here"}
    result = finetune.format_prompt(sample)
    assert "### Input:" not in result


# ── Test: config safety bounds ────────────────────────────────────────────────

def test_config_values_within_safe_ram_bounds():
    import finetune
    cfg = finetune.FINETUNE_CONFIG
    assert cfg["r"] <= 16, f"LoRA rank {cfg['r']} exceeds safe bound of 16"
    assert cfg["batch_size"] == 1, f"batch_size must be 1 on 12GB UMA; got {cfg['batch_size']}"
    assert cfg["max_seq_length"] <= 2048, \
        f"max_seq_length {cfg['max_seq_length']} too large for 12GB RAM"


# ── Test: output dir creation ─────────────────────────────────────────────────

def test_output_dir_created_if_missing(tmp_path):
    output_dir = str(tmp_path / "new_adapter_dir")
    assert not os.path.exists(output_dir)

    cfg_override = {
        "base_model": "qwen",
        "data_path": "training_data.json",
        "output_dir": output_dir,
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "v_proj"],
        "max_seq_length": 1024,
        "batch_size": 1,
        "grad_accum": 8,
        "epochs": 1,
        "learning_rate": 2e-4,
        "warmup_steps": 5,
        "save_steps": 50,
        "logging_steps": 10,
        "gradient_checkpointing": True,
    }

    mock_model = MagicMock()
    mock_tokenizer = MagicMock()
    mock_flm = MagicMock()
    mock_flm.from_pretrained.return_value = (mock_model, mock_tokenizer)
    mock_flm.get_peft_model.return_value = mock_model

    # Patch sys.modules so train()'s lazy imports resolve to mocks
    fake_modules = {
        "unsloth": MagicMock(FastLanguageModel=mock_flm),
        "trl": MagicMock(SFTTrainer=MagicMock(return_value=MagicMock())),
        "datasets": MagicMock(Dataset=MagicMock()),
        "transformers": MagicMock(TrainingArguments=MagicMock()),
    }
    with patch.dict("sys.modules", fake_modules):
        import finetune
        finetune.train(cfg_override)

    assert os.path.exists(output_dir), "train() must create output_dir if it does not exist"
