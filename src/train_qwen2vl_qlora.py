"""Track 2 Fine-Tuning: Qwen2-VL-2B-Instruct with QLoRA (PyTorch + PEFT).

Unifies four competition tasks in a single Vision-Language model optimized for
Kaggle 16GB GPU (T4/P100):
1. Single-line English Handwriting (IAM-line)
2. Multi-line English Handwritten Essays (with optional embedded math equations)
3. Handwritten Mathematical Equations -> LaTeX
4. Bonus Table Extraction -> Markdown tables
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
from typing import Dict, List

# Pin single GPU when running Trainer + 4-bit QLoRA (prevents DataParallel crash on Kaggle T4 x2)
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import numpy as np
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)
import yaml

from src.augmentation import AugmentationConfig, HandwritingAugmentor
from src.datasets import (
    DEFAULT_PROMPTS,
    HTRSample,
    Qwen2VLDataCollator,
    Qwen2VLMultitaskDataset,
    build_essay_samples,
    load_iam_line_samples,
    load_math_samples,
    load_table_samples,
)
from src.preprocessing import DocumentPreprocessor, PreprocessConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_multitask_splits(cfg: Dict) -> tuple[List[HTRSample], List[HTRSample]]:
    """Assemble balanced train and validation sets across lines, essays, math, and tables."""
    ds_cfg = cfg["datasets"]
    prompts = cfg.get("prompts", DEFAULT_PROMPTS)
    seed = cfg["project"]["seed"]

    print("[Data] Loading English handwritten lines (IAM)...")
    iam_train = load_iam_line_samples(
        ds_cfg["iam_dataset"],
        split="train",
        max_samples=ds_cfg["max_iam_train"],
        prompt=prompts["essay"],
    )
    iam_val = load_iam_line_samples(
        ds_cfg["iam_dataset"],
        split="validation",
        max_samples=ds_cfg["max_iam_val"],
        prompt=prompts["essay"],
    )

    print("[Data] Loading handwritten math equations...")
    math_train = load_math_samples(
        ds_cfg["math_dataset"],
        ds_cfg["math_fallback_dataset"],
        split="train",
        max_samples=ds_cfg["max_math_train"],
        prompt=prompts["math"],
        dataset_config=ds_cfg.get("math_dataset_config"),
    )
    math_val = load_math_samples(
        ds_cfg["math_dataset"],
        ds_cfg["math_fallback_dataset"],
        split="validation",
        max_samples=ds_cfg["max_math_val"],
        prompt=prompts["math"],
        dataset_config=ds_cfg.get("math_dataset_config"),
    )
    if not math_val and len(math_train) > 100:
        split_idx = max(1, len(math_train) - ds_cfg["max_math_val"])
        math_val = math_train[split_idx:]
        math_train = math_train[:split_idx]

    print("[Data] Composing multi-line English essay pages (with embedded math)...")
    essay_train = build_essay_samples(
        iam_train,
        math_samples=math_train,
        num_essays=ds_cfg["max_essay_train"],
        seed=seed,
        prompt=prompts["auto"],
    )
    essay_val = build_essay_samples(
        iam_val,
        math_samples=math_val,
        num_essays=ds_cfg["max_essay_val"],
        seed=seed + 1,
        prompt=prompts["auto"],
    )

    print("[Data] Loading & synthesizing bonus table extraction samples...")
    table_train = load_table_samples(
        ds_cfg["table_dataset"],
        split="train",
        max_samples=ds_cfg["max_table_train"],
        synthetic_ratio=ds_cfg["synthetic_table_ratio"],
        iam_samples=iam_train,
        seed=seed,
        prompt=prompts["table"],
    )
    table_val = load_table_samples(
        ds_cfg["table_dataset"],
        split="validation",
        max_samples=ds_cfg["max_table_val"],
        synthetic_ratio=ds_cfg["synthetic_table_ratio"],
        iam_samples=iam_val,
        seed=seed + 1,
        prompt=prompts["table"],
    )

    train_all = iam_train + essay_train + math_train + table_train
    val_all = iam_val + essay_val + math_val + table_val

    rng = random.Random(seed)
    rng.shuffle(train_all)
    rng.shuffle(val_all)

    print(
        f"[Data] Train total={len(train_all)} "
        f"(lines={len(iam_train)}, essays={len(essay_train)}, "
        f"math={len(math_train)}, tables={len(table_train)})"
    )
    print(
        f"[Data] Val total={len(val_all)} "
        f"(lines={len(iam_val)}, essays={len(essay_val)}, "
        f"math={len(math_val)}, tables={len(table_val)})"
    )
    return train_all, val_all


def train_qwen2vl_qlora(config_path: str) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["project"]["seed"])

    q_cfg = cfg["qwen2_vl"]
    prep_cfg = PreprocessConfig(**cfg["preprocessing"])
    aug_cfg = AugmentationConfig(**cfg["augmentation"])

    preprocessor = DocumentPreprocessor(prep_cfg)
    augmentor = HandwritingAugmentor(aug_cfg, seed=cfg["project"]["seed"])

    train_samples, val_samples = build_multitask_splits(cfg)

    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    bnb_config = None
    if q_cfg.get("use_4bit", True):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=q_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

    print(f"[Model] Loading {q_cfg['model_id']}...")
    processor = AutoProcessor.from_pretrained(
        q_cfg["model_id"],
        min_pixels=prep_cfg.min_pixels,
        max_pixels=prep_cfg.max_pixels,
    )
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    model = AutoModelForImageTextToText.from_pretrained(
        q_cfg["model_id"],
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map="auto",
    )

    if q_cfg.get("use_4bit", True):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    model.config.use_cache = False

    lora_config = LoraConfig(
        r=q_cfg["lora_r"],
        lora_alpha=q_cfg["lora_alpha"],
        target_modules=q_cfg["target_modules"],
        lora_dropout=q_cfg["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_dataset = Qwen2VLMultitaskDataset(
        train_samples, preprocessor=preprocessor, augmentor=augmentor
    )
    val_dataset = Qwen2VLMultitaskDataset(
        val_samples, preprocessor=preprocessor, augmentor=None
    )
    collator = Qwen2VLDataCollator(
        processor=processor, max_length=q_cfg["max_seq_length"]
    )

    out_dir = Path(q_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    eff_batch = max(1, int(q_cfg["batch_size"]) * int(q_cfg["grad_accum_steps"]))
    steps_per_epoch = max(1, len(train_dataset) // eff_batch)
    total_steps = steps_per_epoch * int(q_cfg["epochs"])
    warmup_steps = max(1, int(total_steps * float(q_cfg.get("warmup_ratio", 0.05))))

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=q_cfg["batch_size"],
        per_device_eval_batch_size=q_cfg["batch_size"],
        gradient_accumulation_steps=q_cfg["grad_accum_steps"],
        learning_rate=float(q_cfg["learning_rate"]),
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        num_train_epochs=q_cfg["epochs"],
        logging_steps=q_cfg["logging_steps"],
        eval_strategy="steps",
        eval_steps=q_cfg["save_steps"],
        save_strategy="steps",
        save_steps=q_cfg["save_steps"],
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=bool(torch.cuda.is_available() and not use_bf16),
        bf16=use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        report_to="none",
        dataloader_num_workers=2 if os.name != "nt" else 0,
        dataloader_pin_memory=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
    )

    trainer.train()

    adapter_dir = out_dir / "best_adapter"
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))
    print(f"[Model] Saved QLoRA adapter and processor to {adapter_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen2-VL-2B-Instruct with QLoRA for English HTR"
    )
    parser.add_argument("--config", type=str, default="configs/project_config.yaml")
    args = parser.parse_args()
    train_qwen2vl_qlora(args.config)


if __name__ == "__main__":
    main()
