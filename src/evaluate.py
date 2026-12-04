"""Quantitative evaluation & visualization script for the Technical Report.

Compares Zero-Shot Base Model vs. Fine-Tuned Qwen2-VL QLoRA (and optionally
Fine-Tuned TrOCR on single lines) across CER, WER, Math LaTeX Match, and Table Cell F1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
import yaml

from src.datasets import (
    DEFAULT_PROMPTS,
    HTRSample,
    build_essay_samples,
    load_iam_line_samples,
    load_math_samples,
    load_table_samples,
)
from src.inference import Qwen2VLHTRPredictor, TrOCRPredictor
from src.metrics import (
    compute_cer,
    compute_latex_exact_match,
    compute_table_cell_f1,
    compute_wer,
)
from src.preprocessing import PreprocessConfig


def _evaluate_predictor_on_task(
    predictor: Qwen2VLHTRPredictor,
    samples: List[HTRSample],
    mode: str,
    model_label: str,
) -> tuple[Dict[str, float], List[Dict[str, str]]]:
    preds: List[str] = []
    refs: List[str] = []
    rows: List[Dict[str, str]] = []

    for idx, sample in enumerate(tqdm(samples, desc=f"{model_label} [{mode}]")):
        out = predictor.predict(sample.image, mode=mode, apply_preprocess=True)
        pred_text = out["text"]
        preds.append(pred_text)
        refs.append(sample.text)
        rows.append(
            {
                "model": model_label,
                "task": sample.task,
                "index": str(idx),
                "reference": sample.text,
                "prediction": pred_text,
            }
        )

    metrics: Dict[str, float] = {
        "cer": round(compute_cer(preds, refs) * 100.0, 2),
        "wer": round(compute_wer(preds, refs) * 100.0, 2),
        "cer_uncased": round(compute_cer(preds, refs, lowercase=True) * 100.0, 2),
        "wer_uncased": round(compute_wer(preds, refs, lowercase=True) * 100.0, 2),
    }
    if mode == "math":
        metrics["latex_exact_match"] = round(compute_latex_exact_match(preds, refs) * 100.0, 2)
    if mode == "table":
        metrics["table_cell_f1"] = round(compute_table_cell_f1(preds, refs) * 100.0, 2)
    return metrics, rows


def _plot_comparison(summary: Dict[str, Dict[str, Dict[str, float]]], save_path: Path) -> None:
    tasks = list(next(iter(summary.values())).keys())
    models = list(summary.keys())
    x = range(len(tasks))
    width = 0.8 / max(len(models), 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for metric_idx, metric_key in enumerate(("cer", "wer")):
        ax = axes[metric_idx]
        for m_idx, model_name in enumerate(models):
            vals = [summary[model_name][t].get(metric_key, 0.0) for t in tasks]
            positions = [xi + m_idx * width for xi in x]
            ax.bar(positions, vals, width=width, label=model_name)
        ax.set_xticks([xi + width * (len(models) - 1) / 2 for xi in x])
        ax.set_xticklabels([t.upper() for t in tasks])
        ax.set_ylabel(f"{metric_key.upper()} (%) — Lower is Better")
        ax.set_title(f"{metric_key.upper()} Comparison Across Tasks")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close(fig)


def run_evaluation(config_path: str, max_eval_per_task: int = 40) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ds_cfg = cfg["datasets"]
    prep_cfg = PreprocessConfig(**cfg["preprocessing"])
    prompts = cfg.get("prompts", DEFAULT_PROMPTS)
    seed = cfg["project"]["seed"]

    print("[Eval] Preparing evaluation splits...")
    iam_test = load_iam_line_samples(
        ds_cfg["iam_dataset"], split="test", max_samples=max_eval_per_task, prompt=prompts["essay"]
    )
    math_val = load_math_samples(
        ds_cfg["math_dataset"],
        ds_cfg["math_fallback_dataset"],
        split="validation",
        max_samples=max_eval_per_task,
        prompt=prompts["math"],
        dataset_config=ds_cfg.get("math_dataset_config"),
    )
    essay_eval = build_essay_samples(
        iam_test, math_samples=math_val, num_essays=min(25, max_eval_per_task), seed=seed + 99
    )
    table_eval = load_table_samples(
        ds_cfg["table_dataset"],
        split="validation",
        max_samples=min(25, max_eval_per_task),
        synthetic_ratio=0.5,
        iam_samples=iam_test,
        seed=seed + 99,
        prompt=prompts["table"],
    )

    task_map = {
        "line": (iam_test, "essay"),
        "essay": (essay_eval, "auto"),
        "math": (math_val, "math"),
        "table": (table_eval, "table"),
    }

    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    all_rows: List[Dict[str, str]] = []

    # 1. Zero-shot baseline
    base_predictor = Qwen2VLHTRPredictor(
        base_model_id=cfg["qwen2_vl"]["model_id"],
        adapter_path=None,
        prep_config=prep_cfg,
        prompts=prompts,
    )
    summary["Qwen2-VL Base (Zero-Shot)"] = {}
    for task_name, (samples, mode) in task_map.items():
        if not samples:
            continue
        m, rows = _evaluate_predictor_on_task(
            base_predictor, samples, mode=mode, model_label="Qwen2-VL Base (Zero-Shot)"
        )
        summary["Qwen2-VL Base (Zero-Shot)"][task_name] = m
        all_rows.extend(rows)

    del base_predictor

    # 2. Fine-tuned Qwen2-VL QLoRA
    adapter_dir = Path(cfg["qwen2_vl"]["output_dir"]) / "best_adapter"
    if adapter_dir.exists():
        ft_predictor = Qwen2VLHTRPredictor(
            base_model_id=cfg["qwen2_vl"]["model_id"],
            adapter_path=str(adapter_dir),
            prep_config=prep_cfg,
            prompts=prompts,
        )
        summary["Qwen2-VL Fine-Tuned (QLoRA)"] = {}
        for task_name, (samples, mode) in task_map.items():
            if not samples:
                continue
            m, rows = _evaluate_predictor_on_task(
                ft_predictor, samples, mode=mode, model_label="Qwen2-VL Fine-Tuned (QLoRA)"
            )
            summary["Qwen2-VL Fine-Tuned (QLoRA)"][task_name] = m
            all_rows.extend(rows)
        del ft_predictor

    # 3. Optional TrOCR specialist single-line check
    trocr_dir = Path(cfg["trocr"]["output_dir"]) / "best_model"
    if trocr_dir.exists() and iam_test:
        trocr_pred = TrOCRPredictor(str(trocr_dir), prep_config=prep_cfg)
        preds = [trocr_pred.predict_page(s.image, multiline=False)["text"] for s in iam_test]
        refs = [s.text for s in iam_test]
        summary["TrOCR Fine-Tuned (Lines Only)"] = {
            "line": {
                "cer": round(compute_cer(preds, refs) * 100.0, 2),
                "wer": round(compute_wer(preds, refs) * 100.0, 2),
            }
        }

    out_dir = Path(cfg["project"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame(all_rows).to_csv(out_dir / "eval_predictions.csv", index=False)

    # Plot only models that evaluated the common multi-task suite
    plot_data = {k: v for k, v in summary.items() if "Qwen2-VL" in k}
    if plot_data:
        _plot_comparison(plot_data, out_dir / "cer_wer_comparison.png")

    print("\n=== EVALUATION SUMMARY (%) ===")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate zero-shot vs fine-tuned OCR models")
    parser.add_argument("--config", type=str, default="configs/project_config.yaml")
    parser.add_argument("--max-eval", type=int, default=40)
    args = parser.parse_args()
    run_evaluation(args.config, max_eval_per_task=args.max_eval)


if __name__ == "__main__":
    main()
