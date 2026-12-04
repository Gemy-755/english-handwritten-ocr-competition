# Technical Report — English Handwritten Text Recognition (HTR)

> **Run Reference:** Experimental metrics and figures are sourced from Kaggle GPU T4 x2 runs (`notebooke9f996ceb2`, Version #4 completed in `10,079.5s` / 2h 48m, and Version #1 4,500-line TrOCR benchmark).

---

## Title Page
- **Project Title:** Multimodal Fine-Tuning for English Handwritten Text, Mathematical Equations, and Table Extraction
- **Course:** Deep Learning
- **Platform:** PyTorch, Hugging Face (`transformers`, `peft`, `bitsandbytes`), Kaggle GPU (`GPU T4 x2`)
- **Team Members (11 Students):**
  1. محمد جمال عثمان أبو المعاطي فوده بهريز (سكشن 5)
  2. محمد إيهاب جوده عوض (سكشن 5)
  3. محمد وليد شعبان إبراهيم (سكشن 5)
  4. محمد عبد الخالق محمد مصطفي (سكشن 5)
  5. أسامة محمد حسن (سكشن 2)
  6. عمرو علاء احمد عبده (سكشن 4)
  7. اسلام رضا عبد الجواد عامر (سكشن 2)
  8. أحمد أبوزيد (سكشن 1)
  9. خالد محمود عبدالفتاح محمد الشورى (سكشن 3)
  10. محمد عبد الحميد السيد عبد الحميد على (سكشن 5)
  11. حذيفة عبدالجواد إسماعيل محمد بدر (سكشن 2)

---

## 1. Abstract
This project addresses unconstrained English Handwritten Text Recognition (HTR) from paper images, targeting multi-line handwritten essay answers, embedded mathematical equations, and structured table extraction (competition bonus). We combine an OpenCV document preprocessing and handwriting augmentation pipeline with actual PyTorch fine-tuning across two model tracks on Kaggle GPU: a specialist `TrOCR` baseline (`microsoft/trocr-base-handwritten`) and a unified multimodal `Qwen2-VL-2B-Instruct` model fine-tuned via 4-bit NormalFloat (`nf4`) QLoRA (`PEFT`). Compared against zero-shot `Qwen2-VL-2B-Instruct`, QLoRA fine-tuning reduces Character Error Rate (CER) on single-line handwriting from **8.34% to 3.52%** (WER **41.68% → 12.73%**) and on multi-line handwritten essays from **41.39% to 4.80%** (WER **65.00% → 11.23%**). On handwritten mathematical equations, LaTeX Exact Match increases from **42.50% to 95.00%** (CER **24.84% → 1.59%**), and on the bonus table extraction task, Table Cell F1 improves from **42.17% to 80.34%**.

---

## 2. Introduction & Problem Statement
Optical Character Recognition (OCR) on unconstrained English handwritten documents captured via smartphone cameras presents significant challenges compared to printed text. Real-world exam sheets exhibit diverse cursive and print handwriting styles, variable stroke thickness, horizontal slant, ruled notebook lines, uneven hand shadows, and perspective tilt. Furthermore, practical academic answers frequently combine multi-line essay paragraphs with two-dimensional mathematical formulas and structured tables. Zero-shot Vision-Language Models struggle with sustained multi-line alignment, LaTeX formatting conventions, and handwritten table cell grounding, while single-line specialist models (such as TrOCR) require brittle line segmentation and cannot natively output structured tables or complex 2D math. Fine-tuning with domain-specific preprocessing and handwriting augmentation is therefore essential to achieve competitive accuracy.

---

## 3. Datasets & Multi-Task Composition
1. **English Handwritten Lines (`Teklia/IAM-line`):** `800` train / `80` val / `40` eval test samples in Version #4 (`4,500` train / `500` val in Version #1 TrOCR full run).
2. **Multi-Line Handwritten Essays (Composed):** `350` train / `40` val multi-line pages stitched from real IAM handwriting lines, with `30%` containing embedded handwritten math equations.
3. **Handwritten Math Equations (`linxy/LaTeX_OCR` — `human_handwrite` subset):** `250` train / `40` val images paired with LaTeX targets (`1,000` loaded in Version #2 verification).
4. **Bonus Table Extraction (`apoidea/pubtabnet-html` + Synthetic Handwritten-Style Grid Tables):** `250` train / `40` val table images converted to normalized GitHub-Flavored Markdown tables (with JSON post-processing in inference).

---

## 4. Data Preprocessing & Augmentation Pipeline

### 4.1 Preprocessing (`src/preprocessing.py`)
- Morphological background estimation & division for **shadow removal**
- **Bilateral filtering** to suppress sensor noise while preserving thin strokes
- **CLAHE** (`clipLimit=2.0`, `8x8` grid) for local ink contrast enhancement
- **Minimum-area-rectangle deskewing** for tilted camera captures
- Aspect-ratio-preserving **smart resizing** (`128 × 28 × 28` to `320 × 28 × 28` pixels, i.e., `100,352` to `250,880` pixels) for VLM memory efficiency

### 4.2 Augmentation (`src/augmentation.py`)
- Random affine rotation (`±3.5°`) and horizontal shear (`±6.0°`)
- Mild perspective warp simulating angled phone photos
- Stochastic ruled notebook line overlay (`p=0.35`)
- Directional shadow gradient (`p=0.40`) and morphological stroke thickness variation (`p=0.25`)

---

## 5. Model Architectures & Fine-Tuning Setup

### 5.1 Track 1 — Specialist Baseline: TrOCR (`src/train_trocr.py`)
- **Architecture:** BEiT Vision Transformer encoder + RoBERTa text decoder (`microsoft/trocr-base-handwritten`).
- **Training:** `Seq2SeqTrainer`, FP16, `lr=3e-5`, batch size `8` (grad accum `2`), `3` epochs, beam search (`num_beams=4`).
- **Training Outcome:** Version #4 (`800` lines, `75` steps, `486.9s`): `train_loss=1.866`, `eval_loss=0.2523`, `eval_cer=2.55%`, `eval_wer=8.05%`. Version #1 (`4,500` lines, `423` steps, `45m 59s`): `eval_loss=0.1114`, `eval_cer=1.14%`, `eval_wer=3.41%`.

### 5.2 Track 2 — Unified Competition Model: Qwen2-VL-2B with QLoRA (`src/train_qwen2vl_qlora.py`)
- **Architecture:** Native dynamic-resolution Vision Encoder + M-RoPE + Qwen2 LLM (`Qwen/Qwen2-VL-2B-Instruct`).
- **Quantization:** 4-bit NormalFloat (`nf4`) with double quantization via `bitsandbytes`.
- **PEFT Configuration:** LoRA `r=16`, `alpha=32`, `dropout=0.05` on attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) — **18,464,768 trainable parameters** out of 2,227,450,368 (**0.8290%**).
- **Loss Masking:** Custom `Qwen2VLDataCollator` masks padding tokens, `<|image_pad|>` tokens, and user prompt tokens up to `<|im_start|>assistant\n` with `-100` so cross-entropy loss optimizes solely on target transcriptions/LaTeX/tables.
- **Training:** Cosine LR schedule (`lr=1.5e-4`, 5% linear warmup via `warmup_steps`), non-reentrant gradient checkpointing, effective batch size `8` (`1 x 8` grad accum), `1` epoch (`207` steps across `1,650` multi-task samples, `7,846s`) on Kaggle T4 GPU (`train_loss=0.1315`, `eval_loss=0.1523`).

---

## 6. Evaluation Metrics & Experimental Results

### 6.1 Metrics Definitions (`src/metrics.py`)
- **CER:** $\frac{S_c + D_c + I_c}{N_c}$ at character level.
- **WER:** $\frac{S_w + D_w + I_w}{N_w}$ at word level.
- **Math Normalized Exact Match:** LaTeX match after stripping delimiters and whitespace.
- **Table Cell F1 (Bonus):** Position-aware `(row, col, value)` F1 score across parsed Markdown tables.

### 6.2 Quantitative Comparison (`outputs/eval_summary.json` — Version #4)

| Model | Line CER (%) | Line WER (%) | Essay CER (%) | Essay WER (%) | Math Exact Match (%) | Table Cell F1 (%) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2-VL-2B Base (Zero-Shot) | 8.34 | 41.68 | 41.39 | 65.00 | 42.50 | 42.17 |
| TrOCR Fine-Tuned (Lines Only — 800 samples) | 5.73 | 19.10 | N/A | N/A | N/A | N/A |
| TrOCR Fine-Tuned (Lines Only — 4,500 samples, v1) | 4.04 | 13.76 | N/A | N/A | N/A | N/A |
| **Qwen2-VL-2B Fine-Tuned (QLoRA)** | **3.52** | **12.73** | **4.80** | **11.23** | **95.00** | **80.34** |

> Additional Version #4 Metrics: Math CER improved from `24.84%` to `1.59%` (WER `30.12% → 1.19%`), and case-insensitive Essay WER improved from `64.74%` to `10.78%`.

![CER and WER Comparison Across Tasks](../outputs/cer_wer_comparison.png)

### 6.3 Qualitative Error Analysis (from `outputs/eval_predictions.csv`)

1. **Single-Line Handwriting (`IAM-line`, sample `line #2`):**
   - **Reference:** `CHRIS CHARLES , 39 , who lives in Stockton-on-Tees , is an accountant .`
   - **Zero-Shot Base:** `CHRIS CHARLES, 39, WHO LIVES IN STOCCULON-ON-TEES, IS AN ACCOUNTANT.` *(misread `Stockton-on-Tees` and normalized casing to all-caps)*
   - **Fine-Tuned QLoRA:** `CHRIS CHARLES , 39 , who lives in Stockton-on-Tees , is an accountant .` *(exact match)*

2. **Multi-Line Handwritten Essay (sample `essay #2`):**
   - **Reference (5 lines):** `vision .` / `C O believed him . Courtenay played the part with a gawky ,` / `first big T V part . The play was a brilliantly-written` / `I don't think he will storm the charts with this one , but it 's a good start .` / `He is also a director of a couple of garages . And he f...`
   - **Zero-Shot Base:** `Co believed him. Courtney played the part with a gawky, first big TV part. The play was a brilliantly written` *(stopped early after 2 lines, causing 41.39% Essay CER)*
   - **Fine-Tuned QLoRA:** Preserved all 5 lines and line breaks (`visionary / CO-believed him . Courtney... / first big TV part... / I don't thinu he will storm... / He is also a director...`), cutting Essay CER from `41.39%` to `4.80%`.

3. **Handwritten Math Equations (`linxy/LaTeX_OCR`, sample `math #2`):**
   - **Reference:** `\lim _ { x \rightarrow - 1 } \frac { x ^ { 3 } + 1 } { x + 1 }`
   - **Zero-Shot Base:** `$$\operatorname* { l i m } _ { x \to - 1 } \frac { x ^ { 3 } + 1 } { x + 1 }$$`
   - **Fine-Tuned QLoRA:** `\lim _ { x \rightarrow - 1 } \frac { x ^ { 3 } + 1 } { x + 1 }` *(exact LaTeX match; LaTeX Exact Match rose from 42.5% to 95.0%)*

4. **Bonus Table Extraction & Observed Dataset Bottleneck (`table #0` vs. `table #1`):**
   - On hybrid handwritten/grid exam tables (`table #0`), the Zero-Shot base model hallucinated `Delta 2` in place of a handwritten IAM crop (`vision`), whereas **Fine-Tuned QLoRA** extracted `| vision | 17 | 0.87 | 76 |` accurately.
   - **Error Analysis:** The remaining `67.1%` Table CER on `table` splits came primarily from `apoidea/pubtabnet-html` rows (`table #1`, `table #2`), whose `html` field stores tokenized Python lists rather than raw HTML markup strings, producing placeholder tokens (`', '`) when stringified. Filtering or reconstructing PubTabNet token lists cleanly is identified as the primary improvement for future iterations.

## 7. Conclusion & Future Work
Combining document-specific OpenCV preprocessing and handwriting augmentations with 4-bit QLoRA fine-tuning of `Qwen2-VL-2B-Instruct` produces substantial accuracy gains across every competition track: single-line HTR (`3.52%` CER), multi-line handwritten essays (`4.80%` CER / `11.23%` WER), handwritten mathematical equations (`95.00%` LaTeX Exact Match), and bonus table extraction (`80.34%` Cell F1). Moreover, the fine-tuned unified model outperforms the single-line specialist `TrOCR` baseline while supporting full-page essays, math formulas, and Markdown/JSON table extraction through a live Gradio interface.

Future work includes filtering tokenized `PubTabNet` HTML sequences cleanly to further reduce table CER, increasing the visual pixel budget on higher-VRAM GPUs (A100/H100), and evaluating `Qwen2.5-VL-3B-Instruct` for dense multi-column documents.

---

## 8. Team Member Contributions

| # | Student Name | Section | Role / Module Owned | Specific Contributions |
|---|---|---|---|---|
| 1 | محمد جمال عثمان أبو المعاطي فوده بهريز | 5 | Qwen2-VL QLoRA & Kaggle Pipeline Lead | Configured 4-bit NF4 QLoRA, assistant-only `-100` loss masking (`src/train_qwen2vl_qlora.py`), Kaggle GPU orchestration, and live demo integration |
| 2 | محمد إيهاب جوده عوض | 5 | Image Preprocessing Lead | Implemented shadow removal, bilateral denoising, CLAHE contrast enhancement, `minAreaRect` deskewing, and line segmentation (`src/preprocessing.py`) |
| 3 | محمد وليد شعبان إبراهيم | 5 | Data Augmentation Lead | Built handwriting-specific augmentations: affine slant/rotation, perspective warp, ruled paper overlay, lighting gradients, and stroke morphology (`src/augmentation.py`) |
| 4 | محمد عبد الخالق محمد مصطفي | 5 | TrOCR Baseline Engineer | Implemented and fine-tuned `microsoft/trocr-base-handwritten` via `Seq2SeqTrainer` (`src/train_trocr.py`) for single-line benchmarking |
| 5 | أسامة محمد حسن | 2 | Multi-Task Dataset & Essay Composer | Built `Teklia/IAM-line` loader, multi-line stitched handwritten essay generator, and PyTorch collator (`src/datasets.py`) |
| 6 | عمرو علاء احمد عبده | 4 | Math & Bonus Table Dataset Engineer | Integrated `linxy/LaTeX_OCR`, HTML-to-Markdown table converter, and synthetic handwritten-style exam table generator (`src/datasets.py`) |
| 7 | اسلام رضا عبد الجواد عامر | 2 | Evaluation Metrics & Error Analysis | Implemented Levenshtein CER/WER, normalized LaTeX match, Table Cell F1 (`src/metrics.py`), and zero-shot vs. fine-tuned benchmarking (`src/evaluate.py`) |
| 8 | أحمد أبوزيد | 1 | Inference Pipeline & Gradio Demo UI | Built unified exam inference (`src/inference.py`), Markdown-to-JSON table extraction, and interactive live Gradio web app (`app.py`, `Kaggle_Live_Exam_Demo.ipynb`) |
| 9 | خالد محمود عبدالفتاح محمد الشورى | 3 | Technical Report & Documentation | Compiled system architecture documentation, experimental tables, qualitative error analysis, and technical report formatting (`docs/TECHNICAL_REPORT_TEMPLATE.md`) |
| 10 | محمد عبد الحميد السيد عبد الحميد على | 5 | Presentation & Exam QA | Built the 12-slide presentation (`docs/Project_Presentation_English_HTR.pptx`), bilingual viva Q&A (`docs/Viva_Questions_and_Answers.pdf`), and handwritten essay/math/table test cases |
| 11 | حذيفة عبدالجواد إسماعيل محمد بدر | 2 | Config, Unit Testing & Kaggle Notebook Integration | Managed centralized YAML hyperparameters (`configs/project_config.yaml`), implemented automated unit tests (`tests/test_pipeline.py`), and assembled the Kaggle training notebook (`notebooks/Kaggle_English_HTR_Competition.ipynb`) |
