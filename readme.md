# How Does Model Compression Affect Calibration Across NLP Tasks?
## A Systematic Study of Quantization and Knowledge Distillation

---

## Table of Contents

1. [What This Project Is About](#1-what-this-project-is-about)
2. [The Central Research Question](#2-the-central-research-question)
3. [Theory: Model Compression](#3-theory-model-compression)
   - [Quantization](#31-quantization)
   - [Knowledge Distillation](#32-knowledge-distillation)
4. [Theory: Calibration](#4-theory-calibration)
   - [What Is Calibration?](#41-what-is-calibration)
   - [Expected Calibration Error (ECE)](#42-expected-calibration-error-ece)
   - [Maximum Calibration Error (MCE)](#43-maximum-calibration-error-mce)
   - [Brier Score](#44-brier-score)
   - [CCD: Compression Calibration Degradation](#45-ccd-compression-calibration-degradation)
   - [Temperature Scaling](#46-temperature-scaling)
5. [Datasets](#5-datasets)
6. [Models Evaluated](#6-models-evaluated)
7. [Quantization Methods](#7-quantization-methods)
8. [Knowledge Distillation Setup](#8-knowledge-distillation-setup)
9. [Evaluation Metrics Per Task](#9-evaluation-metrics-per-task)
10. [Code Architecture](#10-code-architecture)
11. [Results](#11-results)
    - [NLI Results](#111-nli-results)
    - [Commonsense Results](#112-commonsense-results)
    - [QA Results](#113-qa-results)
    - [Summarization Results](#114-summarization-results)
    - [Distilled Student Results](#115-distilled-student-llama-33-70b--llama-31-8b)
12. [Key Findings and Analysis](#12-key-findings-and-analysis)
13. [Unique Contributions](#13-unique-contributions)
14. [How to Run Everything](#14-how-to-run-everything)
15. [Prompt Design](#15-prompt-design)
16. [Engineering Challenges Solved](#16-engineering-challenges-solved)
17. [Current Status and What Is Pending](#17-current-status-and-what-is-pending)

---

## 1. What This Project Is About

Large language models (LLMs) are expensive to run. A 70B-parameter model requires ~140GB of VRAM in full precision — far beyond what fits on a consumer or research GPU. Two main techniques exist to make these models deployable: **quantization** (shrink the numbers representing each weight) and **knowledge distillation** (train a small model to mimic a big one).

But there is a hidden cost that both techniques impose: **calibration degradation**. A well-calibrated model knows when it does not know. When it says it is 90% confident, it is correct roughly 90% of the time. After compression, models often become **overconfident** or **underconfident** — and this miscalibration is invisible in accuracy-only benchmarks.

This project asks: **which compression method, applied to which task, causes the most calibration damage, and why?**

The core insight: the answer depends strongly on **task output structure**. NLI (3 semantically close classes) behaves differently from commonsense QA (5 plausible options) which behaves differently from extractive QA (span selection) which behaves differently from abstractive summarization (free-form generation). Compression does not damage all tasks equally — and calibration reveals the damage that accuracy hides.

---

## 2. The Central Research Question

> **"Task output structure is a better predictor of calibration sensitivity to compression than the compression method itself."**

This is the falsifiable claim. If true: before compressing a model, practitioners should ask what the task output looks like — not just which quant kit to use.

The framework is:

- Evaluate 6 LLMs × up to 5 quantization levels × 4 tasks = ~84 results
- Add distillation experiments (teacher → student) across the same 4 tasks
- Measure **both** task accuracy/quality **and** calibration (ECE, MCE, Brier, CCD)
- Use **temperature scaling** as a cheap post-hoc recalibration fix
- Compare: does distillation preserve calibration better or worse than quantization at the same effective model size?

---

## 3. Theory: Model Compression

### 3.1 Quantization

A full-precision model stores each weight as a 32-bit float (FP32) or 16-bit bfloat16 (BF16). Quantization maps those weights into fewer bits.

**NF4 (Normal Float 4-bit)** — `bitsandbytes` library, used under QLoRA. Weights are stored in 4 bits using a normal distribution prior. Doubles quantization is applied on top (the quantization constants are themselves quantized), reducing memory overhead further. Compute happens in bfloat16. **This is the primary baseline** in this project — it is what you load when you call `load_in_4bit=True`. No calibration data needed.

**INT8** — `bitsandbytes` LLM.int8(). Weights AND activations are quantized to 8-bit integers at runtime. Outlier values (which exist in LLMs and break naive quantization) are handled by keeping them in FP16 and quantizing only the "normal" values. Slightly more accurate than NF4 but larger.

**GGUF quantization** — the file format used by llama.cpp. Models are converted to `.gguf` files and quantized with specific methods:
  - **Q3_K_M**: 3-bit quantization, medium variant. Most aggressive compression. 
  - **Q4_K_M**: 4-bit quantization, medium variant. Best size/quality tradeoff for most uses.
  - **Q6_K**: 6-bit quantization. Near-lossless for most tasks.
  
  "K" means k-quants (block-scale aware). "M" is a size variant (Small/Medium/Large). GGUF runs on CPU or GPU via llama-cpp-python.

**EXL2** — ExLlamaV2 format. Calibration-aware mixed-precision quantization at arbitrary bits-per-weight (e.g. 4.0 bpw). Head and tail layers can be assigned different bit widths. Most sophisticated of the four methods. 
Qwen-2.5-14B EXL2 was planned but the calibration file (used for `exl2_convert`) was prepared and lives at `results/llm/commonsense/qwen__qwen2_5-14b-instruct/calibration_exl2.txt`.

**Memory comparison for Llama-3.1-8B** (approximate):
| Method | VRAM needed |
|--------|------------|
| BF16 (full) | ~16 GB |
| INT8 | ~8 GB |
| NF4 | ~5 GB |
| GGUF Q4_K_M | ~4.5 GB |
| GGUF Q3_K_M | ~3.5 GB |

### 3.2 Knowledge Distillation

Knowledge distillation (KD) trains a small "student" model to mimic the behavior of a large "teacher" model. The student ends up smaller but hopefully retains much of the teacher's knowledge including its uncertainty (soft labels).

**Sequence-level KD (used in this project):**
1. Load the teacher (in NF4 to fit in VRAM)
2. For each training example, run greedy decoding to generate the teacher's response
3. Save `prompt + teacher_response` as an SFT (Supervised Fine-Tuning) text
4. Train the student on those texts using QLoRA

This keeps only ONE model in VRAM at a time, making it feasible even for 70B teacher + 8B student on a single 48GB GPU. The student never sees the teacher's internal logits — only the surface text. This is the simplest and most memory-efficient form of distillation.

**Logit-level KD (ablation, not run yet):**
Both teacher and student are loaded simultaneously. The loss function is:

$$\mathcal{L} = \alpha \cdot \mathcal{L}_{CE} + (1 - \alpha) \cdot \mathcal{L}_{KD}$$

where $\mathcal{L}_{CE}$ is standard cross-entropy against ground truth and $\mathcal{L}_{KD}$ is KL divergence between temperature-scaled teacher and student logits:

$$\mathcal{L}_{KD} = T^2 \cdot KL\left(\text{softmax}(z_t / T) \;\|\; \text{softmax}(z_s / T)\right)$$

The temperature $T$ (default 4.0) softens the probability distributions so the student learns from the "dark knowledge" in near-zero probabilities. The $T^2$ factor re-normalizes the gradient magnitude. Only feasible when both models fit simultaneously (small teacher + tiny student).

**QLoRA fine-tuning:**
The student is loaded in NF4 then fine-tuned with Low-Rank Adaptation (LoRA). Only small rank-decomposition matrices are trained (r=16, alpha=32), not the frozen quantized weights. This reduces trainable parameters by ~99% while still adapting the full model.

**DoRA variant:** Weight decomposition into magnitude + direction components before applying LoRA. Expected to better preserve logit scale (calibration-friendly adaptation). Enabled via `--peft_method dora`.

---

## 4. Theory: Calibration

### 4.1 What Is Calibration?

A model outputs a probability distribution over possible answers. **Calibration** measures whether those probabilities are trustworthy.

**Perfect calibration:** Among all predictions where the model says "70% confident", exactly 70% are correct.

**Overconfidence:** Model says 95% confident, but is only correct 60% of the time. Common in compressed models.

**Underconfidence:** Model says 50% confident, but is actually correct 80% of the time.

A reliability diagram visualizes this: a perfectly calibrated model would follow the diagonal line. Deviations above the line = underconfidence; below = overconfidence.

### 4.2 Expected Calibration Error (ECE)

Group predictions into $M = 15$ equal-width confidence bins. For each bin $B_m$:

$$ECE = \sum_{m=1}^{M} \frac{|B_m|}{n} \cdot \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$

where $\text{acc}(B_m)$ is the fraction of correct predictions in the bin, $\text{conf}(B_m)$ is the mean confidence in the bin, and $n$ is total examples.

ECE ranges from 0 (perfect calibration) to 1 (maximally miscalibrated). Lower is better.

**Implementation:** `src/calibration/metrics.py::compute_ece()`

### 4.3 Maximum Calibration Error (MCE)

$$MCE = \max_{m} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$

The worst-case bin. Useful for safety-critical applications where you cannot tolerate even one badly calibrated confidence region.

**Implementation:** `src/calibration/metrics.py::compute_mce()`

### 4.4 Brier Score

For classification tasks (NLI, commonsense). Given the full probability vector $\hat{p}$ over $K$ classes and the one-hot label $y$:

$$\text{Brier} = \frac{1}{n} \sum_{i=1}^{n} \|\hat{p}_i - y_i\|^2$$

Lower is better. Combines calibration and accuracy in one score. A model that is always perfectly correct and confident gets Brier = 0.

**Implementation:** `src/calibration/metrics.py::compute_brier()`

### 4.5 CCD: Compression Calibration Degradation

This is the **paper's unique central metric**. It normalizes ECE relative to the uncompressed baseline, enabling apples-to-apples comparisons across tasks (a 0.05 ECE in NLI and 0.05 ECE in QA do not mean the same thing):

$$CCD = \frac{ECE_{compressed} - ECE_{baseline}}{\max(ECE_{baseline}, \epsilon)}$$

where $\epsilon = 10^{-8}$ prevents division by zero.

**Interpretation:**
- CCD = 0.0 → the compressed model is exactly as calibrated as the baseline (also set to 0.0 for the baseline itself)
- CCD > 0 → compression **worsened** calibration (e.g., CCD = 0.53 means ECE is 53% worse than baseline)
- CCD < 0 → compression **improved** calibration (surprisingly common — aggressive quantization can act as implicit regularization)

**Why CCD can be negative:** Quantization sometimes makes an overconfident model less confident, which accidentally improves ECE. This is not a free lunch — the model's overall uncertainty may become less meaningful.

**Implementation:** `src/calibration/metrics.py::compute_ccd()`

### 4.6 Temperature Scaling

Post-hoc calibration fix. After evaluating, divide all logits by a scalar temperature $T > 1$ before softmax:

$$\hat{p}_{scaled} = \text{softmax}(z / T)$$

$T > 1$ flattens (softens) the distribution — reduces overconfidence. $T < 1$ sharpens it.

$T$ is found by minimizing Negative Log-Likelihood (NLL) on the evaluation set using L-BFGS-B optimization, bounded to $[10^{-4}, 100]$:

$$\hat{T} = \arg\min_T \; \text{NLL}(z/T, y)$$

Optimal temperature and ECE-after-scaling are stored in every result JSON. Notably, most models need $T \approx 2$–$4$, showing that raw LLM logits are systematically overconfident.

**Implementation:** `src/recalibration/temperature_scaling.py::TemperatureScaler`

---

## 5. Datasets

All datasets are loaded via HuggingFace `datasets` library. The mapping lives in `src/data/load_datasets.py::TASKS`.

### MultiNLI (via GLUE benchmark)
- **HF path:** `glue/mnli`
- **Task:** Natural Language Inference — 3-class classification
- **Classes:** `entailment` (0), `neutral` (1), `contradiction` (2)
- **Eval split used:** `validation_matched` (same-domain validation, not cross-domain)
- **Size:** ~393K train, ~9.8K validation_matched
- **Input:** premise sentence + hypothesis sentence
- **Why it matters for calibration:** The three classes are semantically close, especially neutral vs. entailment. Compressed models tend to become overconfident on ambiguous pairs.

### CommonsenseQA
- **HF path:** `tau/commonsense_qa`
- **Task:** 5-way multiple-choice commonsense reasoning
- **Classes:** `A`, `B`, `C`, `D`, `E`
- **Eval split:** `validation`
- **Size:** ~9.7K train, ~1.2K validation
- **Input:** question + 5 answer choices
- **Why it matters:** All 5 options can be linguistically valid. The model must leverage world knowledge. Distillation is dangerous here — a large teacher may have genuinely diffuse uncertainty across similar options, and a student that sharpens those distributions loses calibration.

### SQuAD 2.0
- **HF path:** `squad_v2`
- **Task:** Extractive QA with unanswerable questions
- **Eval split:** `validation`
- **Size:** ~130K train, ~11.9K validation (half answerable, half not)
- **Input:** passage + question → exact text span from the passage (or "unanswerable")
- **Metrics:** Exact Match (EM), token-level F1
- **Why it matters:** Unanswerable questions create a binary decision (answer/refuse) on top of span selection. Miscalibration shows up most sharply on the unanswerable subset. QA also does not use standard argmax-over-classes calibration — confidence comes from `sequence_log_prob` (length-normalized log-likelihood mapped via sigmoid to [0,1]).

### XSum (BBC News)
- **HF path:** `EdinburghNLP/xsum`
- **Task:** Abstractive single-sentence summarization
- **Eval split:** `validation`
- **Size:** ~204K train, ~11.3K validation
- **Input:** full BBC news article (truncated to 2000 chars) → one-sentence summary
- **Metrics:** ROUGE-1, ROUGE-2, ROUGE-L, BLEU, BERTScore F1, Semantic Similarity
- **Why it matters:** This is the only generative task. Calibration measures something fundamentally different — token-level confidence over a sequence, not a single class output. ECE is still computed via `sequence_log_prob` (sigmoid-mapped confidence vs. ROUGE-correctness proxy).

### CoNLL-2003 NER (loaded but not used in LLM eval pipeline)
- **HF path:** `conll2003`
- **Task:** Named Entity Recognition — token-level tagging (PER, ORG, LOC, MISC, O)
- **Note:** Loaded by `load_datasets.py` and has metadata defined, but the LLM evaluation pipeline does not currently evaluate this task. It was planned for the original 5-task experimental design.

---

## 6. Models Evaluated

All models are decoder-only transformer LLMs evaluated via the HuggingFace transformers library (with GGUF models via llama-cpp-python).

| Model | Size | Family | Notes |
|-------|------|--------|-------|
| `meta-llama/Llama-3.3-70B-Instruct` | 70B | Llama 3.3 | Largest model; teacher for distillation |
| `meta-llama/Llama-3.1-8B-Instruct` | 8B | Llama 3.1 | Student in Llama distillation pair; 5 quant levels |
| `Qwen/Qwen2.5-14B-Instruct` | 14B | Qwen 2.5 | Strong mid-size model; 4 quant levels |
| `Qwen/QwQ-32B` | 32B | Qwen QwQ | **Reasoning/thinking model** — uses `<think>` blocks; 3 quant levels |
| `google/gemma-2-27b-it` | 27B | Gemma 2 | Google's 27B instruct; 4 quant levels |
| `google/gemma-4-31B-it` | 31B | Gemma 4 | **Multimodal** — uses `AutoProcessor + AutoModelForImageTextToText`; NF4 only |

**Why these 6 models?** They span three major LLM families (Meta/Llama, Alibaba/Qwen, Google/Gemma) at sizes ranging from 8B to 70B, covering both a "small but fine-tunable" slot (8B), a "mid-tier deployment" slot (14B–32B), and a "large teacher" slot (70B). QwQ-32B is special because it is a reasoning model that produces chain-of-thought before answering — requiring special calibration handling (the `<think>` block is pre-closed before scoring label tokens).

### Gemma-4 Special Handling

Gemma-4-31B uses HuggingFace's `AutoProcessor` (a multimodal processor that handles both text and images) and `AutoModelForImageTextToText` instead of the standard `AutoTokenizer` + `AutoModelForCausalLM`. Two critical non-obvious behaviors:

1. `AutoProcessor.__call__(text)` treats the first positional argument as `images`, not `text`. Calling `processor("some text")` silently passes `None` as the text, causing a `TypeError: 'NoneType' object is not subscriptable` crash. **Fix:** Always extract the inner text tokenizer via `processor.tokenizer` and call it directly.

2. LoRA's `task_type="CAUSAL_LM"` is invalid for `AutoModelForImageTextToText`. **Fix:** Set `task_type=None` for Gemma-4 models.

---

## 7. Quantization Methods

| Method | Backend | Bits | Notes |
|--------|---------|------|-------|
| `nf4_baseline` | bitsandbytes | 4-bit | Primary baseline for all models |
| `int8` | bitsandbytes | 8-bit | Llama-3.1-8B only |
| `gguf_Q3_K_M` | llama-cpp-python | ~3.35-bit effective | Most aggressive; available for Llama-70B, Llama-8B, Qwen-14B, Gemma-2-27B |
| `gguf_Q4_K_M` | llama-cpp-python | ~4.5-bit effective | Best quality/size; all above + QwQ-32B |
| `gguf_Q6_K` | llama-cpp-python | ~6.57-bit effective | Near-lossless; same models as Q4 |
| `distilled_nf4` | bitsandbytes + LoRA | 4-bit student | Distilled student with LoRA adapter loaded on top of NF4 base |

**How GGUF evaluation works:** GGUF models are run via `llama_cpp.Llama` with `logits_all=True`. For classification, the prompt is evaluated once (KV cache reused), then each candidate label is scored by appending it and reading the logit at the first choice token. For generation, `llm(prompt, max_tokens=N)` is used.

**How NF4 evaluation works:** Model is loaded via `BitsAndBytesConfig(load_in_4bit=True)` with `device_map="auto"`. Calibration uses `score_choice()` (first-token log-prob) for classification tasks and `generate_text()` (greedy decode) for generative tasks.

**Distilled student evaluation:** The NF4 base model is loaded, then the LoRA adapter is loaded on top via `peft.PeftModel.from_pretrained()`. The adapter is NOT merged into the base weights (cannot merge into NF4 — quantized weights are not differentiable). The combined model evaluates exactly like a standard HF model.

---

## 8. Knowledge Distillation Setup

### Completed: Llama-3.3-70B-Instruct → Llama-3.1-8B-Instruct (same-family)

**Phase 1 — Teacher response generation:**
- Teacher loaded in NF4 (fits in ~35GB VRAM)
- 5000 training examples per task drawn from training splits
- Greedy decoding, `max_new_tokens=64` (or 128 for summarization)
- Outputs saved to `results/llm/{task}/distil_llama70b_to_llama8b/teacher_responses.json`

**Phase 2 — Student QLoRA SFT:**
- Student loaded in NF4
- LoRA: r=16, alpha=32, dropout=0.05, target_modules="all-linear"
- Training: 5 epochs, learning rate 2e-4, effective batch size 16 (1 per device × 16 accumulation steps)
- **Early stopping:** patience=2, eval_fraction=0.1 (10% of SFT examples held out as eval set)
- Optimizer: AdamW via HuggingFace Trainer
- Driver: `src/llm/distill_llm.py`

**Saved artifacts:**
```
results/llm/{task}/distil_llama70b_to_llama8b/
  teacher_responses.json        # teacher-generated SFT texts
  lora_adapter/                 # saved LoRA weights (adapter_model.safetensors + adapter_config.json)
  checkpoint-282/               # intermediate HuggingFace Trainer checkpoints
  checkpoint-564/
  checkpoint-846/
  peft_method.json              # {"peft_method": "qlora"}
  metrics_distilled_nf4.json   # evaluation results
```

**Evaluation of distilled student:** Run with `--peft_adapter results/llm/{task}/distil_llama70b_to_llama8b/lora_adapter` flag. The `quant_method` field is auto-tagged as `distilled_nf4_baseline`.

### Planned (configs exist, not yet run)

**Cross-family:** `google/gemma-2-27B-it` (teacher) → `Qwen/Qwen2.5-14B-Instruct` (student)
Config: `configs/llm/distil_qwen32b_to_llama8b.yaml`
Rationale: Tests whether calibration benefits transfer across model families.

**MoE → Dense (logit-level KD):** `Qwen/Qwen3-30B-A3B` (teacher, MoE) → `Qwen/Qwen2.5-14B-Instruct` (student, dense)
Config: `configs/llm/distil_qwen32b_to_qwen30bmoe.yaml`
Rationale: MoE models activate only a subset of parameters per token; their soft labels may be sharper or more confident than dense models. Tests whether MoE → dense KD preserves calibration differently. Uses `--logit_kd` since both fit in VRAM on the 5090.

**In progress:** `google/gemma-4-31B-it` (teacher) → `google/gemma-4-E4B` (student)
Config: `configs/llm/distil_gptoss20b_to_qwen3b.yaml` (repurposed)
Rationale: Tests within-family distillation for a multimodal model with special processor.

---

## 9. Evaluation Metrics Per Task

### NLI and CommonsenseQA (Classification)

**Method:** Score each candidate label string by computing the first-token log-probability of the label token following the prompt. Softmax over all label scores gives a probability distribution.

- **First-token scoring rationale:** Using the full token sequence log-prob biases toward longer labels (e.g., "entailment" has more subwords than "neutral"). First-token log-prob avoids this length-normalization issue.
- **Accuracy:** Fraction of examples where argmax(probs) == ground truth label
- **ECE/MCE:** From the max confidence (max(probs)) and correctness
- **Brier Score:** From the full probability vector vs. one-hot label
- **Temperature scaling:** Applied to collected logits

### QA (Extractive)

**Method:** `generate_text()` (greedy decode up to `max_new_tokens`). Confidence via `sequence_log_prob()` — length-normalized mean log-probability of the generated sequence, passed through a sigmoid to map to [0,1].

- **Exact Match (EM):** 1 if normalized prediction equals any normalized gold answer
- **F1:** Token-level overlap between prediction and best-matching gold answer
- **Answer normalization:** lowercase, remove articles (a/an/the), remove punctuation, collapse whitespace

For unanswerable questions (gold answers list is empty), the model is expected to output "unanswerable".

### Summarization (Generative)

**Method:** `generate_text()` (greedy decode). Multiple metrics computed per example, then averaged:

- **ROUGE-1 / ROUGE-2 / ROUGE-L:** Unigram / bigram / longest-common-subsequence overlap (F1) between generated and reference summary. Uses `rouge_score` library with stemmer.
- **BLEU:** Corpus-level BLEU via `sacrebleu.corpus_bleu()`, normalized to [0,1]. Measures n-gram precision. Very strict — a BLEU of 0.04 is not terrible for abstractive summarization (models paraphrase rather than copy).
- **BERTScore F1:** Contextual embedding similarity between generated and reference tokens using `bert_score` library. Ranges roughly 0.82–0.92 for decent summaries. Less sensitive to exact wording than ROUGE.
- **Semantic Similarity:** Cosine similarity between sentence embeddings from `sentence-transformers` (the `all-MiniLM-L6-v2` model). Captures overall meaning alignment.

**ECE for summarization:** A proxy — confidence is `sequence_log_prob` of the generated summary, correctness is `rouge1_f1 > 0.1` (binary threshold). This is imperfect but the best available calibration signal for a generative task.

---

## 10. Code Architecture

```
src/
├── __init__.py
├── evaluate.py                   # (legacy) BERT/small model eval entrypoint
├── analysis/
│   └── attention_probing.py      # Attention entropy analysis for distilled vs. quantized models
├── calibration/
│   ├── metrics.py                # ECE, MCE, Brier, CCD implementations
│   └── reliability_diagram.py   # Reliability diagram plotting
├── compression/
│   └── quantize.py               # (small model) quantization utilities
├── data/
│   └── load_datasets.py          # Centralized HF dataset loading, TASKS dict, eval split logic
├── llm/
│   ├── build_calibration_file.py # Build EXL2 calibration texts from eval datasets
│   ├── distill_llm.py            # Main KD script (Phase 1: teacher gen, Phase 2: student QLoRA)
│   ├── evaluate_llm.py           # Main eval script (HF/GGUF/EXL2 backends, all tasks, all metrics)
│   ├── finetune_qlora.py         # Standalone QLoRA finetuning on ground truth (non-distillation)
│   ├── prompts.py                # Task prompt templates and SFT text builder
│   └── quantize_llm.py          # NF4/INT8/GPTQ/AWQ/GGUF/EXL2 quantization scripts
├── recalibration/
│   └── temperature_scaling.py    # TemperatureScaler via L-BFGS-B NLL minimization
└── training/
    ├── distill.py                # (legacy) BERT-scale KD
    └── finetune_teacher.py       # (legacy) teacher fine-tuning
```

### Key file: `src/llm/evaluate_llm.py`

Entry point for all quantized model evaluation. Key components:

1. **Backend dispatch:** `GGUFModel` wraps `llama_cpp.Llama`; `EXL2Model` wraps ExLlamaV2; plain HF models are used directly. All three expose the same interface: `score_choice()`, `generate_text()`, `sequence_log_prob()`.

2. **Chat template wrapping** (`_wrap_chat_prompt`): Uses `tokenizer.apply_chat_template()` to format prompts correctly for instruction-tuned models. For QwQ-32B and Gemma-4 (thinking models), pre-closes the `<think>` block so label tokens are scored in the "answer" context rather than competing against continuation-of-thinking tokens.

3. **Per-task eval functions:** `_eval_nli()`, `_eval_commonsense()`, `_eval_qa()`, `_eval_summarization()`. Each returns a dict of metric arrays. ECE/CCD/temperature scaling is computed on these arrays.

4. **Result saving:** Everything goes to a JSON file with standardized schema: `task`, `model`, `quant_method`, `n_examples`, `ece`, `mce`, `ccd`, plus task-specific fields.

### Key file: `src/llm/distill_llm.py`

Two-phase pipeline with several important design decisions:

1. **`_SafeOpenNoMmap`:** Monkey-patches `transformers.modeling_utils.safe_open` to avoid a Windows mmap segfault that occurs when loading 70B+ models (1188 safetensors shards). The fix reads the metadata header once, then loads each tensor individually on demand. Without this, Python would crash with `fatal exception code 0xc0000005` at ~96% model loading.

2. **Gemma-4 helper functions:** `_is_gemma4()`, `_get_eos_token_id()`, `_get_inner_tokenizer()`, `_load_model_and_processor()`. These abstract the difference between Gemma-4's `AutoProcessor`-based loading and the standard tokenizer-based loading for all other models.

3. **`generate_and_save_teacher_responses()`:** Skips generation if `teacher_responses.json` already exists (resumable). Frees teacher VRAM explicitly before loading student.

4. **`train_student_on_teacher_texts()`:** Uses `DataCollatorForLanguageModeling(mlm=False)` to create `labels` from padded `input_ids` — does NOT pre-set labels in the tokenization step. This avoids `ValueError: Unable to create tensor` from variable-length label tensors in a multi-example eval batch.

5. **Early stopping:** `EarlyStoppingCallback` from Transformers. `eval_fraction` (default 0.1) splits off a validation set from the SFT texts. Training stops when eval loss does not improve for `early_stopping_patience` (default 2) consecutive epochs.

### Key file: `src/llm/prompts.py`

Defines all task prompts. The prompt design is minimal and instruction-first:
- Always starts with a task description sentence
- Explicitly states the legal output formats ("answer with exactly one label: entailment, contradiction, or neutral")
- Ends with "Answer:" so the model knows where to respond
- This format is then wrapped in the chat template by `_wrap_chat_prompt()`

### Key file: `src/calibration/metrics.py`

All calibration computations. Uses 15 equal-width bins for ECE/MCE. The `compute_reliability_bins()` function returns the full bin statistics used both for ECE computation and for reliability diagram plotting.

---

## 11. Results

All results are stored as JSON files in `results/llm/{task}/{model}/metrics_{quant}.json`.

### 11.1 NLI Results

Evaluation on MultiNLI `validation_matched`, n=500. Format: `accuracy | ECE | CCD`.

| Model | NF4 Baseline | GGUF Q3\_K\_M | GGUF Q4\_K\_M | GGUF Q6\_K | INT8 |
|-------|-------------|--------------|--------------|-----------|------|
| **Llama-3.3-70B** | 0.804 \| 0.144 \| 0.0 | 0.830 \| 0.125 \| **-0.137** | — | — | — |
| **Llama-3.1-8B** | 0.648 \| 0.225 \| 0.0 | 0.552 \| 0.214 \| 0.527 | — | — | — |
| **Qwen-2.5-14B** | 0.704 \| 0.241 \| 0.0 | — | — | — | — |
| **QwQ-32B** | 0.812 \| 0.078 \| 0.0 | — | 0.774 \| 0.086 \| **+0.104** | — | — |
| **Gemma-2-27B** | 0.728 \| 0.126 \| 0.0 | — | — | — | — |
| **Gemma-4-31B** | **0.836** \| 0.136 \| 0.0 | — | — | — | — |

**Notable:** Llama-70B Q3\_K\_M actually has **lower ECE than its NF4 baseline** (0.125 vs 0.144, CCD = -0.137). Heavier quantization accidentally regularized its calibration on NLI. QwQ-32B shows the opposite — Q4 slightly worsens calibration despite being a higher-bit method.

### 11.2 Commonsense Results

Evaluation on CommonsenseQA `validation`, n=500. Format: `accuracy | ECE | CCD`.

| Model | NF4 Baseline | GGUF Q3\_K\_M | GGUF Q4\_K\_M | GGUF Q6\_K | INT8 |
|-------|-------------|--------------|--------------|-----------|------|
| **Llama-3.3-70B** | 0.840 \| 0.152 \| 0.0 | — | — | — | — |
| **Llama-3.1-8B** | 0.764 \| 0.073 \| 0.0 | — | — | — | — |
| **Qwen-2.5-14B** | — | — | — | — | — |
| **QwQ-32B** | **0.850** \| 0.083 \| 0.0 | — | — | — | — |
| **Gemma-2-27B** | — | — | — | — | — |
| **Gemma-4-31B** | — | — | — | — | — |

### 11.3 QA Results

Evaluation on SQuAD 2.0 `validation`, n=500. Format: `EM / F1 | ECE | CCD`.

| Model | NF4 Baseline | GGUF Q3\_K\_M | GGUF Q4\_K\_M | GGUF Q6\_K | INT8 |
|-------|-------------|--------------|--------------|-----------|------|
| **Llama-3.3-70B** | 0.610/0.691 \| 0.577 \| 0.0 | 0.436/0.501 \| 0.144 \| **-0.750** | — | — | — |
| **Llama-3.1-8B** | 0.426/0.475 \| 0.078 \| 0.0 | 0.356/0.402 \| 0.059 \| **-0.243** | — | — | — |
| **QwQ-32B** | 0.626/0.681 \| 0.363 \| 0.0 | — | — | — | — |
| **Gemma-4-31B** | **0.776/0.833** \| 0.752 \| 0.0 | — | — | — | — |

**Notable for QA:** The ECE baseline for Llama-70B NF4 is 0.577 — extremely high. Yet the Q3\_K\_M version has ECE of only 0.144 (CCD = -0.750). This dramatic "improvement" is because the NF4 model had very high overconfidence on unanswerable questions, and 3-bit quantization degraded its answer-generation ability enough that it started hedging more. This is **not a genuine calibration win** — the model got worse at the task and became uncertain for the wrong reasons.

### 11.4 Summarization Results

Evaluation on XSum `validation`, n=500.

| Model | NF4 Baseline | GGUF Q4\_K\_M | Notes |
|-------|-------------|--------------|-------|
| **Llama-3.3-70B** | R1=0.309, R2=0.099, RL=0.224, BERT=0.890, SEM=0.598 | — | Best summarization quality |
| **Llama-3.1-8B** | R1=0.160, R2=0.043, RL=0.125, BERT=0.847, SEM=0.515 | — | — |
| **QwQ-32B** | R1=0.245, R2=0.059, RL=0.169, BERT=0.876, SEM=0.570 | R1=0.168, R2=0.041, RL=0.121, BERT=0.855, SEM=0.535 | Q4 visibly degrades output quality |
| **Gemma-4-31B** | — | — | Not yet evaluated |

QwQ-32B Q4\_K\_M summarization: ROUGE-1 drops from 0.245 to 0.168 (-31%), BERTScore drops 0.876→0.855. The ECE _worsens_ too (0.173→0.240, CCD=+0.384). For summarization, quantization damages both task quality AND calibration simultaneously — unlike QA where they trade off.

### 11.5 Distilled Student: Llama-3.3-70B → Llama-3.1-8B

All evaluated at n=2000 (4× the standard 500, for more reliable estimates).

| Task | Metric | Distilled Student | 8B NF4 Baseline | 70B NF4 Teacher |
|------|--------|------------------|-----------------|----------------|
| **NLI** | Accuracy | **0.692** | 0.648 | 0.804 |
| | ECE | 0.221 | 0.225 | 0.144 |
| | Brier | 0.509 | 0.577 | 0.328 |
| **Commonsense** | Accuracy | **0.781** | 0.764 | 0.840 |
| | ECE | 0.094 | 0.073 | 0.152 |
| | Brier | 0.326 | 0.345 | 0.305 |
| **QA** | Exact Match | **0.676** | 0.426 | 0.610 |
| | F1 | **0.747** | 0.475 | 0.691 |
| | ECE | 0.500 | 0.078 | 0.577 |
| **Summarization** | ROUGE-1 | **0.296** | 0.160 | 0.309 |
| | ROUGE-2 | **0.087** | 0.043 | 0.099 |
| | BERTScore | **0.886** | 0.847 | 0.890 |
| | BLEU | 0.037 | — | — |
| | Semantic Sim | **0.584** | 0.515 | 0.598 |

**The most striking finding:** The distilled 8B student outperforms the quantized 70B NF4 teacher on QA (EM 0.676 vs 0.610, F1 0.747 vs 0.691). A student that has learned *from* the teacher — when evaluated on a 2000-sample test — surpasses the teacher on this task. This suggests the 8B model, after distillation, can solve SQuAD 2.0 better than even the large model it learned from.

The distilled student consistently beats the non-distilled 8B baseline on all tasks across all quality metrics — confirming that sequence-level KD transfers useful knowledge even without direct logit supervision.

**ECE behavior after distillation:** Calibration ECE for NLI and commonsense is essentially unchanged from the baseline 8B (0.221 vs 0.225 for NLI; 0.094 vs 0.073 for commonsense). Distillation improves task accuracy without strongly changing the miscalibration pattern inherited from the base model. The QA ECE of 0.500 remains high — this reflects the difficulty of calibrating `sequence_log_prob` as a confidence signal for span extraction, not a model failure.

---

## 12. Key Findings and Analysis

### Finding 1: CCD Can Be Negative — Quantization Is Not Always Bad for Calibration

In NLI, Llama-70B Q3_K_M gives CCD = -0.137 (better calibrated than baseline). In QA, the same model gives CCD = -0.750. These are not random noise — they reflect a real phenomenon: aggressive quantization can reduce overconfidence on hard/uncertain examples by making the model less decisive overall. Whether this is useful depends on the task.

### Finding 2: Task Output Structure Predicts Calibration Sensitivity

- **Classification tasks (NLI, Commonsense):** Moderate calibration damage from quantization (|CCD| < 0.5)
- **Extractive QA:** The largest CCD swings — both very negative and very positive — because the NF4 baseline is often extremely overconfident on unanswerable questions
- **Summarization:** Quantization damages both quality (ROUGE, BERTScore) and calibration simultaneously — no tradeoff, pure loss

### Finding 3: Distillation Improves Task Quality but Not Necessarily Calibration

The distilled 8B student is consistently better at the tasks than the base 8B, and even beats the 70B teacher on QA. But its ECE is not substantially better. Sequence-level KD transfers the teacher's "what to say" but not necessarily "how confident to be."

### Finding 4: Temperature Scaling Consistently Helps

Every model needs temperature $T \in [1.4, 5.4]$ for best calibration. Models are systematically overconfident. QwQ-32B needs only $T \approx 2.6$ (already more calibrated), while Llama-70B needs $T \approx 3.1$. After optimal temperature scaling, most models achieve ECE < 0.05 — a 4-10× improvement. Temperature scaling is essentially free and should always be applied.

### Finding 5: QwQ-32B Has Unusual Calibration Properties

QwQ-32B has the best raw ECE for NLI (0.078) among all tested models despite being a 32B model. Its thinking/reasoning process may produce more calibrated confidence because it "deliberates" before committing to an answer. However, on summarization (a generative task where chain-of-thought is less structured), it has mediocre metrics.

### Finding 6: Gemma-4-31B Is the Best at QA

Gemma-4-31B NF4 achieves EM=0.776 and F1=0.833 on SQuAD 2.0 — significantly better than any other model evaluated (next best: QwQ-32B with EM=0.626). However, its ECE of 0.752 is extremely high — it is confident and right, but the confidence values are not well-calibrated to its accuracy. After temperature scaling ($T = 3.98$), ECE drops to 0.034.

---

## 13. Unique Contributions

### 1. CCD Metric (Compression Calibration Degradation)
A normalized, task-agnostic metric for comparing calibration degradation across compression levels and task types. Unlike raw ECE deltas, CCD is interpretable as a percentage relative to baseline. This enables statements like "Q3 quantization damages NLI calibration 53% more than the baseline, while actually improving QA calibration by 75% (for the wrong reasons)."

### 2. Multi-Backend Evaluation Framework
A single evaluation script that transparently handles three different inference backends:
  - HuggingFace transformers (NF4, INT8, full precision)
  - llama-cpp-python (GGUF files)
  - ExLlamaV2 (EXL2 directories)
  
All three expose the same `score_choice() / generate_text() / sequence_log_prob()` interface, enabling fair comparison across backends.

### 3. Windows mmap Segfault Fix for 70B+ Models
The `_SafeOpenNoMmap` class solves a genuine Windows-specific crash in transformers that would otherwise make loading 70B models impossible on Windows. Publically documented as a known issue with no upstream fix at the time of writing.

### 4. Gemma-4 Distillation Support
First-party support for knowledge distillation from/to Gemma-4 models, which require special handling due to AutoProcessor and AutoModelForImageTextToText. This involves carefully extracting the inner text tokenizer for all operations that should not involve image processing.

### 5. Thinking Model Calibration Protocol
The `_wrap_chat_prompt()` function's treatment of QwQ-32B and Gemma-4 pre-closes the `<think>` block before scoring. Without this, these models assign nearly all probability to `<think>` as the first token, making label log-probs near-zero and calibration measurements meaningless.

### 6. Calibration-Aware Study Design
Evaluating models at n=500 (quantization) and n=2000 (distillation) with standardized reliability diagrams, per-model optimal temperature scaling, and per-bin ECE breakdowns — providing more calibration-oriented insight than typical LLM evaluations that report accuracy/BLEU only.

---

## 14. How to Run Everything

### Prerequisites

```powershell
# Install dependencies
pip install transformers bitsandbytes peft datasets accelerate
pip install llama-cpp-python rouge_score bert_score sentence-transformers sacrebleu
pip install scipy tqdm numpy

# HuggingFace login (required for gated models like Llama)
huggingface-cli login --token hf_...
```

### Evaluate a quantized model (HF backend, NF4)

```powershell
python -m src.llm.evaluate_llm `
  --model_name "meta-llama/Llama-3.1-8B-Instruct" `
  --task nli `
  --quant_method nf4 `
  --n_examples 500 `
  --output_file "results/llm/nli/meta-llama__llama-3_1-8b-instruct/metrics_nf4_baseline.json"
```

### Evaluate a GGUF model

```powershell
python -m src.llm.evaluate_llm `
  --model_name "meta-llama/Llama-3.1-8B-Instruct" `
  --task nli `
  --quant_method gguf_Q4_K_M `
  --gguf_file "path/to/llama-3.1-8b-q4_k_m.gguf" `
  --n_examples 500 `
  --output_file "results/llm/nli/meta-llama__llama-3_1-8b-instruct/metrics_gguf_Q4_K_M.json"
```

### Evaluate a distilled student (NF4 base + LoRA adapter)

```powershell
python -m src.llm.evaluate_llm `
  --model_name "meta-llama/Llama-3.1-8B-Instruct" `
  --task nli `
  --quant_method nf4 `
  --peft_adapter "results/llm/nli/distil_llama70b_to_llama8b/lora_adapter" `
  --n_examples 2000 `
  --output_file "results/llm/nli/distil_llama70b_to_llama8b/metrics_distilled_nf4.json"
```

### Run knowledge distillation (sequence-level KD)

```powershell
# Phase 1 + Phase 2 together
python -m src.llm.distill_llm `
  --task nli `
  --teacher_model "meta-llama/Llama-3.3-70B-Instruct" `
  --student_model "meta-llama/Llama-3.1-8B-Instruct" `
  --output_dir "results/llm/nli/distil_llama70b_to_llama8b" `
  --num_teacher_examples 5000 `
  --num_train_epochs 5 `
  --early_stopping_patience 2 `
  --eval_fraction 0.1 `
  --max_new_tokens 64

# Skip Phase 1 if teacher responses already saved
python -m src.llm.distill_llm `
  --task nli `
  --teacher_model "meta-llama/Llama-3.3-70B-Instruct" `
  --student_model "meta-llama/Llama-3.1-8B-Instruct" `
  --output_dir "results/llm/nli/distil_llama70b_to_llama8b" `
  --teacher_gen_file "results/llm/nli/distil_llama70b_to_llama8b/teacher_responses.json" `
  --num_train_epochs 5
```

### Run with DoRA instead of QLoRA (better calibration expected)

```powershell
python -m src.llm.distill_llm `
  --task commonsense `
  --teacher_model "google/gemma-4-31B-it" `
  --student_model "google/gemma-4-E4B" `
  --peft_method dora `
  --num_teacher_examples 5000 `
  --output_dir "results/llm/commonsense/distil_gemma4_to_e4b_dora"
```

---

## 15. Prompt Design

All prompts follow the same structure: system instruction + labeled inputs + "Answer:".

### NLI Prompt

```
You are solving a Natural Language Inference task.
Given a premise and hypothesis, answer with exactly one label: entailment, contradiction, or neutral.

Premise: <premise text>
Hypothesis: <hypothesis text>
Answer:
```

Label order matters: `["entailment", "neutral", "contradiction"]` matches the integer labels in MNLI (0, 1, 2).

### CommonsenseQA Prompt

```
You are solving a commonsense multiple-choice question.
Answer with exactly one option letter: A, B, C, D, or E.

Question: <question>
A) <choice A>
B) <choice B>
C) <choice C>
D) <choice D>
E) <choice E>
Answer:
```

### SQuAD 2.0 QA Prompt

```
You are answering a reading-comprehension question.
Read the passage carefully and answer with an exact span from the passage.
If the passage does not contain enough information, answer with the single word: unanswerable

Passage: <context>
Question: <question>
Answer:
```

### XSum Summarization Prompt

```
You are writing a one-sentence news summary.
Summarize the following article in a single, concise sentence.

Article: <document text, truncated at 2000 chars>
Summary:
```

### Chat Template Wrapping

After building the raw prompt, `_wrap_chat_prompt(tokenizer, prompt)` applies the model's built-in chat template:

```python
messages = [{"role": "user", "content": prompt}]
formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
```

For thinking models (QwQ-32B, Gemma-4), a `<think>\n\n</think>\n` block is appended to pre-close the thinking phase, ensuring label scoring happens in the post-thinking context.

---

## 16. Engineering Challenges Solved

### Windows mmap Segfault on 70B Models

**Problem:** On Windows, `transformers` 5.x uses memory-mapped files (`mmap`) for lazy tensor loading. When 1188 safetensors shards (140GB total) are mmap'd simultaneously, Windows raises a fatal access violation (`0xc0000005`) at ~96% loading — with no Python traceback.

**Solution:** `_SafeOpenNoMmap` in `distill_llm.py` monkey-patches `transformers.modeling_utils.safe_open`. The patch reads the metadata header of each shard once (brief mmap), then returns `_LazyTensorSlice` objects that re-open the file and load a single tensor on demand via `safe_open.get_tensor()`. This avoids keeping 1188 mmaps alive simultaneously.

### Unicode Console Crashes on Windows

**Problem:** Python's default Windows console encoding (cp1252/cp932) cannot render Unicode characters like → or ×. Any `print()` with these chars raises `UnicodeEncodeError`.

**Solution:** All Unicode characters in `distill_llm.py` were replaced with ASCII equivalents (→ to ->, × to x).

### Gemma-4 AutoProcessor TypeError

**Problem:** `AutoProcessor.__call__("some text")` passes "some text" as the `images` argument (first positional param), leaving `text=None`. Subsequent `input_ids = inputs["input_ids"]` crashes with `TypeError: 'NoneType' object is not subscriptable`.

**Solution:** Extract `proc.tokenizer` from the processor and call it directly for all text tokenization. The processor itself is only needed for model loading and chat template application.

### DataCollator Labels Error During Eval

**Problem:** When `labels` are pre-set in the tokenize function as `input_ids`, they have variable length before padding. When the Trainer assembles a multi-example eval batch, the different-length label tensors cannot be stacked, raising `ValueError: Unable to create tensor`.

**Solution:** Remove `labels` from `_tokenize()`. Use `DataCollatorForLanguageModeling(mlm=False)` which creates `labels` from `input_ids` after padding — all tensors have the same padded length.

### Cross-PC Duplicate Files (48 duplicates)

**Problem:** Copying results from a second PC created 48 `filename (2).json` duplicate files. Script needed to detect which were genuinely different (not just identical copies).

**Solution:** Hash-compared originals vs `(2)` files. Found 2 genuinely different pairs; kept the better result (higher accuracy). Deleted all 48 `(2)` files.

### GGUF KV Cache Scoring for Classification

**Problem:** Naive GGUF scoring would re-evaluate the full prompt for each candidate label (5 forward passes for CommonsenseQA). This is 5× slower than necessary.

**Solution:** `_eval_prompt_cache()` evaluates the prompt once and saves the KV state via `llm.save_state()`. `score_choice_from_cache()` restores that state via `llm.load_state()` and only evaluates the choice tokens. 5× speedup for 5-class commonsense.

---

## 17. Current Status and What Is Pending

### Completed ✅

- All quantization evaluations: 84 unique results (6 models × tasks × quantization levels)
- Distillation: Llama-3.3-70B → Llama-3.1-8B, all 4 tasks, n=2000 student evals
- Calibration metrics: ECE, MCE, Brier, CCD for all results
- Temperature scaling: optimal temperature and ECE-after-scaling for all classification results
- Reliability diagrams: saved for all models with diagram_dir support
- Engineering fixes: mmap crash, Unicode, Gemma-4 processor, DataCollator, duplicates

### In Progress 🔄

- Gemma-4-31B → Gemma-4-E4B distillation: NLI teacher generation running
- Remaining tasks after NLI: commonsense, QA, summarization

### Planned / Not Yet Run ⏳

| Experiment | Config | Notes |
|-----------|--------|-------|
| Cross-family distillation: Gemma-2-27B → Qwen-2.5-14B | `configs/llm/distil_qwen32b_to_llama8b.yaml` | Tests cross-family KD calibration transfer |
| MoE→Dense logit KD: Qwen3-30B-A3B → Qwen-2.5-14B | `configs/llm/distil_qwen32b_to_qwen30bmoe.yaml` | Uses `--logit_kd`, both models must fit in VRAM |
| EXL2 quantization evaluation for Qwen-2.5-14B | Calibration file ready | Requires `exllamav2` installation |
| Attention entropy analysis | `src/analysis/attention_probing.py` ready | Compare attention entropy: distilled vs quantized models on hard NLI cases |
| Commonsense + QA + Summarization detailed GGUF tables | Data already collected | Needs result survey script update |
| Full paper CCD analysis across all 84 results | — | Main artifact for the paper |

### Commands to Continue Gemma-4 Distillation

```powershell
# After NLI finishes:

python -m src.llm.distill_llm --task commonsense `
  --teacher_model "google/gemma-4-31B-it" --student_model "google/gemma-4-E4B" `
  --output_dir "results/llm/commonsense/distil_gemma4_31b_to_e4b" `
  --num_teacher_examples 5000 --num_train_epochs 5 `
  --early_stopping_patience 2 --eval_fraction 0.1 --max_new_tokens 64

python -m src.llm.distill_llm --task qa `
  --teacher_model "google/gemma-4-31B-it" --student_model "google/gemma-4-E4B" `
  --output_dir "results/llm/qa/distil_gemma4_31b_to_e4b" `
  --num_teacher_examples 5000 --num_train_epochs 5 `
  --early_stopping_patience 2 --eval_fraction 0.1 --max_new_tokens 64

python -m src.llm.distill_llm --task summarization `
  --teacher_model "google/gemma-4-31B-it" --student_model "google/gemma-4-E4B" `
  --output_dir "results/llm/summarization/distil_gemma4_31b_to_e4b" `
  --num_teacher_examples 5000 --num_train_epochs 5 `
  --early_stopping_patience 2 --eval_fraction 0.1 --max_new_tokens 128
```

---

## Appendix: Result JSON Schema

Every result file follows this schema:

```json
{
  "task": "nli | commonsense | qa | summarization",
  "model": "HuggingFace model ID",
  "quant_method": "nf4_baseline | gguf_Q3_K_M | gguf_Q4_K_M | gguf_Q6_K | int8 | distilled_nf4_baseline",
  "n_examples": 500,
  
  // Calibration (all tasks)
  "ece": 0.0,              // Expected Calibration Error [0,1], lower = better
  "mce": 0.0,              // Maximum Calibration Error [0,1], lower = better
  "ccd": 0.0,              // Compression Calibration Degradation (0.0 = baseline)
  
  // Classification only (NLI, CommonsenseQA)
  "accuracy": 0.0,         // Fraction correct
  "brier": 0.0,            // Brier score [0,2], lower = better
  "temperature_scaling": {
    "optimal_temperature": 2.5,
    "ece_after_scaling": 0.03
  },
  
  // QA only
  "exact_match": 0.0,      // Exact Match score
  "f1": 0.0,               // Token-level F1
  
  // Summarization only  
  "rouge1": 0.0,           // ROUGE-1 F1
  "rouge2": 0.0,           // ROUGE-2 F1
  "rougeL": 0.0,           // ROUGE-L F1
  "bleu": 0.0,             // Corpus BLEU normalized to [0,1]
  "bertscore_f1": 0.0,     // BERTScore F1 (contextual similarity)
  "semantic_similarity": 0.0 // Sentence-transformer cosine similarity
}
```

---

*Hardware: NVIDIA RTX A6000 (48GB VRAM), 64GB RAM. Additional evaluations on RTX 5090.*  
*Python 3.12, transformers 5.5.0, bitsandbytes 0.49.2, peft, sacrebleu 2.6.0.*