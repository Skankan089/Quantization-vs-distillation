from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import evaluate
import numpy as np
import torch
from rouge_score import rouge_scorer
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForMultipleChoice,
    AutoModelForQuestionAnswering,
    AutoModelForSequenceClassification,
    AutoModelForSeq2SeqLM,
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    DataCollatorForTokenClassification,
    DataCollatorWithPadding,
    DefaultDataCollator,
)

from src.calibration.metrics import (
    compute_ccd,
    compute_ece,
    compute_mce,
    compute_sequence_level_calibration,
    compute_token_level_calibration_from_logits,
)
from src.data.load_datasets import get_eval_split, get_label_list_for_ner, load_task_dataset
from src.utils.config import apply_config_file, set_default_if_none


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate metrics and calibration")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--task", choices=["qa", "nli", "ner", "commonsense", "summarization"], default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--output_json", type=str, default=None)
    parser.add_argument("--teacher_fp32_ece", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--max_eval_examples", type=int, default=None)
    parser.add_argument("--cache_dir", type=str, default=None)
    args = parser.parse_args()
    args = apply_config_file(args)

    set_default_if_none(args, "batch_size", 16)
    set_default_if_none(args, "max_length", 384)
    set_default_if_none(args, "max_eval_examples", 5000)

    required = ["task", "model", "output_json", "teacher_fp32_ece"]
    missing = [k for k in required if getattr(args, k) is None]
    if missing:
        raise ValueError(f"Missing required args: {missing}. Provide CLI values or --config.")
    return args


def preprocess_nli(examples: Dict[str, List[str]], tokenizer, max_length: int) -> Dict[str, List[int]]:
    return tokenizer(examples["premise"], examples["hypothesis"], truncation=True, max_length=max_length)


def preprocess_commonsense(examples, tokenizer, max_length: int):
    first = []
    second = []
    for question, choices in zip(examples["question"], examples["choices"]):
        for c in choices["text"]:
            first.append(question)
            second.append(c)
    tokenized = tokenizer(first, second, truncation=True, max_length=max_length, padding="max_length")
    num_choices = 5
    return {k: [v[i : i + num_choices] for i in range(0, len(v), num_choices)] for k, v in tokenized.items()}


def preprocess_ner(examples: Dict[str, List[Any]], tokenizer, max_length: int) -> Dict[str, Any]:
    tokenized = tokenizer(examples["tokens"], is_split_into_words=True, truncation=True, max_length=max_length)
    labels = []
    for i, ner_tags in enumerate(examples["ner_tags"]):
        word_ids = tokenized.word_ids(batch_index=i)
        aligned = []
        prev_word_idx = None
        for word_idx in word_ids:
            if word_idx is None:
                aligned.append(-100)
            elif word_idx != prev_word_idx:
                aligned.append(ner_tags[word_idx])
            else:
                aligned.append(-100)
            prev_word_idx = word_idx
        labels.append(aligned)
    tokenized["labels"] = labels
    return tokenized


def _normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9\s]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s


def _f1_text(pred: str, gold: str) -> float:
    pred_tokens = _normalize_text(pred).split()
    gold_tokens = _normalize_text(gold).split()
    if len(pred_tokens) == 0 and len(gold_tokens) == 0:
        return 1.0
    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return 0.0

    common = {}
    for t in pred_tokens:
        common[t] = common.get(t, 0) + 1

    overlap = 0
    used = {}
    for t in gold_tokens:
        if common.get(t, 0) > used.get(t, 0):
            overlap += 1
            used[t] = used.get(t, 0) + 1

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)


def evaluate_nli(model, tokenizer, eval_split, args, device):
    tokenized = eval_split.map(lambda x: preprocess_nli(x, tokenizer, args.max_length), batched=True)
    labels = np.array(tokenized["label"])[: args.max_eval_examples]
    tokenized = tokenized.select(range(len(labels)))

    tokenized = tokenized.remove_columns([c for c in tokenized.column_names if c not in ["input_ids", "attention_mask", "token_type_ids", "label"]])
    tokenized = tokenized.rename_column("label", "labels")

    dataloader = DataLoader(tokenized, batch_size=args.batch_size, collate_fn=DataCollatorWithPadding(tokenizer=tokenizer))

    all_probs = []
    all_preds = []
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items() if k in ["input_ids", "attention_mask", "token_type_ids"]}
            logits = model(**batch).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
            all_preds.append(np.argmax(probs, axis=-1))

    probs = np.concatenate(all_probs, axis=0)
    preds = np.concatenate(all_preds, axis=0)
    confidences = probs.max(axis=1)
    correctness = (preds == labels).astype(np.float64)

    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "ece": compute_ece(confidences, correctness, n_bins=15),
        "mce": compute_mce(confidences, correctness, n_bins=15),
    }


def evaluate_commonsense(model, tokenizer, eval_split, args, device):
    label_map = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
    n = min(args.max_eval_examples, len(eval_split))
    subset = eval_split.select(range(n))
    tokenized = subset.map(lambda x: preprocess_commonsense(x, tokenizer, args.max_length), batched=True)
    labels = np.array([label_map[a] for a in subset["answerKey"]])

    tokenized = tokenized.remove_columns([c for c in tokenized.column_names if c not in ["input_ids", "attention_mask", "token_type_ids"]])
    dataloader = DataLoader(tokenized, batch_size=args.batch_size, collate_fn=DefaultDataCollator())

    all_probs = []
    all_preds = []
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items() if k in ["input_ids", "attention_mask", "token_type_ids"]}
            logits = model(**batch).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
            all_preds.append(np.argmax(probs, axis=-1))

    probs = np.concatenate(all_probs, axis=0)
    preds = np.concatenate(all_preds, axis=0)
    confidences = probs.max(axis=1)
    correctness = (preds == labels).astype(np.float64)

    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "ece": compute_ece(confidences, correctness, n_bins=15),
        "mce": compute_mce(confidences, correctness, n_bins=15),
    }


def evaluate_ner(model, tokenizer, eval_split, args, device):
    n = min(args.max_eval_examples, len(eval_split))
    subset = eval_split.select(range(n))
    tokenized = subset.map(lambda x: preprocess_ner(x, tokenizer, args.max_length), batched=True)
    tokenized = tokenized.remove_columns(
        [c for c in tokenized.column_names if c not in ["input_ids", "attention_mask", "token_type_ids", "labels"]]
    )

    dataloader = DataLoader(tokenized, batch_size=args.batch_size, collate_fn=DataCollatorForTokenClassification(tokenizer))

    all_logits = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            labels = batch["labels"].cpu().numpy()
            batch_inputs = {k: v.to(device) for k, v in batch.items() if k in ["input_ids", "attention_mask", "token_type_ids"]}
            logits = model(**batch_inputs).logits.cpu().numpy()
            all_logits.append(logits)
            all_labels.append(labels)

    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    token_cal = compute_token_level_calibration_from_logits(logits, labels, ignore_index=-100, n_bins=15)

    label_list, _ = get_label_list_for_ner(load_task_dataset("ner", cache_dir=args.cache_dir))
    predictions = np.argmax(logits, axis=-1)

    true_predictions = []
    true_labels = []
    for pred_seq, label_seq in zip(predictions, labels):
        cur_preds = []
        cur_labels = []
        for p, l in zip(pred_seq, label_seq):
            if l != -100:
                cur_preds.append(label_list[p])
                cur_labels.append(label_list[l])
        true_predictions.append(cur_preds)
        true_labels.append(cur_labels)

    seqeval = evaluate.load("seqeval")
    ner_metrics = seqeval.compute(predictions=true_predictions, references=true_labels)

    return {
        "f1": float(ner_metrics.get("overall_f1", 0.0)),
        "ece": float(token_cal["ece"]),
        "mce": float(token_cal["mce"]),
    }


def evaluate_qa(model, tokenizer, eval_split, args, device):
    n = min(args.max_eval_examples, len(eval_split))
    subset = eval_split.select(range(n))

    questions = [str(q).strip() for q in subset["question"]]
    contexts = [str(c) for c in subset["context"]]

    # Tokenize in batches to avoid memory and type-routing issues with fast tokenizers
    all_input_ids, all_attention_mask, all_token_type_ids, all_offset_mapping = [], [], [], []
    for i in range(0, n, args.batch_size):
        batch_q = questions[i: i + args.batch_size]
        batch_c = contexts[i: i + args.batch_size]
        enc = tokenizer(
            batch_q,
            batch_c,
            truncation="only_second",
            max_length=args.max_length,
            return_offsets_mapping=True,
            padding="max_length",
        )
        all_input_ids.extend(enc["input_ids"])
        all_attention_mask.extend(enc["attention_mask"])
        all_token_type_ids.extend(enc.get("token_type_ids", [[]] * len(batch_q)))
        all_offset_mapping.extend(enc["offset_mapping"])

    has_tti = any(len(t) > 0 for t in all_token_type_ids)
    input_ids = torch.tensor(all_input_ids, device=device)
    attention_mask = torch.tensor(all_attention_mask, device=device)
    token_type_ids = torch.tensor(all_token_type_ids, device=device) if has_tti else None

    # reuse offset_mapping from the per-batch tokenization above
    tokenized = type("T", (), {"offset_mapping": all_offset_mapping})()

    batch_confs = []
    em_list = []
    f1_list = []

    with torch.no_grad():
        for i in range(0, n, args.batch_size):
            i2 = min(i + args.batch_size, n)
            batch = {
                "input_ids": input_ids[i:i2],
                "attention_mask": attention_mask[i:i2],
            }
            if token_type_ids is not None:
                batch["token_type_ids"] = token_type_ids[i:i2]

            outputs = model(**batch)
            start_logits = outputs.start_logits
            end_logits = outputs.end_logits

            start_probs = torch.softmax(start_logits, dim=-1)
            end_probs = torch.softmax(end_logits, dim=-1)
            start_idx = torch.argmax(start_probs, dim=-1)
            end_idx = torch.argmax(end_probs, dim=-1)

            conf = 0.5 * (
                start_probs.gather(1, start_idx.unsqueeze(-1)).squeeze(-1)
                + end_probs.gather(1, end_idx.unsqueeze(-1)).squeeze(-1)
            )

            for j, c in enumerate(conf.cpu().numpy().tolist()):
                global_idx = i + j
                s = int(start_idx[j].item())
                e = int(end_idx[j].item())
                if s > e:
                    s, e = e, s

                offsets = tokenized.offset_mapping[global_idx]
                context = contexts[global_idx]
                if s >= len(offsets) or e >= len(offsets) or offsets[s] is None or offsets[e] is None:
                    pred_text = ""
                else:
                    c_start = offsets[s][0]
                    c_end = offsets[e][1]
                    pred_text = context[c_start:c_end]

                gold_texts = subset["answers"][global_idx]["text"]
                if len(gold_texts) == 0:
                    gold_texts = [""]

                em = max(1.0 if _normalize_text(pred_text) == _normalize_text(g) else 0.0 for g in gold_texts)
                f1 = max(_f1_text(pred_text, g) for g in gold_texts)

                batch_confs.append(float(c))
                em_list.append(float(em))
                f1_list.append(float(f1))

    ece = compute_ece(batch_confs, em_list, n_bins=15)
    mce = compute_mce(batch_confs, em_list, n_bins=15)

    return {
        "exact_match": float(np.mean(em_list)),
        "f1": float(np.mean(f1_list)),
        "ece": ece,
        "mce": mce,
    }


def evaluate_summarization(model, tokenizer, eval_split, args, device):
    n = min(args.max_eval_examples, len(eval_split))
    subset = eval_split.select(range(n))

    documents = [str(d) for d in subset["document"]]
    tokenized = tokenizer(documents, truncation=True, max_length=args.max_length, padding=True, return_tensors="pt")
    dataloader = DataLoader(
        [{k: tokenized[k][i] for k in tokenized} for i in range(n)],
        batch_size=args.batch_size,
        collate_fn=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model),
    )

    generated = []
    confidences = []

    with torch.no_grad():
        for batch in dataloader:
            batch_inputs = {k: v.to(device) for k, v in batch.items() if k in ["input_ids", "attention_mask"]}
            outputs = model.generate(
                **batch_inputs,
                max_new_tokens=80,
                max_length=None,
                num_beams=4,
                return_dict_in_generate=True,
                output_scores=True,
            )

            seqs = outputs.sequences
            batch_size = seqs.shape[0]
            generated.extend(tokenizer.batch_decode(seqs, skip_special_tokens=True))

            if outputs.scores:
                # scores shape: [batch*num_beams, vocab] per step; take best beam (index 0 per example)
                step_confs = [torch.softmax(s, dim=-1).max(dim=-1).values for s in outputs.scores]
                step_confs = torch.stack(step_confs, dim=1)  # [batch*num_beams, gen_len]
                step_confs = step_confs[::step_confs.shape[0] // batch_size]  # [batch, gen_len]
                confidences.extend(step_confs.mean(dim=1).cpu().numpy().tolist())
            else:
                confidences.extend([0.5] * batch_size)

    references = [str(s) for s in subset["summary"]]
    rouge = evaluate.load("rouge")
    rouge_metrics = rouge.compute(predictions=generated, references=references)

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    quality = [scorer.score(pred, ref)["rougeL"].fmeasure for pred, ref in zip(generated, references)]

    seq_cal = compute_sequence_level_calibration(confidences, quality, n_bins=15)

    return {
        "rouge1": float(rouge_metrics.get("rouge1", 0.0)),
        "rouge2": float(rouge_metrics.get("rouge2", 0.0)),
        "rougeL": float(rouge_metrics.get("rougeL", 0.0)),
        "ece": float(seq_cal["ece"]),
        "mce": float(seq_cal["mce"]),
    }


def main() -> None:
    args = parse_args()

    dataset = load_task_dataset(args.task, cache_dir=args.cache_dir)
    eval_split = get_eval_split(dataset, args.task)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.task == "nli":
        model = AutoModelForSequenceClassification.from_pretrained(args.model)
    elif args.task == "commonsense":
        model = AutoModelForMultipleChoice.from_pretrained(args.model)
    elif args.task == "ner":
        model = AutoModelForTokenClassification.from_pretrained(args.model)
    elif args.task == "qa":
        model = AutoModelForQuestionAnswering.from_pretrained(args.model)
    elif args.task == "summarization":
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
    else:
        raise ValueError(f"Unsupported task: {args.task}")

    # Dynamic INT8 quantisation is CPU-only in PyTorch; detect the marker file
    # written by quantize.py and apply quantize_dynamic before moving to device.
    _quant_marker = Path(args.model) / "dynamic_int8_quantization.json"
    if _quant_marker.exists():
        model = model.float()  # quantize_dynamic requires float32; model may be bfloat16
        model = torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
        device = "cpu"  # dynamic int8 kernels are CPU-only
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model.to(device)
    model.eval()

    if args.task == "nli":
        metrics = evaluate_nli(model, tokenizer, eval_split, args, device)
    elif args.task == "commonsense":
        metrics = evaluate_commonsense(model, tokenizer, eval_split, args, device)
    elif args.task == "ner":
        metrics = evaluate_ner(model, tokenizer, eval_split, args, device)
    elif args.task == "qa":
        metrics = evaluate_qa(model, tokenizer, eval_split, args, device)
    else:
        metrics = evaluate_summarization(model, tokenizer, eval_split, args, device)

    ccd = compute_ccd(float(metrics["ece"]), float(args.teacher_fp32_ece))

    result = {
        "task": args.task,
        "model": args.model,
        **metrics,
        "ccd": ccd,
    }

    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
