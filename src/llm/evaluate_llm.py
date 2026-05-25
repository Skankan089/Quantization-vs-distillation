from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.calibration.metrics import compute_ccd, compute_ece, compute_mce
from src.data.load_datasets import get_eval_split, load_task_dataset
from src.llm.prompts import CSQA_LABELS, NLI_LABELS, format_csqa_prompt, format_nli_prompt


@torch.no_grad()
def score_choice(model, tokenizer, prompt: str, choice: str, device: str) -> float:
    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    choice_ids = tokenizer(" " + choice, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    input_ids = torch.cat([prompt_ids, choice_ids], dim=1)

    outputs = model(input_ids=input_ids)
    logits = outputs.logits[:, :-1, :]
    targets = input_ids[:, 1:]

    prompt_len = prompt_ids.shape[1]
    start = max(prompt_len - 1, 0)

    log_probs = torch.log_softmax(logits, dim=-1)
    choice_log_probs = log_probs[:, start:, :].gather(2, targets[:, start:].unsqueeze(-1)).squeeze(-1)

    # Length-normalized score for fairness across multi-token labels.
    return float(choice_log_probs.mean().item())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate decoder-only LLM calibration on NLI/CSQA")
    parser.add_argument("--task", required=True, choices=["nli", "commonsense"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--teacher_fp32_ece", type=float, required=True)
    parser.add_argument("--max_examples", type=int, default=2000)
    parser.add_argument("--cache_dir", type=str, default=None)
    return parser.parse_args()


def softmax(values: List[float]) -> np.ndarray:
    x = np.array(values, dtype=np.float64)
    z = x - np.max(x)
    ex = np.exp(z)
    return ex / np.sum(ex)


def main() -> None:
    args = parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto")
    model.eval()

    # Derive device from where model weights actually live.
    device = next(model.parameters()).device

    data = load_task_dataset(args.task, cache_dir=args.cache_dir)
    eval_split = get_eval_split(data, args.task)

    confidences = []
    correctness = []
    labels_out = []
    preds_out = []

    limit = min(args.max_examples, len(eval_split))
    for i in range(limit):
        ex = eval_split[i]
        if args.task == "nli":
            prompt = format_nli_prompt(ex["premise"], ex["hypothesis"])
            scores = [score_choice(model, tokenizer, prompt, c, device) for c in NLI_LABELS]
            probs = softmax(scores)
            pred = int(np.argmax(probs))
            label = int(ex["label"])
        else:
            prompt = format_csqa_prompt(ex["question"], ex["choices"])
            scores = [score_choice(model, tokenizer, prompt, c, device) for c in CSQA_LABELS]
            probs = softmax(scores)
            pred = int(np.argmax(probs))
            label_map = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
            label = label_map[ex["answerKey"]]

        conf = float(np.max(probs))
        confidences.append(conf)
        correctness.append(float(pred == label))
        labels_out.append(label)
        preds_out.append(pred)

    labels_arr = np.array(labels_out)
    preds_arr = np.array(preds_out)
    acc = float((labels_arr == preds_arr).mean())

    ece = compute_ece(confidences, correctness, n_bins=15)
    mce = compute_mce(confidences, correctness, n_bins=15)
    ccd = compute_ccd(ece, args.teacher_fp32_ece)

    result = {
        "task": args.task,
        "model": args.model,
        "n_examples": int(limit),
        "accuracy": acc,
        "ece": ece,
        "mce": mce,
        "ccd": ccd,
    }

    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
