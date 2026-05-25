from __future__ import annotations

from typing import Dict, List


NLI_LABELS = ["entailment", "contradiction", "neutral"]
CSQA_LABELS = ["A", "B", "C", "D", "E"]


def format_nli_prompt(premise: str, hypothesis: str) -> str:
    return (
        "You are solving a Natural Language Inference task.\n"
        "Given a premise and hypothesis, answer with exactly one label: "
        "entailment, contradiction, or neutral.\n\n"
        f"Premise: {premise}\n"
        f"Hypothesis: {hypothesis}\n"
        "Answer:"
    )


def format_csqa_prompt(question: str, choices: Dict[str, List[str]]) -> str:
    # choices is the HF structure with fields: label, text
    labels = choices["label"]
    texts = choices["text"]
    options = [f"{l}) {t}" for l, t in zip(labels, texts)]
    options_text = "\n".join(options)
    return (
        "You are solving a commonsense multiple-choice question.\n"
        "Answer with exactly one option letter: A, B, C, D, or E.\n\n"
        f"Question: {question}\n"
        f"{options_text}\n"
        "Answer:"
    )


def build_sft_text(task: str, sample: Dict) -> str:
    if task == "nli":
        prompt = format_nli_prompt(sample["premise"], sample["hypothesis"])
        return f"{prompt} {NLI_LABELS[int(sample['label'])]}"

    if task == "commonsense":
        prompt = format_csqa_prompt(sample["question"], sample["choices"])
        return f"{prompt} {sample['answerKey']}"

    raise ValueError(f"Unsupported llm task: {task}")
