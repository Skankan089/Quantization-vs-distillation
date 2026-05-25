from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.load_datasets import get_train_split, load_task_dataset
from src.llm.prompts import format_csqa_prompt, format_nli_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build prompt-only calibration text file for LLM quantization")
    parser.add_argument("--task", required=True, choices=["nli", "commonsense"])
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--num_samples", type=int, default=128)
    parser.add_argument("--cache_dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_task_dataset(args.task, cache_dir=args.cache_dir)
    train = get_train_split(data, args.task)

    n = min(args.num_samples, len(train))
    lines = []
    for i in range(n):
        ex = train[i]
        if args.task == "nli":
            lines.append(format_nli_prompt(ex["premise"], ex["hypothesis"]))
        else:
            lines.append(format_csqa_prompt(ex["question"], ex["choices"]))

    output = Path(args.output_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(lines, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
