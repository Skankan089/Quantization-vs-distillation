from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from datasets import DatasetDict, load_dataset


TASKS = {
    "qa": "LLukas22/nq-simplified",
    "nli": "glue",
    "ner": "conll2003",
    "commonsense": "tau/commonsense_qa",
    "summarization": "EdinburghNLP/xsum",
}


@dataclass
class TaskMetadata:
    task: str
    input_columns: List[str]
    label_column: str
    metric_names: List[str]


def load_task_dataset(task: str, cache_dir: str | None = None) -> DatasetDict:
    task = task.lower().strip()
    if task not in TASKS:
        raise ValueError(f"Unsupported task: {task}. Choose from: {list(TASKS.keys())}")

    if task == "qa":
        return load_dataset("LLukas22/nq-simplified", cache_dir=cache_dir)

    if task == "nli":
        # MultiNLI via GLUE benchmark.
        return load_dataset("glue", "mnli", cache_dir=cache_dir)

    if task == "ner":
        return load_dataset("conll2003", cache_dir=cache_dir)

    if task == "commonsense":
        return load_dataset("tau/commonsense_qa", cache_dir=cache_dir)

    if task == "summarization":
        return load_dataset("EdinburghNLP/xsum", cache_dir=cache_dir)

    raise ValueError(f"Unhandled task: {task}")


def get_task_metadata(task: str) -> TaskMetadata:
    task = task.lower().strip()

    if task == "qa":
        return TaskMetadata(
            task="qa",
            input_columns=["question", "context"],
            label_column="answers",
            metric_names=["exact_match", "f1"],
        )

    if task == "nli":
        return TaskMetadata(
            task="nli",
            input_columns=["premise", "hypothesis"],
            label_column="label",
            metric_names=["accuracy"],
        )

    if task == "ner":
        return TaskMetadata(
            task="ner",
            input_columns=["tokens"],
            label_column="ner_tags",
            metric_names=["overall_f1"],
        )

    if task == "commonsense":
        return TaskMetadata(
            task="commonsense",
            input_columns=["question", "choices"],
            label_column="answerKey",
            metric_names=["accuracy"],
        )

    if task == "summarization":
        return TaskMetadata(
            task="summarization",
            input_columns=["document"],
            label_column="summary",
            metric_names=["rouge1", "rouge2", "rougeL"],
        )

    raise ValueError(f"Unsupported task for metadata: {task}")


def get_eval_split(dataset: DatasetDict, task: str):
    if task == "nli":
        return dataset["validation_matched"]
    if "validation" in dataset:
        return dataset["validation"]
    if "test" in dataset:
        return dataset["test"]
    raise ValueError("Dataset has no validation/test split to evaluate.")


def get_train_split(dataset: DatasetDict, task: str):
    if "train" not in dataset:
        raise ValueError("Dataset has no train split.")
    return dataset["train"]


def get_label_list_for_ner(dataset: DatasetDict) -> Tuple[List[str], Dict[int, str]]:
    features = dataset["train"].features
    label_feature = features["ner_tags"].feature
    label_list = label_feature.names
    id2label = {i: name for i, name in enumerate(label_list)}
    return label_list, id2label
