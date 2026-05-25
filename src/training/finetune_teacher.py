from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import evaluate
import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForMultipleChoice,
    AutoModelForQuestionAnswering,
    AutoModelForSequenceClassification,
    AutoModelForSeq2SeqLM,
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    DataCollatorForTokenClassification,
    DefaultDataCollator,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    Trainer,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from src.data.load_datasets import get_eval_split, get_label_list_for_ner, get_train_split, load_task_dataset
from src.utils.config import apply_config_file, set_default_if_none


def _checkpoint_step(path: Path) -> int:
    name = path.name
    if not name.startswith("checkpoint-"):
        return -1
    try:
        return int(name.split("-")[-1])
    except ValueError:
        return -1


def _is_valid_checkpoint(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    state_file = path / "trainer_state.json"
    if not state_file.exists() or state_file.stat().st_size == 0:
        return False
    try:
        json.loads(state_file.read_text(encoding="utf-8"))
    except Exception:
        return False
    return True


def _find_resume_checkpoint(output_dir: Path, requested: str | None) -> str | None:
    candidates: List[Path] = []
    if requested:
        candidates.append(Path(requested))

    checkpoint_dirs = [p for p in output_dir.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")]
    checkpoint_dirs.sort(key=_checkpoint_step, reverse=True)
    candidates.extend(checkpoint_dirs)

    seen = set()
    for c in candidates:
        key = str(c.resolve()) if c.exists() else str(c)
        if key in seen:
            continue
        seen.add(key)
        if _is_valid_checkpoint(c):
            return str(c)
    return None


def _disable_optimizer_state_resume(checkpoint_dir: str | None) -> None:
    if not checkpoint_dir:
        return
    path = Path(checkpoint_dir)
    for name in ["optimizer.pt", "scheduler.pt", "scaler.pt"]:
        f = path / name
        if f.exists():
            disabled = path / f"{name}.legacy_disabled"
            if disabled.exists():
                disabled.unlink()
            f.rename(disabled)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune teacher model for one task")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--task", choices=["qa", "nli", "ner", "commonsense", "summarization"], default=None)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--num_train_epochs", type=float, default=None)
    parser.add_argument("--per_device_train_batch_size", type=int, default=None)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--save_steps", type=int, default=None)
    parser.add_argument("--save_total_limit", type=int, default=None)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--cache_dir", type=str, default=None)
    args = parser.parse_args()
    args = apply_config_file(args)

    set_default_if_none(args, "max_length", 384)
    set_default_if_none(args, "learning_rate", 2e-5)
    set_default_if_none(args, "num_train_epochs", 3.0)
    set_default_if_none(args, "per_device_train_batch_size", 8)
    set_default_if_none(args, "per_device_eval_batch_size", 8)
    set_default_if_none(args, "weight_decay", 0.01)
    set_default_if_none(args, "save_steps", 2000)
    set_default_if_none(args, "save_total_limit", 2)
    set_default_if_none(args, "seed", 42)

    if args.task is None or args.model_name is None or args.output_dir is None:
        raise ValueError("--task, --model_name, and --output_dir are required (or provide them in --config)")
    return args


def preprocess_nli(dataset: Dataset, tokenizer: AutoTokenizer, max_length: int) -> Dataset:
    def _map(examples: Dict[str, List[Any]]) -> Dict[str, Any]:
        tokenized = tokenizer(
            examples["premise"],
            examples["hypothesis"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        tokenized["labels"] = examples["label"]
        return tokenized

    return dataset.map(_map, batched=True)


def preprocess_ner(dataset: Dataset, tokenizer: AutoTokenizer, max_length: int) -> Dataset:
    def _map(examples: Dict[str, List[Any]]) -> Dict[str, Any]:
        tokenized = tokenizer(
            examples["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
        )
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

    return dataset.map(_map, batched=True)


def preprocess_commonsense(dataset: Dataset, tokenizer: AutoTokenizer, max_length: int) -> Dataset:
    label_map = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}

    def _map(examples: Dict[str, List[Any]]) -> Dict[str, Any]:
        first_sentences = []
        second_sentences = []
        labels = []

        for q, choices, answer in zip(examples["question"], examples["choices"], examples["answerKey"]):
            texts = choices["text"]
            for choice in texts:
                first_sentences.append(q)
                second_sentences.append(choice)
            labels.append(label_map.get(answer, 0))

        tokenized = tokenizer(
            first_sentences,
            second_sentences,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

        batch_size = len(examples["question"])
        num_choices = 5
        result = {k: [v[i : i + num_choices] for i in range(0, len(v), num_choices)] for k, v in tokenized.items()}
        result["labels"] = labels[:batch_size]
        return result

    return dataset.map(_map, batched=True)


def preprocess_qa(dataset: Dataset, tokenizer: AutoTokenizer, max_length: int) -> Dataset:
    def _map(examples: Dict[str, List[Any]]) -> Dict[str, Any]:
        questions = [q.strip() for q in examples["question"]]
        tokenized = tokenizer(
            questions,
            examples["context"],
            truncation="only_second",
            max_length=max_length,
            stride=128,
            return_overflowing_tokens=False,
            return_offsets_mapping=True,
            padding="max_length",
        )

        start_positions = []
        end_positions = []

        for i, offsets in enumerate(tokenized["offset_mapping"]):
            answer = examples["answers"][i]
            if len(answer["answer_start"]) == 0:
                start_positions.append(0)
                end_positions.append(0)
                continue

            start_char = answer["answer_start"][0]
            end_char = start_char + len(answer["text"][0])
            sequence_ids = tokenized.sequence_ids(i)

            token_start_index = 0
            while sequence_ids[token_start_index] != 1:
                token_start_index += 1

            token_end_index = len(offsets) - 1
            while sequence_ids[token_end_index] != 1:
                token_end_index -= 1

            if offsets[token_start_index][0] > start_char or offsets[token_end_index][1] < end_char:
                start_positions.append(0)
                end_positions.append(0)
            else:
                while token_start_index < len(offsets) and offsets[token_start_index][0] <= start_char:
                    token_start_index += 1
                start_positions.append(token_start_index - 1)

                while offsets[token_end_index][1] >= end_char:
                    token_end_index -= 1
                end_positions.append(token_end_index + 1)

        tokenized["start_positions"] = start_positions
        tokenized["end_positions"] = end_positions
        tokenized.pop("offset_mapping", None)
        return tokenized

    return dataset.map(_map, batched=True)


def preprocess_summarization(dataset: Dataset, tokenizer: AutoTokenizer, max_length: int) -> Dataset:
    def _map(examples: Dict[str, List[Any]]) -> Dict[str, Any]:
        model_inputs = tokenizer(examples["document"], truncation=True, max_length=max_length)
        labels = tokenizer([str(s) for s in examples["summary"]], truncation=True, max_length=128)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return dataset.map(_map, batched=True)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_task_dataset(args.task, cache_dir=args.cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

    if args.task == "nli":
        model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=3)
        train_data = preprocess_nli(get_train_split(dataset, args.task), tokenizer, args.max_length)
        eval_data = preprocess_nli(dataset["validation_matched"], tokenizer, args.max_length)
        metric = evaluate.load("accuracy")

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            return metric.compute(predictions=preds, references=labels)

        trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=str(output_dir),
                learning_rate=args.learning_rate,
                num_train_epochs=args.num_train_epochs,
                per_device_train_batch_size=args.per_device_train_batch_size,
                per_device_eval_batch_size=args.per_device_eval_batch_size,
                weight_decay=args.weight_decay,
                eval_strategy="steps",
                eval_steps=args.save_steps,
                save_strategy="steps",
                save_steps=args.save_steps,
                save_total_limit=args.save_total_limit,
                load_best_model_at_end=True,
                metric_for_best_model="accuracy",
                greater_is_better=True,
                report_to="none",
            ),
            train_dataset=train_data,
            eval_dataset=eval_data,
            processing_class=tokenizer,
            data_collator=DefaultDataCollator(),
            compute_metrics=compute_metrics,
        )

    elif args.task == "ner":
        label_list, id2label = get_label_list_for_ner(dataset)
        label2id = {v: k for k, v in id2label.items()}
        model = AutoModelForTokenClassification.from_pretrained(
            args.model_name,
            num_labels=len(label_list),
            id2label=id2label,
            label2id=label2id,
        )
        train_data = preprocess_ner(get_train_split(dataset, args.task), tokenizer, args.max_length)
        eval_data = preprocess_ner(get_eval_split(dataset, args.task), tokenizer, args.max_length)

        seqeval = evaluate.load("seqeval")

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            predictions = np.argmax(logits, axis=2)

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

            return seqeval.compute(predictions=true_predictions, references=true_labels)

        trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=str(output_dir),
                learning_rate=args.learning_rate,
                num_train_epochs=max(args.num_train_epochs, 4),
                per_device_train_batch_size=args.per_device_train_batch_size,
                per_device_eval_batch_size=args.per_device_eval_batch_size,
                weight_decay=args.weight_decay,
                eval_strategy="steps",
                eval_steps=args.save_steps,
                save_strategy="steps",
                save_steps=args.save_steps,
                save_total_limit=args.save_total_limit,
                load_best_model_at_end=True,
                metric_for_best_model="eval_overall_f1",
                greater_is_better=True,
                report_to="none",
            ),
            train_dataset=train_data,
            eval_dataset=eval_data,
            processing_class=tokenizer,
            data_collator=DataCollatorForTokenClassification(tokenizer),
            compute_metrics=compute_metrics,
        )

    elif args.task == "commonsense":
        model = AutoModelForMultipleChoice.from_pretrained(args.model_name)
        train_data = preprocess_commonsense(get_train_split(dataset, args.task), tokenizer, args.max_length)
        eval_data = preprocess_commonsense(get_eval_split(dataset, args.task), tokenizer, args.max_length)
        metric = evaluate.load("accuracy")

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            return metric.compute(predictions=preds, references=labels)

        trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=str(output_dir),
                learning_rate=args.learning_rate,
                num_train_epochs=max(args.num_train_epochs, 4),
                per_device_train_batch_size=args.per_device_train_batch_size,
                per_device_eval_batch_size=args.per_device_eval_batch_size,
                weight_decay=args.weight_decay,
                eval_strategy="steps",
                eval_steps=args.save_steps,
                save_strategy="steps",
                save_steps=args.save_steps,
                save_total_limit=args.save_total_limit,
                load_best_model_at_end=True,
                metric_for_best_model="accuracy",
                greater_is_better=True,
                report_to="none",
            ),
            train_dataset=train_data,
            eval_dataset=eval_data,
            processing_class=tokenizer,
            data_collator=DefaultDataCollator(),
            compute_metrics=compute_metrics,
        )

    elif args.task == "qa":
        model = AutoModelForQuestionAnswering.from_pretrained(args.model_name)
        train_data = preprocess_qa(get_train_split(dataset, args.task), tokenizer, args.max_length)
        eval_data = preprocess_qa(get_eval_split(dataset, args.task), tokenizer, args.max_length)

        def compute_metrics(eval_pred):
            predictions, labels = eval_pred
            start_logits, end_logits = predictions
            start_labels, end_labels = labels

            start_preds = np.argmax(start_logits, axis=-1)
            end_preds = np.argmax(end_logits, axis=-1)

            em = ((start_preds == start_labels) & (end_preds == end_labels)).astype(np.float64)

            f1_scores = []
            for sp, ep, sl, el in zip(start_preds, end_preds, start_labels, end_labels):
                pred_set = set(range(int(min(sp, ep)), int(max(sp, ep)) + 1))
                gold_set = set(range(int(min(sl, el)), int(max(sl, el)) + 1))
                overlap = len(pred_set & gold_set)
                if overlap == 0:
                    f1_scores.append(0.0)
                    continue
                precision = overlap / max(len(pred_set), 1)
                recall = overlap / max(len(gold_set), 1)
                f1_scores.append((2 * precision * recall) / max(precision + recall, 1e-12))

            return {"exact_match": float(em.mean()), "f1": float(np.mean(f1_scores))}

        trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=str(output_dir),
                learning_rate=args.learning_rate,
                num_train_epochs=args.num_train_epochs,
                per_device_train_batch_size=args.per_device_train_batch_size,
                per_device_eval_batch_size=args.per_device_eval_batch_size,
                weight_decay=args.weight_decay,
                eval_strategy="steps",
                eval_steps=args.save_steps,
                save_strategy="steps",
                save_steps=args.save_steps,
                save_total_limit=args.save_total_limit,
                load_best_model_at_end=True,
                metric_for_best_model="f1",
                greater_is_better=True,
                report_to="none",
            ),
            train_dataset=train_data,
            eval_dataset=eval_data,
            processing_class=tokenizer,
            data_collator=DefaultDataCollator(),
            compute_metrics=compute_metrics,
        )

    elif args.task == "summarization":
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name, dtype=torch.bfloat16)
        train_data = preprocess_summarization(get_train_split(dataset, args.task), tokenizer, args.max_length)
        eval_data = preprocess_summarization(get_eval_split(dataset, args.task), tokenizer, args.max_length)

        rouge = evaluate.load("rouge")

        def compute_metrics(eval_pred):
            predictions, labels = eval_pred
            predictions = np.where(predictions >= 0, predictions, tokenizer.pad_token_id)
            decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
            labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
            decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
            return rouge.compute(predictions=decoded_preds, references=decoded_labels)

        trainer = Seq2SeqTrainer(
            model=model,
            args=Seq2SeqTrainingArguments(
                output_dir=str(output_dir),
                learning_rate=args.learning_rate,
                num_train_epochs=args.num_train_epochs,
                per_device_train_batch_size=args.per_device_train_batch_size,
                per_device_eval_batch_size=args.per_device_eval_batch_size,
                weight_decay=args.weight_decay,
                eval_strategy="steps",
                eval_steps=args.save_steps,
                save_strategy="steps",
                save_steps=args.save_steps,
                save_total_limit=args.save_total_limit,
                load_best_model_at_end=True,
                predict_with_generate=True,
                generation_max_length=128,
                generation_num_beams=4,
                bf16=True,
                report_to="none",
            ),
            train_dataset=train_data,
            eval_dataset=eval_data,
            processing_class=tokenizer,
            data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100, pad_to_multiple_of=8),
            compute_metrics=compute_metrics,
        )

    else:
        raise ValueError(f"Unsupported task: {args.task}")

    resume_checkpoint = _find_resume_checkpoint(output_dir, args.resume_from_checkpoint)
    if resume_checkpoint is None:
        last_checkpoint = get_last_checkpoint(str(output_dir))
        if last_checkpoint and _is_valid_checkpoint(Path(last_checkpoint)):
            resume_checkpoint = last_checkpoint

    try:
        trainer.train(resume_from_checkpoint=resume_checkpoint)
    except RuntimeError as exc:
        msg = str(exc)
        if "weights_only=True" in msg and "legacy .tar format" in msg:
            print(
                "Detected legacy optimizer checkpoint format incompatible with current PyTorch defaults. "
                "Resuming from model weights only (optimizer/scheduler state disabled)."
            )
            _disable_optimizer_state_resume(resume_checkpoint)
            trainer.train(resume_from_checkpoint=resume_checkpoint)
        else:
            raise
    trainer.save_model(str(output_dir / "best"))
    tokenizer.save_pretrained(str(output_dir / "best"))


if __name__ == "__main__":
    main()
