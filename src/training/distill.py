from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import evaluate
import numpy as np
import torch
import torch.nn.functional as F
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


class DistillationTrainer(Trainer):
    def __init__(
        self,
        *args,
        teacher_model: torch.nn.Module,
        task: str,
        temperature: float = 4.0,
        alpha: float = 0.5,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.teacher_model = teacher_model
        self.teacher_model.eval()
        self.task = task
        self.temperature = temperature
        self.alpha = alpha

    def _task_kd_loss(self, outputs_student, outputs_teacher, inputs) -> torch.Tensor:
        if self.task == "qa":
            mask = inputs["attention_mask"].float()
            start_s = outputs_student.start_logits / self.temperature
            end_s = outputs_student.end_logits / self.temperature
            start_t = outputs_teacher.start_logits / self.temperature
            end_t = outputs_teacher.end_logits / self.temperature

            neg_inf = torch.finfo(start_s.dtype).min
            start_s = start_s.masked_fill(mask == 0, neg_inf)
            end_s = end_s.masked_fill(mask == 0, neg_inf)
            start_t = start_t.masked_fill(mask == 0, neg_inf)
            end_t = end_t.masked_fill(mask == 0, neg_inf)

            start_kl = F.kl_div(
                F.log_softmax(start_s, dim=-1),
                F.softmax(start_t, dim=-1),
                reduction="batchmean",
            )
            end_kl = F.kl_div(
                F.log_softmax(end_s, dim=-1),
                F.softmax(end_t, dim=-1),
                reduction="batchmean",
            )
            return 0.5 * (start_kl + end_kl) * (self.temperature ** 2)

        student_logits = outputs_student.logits
        teacher_logits = outputs_teacher.logits

        if student_logits.ndim == 3:
            labels = inputs.get("labels")
            if labels is None:
                raise ValueError("labels are required for token/sequence KD")

            token_mask = (labels != -100).float()
            kl_per_token = F.kl_div(
                F.log_softmax(student_logits / self.temperature, dim=-1),
                F.softmax(teacher_logits / self.temperature, dim=-1),
                reduction="none",
            ).sum(dim=-1)
            kd = (kl_per_token * token_mask).sum() / token_mask.sum().clamp_min(1.0)
            return kd * (self.temperature ** 2)

        kd = F.kl_div(
            F.log_softmax(student_logits / self.temperature, dim=-1),
            F.softmax(teacher_logits / self.temperature, dim=-1),
            reduction="batchmean",
        )
        return kd * (self.temperature ** 2)

    def compute_loss(self, model, inputs, return_outputs: bool = False, num_items_in_batch=None):
        outputs_student = model(**inputs)
        loss_student = outputs_student.loss

        # Ensure teacher is on the same device as the student.
        device = next(model.parameters()).device
        if next(self.teacher_model.parameters()).device != device:
            self.teacher_model.to(device)

        with torch.no_grad():
            # For seq2seq, we need decoder_input_ids for the teacher so it
            # produces position-aligned logits (not just 1-token output).
            exclude = {"labels", "start_positions", "end_positions"}
            if self.task != "summarization":
                exclude.add("decoder_input_ids")
            teacher_inputs = {
                k: v for k, v in inputs.items() if k not in exclude
            }

            # RoBERTa-family models use type_vocab_size=1 and cannot consume
            # token_type_ids containing 1s (common with BERT tokenizers).
            if (
                "token_type_ids" in teacher_inputs
                and getattr(self.teacher_model.config, "type_vocab_size", 2) <= 1
            ):
                teacher_inputs.pop("token_type_ids")

            outputs_teacher = self.teacher_model(**teacher_inputs)

        kd_loss = self._task_kd_loss(outputs_student, outputs_teacher, inputs)
        loss = self.alpha * loss_student + (1.0 - self.alpha) * kd_loss
        return (loss, outputs_student) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        if self.task != "summarization":
            return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)

        # For summarization: compute eval loss normally, then generate token IDs for ROUGE.
        # This avoids accumulating giant logit tensors (vocab=50k) that OOM.
        has_labels = "labels" in inputs
        inputs = self._prepare_inputs(inputs)

        with torch.no_grad():
            loss_outputs = model(**inputs)
            loss = loss_outputs.loss.mean().detach()

        if prediction_loss_only:
            return (loss, None, None)

        labels = inputs.get("labels")
        generated = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=64,
            num_beams=2,
        )
        # Pad generated and labels to the same length for concatenation across batches
        pad_id = self.processing_class.pad_token_id
        max_len = max(generated.shape[1], labels.shape[1] if labels is not None else 0)
        if generated.shape[1] < max_len:
            pad = generated.new_full((generated.shape[0], max_len - generated.shape[1]), pad_id)
            generated = torch.cat([generated, pad], dim=1)
        if labels is not None and labels.shape[1] < max_len:
            pad = labels.new_full((labels.shape[0], max_len - labels.shape[1]), -100)
            labels = torch.cat([labels, pad], dim=1)

        return (loss, generated, labels)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distill a student model from a fine-tuned teacher")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--task", choices=["qa", "nli", "ner", "commonsense", "summarization"], default=None)
    parser.add_argument("--teacher_model", type=str, default=None)
    parser.add_argument("--student_model", type=str, default=None)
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
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--cache_dir", type=str, default=None)
    args = parser.parse_args()
    args = apply_config_file(args)

    set_default_if_none(args, "max_length", 256)
    set_default_if_none(args, "learning_rate", 2e-5)
    set_default_if_none(args, "num_train_epochs", 3.0)
    set_default_if_none(args, "per_device_train_batch_size", 16)
    set_default_if_none(args, "per_device_eval_batch_size", 32)
    set_default_if_none(args, "weight_decay", 0.01)
    set_default_if_none(args, "save_steps", 200)
    set_default_if_none(args, "save_total_limit", 2)
    set_default_if_none(args, "temperature", 4.0)
    set_default_if_none(args, "alpha", 0.5)
    set_default_if_none(args, "seed", 42)

    required = ["task", "teacher_model", "student_model", "output_dir"]
    missing = [k for k in required if getattr(args, k) is None]
    if missing:
        raise ValueError(f"Missing required args: {missing}. Provide CLI values or --config.")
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

    return dataset.map(_map, batched=True)


def preprocess_commonsense(dataset: Dataset, tokenizer: AutoTokenizer, max_length: int) -> Dataset:
    label_map = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}

    def _map(examples: Dict[str, List[Any]]) -> Dict[str, Any]:
        first_sentences = []
        second_sentences = []
        labels = []

        for q, choices, answer in zip(examples["question"], examples["choices"], examples["answerKey"]):
            for choice in choices["text"]:
                first_sentences.append(q)
                second_sentences.append(choice)
            labels.append(label_map.get(answer, 0))

        tokenized = tokenizer(first_sentences, second_sentences, truncation=True, max_length=max_length, padding="max_length")
        num_choices = 5
        result = {k: [v[i : i + num_choices] for i in range(0, len(v), num_choices)] for k, v in tokenized.items()}
        result["labels"] = labels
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

    tokenizer = AutoTokenizer.from_pretrained(args.student_model, use_fast=True)
    dataset = load_task_dataset(args.task, cache_dir=args.cache_dir)

    metric = None
    compute_metrics = None
    data_collator = DefaultDataCollator()

    if args.task == "nli":
        train_data = preprocess_nli(get_train_split(dataset, args.task), tokenizer, args.max_length)
        eval_data = preprocess_nli(dataset["validation_matched"], tokenizer, args.max_length)
        student = AutoModelForSequenceClassification.from_pretrained(args.student_model, num_labels=3)
        teacher = AutoModelForSequenceClassification.from_pretrained(args.teacher_model, num_labels=3)

        metric = evaluate.load("accuracy")

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            return metric.compute(predictions=preds, references=labels)

    elif args.task == "commonsense":
        train_data = preprocess_commonsense(get_train_split(dataset, args.task), tokenizer, args.max_length)
        eval_data = preprocess_commonsense(get_eval_split(dataset, args.task), tokenizer, args.max_length)
        student = AutoModelForMultipleChoice.from_pretrained(args.student_model)
        teacher = AutoModelForMultipleChoice.from_pretrained(args.teacher_model)

        metric = evaluate.load("accuracy")

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            return metric.compute(predictions=preds, references=labels)

    elif args.task == "ner":
        label_list, id2label = get_label_list_for_ner(dataset)
        label2id = {v: k for k, v in id2label.items()}
        train_data = preprocess_ner(get_train_split(dataset, args.task), tokenizer, args.max_length)
        eval_data = preprocess_ner(get_eval_split(dataset, args.task), tokenizer, args.max_length)
        student = AutoModelForTokenClassification.from_pretrained(
            args.student_model,
            num_labels=len(label_list),
            id2label=id2label,
            label2id=label2id,
        )
        teacher = AutoModelForTokenClassification.from_pretrained(
            args.teacher_model,
            num_labels=len(label_list),
            id2label=id2label,
            label2id=label2id,
        )
        data_collator = DataCollatorForTokenClassification(tokenizer)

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

    elif args.task == "qa":
        train_data = preprocess_qa(get_train_split(dataset, args.task), tokenizer, args.max_length)
        eval_data = preprocess_qa(get_eval_split(dataset, args.task), tokenizer, args.max_length)
        student = AutoModelForQuestionAnswering.from_pretrained(args.student_model)
        teacher = AutoModelForQuestionAnswering.from_pretrained(args.teacher_model)

        def compute_metrics(eval_pred):
            predictions, labels = eval_pred
            start_logits, end_logits = predictions
            start_preds = np.argmax(start_logits, axis=-1)
            end_preds = np.argmax(end_logits, axis=-1)
            start_labels, end_labels = labels
            em = ((start_preds == start_labels) & (end_preds == end_labels)).astype(np.float64)
            return {"exact_match": float(em.mean())}

    elif args.task == "summarization":
        train_data = preprocess_summarization(get_train_split(dataset, args.task), tokenizer, args.max_length)
        eval_data = preprocess_summarization(get_eval_split(dataset, args.task).select(range(50)), tokenizer, args.max_length)
        student = AutoModelForSeq2SeqLM.from_pretrained(args.student_model, dtype=torch.bfloat16)
        teacher = AutoModelForSeq2SeqLM.from_pretrained(args.teacher_model, dtype=torch.bfloat16)
        data_collator = DataCollatorForSeq2Seq(tokenizer, model=student, label_pad_token_id=-100, pad_to_multiple_of=8)

        rouge = evaluate.load("rouge")

        def compute_metrics(eval_pred):
            predictions, labels = eval_pred
            predictions = np.where(predictions >= 0, predictions, tokenizer.pad_token_id)
            labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
            decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
            decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
            return rouge.compute(predictions=decoded_preds, references=decoded_labels)

    else:
        raise ValueError(f"Unsupported task: {args.task}")

    trainer = DistillationTrainer(
        model=student,
        teacher_model=teacher,
        task=args.task,
        temperature=args.temperature,
        alpha=args.alpha,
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
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            bf16=(args.task == "summarization"),
            report_to="none",
            eval_accumulation_steps=4,
        ),
        train_dataset=train_data,
        eval_dataset=eval_data,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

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
