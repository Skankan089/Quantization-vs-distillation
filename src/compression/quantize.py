from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForMultipleChoice,
    AutoModelForQuestionAnswering,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
)


def quantize_dynamic_int8(model: torch.nn.Module) -> torch.nn.Module:
    return torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)


def save_dynamic_int8(model_name_or_path: str, task_type: str, output_dir: str) -> None:
    """Save FP32 weights + a marker file for dynamic INT8 quantization.

    torch.quantization.quantize_dynamic produces qint8 tensors that cannot be
    serialised by safetensors or reliably round-tripped through save_pretrained /
    from_pretrained.  Dynamic INT8 is a pure runtime optimisation: the stored
    weights are identical to the FP32 originals; quantisation is applied on
    each forward pass.  We therefore save the FP32 model and write a marker
    file so that evaluate.py knows to call quantize_dynamic at load time.
    """
    if task_type == "seq2seq":
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)
    elif task_type == "causal":
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path)
    elif task_type == "multiple_choice":
        model = AutoModelForMultipleChoice.from_pretrained(model_name_or_path)
    elif task_type == "token_classification":
        model = AutoModelForTokenClassification.from_pretrained(model_name_or_path)
    elif task_type == "qa":
        model = AutoModelForQuestionAnswering.from_pretrained(model_name_or_path)
    elif task_type == "classification":
        model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path)
    else:
        raise ValueError(f"Unsupported task_type: {task_type}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Save FP32 weights so from_pretrained works normally.
    model.save_pretrained(output_dir)

    # Also save the tokenizer when available.
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
        tokenizer.save_pretrained(output_dir)
    except Exception:
        pass

    # Marker file: evaluate.py reads this to apply quantize_dynamic at inference time.
    marker = {
        "method": "dynamic_int8",
        "quantized_modules": ["torch.nn.Linear"],
        "note": "Apply torch.quantization.quantize_dynamic before inference (CPU only).",
    }
    (out / "dynamic_int8_quantization.json").write_text(
        json.dumps(marker, indent=2), encoding="utf-8"
    )


def save_gptq_int4(model_name_or_path: str, output_dir: str, calibration_file: str, bits: int = 4) -> None:
    try:
        from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
    except ImportError as exc:
        raise ImportError("auto-gptq is required for INT4 GPTQ quantization") from exc

    calibration_path = Path(calibration_file)
    if not calibration_path.exists():
        raise FileNotFoundError(f"Calibration file not found: {calibration_path}")

    raw = calibration_path.read_text(encoding="utf-8")
    try:
        calibration_texts = json.loads(raw)
        if not isinstance(calibration_texts, list):
            raise ValueError
    except (json.JSONDecodeError, ValueError):
        calibration_texts = [line.strip() for line in raw.splitlines() if line.strip()]
    if not calibration_texts:
        raise ValueError("Calibration file is empty.")

    quantize_config = BaseQuantizeConfig(
        bits=bits,
        group_size=128,
        desc_act=False,
    )
    model = AutoGPTQForCausalLM.from_pretrained(model_name_or_path, quantize_config)
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    examples = [tokenizer(text, return_tensors="pt") for text in calibration_texts]

    model.quantize(examples)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.save_quantized(output_dir)
    tokenizer.save_pretrained(output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantization wrapper for INT8 and GPTQ INT4")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--method", required=True, choices=["int8", "int4_gptq"])
    parser.add_argument(
        "--task_type",
        default="classification",
        choices=["classification", "seq2seq", "causal", "multiple_choice", "token_classification", "qa"],
    )
    parser.add_argument("--calibration_file", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.method == "int8":
        save_dynamic_int8(args.model, args.task_type, args.output_dir)
    elif args.method == "int4_gptq":
        if args.calibration_file is None:
            raise ValueError("--calibration_file is required for --method int4_gptq")
        save_gptq_int4(args.model, args.output_dir, args.calibration_file, bits=4)
    else:
        raise ValueError(f"Unsupported method: {args.method}")


if __name__ == "__main__":
    main()
