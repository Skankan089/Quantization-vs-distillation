from __future__ import annotations

import argparse
import json
from pathlib import Path


def quantize_gptq(model_name_or_path: str, output_dir: str, calibration_texts: list[str], bits: int = 4) -> None:
    try:
        from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError("Install auto-gptq and transformers for GPTQ quantization.") from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    quantize_config = BaseQuantizeConfig(bits=bits, group_size=128, desc_act=False)
    model = AutoGPTQForCausalLM.from_pretrained(model_name_or_path, quantize_config=quantize_config)

    examples = [tokenizer(t, return_tensors="pt") for t in calibration_texts]
    model.quantize(examples)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.save_quantized(output_dir)
    tokenizer.save_pretrained(output_dir)


def quantize_awq(model_name_or_path: str, output_dir: str, calibration_texts: list[str]) -> None:
    try:
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError("Install autoawq and transformers for AWQ quantization.") from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    model = AutoAWQForCausalLM.from_pretrained(model_name_or_path)

    quant_config = {"zero_point": True, "q_group_size": 128, "w_bit": 4, "version": "GEMM"}
    model.quantize(tokenizer, quant_config=quant_config, calib_data=calibration_texts)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.save_quantized(output_dir)
    tokenizer.save_pretrained(output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize decoder-only LLMs with GPTQ or AWQ")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--method", required=True, choices=["gptq", "awq"])
    parser.add_argument("--calibration_file", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    calibration_path = Path(args.calibration_file)
    if not calibration_path.exists():
        raise FileNotFoundError(f"Calibration file not found: {calibration_path}")

    raw = calibration_path.read_text(encoding="utf-8")
    try:
        calibration_texts = json.loads(raw)
        if not isinstance(calibration_texts, list):
            raise ValueError
    except (json.JSONDecodeError, ValueError):
        # Fallback: treat as one-text-per-line
        calibration_texts = [line.strip() for line in raw.splitlines() if line.strip()]
    if not calibration_texts:
        raise ValueError("Calibration file is empty.")

    if args.method == "gptq":
        quantize_gptq(args.model, args.output_dir, calibration_texts)
    else:
        quantize_awq(args.model, args.output_dir, calibration_texts)


if __name__ == "__main__":
    main()
