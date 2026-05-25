param(
    [string]$Python = "python",
    [string]$ModelName = "Qwen/Qwen3-30B-A3B",
    [string]$Task = "nli"
)

$ErrorActionPreference = "Stop"

& $Python -m pip install -r requirements.txt

# 1) QLoRA fine-tuning (adapter only)
& $Python -m src.llm.finetune_qlora `
  --task $Task `
  --model_name $ModelName `
  --output_dir "results/llm/$Task/q_lora"

# 2) Create a small calibration file from prompt text (example placeholder)
$calibFile = "results/llm/$Task/calibration.txt"
New-Item -ItemType Directory -Force -Path (Split-Path $calibFile) | Out-Null
@(
  "Premise: Birds can fly. Hypothesis: Sparrows can fly. Answer:",
  "Question: What do you use to cut paper? A) spoon B) scissors C) plate D) towel E) pillow Answer:"
) | Set-Content -Encoding UTF8 $calibFile

# 3) GPTQ INT4 quantization
& $Python -m src.llm.quantize_llm `
  --model $ModelName `
  --method gptq `
  --calibration_file $calibFile `
  --output_dir "results/llm/$Task/gptq_int4"

# 4) LLM calibration evaluation
& $Python -m src.llm.evaluate_llm `
  --task $Task `
  --model "results/llm/$Task/gptq_int4" `
  --teacher_fp32_ece 0.05 `
  --output_json "results/llm/$Task/metrics_gptq.json"
