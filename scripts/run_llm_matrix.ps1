param(
    [string]$Python = "python",
    [string]$Task = "nli",
    [string]$QuantMethod = "gptq"
)

$ErrorActionPreference = "Stop"

$models = @(
  "Qwen/Qwen3-30B-A3B",
  "Qwen/Qwen3-32B",
  "google/gemma-2-27b",
  "meta-llama/Llama-3.1-70B"
)

# If you have a valid GPT-OSS 20B HF id, add it here.
# $models += "<your-gpt-oss-20b-hf-id>"

& $Python -m pip install -r requirements.txt

foreach ($m in $models) {
  $safeName = $m.Replace("/", "__").Replace(".", "_").ToLower()
  $baseDir = "results/llm/$Task/$safeName"

  & $Python -m src.llm.finetune_qlora `
    --task $Task `
    --model_name $m `
    --output_dir "$baseDir/q_lora"

  $calibFile = "$baseDir/calibration.txt"
  & $Python -m src.llm.build_calibration_file `
    --task $Task `
    --output_file $calibFile `
    --num_samples 128

  & $Python -m src.llm.quantize_llm `
    --model $m `
    --method $QuantMethod `
    --calibration_file $calibFile `
    --output_dir "$baseDir/${QuantMethod}_int4"

  & $Python -m src.llm.evaluate_llm `
    --task $Task `
    --model "$baseDir/${QuantMethod}_int4" `
    --teacher_fp32_ece 0.05 `
    --output_json "$baseDir/metrics_${QuantMethod}.json"
}
