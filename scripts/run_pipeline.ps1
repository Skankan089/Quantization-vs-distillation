param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"

Write-Host "Installing dependencies..."
& $Python -m pip install evaluate seaborn wandb hydra-core omegaconf optimum sentencepiece rouge-score seqeval peft trl

Write-Host "Example: train NLI teacher"
& $Python -m src.training.finetune_teacher `
  --task nli `
  --model_name roberta-large `
  --output_dir results/checkpoints/teacher_nli_roberta_large `
  --save_steps 2000 `
  --save_total_limit 2

Write-Host "Example: distill NLI student"
& $Python -m src.training.distill `
  --task nli `
  --teacher_model results/checkpoints/teacher_nli_roberta_large/best `
  --student_model bert-base-uncased `
  --output_dir results/checkpoints/student_nli_bert_base `
  --save_steps 2000 `
  --save_total_limit 2

Write-Host "Example: quantize distilled NLI student to INT8"
& $Python -m src.compression.quantize `
  --model results/checkpoints/student_nli_bert_base/best `
  --output_dir results/checkpoints/student_nli_bert_base_int8 `
  --method int8 `
  --task_type classification

Write-Host "Example: evaluate calibration"
& $Python -m src.evaluate `
  --task nli `
  --model results/checkpoints/student_nli_bert_base_int8 `
  --teacher_fp32_ece 0.035 `
  --output_json results/metrics/nli_student_int8.json
