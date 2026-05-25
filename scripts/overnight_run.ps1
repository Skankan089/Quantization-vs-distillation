Set-Location "c:\Users\User\Desktop\quantization vs distillation"
$ErrorActionPreference = "Continue"

function Run-Step {
    param(
        [string]$Name,
        [string]$Command,
        [string]$SkipIf = ""
    )
    if ($SkipIf -and (Test-Path $SkipIf)) {
        Write-Host "`n``[SKIP``] $Name - already exists: $SkipIf" -ForegroundColor Cyan
        return
    }
    Write-Host "`n``[START``] $Name" -ForegroundColor Yellow
    Invoke-Expression $Command
    if ($LASTEXITCODE -ne 0) {
        Write-Host "``[FAILED``] $Name (exit code $LASTEXITCODE)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host "``[DONE``] $Name" -ForegroundColor Green
}

# ════════════════════════════════════════════════════════════════════
# QA
# ════════════════════════════════════════════════════════════════════

# 1. QA student distillation (auto-resumes from latest checkpoint)
Run-Step "QA student distillation" `
    "python -m src.training.distill --task qa --teacher_model results/checkpoints/teacher_qa_roberta_large/checkpoint-68163 --student_model bert-base-uncased --output_dir results/checkpoints/student_qa_bert_base --per_device_train_batch_size 4 --save_steps 2000 --save_total_limit 2" `
    "results/checkpoints/student_qa_bert_base/best/config.json"

# 2. QA teacher eval (to get teacher ECE for CCD)
Run-Step "QA teacher eval" `
    "python -m src.evaluate --task qa --model results/checkpoints/teacher_qa_roberta_large/checkpoint-68163 --teacher_fp32_ece 0.0 --output_json results/metrics/qa_teacher_fp32.json" `
    "results/metrics/qa_teacher_fp32.json"

# 3. QA student INT8 quantize
Run-Step "QA student INT8 quantize" `
    "python -m src.compression.quantize --model results/checkpoints/student_qa_bert_base/best --output_dir results/checkpoints/student_qa_bert_base_int8 --method int8 --task_type qa" `
    "results/checkpoints/student_qa_bert_base_int8/model.safetensors"

# 4. QA student INT8 eval
$qaTeacherEce = (Get-Content "results/metrics/qa_teacher_fp32.json" | ConvertFrom-Json).ece
Run-Step "QA student INT8 eval" `
    "python -m src.evaluate --task qa --model results/checkpoints/student_qa_bert_base_int8 --teacher_fp32_ece $qaTeacherEce --output_json results/metrics/qa_student_int8.json" `
    "results/metrics/qa_student_int8.json"

# ════════════════════════════════════════════════════════════════════
# NLI — teacher baseline eval (student already done)
# ════════════════════════════════════════════════════════════════════

Run-Step "NLI teacher eval" `
    "python -m src.evaluate --task nli --model results/checkpoints/teacher_nli_roberta_large/checkpoint-102800 --teacher_fp32_ece 0.0 --output_json results/metrics/nli_teacher_fp32.json" `
    "results/metrics/nli_teacher_fp32.json"

# ════════════════════════════════════════════════════════════════════
# Summarization
# ════════════════════════════════════════════════════════════════════

# 5. Summarization student distillation (bart-base student, bart-large teacher)
Run-Step "Summarization student distillation" `
    "python -m src.training.distill --task summarization --teacher_model results/checkpoints/teacher_xsum_bart_large/best --student_model facebook/bart-base --output_dir results/checkpoints/student_xsum_bart_base --per_device_train_batch_size 2 --save_steps 2000 --save_total_limit 2" `
    "results/checkpoints/student_xsum_bart_base/best/config.json"

# 6. Summarization student INT8 quantize
Run-Step "Summarization student INT8 quantize" `
    "python -m src.compression.quantize --model results/checkpoints/student_xsum_bart_base/best --output_dir results/checkpoints/student_xsum_bart_base_int8 --method int8 --task_type seq2seq" `
    "results/checkpoints/student_xsum_bart_base_int8/model.safetensors"

# 7. Summarization student INT8 eval
$sumTeacherEce = (Get-Content "results/metrics/summarization_teacher_xsum_best_full.json" | ConvertFrom-Json).ece
Run-Step "Summarization student INT8 eval" `
    "python -m src.evaluate --task summarization --model results/checkpoints/student_xsum_bart_base_int8 --teacher_fp32_ece $sumTeacherEce --output_json results/metrics/summarization_student_int8.json" `
    "results/metrics/summarization_student_int8.json"

# ════════════════════════════════════════════════════════════════════
Write-Host "`n ALL OVERNIGHT STEPS COMPLETE" -ForegroundColor Green
