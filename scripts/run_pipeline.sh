#!/usr/bin/env bash
set -euo pipefail

PYTHON=${PYTHON:-python}

${PYTHON} -m pip install -r requirements.txt

${PYTHON} -m src.training.finetune_teacher \
  --task nli \
  --model_name roberta-large \
  --output_dir results/checkpoints/teacher_nli_roberta_large

${PYTHON} -m src.training.distill \
  --task nli \
  --teacher_model results/checkpoints/teacher_nli_roberta_large/best \
  --student_model bert-base-uncased \
  --output_dir results/checkpoints/student_nli_bert_base

${PYTHON} -m src.compression.quantize \
  --model results/checkpoints/student_nli_bert_base/best \
  --output_dir results/checkpoints/student_nli_bert_base_int8 \
  --method int8 \
  --task_type classification

${PYTHON} -m src.evaluate \
  --task nli \
  --model results/checkpoints/student_nli_bert_base_int8 \
  --teacher_fp32_ece 0.035 \
  --output_json results/metrics/nli_student_int8.json
