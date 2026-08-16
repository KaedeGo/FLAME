#!/usr/bin/env bash

set -euo pipefail

FLAME_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
FLAME_PYTHON="${FLAME_PYTHON:-python}"
FLAME_DEVICE="${FLAME_DEVICE:-cuda:0}"
FLAME_EPOCHS="${FLAME_EPOCHS:-100}"
FLAME_MINE_EPOCHS="${FLAME_MINE_EPOCHS:-30}"
FLAME_IMPUTE="${FLAME_IMPUTE:-LOCF+MASK}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONPATH="${FLAME_REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

read -r -a FLAME_DATASET_LIST <<< "${FLAME_DATASETS:-mimic3 mimic4}"
read -r -a FLAME_TASK_LIST <<< "${FLAME_TASKS:-ihm readm}"

for dataset in "${FLAME_DATASET_LIST[@]}"; do
    for task in "${FLAME_TASK_LIST[@]}"; do
        common_args=(
            --model flame
            --task "${task}"
            --dataset "${dataset}"
            --impute "${FLAME_IMPUTE}"
            --epochs "${FLAME_EPOCHS}"
            --mine-epochs "${FLAME_MINE_EPOCHS}"
            --device "${FLAME_DEVICE}"
            --seg-len 4
            --learning-rate 5e-5
        )

        "${FLAME_PYTHON}" -m flame_ehr.main "${common_args[@]}" --no-lora
        "${FLAME_PYTHON}" -m flame_ehr.main "${common_args[@]}" \
            --lora --lora-r 8 --lora-dropout 0.0 --lamda 0.5 --ortho-lamda 0.1
    done
done
