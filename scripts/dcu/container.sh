#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
if ! command -v apptainer >/dev/null; then
  source /etc/profile.d/modules.sh
  module load "${NANOSERVE_APPTAINER_MODULE:-apptainer/1.2.4}"
fi
if [[ -f "$root/.dcu/local.env" ]]; then
  source "$root/.dcu/local.env"
fi
image=${NANOSERVE_SIF:?Set NANOSERVE_SIF to the Hygon Apptainer image}
model=${NANOSERVE_MODEL:-$HOME/models/Qwen3-0.6B}
binds=(--bind "$root:$root")
for data in "$model" "${NANOSERVE_MODELS:-}" "${NANOSERVE_DATASETS:-}"; do
  if [[ -d "$data" ]]; then
    binds+=(--bind "$data:$data:ro")
  fi
done
export APPTAINERENV_NANOSERVE_MODEL="$model"
if [[ -d /opt/hyhal ]]; then binds+=(--bind /opt/hyhal:/opt/hyhal); fi
if [[ -n ${SLURM_JOB_ID:-} ]]; then
  allocated=${SLURM_STEP_GPUS:-${SLURM_JOB_GPUS:-}}
  [[ $allocated =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "Unexpected DCU allocation: $allocated" >&2; exit 1; }
  IFS=, read -ra physical <<< "$allocated"
  indices=()
  for device in "${physical[@]}"; do indices+=("$((10#$device + 1))"); done
  export APPTAINERENV_HIP_VISIBLE_DEVICES_IDX=$(IFS=,; echo "${indices[*]}")
  export APPTAINERENV_HIP_VISIBLE_DEVICES=$(IFS=,; echo "${!physical[*]}")
fi
unset APPTAINERENV_ROCR_VISIBLE_DEVICES APPTAINERENV_CUDA_VISIBLE_DEVICES
export APPTAINERENV_NANOSERVE_ROOT="$root"
export APPTAINERENV_OMP_NUM_THREADS=4
export APPTAINERENV_TOKENIZERS_PARALLELISM=false
exec apptainer exec --cleanenv --no-home --pwd "$root" "${binds[@]}" "$image" bash "$root/scripts/dcu/inside.sh" "$@"
