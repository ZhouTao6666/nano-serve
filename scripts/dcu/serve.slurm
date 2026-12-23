#!/usr/bin/env bash
#SBATCH --job-name=nano-serve
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=dcu:1
#SBATCH --gres-flags=enforce-binding
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=nano-serve-%j.out
#SBATCH --error=nano-serve-%j.err
set -euo pipefail
root=${NANOSERVE_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}
port=${NANOSERVE_PORT:-8000}
export NANOSERVE_MODEL=${NANOSERVE_MODEL:-$HOME/models/Qwen3-0.6B}
printf 'Node=%s Job=%s Port=%s\n' "$(hostname)" "$SLURM_JOB_ID" "$port"
printf 'Query: curl --noproxy "*" http://%s:%s/health\n' "$(hostname)" "$port"
exec srun -N1 -n1 "$root/scripts/dcu/container.sh" python -m nanovllm.entrypoints.api_server \
  --model "$NANOSERVE_MODEL" --host 0.0.0.0 --port "$port" \
  --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 16 \
  --num-kv-cache-blocks 80 --enforce-eager \
  --enable-chunked-prefill --chunked-prefill-version v3 --prefill-chunk-size 512 "$@"
