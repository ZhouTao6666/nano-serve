#!/usr/bin/env bash
set -eo pipefail
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
source /opt/dtk/env.sh
root=${NANOSERVE_ROOT:?}
export XDG_CACHE_HOME="$root/.dcu/cache"
export TRITON_CACHE_DIR="$root/.dcu/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$root/.dcu/cache/inductor"
export HF_HUB_OFFLINE=1
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
if [[ ${1:-} == setup ]]; then
  python3 -m venv --without-pip --system-site-packages "$root/.dcu/venv"
  source "$root/.dcu/venv/bin/activate"
  shift
  /usr/bin/python3 -m pip --python "$root/.dcu/venv/bin/python" install --no-compile -r "$root/scripts/dcu/requirements.txt" "$@"
  exit 0
fi
source "$root/.dcu/venv/bin/activate"
exec "$@"
