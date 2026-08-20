#!/usr/bin/env bash
# =============================================================================
# 一键启动：数据准备（如需）+ 4 卡 torchrun
# =============================================================================
#
# 用法:
#   bash run.sh              # 正式 2-epoch 训练
#   bash run.sh smoke        # 8k 短冒烟（验环境）
#   bash run.sh bench        # 8-iter 测吞吐
#   bash run.sh profile      # torch.profiler
#   bash run.sh bench -- --iters 8 --flash-attn 4 --precision bf16
#
# 前置:
#   1. NeMo 26.06 容器 + 本仓 env 补丁（train.py 自动加载）
#   2. Megatron 格式权重（见 scripts/convert_hf_to_megatron.sh）
#   3. 原始 chat JSONL（config.RAW_DATA）
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
MB="${MEGATRON_BRIDGE:-/workspace/Megatron-Bridge}"

# Bridge + Megatron-LM 源码优先于镜像内 site-packages
export PYTHONPATH="${MB}/src:${MB}/3rdparty/Megatron-LM:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29521}"

MODE="${1:-train}"
shift || true

NPROC="${NPROC:-4}"
LOG_DIR="${ROOT}/logs"
mkdir -p "${LOG_DIR}"

prepare_data() {
  local out="$1"; shift
  if [[ -f "${out}/training.jsonl" ]]; then
    echo "[data] reuse ${out}"
    return
  fi
  echo "[data] preparing → ${out}"
  python3 "${ROOT}/scripts/prepare_data.py" --out-dir "${out}" "$@"
}

case "${MODE}" in
  train)
    prepare_data "${ROOT}/data/full" --val-ratio 0.01 --seed 42
    ;;
  smoke)
    prepare_data "${ROOT}/data/smoke" \
      --max-seq-length 8192 --val-ratio 0.05 \
      --max-train 128 --max-val 8 --scan-limit 4000 --seed 42
    ;;
  bench|profile)
    prepare_data "${ROOT}/data/full" --val-ratio 0.01 --seed 42
    ;;
  -h|--help|help)
    sed -n '2,16p' "$0"
    exit 0
    ;;
  *)
    echo "unknown mode: ${MODE} (train|smoke|bench|profile)"; exit 1
    ;;
esac

LOG="${LOG_DIR}/${MODE}_$(date +%Y%m%d_%H%M%S).log"
echo "[run] mode=${MODE} → ${LOG}"
torchrun --nproc_per_node="${NPROC}" \
  --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}" \
  "${ROOT}/train.py" "${MODE}" "$@" \
  2>&1 | tee "${LOG}"
echo "[run] done  log=${LOG}"
