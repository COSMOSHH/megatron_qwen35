#!/usr/bin/env python3
"""训练配方：人类可读超参 + 组装成 Megatron-Bridge ``ConfigContainer``。

怎么用
------
1. 只改本文件顶部「✏️ 改这里」区块。
2. ``bash run.sh``（或 smoke / bench / profile）。

文件结构
--------
- 顶部常量：路径、并行、LoRA、精度、加速开关（日常改这里）
- ``Cfg``：一次运行的快照（frozen dataclass）
- ``default_cfg`` / ``smoke_cfg`` / ``bench_cfg``：模式预设
- ``build_megatron_config``：把 Cfg 填进 Bridge（一般不用改）

与 Bridge 的分工
----------------
- 本文件：业务配方（并行度、LoRA、FP8、HybridEP…）
- Bridge ``finetune``：分布式 init、加载 ckpt、DataLoader、训练循环
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# =============================================================================
#  ✏️  改这里（日常调参只动这一段）
# =============================================================================

# --- 路径（训练前置：Megatron ckpt + 原始 JSONL 需已就绪）---
ROOT = Path("/workspace/qwen35_lora")
CKPT = "/workspace/models/Qwen3.5-35B-A3B_megatron_text"  # HF→Megatron 转换产物
TOKENIZER = f"{CKPT}/iter_0000000/tokenizer"
RAW_DATA = "/workspace/data/trace_pool_lite75_correct_qwen35_sft_turns.jsonl"
DATA_DIR = ROOT / "data" / "full"
SAVE_DIR = ROOT / "checkpoints" / "lora"
NPROC = 4  # 卡数；必须能被 TP*PP*EP 整除且 ≥ 该积

# --- 并行 / 序列 / batch ---
# MoE 自然选 EP：专家切到 4 卡；本任务不做 TP/PP。
TP, PP, EP = 1, 1, 4
SEQ_LENGTH = 32768
MICRO_BATCH = 1
GLOBAL_BATCH = 16  # 一次优化器更新的全局样本数

# --- LoRA（对齐 LlamaFactory 风格）---
LORA_DIM = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.08
LR = 2.0e-5
LORA_PLUS_RATIO = 16.0  # B 矩阵有效 LR = LR × 此值
WEIGHT_DECAY = 0.05
CLIP_GRAD = 1.0
WARMUP_FRACTION = 0.05
SEED = 42
# last_turn：只对最后一轮 assistant 算 loss（适合 tool-calling 轨迹）
LOSS_MODE: Literal["assistant", "last_turn", "full"] = "last_turn"

# --- 训练进度 ---
EPOCHS = 2.0  # 正式训用 epoch；smoke/bench 改用 iters
EVAL_INTERVAL = 200
EVAL_ITERS = 20
SAVE_INTERVAL = 200

# --- 加速（4×GB300 上扫过的默认）---
PRECISION: Literal["bf16", "fp8", "mxfp8"] = "fp8"
FLASH_ATTN: Literal[2, 3, 4] = 4
HYBRIDEP = True
# EP A2A overlap：可与 HybridEP 同开（需 hybridep_pad + peft_ep_overlap 补丁）。
# 开启后禁止 recompute_modules 含 "moe"；32k 易 OOM，8k 验证过吞吐提升。
EP_OVERLAP = False
HYBRIDEP_SMS = 16
RECOMPUTE: Literal["full", "selective", "off"] = "selective"
RECOMPUTE_MODULES = ("moe", "moe_act", "layernorm", "gdn_norm_out")
EP_OVERLAP_RECOMPUTE_MODULES = (
    "moe_act",
    "layernorm",
    "gdn_norm_out",
    "shared_experts",
    "core_attn",
)
EP_OVERLAP_OFFLOAD = False
EP_OVERLAP_OFFLOAD_MODULES = ("expert_fc1", "moe_act", "core_attn", "attn_proj", "qkv_linear")
CUDA_GRAPH = False  # 与 moe recompute 不兼容
PACKING = True  # Bridge offline packing：多条短样本拼进 seq_length

# =============================================================================
#  运行时快照
# =============================================================================


@dataclass(frozen=True)
class Cfg:
    """一次运行的完整超参快照（由 mode / CLI 生成，再交给 build_megatron_config）。"""

    name: str = "train"
    dataset_root: str = str(DATA_DIR)
    save_dir: str = str(SAVE_DIR)
    seq_length: int = SEQ_LENGTH
    tp: int = TP
    pp: int = PP
    ep: int = EP
    micro_batch_size: int = MICRO_BATCH
    global_batch_size: int = GLOBAL_BATCH
    lora_dim: int = LORA_DIM
    lora_alpha: int = LORA_ALPHA
    lora_dropout: float = LORA_DROPOUT
    lr: float = LR
    loraplus_lr_ratio: float = LORA_PLUS_RATIO
    weight_decay: float = WEIGHT_DECAY
    clip_grad: float = CLIP_GRAD
    warmup_fraction: float = WARMUP_FRACTION
    seed: int = SEED
    loss_mode: Literal["assistant", "last_turn", "full"] = LOSS_MODE
    num_epochs: float | None = EPOCHS
    train_iters: int | None = None
    eval_interval: int = EVAL_INTERVAL
    eval_iters: int = EVAL_ITERS
    save_interval: int = SAVE_INTERVAL
    log_interval: int = 1
    enable_packing: bool = PACKING
    packing_workers: int = 8
    recompute: Literal["full", "selective", "off"] = RECOMPUTE
    recompute_modules: tuple[str, ...] = RECOMPUTE_MODULES
    hybridep_num_sms: int = HYBRIDEP_SMS
    precision: Literal["bf16", "fp8", "mxfp8"] = PRECISION
    flash_attn_version: Literal[2, 3, 4] = FLASH_ATTN
    use_cuda_graph: bool = CUDA_GRAPH
    use_hybridep: bool = HYBRIDEP
    use_ep_overlap: bool = EP_OVERLAP
    ep_overlap_recompute_modules: tuple[str, ...] = EP_OVERLAP_RECOMPUTE_MODULES
    ep_overlap_offload: bool = EP_OVERLAP_OFFLOAD
    ep_overlap_offload_modules: tuple[str, ...] = EP_OVERLAP_OFFLOAD_MODULES
    manual_gc_interval: int = 200


def default_cfg() -> Cfg:
    """正式 2-epoch 训练。"""
    return Cfg()


def smoke_cfg() -> Cfg:
    """短序列 + 短迭代，验证环境与导入链。"""
    return Cfg(
        name="smoke",
        dataset_root=str(ROOT / "data" / "smoke"),
        save_dir=str(ROOT / "checkpoints" / "smoke"),
        seq_length=8192,
        num_epochs=None,
        train_iters=10,
        eval_interval=10_000,
        eval_iters=0,
        save_interval=10_000,
        recompute="off",
    )


def bench_cfg(iters: int = 8) -> Cfg:
    """固定 iters 测吞吐（不跑完整 epoch）。"""
    return Cfg(
        name="bench",
        save_dir=str(ROOT / "checkpoints" / "bench"),
        num_epochs=None,
        train_iters=iters,
        eval_interval=10_000,
        eval_iters=0,
        save_interval=10_000,
    )


def validate_world_size(c: Cfg) -> None:
    """torchrun 的 WORLD_SIZE 必须能被 TP*PP*EP 整除。"""
    import os

    world = int(os.environ.get("WORLD_SIZE", "1"))
    need = c.tp * c.pp * c.ep
    if need > world or world % need != 0:
        raise SystemExit(f"WORLD_SIZE={world} 必须能被 TP*PP*EP={need} 整除且 ≥ need")


def summarize(c: Cfg) -> str:
    return (
        f"{c.name}: TP{c.tp}/EP{c.ep} seq={c.seq_length} GBS={c.global_batch_size} "
        f"lora={c.lora_dim}/{c.lora_alpha} lr={c.lr} +{c.loraplus_lr_ratio} "
        f"prec={c.precision} FA{c.flash_attn_version} hybridep={c.use_hybridep} "
        f"ep_overlap={c.use_ep_overlap} recompute={c.recompute} "
        f"epochs={c.num_epochs} iters={c.train_iters}"
    )


# =============================================================================
#  Megatron-Bridge 组装（一般不用改）
# =============================================================================

# LoRA 挂载的 Megatron 线性层名（attention + MLP/专家）
LORA_TARGETS = [
    "linear_qkv",
    "linear_proj",
    "in_proj",
    "out_proj",
    "linear_fc1",
    "linear_fc2",
]


def build_megatron_config(c: Cfg):
    """把 ``Cfg`` 转成 Bridge ``ConfigContainer``，供 ``finetune()`` 使用。

    组装顺序（讲解用）：
    1. HF text_config → AutoBridge → Megatron model provider（此时不加载权重）
    2. 并行 / TE / MoE dispatcher / recompute
    3. PEFT LoRA（跳过 MTP）+ LoRA+ 学习率
    4. GPTSFTDatasetConfig（chat + packing）
    5. optim / schedule / precision / checkpoint / logger / env_vars
    """
    from typing import Optional

    import torch
    from torch import nn
    from transformers import AutoConfig

    from megatron.bridge import AutoBridge
    from megatron.bridge.data.builders import ChatSFTPreprocessingConfig, GPTSFTDatasetConfig
    from megatron.bridge.data.packing import PackedSequenceSpecs
    from megatron.bridge.peft.lora import LoRA
    from megatron.bridge.recipes.common import _peft_common
    from megatron.bridge.recipes.utils.environment_utils import COMMON_RECIPE_ENV_VARS
    from megatron.bridge.training.comm_overlap import CommOverlapConfig
    from megatron.bridge.training.config import (
        OptimizerConfigOverrideProvider,
        OptimizerConfigOverrideProviderContext,
    )
    from megatron.bridge.training.flex_dispatcher_backend import apply_flex_dispatcher_backend
    from megatron.bridge.training.mixed_precision import (
        bf16_mixed,
        bf16_with_fp8_current_scaling_mixed,
        bf16_with_mxfp8_mixed,
    )
    from megatron.core.optimizer import ParamKey

    # ----- LoRA+：B 矩阵（linear_out）用更高 LR -----
    @dataclass
    class _LoRAPlus(OptimizerConfigOverrideProvider):
        loraplus_lr_ratio: float = 16.0

        def build_config_overrides(self, context: OptimizerConfigOverrideProviderContext):
            overrides = dict(super().build_config_overrides(context) or {})
            if self.loraplus_lr_ratio <= 1.0:
                return overrides or None
            lr = float(context.optimizer_config.lr)
            mn = float(context.optimizer_config.min_lr or 0.0)
            overrides[ParamKey(name="*.adapter.linear_out.weight")] = {
                "max_lr": lr * self.loraplus_lr_ratio,
                "min_lr": mn * self.loraplus_lr_ratio,
            }
            return overrides

    # ----- 跳过 MTP 模块上的 LoRA（保留结构以加载 ckpt，但不训 MTP adapter）-----
    @dataclass
    class _SkipMtpLoRA(LoRA):
        def transform(self, module: nn.Module, name: Optional[str] = None, prefix: Optional[str] = None):
            parts = [p for p in (prefix or "").split(".") if p]
            if name:
                parts.append(name)
            if "mtp" in parts:
                return module
            return super().transform(module, name=name, prefix=prefix)

    # ----- 1) 模型 provider：结构来自 HF config，权重稍后从 Megatron ckpt 加载 -----
    text = AutoConfig.from_pretrained("Qwen/Qwen3.5-35B-A3B-Base", trust_remote_code=True).text_config
    text.architectures = ["Qwen3_5MoeForCausalLM"]
    m = AutoBridge.from_hf_config(text).to_megatron_provider(load_weights=False)
    m.tensor_model_parallel_size = c.tp
    m.pipeline_model_parallel_size = c.pp
    m.pipeline_dtype = torch.bfloat16
    m.virtual_pipeline_model_parallel_size = None
    m.context_parallel_size = 1
    m.expert_model_parallel_size = c.ep
    m.expert_tensor_parallel_size = 1
    m.sequence_parallel = c.tp > 1
    m.seq_length = c.seq_length
    m.transformer_impl = "transformer_engine"
    m.attention_backend = None
    m.flash_attention_version = c.flash_attn_version

    # 算子融合（默认保持开启）
    m.gradient_accumulation_fusion = True
    m.cross_entropy_loss_fusion = True
    m.cross_entropy_fusion_impl = "native"
    m.apply_rope_fusion = True
    m.bias_activation_fusion = True
    m.moe_grouped_gemm = True
    m.moe_router_fusion = True
    m.moe_permute_fusion = True
    m.moe_router_force_load_balancing = False
    m.moe_router_padding_for_fp8 = False
    m.moe_router_dtype = "fp32"

    # MoE token dispatcher：HybridEP(flex) 或经典 alltoall
    if c.use_hybridep:
        sms = int(c.hybridep_num_sms)
        m.moe_token_dispatcher_type = "flex"
        m.moe_flex_dispatcher_backend = "hybridep"
        m.moe_flex_dispatcher_num_sms = sms
        m.moe_hybridep_num_sms = sms
        m.moe_hybridep_num_sms_preprocessing = sms
        m.moe_hybridep_pad_uneven_dispatch_inputs = True
        m.high_priority_a2a_comm_stream = True
        # EP overlap 与 shared_expert_overlap 互斥
        m.moe_shared_expert_overlap = not c.use_ep_overlap
        m.overlap_moe_expert_parallel_comm = bool(c.use_ep_overlap)
        m.delay_wgrad_compute = False
    elif c.use_ep_overlap:
        m.moe_token_dispatcher_type = "alltoall"
        m.moe_flex_dispatcher_backend = None
        m.moe_shared_expert_overlap = False
        m.overlap_moe_expert_parallel_comm = True
        m.delay_wgrad_compute = False
        m.high_priority_a2a_comm_stream = True
    else:
        m.moe_token_dispatcher_type = "alltoall"
        m.moe_flex_dispatcher_backend = None
        m.moe_shared_expert_overlap = True
        m.overlap_moe_expert_parallel_comm = False
        m.delay_wgrad_compute = False

    if hasattr(m, "use_transformer_engine_op_fuser"):
        m.use_transformer_engine_op_fuser = False
    if hasattr(m, "moe_mlp_glu_interleave_size"):
        m.moe_mlp_glu_interleave_size = None

    if c.use_cuda_graph:
        m.cuda_graph_impl = "transformer_engine"
        m.cuda_graph_scope = ["moe_router", "moe_preprocess"]
        m.cuda_graph_warmup_steps = 3
        m.use_te_rng_tracker = True
    else:
        m.cuda_graph_impl = "none"

    # 保留 MTP 层以兼容 ckpt；loss 系数 0 表示不训 MTP
    m.mtp_num_layers = 1
    m.mtp_loss_scaling_factor = 0.0
    m.calculate_per_token_loss = True

    # 激活重算：省显存、费算力
    if c.recompute == "full":
        m.recompute_granularity, m.recompute_method, m.recompute_num_layers = "full", "uniform", 1
        m.recompute_modules = None
    elif c.recompute == "selective":
        m.recompute_granularity = "selective"
        m.recompute_method = m.recompute_num_layers = None
        m.recompute_modules = list(c.recompute_modules)
    else:
        m.recompute_granularity = m.recompute_method = m.recompute_num_layers = None
        m.recompute_modules = ["core_attn"]

    # EP overlap 禁止 recompute_modules 含 "moe"
    if c.use_ep_overlap:
        if c.recompute == "full":
            raise SystemExit("EP_OVERLAP 不支持 full recompute，请用 selective 或 off")
        if c.recompute == "selective":
            mods = [x for x in c.ep_overlap_recompute_modules if x != "moe"]
            if not mods:
                mods = ["core_attn"]
            m.recompute_granularity = "selective"
            m.recompute_method = m.recompute_num_layers = None
            m.recompute_modules = mods
        else:
            m.recompute_granularity = m.recompute_method = m.recompute_num_layers = None
            m.recompute_modules = ["core_attn"]
        if hasattr(m, "ep_overlap_early_attn_memory_release"):
            m.ep_overlap_early_attn_memory_release = True
        if c.ep_overlap_offload:
            m.fine_grained_activation_offloading = True
            m.offload_modules = list(c.ep_overlap_offload_modules)
            m.activation_offload_fraction = 1.0
        else:
            m.fine_grained_activation_offloading = False
            m.offload_modules = None
    else:
        m.fine_grained_activation_offloading = False
        m.offload_modules = None

    if c.use_hybridep:
        apply_flex_dispatcher_backend(m, m.moe_flex_dispatcher_backend)

    # ----- 2) ConfigContainer：PEFT 公共骨架 + 本配方 -----
    cfg = _peft_common()
    cfg.model = m
    cfg.peft = _SkipMtpLoRA(
        target_modules=list(LORA_TARGETS),
        dim=c.lora_dim,
        alpha=c.lora_alpha,
        dropout=c.lora_dropout,
        dropout_position="pre",
        lora_A_init_method="xavier",
        lora_B_init_method="zero",
        normalize_moe_lora=False,
        share_expert_adapters=True,
    )
    cfg.optimizer_config_override_provider = _LoRAPlus(loraplus_lr_ratio=c.loraplus_lr_ratio)
    cfg.tokenizer.tokenizer_type = "HuggingFaceTokenizer"
    cfg.tokenizer.tokenizer_model = TOKENIZER
    cfg.tokenizer.use_tokenizer_vocab_size = True

    # ----- 3) 数据：chat JSONL + offline packing -----
    packing = None
    if c.enable_packing:
        packing = PackedSequenceSpecs(
            packed_sequence_size=c.seq_length,
            num_tokenizer_workers=c.packing_workers,
            pad_seq_to_mult=1,
        )
    cfg.dataset = GPTSFTDatasetConfig(
        dataset_root=c.dataset_root,
        seq_length=c.seq_length,
        preprocessing=ChatSFTPreprocessingConfig(loss_mode=c.loss_mode),
        do_validation=c.eval_iters > 0,
        do_test=False,
        enable_offline_packing=c.enable_packing,
        offline_packing_specs=packing,
        dataloader_type="batch",
        num_workers=4,
        data_sharding=True,
        pin_memory=True,
        persistent_workers=True,
        seed=c.seed,
    )

    # ----- 4) 训练步数：epoch 或固定 iters -----
    if c.num_epochs is not None:
        cfg.train.train_iters = None
        cfg.train.num_epochs = c.num_epochs
        cfg.scheduler.lr_decay_iters = None
    else:
        assert c.train_iters is not None
        cfg.train.train_iters = c.train_iters
        cfg.train.num_epochs = None
        cfg.scheduler.lr_decay_iters = c.train_iters

    cfg.train.global_batch_size = c.global_batch_size
    cfg.train.micro_batch_size = c.micro_batch_size
    cfg.train.manual_gc = c.manual_gc_interval > 0
    cfg.train.manual_gc_interval = max(c.manual_gc_interval, 1)
    cfg.validation.eval_interval = c.eval_interval
    cfg.validation.eval_iters = c.eval_iters

    cfg.scheduler.lr_decay_style = "cosine"
    cfg.scheduler.lr_warmup_iters = cfg.scheduler.lr_warmup_samples = 0
    cfg.scheduler.lr_warmup_fraction = c.warmup_fraction
    cfg.scheduler.lr_warmup_init = 0.0
    cfg.scheduler.weight_decay_incr_style = "constant"
    cfg.scheduler.start_weight_decay = cfg.scheduler.end_weight_decay = c.weight_decay

    cfg.optimizer.lr = c.lr
    cfg.optimizer.min_lr = 0.0
    cfg.optimizer.weight_decay = c.weight_decay
    cfg.optimizer.clip_grad = c.clip_grad
    cfg.optimizer.adam_beta1, cfg.optimizer.adam_beta2, cfg.optimizer.adam_eps = 0.9, 0.999, 1e-8
    cfg.optimizer.use_precision_aware_optimizer = False
    for attr in ("main_grads_dtype", "main_params_dtype", "exp_avg_dtype", "exp_avg_sq_dtype"):
        setattr(cfg.optimizer, attr, torch.float32)

    # ----- 5) 精度 -----
    if c.precision == "fp8":
        cfg.mixed_precision = bf16_with_fp8_current_scaling_mixed()
    elif c.precision == "mxfp8":
        cfg.mixed_precision = bf16_with_mxfp8_mixed()
    else:
        cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.grad_reduce_in_fp32 = False

    if c.use_ep_overlap:
        cfg.comm_overlap = CommOverlapConfig(
            tp_comm_overlap=c.tp > 1,
            overlap_moe_expert_parallel_comm=True,
            delay_wgrad_compute=False,
            overlap_grad_reduce=True,
            overlap_param_gather=True,
        )
    else:
        cfg.comm_overlap = None

    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.overlap_param_gather = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.average_in_collective = False  # 配合 per-token loss

    # ----- 6) checkpoint：预训练加载 vs LoRA 保存 -----
    cfg.checkpoint.pretrained_checkpoint = CKPT
    cfg.checkpoint.save = c.save_dir
    cfg.checkpoint.load = None
    cfg.checkpoint.save_interval = c.save_interval
    cfg.checkpoint.save_optim = True
    cfg.checkpoint.load_optim = False
    cfg.checkpoint.load_rng = False
    cfg.checkpoint.ckpt_format = "torch_dist"
    cfg.checkpoint.fully_parallel_save = True
    cfg.checkpoint.most_recent_k = 5

    cfg.logger.log_interval = c.log_interval
    cfg.logger.tensorboard_dir = str(Path(c.save_dir) / "tb_logs")
    cfg.logger.log_throughput = True
    cfg.logger.log_throughput_to_tensorboard = True
    cfg.logger.log_timers_to_tensorboard = True
    cfg.logger.log_memory_to_tensorboard = True
    cfg.logger.log_device_memory_used = True
    cfg.logger.log_memory_interval = 50

    fa = int(c.flash_attn_version)
    cfg.env_vars = {
        **COMMON_RECIPE_ENV_VARS,
        "CUDA_DEVICE_MAX_CONNECTIONS": 1,
        "NVTE_FLASH_ATTN_V2": 1 if fa == 2 else 0,
        "NVTE_FLASH_ATTN_V3": 1 if fa == 3 else 0,
        "NVTE_FLASH_ATTN_V4": 1 if fa == 4 else 0,
        "TORCH_NCCL_HIGH_PRIORITY": 1,
        "TORCHINDUCTOR_CACHE_DIR": str(ROOT / ".cache" / "inductor"),
        "TRITON_CACHE_DIR": str(ROOT / ".cache" / "triton"),
    }
    if hasattr(cfg, "dist") and hasattr(cfg.dist, "distributed_timeout_minutes"):
        cfg.dist.distributed_timeout_minutes = 30
    cfg.rng.seed = c.seed
    if c.use_cuda_graph:
        cfg.rng.te_rng_tracker = True
    return cfg
