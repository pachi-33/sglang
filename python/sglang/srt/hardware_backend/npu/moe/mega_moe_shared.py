"""Ascend MegaMoE inputs for GLM-5 replicated shared experts."""

from dataclasses import dataclass
from functools import lru_cache

import torch
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_buffer, get_forward


@dataclass
class MegaMoEForward:
    # None keeps the separate shared MLP when only fast preparation is enabled.
    shared_args: dict | None
    fast_prep: bool
    padding: torch.Tensor | None = None
    valid_ids: torch.Tensor | None = None

    def mask_weights(self, weights, count):
        size, device = weights.shape[0], weights.device
        # Bucket by powers of two so variable prefill lengths cannot retain
        # an arange for every distinct batch size.
        capacity = 1 << (max(1, size) - 1).bit_length()
        rows = get_buffer(
            f"npu_mega_moe_rows_{device}_{capacity}",
            lambda: torch.arange(capacity, dtype=torch.int32, device=device),
        )
        self.padding = (rows[:size] >= count)[:, None]
        weights.masked_fill_(self.padding, 0)
        return self.padding

    def prepare_inputs(self, x, ids, weights):
        # Built-in NPU TopK returns distinct valid IDs even on padding. Keep
        # those IDs distributed instead of directing all padding to experts 0..K.
        # Zero routing weights alone cannot suppress the unweighted shared MLP.
        if self.padding is not None:
            x = x.masked_fill(self.padding, 0)
        return (
            x.contiguous(),
            ids.int().contiguous(),
            weights.float().contiguous(),
            None,
        )


def shared_expert_args(shared, config, format_cast):
    """Restore [1, N, K] weights and [1, N, K/64, 2] paired E8M0 scales.

    Keep the linear views for unfused calls. Apply the routed path's NZ
    conversion so both sets of weights use the same format.
    """
    gate_up, down = shared.gate_up_proj, shared.down_proj
    # The MXFP8 loader replaces the Parameters when reloading a checkpoint.
    # Invalidate the packed copy if it replaces either weight or scale.
    sources = (
        gate_up.weight,
        getattr(gate_up, "weight_scale_inv", None),
        down.weight,
        getattr(down, "weight_scale_inv", None),
    )
    cached = getattr(shared, "_mega_moe_cache", None)
    if cached is not None and all(a is b for a, b in zip(sources, cached[0])):
        return cached[1]

    hidden = config.hidden_size
    inter = config.intermediate_size_per_partition
    args = {}
    projections = ((gate_up, 2 * inter, hidden), (down, hidden, inter))
    for i, (proj, n, k) in enumerate(projections, 1):
        weight = proj.weight
        scale = getattr(proj, "weight_scale_inv", None)
        if (
            proj.bias is not None
            or weight is None
            or weight.dtype != torch.float8_e4m3fn
            or weight.shape != (k, n)
            or k % 64
            or scale is None
            or scale.dtype not in (torch.uint8, torch.float8_e8m0fnu)
            or scale.shape != (k // 64, n, 2)
            or scale.device != weight.device
        ):
            raise ValueError(f"Incompatible MegaMoE shared MXFP8 projection {i}")
        w = weight.T.unsqueeze(0)
        sf = scale.transpose(0, 1).unsqueeze(0)
        if not w.is_contiguous() or not sf.is_contiguous():
            raise ValueError(f"Expected transposed shared MXFP8 projection {i}")
        args[f"shared_l{i}_weights"] = [format_cast(w)]
        args[f"shared_l{i}_weights_sf"] = [sf.view(torch.float8_e8m0fnu)]
    shared._mega_moe_cache = (sources, args)
    return args


_ARCH22_MIN_SHARED_INTERMEDIATE = 256
_ARCH22_SHARED_INTERMEDIATE_ALIGN = 128


def _prepare_arch22_shared_linear(
    linear: torch.nn.Module,
    *,
    expected_in: int,
    allow_bf16_nd: bool,
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None, str] | None:
    """Return (weights, scales, kind) for one arch22 shared expert projection."""
    from sglang.srt.hardware_backend.npu.moe.mega_moe import _scale_to_uint64
    from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
        NPUW8A8Int8DynamicLinearMethod,
    )
    from sglang.srt.hardware_backend.npu.utils import NPUACLFormat
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    if getattr(linear, "bias", None) is not None or getattr(linear, "tp_size", 1) != 1:
        return None
    weight = getattr(linear, "weight", None)
    # ModelSlim and compressed-tensors wrap the NPU kernel in a scheme.
    quant_method = getattr(
        getattr(linear, "scheme", None), "kernel", getattr(linear, "quant_method", None)
    )
    if weight is None or quant_method is None:
        return None

    if isinstance(quant_method, NPUW8A8Int8DynamicLinearMethod):
        # prepare_w8a8_int8_linear_weights already transposed to [in, out] FRACTAL_NZ.
        w = weight.data
        scale = getattr(linear, "weight_scale", None)
        if (
            w.dtype != torch.int8
            or w.ndim != 2
            or w.shape[0] != expected_in
            or scale is None
        ):
            return None
        scale_1d = scale.data.flatten().contiguous()
        if scale_1d.shape[0] != w.shape[1]:
            return None
        return [w], [_scale_to_uint64(scale_1d)], "int8"

    if isinstance(quant_method, UnquantizedLinearMethod):
        w = weight.data
        if w.dtype != torch.bfloat16 or w.ndim != 2 or w.shape[1] != expected_in:
            return None
        w = w.transpose(0, 1).contiguous()
        if not allow_bf16_nd:
            from sgl_kernel_npu.operators.data_move import format_cast

            w = format_cast(w, int(NPUACLFormat.ACL_FORMAT_FRACTAL_NZ))
        return [w], None, "bf16"

    return None


def arch22_shared_expert_args(shared, config, *, routed_is_int8: bool) -> dict | None:
    """Build and cache arch22 MegaMoE shared expert kwargs, or None if ineligible."""
    gate_up = getattr(shared, "gate_up_proj", None)
    down = getattr(shared, "down_proj", None)
    if gate_up is None or down is None:
        return None

    sources = (
        getattr(gate_up, "weight", None),
        getattr(gate_up, "weight_scale", None),
        getattr(down, "weight", None),
        getattr(down, "weight_scale", None),
    )
    # Mixed INT8/BF16 down projection is valid only with W8A8 routing.
    if (
        sources[0] is not None
        and sources[0].dtype == torch.int8
        and sources[2] is not None
        and sources[2].dtype == torch.bfloat16
        and not routed_is_int8
    ):
        return None
    cached = getattr(shared, "_mega_moe_arch22_cache", None)
    if cached is not None and all(a is b for a, b in zip(sources, cached[0])):
        return cached[1]

    hidden = config.hidden_size
    w1_prepared = _prepare_arch22_shared_linear(
        gate_up, expected_in=hidden, allow_bf16_nd=False
    )
    if w1_prepared is None:
        shared._mega_moe_arch22_cache = (sources, None)
        return None
    w1_list, s1_list, w1_kind = w1_prepared
    shared_n = w1_list[0].shape[1]
    if (
        shared_n % 2 != 0
        or (shared_n // 2) < _ARCH22_MIN_SHARED_INTERMEDIATE
        or (shared_n // 2) % _ARCH22_SHARED_INTERMEDIATE_ALIGN != 0
    ):
        shared._mega_moe_arch22_cache = (sources, None)
        return None

    w2_prepared = _prepare_arch22_shared_linear(
        down,
        expected_in=shared_n // 2,
        allow_bf16_nd=(w1_kind == "int8" and routed_is_int8),
    )
    if w2_prepared is None:
        shared._mega_moe_arch22_cache = (sources, None)
        return None
    w2_list, s2_list, w2_kind = w2_prepared
    if w2_list[0].shape[1] != hidden or (
        w1_kind != w2_kind
        and not (w1_kind == "int8" and w2_kind == "bf16" and routed_is_int8)
    ):
        shared._mega_moe_arch22_cache = (sources, None)
        return None

    args = {
        "shared_l1_weights": w1_list,
        "shared_l2_weights": w2_list,
        "shared_l1_weights_sf": s1_list,
        "shared_l2_weights_sf": s2_list,
    }
    shared._mega_moe_arch22_cache = (sources, args)
    return args


def _run_scoped_mega_moe(moe, hidden_states, forward_batch, args, fast_prep):
    with get_forward().scoped(npu_mega_moe_forward=MegaMoEForward(args, fast_prep)):
        if args is None:
            return moe.forward_deepep(hidden_states, forward_batch)

        # Native combine includes the shared MLP. Do not launch its side stream
        # or scale the combined output a second time.
        if hidden_states.shape[0]:
            logits = moe.gate(hidden_states, forward_batch=forward_batch)
            topk = moe.topk(hidden_states, logits)
        else:
            topk = moe.topk.empty_topk_output(hidden_states.device)
        return moe.experts(hidden_states=hidden_states, topk_output=topk)


@lru_cache(maxsize=1)
def _is_a3() -> bool:
    from torch_npu.npu._backends import get_soc_version

    return 250 <= get_soc_version() < 260


def _try_arch22_mega_moe_forward(moe, hidden_states, forward_batch):
    """Arch22 (Atlas A2/A3) MegaMoE shared-expert fusion path (incl. draft)."""
    if not envs.SGLANG_ENABLE_NPU_MEGA_MOE_SHARED.get():
        return None
    if getattr(moe.config, "model_type", None) not in ("glm_moe_dsa", "glm5_next_text"):
        return None
    shared = getattr(moe, "shared_experts", None)
    if (
        shared is None
        or getattr(moe, "num_fused_shared_experts", 0) != 0
        or getattr(moe, "is_hash", False)
        or getattr(moe, "_fuse_shared_experts_inside_sbo", False)
    ):
        return None

    from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
        NPUUnquantMoEMethod,
        NPUW4A8Int8MoEMethod,
        NPUW8A8Int8MoEMethod,
    )
    from sglang.srt.layers.moe.topk import routing_simulation_enabled
    from sglang.srt.model_executor.runner_utils.prefill_graph import (
        is_in_prefill_graph_scope,
    )

    layer = moe.experts
    ops = layer.dispatcher.moe_ascend_ops_config
    is_prefill = get_forward().is_extend_in_batch or is_in_prefill_graph_scope()
    mode = ops.prefill if is_prefill else ops.decode
    if mode != "fused_op":
        return None

    arch22_kernels = (NPUUnquantMoEMethod, NPUW8A8Int8MoEMethod, NPUW4A8Int8MoEMethod)
    router = moe.topk.topk_config
    if (
        not isinstance(layer.w2_kernel, arch22_kernels)
        or type(layer.w13_kernel) is not type(layer.w2_kernel)
        or router.scoring_func != "sigmoid"
        or router.custom_routing_function is not None
        or router.num_shared_topk_slots
        or routing_simulation_enabled()
    ):
        return None

    config = layer.moe_runner_config
    shared_limit = getattr(shared, "swiglu_limit", None)
    if (
        config.activation != "silu"
        or config.gemm1_clamp_limit is not None
        or shared_limit != config.swiglu_limit
    ):
        return None

    # A2 only supports W4A8 routed + W8A8 shared. A3 also supports
    # W8A8 routing (including BF16 shared down) and all-BF16 experts.
    kernel = layer.w2_kernel
    if not isinstance(kernel, NPUW4A8Int8MoEMethod) and not _is_a3():
        return None
    gate_up = getattr(shared, "gate_up_proj", None)
    weight = getattr(gate_up, "weight", None)
    expected_dtype = (
        torch.bfloat16 if isinstance(kernel, NPUUnquantMoEMethod) else torch.int8
    )
    if weight is None or weight.dtype != expected_dtype:
        return None
    if expected_dtype == torch.int8 and envs.SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT.get():
        return None
    args = arch22_shared_expert_args(
        shared, config, routed_is_int8=isinstance(kernel, NPUW8A8Int8MoEMethod)
    )
    if args is None:
        return None
    return _run_scoped_mega_moe(
        moe, hidden_states, forward_batch, args, fast_prep=False
    )


def try_mega_moe_forward(moe, hidden_states, forward_batch) -> torch.Tensor | None:
    """Return None to use the model's normal dispatch and shared MLP."""
    if torch.compiler.is_compiling():
        return None

    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    if not is_npu_arch35():
        return _try_arch22_mega_moe_forward(moe, hidden_states, forward_batch)

    shared_enabled = envs.SGLANG_ENABLE_NPU_MEGA_MOE_SHARED.get()
    fast_prep = envs.SGLANG_NPU_MEGA_MOE_FAST_PREP.get()
    if (
        not (shared_enabled or fast_prep)
        or getattr(moe.config, "model_type", None) != "glm5_next_text"
        or moe.is_nextn
        or moe.is_hash
        or moe._fuse_shared_experts_inside_sbo
        or not moe._shared_expert_tp1
        or moe.n_shared_experts != 1
    ):
        return None

    # Match the dispatcher's batch-wide phase, including ranks with no rows.
    layer = moe.experts
    ops = layer.dispatcher.moe_ascend_ops_config
    mode = ops.prefill if get_forward().is_extend_in_batch else ops.decode
    if mode != "fused_op":
        return None

    from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
        NPUMXFP8MoEMethod,
    )
    from sglang.srt.hardware_backend.npu.utils import npu_format_cast
    from sglang.srt.layers.moe.topk import routing_simulation_enabled
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        is_in_breakable_cuda_graph,
    )
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
        is_in_tc_piecewise_cuda_graph,
    )
    from sglang.srt.model_executor.runner_utils.prefill_graph import (
        is_in_prefill_graph_scope,
    )

    router = moe.topk.topk_config
    if (
        is_in_prefill_graph_scope()
        or is_in_tc_piecewise_cuda_graph()
        or is_in_breakable_cuda_graph()
        or not isinstance(layer.w13_kernel, NPUMXFP8MoEMethod)
        or not isinstance(layer.w2_kernel, NPUMXFP8MoEMethod)
        or router.scoring_func != "sigmoid"
        or router.custom_routing_function is not None
        or router.num_shared_topk_slots
        or routing_simulation_enabled()
    ):
        return None

    args = None
    if shared_enabled:
        config = layer.moe_runner_config
        shared = moe.shared_experts
        if (
            config.activation != "silu"
            or config.gemm1_clamp_limit is not None
            or shared.swiglu_limit != config.swiglu_limit
        ):
            raise ValueError("MegaMoE requires matching routed and shared SwiGLU")
        args = shared_expert_args(shared, config, npu_format_cast)

    return _run_scoped_mega_moe(moe, hidden_states, forward_batch, args, fast_prep)
