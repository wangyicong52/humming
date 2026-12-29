# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TK300 WO-A with uniform groups and BF16 outputs."""

import torch

from humming import dtypes
from humming.config import InputQuantizationMode, WeightScaleType
from humming.forward import humming_forward
from humming.ops.launcher import get_stream_k_locks_numel
from humming.schema import HummingInputSchema, HummingWeightSchema
from humming.tk300_schedules import projection_schedules
from humming.transform import prepare_and_transform_humming_tensors

WO_A_WEIGHT_SHAPE = (8192, 4096)
WO_A_GROUPS = 8
_GROUPED_CONFIG = '{"gemm_type":"grouped_contiguous"}'
_UNIFORM_CONFIG = '{"gemm_type":"grouped_contiguous","use_uniform_grouped_output":true}'
_INTERLEAVED_CONFIGS = {
    rows: f'{{"gemm_type":"grouped_contiguous","grouped_interleaved_rows":{rows}}}' for rows in (32, 40)
}


class GroupedProjection:
    def __init__(self, config, device, max_cached_rows: int, interleaved_output: bool = False):
        self.config = config
        self.interleaved_output = interleaved_output
        self.schedules = (
            projection_schedules(WO_A_WEIGHT_SHAPE, WO_A_GROUPS, device)
            if config.a_dtype == dtypes.bfloat16
            else {}
        )
        rows = torch.arange(max_cached_rows + 1, dtype=torch.int32)
        groups = torch.arange(WO_A_GROUPS + 1, dtype=torch.int32)
        self.offsets = (rows[:, None] * groups).to(device)
        self.group_ids = groups.to(device)
        self.max_cached_rows = max_cached_rows
        self.locks = torch.zeros(get_stream_k_locks_numel(device), dtype=torch.int32, device=device)

    @classmethod
    def prepare(cls, weight, scales, max_cached_rows: int = 512):
        """Return the runtime and tensors to register as model parameters."""
        n, k = WO_A_WEIGHT_SHAPE
        if tuple(weight.shape) != (n, k) or weight.dtype != torch.float8_e4m3fn:
            raise ValueError("WO-A requires checkpoint E4M3 weight [8192, 4096]")
        return cls._prepare(
            weight, scales, dtypes.float8e4m3, HummingInputSchema(a_dtype=dtypes.bfloat16), max_cached_rows
        )

    @classmethod
    def prepare_mxfp4(cls, weight, scales, *, interleaved_output: bool = False, max_cached_rows: int = 512):
        """Prepare packed E2M1 weights for group-32 dynamic MXFP4 activations."""
        n, k = WO_A_WEIGHT_SHAPE
        if tuple(weight.shape) != (n, k // 2) or weight.dtype != torch.uint8:
            raise ValueError("MXFP4 WO-A requires packed E2M1 weight [8192, 2048]")
        schema = HummingInputSchema(
            a_dtype=dtypes.float4e2m1,
            input_scale_dtype=dtypes.float8e8m0,
            input_scale_group_size=32,
            input_quant_mode=InputQuantizationMode.DynamicGroup,
        )
        return cls._prepare(weight, scales, dtypes.float4e2m1, schema, max_cached_rows, interleaved_output)

    @classmethod
    def _prepare(cls, weight, scales, weight_dtype, input_schema, max_cached_rows, interleaved_output=False):
        n, k = WO_A_WEIGHT_SHAPE
        if tuple(scales.shape) != (n, k // 32) or scales.dtype not in (
            torch.uint8,
            torch.float8_e8m0fnu,
        ):
            raise ValueError("WO-A requires E8M0 group-32 scales")
        config, tensors = prepare_and_transform_humming_tensors(
            {
                "weight": weight.contiguous().view(WO_A_GROUPS, n // WO_A_GROUPS, -1).view(torch.int32),
                "weight_scale": scales.contiguous()
                .view(torch.float8_e8m0fnu)
                .view(WO_A_GROUPS, n // WO_A_GROUPS, k // 32),
            },
            shape_n=n // WO_A_GROUPS,
            shape_k=k,
            num_experts=WO_A_GROUPS,
            weight_schema=HummingWeightSchema(
                b_dtype=weight_dtype,
                bs_dtype=dtypes.float8e8m0,
                weight_scale_group_size=32,
                weight_scale_type=WeightScaleType.GROUP,
            ),
            input_schema=input_schema,
            torch_dtype=torch.bfloat16,
            device=weight.device,
        )
        if config.a_dtype != input_schema.a_dtype:
            raise ValueError("WO-A could not retain the requested activation dtype")
        return cls(config, weight.device, max_cached_rows, interleaved_output), tensors

    def __call__(self, x, weight, weight_scale, weight_scale_2=None):
        """Project BF16 [tokens, groups, K] to contiguous [tokens, groups, N]."""
        m, groups, k = x.shape
        n = WO_A_WEIGHT_SHAPE[0] // WO_A_GROUPS
        if (groups, k) != (WO_A_GROUPS, WO_A_WEIGHT_SHAPE[1]) or x.dtype != torch.bfloat16:
            raise ValueError("WO-A requires BF16 input [tokens, 8, 4096]")
        if m == 0:
            return x.new_empty((m, groups, n))
        compiling = torch.compiler.is_compiling() or isinstance(m, torch.SymInt)
        tuning = None if compiling else self.schedules.get(m)
        offsets = self.offsets[m] if not compiling and m <= self.max_cached_rows else self.group_ids * m
        compute = _GROUPED_CONFIG
        if self.interleaved_output:
            compute = _UNIFORM_CONFIG
        elif tuning is not None:
            compute = _INTERLEAVED_CONFIGS[m]
        output = humming_forward(
            self.config,
            inputs=x.transpose(0, 1).contiguous().view(groups * m, k),
            weight=weight,
            weight_scale=weight_scale,
            weight_scale_2=weight_scale_2,
            locks=self.locks,
            expert_layout=offsets,
            compute_config=compute,
            tuning_config=tuning,
        )
        if self.interleaved_output or tuning is not None:
            return output.view(m, groups, n)
        return output.view(groups, m, n).transpose(0, 1).contiguous()
