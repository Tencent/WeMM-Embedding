"""Common BF16 vision projections using complete GEMMs before TP slicing."""
import types
import torch
import torch.nn.functional as F


def _gather(value, dim):
    from sglang.srt.distributed.parallel_state import get_tp_group
    return get_tp_group().all_gather(value.contiguous(), dim=dim)


def vision_projection(self, input_, skip_all_reduce=False, forward_batch=None):
    """Use one complete matmul, including one bias, on every participating rank."""
    if self.weight.dtype != torch.bfloat16:
        raise ValueError('The common vision projection requires BF16 weights')
    if self.tp_size > 1:
        if skip_all_reduce or not self.reduce_results:
            raise ValueError('Vision projection requires a complete output')
        value = _gather(input_, -1) if self.input_is_parallel else input_
        weight = _gather(self.weight, 1)
    else:
        value, weight = input_, self.weight
    output = F.linear(value, weight, None if self.skip_bias_add else self.bias)
    return output, self.bias if self.skip_bias_add else None


def vision_column_projection(self, input_):
    """Keep the full GEMM width so TP does not choose a different BF16 kernel."""
    if self.weight.dtype != torch.bfloat16:
        raise ValueError('The common vision projection requires BF16 weights')
    if self.tp_size > 1:
        weight = _gather(self.weight, 0)
        bias = _gather(self.bias, 0) if self.bias is not None else None
    else:
        weight, bias = self.weight, self.bias
    output = F.linear(input_, weight, None if self.skip_bias_add else bias)
    if self.tp_size > 1 and not self.gather_output:
        width = self.weight.shape[0]
        output = output.narrow(-1, self.tp_rank * width, width).contiguous()
    return output, self.bias if self.skip_bias_add else None


def install_vision_projections(model, config, quant_config):
    """Use the same BF16 projections for every Dense/MoE vision encoder."""
    if quant_config is not None:
        return
    from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear
    for module in model.visual.modules():
        if isinstance(module, RowParallelLinear):
            module.forward = types.MethodType(vision_projection, module)
        elif isinstance(module, ColumnParallelLinear):
            module.forward = types.MethodType(vision_column_projection, module)
