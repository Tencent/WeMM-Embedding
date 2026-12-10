"""Common BF16 visual row projections using one complete GEMM per rank."""
import types
import torch
import torch.nn.functional as F


def vision_projection(self, input_):
    """Apply the full projection before BF16 rounding and add its bias once."""
    if self.weight.dtype != torch.bfloat16:
        raise ValueError('The common vision projection requires BF16 weights')
    if self.tp_size > 1:
        if not self.reduce_results:
            raise ValueError('Vision projection requires a complete output')
        from vllm.distributed import get_tp_group
        group = get_tp_group()
        value = group.all_gather(input_.contiguous(), dim=-1) if self.input_is_parallel else input_
        weight = group.all_gather(self.weight.contiguous(), dim=1)
    else:
        value, weight = input_, self.weight
    output = F.linear(value, weight, None if self.skip_bias_add else self.bias)
    if not self.return_bias:
        return output
    return output, self.bias if self.skip_bias_add else None


def install_vision_projections(model, vllm_config):
    """Use the same row projection for every BF16 Dense/MoE vision encoder."""
    config = vllm_config.model_config.hf_config
    if vllm_config.quant_config is not None:
        return
    from vllm.model_executor.layers.linear import RowParallelLinear
    for module in model.visual.modules():
        if type(module) is RowParallelLinear and module.reduce_results:
            module.forward = types.MethodType(vision_projection, module)
