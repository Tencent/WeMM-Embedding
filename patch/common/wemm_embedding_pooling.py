"""Backend-local common pooling; no dependency on the HF backend."""
import torch
import torch.nn.functional as F


def pool_embedding(hidden, dimension=None, *, output_dimension=None, normalize=True,
                   normalization='bf16_full_then_fp32_mrl'):
    """Follow the checkpoint's declared normalization and MRL order."""
    output_dimension = output_dimension or hidden.shape[-1]
    if not 1 <= output_dimension <= hidden.shape[-1]:
        raise ValueError('Invalid embedding output dimension')
    if dimension is not None and not 1 <= dimension <= output_dimension:
        raise ValueError('Invalid MRL dimension')
    if normalization == 'fp32_prefix':
        prefix = hidden[..., :(dimension or output_dimension)].float()
        return F.normalize(prefix, p=2, dim=-1) if normalize else prefix
    value = hidden[..., :output_dimension].to(torch.bfloat16)
    if normalization == 'bf16_prefix':
        value = value[..., :(dimension or output_dimension)]
        return F.normalize(value, p=2, dim=-1).float() if normalize else value.float()
    if normalization != 'bf16_full_then_fp32_mrl':
        raise ValueError('Unsupported embedding pooling normalization')
    value = F.normalize(value, p=2, dim=-1).float() if normalize else value.float()
    if dimension is not None:
        value = value[..., :dimension]
        if normalize:
            value = F.normalize(value, p=2, dim=-1)
    return value
