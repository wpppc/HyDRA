# models/lora_utils.py

import torch.nn as nn
import torch

def extract_lora_shapes(model, target_modules, r):
    """Map each adapted linear layer to its rank-r A and B shapes."""
    shapes = {}
    for name, module in model.named_modules():
        if any(t in name for t in target_modules):
            if isinstance(module, nn.Linear):
                out_dim, in_dim = module.weight.shape

                A_shape = torch.Size([r, in_dim])
                B_shape = torch.Size([out_dim, r])

                shapes[f"{name}.lora"] = (A_shape, B_shape)
    return shapes
