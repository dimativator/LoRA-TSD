"""
Custom LoRA layer for the Riemannian optimizer.

The Riemannian optimizer uses a different parameter convention from PEFT:
  lora_A.weight  shape (2r, out_features)  — stores A_eff.T padded with zeros
  lora_B.weight  shape (in_features, 2r)   — stores B_eff.T padded with orthogonal basis

Effective factors (extracted by the optimizer):
  A_eff = lora_A.weight.T[:, :r]   shape (out, r)  — Stiefel factor
  B_eff = lora_B.weight.T[:r, :]   shape (r, in)   — right factor

LoRA contribution to output:
  x @ B_eff.T @ A_eff.T  =  F.linear(F.linear(x, B_eff), A_eff) * scaling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RiemannianLoRALinear(nn.Module):
    """Drop-in replacement for a frozen nn.Linear with Riemannian LoRA adapters."""

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int,
        lora_alpha: int,
        lora_dropout: float = 0.0,
    ):
        super().__init__()

        out_features, in_features = base_linear.weight.shape
        self.r = r
        self.scaling = lora_alpha / r
        self.tangent_forward = False

        # Frozen base layer
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad_(False)

        # Riemannian parameters stored as nn.Linear so .weight attribute matches
        # what the optimizer looks up via param_names.
        #
        # lora_A.weight : (2r, out_features)
        #   nn.Linear(out_features, 2r, bias=False)  → weight shape (2r, out_features)
        # lora_B.weight : (in_features, 2r)
        #   nn.Linear(2r, in_features, bias=False)   → weight shape (in_features, 2r)
        self.lora_A = nn.Linear(out_features, 2 * r, bias=False)
        self.lora_B = nn.Linear(2 * r, in_features, bias=False)

        self._init_weights()

        self.lora_dropout = nn.Dropout(lora_dropout) if lora_dropout > 0.0 else nn.Identity()

    def _init_weights(self):
        with torch.no_grad():
            out_features = self.lora_A.weight.shape[1]

            # A_eff = lora_A.weight.T[:, :r] should live in St(out, r).
            # Initialise first r rows of lora_A.weight with a random Stiefel matrix transposed.
            Q, _ = torch.linalg.qr(torch.randn(out_features, self.r,
                                                device=self.lora_A.weight.device,
                                                dtype=self.lora_A.weight.dtype))
            self.lora_A.weight.data.zero_()
            self.lora_A.weight.data[:self.r, :] = Q.T   # store A_eff.T in first r rows

            # B_eff initialized to zero (standard LoRA init — no contribution at step 0)
            self.lora_B.weight.data.zero_()

    def forward(self, x):
        base_out = self.base_linear(x)

        A_param = self.lora_A.weight   # (2r, out)  float32
        B_param = self.lora_B.weight   # (in, 2r)   float32

        A_eff = A_param.T[:, :self.r]  # (out, r)
        B_eff = B_param.T[:self.r, :]  # (r, in)

        # Compute in float32, cast result back to the input dtype
        x_f32 = self.lora_dropout(x).float()
        if self.tangent_forward:
            # Include the zero auxiliary block: its value is zero, but its
            # gradient supplies G @ V for the authors' tangent coordinates.
            lora_out = F.linear(x_f32, B_param.T)
            lora_out = F.linear(lora_out, A_param.T)
        else:
            lora_out = F.linear(x_f32, B_eff)            # (batch, r)
            lora_out = F.linear(lora_out, A_eff)          # (batch, out)

        return base_out + lora_out.to(x.dtype) * self.scaling


def apply_riemannian_lora(model, r: int, lora_alpha: int, lora_dropout: float = 0.0):
    """
    Replace every PEFT LoRA linear module in *model* with a RiemannianLoRALinear.

    Must be called after get_peft_model() so that the target modules are already
    wrapped as peft.tuners.lora.linear.Linear objects (which have .base_layer).
    """
    replacements = {}

    for name, module in model.named_modules():
        # PEFT LoRA linear layers expose a .base_layer attribute
        if not (hasattr(module, "base_layer") and
                hasattr(module, "lora_A") and
                hasattr(module, "lora_B")):
            continue

        base_linear = module.base_layer
        if not isinstance(base_linear, nn.Linear):
            continue

        device = base_linear.weight.device
        dtype  = base_linear.weight.dtype

        new_module = RiemannianLoRALinear(
            base_linear, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout
        )
        new_module = new_module.to(device=device, dtype=dtype)
        # Keep A/B params in float32 for numerical stability
        new_module.lora_A.weight.data = new_module.lora_A.weight.data.to(torch.float32)
        new_module.lora_B.weight.data = new_module.lora_B.weight.data.to(torch.float32)

        replacements[name] = new_module

    for name, new_module in replacements.items():
        if "." in name:
            parent_name, child_name = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
        else:
            parent, child_name = model, name
        setattr(parent, child_name, new_module)

    return model


def get_riemannian_param_groups(model):
    """
    Return a list of param-group dicts for the Riemannian optimizer.

    Each group contains:
      params      : [lora_A.weight, lora_B.weight]
      param_names : ['lora_A.weight', 'lora_B.weight']
    """
    param_groups = []
    for module in model.modules():
        if isinstance(module, RiemannianLoRALinear):
            module.lora_A.weight.requires_grad_(True)
            module.lora_B.weight.requires_grad_(True)
            param_groups.append({
                "params":      [module.lora_A.weight, module.lora_B.weight],
                "param_names": ["lora_A.weight", "lora_B.weight"],
            })
    return param_groups
