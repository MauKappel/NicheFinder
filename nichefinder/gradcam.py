"""Grad-CAM for binary MIL bags, using one forward pass per bag."""

from typing import Any, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F


def _get_cam_target_layer(model: nn.Module) -> Optional[nn.Module]:
    encoder = getattr(model, "encoder", None)
    if encoder is None:
        return None
    # EfficientNet pools this complete feature map, after BatchNorm and SiLU.
    features = getattr(encoder, "features", None)
    if isinstance(features, nn.Module) and isinstance(getattr(encoder, "pool", None), nn.AdaptiveAvgPool2d):
        return features
    for attr in ("encoder_conv", "features", "layer4"):
        module = getattr(encoder, attr, None)
        if isinstance(module, nn.Module):
            candidates = [m for m in module.modules() if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d))]
            if candidates:
                return candidates[-1]
    candidates = [m for m in encoder.modules() if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d))]
    return candidates[-1] if candidates else None


def _first_tensor_output(output: Any) -> torch.Tensor:
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            if torch.is_tensor(item):
                return item
    if isinstance(output, dict):
        for item in output.values():
            if torch.is_tensor(item):
                return item
    raise TypeError(f"Model output does not contain a tensor logit: {type(output)}")


def compute_bag_gradcam(
    model: nn.Module,
    target_layer: nn.Module,
    bag_images: torch.Tensor,
    bag_scales: torch.Tensor,
    device: torch.device,
    bag_mask: Optional[torch.Tensor] = None,
    bag_raw_scales: Optional[torch.Tensor] = None,
    target_sign: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Return full-resolution CAMs, logit, and attention from the same pass.

    CAMs retain bag indexing, with zero maps for padding. The caller must put
    the model in eval mode. Gradients include the attention pathway; parameter
    .grad buffers are untouched. No fan masking or normalization happens here.
    """
    if model.training:
        raise ValueError("Grad-CAM requires model.eval()")
    activations = []

    def capture(_module, _inputs, output):
        activations.append(output[0] if isinstance(output, (tuple, list)) else output)

    handle = target_layer.register_forward_hook(capture)
    try:
        with torch.enable_grad():
            images = bag_images.unsqueeze(0).to(device).detach().requires_grad_(True)
            output = model(
                images=images,
                scales=bag_scales.unsqueeze(0).to(device),
                mask=bag_mask.unsqueeze(0).to(device) if bag_mask is not None else None,
                raw_scales=bag_raw_scales.unsqueeze(0).to(device) if bag_raw_scales is not None else None,
                return_att=True,
            )
            logit = _first_tensor_output(output)
            if logit.numel() != 1:
                raise ValueError("Grad-CAM expects one binary bag logit")
            if len(activations) != 1 or activations[0].dim() != 4:
                raise ValueError("Grad-CAM target must produce one (instances, channels, height, width) tensor")
            acts = activations[0]
            grads, = torch.autograd.grad(logit.reshape(()) * float(target_sign), acts)

        weights = grads.detach().float().mean(dim=(2, 3), keepdim=True)
        cams = (weights * acts.detach().float()).sum(dim=1, keepdim=True).relu()
        cams = F.interpolate(cams, size=bag_images.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        bag_size = bag_images.size(0)
        valid = torch.ones(bag_size, dtype=torch.bool, device=cams.device)
        if bag_mask is not None:
            valid = bag_mask.reshape(-1).to(device=cams.device, dtype=torch.bool)
            if valid.numel() != bag_size:
                raise ValueError("Grad-CAM mask does not match bag size")
        # AGPMIL's EfficientNet compacts valid images; ABMIL encodes padding too.
        if cams.size(0) == bag_size:
            cams = cams.masked_fill(~valid[:, None, None], 0.0)
        elif cams.size(0) == int(valid.sum().item()):
            full_cams = cams.new_zeros((bag_size, *cams.shape[-2:]))
            full_cams[valid] = cams
            cams = full_cams
        else:
            raise ValueError("Grad-CAM feature count does not match full or unpadded bag")
        attention = None
        if isinstance(output, (tuple, list)) and len(output) > 1 and torch.is_tensor(output[1]):
            attention = output[1].detach().cpu().reshape(-1)
            if attention.numel() != bag_size:
                raise ValueError("Grad-CAM attention does not match bag size")
        return cams.detach().cpu(), logit.detach().cpu().reshape(()), attention
    finally:
        handle.remove()
