"""Contrastive, auxiliary, and domain-adversarial model helpers."""

import os

import torch

import torch.nn as nn

import torch.nn.functional as F

import numpy as np

import matplotlib.pyplot as plt

from typing import Optional, Union, Dict, Tuple, Any

from .config import IMAGENET_MEAN, IMAGENET_STD


def unpack_encoder_output(output) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Standardize encoder outputs into embeddings plus auxiliary tensors."""
    if isinstance(output, dict):
        if "embeds" not in output:
            raise ValueError("Encoder dict output must contain an 'embeds' tensor")
        embeds = output["embeds"]
        aux = {k: v for k, v in output.items() if k != "embeds"}
        return embeds, aux
    if isinstance(output, tuple):
        if not output:
            raise ValueError("Encoder tuple output is empty")
        embeds = output[0]
        extra_keys = ("distances", "pixel_distances", "coords", "heatmaps")
        aux: Dict[str, torch.Tensor] = {}
        for key, value in zip(extra_keys, output[1:]):
            aux[key] = value
        return embeds, aux
    return output, {}


def append_aux_features(
    embeddings: torch.Tensor,
    aux: Dict[str, torch.Tensor],
    feature_keys: Tuple[str, ...] = ("distances",),
) -> torch.Tensor:
    """Concatenate auxiliary instance-wise features onto embeddings."""
    features = embeddings
    for key in feature_keys:
        value = aux.get(key)
        if value is None:
            continue
        if value.dim() < features.dim():
            expand_dims = features.dim() - value.dim()
            for _ in range(expand_dims):
                value = value.unsqueeze(-1)
        if value.shape[:features.dim() - 1] != features.shape[:features.dim() - 1]:
            raise ValueError(f"Auxiliary feature '{key}' has incompatible shape {value.shape} for embeddings {features.shape}")
        features = torch.cat([features, value], dim=-1)
    return features


def _contrastive_visual_luminance(images: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if images is None or not torch.is_tensor(images) or images.dim() != 5:
        return None
    with torch.no_grad():
        x = images.detach().float()
        if x.size(2) >= 3:
            mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 1, 3, 1, 1)
            std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 1, 3, 1, 1)
            x = (x[:, :, :3] * std + mean).clamp(0.0, 1.0)
            gray = 0.299 * x[:, :, 0] + 0.587 * x[:, :, 1] + 0.114 * x[:, :, 2]
        else:
            gray = x[:, :, 0]
            gray_min = gray.amin(dim=(-2, -1), keepdim=True)
            gray_max = gray.amax(dim=(-2, -1), keepdim=True)
            gray = (gray - gray_min) / (gray_max - gray_min).clamp_min(1e-6)
        return gray


def _contrastive_rgb_images(images: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if images is None or not torch.is_tensor(images) or images.dim() != 5:
        return None
    with torch.no_grad():
        x = images.detach().float()
        if x.size(2) >= 3:
            mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 1, 3, 1, 1)
            std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 1, 3, 1, 1)
            x = (x[:, :, :3] * std + mean).clamp(0.0, 1.0)
        else:
            x = x[:, :, :1]
            x_min = x.amin(dim=(-2, -1), keepdim=True)
            x_max = x.amax(dim=(-2, -1), keepdim=True)
            x = (x - x_min) / (x_max - x_min).clamp_min(1e-6)
            x = x.repeat(1, 1, 3, 1, 1)
        return x.permute(0, 1, 3, 4, 2).contiguous()


def _save_contrastive_pair_figure(records: list[Dict[str, Any]], path: str, epoch: int) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not records:
        fig, ax = plt.subplots(1, 1, figsize=(6, 2))
        ax.text(0.5, 0.5, f"Epoch {epoch}: no valid contrastive pairs", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)
        return
    num_rows = min(len(records), 8)
    fig, axes = plt.subplots(num_rows, 3, figsize=(9, max(2.5, num_rows * 2.2)))
    if num_rows == 1:
        axes = np.expand_dims(axes, axis=0)
    col_titles = ("Anchor", "Positive same exam", "Negative same patient")
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=10)
    for row, record in enumerate(records[:num_rows]):
        for col, key in enumerate(("anchor", "positive", "negative")):
            axes[row, col].imshow(np.flipud(record[key]))
            axes[row, col].axis("off")
        axes[row, 0].set_ylabel(
            f"epoch {epoch}\npos {record.get('pos_score', float('nan')):.3f}\nneg {record.get('neg_score', float('nan')):.3f}",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _contrastive_attention_importance(
    attention_scores: Optional[torch.Tensor],
    valid_mask: torch.Tensor,
    attention_is_normalized: bool = False,
) -> Optional[torch.Tensor]:
    if attention_scores is None or not torch.is_tensor(attention_scores):
        return None
    scores = attention_scores
    if scores.dim() == 3 and scores.size(-1) == 1:
        scores = scores.squeeze(-1)
    if scores.dim() != 2 or scores.shape != valid_mask.shape:
        return None
    scores = scores.detach().to(device=valid_mask.device, dtype=torch.float32)
    has_valid = valid_mask.any(dim=1, keepdim=True)
    if attention_is_normalized:
        importance = scores.clamp_min(0.0).masked_fill(~valid_mask, 0.0)
        denom = importance.sum(dim=1, keepdim=True).clamp_min(1e-6)
        importance = importance / denom
    else:
        scores = scores.masked_fill(~valid_mask, torch.finfo(scores.dtype).min)
        importance = torch.softmax(scores, dim=1)
    return torch.where(has_valid, importance, torch.zeros_like(importance))


def _same_patient_contrastive_loss(
    instance_features: torch.Tensor,
    images: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
    attention_scores: Optional[torch.Tensor],
    attention_is_normalized: bool,
    contrastive_patient: Optional[torch.Tensor],
    contrastive_exam: Optional[torch.Tensor],
    topk: int = 4,
    similarity_source: str = "attention",
    temperature: float = 0.1,
    pair_collector: Optional[list[Dict[str, Any]]] = None,
    max_pairs: int = 8,
) -> Optional[torch.Tensor]:
    if contrastive_patient is None or contrastive_exam is None:
        return None
    if instance_features.dim() != 3 or instance_features.size(0) < 1:
        return None

    features = F.normalize(instance_features.float(), dim=-1)
    batch_size, bag_size, _ = features.shape
    if mask is None:
        valid_mask = torch.ones((batch_size, bag_size), device=features.device, dtype=torch.bool)
    else:
        valid_mask = mask
        if valid_mask.dim() == 3 and valid_mask.size(-1) == 1:
            valid_mask = valid_mask.squeeze(-1)
        valid_mask = valid_mask.to(device=features.device, dtype=torch.bool)

    patients = contrastive_patient.to(device=features.device).view(-1)
    exams = contrastive_exam.to(device=features.device).view(-1)
    if patients.numel() != batch_size or exams.numel() != batch_size:
        return None

    k = max(1, int(topk))
    similarity_key = str(similarity_source or "attention").lower()
    if similarity_key not in {"attention", "att", "mil_attention"}:
        raise ValueError("contrastive similarity_source must be attention")
    importance = _contrastive_attention_importance(attention_scores, valid_mask, attention_is_normalized)
    if importance is None:
        return None
    viz_images = _contrastive_rgb_images(images) if pair_collector is not None else None
    terms = []
    temp = max(float(temperature), 1e-6)

    for i in range(batch_size):
        valid_i = torch.nonzero(valid_mask[i], as_tuple=False).view(-1)
        if valid_i.numel() < 2:
            continue

        anchor_local = torch.topk(
            importance[i, valid_i],
            k=min(k, valid_i.numel() - 1),
            largest=True,
        ).indices
        anchor_indices = valid_i.index_select(0, anchor_local)

        for anchor_idx in anchor_indices:
            positive_candidates = valid_i[valid_i != anchor_idx]
            if positive_candidates.numel() == 0:
                continue
            positive_top = torch.topk(
                importance[i, positive_candidates],
                k=min(k, positive_candidates.numel()),
                largest=True,
            ).indices
            positive_indices = positive_candidates.index_select(0, positive_top)

            anchor = features[i, anchor_idx]
            positive_logits = torch.matmul(features[i, positive_indices], anchor.unsqueeze(-1)).squeeze(-1)
            pos_score = float(importance[i, positive_indices[0]].detach().item())

            negative_logits = []
            best_negative = None
            for j in range(batch_size):
                if i == j or patients[i] != patients[j] or exams[i] == exams[j]:
                    continue
                valid_j = torch.nonzero(valid_mask[j], as_tuple=False).view(-1)
                if valid_j.numel() == 0:
                    continue

                neg_scores = importance[j, valid_j]
                neg_top = torch.topk(
                    neg_scores,
                    k=min(k, neg_scores.numel()),
                    largest=True,
                ).indices
                neg_indices = valid_j.index_select(0, neg_top)
                neg_feature_sim = torch.matmul(features[j, neg_indices], anchor.unsqueeze(-1)).squeeze(-1)
                negative_logits.append(neg_feature_sim)
                top_neg_idx = int(neg_indices[0].item())
                top_neg_score = float(importance[j, top_neg_idx].detach().item())
                if best_negative is None or top_neg_score > best_negative["score"]:
                    best_negative = {"batch": j, "index": top_neg_idx, "score": top_neg_score}

            if not negative_logits:
                continue

            if (
                pair_collector is not None
                and viz_images is not None
                and best_negative is not None
                and len(pair_collector) < int(max_pairs)
            ):
                anchor_i = int(anchor_idx.item())
                positive_i = int(positive_indices[0].item())
                negative_b = int(best_negative["batch"])
                negative_i = int(best_negative["index"])
                pair_collector.append(
                    {
                        "anchor": viz_images[i, anchor_i].detach().cpu().numpy(),
                        "positive": viz_images[i, positive_i].detach().cpu().numpy(),
                        "negative": viz_images[negative_b, negative_i].detach().cpu().numpy(),
                        "pos_score": float(pos_score),
                        "neg_score": float(best_negative["score"]),
                    }
                )

            logits = torch.cat([positive_logits, torch.cat(negative_logits)], dim=0) / temp
            pos_count = positive_logits.numel()
            log_probs = logits - torch.logsumexp(logits, dim=0)
            terms.append(-torch.logsumexp(log_probs[:pos_count], dim=0))

    if not terms:
        return None
    return torch.stack(terms).mean()


def _append_contrastive_loss(
    losses: Dict[str, torch.Tensor],
    primary_key: str,
    instance_features: torch.Tensor,
    images: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
    attention_scores: Optional[torch.Tensor],
    attention_is_normalized: bool,
    contrastive_patient: Optional[torch.Tensor],
    contrastive_exam: Optional[torch.Tensor],
    weight: float,
    topk: int,
    similarity_source: str,
    temperature: float,
    pair_collector: Optional[list[Dict[str, Any]]] = None,
    max_pairs: int = 8,
) -> None:
    if weight <= 0.0:
        return
    contrastive_loss = _same_patient_contrastive_loss(
        instance_features,
        images,
        mask,
        attention_scores,
        attention_is_normalized,
        contrastive_patient,
        contrastive_exam,
        topk=topk,
        similarity_source=similarity_source,
        temperature=temperature,
        pair_collector=pair_collector,
        max_pairs=max_pairs,
    )
    if contrastive_loss is None:
        return
    weighted_loss = contrastive_loss * float(weight)
    losses["contrastive_loss"] = weighted_loss
    losses[primary_key] = losses[primary_key] + weighted_loss


def _is_batch_dict(value: Any) -> bool:
    return hasattr(value, "get") and hasattr(value, "keys") and "images" in value.keys()


def _fill_from_batch(batch: Any, kwargs: Dict[str, Any], *keys: str) -> Dict[str, Any]:
    for key in keys:
        if key not in kwargs:
            kwargs[key] = batch.get(key)
    return kwargs


def _masked_depth_loss(
    depth_pred: torch.Tensor,
    depth: Optional[torch.Tensor],
    depth_mask: Optional[torch.Tensor],
    loss_fn: nn.Module,
) -> Optional[torch.Tensor]:
    if depth is None:
        return None
    pred = depth_pred.view(-1)
    target = depth.view(-1).to(dtype=pred.dtype, device=pred.device)
    valid_mask = torch.isfinite(target)
    if depth_mask is not None:
        valid_mask = valid_mask & (depth_mask.view(-1).to(device=pred.device) > 0.5)
    if not valid_mask.any().item():
        return None
    return loss_fn(pred[valid_mask], target[valid_mask])


def _scale_regularization(
    aux: Dict[str, torch.Tensor],
    target: float = 1.0,
    eps: float = 1e-6,
) -> Optional[torch.Tensor]:
    """Penalty that keeps learned scale maps near a reference value.

    Uses a log-space L2 penalty to symmetrically discourage very small or large
    scale predictions without requiring ground-truth scales. Returns ``None``
    when no scale tensors are available.
    """
    penalties = []

    scale_tensor = aux.get("distance_scale")
    if scale_tensor is not None and scale_tensor.numel() > 0:
        safe_scale = scale_tensor.clamp_min(eps)
        penalties.append(torch.mean(torch.log(safe_scale / target) ** 2))

    scale_map = aux.get("distance_scale_map")
    if scale_map is not None and scale_map.numel() > 0:
        safe_map = scale_map.clamp_min(eps)
        penalties.append(torch.mean(torch.log(safe_map / target) ** 2))

    if not penalties:
        return None
    return torch.stack(penalties).mean()


def _build_contrastive_projector(input_dim: int, dropout: float = 0.0) -> nn.Module:
    hidden_dim = max(int(input_dim) * 2, 64)
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
        nn.Linear(hidden_dim, input_dim),
    )


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def _grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return GradientReversal.apply(x, lambd)


def _build_domain_head(input_dim: int, dropout: float = 0.0) -> nn.Module:
    hidden_dim = max(input_dim // 2, 64)
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
        nn.Linear(hidden_dim, 1),
    )


def _append_domain_adversarial_loss(
    losses: Dict[str, torch.Tensor],
    primary_key: str,
    bag_features: torch.Tensor,
    domain: Optional[torch.Tensor],
    domain_head: Optional[nn.Module],
    weight: float,
) -> None:
    if weight <= 0.0 or domain is None or domain_head is None:
        return
    domain_target = domain.to(device=bag_features.device, dtype=bag_features.dtype).view(-1)
    if domain_target.numel() != bag_features.size(0):
        domain_target = domain_target[: bag_features.size(0)]
    if domain_target.numel() == 0:
        return
    domain_logits = domain_head(_grad_reverse(bag_features, 1.0)).squeeze(-1)
    domain_logits = domain_logits[: domain_target.numel()]
    domain_loss = F.binary_cross_entropy_with_logits(domain_logits.float(), domain_target.float())
    weighted_domain_loss = domain_loss * float(weight)
    losses["domain_adv_loss"] = weighted_domain_loss
    losses[primary_key] = losses[primary_key] + weighted_domain_loss


def _append_instance_domain_adversarial_loss(
    losses: Dict[str, torch.Tensor],
    primary_key: str,
    instance_features: torch.Tensor,
    domain: Optional[torch.Tensor],
    domain_head: Optional[nn.Module],
    weight: float,
    mask: Optional[torch.Tensor] = None,
) -> None:
    if weight <= 0.0 or domain is None or domain_head is None:
        return
    if instance_features.dim() != 3:
        return
    batch_size, bag_size, _ = instance_features.shape
    domain_target = domain.to(device=instance_features.device, dtype=instance_features.dtype).view(-1)
    effective_batch = min(batch_size, domain_target.numel())
    if effective_batch == 0:
        return

    features = instance_features[:effective_batch]
    instance_targets = domain_target[:effective_batch].view(effective_batch, 1).expand(effective_batch, bag_size)
    if mask is None:
        valid_mask = torch.ones(
            effective_batch,
            bag_size,
            device=instance_features.device,
            dtype=torch.bool,
        )
    else:
        valid_mask = mask[:effective_batch].to(device=instance_features.device)
        if valid_mask.dim() == 3 and valid_mask.size(-1) == 1:
            valid_mask = valid_mask.squeeze(-1)
        valid_mask = valid_mask > 0.5
    if not valid_mask.any().item():
        return

    flat_features = features[valid_mask]
    flat_targets = instance_targets[valid_mask]
    domain_logits = domain_head(_grad_reverse(flat_features, 1.0)).squeeze(-1)
    domain_loss = F.binary_cross_entropy_with_logits(domain_logits.float(), flat_targets.float())
    weighted_domain_loss = domain_loss * float(weight)
    losses["instance_domain_adv_loss"] = weighted_domain_loss
    losses[primary_key] = losses[primary_key] + weighted_domain_loss
