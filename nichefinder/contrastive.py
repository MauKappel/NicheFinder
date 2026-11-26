"""Contrastive, auxiliary, and domain-adversarial model helpers."""

import os

import torch

import torch.nn as nn

import torch.nn.functional as F

import numpy as np

import matplotlib.pyplot as plt

from typing import Optional, Union, Dict, Tuple, Any, Sequence

from .config import IMAGENET_MEAN, IMAGENET_STD

SYNTHETIC_DOMAIN_ADV_PAYLOAD_KEY = "_synthetic_domain_adv_payload"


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
    if attention_scores is None:
        importance = valid_mask.to(dtype=torch.float32)
        denom = importance.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return importance / denom
    if not torch.is_tensor(attention_scores):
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


def _mean_pool_leave_one_out_scores_from_features(
    instance_features: torch.Tensor,
    classifier: nn.Module,
    mask: Optional[torch.Tensor],
    target_signs: torch.Tensor,
    residual_weight: float = 0.1,
) -> torch.Tensor:
    if instance_features.dim() != 3:
        raise ValueError("Mean-pool instance features must have shape (batch, bag, feature)")

    batch_size, bag_size, _ = instance_features.shape
    if mask is None:
        valid_mask = torch.ones(
            (batch_size, bag_size),
            device=instance_features.device,
            dtype=torch.bool,
        )
    else:
        valid_mask = mask
        if valid_mask.dim() == 3 and valid_mask.size(-1) == 1:
            valid_mask = valid_mask.squeeze(-1)
        if valid_mask.dim() != 2 or tuple(valid_mask.shape) != (batch_size, bag_size):
            raise ValueError("Mean-pool mask does not match the instance feature shape")
        valid_mask = valid_mask.to(device=instance_features.device, dtype=torch.bool)

    target_signs = torch.as_tensor(
        target_signs,
        device=instance_features.device,
        dtype=torch.float32,
    ).reshape(-1)
    if target_signs.numel() != batch_size:
        raise ValueError("Mean-pool target signs must contain one value per bag")

    scores = torch.zeros(
        (batch_size, bag_size),
        device=instance_features.device,
        dtype=torch.float32,
    )
    dropout_modules = [
        module for module in classifier.modules()
        if isinstance(module, nn.Dropout)
    ]
    dropout_states = [module.training for module in dropout_modules]
    for module in dropout_modules:
        module.eval()

    try:
        with torch.no_grad():
            detached_features = instance_features.detach()
            for bag_idx in range(batch_size):
                valid_indices = torch.nonzero(valid_mask[bag_idx], as_tuple=False).view(-1)
                if valid_indices.numel() == 0:
                    continue
                valid_features = detached_features[bag_idx].index_select(0, valid_indices)
                feature_sum = valid_features.sum(dim=0)
                valid_count = valid_indices.numel()

                def bag_logit(bag_embedding: torch.Tensor) -> torch.Tensor:
                    classifier_logit = classifier(bag_embedding.unsqueeze(0)).reshape(-1)[0]
                    return classifier_logit.float() + residual_weight * bag_embedding[0].float()

                full_logit = bag_logit(feature_sum / valid_count)
                for position, instance_index in enumerate(valid_indices):
                    if valid_count == 1:
                        loo_embedding = torch.zeros_like(feature_sum)
                    else:
                        loo_embedding = (feature_sum - valid_features[position]) / (valid_count - 1)
                    scores[bag_idx, instance_index] = target_signs[bag_idx] * (
                        full_logit - bag_logit(loo_embedding)
                    )
    finally:
        for module, was_training in zip(dropout_modules, dropout_states):
            module.train(was_training)

    return scores.detach()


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
    if similarity_key not in {"attention", "att", "mil_attention", "leave_one_out", "loo"}:
        raise ValueError("contrastive similarity_source must be attention or leave_one_out")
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
    return nn.Sequential(
        nn.Linear(input_dim, input_dim // 2),
        nn.LayerNorm(input_dim // 2),
        nn.GELU(),
        nn.Linear(input_dim // 2, 1),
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


def _append_synthetic_domain_adversarial_loss(
    losses: Dict[str, torch.Tensor],
    primary_key: str,
    instance_features: torch.Tensor,
    class_targets: torch.Tensor,
    synthetic_targets: Optional[torch.Tensor],
    domain_head: Optional[nn.Module],
    weight: float,
    mask: Optional[torch.Tensor] = None,
) -> None:
    if weight <= 0.0 or synthetic_targets is None or domain_head is None:
        return
    if instance_features.dim() != 3:
        return

    batch_size, bag_size, _ = instance_features.shape
    class_labels = class_targets.to(device=instance_features.device).view(-1)
    source_labels = synthetic_targets.to(device=instance_features.device).view(-1)
    effective_batch = min(batch_size, class_labels.numel(), source_labels.numel())
    if effective_batch == 0:
        return
    class_labels = class_labels[:effective_batch].round().long()
    source_labels = source_labels[:effective_batch].float()
    features = instance_features[:effective_batch]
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
        if valid_mask.dim() != 2 or valid_mask.shape[1] != bag_size:
            return
        valid_mask = valid_mask > 0.5

    class_losses = []
    class_real_recalls = []
    class_synthetic_recalls = []
    class_predicted_synthetic_rates = []
    for class_label in class_labels.unique():
        class_bag_mask = class_labels == class_label
        real_bag_mask = class_bag_mask & (source_labels < 0.5)
        synthetic_bag_mask = class_bag_mask & (source_labels >= 0.5)
        if not real_bag_mask.any().item() or not synthetic_bag_mask.any().item():
            continue

        class_valid_mask = valid_mask[class_bag_mask]
        class_features = features[class_bag_mask][class_valid_mask]
        class_sources = source_labels[class_bag_mask].view(-1, 1).expand(-1, bag_size)[class_valid_mask]
        if not (class_sources < 0.5).any().item() or not (class_sources >= 0.5).any().item():
            continue
        logits = domain_head(_grad_reverse(class_features, 1.0)).squeeze(-1)
        source_losses = []
        source_recalls = []
        source_predicted_synthetic_rates = []
        for is_synthetic in (False, True):
            source_mask = (class_sources >= 0.5) if is_synthetic else (class_sources < 0.5)
            targets = class_sources[source_mask]
            source_logits = logits[source_mask].float()
            source_targets = targets.float()
            source_losses.append(F.binary_cross_entropy_with_logits(source_logits, source_targets))
            predicted_synthetic = source_logits >= 0.0
            source_recalls.append((predicted_synthetic == is_synthetic).float().mean())
            source_predicted_synthetic_rates.append(predicted_synthetic.float().mean())
        class_losses.append(torch.stack(source_losses).mean())
        class_real_recalls.append(source_recalls[0])
        class_synthetic_recalls.append(source_recalls[1])
        class_predicted_synthetic_rates.append(torch.stack(source_predicted_synthetic_rates).mean())

    if not class_losses:
        return
    domain_loss = torch.stack(class_losses).mean()
    weighted_domain_loss = domain_loss * float(weight)
    losses["synthetic_domain_adv_loss"] = weighted_domain_loss
    losses["synthetic_domain_adv_raw_loss"] = domain_loss.detach()
    losses["synthetic_domain_adv_real_recall"] = torch.stack(class_real_recalls).mean().detach()
    losses["synthetic_domain_adv_synthetic_recall"] = torch.stack(class_synthetic_recalls).mean().detach()
    losses["synthetic_domain_adv_predicted_synthetic_rate"] = (
        torch.stack(class_predicted_synthetic_rates).mean().detach()
    )
    losses["synthetic_domain_adv_accuracy"] = (
        losses["synthetic_domain_adv_real_recall"] + losses["synthetic_domain_adv_synthetic_recall"]
    ) / 2.0
    losses[primary_key] = losses[primary_key] + weighted_domain_loss


def _append_synthetic_domain_adversarial_loss_from_batches(
    losses: Dict[str, torch.Tensor],
    primary_key: str,
    payloads: Sequence[Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[nn.Module],
        float,
    ]],
) -> None:
    if not payloads:
        return

    domain_head = payloads[0][4]
    weight = payloads[0][5]
    if domain_head is None or weight <= 0.0:
        return
    if any(payload[4] is not domain_head or payload[5] != weight for payload in payloads):
        raise ValueError("Synthetic domain-adversarial payloads must use the same head and weight")

    image_features = []
    image_classes = []
    image_sources = []
    for features, classes, sources, mask, _, _ in payloads:
        if sources is None:
            continue
        if features.dim() != 3:
            raise ValueError("Synthetic domain-adversarial features must have shape [batch, images, features]")

        batch_size, bag_size, _ = features.shape
        class_labels = classes.to(device=features.device).view(-1)
        source_labels = sources.to(device=features.device).view(-1)
        effective_batch = min(batch_size, class_labels.numel(), source_labels.numel())
        if effective_batch == 0:
            continue
        features = features[:effective_batch]
        class_labels = class_labels[:effective_batch]
        source_labels = source_labels[:effective_batch]

        if mask is None:
            valid_mask = torch.ones(
                effective_batch,
                bag_size,
                device=features.device,
                dtype=torch.bool,
            )
        else:
            valid_mask = mask[:effective_batch].to(device=features.device)
            if valid_mask.dim() == 3 and valid_mask.size(-1) == 1:
                valid_mask = valid_mask.squeeze(-1)
            if valid_mask.dim() != 2 or valid_mask.shape != (effective_batch, bag_size):
                raise ValueError("Synthetic domain-adversarial mask must match the batch and image dimensions")
            valid_mask = valid_mask > 0.5

        if not valid_mask.any().item():
            continue
        image_features.append(features[valid_mask])
        image_classes.append(
            class_labels.view(-1, 1).expand(-1, bag_size)[valid_mask]
        )
        image_sources.append(
            source_labels.view(-1, 1).expand(-1, bag_size)[valid_mask]
        )

    if not image_features:
        return
    features = torch.cat(image_features, dim=0).unsqueeze(1)
    class_labels = torch.cat(image_classes, dim=0)
    source_labels = torch.cat(image_sources, dim=0)
    _append_synthetic_domain_adversarial_loss(
        losses,
        primary_key,
        features,
        class_labels,
        source_labels,
        domain_head,
        weight,
    )
