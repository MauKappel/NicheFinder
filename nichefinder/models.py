"""Multiple-instance learning model implementations."""

import albumentations as A
import math

import torch

import torch.nn as nn

import torch.nn.functional as F

from typing import Optional, Union, Dict, Tuple, Any

from torchmil.models import ABMIL, MILModel, TransformerABMIL, SmABMIL, IIBMIL, SETMIL, CLAM_SB

from .losses import FlexibleInstanceCrossEntropyLoss, HardSampleWeightedBCEWithLogitsLoss, _weighted_hard_bce_with_logits

from .contrastive import SYNTHETIC_DOMAIN_ADV_PAYLOAD_KEY, _append_contrastive_loss, _append_domain_adversarial_loss, _append_instance_domain_adversarial_loss, _build_domain_head, _fill_from_batch, _is_batch_dict, _masked_depth_loss, _mean_pool_leave_one_out_scores_from_features, _scale_regularization, append_aux_features, unpack_encoder_output

from .encoders import EfficientNetInstanceEncoder, _build_instance_encoder


class ImageABMILModel(MILModel):
    def __init__(
        self,
        dropout=0.1,
        embed_dim=32,
        encoder_type="efficientnet",
        encoder_kwargs=None,
        depth_loss_weight=0.1,
        label_smoothing: float = 0.00,
        hard_sample_gamma: float = 2.0,
        hard_sample_min_weight: float = 0.0,
        scale_reg_weight: float = 0.00,
        att_dim: int = 128,
        att_act: str = "tanh",
        gated: bool = True,
        contrastive_loss_weight: float = 0.0,
        contrastive_topk: int = 4,
        contrastive_similarity: str = "attention",
        contrastive_temperature: float = 0.1,
        domain_adversarial_weight: float = 0.0,
        instance_domain_adversarial_weight: float = 0.0,
        synthetic_domain_adversarial_weight: float = 0.0,
    ):
        super().__init__()
        self.encoder = _build_instance_encoder(
            encoder_type=encoder_type,
            embed_dim=embed_dim,
            dropout=dropout,
            encoder_kwargs=encoder_kwargs,
        )
        base_embed_dim = self.encoder.out_channels
        self.distance_dim = getattr(self.encoder, "distance_dim", 0)
        self.instance_feature_dim = base_embed_dim + self.distance_dim
        self._base_embed_dim = base_embed_dim
        self._abmil_input_dim = self.instance_feature_dim if self.distance_dim > 0 else base_embed_dim
        self.label_smoothing = float(label_smoothing)
        self.hard_sample_gamma = float(hard_sample_gamma)
        self.hard_sample_min_weight = float(hard_sample_min_weight)
        self.scale_reg_weight = float(scale_reg_weight)
        self.contrastive_loss_weight = float(contrastive_loss_weight)
        self.contrastive_topk = int(max(1, contrastive_topk))
        self.contrastive_similarity = str(contrastive_similarity).lower()
        self.contrastive_temperature = float(contrastive_temperature)
        self.domain_adversarial_weight = float(domain_adversarial_weight)
        self.instance_domain_adversarial_weight = float(instance_domain_adversarial_weight)
        self.synthetic_domain_adversarial_weight = float(synthetic_domain_adversarial_weight)
        self.contrastive_pair_buffer: list[Dict[str, Any]] = []
        self.contrastive_pair_max = 8
        self.contrastive_pair_figure_path: Optional[str] = None
        self.contrastive_projector = nn.Identity()
        self.abmil = ABMIL(
            in_shape=(self._abmil_input_dim,),
            att_dim=att_dim,
            att_act=att_act,
            feat_ext=nn.Identity(),
            gated=gated,
            criterion=HardSampleWeightedBCEWithLogitsLoss(
                gamma=hard_sample_gamma,
                min_weight=hard_sample_min_weight,
            ),
        )
        hidden_dim = max(self.instance_feature_dim // 2, 32)
        self.depth_head = nn.Sequential(
            nn.Linear(self.instance_feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.timepoint_head = nn.Sequential(
            nn.Linear(self.instance_feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.depth_loss_fn = nn.MSELoss()
        self.depth_loss_weight = float(depth_loss_weight)
        self.domain_head = (
            _build_domain_head(self.instance_feature_dim, dropout)
            if self.domain_adversarial_weight > 0.0
            else None
        )
        self.instance_domain_head = (
            _build_domain_head(self.instance_feature_dim, dropout)
            if self.instance_domain_adversarial_weight > 0.0
            else None
        )
        self.synthetic_domain_head = (
            _build_domain_head(self.instance_feature_dim, dropout)
            if self.synthetic_domain_adversarial_weight > 0.0
            else None
        )

    @staticmethod
    def _aggregate_bag(embeds: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        if mask is None:
            return embeds.mean(dim=1)
        weights = mask.float()
        if weights.dim() == 2:
            weights = weights.unsqueeze(-1)
        elif weights.dim() == 3 and weights.size(-1) != 1:
            weights = weights.unsqueeze(-1)
        weights = weights.clamp_min(0.0)
        denom = weights.sum(dim=1).clamp_min(1e-6)
        return (embeds * weights).sum(dim=1) / denom

    @staticmethod
    def _extract_attention_tensor(abmil_outputs, bag_size: int):
        if isinstance(abmil_outputs, tuple):
            tensors = [item for item in abmil_outputs if torch.is_tensor(item)]
        elif torch.is_tensor(abmil_outputs):
            tensors = [abmil_outputs]
        else:
            tensors = []
        for tensor in reversed(tensors):
            if tensor.dim() >= 2 and tensor.size(1) == bag_size:
                return tensor
            if tensor.dim() >= 3 and tensor.size(-1) == 1 and tensor.size(1) == bag_size:
                return tensor
        return None

    @staticmethod
    def _attention_pool(embeds: torch.Tensor, att_weights: Optional[torch.Tensor], mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if att_weights is None:
            return ImageABMILModel._aggregate_bag(embeds, mask)
        logits = att_weights
        if logits.dim() == 3 and logits.size(-1) == 1:
            logits = logits.squeeze(-1)
        if mask is not None:
            mask_bool = mask
            if mask_bool.dim() == 3 and mask_bool.size(-1) == 1:
                mask_bool = mask_bool.squeeze(-1)
            mask_bool = mask_bool.to(device=logits.device) > 0.5
            logits = logits.masked_fill(~mask_bool, torch.finfo(logits.dtype).min)
            valid = mask_bool.any(dim=1, keepdim=True)
        else:
            valid = torch.ones((logits.size(0), 1), device=logits.device, dtype=torch.bool)
        weights = torch.softmax(logits, dim=1)
        weights = torch.where(valid, weights, torch.zeros_like(weights))
        return torch.bmm(weights.unsqueeze(1), embeds).squeeze(1)

    @staticmethod
    def _trim_attention_output(abmil_outputs, att_tensor: Optional[torch.Tensor], include_att: bool):
        if include_att or not isinstance(abmil_outputs, tuple):
            return abmil_outputs
        if att_tensor is None:
            return abmil_outputs
        trimmed = tuple(item for item in abmil_outputs if item is not att_tensor)
        if len(trimmed) == 1:
            return trimmed[0]
        return trimmed

    def instance_attention_weights(
        self, embeddings: torch.Tensor, aux: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Optional[torch.Tensor]:
        """Return normalized attention for a complete bag of valid embeddings."""
        features = append_aux_features(embeddings, aux or {})
        outputs = self.abmil(features, return_att=True)
        logits = self._extract_attention_tensor(outputs, features.size(1))
        if logits is None:
            return None
        if logits.dim() == 3 and logits.size(-1) == 1:
            logits = logits.squeeze(-1)
        return torch.softmax(logits.float(), dim=1)

    def _merge_bag_features(
        self,
        bag_embed: torch.Tensor,
        aux: Dict[str, torch.Tensor],
        att_tensor: Optional[torch.Tensor],
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Default merger: return pooled bag embedding (already includes distances)."""
        return bag_embed

    def forward(self, images, scales, mask=None, return_att=False, return_depth=False, **kwargs):
        encoder_out = self.encoder(images, scales)
        embeds, aux = unpack_encoder_output(encoder_out)
        instance_features = append_aux_features(embeds, aux)
        att_outputs = self.abmil(instance_features, mask=mask, return_att=True)
        att_tensor = self._extract_attention_tensor(att_outputs, instance_features.size(1))
        bag_embed = self._attention_pool(instance_features, att_tensor, mask)
        bag_features = self._merge_bag_features(bag_embed, aux, att_tensor, mask)
        depth_pred = self.depth_head(bag_features).squeeze(-1)
        abmil_return = self._trim_attention_output(att_outputs, att_tensor, return_att)
        if return_depth:
            return abmil_return, depth_pred
        return abmil_return

    def compute_loss(
        self,
        Y,
        images=None,
        scales=None,
        mask=None,
        depth=None,
        depth_mask=None,
        contrastive_patient=None,
        contrastive_exam=None,
        domain=None,
        sample_weight=None,
        is_synthetic: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if _is_batch_dict(Y):
            batch = Y
            kwargs = _fill_from_batch(
                batch,
                kwargs,
                "raw_scales",
            )
            Y = batch["Y"]
            images = batch["images"]
            scales = batch["scales"]
            mask = batch.get("mask")
            depth = batch.get("depth")
            depth_mask = batch.get("depth_mask")
            contrastive_patient = batch.get("contrastive_patient")
            contrastive_exam = batch.get("contrastive_exam")
            domain = batch.get("domain")
            sample_weight = batch.get("sample_weight")
            is_synthetic = batch.get("is_synthetic", is_synthetic)
        if images is None or scales is None:
            raise ValueError(f"{self.__class__.__name__}.compute_loss requires images and scales")
        encoder_out = self.encoder(images, scales)
        embeds, aux = unpack_encoder_output(encoder_out)
        instance_features = append_aux_features(embeds, aux)
        Y_for_core = Y
        if isinstance(self.abmil, CLAM_SB):
            Y_for_core = Y.view(-1).round().long()
        Y_pred, losses = self.abmil.compute_loss(Y_for_core, instance_features, mask=mask)
        if not isinstance(losses, dict):
            losses = {"loss": losses}
        else:
            losses = dict(losses)
        if "loss" not in losses:
            primary_key = None
            first_tensor_key = None
            for key, value in losses.items():
                if torch.is_tensor(value):
                    if first_tensor_key is None:
                        first_tensor_key = key
                    if value.requires_grad:
                        primary_key = key
                        break
            primary_key = primary_key or first_tensor_key
            if primary_key is None:
                key, value = next(iter(losses.items()))
                losses["loss"] = torch.as_tensor(value, device=instance_features.device)
                del losses[key]
            elif primary_key == "total_loss":
                losses["loss"] = losses.pop(primary_key)
            else:
                losses["loss"] = losses.pop(primary_key)
        losses["loss"] = losses["loss"].to(instance_features.device)
        if not losses["loss"].is_floating_point():
            losses["loss"] = losses["loss"].float()
        primary_key = "loss"
        if sample_weight is not None and torch.is_tensor(Y_pred):
            logits_for_weighting = Y_pred
            if logits_for_weighting.dim() > 1 and logits_for_weighting.size(-1) == 1:
                logits_for_weighting = logits_for_weighting.squeeze(-1)
            if logits_for_weighting.shape == Y.view(-1).shape:
                weighted_bag_loss = _weighted_hard_bce_with_logits(
                    logits_for_weighting.float(),
                    Y.float().view_as(logits_for_weighting),
                    gamma=self.hard_sample_gamma,
                    min_weight=self.hard_sample_min_weight,
                    sample_weight=sample_weight,
                    class_weights=getattr(self, "classification_class_weights", None),
                )
                losses["sample_weighted_bag_loss"] = weighted_bag_loss
                losses[primary_key] = weighted_bag_loss
        att_outputs = self.abmil(instance_features, mask=mask, return_att=True)
        att_tensor = self._extract_attention_tensor(att_outputs, instance_features.size(1))
        bag_embed = self._attention_pool(instance_features, att_tensor, mask)
        bag_features = self._merge_bag_features(bag_embed, aux, att_tensor, mask)
        depth_pred = self.depth_head(bag_features).squeeze(-1)
        timepoint_logits = self.timepoint_head(bag_features).squeeze(-1)
        if self.depth_loss_weight > 0.0:
            depth_loss = _masked_depth_loss(depth_pred, depth, depth_mask, self.depth_loss_fn)
            if depth_loss is not None:
                weighted_depth_loss = depth_loss * self.depth_loss_weight
                losses["depth_loss"] = weighted_depth_loss
                losses[primary_key] = losses[primary_key] + weighted_depth_loss

        if self.scale_reg_weight > 0.0:
            scale_reg = _scale_regularization(aux)
            if scale_reg is not None:
                reg_term = scale_reg * self.scale_reg_weight
                losses["scale_reg"] = reg_term
                losses[primary_key] = losses[primary_key] + reg_term
        contrastive_features = (
            self.contrastive_projector(instance_features)
            if self.contrastive_loss_weight > 0.0
            else instance_features
        )
        _append_contrastive_loss(
            losses,
            primary_key,
            contrastive_features,
            images,
            mask,
            att_tensor,
            False,
            contrastive_patient,
            contrastive_exam,
            self.contrastive_loss_weight,
            self.contrastive_topk,
            self.contrastive_similarity,
            self.contrastive_temperature,
            getattr(self, "contrastive_pair_buffer", None),
            getattr(self, "contrastive_pair_max", 8),
        )
        _append_domain_adversarial_loss(
            losses,
            primary_key,
            bag_features,
            domain,
            self.domain_head,
            self.domain_adversarial_weight,
        )
        _append_instance_domain_adversarial_loss(
            losses,
            primary_key,
            instance_features,
            domain,
            self.instance_domain_head,
            self.instance_domain_adversarial_weight,
            mask,
        )
        if self.synthetic_domain_adversarial_weight > 0.0 and is_synthetic is not None:
            losses[SYNTHETIC_DOMAIN_ADV_PAYLOAD_KEY] = (
                instance_features,
                Y,
                is_synthetic,
                mask,
                self.synthetic_domain_head,
                self.synthetic_domain_adversarial_weight,
            )
        return (Y_pred, timepoint_logits), losses

    def predict(self, images, scales, mask=None, return_inst_pred=False, return_depth=False, **kwargs):
        encoder_out = self.encoder(images, scales)
        embeds, aux = unpack_encoder_output(encoder_out)
        instance_features = append_aux_features(embeds, aux)
        att_outputs = self.abmil(instance_features, mask=mask, return_att=True)
        att_tensor = self._extract_attention_tensor(att_outputs, instance_features.size(1))
        bag_embed = self._attention_pool(instance_features, att_tensor, mask)
        bag_features = self._merge_bag_features(bag_embed, aux, att_tensor, mask)
        depth_pred = self.depth_head(bag_features).squeeze(-1)
        pred = self.abmil.predict(instance_features, mask=mask, return_inst_pred=return_inst_pred)
        if return_depth:
            return pred, depth_pred
        return pred


class TransformerABMILModel(ImageABMILModel):
    """ImageABMIL variant that swaps CLAM attention for TransformerABMIL core."""

    def __init__(
        self,
        dropout: float = 0.1,
        embed_dim: int = 32,
        encoder_type: str = "efficientnet",
        encoder_kwargs=None,
        depth_loss_weight: float = 0.1,
        label_smoothing: float = 0.05,
        hard_sample_gamma: float = 2.0,
        hard_sample_min_weight: float = 0.0,
        scale_reg_weight: float = 0.0,
        pool_att_dim: int = 128,
        pool_act: str = "tanh",
        pool_gated: bool = False,
        transf_att_dim: int = 512,
        transf_n_layers: int = 1,
        transf_n_heads: int = 8,
        transf_use_mlp: bool = True,
        transf_add_self: bool = True,
        transf_dropout: float = 0.0,
        contrastive_loss_weight: float = 0.0,
        contrastive_topk: int = 4,
        contrastive_similarity: str = "attention",
        contrastive_temperature: float = 0.1,
        domain_adversarial_weight: float = 0.0,
        instance_domain_adversarial_weight: float = 0.0,
        synthetic_domain_adversarial_weight: float = 0.0,
    ) -> None:
        super().__init__(
            dropout=dropout,
            embed_dim=embed_dim,
            encoder_type=encoder_type,
            encoder_kwargs=encoder_kwargs,
            depth_loss_weight=depth_loss_weight,
            label_smoothing=label_smoothing,
            hard_sample_gamma=hard_sample_gamma,
            hard_sample_min_weight=hard_sample_min_weight,
            scale_reg_weight=scale_reg_weight,
            contrastive_loss_weight=contrastive_loss_weight,
            contrastive_topk=contrastive_topk,
            contrastive_similarity=contrastive_similarity,
            contrastive_temperature=contrastive_temperature,
            domain_adversarial_weight=domain_adversarial_weight,
            instance_domain_adversarial_weight=instance_domain_adversarial_weight,
            synthetic_domain_adversarial_weight=synthetic_domain_adversarial_weight,
        )
        self.abmil = TransformerABMIL(
            in_shape=(self._abmil_input_dim,),
            pool_att_dim=pool_att_dim,
            pool_act=pool_act,
            pool_gated=pool_gated,
            feat_ext=nn.Identity(),
            transf_att_dim=transf_att_dim,
            transf_n_layers=transf_n_layers,
            transf_n_heads=transf_n_heads,
            transf_use_mlp=transf_use_mlp,
            transf_add_self=transf_add_self,
            transf_dropout=transf_dropout,
            criterion=HardSampleWeightedBCEWithLogitsLoss(
                gamma=hard_sample_gamma,
                min_weight=hard_sample_min_weight,
            ),
        )

    def _merge_bag_features(
        self,
        bag_embed: torch.Tensor,
        aux: Dict[str, torch.Tensor],
        att_tensor: Optional[torch.Tensor],
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        features = bag_embed
        if self.distance_dim > 0 and self._abmil_input_dim == self._base_embed_dim:
            distances = aux.get("distances")
            if distances is not None:
                if distances.dim() == 2:
                    distances = distances.unsqueeze(-1)
                bag_distance = self._attention_pool(distances, att_tensor, mask)
            else:
                bag_distance = torch.zeros(
                    bag_embed.size(0),
                    self.distance_dim,
                    device=bag_embed.device,
                    dtype=bag_embed.dtype,
                )
            if bag_distance.dim() == 1:
                bag_distance = bag_distance.unsqueeze(-1)
            features = torch.cat([features, bag_distance], dim=-1)
        return features


class ImageClamSBModel(ImageABMILModel):
    """Image encoder + TorchMIL CLAM-SB core with shared depth head."""

    def __init__(
        self,
        dropout: float = 0.1,
        embed_dim: int = 32,
        encoder_type: str = "efficientnet",
        encoder_kwargs=None,
        depth_loss_weight: float = 0.1,
        label_smoothing: float = 0.05,
        hard_sample_gamma: float = 2.0,
        hard_sample_min_weight: float = 0.0,
        scale_reg_weight: float = 0.0,
        k_sample: int = 5,
        att_dim: int = 128,
        att_act: str = "tanh",
        gated: bool = False,
        inst_loss_name: str = "SmoothTop1SVM",
        contrastive_loss_weight: float = 0.0,
        contrastive_topk: int = 4,
        contrastive_similarity: str = "attention",
        contrastive_temperature: float = 0.1,
        domain_adversarial_weight: float = 0.0,
        instance_domain_adversarial_weight: float = 0.0,
        synthetic_domain_adversarial_weight: float = 0.0,
    ) -> None:
        super().__init__(
            dropout=dropout,
            embed_dim=embed_dim,
            encoder_type=encoder_type,
            encoder_kwargs=encoder_kwargs,
            depth_loss_weight=depth_loss_weight,
            label_smoothing=label_smoothing,
            hard_sample_gamma=hard_sample_gamma,
            hard_sample_min_weight=hard_sample_min_weight,
            scale_reg_weight=scale_reg_weight,
            contrastive_loss_weight=contrastive_loss_weight,
            contrastive_topk=contrastive_topk,
            contrastive_similarity=contrastive_similarity,
            contrastive_temperature=contrastive_temperature,
            domain_adversarial_weight=domain_adversarial_weight,
            instance_domain_adversarial_weight=instance_domain_adversarial_weight,
            synthetic_domain_adversarial_weight=synthetic_domain_adversarial_weight,
        )
        self.abmil = CLAM_SB(
            in_shape=(self._abmil_input_dim,),
            att_dim=att_dim,
            att_act=att_act,
            k_sample=k_sample,
            feat_ext=nn.Identity(),
            gated=gated,
            inst_loss_name=inst_loss_name,
            criterion=HardSampleWeightedBCEWithLogitsLoss(
                gamma=hard_sample_gamma,
                min_weight=hard_sample_min_weight,
            ),
        )
        if str(inst_loss_name).lower() == "smoothtop1svm" and hasattr(self.abmil, "inst_loss_fn"):
            self.abmil.inst_loss_fn = FlexibleInstanceCrossEntropyLoss()


class MeanPool(torch.nn.Module):
    r"""
    Mean pooling aggregation.

    Given an input bag $\mathbf{X} = \left[ \mathbf{x}_1, \ldots, \mathbf{x}_N \right]^\top \in \mathbb{R}^{N \times D}$,
    this model aggregates the instance features into a bag representation $\mathbf{z} \in \mathbb{R}^{D}$ as,

    $$
        \mathbf{z} = \frac{1}{N} \sum_{n=1}^{N} \mathbf{x}_n.
    $$
    """

    def __init__(self):
        super().__init__()

    def forward(self, X: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        if X.dim() != 3:
            raise ValueError(f"Expected X with shape (batch, bag, feat), got {tuple(X.shape)}")

        batch_size, _, feat_dim = X.shape
        if mask is None:
            mask = torch.ones((batch_size, X.size(1)), device=X.device, dtype=X.dtype)
        else:
            if mask.dim() == 3 and mask.size(-1) == 1:
                mask = mask.squeeze(-1)
            if mask.dim() != 2:
                raise ValueError(f"Mask shape must be (batch, bag) or (batch, bag, 1); got {tuple(mask.shape)}")
            mask = mask.to(device=X.device, dtype=X.dtype)

        mask = mask.unsqueeze(-1)
        numerator = (X * mask).sum(dim=1)
        denom = mask.sum(dim=1)

        pooled = torch.zeros((batch_size, feat_dim), device=X.device, dtype=X.dtype)
        valid = denom.squeeze(-1) > 0
        if valid.any():
            mean_vals = numerator[valid] / denom[valid]
            pooled[valid] = mean_vals.to(pooled.dtype)

        return pooled


class MaxPool(torch.nn.Module):
    r"""Max pooling aggregation over the valid instances in each bag."""

    def __init__(self):
        super().__init__()

    def forward(self, X: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        if X.dim() != 3:
            raise ValueError(f"Expected X with shape (batch, bag, feat), got {tuple(X.shape)}")

        batch_size, bag_size, feat_dim = X.shape
        if mask is None:
            mask_bool = torch.ones((batch_size, bag_size), device=X.device, dtype=torch.bool)
        else:
            if mask.dim() == 3 and mask.size(-1) == 1:
                mask = mask.squeeze(-1)
            if mask.dim() != 2:
                raise ValueError(f"Mask shape must be (batch, bag) or (batch, bag, 1); got {tuple(mask.shape)}")
            if tuple(mask.shape) != (batch_size, bag_size):
                raise ValueError(
                    f"Mask shape must match the first two X dimensions {(batch_size, bag_size)}; "
                    f"got {tuple(mask.shape)}"
                )
            mask_bool = mask.to(device=X.device) > 0

        masked = X.masked_fill(~mask_bool.unsqueeze(-1), torch.finfo(X.dtype).min)
        pooled = masked.max(dim=1).values
        valid = mask_bool.any(dim=1, keepdim=True)
        return torch.where(valid, pooled, torch.zeros((batch_size, feat_dim), device=X.device, dtype=X.dtype))


class ImageMeanPoolMILModel(MILModel):
    def __init__(
        self,
        embed_dim=32,
        dropout=0.1,
        encoder_type="efficientnet",
        encoder_kwargs=None,
        depth_loss_weight=0.1,
        label_smoothing: float = 0.05,
        hard_sample_gamma: float = 2.0,
        hard_sample_min_weight: float = 0.0,
        scale_reg_weight: float = 0.01,
        contrastive_loss_weight: float = 0.0,
        contrastive_topk: int = 4,
        contrastive_similarity: str = "attention",
        contrastive_temperature: float = 0.1,
        domain_adversarial_weight: float = 0.0,
        instance_domain_adversarial_weight: float = 0.0,
        synthetic_domain_adversarial_weight: float = 0.0,
    ):
        super().__init__()
        self.encoder = _build_instance_encoder(
            encoder_type=encoder_type,
            embed_dim=embed_dim,
            dropout=dropout,
            encoder_kwargs=encoder_kwargs,
        )

        embed_dim = self.encoder.out_channels
        self.distance_dim = getattr(self.encoder, "distance_dim", 0)
        self.instance_feature_dim = embed_dim + self.distance_dim

        self.pool = MeanPool()
        cls_hidden = max(self.instance_feature_dim // 2, 32)
        self.classifier = nn.Sequential(
            nn.Linear(self.instance_feature_dim, cls_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(cls_hidden, 1)
        )
        hidden_dim = max(self.instance_feature_dim // 2, 32)
        self.depth_head = nn.Sequential(
            nn.Linear(self.instance_feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.timepoint_head = nn.Sequential(
            nn.Linear(self.instance_feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self.label_smoothing = float(label_smoothing)
        self.hard_sample_gamma = float(hard_sample_gamma)
        self.hard_sample_min_weight = float(hard_sample_min_weight)
        self.criterion = HardSampleWeightedBCEWithLogitsLoss(
            gamma=self.hard_sample_gamma,
            min_weight=self.hard_sample_min_weight,
        )
        self.depth_loss_fn = nn.SmoothL1Loss()
        self.depth_loss_weight = float(depth_loss_weight)
        self.scale_reg_weight = float(scale_reg_weight)
        self.contrastive_loss_weight = float(contrastive_loss_weight)
        self.contrastive_topk = int(max(1, contrastive_topk))
        self.contrastive_similarity = str(contrastive_similarity).lower()
        self.contrastive_temperature = float(contrastive_temperature)
        self.domain_adversarial_weight = float(domain_adversarial_weight)
        self.instance_domain_adversarial_weight = float(instance_domain_adversarial_weight)
        self.synthetic_domain_adversarial_weight = float(synthetic_domain_adversarial_weight)
        self.contrastive_pair_buffer: list[Dict[str, Any]] = []
        self.contrastive_pair_max = 8
        self.contrastive_pair_figure_path: Optional[str] = None
        self.domain_head = (
            _build_domain_head(self.instance_feature_dim, dropout)
            if self.domain_adversarial_weight > 0.0
            else None
        )
        self.instance_domain_head = (
            _build_domain_head(self.instance_feature_dim, dropout)
            if self.instance_domain_adversarial_weight > 0.0
            else None
        )
        self.synthetic_domain_head = (
            _build_domain_head(self.instance_feature_dim, dropout)
            if self.synthetic_domain_adversarial_weight > 0.0
            else None
        )

    def forward(self, images, scales, mask=None, return_depth=False, **kwargs):
        encoder_out = self.encoder(images, scales)
        embeds, aux = unpack_encoder_output(encoder_out)
        instance_features = append_aux_features(embeds, aux)
        bag_embed = self.pool(instance_features, mask)
        logits = self.classifier(bag_embed).squeeze(-1)
        depth_pred = self.depth_head(bag_embed).squeeze(-1)
        logits_residual = bag_embed[..., 0]
        logits = logits + 0.1 * logits_residual

        depth_residual = bag_embed[..., 1] if bag_embed.size(-1) > 1 else logits_residual
        depth_pred = depth_pred + 0.1 * depth_residual

        if return_depth:
            return logits, depth_pred
        return logits

    def compute_loss(
        self,
        Y,
        images=None,
        scales=None,
        mask=None,
        depth=None,
        depth_mask=None,
        contrastive_patient=None,
        contrastive_exam=None,
        domain=None,
        sample_weight=None,
        is_synthetic: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if _is_batch_dict(Y):
            batch = Y
            Y = batch["Y"]
            images = batch["images"]
            scales = batch["scales"]
            mask = batch.get("mask")
            depth = batch.get("depth")
            depth_mask = batch.get("depth_mask")
            contrastive_patient = batch.get("contrastive_patient")
            contrastive_exam = batch.get("contrastive_exam")
            domain = batch.get("domain")
            sample_weight = batch.get("sample_weight")
            is_synthetic = batch.get("is_synthetic", is_synthetic)
        if images is None or scales is None:
            raise ValueError(f"{self.__class__.__name__}.compute_loss requires images and scales")
        encoder_out = self.encoder(images, scales)
        embeds, aux = unpack_encoder_output(encoder_out)
        instance_features = append_aux_features(embeds, aux)
        bag_embed = self.pool(instance_features, mask)
        logits = self.classifier(bag_embed).squeeze(-1)
        logits_residual = bag_embed[..., 0]
        logits = logits + 0.1 * logits_residual

        crit_loss = _weighted_hard_bce_with_logits(
            logits.float(),
            Y.float(),
            gamma=self.hard_sample_gamma,
            min_weight=self.hard_sample_min_weight,
            sample_weight=sample_weight,
            class_weights=getattr(self, "classification_class_weights", None),
        )
        losses = {"loss": crit_loss}

        depth_pred = self.depth_head(bag_embed).squeeze(-1)
        depth_residual = bag_embed[..., 1] if bag_embed.size(-1) > 1 else logits_residual
        depth_pred = depth_pred + 0.1 * depth_residual
        timepoint_logits = self.timepoint_head(bag_embed).squeeze(-1)

        if self.depth_loss_weight > 0.0:
            depth_loss = _masked_depth_loss(depth_pred, depth, depth_mask, self.depth_loss_fn)
            if depth_loss is not None:
                weighted_depth_loss = depth_loss * self.depth_loss_weight
                losses["depth_loss"] = weighted_depth_loss
                losses["loss"] = losses["loss"] + weighted_depth_loss

        if self.scale_reg_weight > 0.0:
            scale_reg = _scale_regularization(aux)
            if scale_reg is not None:
                reg_term = scale_reg * self.scale_reg_weight
                losses["scale_reg"] = reg_term
                losses["loss"] = losses["loss"] + reg_term

        contrastive_scores = None
        if (
            self.contrastive_loss_weight > 0.0
            and isinstance(self.pool, MeanPool)
            and contrastive_patient is not None
            and contrastive_exam is not None
        ):
            target_signs = torch.where(
                Y.float().view(-1) >= 0.5,
                1.0,
                -1.0,
            )
            contrastive_scores = _mean_pool_leave_one_out_scores_from_features(
                instance_features,
                self.classifier,
                mask,
                target_signs,
            )

        _append_contrastive_loss(
            losses,
            "loss",
            instance_features,
            images,
            mask,
            contrastive_scores,
            False,
            contrastive_patient,
            contrastive_exam,
            self.contrastive_loss_weight,
            self.contrastive_topk,
            "leave_one_out" if contrastive_scores is not None else self.contrastive_similarity,
            self.contrastive_temperature,
            getattr(self, "contrastive_pair_buffer", None),
            getattr(self, "contrastive_pair_max", 8),
        )
        _append_domain_adversarial_loss(
            losses,
            "loss",
            bag_embed,
            domain,
            self.domain_head,
            self.domain_adversarial_weight,
        )
        _append_instance_domain_adversarial_loss(
            losses,
            "loss",
            instance_features,
            domain,
            self.instance_domain_head,
            self.instance_domain_adversarial_weight,
            mask,
        )
        if self.synthetic_domain_adversarial_weight > 0.0 and is_synthetic is not None:
            losses[SYNTHETIC_DOMAIN_ADV_PAYLOAD_KEY] = (
                instance_features,
                Y,
                is_synthetic,
                mask,
                self.synthetic_domain_head,
                self.synthetic_domain_adversarial_weight,
            )

        return (logits, timepoint_logits), losses

    def predict(self, images, scales, mask=None, return_inst_pred=False, return_depth=False, **kwargs):
        encoder_out = self.encoder(images, scales)
        embeds, aux = unpack_encoder_output(encoder_out)
        instance_features = append_aux_features(embeds, aux)
        bag_embed = self.pool(instance_features, mask)
        logits = self.classifier(bag_embed).squeeze(-1)
        depth_pred = self.depth_head(bag_embed).squeeze(-1)
        if return_depth:
            return logits, depth_pred
        if return_inst_pred:
            inst_logits = self.classifier(instance_features).squeeze(-1)
            return logits, inst_logits
        return logits


class ImageMaxPoolMILModel(ImageMeanPoolMILModel):
    """Image MIL model using element-wise max pooling across valid instances."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pool = MaxPool()


class GaussianProcessAttention(nn.Module):
    """Sparse GP attention with configurable posterior mean, sampling, and post activation."""

    def __init__(
        self,
        input_dim: int,
        num_inducing: int = 32,
        num_mc_samples: int = 8,
        lengthscale: float = 1.0,
        kernel_var: float = 1.0,
        jitter: float = 1e-3,
        prior_mean: float = 0.0,
        mean_type: str = "constant",
        post_activation: str = "softmax",
        covariance_type: str = "diag",
    ) -> None:
        super().__init__()
        if num_inducing <= 0:
            raise ValueError("num_inducing must be positive")
        mean_key = str(mean_type).lower()
        post_key = str(post_activation).lower()
        cov_key = str(covariance_type).lower()
        if mean_key not in {"constant", "linear", "lm"}:
            raise ValueError("mean_type must be one of: constant, linear")
        if post_key not in {"softmax", "sigmoid"}:
            raise ValueError("post_activation must be one of: softmax, sigmoid")
        if cov_key not in {"diag", "diagonal", "full"}:
            raise ValueError("covariance_type must be one of: diag, full")
        self.num_inducing = int(num_inducing)
        self.num_mc_samples = int(num_mc_samples)
        self.jitter = float(jitter)
        self.prior_mean = float(prior_mean)
        self.mean_type = "linear" if mean_key in {"linear", "lm"} else "constant"
        self.post_activation = post_key
        self.covariance_type = "diag" if cov_key in {"diag", "diagonal"} else "full"

        self.inducing_points = nn.Parameter(torch.randn(self.num_inducing, input_dim) * 0.1)
        self.raw_lengthscale = nn.Parameter(torch.tensor(float(lengthscale)))
        self.raw_amplitude = nn.Parameter(torch.tensor(float(kernel_var)))
        self.mean_proj = nn.Linear(input_dim, 1) if self.mean_type == "linear" else None

        self.q_mu = nn.Parameter(torch.zeros(self.num_inducing))
        self.q_tril = nn.Parameter(torch.eye(self.num_inducing))
        self.register_buffer("_eye", torch.eye(self.num_inducing), persistent=False)

    def _kernel(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        length = F.softplus(10.0 * self.raw_lengthscale).clamp_min(1e-6)
        amp = F.softplus(0.1 * self.raw_amplitude).clamp_min(1e-6)
        diff = X[:, None, :] - Y[None, :, :]
        sqdist = diff.pow(2).sum(dim=-1)
        return amp * torch.exp(-0.5 * sqdist / (length * length))

    def _build_q_cov(self) -> torch.Tensor:
        q_L = torch.tril(self.q_tril)
        diag = torch.diagonal(q_L)
        q_L = q_L - torch.diag_embed(diag) + torch.diag_embed(F.softplus(diag) + 1e-4)
        return q_L @ q_L.transpose(-1, -2)

    def forward(self, X: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        if X.dim() != 3:
            raise ValueError(f"Expected X with shape (batch, bag, feat), got {tuple(X.shape)}")

        batch_size, bag_size, _ = X.shape
        device = X.device

        Z = self.inducing_points.to(device=device, dtype=X.dtype)
        Kzz = self._kernel(Z, Z)
        Kzz = Kzz + self.jitter * self._eye.to(device=Kzz.device, dtype=Kzz.dtype)
        Lzz = torch.linalg.cholesky(Kzz)

        q_cov = self._build_q_cov().to(device=device, dtype=Kzz.dtype)
        q_mu = self.q_mu.to(device=device, dtype=Kzz.dtype)

        Kxz = self._kernel(X.view(-1, X.size(-1)).to(dtype=Kzz.dtype), Z).view(batch_size, bag_size, -1)
        Kzz_inv_mu = torch.cholesky_solve(q_mu.unsqueeze(-1), Lzz).squeeze(-1)
        f_mean = torch.matmul(Kxz, Kzz_inv_mu) + self.prior_mean
        if self.mean_proj is not None:
            f_mean = f_mean + self.mean_proj(X.to(dtype=f_mean.dtype)).squeeze(-1)

        Kzz_inv = torch.cholesky_inverse(Lzz)
        A = torch.matmul(Kxz, Kzz_inv)
        amp = F.softplus(0.1 * self.raw_amplitude).clamp_min(1e-6)
        prior_covar_term = torch.matmul(A, Kxz.transpose(-1, -2))
        cov_correction = torch.matmul(A, torch.matmul(q_cov, A.transpose(-1, -2)))
        if self.covariance_type == "full":
            Kxx = self._kernel(X.view(-1, X.size(-1)).to(dtype=Kzz.dtype), X.view(-1, X.size(-1)).to(dtype=Kzz.dtype))
            Kxx = Kxx.view(batch_size, bag_size, batch_size, bag_size)
            Kxx = Kxx[torch.arange(batch_size, device=device), :, torch.arange(batch_size, device=device), :]
            f_covar = Kxx - prior_covar_term + cov_correction
            f_covar = 0.5 * (f_covar + f_covar.transpose(-1, -2))
            bag_eye = torch.eye(bag_size, device=device, dtype=f_covar.dtype).unsqueeze(0)
            f_covar = f_covar + self.jitter * bag_eye
            f_var = f_covar.diagonal(dim1=-2, dim2=-1).clamp_min(1e-6)
        else:
            f_var = (amp - prior_covar_term.diagonal(dim1=-2, dim2=-1) + cov_correction.diagonal(dim1=-2, dim2=-1))
            f_var = f_var.clamp_min(1e-6)

        mask_bool = None
        if mask is not None:
            mask_bool = mask
            if mask_bool.dim() == 3 and mask_bool.size(-1) == 1:
                mask_bool = mask_bool.squeeze(-1)
            if mask_bool.dim() != 2:
                raise ValueError(f"Mask shape must be (batch, bag) or (batch, bag, 1); got {tuple(mask.shape)}")
            mask_bool = mask_bool.to(device=device, dtype=torch.bool)

        num_samples = max(1, self.num_mc_samples)
        eps = torch.randn(num_samples, batch_size, bag_size, device=device, dtype=X.dtype)
        if self.covariance_type == "full":
            try:
                Lcov = torch.linalg.cholesky(f_covar)
                noise = torch.einsum("bij,sbj->sbi", Lcov, eps.to(dtype=Lcov.dtype))
                f_samples = f_mean.unsqueeze(0) + noise.to(dtype=f_mean.dtype)
            except RuntimeError:
                f_samples = f_mean.unsqueeze(0) + eps * f_var.sqrt().unsqueeze(0)
        else:
            f_samples = f_mean.unsqueeze(0) + eps * f_var.sqrt().unsqueeze(0)
        if mask_bool is not None:
            f_samples = f_samples.masked_fill(~mask_bool.unsqueeze(0), -1e4)
        if self.post_activation == "sigmoid":
            att_samples = torch.sigmoid(f_samples)
            if mask_bool is not None:
                att_samples = att_samples.masked_fill(~mask_bool.unsqueeze(0), 0.0)
        else:
            att_samples = torch.softmax(f_samples, dim=-1)

        logdet_Kzz = 2.0 * torch.log(torch.diagonal(Lzz)).sum()
        logdet_qcov = 2.0 * torch.log(torch.diagonal(torch.linalg.cholesky(q_cov + self.jitter * self._eye.to(device=device, dtype=X.dtype)))).sum()
        trace_term = torch.trace(torch.matmul(Kzz_inv, q_cov))
        quad_term = torch.matmul(q_mu.unsqueeze(0), torch.matmul(Kzz_inv, q_mu.unsqueeze(-1))).squeeze()
        kl = 0.5 * (trace_term + quad_term - self.num_inducing + logdet_Kzz - logdet_qcov)

        return {
            "att_samples": att_samples,
            "gp_mean": f_mean,
            "gp_var": f_var,
            "kl": kl,
        }


class AGPMILModel(MILModel):
    """Attention-based MIL with Sparse GP attention weights (AGP)."""

    def __init__(
        self,
        embed_dim: int = 32,
        gp_hidden_dim: int = 16,
        num_inducing: int = 80,
        num_mc_samples: int = 8,
        num_classes: int = 2,
        encoder_type: str = "efficientnet",
        encoder_kwargs: Optional[dict] = None,
        kl_factor: float = 1.0,
        num_training_points: int = 1,
        gp_prior: float = 0.0,
        gp_mean_type: str = "linear",
        gp_post_activation: str = "softmax",
        gp_covariance_type: str = "diag",
        label_smoothing: float = 0.05,
        dropout: float = 0.1,
        depth_loss_weight: float = 0.0,
        hard_sample_gamma: float = 2.0,
        hard_sample_min_weight: float = 0.0,
        contrastive_loss_weight: float = 0.0,
        contrastive_topk: int = 4,
        contrastive_similarity: str = "attention",
        contrastive_temperature: float = 0.1,
        domain_adversarial_weight: float = 0.0,
        instance_domain_adversarial_weight: float = 0.0,
        synthetic_domain_adversarial_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder = _build_instance_encoder(
            encoder_type=encoder_type,
            embed_dim=embed_dim,
            dropout=dropout,
            encoder_kwargs=encoder_kwargs,
        )

        feature_dim = getattr(self.encoder, "out_channels", embed_dim)
        self.distance_dim = getattr(self.encoder, "distance_dim", 0)
        self.instance_feature_dim = feature_dim + self.distance_dim
        self.num_classes = int(max(1, num_classes))
        self._is_binary = self.num_classes == 1 or self.num_classes == 2

        self.att_fc = nn.Linear(self.instance_feature_dim, gp_hidden_dim)
        self.gp_attention = GaussianProcessAttention(
            input_dim=gp_hidden_dim,
            num_inducing=num_inducing,
            num_mc_samples=num_mc_samples,
            prior_mean=gp_prior,
            mean_type=gp_mean_type,
            post_activation=gp_post_activation,
            covariance_type=gp_covariance_type,
        )

        cls_hidden = max(self.instance_feature_dim // 2, 64)
        out_dim = 1 if self.num_classes == 2 else self.num_classes
        self.classifier = nn.Sequential(
            nn.Linear(self.instance_feature_dim, cls_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(cls_hidden, out_dim),
        )

        self.hard_sample_gamma = float(hard_sample_gamma)
        self.hard_sample_min_weight = float(hard_sample_min_weight)
        if self.num_classes <= 2:
            self.criterion = HardSampleWeightedBCEWithLogitsLoss(
                gamma=self.hard_sample_gamma,
                min_weight=self.hard_sample_min_weight,
            )
        elif self.num_classes > 2:
            self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        else:
            self.criterion = nn.BCEWithLogitsLoss()

        self.kl_factor = float(kl_factor)
        self.num_training_points = float(max(1, num_training_points))
        self.num_mc_samples = int(num_mc_samples)
        depth_hidden = max(self.instance_feature_dim // 2, 64)
        self.depth_head = nn.Sequential(
            nn.Linear(self.instance_feature_dim, depth_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(depth_hidden, 1),
        )
        self.timepoint_head = nn.Sequential(
            nn.Linear(self.instance_feature_dim, depth_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(depth_hidden, 1),
        )
        self.depth_loss_fn = nn.SmoothL1Loss()
        self.depth_loss_weight = float(depth_loss_weight)
        self.eval_agp_sample_indices: Optional[Tuple[int, ...]] = None
        self.contrastive_loss_weight = float(contrastive_loss_weight)
        self.contrastive_topk = int(max(1, contrastive_topk))
        self.contrastive_similarity = str(contrastive_similarity).lower()
        self.contrastive_temperature = float(contrastive_temperature)
        self.domain_adversarial_weight = float(domain_adversarial_weight)
        self.instance_domain_adversarial_weight = float(instance_domain_adversarial_weight)
        self.synthetic_domain_adversarial_weight = float(synthetic_domain_adversarial_weight)
        self.contrastive_pair_buffer: list[Dict[str, Any]] = []
        self.contrastive_pair_max = 8
        self.contrastive_pair_figure_path: Optional[str] = None
        self.contrastive_projector = nn.Identity()
        self.domain_head = (
            _build_domain_head(self.instance_feature_dim, dropout)
            if self.domain_adversarial_weight > 0.0
            else None
        )
        self.instance_domain_head = (
            _build_domain_head(self.instance_feature_dim, dropout)
            if self.instance_domain_adversarial_weight > 0.0
            else None
        )
        self.synthetic_domain_head = (
            _build_domain_head(self.instance_feature_dim, dropout)
            if self.synthetic_domain_adversarial_weight > 0.0
            else None
        )

    def _encode_instances(
        self,
        images: torch.Tensor,
        scales: torch.Tensor,
        mask: Optional[torch.Tensor],
    ):
        if isinstance(self.encoder, EfficientNetInstanceEncoder):
            return self.encoder(images, scales, mask=mask)
        return self.encoder(images, scales)

    def instance_attention_weights(
        self, embeddings: torch.Tensor, aux: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Return the mean GP attention using the configured evaluation samples."""
        features = append_aux_features(embeddings, aux or {})
        att_inputs = torch.sigmoid(self.att_fc(features)).float()
        samples = self.gp_attention(att_inputs, None)["att_samples"]
        sample_indices = self.eval_agp_sample_indices if not self.training else None
        return self._select_agp_samples(samples, sample_indices).mean(dim=0)

    def _aggregate_bag(self, att: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        return torch.bmm(att.unsqueeze(1), feats).squeeze(1)

    def set_eval_agp_sample_indices(self, sample_indices: Optional[Tuple[int, ...]]) -> None:
        self.eval_agp_sample_indices = sample_indices

    @staticmethod
    def _select_agp_samples(
        att_samples: torch.Tensor,
        sample_indices: Optional[Tuple[int, ...]],
    ) -> torch.Tensor:
        if not sample_indices:
            return att_samples
        max_index = att_samples.size(0) - 1
        invalid = [idx for idx in sample_indices if idx < 0 or idx > max_index]
        if invalid:
            raise IndexError(f"AGP eval sample indices {invalid} are outside available range 0..{max_index}")
        index_tensor = torch.tensor(sample_indices, device=att_samples.device, dtype=torch.long)
        return att_samples.index_select(0, index_tensor)

    def _classification_uncertainty_from_logits_samples(self, logits_samples: torch.Tensor) -> Dict[str, torch.Tensor]:
        eps = 1e-8
        if self.num_classes <= 2:
            probs_samples = torch.sigmoid(logits_samples.squeeze(-1).float())
            prob_mean = probs_samples.mean(dim=0).clamp(eps, 1.0 - eps)
            predictive_entropy = -(
                prob_mean * torch.log(prob_mean)
                + (1.0 - prob_mean) * torch.log(1.0 - prob_mean)
            ) / math.log(2.0)
            sample_probs = probs_samples.clamp(eps, 1.0 - eps)
            sample_entropy = -(
                sample_probs * torch.log(sample_probs)
                + (1.0 - sample_probs) * torch.log(1.0 - sample_probs)
            ) / math.log(2.0)
            expected_entropy = sample_entropy.mean(dim=0)
            prob_std = probs_samples.std(dim=0, unbiased=False)
        else:
            probs_samples = torch.softmax(logits_samples.float(), dim=-1)
            prob_mean = probs_samples.mean(dim=0).clamp_min(eps)
            predictive_entropy = -(prob_mean * torch.log(prob_mean)).sum(dim=-1) / math.log(float(self.num_classes))
            sample_probs = probs_samples.clamp_min(eps)
            sample_entropy = -(sample_probs * torch.log(sample_probs)).sum(dim=-1) / math.log(float(self.num_classes))
            expected_entropy = sample_entropy.mean(dim=0)
            prob_std = probs_samples.std(dim=0, unbiased=False).mean(dim=-1)
        mutual_information = (predictive_entropy - expected_entropy).clamp_min(0.0)
        return {
            "agp_prob_std": prob_std,
            "agp_predictive_entropy": predictive_entropy,
            "agp_expected_entropy": expected_entropy,
            "agp_mutual_information": mutual_information,
        }

    def forward(
        self,
        images: torch.Tensor,
        scales: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_att: bool = False,
        return_depth: bool = False,
        return_uncertainty: bool = False,
        agp_sample_indices: Optional[Tuple[int, ...]] = None,
        **kwargs,
    ):
        encoder_out = self._encode_instances(images, scales, mask)
        embeds, aux = unpack_encoder_output(encoder_out)
        instance_features = append_aux_features(embeds, aux)

        att_inputs = torch.sigmoid(self.att_fc(instance_features)).float()
        gp_out = self.gp_attention(att_inputs, mask)
        att_samples = gp_out["att_samples"]
        if agp_sample_indices is None and not self.training:
            agp_sample_indices = self.eval_agp_sample_indices
        att_samples = self._select_agp_samples(att_samples, agp_sample_indices)

        logits_samples = []
        bag_embeds = []
        for s in range(att_samples.size(0)):
            bag_embed = self._aggregate_bag(att_samples[s], instance_features)
            bag_embeds.append(bag_embed)
            logits_samples.append(self.classifier(bag_embed))
        logits_samples = torch.stack(logits_samples, dim=0)
        logits_mean = logits_samples.mean(dim=0)
        if self.num_classes == 2:
            logits_mean = logits_mean.squeeze(-1)
        depth_pred = None
        if return_depth:
            depth_samples = self.depth_head(torch.stack(bag_embeds, dim=0)).squeeze(-1)
            depth_pred = depth_samples.mean(dim=0)
        uncertainty = (
            self._classification_uncertainty_from_logits_samples(logits_samples)
            if return_uncertainty
            else None
        )

        if return_depth:
            if return_uncertainty:
                return logits_mean, depth_pred, uncertainty
            if return_att:
                return (logits_mean, att_samples.mean(dim=0)), depth_pred
            return logits_mean, depth_pred
        if return_uncertainty:
            return logits_mean, uncertainty
        if return_att:
            att_mean = att_samples.mean(dim=0)
            return logits_mean, att_mean
        return logits_mean

    def compute_loss(
        self,
        Y: torch.Tensor,
        images: Optional[torch.Tensor] = None,
        scales: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        depth: Optional[torch.Tensor] = None,
        depth_mask: Optional[torch.Tensor] = None,
        contrastive_patient: Optional[torch.Tensor] = None,
        contrastive_exam: Optional[torch.Tensor] = None,
        domain: Optional[torch.Tensor] = None,
        sample_weight: Optional[torch.Tensor] = None,
        is_synthetic: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if _is_batch_dict(Y):
            batch = Y
            Y = batch["Y"]
            images = batch["images"]
            scales = batch["scales"]
            mask = batch.get("mask")
            depth = batch.get("depth")
            depth_mask = batch.get("depth_mask")
            contrastive_patient = batch.get("contrastive_patient")
            contrastive_exam = batch.get("contrastive_exam")
            domain = batch.get("domain")
            sample_weight = batch.get("sample_weight")
            is_synthetic = batch.get("is_synthetic", is_synthetic)
        if images is None or scales is None:
            raise ValueError(f"{self.__class__.__name__}.compute_loss requires images and scales")
        encoder_out = self._encode_instances(images, scales, mask)
        embeds, aux = unpack_encoder_output(encoder_out)
        instance_features = append_aux_features(embeds, aux)

        att_inputs = torch.sigmoid(self.att_fc(instance_features)).float()
        gp_out = self.gp_attention(att_inputs, mask)
        att_samples = gp_out["att_samples"]
        kl = gp_out["kl"]

        logits_samples = []
        bag_embeds = []
        for s in range(att_samples.size(0)):
            bag_embed = self._aggregate_bag(att_samples[s], instance_features)
            bag_embeds.append(bag_embed)
            logits_samples.append(self.classifier(bag_embed))
        logits_samples = torch.stack(logits_samples, dim=0)

        if self.num_classes == 2:
            target = Y.view(1, -1).expand_as(logits_samples.squeeze(-1))
            ce_loss = _weighted_hard_bce_with_logits(
                logits_samples.squeeze(-1).float(),
                target.float(),
                gamma=self.hard_sample_gamma,
                min_weight=self.hard_sample_min_weight,
                sample_weight=sample_weight,
                class_weights=getattr(self, "classification_class_weights", None),
            )
        elif self.num_classes > 2:
            target = Y.long()
            target_rep = target.unsqueeze(0).expand(logits_samples.size(0), -1)
            ce_loss = self.criterion(logits_samples.view(-1, self.num_classes), target_rep.reshape(-1))
        else:
            target = Y.view(1, -1).expand_as(logits_samples.squeeze(-1))
            ce_loss = _weighted_hard_bce_with_logits(
                logits_samples.squeeze(-1).float(),
                target.float(),
                sample_weight=sample_weight,
                class_weights=getattr(self, "classification_class_weights", None),
            )

        kl_term = (self.kl_factor / self.num_training_points) * kl
        total_loss = ce_loss + kl_term
        losses = {"loss": total_loss, "ce": ce_loss, "kl": kl_term}
        if self.depth_loss_weight > 0.0:
            depth_samples = self.depth_head(torch.stack(bag_embeds, dim=0)).squeeze(-1)
            depth_pred = depth_samples.mean(dim=0)
            depth_loss = _masked_depth_loss(depth_pred, depth, depth_mask, self.depth_loss_fn)
            if depth_loss is not None:
                weighted_depth_loss = depth_loss * self.depth_loss_weight
                losses["depth_loss"] = weighted_depth_loss
                losses["loss"] = losses["loss"] + weighted_depth_loss
        contrastive_features = (
            self.contrastive_projector(instance_features)
            if self.contrastive_loss_weight > 0.0
            else instance_features
        )
        _append_contrastive_loss(
            losses,
            "loss",
            contrastive_features,
            images,
            mask,
            att_samples.mean(dim=0),
            getattr(self.gp_attention, "post_activation", "softmax") == "softmax",
            contrastive_patient,
            contrastive_exam,
            self.contrastive_loss_weight,
            self.contrastive_topk,
            self.contrastive_similarity,
            self.contrastive_temperature,
            getattr(self, "contrastive_pair_buffer", None),
            getattr(self, "contrastive_pair_max", 8),
        )
        domain_bag_features = torch.stack(bag_embeds, dim=0).mean(dim=0)
        _append_domain_adversarial_loss(
            losses,
            "loss",
            domain_bag_features,
            domain,
            self.domain_head,
            self.domain_adversarial_weight,
        )
        _append_instance_domain_adversarial_loss(
            losses,
            "loss",
            instance_features,
            domain,
            self.instance_domain_head,
            self.instance_domain_adversarial_weight,
            mask,
        )
        if self.synthetic_domain_adversarial_weight > 0.0 and is_synthetic is not None:
            losses[SYNTHETIC_DOMAIN_ADV_PAYLOAD_KEY] = (
                instance_features,
                Y,
                is_synthetic,
                mask,
                self.synthetic_domain_head,
                self.synthetic_domain_adversarial_weight,
            )

        logits_mean = logits_samples.mean(dim=0)
        if self.num_classes == 2:
            logits_mean = logits_mean.squeeze(-1)
        timepoint_samples = self.timepoint_head(torch.stack(bag_embeds, dim=0)).squeeze(-1)
        timepoint_logits = timepoint_samples.mean(dim=0)
        return (logits_mean, timepoint_logits), losses

    def predict(
        self,
        images: torch.Tensor,
        scales: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_inst_pred: bool = False,
        **kwargs,
    ):
        logits, att_mean = self.forward(images, scales, mask=mask, return_att=True, **kwargs)
        if return_inst_pred:
            return logits, att_mean
        return logits
