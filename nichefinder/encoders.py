"""Instance encoders used to embed ultrasound images."""

import os
import torch
import torch.nn as nn
from torchvision.models import EfficientNet_V2_S_Weights, efficientnet_v2_s
from typing import Optional, Union, Dict, Tuple, Any
from torch.nn.modules.batchnorm import _BatchNorm


class EfficientNetInstanceEncoder(nn.Module):
    def __init__(
        self,
        embed_dim: int = 32,
        dropout: float = 0.1,
        trainable_blocks: int = 2,
        checkpoint_path: Optional[str] = None,
        map_location: Union[str, torch.device] = "cuda" if torch.cuda.is_available() else "cpu",
        strict: bool = False,
    ):
        super().__init__()
        weights = EfficientNet_V2_S_Weights.IMAGENET1K_V1
        base_model = efficientnet_v2_s(weights=weights)

        self.features = base_model.features
        if checkpoint_path:
            self._load_encoder_checkpoint(self.features, checkpoint_path, map_location, strict)

        feat_dim = base_model.classifier[1].in_features
        print(f"Feature dimension: {feat_dim}")
        self.pool = nn.AdaptiveAvgPool2d(1)
        proj_layers = nn.Sequential(nn.Linear(feat_dim + 1, embed_dim))
        if dropout > 0:
            proj_layers.append(nn.Dropout(dropout))
        self.project = nn.Sequential(*proj_layers)            
        self.out_channels = int(embed_dim)
        self._freeze_backbone(trainable_blocks)
        self._features_trainable = any(param.requires_grad for param in self.features.parameters())
        self.distance_dim = 0
        self._set_frozen_batchnorm_eval()

    def _freeze_backbone(self, trainable_blocks: int):
        for param in self.features.parameters():
            param.requires_grad = False
        if trainable_blocks <= 0:
            return
        blocks = list(self.features.children())
        trainable_blocks = min(trainable_blocks, len(blocks))
        for block in blocks[-trainable_blocks:]:
            for param in block.parameters():
                param.requires_grad = True

    def _set_frozen_batchnorm_eval(self) -> None:
        for module in self.features.modules():
            if isinstance(module, _BatchNorm) and not any(
                param.requires_grad for param in module.parameters(recurse=False)
            ):
                module.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self._set_frozen_batchnorm_eval()
        return self


    @staticmethod
    def _load_encoder_checkpoint(
        features: nn.Module,
        checkpoint_path: str,
        map_location: Union[str, torch.device],
        strict: bool,
    ) -> None:
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=map_location)
        state_dict = None
        if isinstance(checkpoint, dict):
            for key in ("model_state_dict", "encoder_state_dict", "state_dict"):
                candidate = checkpoint.get(key)
                if isinstance(candidate, dict):
                    state_dict = candidate
                    break
            if state_dict is None and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
                state_dict = checkpoint
        else:
            state_dict = checkpoint

        if state_dict is None:
            raise KeyError("Checkpoint missing usable state dict entries")

        normalized_state = {}
        for raw_key, value in state_dict.items():
            if not isinstance(value, torch.Tensor):
                continue
            key = raw_key
            if key.startswith("module."):
                key = key[len("module."):]
            if key.startswith("encoder_conv."):
                key = key[len("encoder_conv."):]
                key = f"features.{key}"
            elif key.startswith("encoder_features."):
                key = key[len("encoder_features."):]
                key = f"features.{key}"
            elif key.startswith("encoder."):
                key = key[len("encoder."):]
                key = f"features.{key}"
            elif key.startswith("model."):
                key = key[len("model."):]
            normalized_state[key] = value

        target_state = features.state_dict()
        filtered_state = {k: v for k, v in normalized_state.items() if k in target_state}
        if not filtered_state:
            raise RuntimeError("No matching encoder keys found when loading EfficientNet checkpoint")

        load_status = features.load_state_dict(filtered_state, strict=False)
        missing = list(getattr(load_status, "missing_keys", []))
        unexpected = list(getattr(load_status, "unexpected_keys", []))
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"Checkpoint load mismatch for EfficientNet encoder. Missing keys: {missing}, unexpected keys: {unexpected}"
            )

    def forward(
        self,
        images: torch.Tensor,
        scales: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if images.dim() != 5:
            raise ValueError(f"Expected images shape (B, N, C, H, W), got {images.shape}")
        if scales.dim() != 3:
            raise ValueError(f"Expected scales shape (B, N, 1), got {scales.shape}")

        batch_size, bag_size, channels, height, width = images.shape
        flat_images = images.view(batch_size * bag_size, channels, height, width)
        if not self._features_trainable:
            self.features.eval()
        elif self.training:
            self._set_frozen_batchnorm_eval()
        flat_scales = scales.view(batch_size * bag_size, 1)

        valid_flat = None
        if mask is not None:
            valid_mask = mask
            if valid_mask.dim() == 3 and valid_mask.size(-1) == 1:
                valid_mask = valid_mask.squeeze(-1)
            if valid_mask.dim() != 2:
                raise ValueError(f"Mask shape must be (batch, bag) or (batch, bag, 1); got {tuple(mask.shape)}")
            valid_flat = valid_mask.reshape(-1).to(device=images.device, dtype=torch.bool)
            if not valid_flat.any():
                return images.new_zeros(batch_size, bag_size, self.out_channels)

        if valid_flat is not None and valid_flat.any() and not valid_flat.all():
            encode_images = flat_images[valid_flat]
            encode_scales = flat_scales[valid_flat]
        else:
            encode_images = flat_images
            encode_scales = flat_scales

        feats = self.features(encode_images)
        feats = self.pool(feats).view(feats.size(0), -1)
        feats = torch.cat([feats, encode_scales], dim=1)
        encoded = self.project(feats)

        if valid_flat is not None and valid_flat.any() and not valid_flat.all():
            flat_embeds = encoded.new_zeros(batch_size * bag_size, encoded.size(-1))
            flat_embeds[valid_flat] = encoded
        else:
            flat_embeds = encoded

        embeds = flat_embeds.view(batch_size, bag_size, -1)
        return embeds


class DINOv3InstanceEncoder(nn.Module):
    """Completely frozen DINOv3 ViT-L/16 instance encoder using CLS features."""

    DEFAULT_WEIGHTS_PATH = "/loctmp/kam39793/data/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"

    def __init__(
        self,
        weights_path: Optional[str] = None,
        source_dir: Optional[str] = None,
        unfrozen_blocks: int = 0,
        map_location: Union[str, torch.device] = "cpu",
        **_kwargs,
    ) -> None:
        super().__init__()
        script_dir = os.path.dirname(os.path.abspath(__file__))
        default_source_dir = os.path.join(script_dir, "dinov3")
        self.source_dir = source_dir or (default_source_dir if os.path.isdir(default_source_dir) else "dinov3")
        self.weights_path = weights_path or self.DEFAULT_WEIGHTS_PATH
        if not os.path.isfile(self.weights_path):
            local_candidate = os.path.join(script_dir, os.path.basename(self.weights_path))
            data_candidate = os.path.join(script_dir, "data", os.path.basename(self.weights_path))
            for candidate in (local_candidate, data_candidate):
                if os.path.isfile(candidate):
                    self.weights_path = candidate
                    break
            else:
                raise FileNotFoundError(
                    "DINOv3 weights not found. Pass --encoder-kwargs "
                    f"'{{\"weights_path\": \"/path/to/{os.path.basename(self.DEFAULT_WEIGHTS_PATH)}\"}}' "
                    f"or place the file at {self.DEFAULT_WEIGHTS_PATH}"
                )

        print(f"Using frozen DINOv3 ViT-L/16 encoder from {self.weights_path}")
        self.backbone = torch.hub.load(
            self.source_dir,
            "dinov3_vitl16",
            source="local",
            weights=self.weights_path,
            pretrained=True,
        )
        self.backbone.eval()
        if unfrozen_blocks > 0:
            for param in self.backbone.parameters():
                param.requires_grad = False
        else:
            for param in self.backbone.parameters():
                param.requires_grad = False
        if unfrozen_blocks > 0:
            blocks = list(self.backbone.blocks.children())
            unfrozen_blocks = min(unfrozen_blocks, len(blocks))
            for block in blocks[-unfrozen_blocks:]:
                for param in block.parameters():
                    param.requires_grad = True

        self.out_channels = 1024
        self.distance_dim = 0
        self.frozen_no_save = True

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(
        self,
        images: torch.Tensor,
        scales: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if images.dim() != 5:
            raise ValueError(f"Expected images shape (B, N, C, H, W), got {images.shape}")
        if scales.dim() != 3:
            raise ValueError(f"Expected scales shape (B, N, 1), got {scales.shape}")

        batch_size, bag_size, channels, height, width = images.shape
        flat_images = images.view(batch_size * bag_size, channels, height, width)
        valid_flat = None
        if mask is not None:
            valid_mask = mask
            if valid_mask.dim() == 3 and valid_mask.size(-1) == 1:
                valid_mask = valid_mask.squeeze(-1)
            if valid_mask.dim() != 2:
                raise ValueError(f"Mask shape must be (batch, bag) or (batch, bag, 1); got {tuple(mask.shape)}")
            valid_flat = valid_mask.reshape(-1).to(device=images.device, dtype=torch.bool)
            if not valid_flat.any():
                return images.new_zeros(batch_size, bag_size, self.out_channels)

        encode_images = flat_images[valid_flat] if valid_flat is not None and not valid_flat.all() else flat_images
        self.backbone.eval()
        with torch.no_grad():
            features = self.backbone.forward_features(encode_images)
            if isinstance(features, dict) and "x_norm_clstoken" in features:
                encoded = features["x_norm_clstoken"]
            elif isinstance(features, dict) and "x_norm_cls_token" in features:
                encoded = features["x_norm_cls_token"]
            elif isinstance(features, dict) and "x_norm_patchtokens" in features:
                encoded = features["x_norm_patchtokens"].mean(dim=1)
            else:
                raise RuntimeError(f"Unexpected DINOv3 feature output: {type(features)}")
            encoded = encoded.float()

        if valid_flat is not None and not valid_flat.all():
            flat_embeds = encoded.new_zeros(batch_size * bag_size, encoded.size(-1))
            flat_embeds[valid_flat] = encoded
        else:
            flat_embeds = encoded
        return flat_embeds.view(batch_size, bag_size, -1)


def _build_instance_encoder(
    encoder_type: str,
    embed_dim: int,
    dropout: float,
    encoder_kwargs: Optional[dict] = None,
) -> nn.Module:
    encoder_kwargs = encoder_kwargs or {}
    encoder_key = str(encoder_type).lower()
    if encoder_key in {"efficientnet", "efficientnet_v2", "effnet"}:
        print("Using EfficientNet Instance Encoder")
        return EfficientNetInstanceEncoder(embed_dim=embed_dim, dropout=dropout, **encoder_kwargs)
    if encoder_key in {"dinov3", "dino_v3", "dinov3_vitl16", "dinov3_vit_l16"}:
        return DINOv3InstanceEncoder(**encoder_kwargs)
    raise ValueError(f"Unsupported encoder_type '{encoder_type}'")
