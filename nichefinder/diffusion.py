"""Optional diffusion-based class balancing."""

import os
import io
import zipfile
import json
from pathlib import Path

import torch

from torch.utils.data import Dataset, DataLoader, Subset

import torch.nn as nn

import torch.nn.functional as F

from torchvision import transforms

import numpy as np

import cv2

import matplotlib.pyplot as plt

import random

import hashlib

from typing import Optional, Union, Dict, Tuple, Any

from PIL import Image, ImageFilter, ImageOps

from collections import defaultdict

from .config import DDPMScheduler, DEFAULT_DIFFUSION_BASE_MODEL, DEFAULT_DIFFUSION_CACHE_DIR, DEFAULT_DIFFUSION_PROMPT, DIFFUSERS_AVAILABLE, IMAGENET_MEAN, IMAGENET_STD, LoraConfig, PEFT_AVAILABLE, StableDiffusionPipeline, convert_state_dict_to_diffusers, get_peft_model_state_dict
from .visualization import _mean_pool_leave_one_out_scores, save_diffusion_embedding_projection
from .contrastive import unpack_encoder_output
from .models import ImageMeanPoolMILModel

from .data import UltrasoundDataset, _get_dataset_phase, _set_dataset_phase, build_exam_dataloader


def _resolve_diffusion_dtype(device: Union[str, torch.device]) -> torch.dtype:
    return torch.float32


def _imagenet_tensor_to_unit_tensor(image_tensor: torch.Tensor) -> torch.Tensor:
    img = image_tensor.detach().float().cpu()
    if img.dim() == 4:
        img = img[0]
    if img.dim() != 3:
        raise ValueError(f"Expected image tensor with shape (C, H, W), got {tuple(img.shape)}")
    if img.size(0) == 1:
        img = img.repeat(3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, dtype=img.dtype).view(-1, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=img.dtype).view(-1, 1, 1)
    return (img[:3] * std + mean).clamp(0.0, 1.0)


def _imagenet_tensor_to_sd_tensor(image_tensor: torch.Tensor, image_size: int) -> torch.Tensor:
    img = _imagenet_tensor_to_unit_tensor(image_tensor).unsqueeze(0)
    if img.shape[-2:] != (image_size, image_size):
        img = F.interpolate(img, size=(image_size, image_size), mode="bilinear", align_corners=False)
    return img.squeeze(0) * 2.0 - 1.0


def _pil_to_imagenet_tensor(image: Image.Image, size: Tuple[int, int] = (336, 336)) -> torch.Tensor:
    image = image.convert("RGB").resize(size, Image.BICUBIC)
    tensor = transforms.ToTensor()(image)
    return transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)(tensor)


def _scan_mask_from_imagenet_tensor(image_tensor: torch.Tensor) -> Optional[np.ndarray]:
    """Recover a usable ultrasound fan mask from a cached real-image tensor."""
    unit_image = _imagenet_tensor_to_unit_tensor(image_tensor)
    rgb = (
        unit_image.permute(1, 2, 0).numpy() * 255.0
    ).round().clip(0, 255).astype(np.uint8)
    mask = UltrasoundDataset.create_scan_mask(rgb)
    mask_fraction = float(mask.mean())
    if mask_fraction < 0.05 or mask_fraction > 0.95:
        return None
    return mask.astype(np.uint8)


def _detect_synthetic_ultrasound_fan(rgb: np.ndarray) -> Optional[np.ndarray]:
    """Detect the textured ultrasound fan while rejecting smooth generated background."""
    if rgb.ndim != 3 or rgb.size == 0:
        return None

    height, width = rgb.shape[:2]
    short_side = min(height, width)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    fine_sigma = max(1.2, short_side / 180.0)
    local_mean = cv2.GaussianBlur(gray, (0, 0), sigmaX=fine_sigma)
    detail = np.abs(gray - local_mean)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(grad_x, grad_y)
    texture = detail + 0.20 * gradient
    texture = cv2.GaussianBlur(texture, (0, 0), sigmaX=max(1.5, short_side / 120.0))

    border = max(4, short_side // 32)
    border_texture = np.concatenate(
        [
            texture[:border].reshape(-1),
            texture[-border:].reshape(-1),
            texture[:, :border].reshape(-1),
            texture[:, -border:].reshape(-1),
        ]
    )
    texture_threshold = max(
        2.0,
        float(np.percentile(border_texture, 75)) * 1.50,
        float(np.percentile(texture, 58)),
    )
    candidate = (texture > texture_threshold).astype(np.uint8)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel_open)
    close_size = max(15, (short_side // 18) | 1)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel_close)
    candidate = UltrasoundDataset._largest_connected_component(candidate)

    contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 0.02 * height * width:
        return None

    hull = cv2.convexHull(contour)
    fan_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(fan_mask, hull, 1)
    dilate_size = max(5, (short_side // 96) | 1)
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
    fan_mask = cv2.dilate(fan_mask, kernel_dilate, iterations=1)
    fan_mask = UltrasoundDataset._fill_binary_holes(fan_mask)

    mask_fraction = float(fan_mask.mean())
    if mask_fraction < 0.08 or mask_fraction > 0.92:
        return None
    return fan_mask > 0


def _remove_border_connected_synthetic_background(rgb: np.ndarray, scan_mask: np.ndarray) -> np.ndarray:
    """Remove smooth generated background regions that leak inside the fan mask."""
    if rgb.ndim != 3 or rgb.size == 0:
        return scan_mask

    height, width = rgb.shape[:2]
    if scan_mask.shape != (height, width):
        scan_mask = cv2.resize(
            scan_mask.astype(np.uint8),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        ) > 0
    else:
        scan_mask = scan_mask.astype(bool)

    short_side = min(height, width)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    local_mean = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(1.2, short_side / 180.0))
    detail = np.abs(gray - local_mean)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    texture = cv2.GaussianBlur(
        detail + 0.15 * cv2.magnitude(grad_x, grad_y),
        (0, 0),
        sigmaX=max(1.5, short_side / 120.0),
    )

    border = max(4, short_side // 32)
    border_gray = np.concatenate(
        [
            gray[:border].reshape(-1),
            gray[-border:].reshape(-1),
            gray[:, :border].reshape(-1),
            gray[:, -border:].reshape(-1),
        ]
    )
    border_texture = np.concatenate(
        [
            texture[:border].reshape(-1),
            texture[-border:].reshape(-1),
            texture[:, :border].reshape(-1),
            texture[:, -border:].reshape(-1),
        ]
    )

    bg_gray = float(np.median(border_gray))
    smooth_threshold = max(
        3.0,
        float(np.percentile(border_texture, 85)) * 1.25,
        float(np.percentile(texture, 35)),
    )
    bg_delta = np.abs(gray - bg_gray)
    bg_delta_threshold = float(
        np.clip(np.percentile(np.abs(border_gray - bg_gray), 95) + 12.0, 16.0, 70.0)
    )
    bright_smooth = (gray > 185.0) & (texture < smooth_threshold * 2.0)
    background_like = (
        (texture < smooth_threshold)
        | ((bg_delta < bg_delta_threshold) & (texture < smooth_threshold * 1.8))
        | bright_smooth
    )

    flood_source = background_like.astype(np.uint8)
    flood = flood_source.copy()
    flood_mask = np.zeros((height + 2, width + 2), dtype=np.uint8)
    for x in range(width):
        if flood[0, x] == 1:
            cv2.floodFill(flood, flood_mask, (x, 0), 2)
        if flood[height - 1, x] == 1:
            cv2.floodFill(flood, flood_mask, (x, height - 1), 2)
    for y in range(height):
        if flood[y, 0] == 1:
            cv2.floodFill(flood, flood_mask, (0, y), 2)
        if flood[y, width - 1] == 1:
            cv2.floodFill(flood, flood_mask, (width - 1, y), 2)

    border_connected_background = flood == 2
    protected_core = scan_mask & (texture > max(smooth_threshold * 1.35, float(np.percentile(texture[scan_mask], 45)) if scan_mask.any() else smooth_threshold))
    border_connected_background[protected_core] = False

    refined = scan_mask & ~border_connected_background
    if float(refined.mean()) < 0.05:
        return scan_mask

    close_size = max(9, (short_side // 64) | 1)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    refined = cv2.morphologyEx(refined.astype(np.uint8), cv2.MORPH_CLOSE, kernel_close) > 0
    return refined


def _blacken_synthetic_ultrasound_background(
    image: Image.Image,
    reference_mask: Optional[np.ndarray] = None,
) -> Image.Image:
    """Force pixels outside the generated or reference ultrasound fan to black."""
    rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    if rgb.ndim != 3 or rgb.size == 0:
        return image

    height, width = rgb.shape[:2]

    generated_fan = _detect_synthetic_ultrasound_fan(rgb)
    if generated_fan is not None:
        generated_fan = _remove_border_connected_synthetic_background(rgb, generated_fan)
        filtered = rgb.copy()
        filtered[~generated_fan] = 0
        return Image.fromarray(filtered, mode="RGB")

    if reference_mask is not None:
        reference = np.asarray(reference_mask)
        if reference.ndim == 3:
            reference = reference[..., 0]
        reference = cv2.resize(
            (reference > 0).astype(np.uint8),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )
        reference = UltrasoundDataset._largest_connected_component(reference)
        reference = UltrasoundDataset._fill_binary_holes(reference)
        allowance_size = max(3, ((min(height, width) // 96) * 2 + 1))
        allowance_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (allowance_size, allowance_size),
        )
        reference = cv2.dilate(reference, allowance_kernel, iterations=1) > 0
        reference_fraction = float(reference.mean())
        if 0.05 <= reference_fraction <= 0.95:
            reference = _remove_border_connected_synthetic_background(rgb, reference)
            filtered = rgb.copy()
            filtered[~reference] = 0
            return Image.fromarray(filtered, mode="RGB")

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    border = max(4, min(height, width) // 32)
    border_pixels = np.concatenate(
        [
            rgb[:border].reshape(-1, 3),
            rgb[-border:].reshape(-1, 3),
            rgb[:, :border].reshape(-1, 3),
            rgb[:, -border:].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    border_gray = np.concatenate(
        [
            gray[:border].reshape(-1),
            gray[-border:].reshape(-1),
            gray[:, :border].reshape(-1),
            gray[:, -border:].reshape(-1),
        ],
        axis=0,
    ).astype(np.float32)

    background_rgb = np.median(border_pixels, axis=0)
    rgb_dist = np.linalg.norm(rgb.astype(np.float32) - background_rgb.reshape(1, 1, 3), axis=-1)
    border_dist = np.linalg.norm(border_pixels - background_rgb.reshape(1, 3), axis=-1)
    rgb_threshold = float(np.clip(np.percentile(border_dist, 95) + 12.0, 18.0, 65.0))

    background_gray = float(np.median(border_gray))
    gray_delta = np.abs(gray.astype(np.float32) - background_gray)
    gray_threshold = float(np.clip(np.percentile(np.abs(border_gray - background_gray), 95) + 8.0, 10.0, 45.0))

    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(2.0, min(height, width) / 72.0))
    local_contrast = cv2.absdiff(gray, blur)
    texture_threshold = float(np.clip(np.percentile(local_contrast, 72), 5.0, 28.0))

    candidate = (
        (rgb_dist > rgb_threshold)
        | (gray_delta > gray_threshold)
        | ((local_contrast.astype(np.float32) > texture_threshold) & (gray_delta > gray_threshold * 0.55))
    ).astype(np.uint8)

    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel_small)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    if num_labels > 1:
        border_labels = np.unique(
            np.concatenate(
                [
                    labels[:border].reshape(-1),
                    labels[-border:].reshape(-1),
                    labels[:, :border].reshape(-1),
                    labels[:, -border:].reshape(-1),
                ]
            )
        )
        border_touching = np.isin(labels, border_labels)
        non_border_candidate = candidate.copy()
        non_border_candidate[border_touching] = 0
        if float(non_border_candidate.mean()) > 0.025:
            candidate = non_border_candidate

    close_size = max(21, (min(height, width) // 9) | 1)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel_close)
    candidate = UltrasoundDataset._largest_connected_component(candidate)
    candidate = UltrasoundDataset._fill_binary_holes(candidate)

    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    scan_mask = cv2.dilate(candidate.astype(np.uint8), kernel_dilate, iterations=1) > 0
    mask_fraction = float(scan_mask.mean())
    if mask_fraction < 0.05 or mask_fraction > 0.95:
        return image.convert("RGB")

    filtered = rgb.copy()
    scan_mask = _remove_border_connected_synthetic_background(rgb, scan_mask)
    filtered[~scan_mask] = 0
    return Image.fromarray(filtered, mode="RGB")


def _save_generated_epoch_images(
    images: list[Image.Image],
    output_dir: str,
    epoch: int,
) -> None:
    if not images:
        return
    epoch_dir = os.path.join(output_dir, f"epoch_{epoch:03d}")
    os.makedirs(epoch_dir, exist_ok=True)
    for idx, image in enumerate(images[:4], start=1):
        ImageOps.flip(image).save(os.path.join(epoch_dir, f"generated_epoch_{epoch:03d}_{idx}.png"))

    cols = 4
    fig, axes = plt.subplots(1, cols, figsize=(cols * 3, 3))
    axes_arr = np.array(axes, dtype=object).reshape(-1)
    for ax in axes_arr:
        ax.axis("off")
    for ax, image in zip(axes_arr, images[:4]):
        ax.imshow(np.flipud(np.asarray(image)))
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(os.path.join(epoch_dir, f"generated_epoch_{epoch:03d}_grid.png"), dpi=200)
    plt.close(fig)


def save_mil_embedding_projection(
    model: nn.Module,
    real_dataset: Dataset,
    synthetic_items: list[dict[str, Any]],
    *,
    device: torch.device,
    output_path: str,
    test_dataset: Optional[Dataset] = None,
    generated_exam_images: Optional[Dict[str, list[bytes]]] = None,
) -> None:
    """Encode all valid instances of both classes across training and testing."""
    if not synthetic_items and len(real_dataset) == 0 and (test_dataset is None or len(test_dataset) == 0):
        return
    wrapped_model = getattr(model, "model", model)
    encoder = wrapped_model.encoder
    attention_fn = getattr(wrapped_model, "instance_attention_weights", None)
    modes = [(module, module.training) for module in wrapped_model.modules()]

    def real_exam_id(dataset, index):
        if isinstance(dataset, torch.utils.data.Subset):
            return real_exam_id(dataset.dataset, int(dataset.indices[index]))
        if isinstance(dataset, torch.utils.data.ConcatDataset):
            for child in dataset.datasets:
                if index < len(child):
                    return real_exam_id(child, index)
                index -= len(child)
        if hasattr(dataset, "exam_ids"):
            return str(dataset.exam_ids[index])
        return f"real_exam_{index:06d}"

    def real_items(dataset):
        for index in range(len(dataset)):
            item = dataset[index]
            yield index, item.get("exam_id", real_exam_id(dataset, index)), item

    def encode(items, compute_attention=False):
        vectors = []
        metadata = []
        for dataset_index, exam_id, item in items:
            label = int(float(torch.as_tensor(item["Y"]).item()))
            if label not in (0, 1):
                raise ValueError(f"Expected binary label for exam {exam_id}, got {label}")
            images = item["images"]
            scales = item["scales"]
            image_indices = torch.arange(len(images))
            mask = item.get("mask")
            if mask is not None:
                valid = mask.reshape(-1).bool()
                images, scales = images[valid], scales[valid]
                image_indices = image_indices[valid]
            exam_vectors = []
            exam_aux = {}
            # Limit GPU memory, without limiting the number of plotted images.
            for start in range(0, len(images), 16):
                image_batch = images[start:start + 16].to(device).unsqueeze(0)
                scale_batch = scales[start:start + 16].to(device).unsqueeze(0)
                embeddings, aux = unpack_encoder_output(encoder(image_batch, scale_batch))
                chunk_vectors = embeddings[0].detach().float().cpu()
                vectors.append(chunk_vectors)
                exam_vectors.append(chunk_vectors)
                if compute_attention and attention_fn is not None:
                    for key, value in aux.items():
                        exam_aux.setdefault(key, []).append(value.detach().cpu())
            weights = None
            if compute_attention and attention_fn is not None and exam_vectors:
                # Normalize attention across the complete exam, not encoder chunks.
                exam_embeddings = torch.cat(exam_vectors, dim=0).unsqueeze(0).to(device)
                combined_aux = {key: torch.cat(chunks, dim=1).to(device) for key, chunks in exam_aux.items()}
                weights = attention_fn(exam_embeddings, combined_aux)
                if weights is not None:
                    weights = weights.detach().float().cpu().reshape(-1)
                    if len(weights) != len(image_indices):
                        raise ValueError("Attention weights do not match the exam's valid images.")
            metadata.extend({
                "exam_id": str(exam_id), "dataset_index": dataset_index,
                "image_number": image_index + 1, "label": label,
                **({"attention_weight": float(weights[position])} if weights is not None else {}),
            } for position, image_index in enumerate(image_indices.tolist()))
        return (torch.cat(vectors, dim=0) if vectors else None), metadata

    previous_phase = _get_dataset_phase(real_dataset)
    previous_test_phase = _get_dataset_phase(test_dataset) if test_dataset is not None else None
    _set_dataset_phase(real_dataset, "eval")
    if test_dataset is not None:
        _set_dataset_phase(test_dataset, "eval")
    wrapped_model.eval()
    try:
        with torch.no_grad():
            real_embeddings, real_metadata = encode(real_items(real_dataset), compute_attention=True)
            synthetic_embeddings, synthetic_metadata = encode(
                ((index, item.get("exam_id", f"synthetic_{index:06d}"), item)
                 for index, item in enumerate(synthetic_items)),
                compute_attention=True,
            )
            test_embeddings, test_metadata = (
                encode(real_items(test_dataset), compute_attention=True) if test_dataset is not None else (None, [])
            )
    finally:
        _set_dataset_phase(real_dataset, previous_phase)
        if test_dataset is not None:
            _set_dataset_phase(test_dataset, previous_test_phase)
        for module, training in modes:
            module.training = training
    if real_embeddings is None and synthetic_embeddings is None and test_embeddings is None:
        print("[diffusion] No valid instances for final embedding-space comparison")
        return
    reference_embeddings = next(value for value in (real_embeddings, synthetic_embeddings, test_embeddings) if value is not None)
    if real_embeddings is None:
        real_embeddings = reference_embeddings[:0]
    if synthetic_embeddings is None:
        synthetic_embeddings = reference_embeddings[:0]
    if test_dataset is not None and test_embeddings is None:
        test_embeddings = reference_embeddings[:0]
    real_attention = None
    if real_metadata and all("attention_weight" in item for item in real_metadata):
        real_attention = torch.tensor([item["attention_weight"] for item in real_metadata])
    loaded_real_index = None
    loaded_real_exam = None

    def load_real_image(embedding_index):
        nonlocal loaded_real_index, loaded_real_exam
        info = real_metadata[embedding_index]
        if loaded_real_index != info["dataset_index"]:
            loaded_real_exam = real_dataset[info["dataset_index"]]
            loaded_real_index = info["dataset_index"]
        return loaded_real_exam["images"][info["image_number"] - 1]

    def load_synthetic_image(embedding_index):
        info = synthetic_metadata[embedding_index]
        originals = (generated_exam_images or {}).get(info["exam_id"])
        if originals is not None:
            with Image.open(io.BytesIO(originals[info["image_number"] - 1])) as image:
                return image.convert("RGB")
        return synthetic_items[info["dataset_index"]]["images"][info["image_number"] - 1]

    try:
        # Reload matched real images using the same evaluation preprocessing as their embeddings.
        _set_dataset_phase(real_dataset, "eval")
        save_diffusion_embedding_projection(
            real_embeddings, synthetic_embeddings, output_path,
            real_metadata=real_metadata, synthetic_metadata=synthetic_metadata,
            real_attention=real_attention,
            real_image_loader=load_real_image, synthetic_image_loader=load_synthetic_image,
            test_embeddings=test_embeddings, test_metadata=test_metadata,
        )
        print(
            f"[diffusion] Saved final all-class embedding-space comparison "
            f"({len(real_embeddings)} real, {len(synthetic_embeddings)} synthetic images) to {output_path}"
        )
        print(f"[diffusion] Saved highlighted no-niche comparison to {os.path.splitext(output_path)[0]}_highlighted.png")
        if real_attention is not None:
            print(f"[diffusion] Saved real attention comparison to {os.path.splitext(output_path)[0]}_attention.png")
        else:
            print("[diffusion] Attention comparison skipped: no real attention weights available for this model.")
        print(f"[diffusion] Saved all-sample class/split and logarithmic attention plots to {os.path.splitext(output_path)[0]}_all_samples*.png")
        print(f"[diffusion] Saved nearest real image matches to {os.path.splitext(output_path)[0]}_nearest_real_matches.csv")
        if test_dataset is not None:
            print(
                f"[diffusion] Saved training/testing comparison "
                f"({len(real_embeddings)} real training/source, {len(test_embeddings)} real testing images) "
                f"to {os.path.splitext(output_path)[0]}_dataset_split.png"
            )
    except ValueError as exc:
        print(f"[diffusion] Could not generate final embedding-space comparison: {exc}")
    finally:
        _set_dataset_phase(real_dataset, previous_phase)


class DynamicSyntheticExamDataset(Dataset):
    """Mutable synthetic exam dataset refreshed by the diffusion/MIL epoch hook."""

    def __init__(self, items: Optional[list[dict[str, Any]]] = None):
        self.items: list[dict[str, Any]] = []
        self.exam_ids: list[str] = []
        self.exam_label_lookup: Dict[str, int] = {}
        self.exam_patient_lookup: Dict[str, str] = {}
        self.set_items(items or [])

    def set_items(self, items: list[dict[str, Any]]) -> None:
        self.items = list(items)
        self.exam_ids = []
        self.exam_label_lookup = {}
        self.exam_patient_lookup = {}
        for idx, item in enumerate(self.items):
            exam_id = str(item.get("exam_id", f"synthetic_{idx:06d}"))
            item["exam_id"] = exam_id
            self.exam_ids.append(exam_id)
            label = int(float(item.get("Y", 0.0)))
            self.exam_label_lookup[exam_id] = label
            self.exam_patient_lookup[exam_id] = str(item.get("patient_id", f"synthetic_patient_{idx:06d}"))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = dict(self.items[int(index)])
        exam_id = str(item.get("exam_id", f"synthetic_{int(index):06d}"))
        images = item.get("images")
        if torch.is_tensor(images) and "raw_scales" not in item:
            item["raw_scales"] = torch.ones((images.size(0), 1), dtype=torch.float32, device=images.device)
        label_tensor = torch.as_tensor(item.get("Y", 0.0), dtype=torch.float32).view(())
        if "Y" not in item:
            item["Y"] = label_tensor
        if "classification_target" not in item:
            item["classification_target"] = label_tensor.clone()
        if "classification_mask" not in item:
            item["classification_mask"] = torch.tensor(1.0, dtype=torch.float32)
        if "borderline_depth" not in item:
            item["borderline_depth"] = torch.tensor(0.0, dtype=torch.float32)
        if "label_uncertainty" not in item:
            item["label_uncertainty"] = torch.tensor(0.0, dtype=torch.float32)
        if "label_disagreement_entropy" not in item:
            item["label_disagreement_entropy"] = torch.tensor(0.0, dtype=torch.float32)
        if "timepoint_Y" not in item:
            item["timepoint_Y"] = torch.tensor(0.0, dtype=torch.float32)
        if "timepoint_mask" not in item:
            item["timepoint_mask"] = torch.tensor(0.0, dtype=torch.float32)
        if "contrastive_patient" not in item:
            item["contrastive_patient"] = torch.tensor([self.get_exam_patient_code(exam_id)], dtype=torch.long)
        if "contrastive_exam" not in item:
            item["contrastive_exam"] = torch.tensor([self.get_exam_code(exam_id)], dtype=torch.long)
        if "domain" not in item:
            item["domain"] = torch.tensor(0.0, dtype=torch.float32)
        item["is_synthetic"] = torch.tensor(1.0, dtype=torch.float32)
        if "sample_weight" not in item:
            item["sample_weight"] = torch.tensor(1.0, dtype=torch.float32)
        if "uncertainty_weight" not in item:
            item["uncertainty_weight"] = torch.tensor(1.0, dtype=torch.float32)
        item.pop("exam_id", None)
        item.pop("patient_id", None)
        return item

    def get_exam_label(self, exam_id):
        return self.exam_label_lookup.get(str(exam_id), 0)

    def get_exam_patient_code(self, exam_id) -> int:
        patient_id = self.exam_patient_lookup.get(str(exam_id), str(exam_id))
        digest = hashlib.blake2b(str(patient_id).encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, byteorder="big", signed=False) & ((1 << 63) - 1)

    def get_exam_patient_code_by_index(self, index: int) -> int:
        return self.get_exam_patient_code(self.exam_ids[int(index)])

    def get_exam_code(self, exam_id) -> int:
        digest = hashlib.blake2b(str(exam_id).encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, byteorder="big", signed=False) & ((1 << 63) - 1)

    @staticmethod
    def hash_code(value: str) -> int:
        digest = hashlib.blake2b(str(value).encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, byteorder="big", signed=False) & ((1 << 63) - 1)


class StableDiffusionMILBalancer:
    """Train SD1.5 LoRA on high-impact MIL instances and synthesize minority bags."""

    def __init__(
        self,
        device: Union[str, torch.device],
        output_dir: str,
        base_model: str = DEFAULT_DIFFUSION_BASE_MODEL,
        prompt: str = DEFAULT_DIFFUSION_PROMPT,
        cache_dir: str = DEFAULT_DIFFUSION_CACHE_DIR,
        resume_lora_path: Optional[str] = None,
        save_lora_dir: Optional[str] = None,
        refresh_interval: int = 10,
        top_instances_per_class: int = 64,
        train_steps_per_epoch: int = 25,
        train_batch_size: int = 1,
        learning_rate: float = 1e-4,
        image_size: int = 256,
        inference_steps: int = 40,
        guidance_scale: float = 7.0,
        lora_rank: int = 4,
        lora_alpha: int = 4,
        synthetic_instances_per_exam: int = 4,
        generate_per_epoch: int = 4,
        random_seed: int = 42,
        postprocess_images: bool = True,
    ) -> None:
        if not DIFFUSERS_AVAILABLE or not PEFT_AVAILABLE:
            raise ImportError("Diffusion balancing requires diffusers and peft to be installed.")
        self.device = device if isinstance(device, torch.device) else torch.device(device)
        self.output_dir = output_dir
        self.base_model = base_model
        self.prompt = prompt
        self.cache_dir = cache_dir
        self.resume_lora_path = resume_lora_path
        self.save_lora_dir = save_lora_dir or os.path.join(output_dir, "lora")
        self.refresh_interval = max(1, int(refresh_interval))
        self.top_instances_per_class = max(1, int(top_instances_per_class))
        self.train_steps_per_epoch = max(0, int(train_steps_per_epoch))
        self.train_batch_size = max(1, int(train_batch_size))
        self.learning_rate = float(learning_rate)
        self.image_size = int(image_size)
        self.inference_steps = max(1, int(inference_steps))
        self.guidance_scale = float(guidance_scale)
        self.lora_rank = max(1, int(lora_rank))
        self.lora_alpha = max(1, int(lora_alpha))
        self.synthetic_instances_per_exam = max(1, int(synthetic_instances_per_exam))
        self.generate_per_epoch = max(4, int(generate_per_epoch))
        self.random_seed = int(random_seed)
        self.postprocess_images = bool(postprocess_images)
        self.pipe = None
        self.noise_scheduler = None
        self.optimizer = None
        self.trainable_params: list[torch.nn.Parameter] = []
        self.cached_candidates: Dict[int, list[dict[str, Any]]] = {}
        self.base_label_counts: Dict[int, int] = {}
        self.train_all_candidates = False
        self.global_step = 0
        self.last_epoch = 0
        self.last_generation_epoch: Optional[int] = None
        self.generated_exam_images: Dict[str, list[bytes]] = {}

    def _ensure_pipeline(self) -> None:
        if self.pipe is not None:
            return
        self.pipe = StableDiffusionPipeline.from_pretrained(
            self.base_model,
            safety_checker=None,
            torch_dtype=_resolve_diffusion_dtype(self.device),
            cache_dir=self.cache_dir or None,
        ).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        if self.resume_lora_path and os.path.exists(self.resume_lora_path):
            print(f"[diffusion] Loading existing LoRA weights from {self.resume_lora_path}")
            self.pipe.load_lora_weights(self.resume_lora_path)

        self.pipe.vae.requires_grad_(False)
        self.pipe.text_encoder.requires_grad_(False)
        self.pipe.unet.requires_grad_(False)
        self.pipe.unet.add_adapter(
            LoraConfig(
                r=self.lora_rank,
                lora_alpha=self.lora_alpha,
                init_lora_weights="gaussian",
                target_modules=["to_q", "to_k", "to_v", "to_out.0"],
            )
        )
        self.trainable_params = [p for p in self.pipe.unet.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.trainable_params, lr=self.learning_rate)
        self.noise_scheduler = DDPMScheduler.from_config(self.pipe.scheduler.config)
        print(f"[diffusion] Trainable SD1.5 LoRA parameters: {sum(p.numel() for p in self.trainable_params)}")

    @staticmethod
    def _prompt_for_label(base_prompt: str, label: int) -> str:
        class_text = "positive pre-operative niche" if int(label) == 1 else "negative post-operative or healthy"
        return f"{base_prompt}, {class_text}"

    def collect_top_attention_instances(
        self,
        model: nn.Module,
        exam_dataset: Dataset,
        label_counts: Dict[int, int],
        batch_size: int,
        num_workers: int,
        train_all_candidates: bool = False,
    ) -> Dict[int, list[dict[str, Any]]]:
        loader = build_exam_dataloader(
            exam_dataset,
            batch_size=max(1, int(batch_size)),
            shuffle=False,
            num_workers=num_workers,
        )
        wrapped_model = getattr(model, "model", model)
        mean_pool_model = type(wrapped_model) is ImageMeanPoolMILModel
        wrapped_model.eval()
        candidates: Dict[int, list[dict[str, Any]]] = defaultdict(list)
        previous_phase = _get_dataset_phase(exam_dataset)
        _set_dataset_phase(exam_dataset, "eval")
        try:
            with torch.no_grad():
                for batch in loader:
                    batch_dev = batch.to(self.device) if hasattr(batch, "to") else {
                        k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in batch.items()
                    }
                    if mean_pool_model:
                        att_scores = None
                    else:
                        pred_out = wrapped_model.predict(
                            images=batch_dev["images"],
                            scales=batch_dev["scales"],
                            mask=batch_dev.get("mask"),
                            raw_scales=batch_dev.get("raw_scales"),
                            return_inst_pred=True,
                        )
                        if isinstance(pred_out, tuple) and len(pred_out) >= 2:
                            att_scores = pred_out[1]
                        else:
                            att_scores = None
                        if att_scores is None:
                            att_scores = torch.ones(
                                batch_dev["images"].shape[:2],
                                device=self.device,
                                dtype=torch.float32,
                            )
                        if att_scores.dim() == 3 and att_scores.size(-1) == 1:
                            att_scores = att_scores.squeeze(-1)
                        att_scores = att_scores.detach().float().cpu()
                    images_cpu = batch["images"].detach().cpu()
                    scales_cpu = batch["scales"].detach().cpu()
                    raw_scales_cpu = batch.get("raw_scales")
                    raw_scales_cpu = raw_scales_cpu.detach().cpu() if torch.is_tensor(raw_scales_cpu) else None
                    labels_cpu = batch["Y"].detach().cpu().view(-1)
                    mask_cpu = batch.get("mask")
                    mask_cpu = mask_cpu.detach().cpu() if torch.is_tensor(mask_cpu) else None

                    for bag_idx in range(images_cpu.size(0)):
                        label = int(float(labels_cpu[bag_idx].item()))
                        valid_indices = torch.arange(images_cpu.size(1))
                        if mask_cpu is not None:
                            mask_flat = mask_cpu[bag_idx].view(-1).to(dtype=torch.bool)
                            valid_indices = torch.nonzero(mask_flat, as_tuple=False).view(-1)
                        if valid_indices.numel() == 0:
                            continue
                        if mean_pool_model:
                            scores = _mean_pool_leave_one_out_scores(
                                wrapped_model,
                                images_cpu[bag_idx],
                                scales_cpu[bag_idx],
                                mask_cpu[bag_idx] if mask_cpu is not None else None,
                                self.device,
                                target_sign=1.0 if label == 1 else -1.0,
                            )
                        else:
                            scores = att_scores[bag_idx].view(-1)
                        for inst_idx in valid_indices.tolist():
                            candidates[label].append(
                                {
                                    "score": float(scores[int(inst_idx)].item()) if int(inst_idx) < scores.numel() else 0.0,
                                    "image": images_cpu[bag_idx, int(inst_idx)].detach().clone(),
                                    "scale": scales_cpu[bag_idx, int(inst_idx)].detach().clone().float(),
                                    "raw_scale": (
                                        raw_scales_cpu[bag_idx, int(inst_idx)].detach().clone().float()
                                        if raw_scales_cpu is not None
                                        else torch.ones_like(scales_cpu[bag_idx, int(inst_idx)]).float()
                                    ),
                                }
                            )
        finally:
            _set_dataset_phase(exam_dataset, previous_phase)
        trimmed = {}
        for label, items in candidates.items():
            items = sorted(items, key=lambda item: item["score"], reverse=True)
            trimmed[int(label)] = items[: self.top_instances_per_class]
        self.cached_candidates = trimmed
        self.base_label_counts = {int(k): int(v) for k, v in label_counts.items()}
        self.train_all_candidates = bool(train_all_candidates)
        return trimmed

    def _training_candidates(self) -> list[dict[str, Any]]:
        if not self.cached_candidates:
            return []
        target = max(self.base_label_counts.values()) if self.base_label_counts else 0
        labels_with_deficit = {
            label for label, count in self.base_label_counts.items()
            if target > 0 and count < target
        }
        selected = []
        for label, items in self.cached_candidates.items():
            if self.train_all_candidates or not labels_with_deficit or label in labels_with_deficit:
                for item in items:
                    copied = dict(item)
                    copied["label"] = int(label)
                    selected.append(copied)
        if not selected and labels_with_deficit:
            for label, items in self.cached_candidates.items():
                for item in items:
                    copied = dict(item)
                    copied["label"] = int(label)
                    selected.append(copied)
        return selected

    def train_lora_one_epoch(self, epoch: int) -> int:
        if self.train_steps_per_epoch <= 0:
            return 0
        self._ensure_pipeline()
        candidates = self._training_candidates()
        if not candidates:
            print(f"[diffusion] Epoch {epoch}: no high-impact candidates; skipping LoRA step.")
            return 0
        self.pipe.unet.train()
        rng = random.Random(self.random_seed + epoch * 1009)
        losses = []
        skipped_steps = 0
        for _ in range(self.train_steps_per_epoch):
            batch_items = [rng.choice(candidates) for _ in range(self.train_batch_size)]
            pixel_values = torch.stack(
                [_imagenet_tensor_to_sd_tensor(item["image"], self.image_size) for item in batch_items],
                dim=0,
            ).to(self.device, dtype=self.pipe.vae.dtype)
            if not torch.isfinite(pixel_values).all():
                skipped_steps += 1
                continue
            prompts = [self._prompt_for_label(self.prompt, int(item["label"])) for item in batch_items]
            text_inputs = self.pipe.tokenizer(
                prompts,
                padding="max_length",
                truncation=True,
                max_length=self.pipe.tokenizer.model_max_length,
                return_tensors="pt",
            )
            input_ids = text_inputs.input_ids.to(self.device)
            with torch.no_grad():
                encoder_hidden_states = self.pipe.text_encoder(input_ids)[0]
                latents = self.pipe.vae.encode(pixel_values).latent_dist.sample() * self.pipe.vae.config.scaling_factor
            if not torch.isfinite(encoder_hidden_states).all() or not torch.isfinite(latents).all():
                skipped_steps += 1
                continue

            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0,
                self.noise_scheduler.config.num_train_timesteps,
                (latents.shape[0],),
                device=self.device,
            ).long()
            noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
            noise_pred = self.pipe.unet(noisy_latents, timesteps, encoder_hidden_states).sample
            loss = F.mse_loss(noise_pred.float(), noise.float())
            if not torch.isfinite(loss):
                self.optimizer.zero_grad(set_to_none=True)
                skipped_steps += 1
                continue
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.trainable_params, max_norm=1.0)
            if torch.is_tensor(grad_norm) and not torch.isfinite(grad_norm):
                self.optimizer.zero_grad(set_to_none=True)
                skipped_steps += 1
                continue
            self.optimizer.step()
            self.global_step += 1
            losses.append(float(loss.detach().item()))
        self.pipe.unet.eval()
        mean_loss = float(np.mean(losses)) if losses else float("nan")
        self.last_epoch = int(epoch)
        print(
            f"[diffusion] Epoch {epoch}: LoRA loss {mean_loss:.4f} "
            f"over {len(losses)} steps"
            + (f" ({skipped_steps} non-finite steps skipped)" if skipped_steps else "")
        )
        return len(losses)

    @torch.no_grad()
    def generate_images_for_label(self, label: int, count: int, epoch: int) -> list[Image.Image]:
        self._ensure_pipeline()
        self.pipe.unet.eval()
        images = []
        reference_candidates = self.cached_candidates.get(int(label), [])
        if not reference_candidates:
            reference_candidates = [
                item
                for candidate_items in self.cached_candidates.values()
                for item in candidate_items
            ]
        for idx in range(int(count)):
            generator = torch.Generator(device=self.device).manual_seed(
                self.random_seed + epoch * 10000 + int(label) * 101 + idx
            )
            result = self.pipe(
                prompt=self._prompt_for_label(self.prompt, int(label)),
                num_inference_steps=self.inference_steps,
                guidance_scale=self.guidance_scale,
                generator=generator,
                height=self.image_size,
                width=self.image_size,
            )
            reference_mask = None
            if reference_candidates:
                reference_index = (
                    self.random_seed + epoch * 10000 + int(label) * 101 + idx
                ) % len(reference_candidates)
                reference_mask = _scan_mask_from_imagenet_tensor(
                    reference_candidates[reference_index]["image"]
                )
            generated_image = result.images[0]
            if self.postprocess_images:
                generated_image = _blacken_synthetic_ultrasound_background(
                    generated_image,
                    reference_mask=reference_mask,
                )
            images.append(generated_image)
        return images

    def make_synthetic_items(self, epoch: int) -> list[dict[str, Any]]:
        if not self.base_label_counts:
            return []
        target_count = max(self.base_label_counts.values())
        rng = random.Random(self.random_seed + epoch * 9173)
        synthetic_items: list[dict[str, Any]] = []
        generated_exam_images: Dict[str, list[bytes]] = {}
        for label, current_count in sorted(self.base_label_counts.items()):
            deficit = max(0, target_count - int(current_count))
            if deficit <= 0:
                continue
            candidates = self.cached_candidates.get(int(label), [])
            if not candidates:
                print(f"[diffusion] Epoch {epoch}: cannot synthesize label {label}; no high-impact source images.")
                continue
            for synth_idx in range(deficit):
                pil_images = self.generate_images_for_label(label, self.synthetic_instances_per_exam, epoch + synth_idx)
                source_items = [rng.choice(candidates) for _ in range(self.synthetic_instances_per_exam)]
                source_scales = [item["scale"].detach().clone().float() for item in source_items]
                source_raw_scales = [
                    item.get("raw_scale", torch.ones_like(item["scale"])).detach().clone().float()
                    for item in source_items
                ]
                images = torch.stack(
                    [_pil_to_imagenet_tensor(img, size=(336, 336)) for img in pil_images],
                    dim=0,
                )
                scales = torch.stack(source_scales, dim=0)
                raw_scales = torch.stack(source_raw_scales, dim=0)
                exam_id = f"diffusion_label{label}_epoch{epoch:03d}_{synth_idx:04d}"
                patient_id = f"diffusion_label{label}_epoch{epoch:03d}"
                generated_exam_images[exam_id] = []
                for image in pil_images:
                    buffer = io.BytesIO()
                    image.save(buffer, format="PNG")
                    generated_exam_images[exam_id].append(buffer.getvalue())
                synthetic_items.append(
                    {
                        "exam_id": exam_id,
                        "patient_id": patient_id,
                        "images": images,
                        "scales": scales,
                        "raw_scales": raw_scales,
                        "Y": torch.tensor(float(label), dtype=torch.float32),
                        "classification_target": torch.tensor(float(label), dtype=torch.float32),
                        "classification_mask": torch.tensor(1.0, dtype=torch.float32),
                        "borderline_depth": torch.tensor(0.0, dtype=torch.float32),
                        "label_uncertainty": torch.tensor(0.0, dtype=torch.float32),
                        "label_disagreement_entropy": torch.tensor(0.0, dtype=torch.float32),
                        "timepoint_Y": torch.tensor(0.0, dtype=torch.float32),
                        "timepoint_mask": torch.tensor(0.0, dtype=torch.float32),
                        "depth": torch.tensor(0.0, dtype=torch.float32),
                        "depth_mask": torch.tensor(0.0, dtype=torch.float32),
                        "domain": torch.tensor(0.0, dtype=torch.float32),
                        "sample_weight": torch.tensor(1.0, dtype=torch.float32),
                        "uncertainty_weight": torch.tensor(1.0, dtype=torch.float32),
                        "contrastive_patient": torch.tensor([DynamicSyntheticExamDataset.hash_code(patient_id)], dtype=torch.long),
                        "contrastive_exam": torch.tensor([DynamicSyntheticExamDataset.hash_code(exam_id)], dtype=torch.long),
                    }
                )
        if synthetic_items:
            self.generated_exam_images = generated_exam_images
            self.last_generation_epoch = int(epoch)
        return synthetic_items

    def save_epoch_preview(self, epoch: int) -> None:
        if not self.base_label_counts:
            labels = [0]
        else:
            target = max(self.base_label_counts.values())
            deficit_labels = [label for label, count in self.base_label_counts.items() if count < target]
            labels = deficit_labels or list(self.base_label_counts.keys())
        label = int(labels[0])
        images = self.generate_images_for_label(label, self.generate_per_epoch, epoch)
        _save_generated_epoch_images(images[:4], self.output_dir, epoch)

    def save_final_generated_images(self, synthetic_items: list[dict[str, Any]]) -> Optional[str]:
        """Archive every image in the last synthetic training set by exam ID."""
        if not synthetic_items:
            return None
        final_epoch = self.last_generation_epoch if self.last_generation_epoch is not None else self.last_epoch
        os.makedirs(self.output_dir, exist_ok=True)
        output_path = os.path.join(self.output_dir, f"diffusion_generated_final_epoch{final_epoch:03d}.zip")
        image_count = 0
        with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_STORED) as archive:
            for item in synthetic_items:
                exam_id = item["exam_id"]
                png_images = self.generated_exam_images[exam_id]
                if len(png_images) != len(item["images"]):
                    raise ValueError(f"Generated image count does not match exam {exam_id}")
                for index, png in enumerate(png_images, start=1):
                    archive.writestr(f"{exam_id}/image_{index:04d}.png", png)
                    image_count += 1
        print(f"[diffusion] Archived {image_count} generated images from {len(synthetic_items)} exams to {output_path}")
        return output_path

    def save_final_projection(
        self,
        model: nn.Module,
        real_dataset: Dataset,
        synthetic_items: list[dict[str, Any]],
        *,
        epoch: Optional[int] = None,
        test_dataset: Optional[Dataset] = None,
    ) -> None:
        final_epoch = int(epoch if epoch is not None else self.last_epoch)
        save_mil_embedding_projection(
            model, real_dataset, synthetic_items,
            device=self.device,
            output_path=os.path.join(self.output_dir, f"diffusion_projection_final_epoch{final_epoch:03d}.png"),
            test_dataset=test_dataset,
            generated_exam_images=self.generated_exam_images,
        )

    def save_lora(
        self,
        model: Optional[nn.Module] = None,
        *,
        real_dataset: Optional[Dataset] = None,
        synthetic_items: Optional[list[dict[str, Any]]] = None,
        test_dataset: Optional[Dataset] = None,
    ) -> None:
        if self.pipe is None:
            return
        os.makedirs(self.save_lora_dir, exist_ok=True)
        unet_lora_state_dict = convert_state_dict_to_diffusers(
            get_peft_model_state_dict(self.pipe.unet)
        )
        StableDiffusionPipeline.save_lora_weights(
            save_directory=self.save_lora_dir,
            unet_lora_layers=unet_lora_state_dict,
            safe_serialization=True,
        )
        if synthetic_items is not None:
            self.save_final_generated_images(synthetic_items)
            if model is not None and real_dataset is not None:
                self.save_final_projection(
                    model, real_dataset, synthetic_items, epoch=self.last_epoch, test_dataset=test_dataset,
                )
        print(f"[diffusion] Saved LoRA weights to {self.save_lora_dir}")
