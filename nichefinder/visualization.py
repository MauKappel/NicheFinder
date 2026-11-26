"""Grad-CAM and attention visualization helpers."""

import os
import csv
import io

import torch

from torch.utils.data import Dataset, DataLoader, Subset

import torch.nn as nn

import numpy as np

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

import math

from typing import Optional, Union, Dict, Tuple, Any, Callable

from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import structural_similarity
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image

from .config import IMAGENET_MEAN, IMAGENET_STD

from .models import AGPMILModel, ImageABMILModel, ImageMeanPoolMILModel
from .contrastive import (
    _mean_pool_leave_one_out_scores_from_features,
    append_aux_features,
    unpack_encoder_output,
)
from .gradcam import _get_cam_target_layer, compute_bag_gradcam


def _mean_pool_leave_one_out_scores(
    model: ImageMeanPoolMILModel,
    images: torch.Tensor,
    scales: torch.Tensor,
    mask: Optional[torch.Tensor],
    device: torch.device,
    target_sign: float,
) -> torch.Tensor:
    with torch.no_grad():
        encoder_output = model.encoder(
            images.unsqueeze(0).to(device),
            scales.unsqueeze(0).to(device),
        )
        embeds, aux = unpack_encoder_output(encoder_output)
        instance_features = append_aux_features(embeds, aux)[0]
        mask_batch = mask.unsqueeze(0) if mask is not None else None
        scores = _mean_pool_leave_one_out_scores_from_features(
            instance_features.unsqueeze(0),
            model.classifier,
            mask_batch,
            torch.tensor([target_sign], device=device),
        )

    return scores[0].detach().cpu()


def _denormalize_image(
    image_tensor: torch.Tensor,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    img = image_tensor.detach()
    if img.dim() == 2:
        img = img.unsqueeze(0)
    if img.size(0) == 1:
        img = img.repeat(3, 1, 1)
    mean_t = torch.tensor(mean, dtype=img.dtype, device=img.device).view(-1, 1, 1)
    std_t = torch.tensor(std, dtype=img.dtype, device=img.device).view(-1, 1, 1)
    img = torch.clamp(img * std_t + mean_t, 0.0, 1.0)
    return img.permute(1, 2, 0).cpu().numpy().astype(np.float32)


def _save_cam_overlay(
    image_np: np.ndarray,
    cam: torch.Tensor,
    save_path: Optional[str] = None,
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
) -> np.ndarray:
    cam_np = np.clip(cam.detach().cpu().numpy(), 0.0, 1.0)
    overlay = np.flipud(show_cam_on_image(image_np, cam_np, use_rgb=True)).copy()
    if ax is not None:
        ax.imshow(overlay)
        if title:
            ax.set_title(title, fontsize=12)
        ax.axis("off")
    elif save_path is not None:
        plt.figure(figsize=(4, 4))
        plt.imshow(overlay)
        if title:
            plt.title(title, fontsize=12)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(save_path, dpi=200)
        plt.close()
    return overlay


def _encode_combined_preview(image: np.ndarray) -> bytes:
    image_array = np.asarray(image)
    if image_array.ndim == 2:
        image_array = np.repeat(image_array[:, :, None], 3, axis=2)
    if image_array.shape[2] == 1:
        image_array = np.repeat(image_array, 3, axis=2)
    image_array = image_array[:, :, :3]
    if image_array.dtype != np.uint8:
        image_array = (np.clip(image_array, 0.0, 1.0) * 255).astype(np.uint8)
    preview = Image.fromarray(image_array).resize((160, 160), Image.Resampling.BILINEAR)
    with io.BytesIO() as buffer:
        preview.save(buffer, format="JPEG", quality=88)
        return buffer.getvalue()


def save_combined_test_set_gradcam(
    entries: list[dict[str, Any]],
    output_path: str,
) -> str:
    if not entries:
        raise ValueError("Cannot create a combined Grad-CAM figure without image entries")

    image_size = 160
    tile_width = image_size + 16
    tile_height = image_size + 20
    section_heading_height = 28
    max_rows = 100
    columns = min(len(entries), max(8, math.ceil(len(entries) / max_rows)))
    rows = math.ceil(len(entries) / columns)
    section_height = section_heading_height + rows * tile_height
    canvas = Image.new("RGB", (columns * tile_width, 2 * section_height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for section_index, (heading, image_key) in enumerate(
        (("Grad-CAM overlays", "overlay_preview"), ("Original images", "original_preview"))
    ):
        section_top = section_index * section_height
        draw.text((8, section_top + 8), heading, fill="black", font=font)
        for index, entry in enumerate(entries):
            row, column = divmod(index, columns)
            tile_left = column * tile_width
            tile_top = section_top + section_heading_height + row * tile_height
            draw.text((tile_left + 4, tile_top + 4), entry["title"], fill="black", font=font)
            with Image.open(io.BytesIO(entry[image_key])) as preview:
                canvas.paste(preview.convert("RGB"), (tile_left + 8, tile_top + 18))

    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    canvas.save(output_path, format="PNG")
    return output_path


def _zero_upper_left_cam(
    cam: torch.Tensor,
) -> torch.Tensor:
    """Zero the upper-left 15% by 15% corner, preserving the remaining CAM."""
    height, width = cam.shape
    corner_height = max(1, math.ceil(height * 0.15))
    corner_width = max(1, math.ceil(width * 0.15))
    masked = cam.clone()
    masked[:corner_height, :corner_width] = 0
    return masked


def _nearest_real_embedding_matches(
    real_vectors: np.ndarray,
    synthetic_vectors: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Find one real neighbor per synthetic vector by cosine in learned space.

    Zero embeddings have no cosine direction and are left unmatched. Blocked
    comparisons avoid allocating a matrix for all real/synthetic pairs.
    """
    indices = np.full(len(synthetic_vectors), -1, dtype=np.int64)
    scores = np.full(len(synthetic_vectors), np.nan, dtype=np.float64)
    real_vectors = real_vectors.astype(np.float64)
    synthetic_vectors = synthetic_vectors.astype(np.float64)
    real_norms = np.linalg.norm(real_vectors, axis=1)
    synthetic_norms = np.linalg.norm(synthetic_vectors, axis=1)
    real_valid = np.flatnonzero(real_norms > 0)
    synthetic_valid = np.flatnonzero(synthetic_norms > 0)
    if not len(real_valid) or not len(synthetic_valid):
        return indices, scores
    real_unit = real_vectors[real_valid] / real_norms[real_valid, None]
    synthetic_unit = synthetic_vectors[synthetic_valid] / synthetic_norms[synthetic_valid, None]
    for start in range(0, len(synthetic_valid), 256):
        query = synthetic_unit[start:start + 256]
        best_scores = np.full(len(query), -np.inf)
        best_indices = np.full(len(query), -1, dtype=np.int64)
        for real_start in range(0, len(real_valid), 4096):
            similarities = query @ real_unit[real_start:real_start + 4096].T
            local_indices = similarities.argmax(axis=1)
            local_scores = similarities[np.arange(len(query)), local_indices]
            improved = local_scores > best_scores
            best_scores[improved] = local_scores[improved]
            best_indices[improved] = real_valid[real_start + local_indices[improved]]
        query_indices = synthetic_valid[start:start + len(query)]
        indices[query_indices] = best_indices
        scores[query_indices] = np.clip(best_scores, -1.0, 1.0)
    return indices, scores


def _image_for_ssim(image: Any, size: int = 128) -> np.ndarray:
    if torch.is_tensor(image):
        rgb = _denormalize_image(image)
    else:
        rgb = np.asarray(image)
        if rgb.ndim == 2:
            rgb = np.repeat(rgb[..., None], 3, axis=2)
        elif rgb.ndim == 3 and rgb.shape[-1] not in (1, 3, 4):
            rgb = np.transpose(rgb, (1, 2, 0))
        if rgb.shape[-1] == 1:
            rgb = np.repeat(rgb, 3, axis=2)
        rgb = rgb[..., :3].astype(np.float32)
        if rgb.max(initial=0) > 1.0:
            rgb /= 255.0
    pil_image = Image.fromarray(np.rint(np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8))
    resized = np.asarray(pil_image.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    return (0.299 * resized[..., 0] + 0.587 * resized[..., 1] + 0.114 * resized[..., 2]).astype(np.float32)


def _nearest_real_ssim_matches(
    real_images: list[Any],
    synthetic_images: list[Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Find one real image neighbor per synthetic image by structural similarity."""
    indices = np.full(len(synthetic_images), -1, dtype=np.int64)
    scores = np.full(len(synthetic_images), np.nan, dtype=np.float64)
    if not real_images or not synthetic_images:
        return indices, scores
    real_arrays = [_image_for_ssim(image) for image in real_images]
    synthetic_arrays = [_image_for_ssim(image) for image in synthetic_images]
    for synthetic_index, synthetic_image in enumerate(synthetic_arrays):
        similarities = [
            structural_similarity(real_image, synthetic_image, data_range=1.0)
            for real_image in real_arrays
        ]
        indices[synthetic_index] = int(np.argmax(similarities))
        scores[synthetic_index] = float(np.max(similarities))
    return indices, scores


def _save_diffusion_matched_image_figure(
    match_indices: np.ndarray,
    match_scores: np.ndarray,
    real_metadata: list[Dict[str, Any]],
    synthetic_metadata: list[Dict[str, Any]],
    real_image_loader: Callable[[int], Any],
    synthetic_image_loader: Callable[[int], Any],
    output_path: str,
    score_name: str = "Cosine similarity",
) -> Optional[str]:
    """Show every valid image match side by side, in descending score order."""
    matched = np.flatnonzero(match_indices >= 0)
    if not len(matched):
        return None
    matched = matched[np.argsort(-match_scores[matched], kind="stable")]
    pair_columns = max(1, math.ceil(math.sqrt(len(matched) / 2)))
    rows = math.ceil(len(matched) / pair_columns)
    width, height = pair_columns * 6, rows * 3.4
    fig, axes = plt.subplots(rows, pair_columns * 2, figsize=(width, height), squeeze=False)
    try:
        for ax in axes.flat:
            ax.axis("off")
        for pair_number, synthetic_index in enumerate(matched):
            real_index = int(match_indices[synthetic_index])
            row, column = divmod(pair_number, pair_columns)
            real_ax, synthetic_ax = axes[row, column * 2:column * 2 + 2]
            for ax, image in (
                (real_ax, real_image_loader(real_index)),
                (synthetic_ax, synthetic_image_loader(int(synthetic_index))),
            ):
                # Dataset tensors use ImageNet normalization; PIL images are RGB.
                display = _denormalize_image(image) if torch.is_tensor(image) else np.asarray(image)
                ax.imshow(np.flipud(display), cmap="gray" if display.ndim == 2 else None)
            real_info, synthetic_info = real_metadata[real_index], synthetic_metadata[synthetic_index]
            real_title = (
                f"Pair {pair_number + 1}: Real no-niche\n"
                f"{real_info['exam_id']} / image {real_info['image_number']}"
            )
            if "attention_weight" in real_info:
                real_title += f"\nAttention: {real_info['attention_weight']:.4f}"
            real_ax.set_title(real_title, fontsize=8)
            synthetic_ax.set_title(
                f"Synthetic no-niche\n{synthetic_info['exam_id']} / image {synthetic_info['image_number']}\n"
                f"{score_name}: {match_scores[synthetic_index]:.4f}", fontsize=8,
            )
        fig.suptitle(f"Nearest real and synthetic no-niche image pairs by {score_name}", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        # Bound overview raster size; the single-page PDF keeps all panels readable when zoomed.
        fig.savefig(output_path, dpi=min(150, 4800 / max(width, height)))
        fig.savefig(os.path.splitext(output_path)[0] + ".pdf", dpi=100)
    finally:
        plt.close(fig)
    return output_path


def _attention_log_norm(weights: np.ndarray) -> LogNorm:
    """Use one log scale; place zero attention at the displayed lower bound."""
    finite = weights[np.isfinite(weights)]
    positive = finite[finite > 0]
    if not len(positive):
        return LogNorm(vmin=1e-8, vmax=1.0)
    lower, upper = float(positive.min()), float(positive.max())
    if (finite == 0).any() or lower == upper:
        lower = max(lower / 10, np.finfo(float).tiny)
    return LogNorm(vmin=lower, vmax=upper)


def _style_embedding_axes(ax) -> None:
    ax.title.set_fontsize(14)
    ax.xaxis.label.set_fontsize(12)
    ax.yaxis.label.set_fontsize(12)
    ax.tick_params(axis="both", labelsize=10)


def _save_all_sample_projection(projection, rows, stem, extension, lower, upper, norm):
    """Class/split colors and attention colors on identical t-SNE coordinates."""
    attention = np.array([row["attention_weight"] for row in rows], dtype=float)
    # Distinct shapes preserve all four real split/class groups under attention coloring.
    groups = [
        ("real", "train", 0, "o"), ("real", "train", 1, "^"),
        ("real", "test", 0, "s"), ("real", "test", 1, "D"),
        ("synthetic", "train", 0, "P"), ("synthetic", "train", 1, "X"),
    ]
    for with_attention in (False, True):
        fig, ax = plt.subplots(figsize=(9, 7))
        shape_legend = []
        for origin, split, label, marker in groups:
            selected = np.array([
                row["origin"] == origin and row["split"] == split and row["label"] == label
                for row in rows
            ], dtype=bool)
            if not selected.any():
                continue
            name = f"{origin.capitalize()} {split} / {'niche' if label else 'no-niche'} ({selected.sum()})"
            if with_attention:
                shape_legend.append(Line2D([], [], marker=marker, linestyle="none", color="black", label=name))
                known = selected & np.isfinite(attention)
                if known.any():
                    ax.scatter(
                        projection[known, 0], projection[known, 1], s=24, marker=marker,
                        c=np.maximum(attention[known], norm.vmin), cmap="viridis", norm=norm,
                        linewidths=0.25, edgecolors="black", label=name,
                    )
                missing = selected & ~np.isfinite(attention)
                if missing.any():
                    ax.scatter(projection[missing, 0], projection[missing, 1], s=24, marker=marker,
                               c="lightgray", label=name + " — attention unavailable")
            else:
                ax.scatter(projection[selected, 0], projection[selected, 1], s=24, marker=marker,
                           c="tab:red" if label else "tab:blue", alpha=0.7, label=name)
        if with_attention and np.isfinite(attention).any():
            colorbar = fig.colorbar(
                ScalarMappable(norm=norm, cmap="viridis"),
                ax=ax,
                label="MIL attention weight (within exam, log scale)",
            )
            colorbar.ax.tick_params(labelsize=9)
            colorbar.set_label("MIL attention weight (within exam, log scale)", fontsize=11)
            if (attention == 0).any():
                ax.text(0.01, 0.01, f"Zero attention shown at {norm.vmin:.1g}",
                        transform=ax.transAxes, fontsize=10)
        ax.set(title="All samples: split, class and MIL attention" if with_attention else "All samples: training/testing and no-niche/niche",
               xlabel="t-SNE 1", ylabel="t-SNE 2", xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
        _style_embedding_axes(ax)
        if with_attention:
            ax.legend(handles=shape_legend, fontsize=10)
            if (~np.isfinite(attention)).any():
                ax.text(0.01, 0.05, "Gray markers: attention unavailable", transform=ax.transAxes, fontsize=10)
        else:
            ax.legend(fontsize=10)
        fig.tight_layout()
        suffix = "_all_samples_attention" if with_attention else "_all_samples"
        fig.savefig(stem + suffix + extension, dpi=200)
        plt.close(fig)
    with open(stem + "_all_samples.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "origin", "split", "label", "exam_id", "image_number", "dataset_index",
            "attention_weight", "tsne_1", "tsne_2",
        ])
        writer.writeheader()
        for row, point in zip(rows, projection):
            writer.writerow({**row, "attention_weight": row["attention_weight"] if np.isfinite(row["attention_weight"]) else "",
                             "tsne_1": float(point[0]), "tsne_2": float(point[1])})


def save_diffusion_embedding_projection(
    real_embeddings: Union[np.ndarray, torch.Tensor],
    synthetic_embeddings: Union[np.ndarray, torch.Tensor],
    output_path: Union[str, os.PathLike[str]],
    *,
    perplexity: Optional[float] = None,
    real_metadata: Optional[list[Dict[str, Any]]] = None,
    synthetic_metadata: Optional[list[Dict[str, Any]]] = None,
    real_attention: Optional[Union[np.ndarray, torch.Tensor]] = None,
    real_image_loader: Optional[Callable[[int], Any]] = None,
    synthetic_image_loader: Optional[Callable[[int], Any]] = None,
    test_embeddings: Optional[Union[np.ndarray, torch.Tensor]] = None,
    test_metadata: Optional[list[Dict[str, Any]]] = None,
) -> str:
    """Fit one all-sample t-SNE and save class/split, attention, and no-niche views."""
    def as_vectors(values):
        if torch.is_tensor(values):
            values = values.detach().float().cpu().numpy()
        vectors = np.asarray(values, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] == 0:
            raise ValueError("Expected a 2D embedding matrix (samples, features).")
        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings must contain only finite values.")
        return vectors

    real_vectors = as_vectors(real_embeddings)
    synth_vectors = as_vectors(synthetic_embeddings)
    test_vectors = as_vectors(test_embeddings) if test_embeddings is not None else real_vectors[:0]
    if real_vectors.shape[1] != synth_vectors.shape[1] or real_vectors.shape[1] != test_vectors.shape[1]:
        raise ValueError("Training, testing, and synthetic embeddings must have matching feature dimensions.")
    if len(real_vectors) + len(synth_vectors) + len(test_vectors) < 2:
        raise ValueError("Need at least two samples for t-SNE projection.")
    if real_metadata is not None and len(real_metadata) != len(real_vectors):
        raise ValueError("Real metadata must match the number of embeddings.")
    if synthetic_metadata is not None and len(synthetic_metadata) != len(synth_vectors):
        raise ValueError("Synthetic metadata must match the number of embeddings.")
    if test_metadata is not None and len(test_metadata) != len(test_vectors):
        raise ValueError("Testing metadata must match the number of embeddings.")
    if real_attention is not None:
        if torch.is_tensor(real_attention):
            real_attention = real_attention.detach().float().cpu().numpy()
        real_attention = np.asarray(real_attention, dtype=np.float32)
        if real_attention.ndim != 1 or len(real_attention) != len(real_vectors):
            raise ValueError("Attention must contain one weight per real embedding.")
        if not np.isfinite(real_attention).all() or (real_attention < 0).any():
            raise ValueError("Attention weights must be finite and nonnegative.")
    def sample_rows(origin, split, metadata, count, attention_override=None):
        rows = []
        for index in range(count):
            info = metadata[index] if metadata is not None else {}
            label = info.get("label", 0)
            if label not in (0, 1):
                raise ValueError("Projection labels must be 0 (no-niche) or 1 (niche).")
            weight = float(attention_override[index]) if attention_override is not None else info.get("attention_weight", float("nan"))
            if "attention_weight" in info and (not np.isfinite(weight) or weight < 0):
                raise ValueError("Attention weights must be finite and nonnegative.")
            rows.append({
                "origin": origin, "split": split, "label": int(label),
                "exam_id": info.get("exam_id", ""), "image_number": info.get("image_number", ""),
                "dataset_index": info.get("dataset_index", ""), "attention_weight": weight,
            })
        return rows

    real_rows = sample_rows("real", "train", real_metadata, len(real_vectors), real_attention)
    synth_rows = sample_rows("synthetic", "train", synthetic_metadata, len(synth_vectors))
    test_rows = sample_rows("real", "test", test_metadata, len(test_vectors))
    rows = real_rows + synth_rows + test_rows
    attention_norm = _attention_log_norm(np.array([row["attention_weight"] for row in rows], dtype=float))
    real_no_niche = np.array([row["label"] == 0 for row in real_rows], dtype=bool)
    synth_no_niche = np.array([row["label"] == 0 for row in synth_rows], dtype=bool)
    # Preserve no-niche cosine matching, restricted to real training samples.
    match_indices = np.full(len(synth_vectors), -1, dtype=np.int64)
    match_scores = np.full(len(synth_vectors), np.nan)
    local_indices, local_scores = _nearest_real_embedding_matches(real_vectors[real_no_niche], synth_vectors[synth_no_niche])
    matched = local_indices >= 0
    synth_indices = np.flatnonzero(synth_no_niche)
    match_indices[synth_indices[matched]] = np.flatnonzero(real_no_niche)[local_indices[matched]]
    match_scores[synth_indices] = local_scores

    # Held-out test embeddings are included only in the visualization fit.
    feature_matrix = np.vstack([real_vectors, synth_vectors, test_vectors]).astype(np.float32)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(feature_matrix)
    n_samples = scaled.shape[0]
    if n_samples < 2:
        raise ValueError("Need at least two samples for t-SNE projection.")
    tsne = TSNE(
        n_components=2,
        perplexity=min(30 if perplexity is None else perplexity, n_samples - 1),
        random_state=42,
        init="pca" if scaled.shape[1] >= 2 else "random",
        learning_rate="auto",
    )
    projection = tsne.fit_transform(scaled)

    output_path = os.fspath(output_path)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    real_points = projection[: len(real_vectors)]
    synth_points = projection[len(real_vectors):len(real_vectors) + len(synth_vectors)]
    test_points = projection[len(real_vectors) + len(synth_vectors):]
    padding = np.maximum(np.ptp(projection, axis=0) * 0.05, 0.5)
    lower, upper = projection.min(axis=0) - padding, projection.max(axis=0) + padding

    fig, ax = plt.subplots(figsize=(7, 6))
    real_scatter = synthetic_scatter = highlighted_scatter = None
    if real_no_niche.any():
        points = real_points[real_no_niche]
        real_scatter = ax.scatter(points[:, 0], points[:, 1], s=12, alpha=0.6, c="tab:blue", label=f"Real no-niche ({len(points)})")
    if synth_no_niche.any():
        points = synth_points[synth_no_niche]
        synthetic_scatter = ax.scatter(points[:, 0], points[:, 1], s=12, alpha=0.6, c="tab:orange", label=f"Synthetic no-niche ({len(points)})")
    ax.set_title("Real vs synthetic no-niche embedding space")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_xlim(lower[0], upper[0])
    ax.set_ylim(lower[1], upper[1])
    _style_embedding_axes(ax)
    ax.legend(frameon=True, fontsize=10)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)

    highlighted = np.unique(match_indices[match_indices >= 0])
    if len(highlighted):
        points = real_points[highlighted]
        highlighted_scatter = ax.scatter(
            points[:, 0], points[:, 1], s=70, facecolors="none",
            edgecolors="tab:green", linewidths=1.5, zorder=4,
            label=f"Nearest real by cosine ({len(highlighted)})",
        )
        ax.legend(frameon=True, fontsize=10)
    stem, extension = os.path.splitext(output_path)
    fig.savefig(stem + "_highlighted" + extension, dpi=200)
    if real_attention is not None and real_scatter is not None:
        if highlighted_scatter is not None:
            highlighted_scatter.remove()
        real_scatter.set_array(np.maximum(real_attention[real_no_niche], attention_norm.vmin))
        real_scatter.set_cmap("viridis")
        real_scatter.set_norm(attention_norm)
        real_scatter.set_edgecolors("none")
        real_scatter.set_alpha(1.0)
        if synthetic_scatter is not None:
            synthetic_scatter.set_color("lightgray")
            synthetic_scatter.set_alpha(0.5)
        ax.set_title("Real no-niche MIL attention importance")
        _style_embedding_axes(ax)
        ax.legend(frameon=True, fontsize=10)
        colorbar = fig.colorbar(real_scatter, ax=ax, label="MIL attention weight (within exam, log scale)")
        colorbar.ax.tick_params(labelsize=9)
        colorbar.set_label("MIL attention weight (within exam, log scale)", fontsize=11)
        fig.savefig(stem + "_attention" + extension, dpi=200)
    plt.close(fig)
    if test_embeddings is not None:
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(real_points[:, 0], real_points[:, 1], s=12, alpha=0.7, c="tab:blue", label=f"Real training/source ({len(real_points)})")
        ax.scatter(test_points[:, 0], test_points[:, 1], s=12, alpha=0.7, c="tab:red", label=f"Real testing ({len(test_points)})")
        if synth_points.size:
            ax.scatter(synth_points[:, 0], synth_points[:, 1], s=12, alpha=0.5, c="lightgray", label=f"Synthetic training ({len(synth_points)})")
        ax.set_title("Real training/testing split (both classes)")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.set_xlim(lower[0], upper[0])
        ax.set_ylim(lower[1], upper[1])
        _style_embedding_axes(ax)
        ax.legend(frameon=True, fontsize=10)
        fig.tight_layout()
        fig.savefig(stem + "_dataset_split" + extension, dpi=200)
        plt.close(fig)
        with open(stem + "_dataset_split.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "origin", "split", "exam_id", "image_number", "dataset_index", "tsne_1", "tsne_2",
            ])
            writer.writeheader()
            for origin, split, points, metadata in (
                ("real", "train", real_points, real_metadata),
                ("real", "test", test_points, test_metadata),
                ("synthetic", "train", synth_points, synthetic_metadata),
            ):
                for index, point in enumerate(points):
                    info = metadata[index] if metadata is not None else {}
                    writer.writerow({
                        "origin": origin, "split": split, "exam_id": info.get("exam_id", ""),
                        "image_number": info.get("image_number", ""), "dataset_index": info.get("dataset_index", ""),
                        "tsne_1": float(point[0]), "tsne_2": float(point[1]),
                    })
    _save_all_sample_projection(projection, rows, stem, extension, lower, upper, attention_norm)
    matches_path = os.path.splitext(output_path)[0] + "_nearest_real_matches.csv"
    with open(matches_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "synthetic_embedding_number", "synthetic_exam_id", "synthetic_image_number",
            "real_embedding_number", "real_exam_id", "real_image_number", "real_dataset_index",
            "cosine_similarity", "real_attention_weight", "status",
        ])
        writer.writeheader()
        for synthetic_index, (real_index, score) in enumerate(zip(match_indices, match_scores)):
            synthetic_info = synthetic_metadata[synthetic_index] if synthetic_metadata is not None else {}
            real_info = real_metadata[real_index] if real_metadata is not None and real_index >= 0 else {}
            writer.writerow({
                "synthetic_embedding_number": synthetic_index + 1,
                "synthetic_exam_id": synthetic_info.get("exam_id", ""),
                "synthetic_image_number": synthetic_info.get("image_number", ""),
                "real_embedding_number": real_index + 1 if real_index >= 0 else "",
                "real_exam_id": real_info.get("exam_id", ""),
                "real_image_number": real_info.get("image_number", ""),
                "real_dataset_index": real_info.get("dataset_index", ""),
                "cosine_similarity": f"{score:.8f}" if real_index >= 0 else "",
                "real_attention_weight": real_info.get("attention_weight", ""),
                "status": "matched" if real_index >= 0 else (
                    "excluded_niche" if not synth_no_niche[synthetic_index] else
                    "no_real_embeddings" if not real_no_niche.any() else "undefined_cosine"
                ),
            })
    if real_image_loader is not None and synthetic_image_loader is not None:
        if real_metadata is None or synthetic_metadata is None:
            raise ValueError("Image-pair figures require real and synthetic image metadata.")
        pairs_path = _save_diffusion_matched_image_figure(
            match_indices, match_scores, real_metadata, synthetic_metadata,
            real_image_loader, synthetic_image_loader, stem + "_nearest_real_pairs.png",
        )
        if pairs_path is not None:
            print(f"[diffusion] Saved matched image-pair figure to {pairs_path} and {os.path.splitext(pairs_path)[0]}.pdf")
        real_candidates = np.flatnonzero(real_no_niche)
        synthetic_candidates = np.flatnonzero(synth_no_niche)
        ssim_match_indices = np.full(len(synth_vectors), -1, dtype=np.int64)
        ssim_match_scores = np.full(len(synth_vectors), np.nan, dtype=np.float64)
        local_indices, local_scores = _nearest_real_ssim_matches(
            [real_image_loader(int(index)) for index in real_candidates],
            [synthetic_image_loader(int(index)) for index in synthetic_candidates],
        )
        valid_matches = local_indices >= 0
        ssim_match_indices[synthetic_candidates[valid_matches]] = real_candidates[local_indices[valid_matches]]
        ssim_match_scores[synthetic_candidates] = local_scores
        ssim_matches_path = stem + "_nearest_real_ssim_matches.csv"
        with open(ssim_matches_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "synthetic_embedding_number", "synthetic_exam_id", "synthetic_image_number",
                "real_embedding_number", "real_exam_id", "real_image_number", "real_dataset_index",
                "ssim", "status",
            ])
            writer.writeheader()
            for synthetic_index, (real_index, score) in enumerate(zip(ssim_match_indices, ssim_match_scores)):
                synthetic_info = synthetic_metadata[synthetic_index] if synthetic_metadata is not None else {}
                real_info = real_metadata[real_index] if real_metadata is not None and real_index >= 0 else {}
                writer.writerow({
                    "synthetic_embedding_number": synthetic_index + 1,
                    "synthetic_exam_id": synthetic_info.get("exam_id", ""),
                    "synthetic_image_number": synthetic_info.get("image_number", ""),
                    "real_embedding_number": real_index + 1 if real_index >= 0 else "",
                    "real_exam_id": real_info.get("exam_id", ""),
                    "real_image_number": real_info.get("image_number", ""),
                    "real_dataset_index": real_info.get("dataset_index", ""),
                    "ssim": f"{score:.8f}" if real_index >= 0 else "",
                    "status": "matched" if real_index >= 0 else (
                        "excluded_niche" if not synth_no_niche[synthetic_index] else "no_real_no_niche_images"
                    ),
                })
        ssim_pairs_path = _save_diffusion_matched_image_figure(
            ssim_match_indices, ssim_match_scores, real_metadata, synthetic_metadata,
            real_image_loader, synthetic_image_loader, stem + "_nearest_real_ssim_pairs.png",
            score_name="SSIM",
        )
        if ssim_pairs_path is not None:
            print(f"[diffusion] Saved SSIM-matched image pairs to {ssim_pairs_path} and {os.path.splitext(ssim_pairs_path)[0]}.pdf")
    return output_path


def visualize_top_bag_instances(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_dir: str,
    top_k: int = 5,
    num_pos: int = 2,
    num_neg: int = 2,
    gradcam_postprocess: bool = True,
    all_test_data: bool = False,
    combined_figure_entries: Optional[list[dict[str, Any]]] = None,
    fold_number: Optional[int] = None,
) -> None:
    """Render CAM overlays, optionally zeroing the upper-left corner for positive labels.

    Keep the full image and spatial alignment; the zeroed corner spans 15% per dimension.
    Negative labels retain the full heatmap. Normalize all displayed CAMs.
    """
    if combined_figure_entries is not None and not all_test_data:
        raise ValueError("Combined Grad-CAM collection requires all_test_data=True")
    if combined_figure_entries is not None and fold_number is None:
        raise ValueError("fold_number is required when collecting a combined Grad-CAM figure")

    if not isinstance(model, (ImageABMILModel, AGPMILModel, ImageMeanPoolMILModel)):
        print("Visualization skipped: model type is not supported for Grad-CAM.")
        return

    if getattr(getattr(model, "encoder", None), "frozen_no_save", False):
        print("Grad-CAM skipped: frozen encoder does not support gradient-based visualization.")
        return

    target_layer = _get_cam_target_layer(model)
    if target_layer is None:
        print("Visualization skipped: no suitable CAM target layer found.")
        return

    is_mean_model = isinstance(model, ImageMeanPoolMILModel)
    model_prefix = "mean" if is_mean_model else "agpmil"
    if all_test_data and is_mean_model:
        score_label = "leave_one_out_impact"
    elif is_mean_model:
        score_label = "instance_score"
    else:
        score_label = "attention"
    os.makedirs(output_dir, exist_ok=True)
    model.eval()
    records: list[dict[str, Any]] = []

    with torch.no_grad():
        for batch in loader:
            cpu_images = batch["images"].cpu()
            cpu_scales = batch["scales"].cpu()
            cpu_raw_scales = batch.get("raw_scales")
            cpu_raw_scales = cpu_raw_scales.cpu() if torch.is_tensor(cpu_raw_scales) else None
            cpu_labels = batch["Y"].cpu()
            cpu_mask = batch.get("mask")
            mask_cpu = cpu_mask.cpu() if cpu_mask is not None else None

            if hasattr(batch, "to"):
                batch_dev = batch.to(device)
            else:
                batch_dev = {
                    k: (v.to(device) if torch.is_tensor(v) else v)
                    for k, v in batch.items()
                }

            pred_out = model.predict(
                images=batch_dev["images"],
                scales=batch_dev["scales"],
                mask=batch_dev.get("mask"),
                raw_scales=batch_dev.get("raw_scales"),
                return_inst_pred=True,
            )

            if isinstance(pred_out, tuple) and len(pred_out) >= 2:
                bag_logits, inst_probs = pred_out[0], pred_out[1]
            else:
                bag_logits = pred_out[0] if isinstance(pred_out, tuple) else pred_out
                inst_probs = None

            probs = torch.sigmoid(bag_logits.detach().cpu().view(-1))

            for i in range(cpu_images.size(0)):
                inst_prob = inst_probs[i].detach().cpu() if inst_probs is not None else None
                mask_i = mask_cpu[i].detach().cpu() if mask_cpu is not None else None
                records.append(
                    {
                        "prob": float(probs[i].item()),
                        "label": float(cpu_labels[i].item()),
                        "images": cpu_images[i].detach().cpu(),
                        "scales": cpu_scales[i].detach().cpu(),
                        "raw_scales": cpu_raw_scales[i].detach().cpu() if cpu_raw_scales is not None else None,
                        "inst_prob": inst_prob,
                        "mask": mask_i,
                    }
                )

    if not records:
        print("Visualization skipped: no records gathered from loader.")
        return

    full_output_dir = os.path.join(output_dir, f"{model_prefix}_test_set_gradcam")
    if all_test_data:
        selected = records
        os.makedirs(full_output_dir, exist_ok=True)
        if is_mean_model:
            print(
                f"Generating Grad-CAM for all valid instances in {len(records)} test bags, "
                f"ranked by leave-one-out impact under {full_output_dir}"
            )
        else:
            print(
                f"Generating Grad-CAM for all {len(records)} test bags and their valid instances "
                f"under {full_output_dir}"
            )
    else:
        pos_records = [r for r in records if r["label"] >= 0.5]
        neg_records = [r for r in records if r["label"] < 0.5]
        pos_records = sorted(pos_records or records, key=lambda r: r["prob"], reverse=True)[:num_pos]
        neg_records = sorted(neg_records or records, key=lambda r: r["prob"])[:num_neg]
        selected = pos_records + neg_records

    overlay_entries: list[dict[str, Any]] = []

    def save_full_bag(entries: list[dict[str, Any]], bag_index: int) -> None:
        if not entries:
            return

        score_path = os.path.join(full_output_dir, f"bag_{bag_index:05d}_instances.tsv")
        with open(score_path, "w", encoding="utf-8") as handle:
            handle.write(f"instance_index\tlabel\tbag_probability\tevidence\t{score_label}\n")
            for entry in entries:
                handle.write(
                    f"{entry['instance_index']}\t{entry['label']}\t"
                    f"{entry['bag_probability']:.8f}\t{entry['evidence']}\t"
                    f"{entry['attention']:.8f}\n"
                )

        for entry in entries:
            cam = entry["cam"]
            if gradcam_postprocess and entry["label"] == 1:
                cam = _zero_upper_left_cam(cam)
            cam_max = cam.max()
            if torch.isfinite(cam_max) and cam_max > 0:
                cam = cam / cam_max
            entry["overlay"] = _save_cam_overlay(entry["image"], cam)

        if combined_figure_entries is not None:
            for entry in entries:
                combined_figure_entries.append(
                    {
                        "overlay_preview": _encode_combined_preview(entry["overlay"]),
                        "original_preview": _encode_combined_preview(np.flipud(entry["image"])),
                        "title": (
                            f"Fold {fold_number} | Bag {bag_index} | "
                            f"Rank {entry['instance_rank']}"
                        ),
                    }
                )

        page_size = 4
        page_entries = entries[:page_size]
        fig, axes = plt.subplots(
            1,
            len(page_entries) * 2,
            figsize=(8 * len(page_entries), 4),
            squeeze=False,
        )
        overlay_axes = axes[0, :len(page_entries)]
        original_axes = axes[0, len(page_entries):]
        for entry, overlay_ax, original_ax in zip(page_entries, overlay_axes, original_axes):
            overlay_ax.imshow(entry["overlay"])
            overlay_ax.set_title(f"Grad-CAM | {entry['title']}", fontsize=10)
            overlay_ax.axis("off")
            original_ax.imshow(np.flipud(entry["image"]))
            original_ax.set_title(f"Original | {entry['title']}", fontsize=10)
            original_ax.axis("off")
        plt.tight_layout()
        page_path = os.path.join(
            full_output_dir,
            f"bag_{bag_index:05d}_page_001.png",
        )
        fig.savefig(page_path, dpi=200)
        plt.close(fig)

    for bag_idx, record in enumerate(selected, start=1):
        valid_indices = torch.arange(record["images"].size(0))
        if record["mask"] is not None:
            mask_flat = record["mask"].view(-1).to(dtype=torch.bool)
            valid_indices = torch.nonzero(mask_flat, as_tuple=False).view(-1)
        if valid_indices.numel() == 0 or (not all_test_data and top_k <= 0):
            continue
        target_sign = 1.0 if record["label"] >= 0.5 else -1.0
        cams, bag_logit, inst_scores = compute_bag_gradcam(
            model=model,
            target_layer=target_layer,
            bag_images=record["images"],
            bag_scales=record["scales"],
            device=device,
            bag_mask=record["mask"],
            bag_raw_scales=record.get("raw_scales"),
            target_sign=target_sign,
        )
        # GP attention is stochastic even in eval mode. Use this pass for both
        # instance selection and the probability printed next to its heatmaps.
        record["prob"] = float(torch.sigmoid(bag_logit).item())
        if all_test_data and is_mean_model:
            inst_scores = _mean_pool_leave_one_out_scores(
                model,
                record["images"],
                record["scales"],
                record["mask"],
                device,
                target_sign,
            )
        elif inst_scores is None:
            inst_scores = record["inst_prob"]
        if inst_scores is None:
            inst_scores = torch.ones(record["images"].size(0))
        inst_scores = inst_scores.reshape(-1)
        select_all_instances = all_test_data and not is_mean_model
        k = (
            valid_indices.numel()
            if select_all_instances
            else min(top_k, valid_indices.numel())
        )
        if k <= 0:
            continue
        if select_all_instances:
            top_indices = valid_indices.cpu().tolist()
        elif all_test_data and is_mean_model:
            ranked_local = torch.argsort(inst_scores[valid_indices], descending=True)
            top_indices = valid_indices[ranked_local].cpu().tolist()
        else:
            valid_scores = inst_scores[valid_indices]
            top_local = torch.topk(valid_scores, k=k).indices
            top_indices = valid_indices[top_local].cpu().tolist()

        bag_overlay_entries = []
        for rank, inst_idx in enumerate(top_indices, start=1):
            img_tensor = record["images"][inst_idx]
            target_sign = 1.0 if record["label"] >= 0.5 else -1.0
            evidence_name = "pos" if target_sign > 0 else "neg"
            attention_value = float(inst_scores[int(inst_idx)].detach().cpu().item())
            cam = cams[inst_idx]
            denorm = _denormalize_image(img_tensor.clone())
            instance_label = f"instance{rank}" if all_test_data else f"top{rank}"
            title = (
                f"label={int(record['label'])} prob={record['prob']:.3f} "
                f"{evidence_name} {instance_label}"
            )
            bag_overlay_entries.append(
                {
                    "bag_rank": bag_idx,
                    "instance_rank": rank,
                    "instance_index": int(inst_idx),
                    "label": int(record["label"]),
                    "bag_probability": float(record["prob"]),
                    "evidence": evidence_name,
                    "attention": attention_value,
                    "image": denorm,
                    "cam": cam,
                    "title": title,
                }
            )
        if all_test_data:
            save_full_bag(bag_overlay_entries, bag_idx)
        else:
            overlay_entries.extend(bag_overlay_entries)

    if overlay_entries:
        attention_path = os.path.join(output_dir, f"{model_prefix}_top_instances_{score_label}.txt")
        with open(attention_path, "w", encoding="utf-8") as handle:
            handle.write(
                "bag_rank\tinstance_rank\tinstance_index\tlabel\tbag_probability\t"
                f"evidence\t{score_label}\n"
            )
            for entry in overlay_entries:
                handle.write(
                    f"{entry['bag_rank']}\t"
                    f"{entry['instance_rank']}\t"
                    f"{entry['instance_index']}\t"
                    f"{entry['label']}\t"
                    f"{entry['bag_probability']:.8f}\t"
                    f"{entry['evidence']}\t"
                    f"{entry['attention']:.8f}\n"
                )
        print(f"Grad-CAM selection {score_label} values saved to {attention_path}")

        for entry in overlay_entries:
            cam = entry["cam"]
            if gradcam_postprocess and entry["label"] == 1:
                cam = _zero_upper_left_cam(cam)
            cam_max = cam.max()
            if torch.isfinite(cam_max) and cam_max > 0:
                cam = cam / cam_max
            entry["overlay"] = _save_cam_overlay(entry["image"], cam)

        cols = min(4, len(overlay_entries))
        rows = math.ceil(len(overlay_entries) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
        axes_arr = np.array(axes, dtype=object).reshape(rows, cols)
        for ax in axes_arr.ravel():
            ax.axis("off")
        for idx, entry in enumerate(overlay_entries):
            r = idx // cols
            c = idx % cols
            ax = axes_arr[r, c]
            ax.imshow(entry["overlay"])
            ax.set_title(entry["title"], fontsize=12)
            ax.axis("off")
        plt.tight_layout()
        summary_path = os.path.join(output_dir, f"{model_prefix}_top_instances.png")
        plt.savefig(summary_path, dpi=200)
        plt.close(fig)
        print(f"Combined visualization saved to {summary_path}")

        raw_fig, raw_axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
        raw_axes_arr = np.array(raw_axes, dtype=object).reshape(rows, cols)
        for ax in raw_axes_arr.ravel():
            ax.axis("off")
        for idx, entry in enumerate(overlay_entries):
            r = idx // cols
            c = idx % cols
            ax = raw_axes_arr[r, c]
            ax.imshow(np.flipud(entry["image"]))
            ax.set_title(entry["title"], fontsize=12)
            ax.axis("off")
        plt.tight_layout()
        raw_summary_path = os.path.join(output_dir, f"{model_prefix}_top_instances_no_gradcam.png")
        plt.savefig(raw_summary_path, dpi=200)
        plt.close(raw_fig)
        print(f"Visualization without GradCAM saved to {raw_summary_path}")
