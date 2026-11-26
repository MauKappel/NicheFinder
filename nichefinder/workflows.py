"""Cross-validation and model-suite orchestration."""

import os
from torchmetrics.classification import BinaryAUROC
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torch.nn as nn
import numpy as np
import random
import math
import json
from typing import Optional, Union, Dict, Tuple, Any
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedGroupKFold
from collections import defaultdict
from torch.amp import GradScaler, autocast
from torch.utils.data import ConcatDataset
from torchmil.models import ABMIL, MILModel, TransformerABMIL, SmABMIL, IIBMIL, SETMIL, CLAM_SB
from torchmetrics.classification import BinaryAccuracy, BinaryF1Score, BinaryRecall, BinarySpecificity
from .config import DEFAULT_DIFFUSION_BASE_MODEL, DEFAULT_DIFFUSION_CACHE_DIR, DEFAULT_DIFFUSION_PROMPT
from .data import EpochClassBalancedSubset, EpochResampledSubset, ExamBagDataset, SamePatientPairBatchSampler, UltrasoundDataset, _set_dataset_epoch, _set_dataset_phase, build_exam_dataloader, calculate_auc_safely, gather_exam_metadata, split_train_val_indices
from .diffusion import DynamicSyntheticExamDataset, StableDiffusionMILBalancer
from .visualization import save_combined_test_set_gradcam, visualize_top_bag_instances
from .models import AGPMILModel, ImageABMILModel, ImageClamSBModel, ImageMaxPoolMILModel, ImageMeanPoolMILModel, TransformerABMILModel
from .training import AMPTrainer, LogitBinaryAccuracy
from .checkpoints import load_fold_checkpoint
from .losses import HardSampleWeightedBCEWithLogitsLoss, balanced_binary_class_weights


def _validate_learning_rate_config(learning_rate: float, min_learning_rate: float) -> None:
    if learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}")
    if min_learning_rate < 0.0:
        raise ValueError(f"min_learning_rate must be non-negative, got {min_learning_rate}")
    if min_learning_rate > learning_rate:
        raise ValueError(f"min_learning_rate must be <= learning_rate, got {min_learning_rate} > {learning_rate}")


def _model_output_dir(output_root: str, model_name: str, run_name: Optional[str] = None) -> str:
    directory_name = f"{model_name}_{run_name}" if run_name else model_name
    return os.path.join(output_root, directory_name)


def run_abmil_pipeline(
    base_dataset: UltrasoundDataset,
    device: torch.device,
    num_epochs: int = 15,
    batch_size: int = 4,
    num_workers: int = 0,
    val_fraction: float = 0.1,
    random_seed: int = 42,
    encoder_type: str = "efficientnet",
    encoder_kwargs=None,
    embed_weight_decay: float = 1e-4,
    inspect_gradients: bool = False,
    label_smoothing: float = 0.05,
    l1_lambda: float = 0.0,
    learning_rate: float = 1e-3,
    min_learning_rate: float = 0.0,
    gradcam_postprocess: bool = True,
):
    _validate_learning_rate_config(learning_rate, min_learning_rate)
    if not hasattr(base_dataset, "exam_to_indices"):
        raise AttributeError("Base dataset must provide an exam_to_indices mapping")

    label_map = {0: 0, 1: 1, 2: 0}
    exam_ids, labels, patients = gather_exam_metadata(base_dataset, label_map)
    if not exam_ids:
        print("No exams available for ABMIL pipeline.")
        return

    exam_ids = np.array(exam_ids)
    labels = np.array(labels)
    patients = np.array(patients)

    unique_patients = np.unique(patients)
    n_splits = min(5, unique_patients.size)
    if n_splits < 2:
        print("Insufficient unique patients for cross-validation; aborting ABMIL pipeline.")
        return

    splitter = GroupKFold(n_splits=n_splits)
    fold_results = []

    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    random.seed(random_seed)

    for fold, (train_val_idx, test_idx) in enumerate(splitter.split(np.zeros_like(labels), labels, patients), start=1):
        train_indices, val_indices = split_train_val_indices(train_val_idx.tolist(), labels, patients, val_fraction, random_seed)

        train_exams = exam_ids[train_val_idx]
        test_exams = exam_ids[test_idx]

        train_dataset = ExamBagDataset(base_dataset, train_exams, label_map)
        _set_dataset_phase(train_dataset, "train")
        test_dataset = ExamBagDataset(base_dataset, test_exams, label_map)
        _set_dataset_phase(test_dataset, "eval")

        train_loader = build_exam_dataloader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        test_loader = build_exam_dataloader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        print(np.unique([train_dataset.get_exam_label(e) for e in train_dataset.exam_ids], return_counts=True))
        model = AGPMILModel(
            encoder_type=encoder_type,
            encoder_kwargs=encoder_kwargs,
            label_smoothing=label_smoothing,
        )
        
        model.to(device)

        trainable_params = filter(lambda p: p.requires_grad, model.parameters())
        optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=0.1)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, num_epochs),
            eta_min=min_learning_rate,
        )

        accuracy_metric = LogitBinaryAccuracy(threshold=0.5).to(device)
        auc_metric = BinaryAUROC().to(device)        
        metrics = {
            "accuracy": accuracy_metric,
            "auc": auc_metric,
        }

        device_obj = device if isinstance(device, torch.device) else torch.device(device)
        amp_enabled = device_obj.type in {"cuda", "hip", "xpu"}
        fold_scaler = GradScaler(enabled=amp_enabled)

        trainer = AMPTrainer(
            model=model,
            optimizer=optimizer,
            metrics_dict=metrics,
            obj_metric="accuracy",
            obj_metric_mode="max",
            device=device,
            disable_pbar=False,
            use_amp=amp_enabled,
            amp_dtype=torch.bfloat16,
            grad_scaler=fold_scaler,
            gradient_accumulation_steps=4,
            l1_lambda=l1_lambda,
            lr_scheduler=lr_scheduler,
            save_model_snapshots=not _model_uses_no_save_encoder(model),
        )

        print(f"[ABMIL] Fold {fold}/{n_splits} → train {len(train_dataset)} exams | test {len(test_dataset)} exams")

        trainer.train(
            max_epochs=num_epochs,
            train_dataloader=train_loader,
            val_dataloader=test_loader,
        )

        last_state = getattr(trainer, "_last_train_state_dict", None)
        if last_state is not None:
            model.load_state_dict(last_state, strict=True)
        else:
            model.load_state_dict(trainer.get_model_state_dict(), strict=True)

        model.eval()
        all_logits = []
        all_targets = []
        all_borderline_masks = []
        all_depth_preds = []
        all_depth_targets = []
        all_depth_masks = []
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                model_out = model(
                    images=batch["images"],
                    scales=batch["scales"],
                    mask=batch.get("mask"),
                    raw_scales=batch.get("raw_scales"),
                    return_depth=True,
                )

                depth_pred = None
                if isinstance(model_out, tuple):
                    if len(model_out) >= 2:
                        forward_out, depth_pred = model_out[0], model_out[1]
                    else:
                        forward_out = model_out[0]
                else:
                    forward_out = model_out

                if isinstance(forward_out, tuple):
                    bag_logits = forward_out[0]
                else:
                    bag_logits = forward_out

                bag_logits_tensor = bag_logits.detach().cpu().view(-1)

                target_batch = batch.get("classification_target", batch["Y"])
                target_flat = target_batch.detach().cpu().view(-1)
                if target_batch.dim() > 1:
                    target_flat = target_batch.view(target_batch.size(0), -1)[:, 0].detach().cpu().view(-1)
                if target_flat.numel() != bag_logits_tensor.numel():
                    target_flat = target_flat[: bag_logits_tensor.numel()]
                classification_mask_flat = None
                if "classification_mask" in batch:
                    classification_mask = batch["classification_mask"].detach().cpu()
                    if classification_mask.dim() > 1:
                        classification_mask = classification_mask.view(classification_mask.size(0), -1)[:, 0]
                    classification_mask_flat = classification_mask.view(-1)
                    if classification_mask_flat.numel() != bag_logits_tensor.numel():
                        classification_mask_flat = classification_mask_flat[: bag_logits_tensor.numel()]
                    valid_classification = classification_mask_flat > 0.5
                else:
                    valid_classification = torch.ones_like(target_flat, dtype=torch.bool)
                if "borderline_depth" in batch:
                    borderline_depth = batch["borderline_depth"].detach().cpu()
                    if borderline_depth.dim() > 1:
                        borderline_depth = borderline_depth.view(borderline_depth.size(0), -1)[:, 0]
                    borderline_depth_flat = borderline_depth.view(-1) > 0.5
                    if borderline_depth_flat.numel() != bag_logits_tensor.numel():
                        borderline_depth_flat = borderline_depth_flat[: bag_logits_tensor.numel()]
                else:
                    borderline_depth_flat = torch.zeros_like(target_flat, dtype=torch.bool)
                if "label_uncertainty" in batch:
                    label_uncertainty = batch["label_uncertainty"].detach().cpu()
                    if label_uncertainty.dim() > 1:
                        label_uncertainty = label_uncertainty.view(label_uncertainty.size(0), -1)[:, 0]
                    label_uncertainty_flat = label_uncertainty.view(-1)
                    if label_uncertainty_flat.numel() != bag_logits_tensor.numel():
                        label_uncertainty_flat = label_uncertainty_flat[: bag_logits_tensor.numel()]
                else:
                    label_uncertainty_flat = torch.zeros_like(target_flat, dtype=torch.float32)
                if "label_disagreement_entropy" in batch:
                    label_disagreement_entropy = batch["label_disagreement_entropy"].detach().cpu()
                    if label_disagreement_entropy.dim() > 1:
                        label_disagreement_entropy = label_disagreement_entropy.view(label_disagreement_entropy.size(0), -1)[:, 0]
                    label_disagreement_entropy_flat = label_disagreement_entropy.view(-1)
                    if label_disagreement_entropy_flat.numel() != bag_logits_tensor.numel():
                        label_disagreement_entropy_flat = label_disagreement_entropy_flat[: bag_logits_tensor.numel()]
                else:
                    label_disagreement_entropy_flat = torch.zeros_like(target_flat, dtype=torch.float32)

                if valid_classification.any().item():
                    all_logits.append(bag_logits_tensor[valid_classification])
                    all_targets.append(target_flat[valid_classification])
                    all_borderline_masks.append(borderline_depth_flat[valid_classification])
                if depth_pred is not None and "depth" in batch:
                    depth_pred_flat = depth_pred.detach().cpu().view(-1)

                    depth_target = batch["depth"].detach().cpu()
                    if depth_target.dim() > 1:
                        depth_target = depth_target.view(depth_target.size(0), -1)[:, 0]
                    depth_target_flat = depth_target.view(-1)
                    if depth_target_flat.numel() != depth_pred_flat.numel():
                        depth_target_flat = depth_target_flat[: depth_pred_flat.numel()]

                    all_depth_preds.append(depth_pred_flat)
                    all_depth_targets.append(depth_target_flat)

                    if "depth_mask" in batch:
                        depth_mask = batch["depth_mask"].detach().cpu()
                        if depth_mask.dim() > 1:
                            depth_mask = depth_mask.view(depth_mask.size(0), -1)[:, 0]
                        depth_mask_flat = depth_mask.view(-1)
                        if depth_mask_flat.numel() != depth_pred_flat.numel():
                            depth_mask_flat = depth_mask_flat[: depth_pred_flat.numel()]
                        all_depth_masks.append(depth_mask_flat)

        logits_tensor = torch.cat(all_logits) if all_logits else torch.empty(0)
        targets_tensor = torch.cat(all_targets) if all_targets else torch.empty(0)
        if logits_tensor.numel() == 0:
            print(f"[ABMIL] Fold {fold} produced no test predictions.")
            fold_results.append({"accuracy": float("nan"), "auc": float("nan"), "mae": float("nan"), "rmse": float("nan")})
            continue

        probs = torch.sigmoid(logits_tensor)
        preds = (probs >= 0.5).float()
        accuracy = (preds == targets_tensor).float().mean().item()
        auc_value = calculate_auc_safely(targets_tensor.numpy(), probs.numpy())
        classification_report = _compute_classification_metrics(logits_tensor, targets_tensor)
        borderline_mask_tensor = torch.cat(all_borderline_masks) if all_borderline_masks else torch.zeros_like(targets_tensor, dtype=torch.bool)
        non_borderline_mask = ~borderline_mask_tensor
        non_borderline_report = _compute_classification_metrics(
            logits_tensor[non_borderline_mask],
            targets_tensor[non_borderline_mask],
        )
        depth_mae = float("nan")
        depth_rmse = float("nan")
        if all_depth_preds and all_depth_targets:
            depth_pred_tensor = torch.cat(all_depth_preds)
            depth_target_tensor = torch.cat(all_depth_targets)
            if all_depth_masks:
                depth_mask_tensor = torch.cat(all_depth_masks) > 0.5
            else:
                depth_mask_tensor = torch.ones_like(depth_target_tensor, dtype=torch.bool)
            valid_mask = depth_mask_tensor & torch.isfinite(depth_target_tensor)
            if valid_mask.any().item():
                diffs = depth_pred_tensor[valid_mask] - depth_target_tensor[valid_mask]
                depth_mae = diffs.abs().mean().item()
                depth_rmse = torch.sqrt((diffs ** 2).mean()).item()
        auc_display = "AUROC unavailable" if auc_value is None else f"test AUROC: {auc_value:.4f}"
        depth_display = f"depth MAE: {depth_mae:.3f}" if not math.isnan(depth_mae) else "depth MAE: n/a"
        print(
            f"[ABMIL] Fold {fold} test accuracy: {accuracy:.4f} | {auc_display} | {depth_display} | "
            f"non-borderline n={non_borderline_report['n']} accuracy={non_borderline_report['accuracy']:.4f}"
        )

        viz_dir = os.path.join("cam_viz", f"fold_{fold}")
        visualize_top_bag_instances(
            model=model,
            gradcam_postprocess=gradcam_postprocess,
            loader=test_loader,
            device=device,
            output_dir=viz_dir,
            top_k=4,
            num_pos=4,
            num_neg=4,
        )

        fold_results.append({
            "accuracy": accuracy,
            "auc": float("nan") if auc_value is None else float(auc_value),
            "mae": depth_mae,
            "rmse": depth_rmse,
            "classification": classification_report,
            "non_borderline": non_borderline_report,
        })

    if not fold_results:
        print("ABMIL pipeline finished without folds.")
        return

    acc_scores = np.array([fr["accuracy"] for fr in fold_results], dtype=float)
    auc_scores = np.array([fr["auc"] for fr in fold_results], dtype=float)
    mae_scores = np.array([fr["mae"] for fr in fold_results], dtype=float)
    rmse_scores = np.array([fr["rmse"] for fr in fold_results], dtype=float)

    mean_acc = float(np.nanmean(acc_scores))
    std_acc = float(np.nanstd(acc_scores))
    mean_auc = float(np.nanmean(auc_scores))
    std_auc = float(np.nanstd(auc_scores))
    mean_mae = float(np.nanmean(mae_scores)) if not np.isnan(mae_scores).all() else float("nan")
    std_mae = float(np.nanstd(mae_scores)) if not np.isnan(mae_scores).all() else float("nan")
    mean_rmse = float(np.nanmean(rmse_scores)) if not np.isnan(rmse_scores).all() else float("nan")
    std_rmse = float(np.nanstd(rmse_scores)) if not np.isnan(rmse_scores).all() else float("nan")

    summary_parts = [f"accuracy {mean_acc:.4f} ± {std_acc:.4f}"]
    if not math.isnan(mean_auc):
        summary_parts.append(f"AUROC {mean_auc:.4f} ± {std_auc:.4f}")
    if not math.isnan(mean_mae):
        summary_parts.append(f"depth MAE {mean_mae:.3f} ± {std_mae:.3f}")
    if not math.isnan(mean_rmse):
        summary_parts.append(f"depth RMSE {mean_rmse:.3f} ± {std_rmse:.3f}")

    print("[ABMIL] Cross-validation summary → " + " | ".join(summary_parts))


def _compute_classification_metrics(logits_tensor: torch.Tensor, targets_tensor: torch.Tensor) -> Dict[str, float]:
    probs = torch.sigmoid(logits_tensor.float()).cpu()
    targets = targets_tensor.float().cpu()
    preds = (probs >= 0.5).float()

    metrics: Dict[str, float] = {}
    metrics["n"] = int(preds.numel())
    metrics["positives"] = int((targets == 1).sum().item()) if preds.numel() > 0 else 0
    metrics["negatives"] = int((targets == 0).sum().item()) if preds.numel() > 0 else 0
    metrics["tp"] = int(((preds == 1) & (targets == 1)).sum().item()) if preds.numel() > 0 else 0
    metrics["tn"] = int(((preds == 0) & (targets == 0)).sum().item()) if preds.numel() > 0 else 0
    metrics["fp"] = int(((preds == 1) & (targets == 0)).sum().item()) if preds.numel() > 0 else 0
    metrics["fn"] = int(((preds == 0) & (targets == 1)).sum().item()) if preds.numel() > 0 else 0
    metrics["accuracy"] = float((preds == targets).float().mean().item()) if preds.numel() > 0 else float("nan")
    auc_value = calculate_auc_safely(targets.numpy(), probs.numpy())
    metrics["auc"] = float("nan") if auc_value is None else float(auc_value)

    f1_metric = BinaryF1Score().cpu()
    recall_metric = BinaryRecall().cpu()
    spec_metric = BinarySpecificity().cpu()
    with torch.no_grad():
        metrics["f1"] = float(f1_metric(probs, targets).item()) if preds.numel() > 0 else float("nan")
        metrics["sensitivity"] = float(recall_metric(probs, targets).item()) if preds.numel() > 0 else float("nan")
        metrics["specificity"] = float(spec_metric(probs, targets).item()) if preds.numel() > 0 else float("nan")
    tp = metrics["tp"]
    tn = metrics["tn"]
    fp = metrics["fp"]
    fn = metrics["fn"]
    metrics["precision"] = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
    metrics["npv"] = float(tn / (tn + fn)) if (tn + fn) > 0 else float("nan")
    if not math.isnan(metrics["sensitivity"]) and not math.isnan(metrics["specificity"]):
        metrics["balanced_accuracy"] = float((metrics["sensitivity"] + metrics["specificity"]) / 2.0)
    else:
        metrics["balanced_accuracy"] = float("nan")
    return metrics


def _collect_classification_predictions(model, dataloader, device):
    logits = []
    targets = []
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            batch = {key: (value.to(device) if torch.is_tensor(value) else value) for key, value in batch.items()}
            model_output = model(
                images=batch["images"],
                scales=batch["scales"],
                mask=batch.get("mask"),
                raw_scales=batch.get("raw_scales"),
                return_depth=False,
            )
            batch_logits = model_output[0] if isinstance(model_output, tuple) else model_output
            batch_logits = batch_logits.detach().cpu().view(-1)
            batch_targets = batch.get("classification_target", batch["Y"]).detach().cpu().view(-1)
            common_count = min(batch_logits.numel(), batch_targets.numel())
            valid_mask = torch.ones(common_count, dtype=torch.bool)
            if "classification_mask" in batch:
                batch_mask = batch["classification_mask"].detach().cpu().view(-1)
                common_count = min(common_count, batch_mask.numel())
                valid_mask = batch_mask[:common_count] > 0.5
            if valid_mask.any().item():
                logits.append(batch_logits[:common_count][valid_mask])
                targets.append(batch_targets[:common_count][valid_mask])
    if not logits:
        return torch.empty(0), torch.empty(0)
    return torch.cat(logits), torch.cat(targets)


def _learn_accuracy_threshold(logits_tensor: torch.Tensor, targets_tensor: torch.Tensor) -> float:
    if logits_tensor.numel() == 0 or torch.unique(targets_tensor).numel() < 2:
        return 0.5
    probabilities = torch.sigmoid(logits_tensor.float()).cpu().numpy()
    targets = targets_tensor.float().cpu().numpy()
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], probabilities)))
    accuracies = [float(((probabilities >= threshold) == targets).mean()) for threshold in candidates]
    best_accuracy = max(accuracies)
    best_thresholds = candidates[np.isclose(accuracies, best_accuracy)]
    return float(best_thresholds[np.argmin(np.abs(best_thresholds - 0.5))])


def _is_summary_scalar(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _save_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Could not load existing JSON at {path}: {exc}")
        return None
    if not isinstance(payload, dict):
        print(f"Ignoring existing JSON at {path}: expected an object")
        return None
    return payload


def _safe_torch_save(obj: Any, path: str) -> bool:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    for candidate in (tmp_path, path):
        if os.path.exists(candidate) and candidate.endswith(".tmp"):
            try:
                os.remove(candidate)
            except OSError:
                pass
    try:
        torch.save(obj, tmp_path)
    except Exception as exc:
        print(f"Checkpoint save failed at {tmp_path}: {exc}")
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            torch.save(obj, tmp_path, _use_new_zipfile_serialization=False)
        except Exception as legacy_exc:
            print(
                f"Legacy checkpoint save also failed at {tmp_path}: {legacy_exc}. "
                "Continuing without a checkpoint for this fold."
            )
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            return False
    os.replace(tmp_path, path)
    return True


def _model_uses_no_save_encoder(model: nn.Module) -> bool:
    encoder = getattr(model, "encoder", None)
    return bool(getattr(encoder, "frozen_no_save", False))


def _parse_index_list(value: Optional[str]) -> Optional[Tuple[int, ...]]:
    if value is None:
        return None
    value = value.strip()
    if not value or value.lower() in {"all", "none"}:
        return None
    indices = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not indices:
        return None
    if any(idx < 0 for idx in indices):
        raise ValueError(f"Index lists only support non-negative values, got {value}")
    return indices


def _create_mil_model(
    model_name: str,
    encoder_type: str,
    encoder_kwargs: Optional[dict],
    label_smoothing: float,
    depth_loss_weight: float,
    hard_sample_gamma: float,
    hard_sample_min_weight: float,
    scale_reg_weight: float,
    agp_mean_type: str = "constant",
    agp_post_activation: str = "softmax",
    agp_covariance_type: str = "diag",
    contrastive_loss_weight: float = 0.0,
    contrastive_topk: int = 4,
    contrastive_temperature: float = 0.1,
    domain_adversarial_weight: float = 0.0,
    instance_domain_adversarial_weight: float = 0.0,
    synthetic_domain_adversarial_weight: float = 0.0,
) -> MILModel:
    name = model_name.lower()
    encoder_kwargs = encoder_kwargs or {}
    if name in {"agpmil", "sgpmil", "agpmil_lm", "agpmil_post", "agpmil_lm_post", "agpmil_lm_post_diag"}:
        model_mean_type = agp_mean_type
        model_post_activation = agp_post_activation
        model_covariance_type = agp_covariance_type
        if name == "sgpmil":
            model_mean_type = "linear"
            model_post_activation = "sigmoid"
            model_covariance_type = "diag"
        elif name == "agpmil_lm":
            model_mean_type = "linear"
        elif name == "agpmil_post":
            model_post_activation = "sigmoid"
        elif name in {"agpmil_lm_post", "agpmil_lm_post_diag"}:
            model_mean_type = "linear"
            model_post_activation = "sigmoid"
            if name == "agpmil_lm_post_diag":
                model_covariance_type = "diag"
        return AGPMILModel(
            encoder_type=encoder_type,
            encoder_kwargs=encoder_kwargs,
            label_smoothing=label_smoothing,
            gp_mean_type=model_mean_type,
            gp_post_activation=model_post_activation,
            gp_covariance_type=model_covariance_type,
            depth_loss_weight=depth_loss_weight,
            hard_sample_gamma=hard_sample_gamma,
            hard_sample_min_weight=hard_sample_min_weight,
            contrastive_loss_weight=contrastive_loss_weight,
            contrastive_topk=contrastive_topk,
            contrastive_temperature=contrastive_temperature,
            domain_adversarial_weight=domain_adversarial_weight,
            instance_domain_adversarial_weight=instance_domain_adversarial_weight,
            synthetic_domain_adversarial_weight=synthetic_domain_adversarial_weight,
        )
    if name == "abmil":
        return ImageABMILModel(
            encoder_type=encoder_type,
            encoder_kwargs=encoder_kwargs,
            label_smoothing=label_smoothing,
            depth_loss_weight=depth_loss_weight,
            hard_sample_gamma=hard_sample_gamma,
            hard_sample_min_weight=hard_sample_min_weight,
            scale_reg_weight=scale_reg_weight,
            contrastive_loss_weight=contrastive_loss_weight,
            contrastive_topk=contrastive_topk,
            contrastive_temperature=contrastive_temperature,
            domain_adversarial_weight=domain_adversarial_weight,
            instance_domain_adversarial_weight=instance_domain_adversarial_weight,
            synthetic_domain_adversarial_weight=synthetic_domain_adversarial_weight,
        )
    if name in {"clam_sb_reference", "clam_sb"}:
        return ImageClamSBModel(
            encoder_type=encoder_type,
            encoder_kwargs=encoder_kwargs,
            label_smoothing=label_smoothing,
            depth_loss_weight=depth_loss_weight,
            hard_sample_gamma=hard_sample_gamma,
            hard_sample_min_weight=hard_sample_min_weight,
            scale_reg_weight=scale_reg_weight,
            contrastive_loss_weight=contrastive_loss_weight,
            contrastive_topk=contrastive_topk,
            contrastive_temperature=contrastive_temperature,
            domain_adversarial_weight=domain_adversarial_weight,
            instance_domain_adversarial_weight=instance_domain_adversarial_weight,
            synthetic_domain_adversarial_weight=synthetic_domain_adversarial_weight,
        )
    if name in {"mean", "meanpool", "image_mean"}:
        return ImageMeanPoolMILModel(
            encoder_type=encoder_type,
            encoder_kwargs=encoder_kwargs,
            label_smoothing=label_smoothing,
            depth_loss_weight=depth_loss_weight,
            hard_sample_gamma=hard_sample_gamma,
            hard_sample_min_weight=hard_sample_min_weight,
            scale_reg_weight=scale_reg_weight,
            contrastive_loss_weight=contrastive_loss_weight,
            contrastive_topk=contrastive_topk,
            contrastive_temperature=contrastive_temperature,
            domain_adversarial_weight=domain_adversarial_weight,
            instance_domain_adversarial_weight=instance_domain_adversarial_weight,
            synthetic_domain_adversarial_weight=synthetic_domain_adversarial_weight,
        )
    if name in {"max", "maxpool", "image_max"}:
        return ImageMaxPoolMILModel(
            encoder_type=encoder_type,
            encoder_kwargs=encoder_kwargs,
            label_smoothing=label_smoothing,
            depth_loss_weight=depth_loss_weight,
            hard_sample_gamma=hard_sample_gamma,
            hard_sample_min_weight=hard_sample_min_weight,
            scale_reg_weight=scale_reg_weight,
            contrastive_loss_weight=contrastive_loss_weight,
            contrastive_topk=contrastive_topk,
            contrastive_temperature=contrastive_temperature,
            domain_adversarial_weight=domain_adversarial_weight,
            instance_domain_adversarial_weight=instance_domain_adversarial_weight,
            synthetic_domain_adversarial_weight=synthetic_domain_adversarial_weight,
        )
    if name in {"transformerabmil", "transformer_abmil"}:
        return TransformerABMILModel(
            encoder_type=encoder_type,
            encoder_kwargs=encoder_kwargs,
            label_smoothing=label_smoothing,
            depth_loss_weight=depth_loss_weight,
            hard_sample_gamma=hard_sample_gamma,
            hard_sample_min_weight=hard_sample_min_weight,
            scale_reg_weight=scale_reg_weight,
            contrastive_loss_weight=contrastive_loss_weight,
            contrastive_topk=contrastive_topk,
            contrastive_temperature=contrastive_temperature,
            domain_adversarial_weight=domain_adversarial_weight,
            instance_domain_adversarial_weight=instance_domain_adversarial_weight,
            synthetic_domain_adversarial_weight=synthetic_domain_adversarial_weight,
        )
    raise ValueError(f"Unsupported model name '{model_name}'")


def _summarize_folds(fold_metrics: list[Dict[str, Any]]) -> Dict[str, Any]:
    if not fold_metrics:
        return {}
    keys = set()
    for fold_metric in fold_metrics:
        keys.update(fold_metric.keys())
    summary: Dict[str, Any] = {}
    for k in keys:
        nested_values = [fm.get(k) for fm in fold_metrics if isinstance(fm.get(k), dict)]
        if nested_values:
            summary[k] = _summarize_folds(nested_values)
            continue
        vals = np.array(
            [
                fm.get(k, float("nan"))
                if _is_summary_scalar(fm.get(k, float("nan")))
                else float("nan")
                for fm in fold_metrics
            ],
            dtype=float,
        )
        if np.isnan(vals).all():
            continue
        summary[k] = {
            "mean": float(np.nanmean(vals)),
            "std": float(np.nanstd(vals)),
        }
    return summary


def _classification_label_for_dataset_index(dataset: Dataset, index: int) -> Optional[int]:
    index = int(index)
    if isinstance(dataset, ExamBagDataset):
        exam_id = dataset.exam_ids[index]
        mask = dataset.get_exam_classification_mask(exam_id)
        if mask is not None and float(mask) < 0.5:
            return None
        return int(dataset.get_exam_label(exam_id))
    if isinstance(dataset, Subset):
        return _classification_label_for_dataset_index(dataset.dataset, int(dataset.indices[index]))
    if isinstance(dataset, ConcatDataset):
        offset = 0
        for sub_ds in dataset.datasets:
            next_offset = offset + len(sub_ds)
            if index < next_offset:
                return _classification_label_for_dataset_index(sub_ds, index - offset)
            offset = next_offset
        return None
    if isinstance(dataset, (EpochResampledSubset, EpochClassBalancedSubset)):
        if not dataset.indices:
            return None
        return _classification_label_for_dataset_index(dataset.dataset, int(dataset.indices[index]))
    sample = dataset[index]
    if isinstance(sample, dict):
        mask = sample.get("classification_mask")
        if mask is not None and float(torch.as_tensor(mask).view(-1)[0].item()) < 0.5:
            return None
        return int(float(torch.as_tensor(sample["Y"]).view(-1)[0].item()))
    if isinstance(sample, (tuple, list)) and len(sample) > 1:
        return int(float(sample[1]))
    return None


def _classification_labels_for_epoch_balance(dataset: Dataset) -> list[Optional[int]]:
    return [_classification_label_for_dataset_index(dataset, idx) for idx in range(len(dataset))]


def _configure_class_weighting(model: nn.Module, dataset: Dataset) -> Dict[str, Any]:
    counts = {0: 0, 1: 0}
    for label in _classification_labels_for_epoch_balance(dataset):
        if label is None:
            continue
        if label not in counts:
            raise ValueError(f"Balanced class weighting requires binary labels, got {label}")
        counts[label] += 1
    weights = balanced_binary_class_weights(counts)
    weight_tensor = torch.tensor(weights, dtype=torch.float32)
    if "classification_class_weights" not in model._buffers:
        model.register_buffer("classification_class_weights", weight_tensor, persistent=False)
    else:
        model.classification_class_weights = weight_tensor.to(model.classification_class_weights.device)
    for module in model.modules():
        if isinstance(module, HardSampleWeightedBCEWithLogitsLoss):
            module.set_class_weights(model.classification_class_weights)
    return {"mode": "balanced", "class_counts": counts, "class_weights": list(weights)}


def _balance_fold_indices(
    fold_indices: np.ndarray,
    labels: np.ndarray,
    patients: np.ndarray,
    random_seed: int,
) -> Tuple[np.ndarray, Dict[int, int], Dict[int, int]]:
    fold_indices = np.asarray(fold_indices, dtype=int)
    class_indices = {
        int(label): fold_indices[labels[fold_indices] == label]
        for label in np.unique(labels[fold_indices])
    }
    class_indices = {
        label: indices for label, indices in class_indices.items() if len(indices) > 0
    }
    source_counts = {label: len(indices) for label, indices in class_indices.items()}
    if len(class_indices) < 2:
        return fold_indices, source_counts, source_counts

    target_count = min(source_counts.values())
    rng = np.random.default_rng(random_seed)
    patient_groups: Dict[Any, list[int]] = defaultdict(list)
    for index in fold_indices:
        patient_groups[patients[index]].append(int(index))
    groups = list(patient_groups.values())
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)

    selected_by_class: Dict[int, list[int]] = defaultdict(list)
    remaining_by_class = {label: target_count for label in class_indices}
    for group in groups:
        indices_by_label: Dict[int, list[int]] = defaultdict(list)
        for index in group:
            label = int(labels[index])
            if remaining_by_class[label] > 0:
                indices_by_label[label].append(index)
        for label, indices in indices_by_label.items():
            take_count = min(len(indices), remaining_by_class[label])
            if take_count == len(indices):
                selected_by_class[label].extend(indices)
            else:
                selected_by_class[label].extend(
                    rng.choice(indices, size=take_count, replace=False).tolist()
                )
            remaining_by_class[label] -= take_count
        if all(remaining == 0 for remaining in remaining_by_class.values()):
            break

    balanced_indices = np.concatenate([
        np.asarray(selected_by_class[label], dtype=int)
        for label in class_indices
    ])
    rng.shuffle(balanced_indices)
    balanced_counts = {label: target_count for label in class_indices}
    return balanced_indices, source_counts, balanced_counts


def run_model_crossval(
    model_name: str,
    base_dataset: UltrasoundDataset,
    device: torch.device,
    output_root: str,
    num_epochs: int = 15,
    batch_size: int = 4,
    num_workers: int = 0,
    val_fraction: float = 0.1,
    random_seed: int = 42,
    encoder_type: str = "efficientnet",
    encoder_kwargs=None,
    label_smoothing: float = 0.05,
    learning_rate: float = 1e-3,
    min_learning_rate: float = 0.0,
    hard_sample_gamma: float = 2.0,
    hard_sample_min_weight: float = 0.0,
    l1_lambda: float = 0.0,
    depth_loss_weight: float = 0.0,
    timepoint_loss_weight: float = 0.0,
    scale_reg_weight: float = 0.0,
    balance_train_classes_per_epoch: bool = False,
    balance_train_classes_fold: bool = False,
    uncertainty_curriculum: bool = False,
    uncertainty_curriculum_epochs: int = 8,
    uncertainty_curriculum_start_weight: float = 0.0,
    healthy_dataset: Optional[UltrasoundDataset] = None,
    fill_underrepresented_with_healthy: bool = False,
    concat_healthy_to_train: bool = False,
    healthy_sample_weight: float = 1.0,
    eval_only: bool = False,
    agp_eval_sample_indices: Optional[Tuple[int, ...]] = None,
    agp_mean_type: str = "constant",
    agp_post_activation: str = "softmax",
    agp_covariance_type: str = "diag",
    same_patient_contrastive: bool = False,
    contrastive_loss_weight: float = 0.1,
    contrastive_topk: int = 4,
    contrastive_temperature: float = 0.1,
    domain_adversarial_weight: float = 0.0,
    instance_domain_adversarial_weight: float = 0.0,
    synthetic_domain_adversarial_weight: float = 0.0,
    enable_diffusion_balancing: bool = False,
    diffusion_base_model: str = DEFAULT_DIFFUSION_BASE_MODEL,
    diffusion_prompt: str = DEFAULT_DIFFUSION_PROMPT,
    diffusion_cache_dir: str = DEFAULT_DIFFUSION_CACHE_DIR,
    diffusion_resume_lora_path: Optional[str] = None,
    diffusion_refresh_interval: int = 10,
    diffusion_top_instances_per_class: int = 64,
    diffusion_train_steps_per_epoch: int = 25,
    diffusion_train_batch_size: int = 1,
    diffusion_learning_rate: float = 1e-4,
    diffusion_image_size: int = 256,
    diffusion_inference_steps: int = 40,
    diffusion_guidance_scale: float = 7.0,
    diffusion_lora_rank: int = 4,
    diffusion_lora_alpha: int = 4,
    diffusion_synthetic_instances_per_exam: int = 4,
    diffusion_attention_source: str = "healthy",
    resume_existing: bool = False,
    gradcam_postprocess: bool = True,
    diffusion_postprocess: bool = True,
    class_weighting: str = "none",
    run_name: Optional[str] = None,
    eval_only_combined_gradcam_dir: Optional[str] = None,
) -> Dict[str, Any]:
    _validate_learning_rate_config(learning_rate, min_learning_rate)
    if eval_only_combined_gradcam_dir is not None and not eval_only:
        raise ValueError("eval_only_combined_gradcam_dir requires eval_only=True")
    if class_weighting not in {"none", "balanced"}:
        raise ValueError("class_weighting must be 'none' or 'balanced'")
    if not np.isfinite(synthetic_domain_adversarial_weight) or synthetic_domain_adversarial_weight < 0.0:
        raise ValueError(
            "synthetic_domain_adversarial_weight must be finite and non-negative, "
            f"got {synthetic_domain_adversarial_weight}"
        )
    if synthetic_domain_adversarial_weight > 0.0 and not enable_diffusion_balancing:
        raise ValueError(
            "synthetic_domain_adversarial_weight requires enable_diffusion_balancing"
        )
    if not hasattr(base_dataset, "exam_to_indices"):
        raise AttributeError("Base dataset must provide an exam_to_indices mapping")

    label_map = {0: 0, 1: 1, 2: 0}
    exam_ids, labels, patients = gather_exam_metadata(base_dataset, label_map)
    if not exam_ids:
        print(f"No exams available for {model_name} pipeline.")
        return {}

    exam_ids = np.array(exam_ids)
    labels = np.array(labels)
    patients = np.array(patients)

    unique_patients = np.unique(patients)
    n_splits = min(5, unique_patients.size)
    if n_splits < 2:
        print(f"Insufficient unique patients for cross-validation; aborting {model_name} pipeline.")
        return {}

    splitter = GroupKFold(n_splits=n_splits)
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    random.seed(random_seed)

    model_dir = _model_output_dir(output_root, model_name, run_name)
    if eval_only:
        for fold in range(1, n_splits + 1):
            checkpoint_path = os.path.abspath(os.path.join(model_dir, f"fold_{fold}", "model.pt"))
            if not os.path.isfile(checkpoint_path):
                raise FileNotFoundError(
                    f"Fold checkpoint missing: {checkpoint_path}. "
                    "Check --checkpoint-root and --models."
                )
    os.makedirs(model_dir, exist_ok=True)
    fold_metrics: list[Dict[str, float]] = []
    supports_combined_gradcam = model_name.lower() in {"agpmil", "mean", "meanpool", "image_mean"}
    if eval_only_combined_gradcam_dir is not None and not supports_combined_gradcam:
        print(
            f"[{model_name}] Combined test-set Grad-CAM is unsupported for this model; "
            "no combined figures will be created."
        )

    for fold, (train_val_idx, test_idx) in enumerate(splitter.split(np.zeros_like(labels), labels, patients), start=1):
        combined_gradcam_entries: Optional[list[Dict[str, Any]]] = (
            []
            if eval_only_combined_gradcam_dir is not None and supports_combined_gradcam
            else None
        )
        fold_dir = os.path.join(model_dir, f"fold_{fold}")
        metrics_path = os.path.join(fold_dir, "metrics.json")
        predictions_path = os.path.join(fold_dir, "predictions.json")
        ckpt_path = os.path.join(fold_dir, "model.pt")
        if resume_existing and not eval_only:
            existing_fold_metric = _load_json(metrics_path)
            existing_predictions = _load_json(predictions_path)
            if existing_fold_metric is not None and existing_predictions is not None:
                existing_fold_metric.setdefault("fold", fold)
                fold_metrics.append(existing_fold_metric)
                print(f"[{model_name}] Fold {fold}: found existing metrics at {metrics_path}; skipping training/evaluation.")
                continue
        reuse_checkpoint = resume_existing and os.path.isfile(ckpt_path)
        if reuse_checkpoint:
            print(f"[{model_name}] Fold {fold}: reusing checkpoint {ckpt_path} and evaluating only.")

        fold_train_val_idx = train_val_idx
        if balance_train_classes_fold:
            fold_train_val_idx, fold_source_counts, fold_balanced_counts = _balance_fold_indices(
                train_val_idx,
                labels,
                patients,
                random_seed + fold * 2039,
            )
            if fold_source_counts != fold_balanced_counts:
                _, source_patient_counts = np.unique(patients[train_val_idx], return_counts=True)
                _, balanced_patient_counts = np.unique(patients[fold_train_val_idx], return_counts=True)
                source_multi_exam_patients = int(np.sum(source_patient_counts >= 2))
                retained_multi_exam_patients = int(np.sum(balanced_patient_counts >= 2))
                print(
                    f"[{model_name}] Fold {fold}: class-balanced fold downsampling enabled | "
                    f"source counts {fold_source_counts} -> {fold_balanced_counts} | "
                    f"multi-exam patients {source_multi_exam_patients} -> {retained_multi_exam_patients}"
                )
            else:
                print(
                    f"[{model_name}] Fold {fold}: class-balanced fold downsampling requested, "
                    f"but found fewer than two classes: {fold_source_counts}"
                )

        train_indices, val_indices = split_train_val_indices(
            fold_train_val_idx.tolist(), labels, patients, val_fraction, random_seed
        )

        train_exams = exam_ids[fold_train_val_idx]
        test_exams = exam_ids[test_idx]

        train_dataset = ExamBagDataset(
            base_dataset,
            train_exams,
            label_map,
            uncertainty_curriculum=uncertainty_curriculum,
            uncertainty_curriculum_epochs=uncertainty_curriculum_epochs,
            uncertainty_curriculum_start_weight=uncertainty_curriculum_start_weight,
        )
        _set_dataset_phase(train_dataset, "train")
        test_dataset = ExamBagDataset(base_dataset, test_exams, label_map)
        _set_dataset_phase(test_dataset, "eval")

        train_dataset_for_loader = train_dataset
        train_label_counts = defaultdict(int)
        for exam_id in train_dataset.exam_ids:
            train_label_counts[train_dataset.get_exam_label(exam_id)] += 1

        sampled_healthy_supervised_dataset = None
        healthy_train_dataset = None
        healthy_label_counts = defaultdict(int)
        if healthy_dataset is not None and hasattr(healthy_dataset, "exam_to_indices"):
            healthy_label_map = {0: 0, 1: 0, 2: 0}
            healthy_train_dataset = ExamBagDataset(
                healthy_dataset,
                healthy_dataset.exam_to_indices.keys(),
                healthy_label_map,
                disable_depth=True,
                domain_label=1.0,
                sample_weight=healthy_sample_weight,
                classification_mask_override=1.0,
                uncertainty_curriculum=uncertainty_curriculum,
                uncertainty_curriculum_epochs=uncertainty_curriculum_epochs,
                uncertainty_curriculum_start_weight=uncertainty_curriculum_start_weight,
            )
            _set_dataset_phase(healthy_train_dataset, "train")
            for exam_id in healthy_train_dataset.exam_ids:
                healthy_label_counts[healthy_train_dataset.get_exam_label(exam_id)] += 1

        combined_train_label_counts = defaultdict(int, train_label_counts)
        if concat_healthy_to_train and healthy_train_dataset is not None and len(healthy_train_dataset) > 0:
            train_dataset_for_loader = ConcatDataset([train_dataset_for_loader, healthy_train_dataset])
            for label, count in healthy_label_counts.items():
                combined_train_label_counts[label] += count
            print(
                f"[{model_name}] Fold {fold}: concatenated all {len(healthy_train_dataset)} healthy exams "
                f"to training as label 0 with loss weight {healthy_sample_weight:g} "
                f"and depth supervision disabled | "
                f"train counts {dict(combined_train_label_counts)}"
            )
        elif concat_healthy_to_train and healthy_train_dataset is not None:
            print(f"[{model_name}] Fold {fold}: healthy concat requested, but healthy_dataset is empty")
        elif concat_healthy_to_train:
            print(f"[{model_name}] Fold {fold}: healthy concat requested, but no healthy_dataset is available")

        if fill_underrepresented_with_healthy and not concat_healthy_to_train and healthy_train_dataset is not None:
            target_count = max(combined_train_label_counts.values()) if combined_train_label_counts else 0
            healthy_class_count = combined_train_label_counts.get(0, 0)
            healthy_deficit = max(0, target_count - healthy_class_count)
            healthy_pool_size = len(healthy_train_dataset)
            if healthy_deficit > 0 and healthy_pool_size > 0:
                sampled_healthy_supervised_dataset = EpochResampledSubset(
                    healthy_train_dataset,
                    sample_count=healthy_deficit,
                    seed=random_seed + fold * 1009,
                )
                train_dataset_for_loader = ConcatDataset([train_dataset_for_loader, sampled_healthy_supervised_dataset])
                combined_train_label_counts[0] += healthy_deficit
                print(
                    f"[{model_name}] Fold {fold}: will resample {healthy_deficit} healthy exams "
                    f"each epoch {sampled_healthy_supervised_dataset.sampling_mode} with loss weight {healthy_sample_weight:g} "
                    f"to fill label 0 "
                    f"from {healthy_class_count} to {combined_train_label_counts[0]}"
                )
            elif healthy_deficit > 0:
                print(
                    f"[{model_name}] Fold {fold}: healthy balancing requested, but healthy_dataset is empty; "
                    "leaving supervised counts unchanged"
                )
            else:
                print(
                    f"[{model_name}] Fold {fold}: healthy balancing requested, but label 0 is not "
                    f"underrepresented (counts: {dict(combined_train_label_counts)})"
                )
        elif fill_underrepresented_with_healthy and not concat_healthy_to_train:
            print(f"[{model_name}] Fold {fold}: healthy balancing requested, but no healthy_dataset is available")

        if balance_train_classes_per_epoch:
            balance_labels = _classification_labels_for_epoch_balance(train_dataset_for_loader)
            balance_counts = defaultdict(int)
            for label in balance_labels:
                if label is not None:
                    balance_counts[int(label)] += 1
            if len(balance_counts) >= 2 and min(balance_counts.values()) > 0:
                train_dataset_for_loader = EpochClassBalancedSubset(
                    train_dataset_for_loader,
                    balance_labels,
                    seed=random_seed + fold * 2029,
                )
                balanced_count = min(balance_counts.values())
                combined_train_label_counts = defaultdict(
                    int,
                    {label: balanced_count for label in balance_counts},
                )
                print(
                    f"[{model_name}] Fold {fold}: class-balanced epoch subsampling enabled | "
                    f"source counts {dict(balance_counts)} -> "
                    f"{balanced_count} per class ({len(train_dataset_for_loader)} exams/epoch)"
                )
            else:
                print(
                    f"[{model_name}] Fold {fold}: class-balanced epoch subsampling requested, "
                    f"but found fewer than two valid classes: {dict(balance_counts)}"
                )

        diffusion_source_key = str(diffusion_attention_source or "healthy").strip().lower()
        if diffusion_source_key not in {"healthy", "train"}:
            raise ValueError("diffusion_attention_source must be 'healthy' or 'train'")
        diffusion_attention_dataset = train_dataset
        diffusion_train_all_candidates = False
        if diffusion_source_key == "healthy":
            if healthy_train_dataset is not None and len(healthy_train_dataset) > 0:
                diffusion_attention_dataset = healthy_train_dataset
                diffusion_train_all_candidates = True
                print(
                    f"[{model_name}] Fold {fold}: diffusion LoRA will train from "
                    f"{len(healthy_train_dataset)} healthy exams after MIL instance scoring"
                )
            else:
                print(
                    f"[{model_name}] Fold {fold}: diffusion source requested healthy_dataset, "
                    "but it is empty; falling back to supervised train exams"
                )
        else:
            print(
                f"[{model_name}] Fold {fold}: diffusion LoRA will train from supervised train exams "
                "after MIL instance scoring"
            )

        def _make_train_loader(dataset_for_loader: Dataset, epoch_seed_offset: int = 0) -> DataLoader:
            train_batch_sampler = None
            if same_patient_contrastive:
                train_batch_sampler = SamePatientPairBatchSampler(
                    dataset_for_loader,
                    batch_size=batch_size,
                    seed=random_seed + fold * 1009 + int(epoch_seed_offset),
                )
                paired_batch_count = len(train_batch_sampler)
                if paired_batch_count == 0:
                    print(f"[{model_name}] Fold {fold}: no patient-grouped batches found; using the regular shuffled sampler")
                    train_batch_sampler = None
                elif epoch_seed_offset == 0:
                    print(
                        f"[{model_name}] Fold {fold}: same-patient contrastive sampler enabled with "
                        f"{paired_batch_count} patient-grouped batches; singleton patients train without contrastive loss"
                    )
            return build_exam_dataloader(
                dataset_for_loader,
                batch_size=batch_size,
                shuffle=train_batch_sampler is None,
                num_workers=num_workers,
                batch_sampler=train_batch_sampler,
            )

        train_loader = build_exam_dataloader(
            train_dataset_for_loader,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        )
        eval_loader = build_exam_dataloader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        if uncertainty_curriculum:
            print(
                f"[{model_name}] Fold {fold}: uncertainty curriculum enabled | "
                f"gray-area loss weight ramps from {uncertainty_curriculum_start_weight:g} "
                f"to {getattr(base_dataset, 'gray_area_loss_weight', 1.0):g} "
                f"over {uncertainty_curriculum_epochs} epochs"
            )

        model = _create_mil_model(
            model_name=model_name,
            encoder_type=encoder_type,
            encoder_kwargs=encoder_kwargs,
            label_smoothing=label_smoothing,
            depth_loss_weight=depth_loss_weight,
            hard_sample_gamma=hard_sample_gamma,
            hard_sample_min_weight=hard_sample_min_weight,
            scale_reg_weight=scale_reg_weight,
            agp_mean_type=agp_mean_type,
            agp_post_activation=agp_post_activation,
            agp_covariance_type=agp_covariance_type,
            contrastive_loss_weight=contrastive_loss_weight if same_patient_contrastive else 0.0,
            contrastive_topk=contrastive_topk,
            contrastive_temperature=contrastive_temperature,
            domain_adversarial_weight=domain_adversarial_weight,
            instance_domain_adversarial_weight=instance_domain_adversarial_weight,
            synthetic_domain_adversarial_weight=synthetic_domain_adversarial_weight,
        )
        class_weighting_info = None

        def _update_class_weighting(dataset: Dataset) -> None:
            nonlocal class_weighting_info
            if class_weighting != "balanced":
                return
            info = _configure_class_weighting(model, dataset)
            if info != class_weighting_info:
                print(
                    f"[{model_name}] Fold {fold}: balanced class weighting | "
                    f"training exam counts {info['class_counts']} | "
                    f"weights [0, 1] = {info['class_weights']}"
                )
                if not all(info["class_counts"].values()):
                    print("Only one or no valid training classes; using unit class weights.")
                _save_json(os.path.join(fold_dir, "class_weighting.json"), info)
            class_weighting_info = info

        _update_class_weighting(train_dataset_for_loader)
        model.to(device)
        if isinstance(model, AGPMILModel):
            model.set_eval_agp_sample_indices(agp_eval_sample_indices)
            if agp_eval_sample_indices:
                print(f"[{model_name}] Fold {fold}: evaluating AGPMIL with AGP samples {agp_eval_sample_indices}")

        os.makedirs(fold_dir, exist_ok=True)
        if same_patient_contrastive and hasattr(model, "contrastive_pair_figure_path"):
            model.contrastive_pair_figure_path = os.path.join(fold_dir, "contrastive_pairs.png")

        if not eval_only and not reuse_checkpoint:
            trainable_params = filter(lambda p: p.requires_grad, model.parameters())
            optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=0.1)
            lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, num_epochs),
                eta_min=min_learning_rate,
            )
            accuracy_metric = LogitBinaryAccuracy(threshold=0.5).to(device)
            auc_metric = BinaryAUROC().to(device)
            metrics = {"accuracy": accuracy_metric, "auc": auc_metric}

            device_obj = device if isinstance(device, torch.device) else torch.device(device)
            amp_enabled = device_obj.type in {"cuda", "hip", "xpu"}
            fold_scaler = GradScaler(enabled=amp_enabled)
            epoch_begin_callback = None
            train_end_callback = None
            diffusion_synthetic_dataset = DynamicSyntheticExamDataset()
            diffusion_balancer = None

            def _curriculum_epoch_begin(epoch: int, loader: DataLoader, _trainer: AMPTrainer):
                _set_dataset_epoch(train_dataset_for_loader, epoch)
                if hasattr(loader, "batch_sampler") and hasattr(loader.batch_sampler, "set_epoch"):
                    loader.batch_sampler.set_epoch(epoch)
                return None

            if enable_diffusion_balancing:
                diffusion_balancer = StableDiffusionMILBalancer(
                    device=device,
                    output_dir=os.path.join(fold_dir, "generated"),
                    base_model=diffusion_base_model,
                    prompt=diffusion_prompt,
                    cache_dir=diffusion_cache_dir,
                    resume_lora_path=diffusion_resume_lora_path,
                    save_lora_dir=os.path.join(fold_dir, "diffusion_lora"),
                    refresh_interval=diffusion_refresh_interval,
                    top_instances_per_class=diffusion_top_instances_per_class,
                    train_steps_per_epoch=diffusion_train_steps_per_epoch,
                    train_batch_size=diffusion_train_batch_size,
                    learning_rate=diffusion_learning_rate,
                    image_size=diffusion_image_size,
                    inference_steps=diffusion_inference_steps,
                    guidance_scale=diffusion_guidance_scale,
                    lora_rank=diffusion_lora_rank,
                    lora_alpha=diffusion_lora_alpha,
                    synthetic_instances_per_exam=diffusion_synthetic_instances_per_exam,
                    generate_per_epoch=4,
                    random_seed=random_seed + fold * 1009,
                    postprocess_images=diffusion_postprocess,
                )

                def _diffusion_epoch_begin(epoch: int, _loader: DataLoader, _trainer: AMPTrainer):
                    assert diffusion_balancer is not None
                    should_refresh_diffusion = epoch == 1 or epoch % diffusion_balancer.refresh_interval == 0
                    if should_refresh_diffusion:
                        print(f"[diffusion] Fold {fold} epoch {epoch}: refreshing high-impact MIL instances")
                        diffusion_balancer.collect_top_attention_instances(
                            model=model,
                            exam_dataset=diffusion_attention_dataset,
                            label_counts=dict(combined_train_label_counts),
                            batch_size=batch_size,
                            num_workers=num_workers,
                            train_all_candidates=diffusion_train_all_candidates,
                        )
                        finite_lora_steps = diffusion_balancer.train_lora_one_epoch(epoch)
                        if diffusion_balancer.train_steps_per_epoch > 0 and finite_lora_steps == 0:
                            print(
                                f"[diffusion] Fold {fold} epoch {epoch}: skipping synthetic image generation "
                                "because no finite LoRA update completed"
                            )
                            synthetic_items = None
                        else:
                            synthetic_items = diffusion_balancer.make_synthetic_items(epoch)
                            diffusion_balancer.save_epoch_preview(epoch)
                        if synthetic_items is not None:
                            if synthetic_items or len(diffusion_synthetic_dataset) == 0:
                                diffusion_synthetic_dataset.set_items(synthetic_items)
                            else:
                                print(
                                    f"[diffusion] Fold {fold} epoch {epoch}: refresh produced no replacement "
                                    "synthetic exams; keeping the previous balanced training data"
                                )
                    else:
                        print(
                            f"[diffusion] Fold {fold} epoch {epoch}: reusing existing balanced training data; "
                            f"next diffusion refresh at epoch "
                            f"{epoch + (diffusion_balancer.refresh_interval - epoch % diffusion_balancer.refresh_interval)}"
                        )

                    loader_dataset = train_dataset_for_loader
                    if len(diffusion_synthetic_dataset) > 0:
                        loader_dataset = ConcatDataset([train_dataset_for_loader, diffusion_synthetic_dataset])
                        synthetic_label_counts = defaultdict(int)
                        for item in diffusion_synthetic_dataset.items:
                            synthetic_label_counts[int(float(item["Y"]))] += 1
                        final_label_counts = defaultdict(int, combined_train_label_counts)
                        for label, count in synthetic_label_counts.items():
                            final_label_counts[label] += count
                        print(
                            f"[diffusion] Fold {fold} epoch {epoch}: added {len(diffusion_synthetic_dataset)} "
                            f"synthetic exams to training only | train counts {dict(final_label_counts)}"
                        )
                    _update_class_weighting(loader_dataset)
                    return _make_train_loader(loader_dataset, epoch_seed_offset=epoch)

                def _diffusion_train_end(_trainer: AMPTrainer):
                    assert diffusion_balancer is not None
                    # Use full exam datasets, before any per-epoch subsampling.
                    real_projection_dataset = train_dataset
                    if healthy_train_dataset is not None and (
                        concat_healthy_to_train or fill_underrepresented_with_healthy
                        or diffusion_train_all_candidates
                    ):
                        real_projection_dataset = ConcatDataset([train_dataset, healthy_train_dataset])
                    diffusion_balancer.save_lora(
                        model=model,
                        real_dataset=real_projection_dataset,
                        synthetic_items=diffusion_synthetic_dataset.items,
                        test_dataset=test_dataset,
                    )

                epoch_begin_callback = _diffusion_epoch_begin
                train_end_callback = _diffusion_train_end
            else:
                train_loader = _make_train_loader(train_dataset_for_loader)

            if epoch_begin_callback is None:
                epoch_begin_callback = _curriculum_epoch_begin
            else:
                previous_epoch_begin_callback = epoch_begin_callback

                def _combined_epoch_begin(epoch: int, loader: DataLoader, trainer: AMPTrainer):
                    _curriculum_epoch_begin(epoch, loader, trainer)
                    maybe_loader = previous_epoch_begin_callback(epoch, loader, trainer)
                    if maybe_loader is not None:
                        _set_dataset_epoch(maybe_loader.dataset, epoch)
                        if hasattr(maybe_loader, "batch_sampler") and hasattr(maybe_loader.batch_sampler, "set_epoch"):
                            maybe_loader.batch_sampler.set_epoch(epoch)
                    return maybe_loader

                epoch_begin_callback = _combined_epoch_begin

            trainer = AMPTrainer(
                model=model,
                optimizer=optimizer,
                metrics_dict=metrics,
                obj_metric="accuracy",
                obj_metric_mode="max",
                device=device,
                disable_pbar=False,
                use_amp=amp_enabled,
                amp_dtype=torch.bfloat16,
                grad_scaler=fold_scaler,
                gradient_accumulation_steps=4,
                l1_lambda=l1_lambda,
                lr_scheduler=lr_scheduler,
                epoch_begin_callback=epoch_begin_callback,
                train_end_callback=train_end_callback,
                save_model_snapshots=not _model_uses_no_save_encoder(model),
                timepoint_loss_weight=timepoint_loss_weight,
            )

            print(f"[{model_name}] Fold {fold}/{n_splits} → train {len(train_dataset_for_loader)} exams | test {len(test_dataset)} exams")
            trainer.train(
                max_epochs=num_epochs,
                train_dataloader=train_loader,
                val_dataloader=eval_loader,
            )

            if _model_uses_no_save_encoder(model):
                print(f"[{model_name}] Fold {fold}: checkpoint saving skipped for frozen encoder {encoder_type}.")
            else:
                last_state = getattr(trainer, "_last_train_state_dict", None)
                state_to_save = last_state if last_state is not None else trainer.get_model_state_dict()
                _safe_torch_save(state_to_save, ckpt_path)
        else:
            load_fold_checkpoint(model, ckpt_path, device)

        _set_dataset_phase(train_dataset_for_loader, "eval")
        train_eval_loader = build_exam_dataloader(
            train_dataset_for_loader,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )
        train_logits, train_targets = _collect_classification_predictions(
            model,
            train_eval_loader,
            device,
        )
        train_threshold = _learn_accuracy_threshold(train_logits, train_targets)

        model.eval()
        all_logits = []
        all_targets = []
        all_borderline_masks = []
        all_depth_preds = []
        all_depth_targets = []
        all_depth_masks = []
        prediction_records: list[Dict[str, Any]] = []
        exam_offset = 0
        use_agp_uncertainty = model_name.lower() in {
            "agpmil",
            "sgpmil",
            "agpmil_lm",
            "agpmil_post",
            "agpmil_lm_post",
            "agpmil_lm_post_diag",
        }

        with torch.no_grad():
            for batch in eval_loader:
                batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
                model_out = model(
                    images=batch["images"],
                    scales=batch["scales"],
                    mask=batch.get("mask"),
                    raw_scales=batch.get("raw_scales"),
                    return_depth=True,
                    return_uncertainty=use_agp_uncertainty,
                )
                depth_pred = None
                agp_uncertainty = None
                if isinstance(model_out, tuple) and len(model_out) >= 3 and isinstance(model_out[2], dict):
                    bag_logits, depth_pred, agp_uncertainty = model_out[0], model_out[1], model_out[2]
                elif isinstance(model_out, tuple) and len(model_out) >= 2:
                    bag_logits, depth_pred = model_out[0], model_out[1]
                else:
                    bag_logits = model_out
                if isinstance(bag_logits, tuple):
                    bag_logits = bag_logits[0]
                bag_logits_tensor = bag_logits.detach().cpu().view(-1)
                target_batch = batch.get("classification_target", batch["Y"])
                target_flat = target_batch.detach().cpu().view(-1)
                if target_batch.dim() > 1:
                    target_flat = target_batch.view(target_batch.size(0), -1)[:, 0].detach().cpu().view(-1)
                if target_flat.numel() != bag_logits_tensor.numel():
                    target_flat = target_flat[: bag_logits_tensor.numel()]
                classification_mask_flat = None
                if "classification_mask" in batch:
                    classification_mask = batch["classification_mask"].detach().cpu()
                    if classification_mask.dim() > 1:
                        classification_mask = classification_mask.view(classification_mask.size(0), -1)[:, 0]
                    classification_mask_flat = classification_mask.view(-1)
                    if classification_mask_flat.numel() != bag_logits_tensor.numel():
                        classification_mask_flat = classification_mask_flat[: bag_logits_tensor.numel()]
                    valid_classification = classification_mask_flat > 0.5
                else:
                    valid_classification = torch.ones_like(target_flat, dtype=torch.bool)
                if "borderline_depth" in batch:
                    borderline_depth = batch["borderline_depth"].detach().cpu()
                    if borderline_depth.dim() > 1:
                        borderline_depth = borderline_depth.view(borderline_depth.size(0), -1)[:, 0]
                    borderline_depth_flat = borderline_depth.view(-1) > 0.5
                    if borderline_depth_flat.numel() != bag_logits_tensor.numel():
                        borderline_depth_flat = borderline_depth_flat[: bag_logits_tensor.numel()]
                else:
                    borderline_depth_flat = torch.zeros_like(target_flat, dtype=torch.bool)
                if "label_uncertainty" in batch:
                    label_uncertainty = batch["label_uncertainty"].detach().cpu()
                    if label_uncertainty.dim() > 1:
                        label_uncertainty = label_uncertainty.view(label_uncertainty.size(0), -1)[:, 0]
                    label_uncertainty_flat = label_uncertainty.view(-1)
                    if label_uncertainty_flat.numel() != bag_logits_tensor.numel():
                        label_uncertainty_flat = label_uncertainty_flat[: bag_logits_tensor.numel()]
                else:
                    label_uncertainty_flat = torch.zeros_like(target_flat, dtype=torch.float32)
                if "label_disagreement_entropy" in batch:
                    label_disagreement_entropy = batch["label_disagreement_entropy"].detach().cpu()
                    if label_disagreement_entropy.dim() > 1:
                        label_disagreement_entropy = label_disagreement_entropy.view(label_disagreement_entropy.size(0), -1)[:, 0]
                    label_disagreement_entropy_flat = label_disagreement_entropy.view(-1)
                    if label_disagreement_entropy_flat.numel() != bag_logits_tensor.numel():
                        label_disagreement_entropy_flat = label_disagreement_entropy_flat[: bag_logits_tensor.numel()]
                else:
                    label_disagreement_entropy_flat = torch.zeros_like(target_flat, dtype=torch.float32)
                agp_uncertainty_flat = {}
                if agp_uncertainty:
                    for uncertainty_key, uncertainty_value in agp_uncertainty.items():
                        if torch.is_tensor(uncertainty_value):
                            uncertainty_flat = uncertainty_value.detach().cpu().view(-1)
                            if uncertainty_flat.numel() != bag_logits_tensor.numel():
                                uncertainty_flat = uncertainty_flat[: bag_logits_tensor.numel()]
                            agp_uncertainty_flat[uncertainty_key] = uncertainty_flat

                batch_exam_ids = test_dataset.exam_ids[
                    exam_offset:exam_offset + bag_logits_tensor.numel()
                ]
                if len(batch_exam_ids) != bag_logits_tensor.numel():
                    raise RuntimeError(
                        f"[{model_name}] Fold {fold}: could not align evaluation logits with exam IDs"
                    )
                for record_idx, (exam_id, logit_value, target_value) in enumerate(zip(
                    batch_exam_ids,
                    bag_logits_tensor.tolist(),
                    target_flat.tolist(),
                )):
                    record = {
                        "exam_id": str(exam_id),
                        "logit": float(logit_value),
                        "probability": float(torch.sigmoid(torch.tensor(logit_value)).item()),
                        "target": float(target_value),
                        "classification_mask": (
                            float(classification_mask_flat[record_idx].item())
                            if classification_mask_flat is not None
                            else 1.0
                        ),
                        "borderline_depth": bool(borderline_depth_flat[record_idx].item()),
                        "label_uncertainty": float(label_uncertainty_flat[record_idx].item()),
                        "label_disagreement_entropy": float(label_disagreement_entropy_flat[record_idx].item()),
                    }
                    for uncertainty_key, uncertainty_flat in agp_uncertainty_flat.items():
                        record[uncertainty_key] = float(uncertainty_flat[record_idx].item())
                    prediction_records.append(record)
                exam_offset += bag_logits_tensor.numel()

                if valid_classification.any().item():
                    all_logits.append(bag_logits_tensor[valid_classification])
                    all_targets.append(target_flat[valid_classification])
                    all_borderline_masks.append(borderline_depth_flat[valid_classification])
                if depth_pred is not None and "depth" in batch:
                    depth_pred_flat = depth_pred.detach().cpu().view(-1)
                    depth_target = batch["depth"].detach().cpu()
                    if depth_target.dim() > 1:
                        depth_target = depth_target.view(depth_target.size(0), -1)[:, 0]
                    depth_target_flat = depth_target.view(-1)
                    if depth_target_flat.numel() != depth_pred_flat.numel():
                        depth_target_flat = depth_target_flat[: depth_pred_flat.numel()]
                    all_depth_preds.append(depth_pred_flat)
                    all_depth_targets.append(depth_target_flat)

                    if "depth_mask" in batch:
                        depth_mask = batch["depth_mask"].detach().cpu()
                        if depth_mask.dim() > 1:
                            depth_mask = depth_mask.view(depth_mask.size(0), -1)[:, 0]
                        depth_mask_flat = depth_mask.view(-1)
                        if depth_mask_flat.numel() != depth_pred_flat.numel():
                            depth_mask_flat = depth_mask_flat[: depth_pred_flat.numel()]
                        all_depth_masks.append(depth_mask_flat)

        if not all_logits:
            print(f"[{model_name}] Fold {fold} produced no test predictions.")
            continue

        logits_tensor = torch.cat(all_logits)
        targets_tensor = torch.cat(all_targets)
        fold_metric = _compute_classification_metrics(logits_tensor, targets_tensor)
        test_probabilities = torch.sigmoid(logits_tensor.float())
        fold_metric["train_learned_threshold"] = train_threshold
        fold_metric["accuracy_at_train_learned_threshold"] = float(
            ((test_probabilities >= train_threshold).float() == targets_tensor.float()).float().mean().item()
        )
        borderline_mask_tensor = (
            torch.cat(all_borderline_masks)
            if all_borderline_masks
            else torch.zeros_like(targets_tensor, dtype=torch.bool)
        )
        non_borderline_mask = ~borderline_mask_tensor
        fold_metric["non_borderline"] = _compute_classification_metrics(
            logits_tensor[non_borderline_mask],
            targets_tensor[non_borderline_mask],
        )
        fold_metric["borderline_n"] = int(borderline_mask_tensor.sum().item())
        if all_depth_preds and all_depth_targets:
            depth_pred_tensor = torch.cat(all_depth_preds)
            depth_target_tensor = torch.cat(all_depth_targets)
            if all_depth_masks:
                depth_mask_tensor = torch.cat(all_depth_masks) > 0.5
            else:
                depth_mask_tensor = torch.ones_like(depth_target_tensor, dtype=torch.bool)
            valid_depth = depth_mask_tensor & torch.isfinite(depth_target_tensor)
            if valid_depth.any().item():
                depth_diff = depth_pred_tensor[valid_depth] - depth_target_tensor[valid_depth]
                fold_metric["depth_mae"] = float(depth_diff.abs().mean().item())
                fold_metric["depth_rmse"] = float(torch.sqrt((depth_diff ** 2).mean()).item())
            else:
                fold_metric["depth_mae"] = float("nan")
                fold_metric["depth_rmse"] = float("nan")
        else:
            fold_metric["depth_mae"] = float("nan")
            fold_metric["depth_rmse"] = float("nan")
        fold_metric["fold"] = fold
        fold_metrics.append(fold_metric)
        depth_display = ""
        if not math.isnan(fold_metric["depth_mae"]):
            depth_display = f" | depth MAE {fold_metric['depth_mae']:.3f} | depth RMSE {fold_metric['depth_rmse']:.3f}"
        print(
            f"[{model_name}] Fold {fold} metrics: "
            f"accuracy {fold_metric['accuracy']:.4f} | AUROC {fold_metric['auc']:.4f}"
            f" | train-threshold accuracy {fold_metric['accuracy_at_train_learned_threshold']:.4f}"
            f" (threshold {train_threshold:.4f})"
            f" | non-borderline n={fold_metric['non_borderline']['n']} "
            f"accuracy {fold_metric['non_borderline']['accuracy']:.4f}"
            f"{depth_display}"
        )

        viz_dir = os.path.join(fold_dir, "viz")
        if model_name.lower() in {"agpmil", "mean", "meanpool", "image_mean"}:
            visualize_top_bag_instances(
                model=model,
                gradcam_postprocess=gradcam_postprocess,
                loader=eval_loader,
                device=device,
                output_dir=viz_dir,
                top_k=4,
                num_pos=4,
                num_neg=4,
                all_test_data=eval_only,
                combined_figure_entries=combined_gradcam_entries,
                fold_number=fold if combined_gradcam_entries is not None else None,
            )
            if combined_gradcam_entries is not None and eval_only_combined_gradcam_dir is not None:
                if combined_gradcam_entries:
                    combined_path = os.path.join(
                        eval_only_combined_gradcam_dir,
                        f"{model_name.lower()}_fold_{fold}_combined_test_set_gradcam.png",
                    )
                    saved_path = save_combined_test_set_gradcam(
                        combined_gradcam_entries,
                        combined_path,
                    )
                    print(f"[{model_name}] Fold {fold} combined Grad-CAM saved to {saved_path}")
                else:
                    print(f"[{model_name}] Fold {fold}: no valid Grad-CAM instances for combined figure.")

        _save_json(metrics_path, fold_metric)
        _save_json(
            predictions_path,
            {"model": model_name, "fold": fold, "predictions": prediction_records},
        )

    summary = _summarize_folds(fold_metrics)
    model_result = {"folds": fold_metrics, "summary": summary}
    _save_json(os.path.join(model_dir, "results.json"), model_result)

    summary_str_parts = []
    for key in ("accuracy", "auc", "f1", "sensitivity", "specificity", "depth_mae", "depth_rmse"):
        if key in summary:
            summary_str_parts.append(f"{key}: {summary[key]['mean']:.4f} ± {summary[key]['std']:.4f}")
    if "non_borderline" in summary and "accuracy" in summary["non_borderline"]:
        nb_summary = summary["non_borderline"]
        summary_str_parts.append(
            "non-borderline accuracy: "
            f"{nb_summary['accuracy']['mean']:.4f} ± {nb_summary['accuracy']['std']:.4f}"
        )
        if "auc" in nb_summary:
            summary_str_parts.append(
                "non-borderline AUROC: "
                f"{nb_summary['auc']['mean']:.4f} ± {nb_summary['auc']['std']:.4f}"
            )
    if summary_str_parts:
        print(f"[{model_name}] Summary → " + " | ".join(summary_str_parts))
    return model_result


def run_model_suite(
    base_dataset: UltrasoundDataset,
    healthy_dataset: Optional[UltrasoundDataset],
    device: torch.device,
    model_names: list[str],
    output_root: str,
    num_epochs: int = 15,
    batch_size: int = 4,
    num_workers: int = 0,
    val_fraction: float = 0.1,
    random_seed: int = 42,
    encoder_type: str = "efficientnet",
    encoder_kwargs=None,
    label_smoothing: float = 0.05,
    learning_rate: float = 1e-3,
    min_learning_rate: float = 0.0,
    hard_sample_gamma: float = 2.0,
    hard_sample_min_weight: float = 0.0,
    l1_lambda: float = 0.0,
    depth_loss_weight: float = 0.0,
    timepoint_loss_weight: float = 0.0,
    scale_reg_weight: float = 0.0,
    balance_train_classes_per_epoch: bool = False,
    balance_train_classes_fold: bool = False,
    uncertainty_curriculum: bool = False,
    uncertainty_curriculum_epochs: int = 8,
    uncertainty_curriculum_start_weight: float = 0.0,
    fill_underrepresented_with_healthy: bool = False,
    concat_healthy_to_train: bool = False,
    healthy_sample_weight: float = 1.0,
    eval_only: bool = False,
    agp_eval_sample_indices: Optional[Tuple[int, ...]] = None,
    agp_mean_type: str = "constant",
    agp_post_activation: str = "softmax",
    agp_covariance_type: str = "diag",
    same_patient_contrastive: bool = False,
    contrastive_loss_weight: float = 0.1,
    contrastive_topk: int = 4,
    contrastive_temperature: float = 0.1,
    domain_adversarial_weight: float = 0.0,
    instance_domain_adversarial_weight: float = 0.0,
    synthetic_domain_adversarial_weight: float = 0.0,
    enable_diffusion_balancing: bool = False,
    diffusion_base_model: str = DEFAULT_DIFFUSION_BASE_MODEL,
    diffusion_prompt: str = DEFAULT_DIFFUSION_PROMPT,
    diffusion_cache_dir: str = DEFAULT_DIFFUSION_CACHE_DIR,
    diffusion_resume_lora_path: Optional[str] = None,
    diffusion_refresh_interval: int = 10,
    diffusion_top_instances_per_class: int = 64,
    diffusion_train_steps_per_epoch: int = 25,
    diffusion_train_batch_size: int = 1,
    diffusion_learning_rate: float = 1e-4,
    diffusion_image_size: int = 256,
    diffusion_inference_steps: int = 40,
    diffusion_guidance_scale: float = 7.0,
    diffusion_lora_rank: int = 4,
    diffusion_lora_alpha: int = 4,
    diffusion_synthetic_instances_per_exam: int = 4,
    diffusion_attention_source: str = "healthy",
    resume_existing: bool = False,
    gradcam_postprocess: bool = True,
    diffusion_postprocess: bool = True,
    class_weighting: str = "none",
    run_name: Optional[str] = None,
    eval_only_combined_gradcam_dir: Optional[str] = None,
) -> Dict[str, Any]:
    if eval_only_combined_gradcam_dir is not None and not eval_only:
        raise ValueError("eval_only_combined_gradcam_dir requires eval_only=True")
    suite_results: Dict[str, Any] = {}
    for model_name in model_names:
        model_result_path = os.path.join(_model_output_dir(output_root, model_name, run_name), "results.json")
        if resume_existing and not eval_only:
            existing_model_result = _load_json(model_result_path)
            if existing_model_result is not None:
                suite_results[model_name] = existing_model_result
                print(f"[suite] {model_name}: found existing results at {model_result_path}; skipping method.")
                continue

        result = run_model_crossval(
            model_name=model_name,
            base_dataset=base_dataset,
            device=device,
            output_root=output_root,
            run_name=run_name,
            num_epochs=num_epochs,
            batch_size=batch_size,
            num_workers=num_workers,
            val_fraction=val_fraction,
            random_seed=random_seed,
            encoder_type=encoder_type,
            encoder_kwargs=encoder_kwargs,
            label_smoothing=label_smoothing,
            learning_rate=learning_rate,
            min_learning_rate=min_learning_rate,
            hard_sample_gamma=hard_sample_gamma,
            hard_sample_min_weight=hard_sample_min_weight,
            class_weighting=class_weighting,
            l1_lambda=l1_lambda,
            depth_loss_weight=depth_loss_weight,
            timepoint_loss_weight=timepoint_loss_weight,
            scale_reg_weight=scale_reg_weight,
            balance_train_classes_per_epoch=balance_train_classes_per_epoch,
            balance_train_classes_fold=balance_train_classes_fold,
            uncertainty_curriculum=uncertainty_curriculum,
            uncertainty_curriculum_epochs=uncertainty_curriculum_epochs,
            uncertainty_curriculum_start_weight=uncertainty_curriculum_start_weight,
            healthy_dataset=healthy_dataset,
            fill_underrepresented_with_healthy=fill_underrepresented_with_healthy,
            concat_healthy_to_train=concat_healthy_to_train,
            healthy_sample_weight=healthy_sample_weight,
            eval_only=eval_only,
            eval_only_combined_gradcam_dir=eval_only_combined_gradcam_dir,
            gradcam_postprocess=gradcam_postprocess,
            diffusion_postprocess=diffusion_postprocess,
            agp_eval_sample_indices=agp_eval_sample_indices,
            agp_mean_type=agp_mean_type,
            agp_post_activation=agp_post_activation,
            agp_covariance_type=agp_covariance_type,
            same_patient_contrastive=same_patient_contrastive,
            contrastive_loss_weight=contrastive_loss_weight,
            contrastive_topk=contrastive_topk,
            contrastive_temperature=contrastive_temperature,
            domain_adversarial_weight=domain_adversarial_weight,
            instance_domain_adversarial_weight=instance_domain_adversarial_weight,
            synthetic_domain_adversarial_weight=synthetic_domain_adversarial_weight,
            enable_diffusion_balancing=enable_diffusion_balancing,
            diffusion_base_model=diffusion_base_model,
            diffusion_prompt=diffusion_prompt,
            diffusion_cache_dir=diffusion_cache_dir,
            diffusion_resume_lora_path=diffusion_resume_lora_path,
            diffusion_refresh_interval=diffusion_refresh_interval,
            diffusion_top_instances_per_class=diffusion_top_instances_per_class,
            diffusion_train_steps_per_epoch=diffusion_train_steps_per_epoch,
            diffusion_train_batch_size=diffusion_train_batch_size,
            diffusion_learning_rate=diffusion_learning_rate,
            diffusion_image_size=diffusion_image_size,
            diffusion_inference_steps=diffusion_inference_steps,
            diffusion_guidance_scale=diffusion_guidance_scale,
            diffusion_lora_rank=diffusion_lora_rank,
            diffusion_lora_alpha=diffusion_lora_alpha,
            diffusion_synthetic_instances_per_exam=diffusion_synthetic_instances_per_exam,
            diffusion_attention_source=diffusion_attention_source,
            resume_existing=resume_existing,
        )
        suite_results[model_name] = result
    _save_json(os.path.join(output_root, "suite_results.json"), suite_results)
    return suite_results
