"""Training metrics and the mixed-precision trainer."""

import torch

import torchmetrics
import torch.nn.functional as F

from typing import Optional, Union, Dict, Tuple, Any

import copy

from contextlib import nullcontext

from torch.amp import GradScaler, autocast

from tqdm import tqdm

from torchmil.utils import Trainer

from torchmetrics.classification import BinaryAccuracy, BinaryF1Score, BinaryRecall, BinarySpecificity

from .data import _set_dataset_epoch

from .contrastive import (
    SYNTHETIC_DOMAIN_ADV_PAYLOAD_KEY,
    _append_synthetic_domain_adversarial_loss_from_batches,
    _save_contrastive_pair_figure,
)


def _primary_model_output(output):
    while isinstance(output, tuple):
        output = output[0]
    return output


def _timepoint_model_output(output):
    if isinstance(output, tuple) and len(output) > 1 and torch.is_tensor(output[1]):
        return output[1]
    return None


class LogitBinaryAccuracy(BinaryAccuracy):
    def __init__(self, threshold=0.5):
        super().__init__(threshold=threshold)

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        if preds.dim() > 1 and preds.size(-1) == 1:
            preds = preds.squeeze(-1)
        if target.dim() > 1 and target.size(-1) == 1:
            target = target.squeeze(-1)
        if preds.min() < 0.0 or preds.max() > 1.0:
            preds = preds.sigmoid()
        return super().update(preds, target)


class AMPTrainer(Trainer):
    """Trainer extension that adds optional mixed-precision training."""

    def __init__(
        self,
        *args,
        use_amp: bool = False,
        amp_dtype: torch.dtype = torch.float16,
        grad_scaler: Optional[GradScaler] = None,
        gradient_accumulation_steps: int = 1,
        l1_lambda: float = 0.0,
        lr_scheduler=None,
        epoch_begin_callback=None,
        train_end_callback=None,
        save_model_snapshots: bool = True,
        timepoint_loss_weight: float = 0.0,
        **kwargs,
    ) -> None:
        self._amp_requested = bool(use_amp)
        self.amp_dtype = amp_dtype
        self.grad_scaler = grad_scaler
        if gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be >= 1")
        self.grad_accum_steps = int(gradient_accumulation_steps)
        if l1_lambda < 0:
            raise ValueError("l1_lambda must be non-negative")
        self.l1_lambda = float(l1_lambda)
        self.lr_scheduler = lr_scheduler
        self.epoch_begin_callback = epoch_begin_callback
        self.train_end_callback = train_end_callback
        self.save_model_snapshots = bool(save_model_snapshots)
        if timepoint_loss_weight < 0.0:
            raise ValueError("timepoint_loss_weight must be non-negative")
        self.timepoint_loss_weight = float(timepoint_loss_weight)
        super().__init__(*args, **kwargs)

        device_obj = self.device if isinstance(self.device, torch.device) else torch.device(self.device)
        self._amp_device_type = device_obj.type
        device_supports_amp = self._amp_device_type in {"cuda", "hip", "xpu"}
        self._amp_enabled = self._amp_requested and device_supports_amp

        if self.grad_scaler is None:
            self.grad_scaler = GradScaler(init_scale=2**12, growth_factor=1.5, backoff_factor=0.5, growth_interval=100, enabled=self._amp_enabled) 

        if isinstance(self.grad_scaler, GradScaler) and not self._amp_enabled and self.grad_scaler.is_enabled():
            self.grad_scaler = GradScaler(enabled=False)

        self._use_scaler = (
            self._amp_enabled
            and isinstance(self.grad_scaler, GradScaler)
            and self.grad_scaler.is_enabled()
        )

    def train(
        self,
        max_epochs: int,
        train_dataloader: torch.utils.data.DataLoader,
        val_dataloader: torch.utils.data.DataLoader = None,
        test_dataloader: torch.utils.data.DataLoader = None,
    ) -> None:
        if val_dataloader is None:
            val_dataloader = train_dataloader

        if self.best_model_state_dict is None:
            self.best_obj_metric = float("-inf") if self.obj_metric_mode == "max" else float("inf")
            if self.save_model_snapshots:
                self.best_model_state_dict = self.get_model_state_dict()

        for epoch in range(1, max_epochs + 1):
            if self.epoch_begin_callback is not None:
                maybe_loader = self.epoch_begin_callback(epoch, train_dataloader, self)
                if maybe_loader is not None:
                    train_dataloader = maybe_loader

            train_metrics = self._shared_loop(train_dataloader, epoch=epoch, mode="train")
            self._log(train_metrics)
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
                current_lr = self.optimizer.param_groups[0]["lr"]
                self._print(f"Learning rate after epoch {epoch}: {current_lr:.6g}")
            torch.cuda.empty_cache()

            val_metrics = self._shared_loop(val_dataloader, epoch=epoch, mode="val")
            self._log(val_metrics)
            torch.cuda.empty_cache()

            if test_dataloader is not None:
                test_metrics = self._shared_loop(test_dataloader, epoch=epoch, mode="test")
                self._log(test_metrics)
                torch.cuda.empty_cache()

            current_metric = val_metrics[f"val/{self.obj_metric_name}"]
            self._print(
                f"Best {self.obj_metric_name}: {self.best_obj_metric}, "
                f"Current {self.obj_metric_name}: {current_metric}"
            )

            is_better = (
                current_metric > self.best_obj_metric
                if self.obj_metric_mode == "max"
                else current_metric < self.best_obj_metric
            )
            if is_better:
                self.best_obj_metric = current_metric
                if self.save_model_snapshots:
                    self.best_model_state_dict = self.get_model_state_dict()

        if self.train_end_callback is not None:
            self.train_end_callback(self)

    def _shared_loop(
        self,
        dataloader: torch.utils.data.DataLoader,
        epoch: int = 0,
        mode: str = "train",
    ) -> dict[str, float]:
        mode_lower = mode.lower()
        name_map = {"train": "Train", "val": "Validation", "test": "Test"}
        if mode_lower not in name_map:
            raise ValueError(f"Unsupported mode '{mode}'. Must be one of {tuple(name_map.keys())}.")

        is_train = mode_lower == "train"
        display_name = name_map[mode_lower]

        if is_train:
            self.model.train()
            wrapped_model = getattr(self.model, "model", self.model)
            if hasattr(wrapped_model, "contrastive_pair_buffer"):
                wrapped_model.contrastive_pair_buffer.clear()
            _set_dataset_epoch(dataloader.dataset, epoch)
            batch_sampler = getattr(dataloader, "batch_sampler", None)
            if hasattr(batch_sampler, "set_epoch"):
                batch_sampler.set_epoch(epoch)
        else:
            self.model.eval()

        pbar = tqdm(
            enumerate(dataloader), total=len(dataloader), disable=self.disable_pbar
        )
        pbar.set_description(f"[Epoch {epoch}] {display_name} ")

        loop_metrics_dict = self.metrics_dict
        for metric in loop_metrics_dict.values():
            metric.reset()
        loop_loss_dict: dict[str, torchmetrics.MeanMetric] = {"loss": torchmetrics.MeanMetric()}

        metrics: dict[str, float] = {}
        total_batches = len(dataloader)
        wrapped_model = getattr(self.model, "model", self.model)
        synthetic_adv_enabled = (
            float(getattr(wrapped_model, "synthetic_domain_adversarial_weight", 0.0)) > 0.0
        )
        pending_losses: list[torch.Tensor] = []
        pending_loss_values: list[float] = []
        pending_synthetic_payloads = []

        for batch_idx, batch in pbar:
            batch = batch.to(self.device)
            Y = batch["Y"]

            if is_train and (batch_idx % self.grad_accum_steps == 0):
                self.optimizer.zero_grad(set_to_none=True)

            autocast_ctx = (
                autocast(device_type=self._amp_device_type, dtype=self.amp_dtype)
                if self._amp_enabled
                else nullcontext()
            )

            with torch.set_grad_enabled(is_train):
                with autocast_ctx:
                    Y_pred, loss_dict = self.model.compute_loss(batch)

                if not isinstance(loss_dict, dict):
                    loss_dict = {"loss": loss_dict}
                else:
                    loss_dict = dict(loss_dict)
                synthetic_payload = loss_dict.pop(SYNTHETIC_DOMAIN_ADV_PAYLOAD_KEY, None)
                if is_train and synthetic_payload is not None:
                    pending_synthetic_payloads.append(synthetic_payload)
                if self.timepoint_loss_weight > 0.0 and "timepoint_Y" in batch:
                    timepoint_target = batch["timepoint_Y"]
                    timepoint_mask = batch.get("timepoint_mask")
                    logits_for_timepoint = _timepoint_model_output(Y_pred)
                    if torch.is_tensor(logits_for_timepoint):
                        if logits_for_timepoint.dim() > 1 and logits_for_timepoint.size(-1) == 1:
                            logits_for_timepoint = logits_for_timepoint.squeeze(-1)
                        timepoint_target = timepoint_target.to(
                            device=logits_for_timepoint.device,
                            dtype=logits_for_timepoint.dtype,
                        ).view_as(logits_for_timepoint)
                        if timepoint_mask is None:
                            timepoint_mask = torch.ones_like(timepoint_target)
                        else:
                            timepoint_mask = timepoint_mask.to(
                                device=logits_for_timepoint.device,
                                dtype=logits_for_timepoint.dtype,
                            ).view_as(logits_for_timepoint)
                        valid_timepoints = timepoint_mask > 0.5
                        if valid_timepoints.any().item():
                            timepoint_loss = F.binary_cross_entropy_with_logits(
                                logits_for_timepoint.float()[valid_timepoints],
                                timepoint_target.float()[valid_timepoints],
                            ) * self.timepoint_loss_weight
                            loss_dict["timepoint_loss"] = timepoint_loss
                            if "loss" in loss_dict:
                                loss_dict["loss"] = loss_dict["loss"] + timepoint_loss
                if is_train and self.l1_lambda > 0.0:
                    l1_term = sum(
                        param.abs().sum() for param in self.model.parameters() if param.requires_grad
                    )
                    loss_dict["l1_reg"] = self.l1_lambda * l1_term

                if "loss" in loss_dict:
                    loss_value = loss_dict["loss"]
                    loss_coef = 1.0
                    if (
                        self.annealing_scheduler_dict is not None
                        and "loss" in self.annealing_scheduler_dict
                    ):
                        loss_coef = self.annealing_scheduler_dict["loss"]()
                    loss = loss_coef * loss_value
                else:
                    loss = 0.0

                for loss_name, loss_value in loss_dict.items():
                    include_in_backward = "loss" not in loss_dict
                    if loss_name == "loss":
                        include_in_backward = False
                    elif loss_name == "l1_reg":
                        include_in_backward = True
                    elif (
                        self.annealing_scheduler_dict is not None
                        and loss_name in self.annealing_scheduler_dict
                    ):
                        include_in_backward = True

                    if include_in_backward:
                        coef = 1.0
                        if (
                            self.annealing_scheduler_dict is not None
                            and loss_name in self.annealing_scheduler_dict
                        ):
                            coef = self.annealing_scheduler_dict[loss_name]()
                        loss = loss + coef * loss_value

                    if loss_name != "loss":
                        if loss_name not in loop_loss_dict:
                            loop_loss_dict[loss_name] = torchmetrics.MeanMetric()
                        if torch.is_tensor(loss_value):
                            loop_loss_dict[loss_name].update(loss_value.detach().item())
                        else:
                            loop_loss_dict[loss_name].update(float(loss_value))

                if is_train and synthetic_adv_enabled:
                    if torch.is_tensor(loss):
                        pending_losses.append(loss)
                        pending_loss_values.append(loss.detach().item())
                    else:
                        loss_tensor = torch.as_tensor(loss, device=self.device, dtype=torch.float32)
                        pending_losses.append(loss_tensor)
                        pending_loss_values.append(float(loss))
                elif is_train:
                    loss_for_backward = loss / self.grad_accum_steps
                    if self._use_scaler:
                        self.grad_scaler.scale(loss_for_backward).backward()
                    else:
                        loss_for_backward.backward()
                    if torch.is_tensor(loss):
                        loop_loss_dict["loss"].update(loss.detach().item())
                    else:
                        loop_loss_dict["loss"].update(float(loss))
                else:
                    if torch.is_tensor(loss):
                        loop_loss_dict["loss"].update(loss.detach().item())
                    else:
                        loop_loss_dict["loss"].update(float(loss))

            if is_train:
                should_step = ((batch_idx + 1) % self.grad_accum_steps == 0) or ((batch_idx + 1) == total_batches)
                if should_step:
                    if synthetic_adv_enabled:
                        loss_for_backward = torch.stack(
                            [value.reshape(()) for value in pending_losses]
                        ).sum() / self.grad_accum_steps
                        synthetic_metrics = {"loss": loss_for_backward.new_zeros(())}
                        synthetic_autocast_ctx = (
                            autocast(device_type=self._amp_device_type, dtype=self.amp_dtype)
                            if self._amp_enabled
                            else nullcontext()
                        )
                        with synthetic_autocast_ctx:
                            _append_synthetic_domain_adversarial_loss_from_batches(
                                synthetic_metrics,
                                "loss",
                                pending_synthetic_payloads,
                            )
                        synthetic_adv_loss = synthetic_metrics.get("synthetic_domain_adv_loss")
                        synthetic_adv_value = 0.0
                        synthetic_adv_scale = len(pending_losses) / self.grad_accum_steps
                        if synthetic_adv_loss is not None:
                            loss_for_backward = loss_for_backward + (
                                synthetic_adv_loss * synthetic_adv_scale
                            )
                            synthetic_adv_value = synthetic_adv_loss.detach().item()
                            for loss_name, metric_value in synthetic_metrics.items():
                                if loss_name == "loss":
                                    continue
                                if loss_name not in loop_loss_dict:
                                    loop_loss_dict[loss_name] = torchmetrics.MeanMetric()
                                loop_loss_dict[loss_name].update(metric_value.detach().item())
                        metric_loss_share = (
                            synthetic_adv_value
                            * synthetic_adv_scale
                            / max(len(pending_loss_values), 1)
                        )
                        for loss_value in pending_loss_values:
                            loop_loss_dict["loss"].update(loss_value + metric_loss_share)

                        if self._use_scaler:
                            self.grad_scaler.scale(loss_for_backward).backward()
                        else:
                            loss_for_backward.backward()

                    if self._use_scaler:
                        self.grad_scaler.step(self.optimizer)
                        self.grad_scaler.update()
                    else:
                        self.optimizer.step()

                    if self.annealing_scheduler_dict is not None:
                        for annealing_scheduler in self.annealing_scheduler_dict.values():
                            annealing_scheduler.step()
                    if synthetic_adv_enabled:
                        pending_losses.clear()
                        pending_loss_values.clear()
                        pending_synthetic_payloads.clear()

            metric_pred = _primary_model_output(Y_pred)
            metric_target = batch.get("classification_target", Y)
            metric_mask = batch.get("classification_mask")
            if metric_mask is not None and torch.is_tensor(metric_pred):
                metric_pred_flat = metric_pred.view(-1)
                metric_target_flat = metric_target.view(-1)
                metric_mask_flat = metric_mask.to(
                    device=metric_pred_flat.device,
                    dtype=torch.float32,
                ).view(-1) > 0.5
                common_count = min(
                    metric_pred_flat.numel(),
                    metric_target_flat.numel(),
                    metric_mask_flat.numel(),
                )
                metric_pred = metric_pred_flat[:common_count][metric_mask_flat[:common_count]]
                metric_target = metric_target_flat[:common_count][metric_mask_flat[:common_count]]
            for metric_key in loop_metrics_dict.keys():
                if torch.is_tensor(metric_pred) and metric_pred.numel() == 0:
                    continue
                loop_metrics_dict[metric_key].update(metric_pred, metric_target)

            if batch_idx < (total_batches - 1):
                pbar.set_postfix(
                    {
                        f"{mode_lower}/{name}": metric.compute().item()
                        for name, metric in loop_loss_dict.items()
                    }
                )
            else:
                metrics = {
                    f"{mode_lower}/{name}": metric.compute().item()
                    for name, metric in loop_loss_dict.items()
                }
                metrics.update(
                    {
                        f"{mode_lower}/{name}": metric.compute().item()
                        for name, metric in loop_metrics_dict.items()
                    }
                )
                pbar.set_postfix(metrics)

            del batch, Y, Y_pred, loss

        pbar.close()
        if is_train:
            wrapped_model = getattr(self.model, "model", self.model)
            pair_path = getattr(wrapped_model, "contrastive_pair_figure_path", None)
            pair_records = getattr(wrapped_model, "contrastive_pair_buffer", None)
            if pair_path:
                _save_contrastive_pair_figure(pair_records or [], pair_path, epoch)
            if self.save_model_snapshots:
                self._last_train_state_dict = copy.deepcopy(wrapped_model.state_dict())
        return metrics
