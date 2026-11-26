"""Ultrasound image and exam-bag datasets, sampling, and loaders."""

import os
import albumentations as A
import h5py
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
import numpy as np
import cv2
import random
import math
import hashlib
from typing import Optional, Union, Dict, Tuple, Any
import pandas as pd
from PIL import Image, ImageFilter, ImageOps
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedGroupKFold
from datetime import datetime
from collections import defaultdict
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score
from torch.utils.data import Sampler
from torch.utils.data import ConcatDataset
from torchmil.data import collate_fn
from .config import IMAGENET_MEAN, IMAGENET_MEAN_RGB_255, IMAGENET_STD

def create_op_date_dict(file_paths):
    patient_dates = defaultdict(list)
    for file_path in file_paths:
        print(file_path)
        with h5py.File(file_path, 'r') as f:
            patient_id = f['patient_id'][()].decode('utf-8').lstrip('0')
            patient_dates[patient_id].append(datetime.now())  
    op_date_dict = {}
    for patient_id, _ in patient_dates.items():
        op_date_dict[patient_id] = 1
    return op_date_dict


def calculate_auc_safely(labels, predictions):
    labels = np.array(labels)
    predictions = np.array(predictions)
    valid_indices = ~np.isnan(predictions)
    filtered_labels = labels[valid_indices]
    filtered_predictions = predictions[valid_indices]
    if len(filtered_labels) < 2 or len(set(filtered_labels)) < 2:
        return None
    try:
        return roc_auc_score(filtered_labels, filtered_predictions)
    except Exception as e:
        print(f"Error calculating AUC: {str(e)}")
        return None


def normalize_patient_id(value) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if pd.isna(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    text = text.lstrip("0")
    return text or "0"


def normalize_hdf5_path(value) -> str:
    return (
        str(value)
        .strip()
        .replace("/Users/maukap/Documents/Samples_24_11", "/loctmp/kam39793/data")
        .replace(".raw", ".hdf5")
    )


def _find_excel_column(columns, candidates):
    normalized_candidates = {
        candidate.lower().replace(" ", "").replace("_", "").replace("-", "")
        for candidate in candidates
    }
    for column in columns:
        normalized_column = str(column).strip().lower().replace(" ", "").replace("_", "").replace("-", "")
        if normalized_column in normalized_candidates:
            return column
    return None


def _safe_output_sheet_name(base_name, existing_names):
    sheet_name = str(base_name)[:31]
    if sheet_name not in existing_names:
        return sheet_name
    for suffix_idx in range(1, 100):
        suffix = f"_{suffix_idx}"
        candidate = f"{str(base_name)[:31 - len(suffix)]}{suffix}"
        if candidate not in existing_names:
            return candidate
    raise ValueError(f"Could not create a unique Excel sheet name for {base_name!r}")


def _used_exam_records(dataset) -> pd.DataFrame:
    records = []
    for exam_id in sorted(getattr(dataset, "exam_to_indices", {}).keys()):
        indices = dataset.exam_to_indices[exam_id]
        if not indices:
            continue
        _image_entry, label, _scale, patient_id, _points, file_path, has_single_distance, _exam_id = dataset.data[indices[0]]
        exam_id_text = str(exam_id)
        exam_date = exam_id_text.split("_", 1)[1] if "_" in exam_id_text else ""
        records.append(
            {
                "PatientenID": patient_id,
                "exam_date": exam_date,
                "exam_id": exam_id_text,
                "FilePath": file_path,
                "label": int(label),
                "depth": getattr(dataset, "depth_by_exam_id", {}).get(exam_id_text, np.nan),
                "timepoint": getattr(dataset, "timepoint_by_exam_id", {}).get(exam_id_text, np.nan),
                "classification_mask": getattr(dataset, "classification_mask_by_exam_id", {}).get(exam_id_text, np.nan),
                "classification_eval_mask": getattr(dataset, "classification_eval_mask_by_exam_id", {}).get(exam_id_text, np.nan),
                "borderline_depth": getattr(dataset, "borderline_depth_by_exam_id", {}).get(exam_id_text, False),
                "has_single_distance": has_single_distance,
                "sample_count": len(indices),
            }
        )
    return pd.DataFrame.from_records(records)


def export_used_excel(
    excel_path,
    output_path,
    dataset,
    clinical_sheet_name="Complete_final",
    manifest_sheet_name="Used_examinations",
):
    """Write a filtered copy of the clinical workbook for the exams in a dataset."""
    excel_path = os.path.expanduser(str(excel_path))
    output_path = os.path.expanduser(str(output_path))
    used_exams = _used_exam_records(dataset)
    used_patient_ids = {
        normalize_patient_id(patient_id)
        for patient_id in used_exams.get("PatientenID", pd.Series(dtype=object)).tolist()
    }
    used_exam_ids = {str(exam_id) for exam_id in used_exams.get("exam_id", pd.Series(dtype=object)).tolist()}
    used_paths = {
        normalize_hdf5_path(file_path)
        for file_path in used_exams.get("FilePath", pd.Series(dtype=object)).tolist()
    }

    sheets = pd.read_excel(excel_path, sheet_name=None)
    clinical_df = sheets.get(clinical_sheet_name)
    if clinical_df is not None and not used_exams.empty:
        clinical_patient_col = _find_excel_column(
            clinical_df.columns,
            ("PatientenID", "patient_id", "patient id", "patientid"),
        )
        age_at_op_col = _find_excel_column(
            clinical_df.columns,
            ("Alter bei OP", "AlterbeiOP", "age_at_op", "age at op"),
        )
        if clinical_patient_col is not None and age_at_op_col is not None:
            age_by_patient = (
                clinical_df.drop_duplicates(subset=clinical_patient_col, keep="first")
                .assign(_normalized_patient_id=lambda df: df[clinical_patient_col].apply(normalize_patient_id))
                .set_index("_normalized_patient_id")[age_at_op_col]
                .to_dict()
            )
            insert_at = used_exams.columns.get_loc("PatientenID") + 1
            used_exams.insert(
                insert_at,
                "Alter bei OP",
                used_exams["PatientenID"].apply(lambda value: age_by_patient.get(normalize_patient_id(value), np.nan)),
            )
    filtered_sheets = {}
    sheet_counts = {}
    patient_columns = ("PatientenID", "patient_id", "patient id", "patientid")
    path_columns = ("FilePath", "file_path", "file path", "path", "hdf5_path", "raw_path")
    exam_columns = ("exam_id", "exam id", "ExaminationID", "examination_id")

    for sheet_name, sheet_df in sheets.items():
        filtered_df = sheet_df.copy()
        original_rows = len(filtered_df)
        patient_col = _find_excel_column(filtered_df.columns, patient_columns)
        path_col = _find_excel_column(filtered_df.columns, path_columns)
        exam_col = _find_excel_column(filtered_df.columns, exam_columns)

        mask = pd.Series(True, index=filtered_df.index)
        applied_filter = False
        if path_col is not None:
            mask &= filtered_df[path_col].apply(normalize_hdf5_path).isin(used_paths)
            applied_filter = True
        if exam_col is not None:
            mask &= filtered_df[exam_col].astype(str).isin(used_exam_ids)
            applied_filter = True
        if patient_col is not None:
            patient_mask = filtered_df[patient_col].apply(normalize_patient_id).isin(used_patient_ids)
            if applied_filter:
                mask &= patient_mask
            else:
                mask = patient_mask
                applied_filter = True

        if applied_filter:
            filtered_df = filtered_df.loc[mask].copy()
        filtered_sheets[sheet_name] = filtered_df
        sheet_counts[sheet_name] = {
            "before": int(original_rows),
            "after": int(len(filtered_df)),
            "filtered": bool(applied_filter),
        }

    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with pd.ExcelWriter(output_path) as writer:
        written_sheet_names = set()
        for sheet_name, sheet_df in filtered_sheets.items():
            safe_sheet_name = _safe_output_sheet_name(sheet_name, written_sheet_names)
            sheet_df.to_excel(writer, sheet_name=safe_sheet_name, index=False)
            written_sheet_names.add(safe_sheet_name)
        manifest_name = _safe_output_sheet_name(manifest_sheet_name, written_sheet_names)
        used_exams.to_excel(writer, sheet_name=manifest_name, index=False)

    return {
        "output_path": output_path,
        "patient_count": len(used_patient_ids),
        "exam_count": len(used_exam_ids),
        "sheet_counts": sheet_counts,
    }


class UltrasoundDataset(Dataset):
    def __init__(
        self,
        file_paths,
        patient_ids,
        transform=None,
        measurement_df=None,
        excel_path="~/image_ml/scar.xlsx",
        dataset_type="Primary",
        processor=None,
        fixed_depth_mean=None,
        fixed_depth_std=None,
        fixed_scale_mean=None,
        fixed_scale_std=None,
        augment_mode="always",
        filter_rmt=False,
        wavelet_enhance=False,
        wavelet_strength=0.35,
        wavelet_levels=1,
        classification_target="pre_post",
        depth_classification_threshold=2.0,
        depth_classification_gray_zone_upper=None,
        gray_area_loss_weight=1.0,
        classification_excel_column=None,
        excel_filter_missing="strict",
    ):
        self.transform = transform
        self.data = []
        self.scan_masks = []
        self.dataset_type = dataset_type
        self.positive_count = 0
        self.negative_count = 0
        self.positive_depth_count = 0
        self.negative_depth_count = 0
        self.processor = processor
        valid_classification_targets = {"pre_post", "depth_threshold", "depth_timepoint", "excel_column"}
        if classification_target not in valid_classification_targets:
            raise ValueError(
                f"classification_target must be one of {valid_classification_targets}, got {classification_target}"
            )
        self.classification_target = classification_target
        self.classification_excel_column = classification_excel_column
        if excel_filter_missing not in {"strict", "depth-threshold", "depth-threshold-required"}:
            raise ValueError(
                "excel_filter_missing must be 'strict', 'depth-threshold', or 'depth-threshold-required'"
            )
        self.excel_filter_missing = excel_filter_missing
        if self.classification_target == "excel_column" and (
            not isinstance(classification_excel_column, str) or not classification_excel_column.strip()
        ):
            raise ValueError("classification_excel_column is required for excel_column classification")
        self.depth_classification_threshold = float(depth_classification_threshold)
        self.depth_classification_gray_zone_upper = (
            None
            if depth_classification_gray_zone_upper is None
            else float(depth_classification_gray_zone_upper)
        )
        self.gray_area_loss_weight = float(gray_area_loss_weight)
        if (
            self.depth_classification_gray_zone_upper is not None
            and self.depth_classification_gray_zone_upper <= self.depth_classification_threshold
        ):
            raise ValueError(
                "depth_classification_gray_zone_upper must be greater than "
                f"depth_classification_threshold ({self.depth_classification_threshold:g}), "
                f"got {self.depth_classification_gray_zone_upper:g}"
            )
        if not (0.0 <= self.gray_area_loss_weight <= 1.0):
            raise ValueError(f"gray_area_loss_weight must be in [0, 1], got {self.gray_area_loss_weight}")
        valid_modes = {"always", "train_only", "never"}
        if augment_mode not in valid_modes:
            raise ValueError(f"augment_mode must be one of {valid_modes}, got {augment_mode}")
        self._augment_mode = augment_mode
        self._current_phase = "train"
        self.wavelet_enhance = bool(wavelet_enhance)
        self.wavelet_strength = float(wavelet_strength)
        self.wavelet_levels = int(wavelet_levels)
        if self.wavelet_strength < 0.0:
            raise ValueError(f"wavelet_strength must be non-negative, got {self.wavelet_strength}")
        if self.wavelet_levels < 1:
            raise ValueError(f"wavelet_levels must be positive, got {self.wavelet_levels}")

        self._fallback_to_tensor = transforms.ToTensor()
        self._fallback_normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        df = pd.read_excel(excel_path, sheet_name="Complete_final")
        excel_niche_flags = None
        if self.classification_target == "excel_column":
            if self.classification_excel_column not in df.columns:
                raise ValueError(
                    f"Classification column {self.classification_excel_column!r} not found in Complete_final"
                )
            raw_flags = df[self.classification_excel_column].replace(r"^\s*$", np.nan, regex=True)
            excel_niche_flags = pd.to_numeric(raw_flags, errors="coerce")
            invalid_flags = raw_flags.notna() & ~excel_niche_flags.isin([0, 1])
            if invalid_flags.any():
                raise ValueError(
                    f"Classification column {self.classification_excel_column!r} must contain only 0/1 "
                    f"or missing values; found {int(invalid_flags.sum())} invalid rows"
                )
        df['PatientenID'] = df['PatientenID'].apply(
            lambda x: str(int(x)) if isinstance(x, float) and x.is_integer() else str(x)
        )
        df["depth_pre_OP"] = df["Nischentiefe vor OP"]
        df["depth_post_OP"] = df["Nischentiefe nach OP"]
        patient_df = df.drop_duplicates(subset="PatientenID", keep="first").copy()
        if filter_rmt == True:
            keep_rmt_after_filter = (
                patient_df["depth_pre_OP"].isna()
                | patient_df["depth_post_OP"].isna()
                | (patient_df["depth_post_OP"] > patient_df["depth_pre_OP"])
            )
            excluded_rmt_count = int((~keep_rmt_after_filter).sum())
            if excluded_rmt_count:
                print(
                    f"Excluding {excluded_rmt_count} patients with post-OP RMT "
                    "not greater than pre-OP RMT"
                )
            patient_df = patient_df.loc[keep_rmt_after_filter].copy()
        self.df = df.copy()
        self.patient_df = patient_df.copy()
        patient_row_by_id = {
            str(row["PatientenID"]): row
            for _, row in patient_df.iterrows()
        }
        measurement_df['FilePath'] = (
            measurement_df['FilePath']
              .str.replace("/Users/maukap/Documents/Samples_24_11", "/loctmp/kam39793/data", regex=False)
              .str.replace(".raw", ".hdf5", regex=False)
        )
        if 'HasSingleDistance' not in measurement_df.columns:
            measurement_df['HasSingleDistance'] = False
        patient_ids_set = set(patient_ids)
        labels_by_patient_date = {}
        depth_by_patient_date = {}
        timepoint_by_patient_date = {}
        classification_mask_by_patient_date = {}
        classification_eval_mask_by_patient_date = {}
        borderline_depth_by_patient_date = {}
        label_uncertainty_by_patient_date = {}
        label_disagreement_entropy_by_patient_date = {}
        missing_depth_target_count = 0
        excluded_missing_post_depth_count = 0
        excluded_excel_niche_count = 0
        missing_excel_flag_count = 0
        retained_excel_fallback_count = 0
        gray_zone_depth_target_count = 0
        depths_pre = []
        depths_post = []
        scales = []

        def post_op_depth_threshold_label_mask_and_borderline(depth_value):
            depth_float = float(depth_value)
            if not math.isfinite(depth_float) or depth_float > self.depth_classification_threshold:
                return None
            return 0, 1.0, 1.0, False, 0.0, 0.0

        for file_path in file_paths:
            with h5py.File(file_path, 'r') as f:
                try:
                    scale = self.df.loc[self.df['FilePath'] == file_path, 'Scale'].values[0]
                except (IndexError, KeyError):
                    scale = np.nan
                scales.append(scale)
                patient_id = f['patient_id'][()].decode('utf-8').lstrip('0')
                date_str = f['date_str'][()].decode('utf-8')
                if patient_id in patient_row_by_id and not "Healthy" in file_path:
                    patient_row = patient_row_by_id[patient_id]
                    op_date = pd.to_datetime(patient_row["OP-Datum"])
                    if patient_id == "1205169":
                        print(f"Patient {patient_id} | Exam date: {date_str} | OP date: {op_date.date()}")
                    pre_depth = patient_row["depth_pre_OP"]
                    post_depth = patient_row["depth_post_OP"]
                    date_obj = datetime.strptime(date_str, "%Y-%m-%d")
                    if date_obj > op_date:
                        if self.classification_target == "excel_column":
                            niche_flag = excel_niche_flags.loc[patient_row.name]
                            missing_flag = pd.isna(niche_flag)
                            require_depth = self.excel_filter_missing == "depth-threshold-required"
                            if missing_flag:
                                missing_excel_flag_count += 1
                                if self.excel_filter_missing != "depth-threshold":
                                    continue
                            elif not require_depth and int(niche_flag) == 1:
                                excluded_excel_niche_count += 1
                                continue
                            if missing_flag or require_depth:
                                if pd.isna(post_depth) or not math.isfinite(float(post_depth)):
                                    continue
                                if post_op_depth_threshold_label_mask_and_borderline(post_depth) is None:
                                    continue
                                if missing_flag:
                                    retained_excel_fallback_count += 1
                        depth_for_label = post_depth
                        timepoint_label = 0
                        classification_mask = 1.0
                        classification_eval_mask = 1.0
                        is_borderline_depth = False
                        label_uncertainty = 0.0
                        label_disagreement_entropy = 0.0
                        if self.classification_target in {"depth_threshold", "depth_timepoint"}:
                            threshold_result = post_op_depth_threshold_label_mask_and_borderline(depth_for_label)
                            if threshold_result is None:
                                if not math.isfinite(float(depth_for_label)):
                                    excluded_missing_post_depth_count += 1
                                continue
                            (
                                label,
                                classification_mask,
                                classification_eval_mask,
                                is_gray_zone,
                                label_uncertainty,
                                label_disagreement_entropy,
                            ) = threshold_result
                            if is_gray_zone:
                                gray_zone_depth_target_count += 1
                            is_borderline_depth = bool(is_gray_zone)
                        else:
                            label = timepoint_label
                        depths_post.append(post_depth)
                        labels_by_patient_date[(patient_id, date_str)] = label
                        depth_by_patient_date[(patient_id, date_str)] = depth_for_label
                        timepoint_by_patient_date[(patient_id, date_str)] = timepoint_label
                        classification_mask_by_patient_date[(patient_id, date_str)] = classification_mask
                        classification_eval_mask_by_patient_date[(patient_id, date_str)] = classification_eval_mask
                        borderline_depth_by_patient_date[(patient_id, date_str)] = is_borderline_depth
                        label_uncertainty_by_patient_date[(patient_id, date_str)] = label_uncertainty
                        label_disagreement_entropy_by_patient_date[(patient_id, date_str)] = label_disagreement_entropy
                    elif date_obj <= op_date:
                        depths_pre.append(pre_depth)
                        depth_for_label = pre_depth
                        timepoint_label = 1
                        classification_mask = 1.0
                        classification_eval_mask = 1.0
                        is_borderline_depth = False
                        label_uncertainty = 0.0
                        label_disagreement_entropy = 0.0
                        if self.classification_target in {"depth_threshold", "depth_timepoint"}:
                            label = 1
                        else:
                            label = timepoint_label
                        labels_by_patient_date[(patient_id, date_str)] = label
                        depth_by_patient_date[(patient_id, date_str)] = depth_for_label
                        timepoint_by_patient_date[(patient_id, date_str)] = timepoint_label
                        classification_mask_by_patient_date[(patient_id, date_str)] = classification_mask
                        classification_eval_mask_by_patient_date[(patient_id, date_str)] = classification_eval_mask
                        borderline_depth_by_patient_date[(patient_id, date_str)] = is_borderline_depth
                        label_uncertainty_by_patient_date[(patient_id, date_str)] = label_uncertainty
                        label_disagreement_entropy_by_patient_date[(patient_id, date_str)] = label_disagreement_entropy
                elif "Healthy" in file_path:
                    if self.classification_target == "excel_column":
                        label = 0
                        classification_mask = 0.0
                        classification_eval_mask = 0.0
                    elif self.classification_target in {"depth_threshold", "depth_timepoint"}:
                        missing_depth_target_count += 1
                        label = 0
                        classification_mask = 0.0
                        classification_eval_mask = 0.0
                    else:
                        depths_pre.append(0.0)
                        depths_post.append(0.0)
                        label = 2
                        classification_mask = 1.0
                        classification_eval_mask = 1.0
                    labels_by_patient_date[(patient_id, date_str)] = label
                    timepoint_by_patient_date[(patient_id, date_str)] = np.nan
                    classification_mask_by_patient_date[(patient_id, date_str)] = classification_mask
                    classification_eval_mask_by_patient_date[(patient_id, date_str)] = classification_eval_mask
                    borderline_depth_by_patient_date[(patient_id, date_str)] = False
                    label_uncertainty_by_patient_date[(patient_id, date_str)] = 0.0
                    label_disagreement_entropy_by_patient_date[(patient_id, date_str)] = 0.0
        dates_by_patient_timepoint = defaultdict(list)
        for (patient_id, date_str), _label in labels_by_patient_date.items():
            timepoint_label = timepoint_by_patient_date.get((patient_id, date_str), np.nan)
            if pd.isna(timepoint_label):
                continue
            dates_by_patient_timepoint[(patient_id, int(timepoint_label))].append(date_str)
        duplicate_patient_timepoint_keys = {
            key for key, dates in dates_by_patient_timepoint.items()
            if len(set(dates)) > 1
        }
        if duplicate_patient_timepoint_keys:
            excluded_exam_count = 0
            labels_before_timepoint_filter = dict(labels_by_patient_date)
            labels_by_patient_date = {
                key: label
                for key, label in labels_by_patient_date.items()
                if (
                    pd.isna(timepoint_by_patient_date.get(key, np.nan))
                    or (key[0], int(timepoint_by_patient_date[key])) not in duplicate_patient_timepoint_keys
                )
            }
            for _, dates in dates_by_patient_timepoint.items():
                if len(set(dates)) > 1:
                    excluded_exam_count += len(set(dates))
            preview = {}
            for patient_id, timepoint_label in sorted(duplicate_patient_timepoint_keys)[:5]:
                dates = sorted(set(dates_by_patient_timepoint[(patient_id, timepoint_label)]))
                preview[f"{patient_id}:timepoint{timepoint_label}"] = [
                    {
                        "date": date,
                        "class_label": labels_before_timepoint_filter.get((patient_id, date)),
                        "depth": depth_by_patient_date.get((patient_id, date)),
                    }
                    for date in dates
                ]
            print(
                f"Excluding {excluded_exam_count} exams from "
                f"{len(duplicate_patient_timepoint_keys)} patient/timepoint groups with multiple dates. "
                f"Examples: {preview}"
            )
        self.depth_by_exam_id = {
            f"{patient_id}_{date_str}": depth
            for (patient_id, date_str), depth in depth_by_patient_date.items()
            if (patient_id, date_str) in labels_by_patient_date
        }
        self.timepoint_by_exam_id = {
            f"{patient_id}_{date_str}": label
            for (patient_id, date_str), label in timepoint_by_patient_date.items()
            if (patient_id, date_str) in labels_by_patient_date
        }
        self.classification_mask_by_exam_id = {
            f"{patient_id}_{date_str}": mask
            for (patient_id, date_str), mask in classification_mask_by_patient_date.items()
            if (patient_id, date_str) in labels_by_patient_date
        }
        self.classification_eval_mask_by_exam_id = {
            f"{patient_id}_{date_str}": mask
            for (patient_id, date_str), mask in classification_eval_mask_by_patient_date.items()
            if (patient_id, date_str) in labels_by_patient_date
        }
        self.borderline_depth_by_exam_id = {
            f"{patient_id}_{date_str}": bool(is_borderline)
            for (patient_id, date_str), is_borderline in borderline_depth_by_patient_date.items()
            if (patient_id, date_str) in labels_by_patient_date
        }
        self.label_uncertainty_by_exam_id = {
            f"{patient_id}_{date_str}": float(uncertainty)
            for (patient_id, date_str), uncertainty in label_uncertainty_by_patient_date.items()
            if (patient_id, date_str) in labels_by_patient_date
        }
        self.label_disagreement_entropy_by_exam_id = {
            f"{patient_id}_{date_str}": float(entropy)
            for (patient_id, date_str), entropy in label_disagreement_entropy_by_patient_date.items()
            if (patient_id, date_str) in labels_by_patient_date
        }
        if self.classification_target == "excel_column":
            post_op_rule = (
                f"Excel column {self.classification_excel_column!r} is present (0 or 1) and "
                f"finite post-OP depth <= {self.depth_classification_threshold:g}."
                if self.excel_filter_missing == "depth-threshold-required"
                else f"Excel column {self.classification_excel_column!r} is 0; "
                "1 means niche remains and excludes the post-OP exam."
            )
            print(
                f"{self.dataset_type.capitalize()} classification target: "
                "pre-OP is positive; post-OP is negative only when "
                f"{post_op_rule}"
            )
            missing_policy = (
                "exclude post-OP exams"
                if self.excel_filter_missing != "depth-threshold"
                else f"keep only finite post-OP depth <= {self.depth_classification_threshold:g}"
            )
            print(f"Missing Excel values ({self.excel_filter_missing}): {missing_policy}.")
            print(
                f"Excluded {excluded_excel_niche_count} post-OP files with niche flag 1; "
                f"{missing_excel_flag_count} post-OP files had missing flags "
                f"({retained_excel_fallback_count} retained by depth fallback)."
            )
        if self.classification_target in {"depth_threshold", "depth_timepoint"}:
            print(
                f"{self.dataset_type.capitalize()} classification target: "
                "pre-OP is positive; post-OP is negative only with finite "
                f"Nischentiefe <= {self.depth_classification_threshold:g}; "
                "missing/non-finite or above-threshold post-OP depth excludes the exam."
            )
            if excluded_missing_post_depth_count:
                print(
                    f"Excluded {excluded_missing_post_depth_count} post-OP files "
                    "without usable Nischentiefe."
                )
            if self.classification_target == "depth_timepoint":
                print(
                    f"{self.dataset_type.capitalize()} auxiliary classification target: "
                    "pre-OP is positive, post-OP is negative."
                )
            if missing_depth_target_count:
                print(
                    f"Keeping {missing_depth_target_count} files without usable depth; "
                    "they are masked out of depth-threshold classification."
                )
        if not fixed_scale_mean:
            self.scale_mean = np.mean(scales)
        else:
            self.scale_mean = fixed_scale_mean if fixed_scale_mean is not None else 1.0
        if not fixed_scale_std:
            self.scale_std = np.std(scales)
        else:
            self.scale_std = fixed_scale_std if fixed_scale_std is not None else 1.0
        depths_pre = [d for d in depths_pre if not pd.isna(d)]
        depths_post = [d for d in depths_post if not pd.isna(d)]
        if not fixed_depth_mean:
            self.depth_mean = np.mean(depths_pre + depths_post)
        else:
            self.depth_mean = fixed_depth_mean if fixed_depth_mean is not None else 0.0
        if not fixed_depth_std:
            self.depth_std = np.std(depths_pre + depths_post)
        else:
            self.depth_std = fixed_depth_std if fixed_depth_std is not None else 1.0
        self.data = []
        with ThreadPoolExecutor(max_workers=15) as executor:
            futures = []
            for file_path in file_paths:
                futures.append(executor.submit(
                    self._process_file_single_image, file_path, measurement_df,
                    patient_ids_set, labels_by_patient_date, self.processor
                ))
            for future in as_completed(futures):
                file_entries = future.result()
                if file_entries is not None:
                    for entry in file_entries:
                        *sample_fields, scan_mask = entry
                        self.data.append(tuple(sample_fields))
                        self.scan_masks.append(scan_mask)
                        label_val = sample_fields[1]
                        if label_val == 1:
                            self.positive_count += 1
                            depth_val = self.depth_by_exam_id.get(sample_fields[7], np.nan)
                            if pd.notna(depth_val) and math.isfinite(float(depth_val)):
                                self.positive_depth_count += 1
                        elif label_val == 0:
                            self.negative_count += 1
                            depth_val = self.depth_by_exam_id.get(sample_fields[7], np.nan)
                            if pd.notna(depth_val) and math.isfinite(float(depth_val)):
                                self.negative_depth_count += 1
        positive_count = 0
        negative_count = 0
        for (_, _), label in labels_by_patient_date.items():
            if label == 1:
                positive_count += 1
            elif label == 0:
                negative_count += 1
        print(f"Positive labels examination: {positive_count}")
        print(f"Negative labels examination: {negative_count}")
        print(f"{self.dataset_type.capitalize()} dataset loaded with {len(self.data)} single-image samples.")
        print(f"Positive samples: {self.positive_count}, Negative samples: {self.negative_count}")
        print(
            f"Positive samples with depth info: {self.positive_depth_count}/{self.positive_count}"
        )
        print(
            f"Negative samples with depth info: {self.negative_depth_count}/{self.negative_count}"
        )

        # ADDED: build exam -> indices map (within this dataset)
        self.exam_to_indices = defaultdict(list)
        for idx, entry in enumerate(self.data):
            exam_id = entry[7]
            self.exam_to_indices[exam_id].append(idx)
        self.print_point_loss_annotation_examples(max_examples=5)

    @staticmethod
    def map_points_by_similarity(index_img, raw_img, centroids, normalized):
        if normalized:
            inv_mean = np.array([0.48145466, 0.4578275, 0.40821073])
            inv_std = np.array([0.26862954, 0.26130258, 0.27577711])
            if raw_img.dtype == np.float32 and raw_img.max() <= 1.0:
                raw_img = (raw_img * inv_std + inv_mean) * 255.0
                raw_img = np.clip(raw_img, 0, 255).astype(np.uint8)
            elif raw_img.dtype == np.float32 and raw_img.max() > 1.0:
                raw_img = (raw_img / 255.0 * inv_std + inv_mean) * 255.0
                raw_img = np.clip(raw_img, 0, 255).astype(np.uint8)
        if len(index_img.shape) == 3:
            index_gray = cv2.cvtColor(index_img, cv2.COLOR_BGR2GRAY)
        else:
            index_gray = index_img.copy()
        if len(raw_img.shape) == 3:
            raw_gray = cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY)
        else:
            raw_gray = raw_img.copy()
        index_gray = cv2.equalizeHist(index_gray)
        raw_gray = cv2.equalizeHist(raw_gray)
        orb = cv2.ORB_create(nfeatures = 10000)
        k1, d1 = orb.detectAndCompute(index_gray, None)
        k2, d2 = orb.detectAndCompute(raw_gray, None)
        if d1 is None or d2 is None or len(k1) < 4 or len(k2) < 4:
            return []
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(d1, d2)
        matches = sorted(matches, key = lambda x:x.distance)
        if len(matches) < 12:
            return []
        pts_mod = np.float32([k1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        pts_raw = np.float32([k2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        try:
            H, match_mask = cv2.findHomography(pts_mod, pts_raw, method=cv2.RANSAC, ransacReprojThreshold=5.0)
        except Exception:
            return []
        if H is None or match_mask is None:
            return []
        inlier_mask = match_mask.reshape(-1).astype(bool)
        inlier_count = int(inlier_mask.sum())
        inlier_ratio = inlier_count / max(len(matches), 1)
        if inlier_count < 12 or inlier_ratio < 0.08:
            return []

        projected_inliers = cv2.perspectiveTransform(pts_mod[inlier_mask], H).reshape(-1, 2)
        raw_inliers = pts_raw[inlier_mask].reshape(-1, 2)
        reproj_errors = np.linalg.norm(projected_inliers - raw_inliers, axis=1)
        if reproj_errors.size == 0 or float(np.median(reproj_errors)) > 6.0 or float(np.sqrt(np.mean(reproj_errors ** 2))) > 10.0:
            return []

        index_h, index_w = index_gray.shape[:2]
        raw_h, raw_w = raw_gray.shape[:2]
        corners = np.array(
            [[[0.0, 0.0]], [[index_w - 1.0, 0.0]], [[index_w - 1.0, index_h - 1.0]], [[0.0, index_h - 1.0]]],
            dtype=np.float32,
        )
        warped_corners = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
        corner_bounds_ok = (
            (warped_corners[:, 0] >= -0.25 * raw_w)
            & (warped_corners[:, 0] <= 1.25 * raw_w)
            & (warped_corners[:, 1] >= -0.25 * raw_h)
            & (warped_corners[:, 1] <= 1.25 * raw_h)
        )
        if int(corner_bounds_ok.sum()) < 3:
            return []
        warped_area = abs(float(cv2.contourArea(warped_corners.astype(np.float32))))
        raw_area = float(max(raw_h * raw_w, 1))
        area_ratio = warped_area / raw_area
        if area_ratio < 0.05 or area_ratio > 20.0:
            return []

        if len(centroids) == 0:
            return []
        annot_mod = np.array(centroids, dtype=np.float32).reshape(-1, 1, 2)
        annot_raw = cv2.perspectiveTransform(annot_mod, H)
        annot_raw = annot_raw.reshape(-1, 2)
        mapped_points = [
            tuple(map(float, pt))
            for pt in annot_raw
            if 0 <= float(pt[0]) < raw_w and 0 <= float(pt[1]) < raw_h
        ]
        if len(mapped_points) < min(2, len(centroids)):
            return []
        return mapped_points

    @staticmethod
    def extract_yellow_centroids(jpg_path, debug=False):
        if not os.path.exists(jpg_path):
            return []
        img = cv2.imread(jpg_path)
        if img is None:
            return []
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower_yel = np.array([20, 60, 60])
        upper_yel = np.array([60, 255, 255])
        mask = cv2.inRange(hsv, lower_yel, upper_yel)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        rect_width, rect_height = 30, 30
        img_h, img_w = mask.shape
        x1 = img_w - rect_width
        y1 = img_h - rect_height
        x2 = img_w
        y2 = img_h
        cv2.rectangle(mask, (x1, y1), (x2, y2), 0, thickness=-1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        max_centroids = 5
        centroids = []
        for cnt in contours:
            if len(centroids) == max_centroids:
                break
            M = cv2.moments(cnt)
            if M["m00"] > 0:
                cx2 = int(M["m10"]/M["m00"])
                cy2 = int(M["m01"]/M["m00"])
                if cx2 < 10:
                    continue
                if centroids:
                    prev_cx, prev_cy = centroids[-1]
                    dist = np.sqrt((cx2 - prev_cx)**2 + (cy2 - prev_cy)**2)
                    if dist < 3:
                        continue
                centroids.append((cx2, cy2))
        return centroids

    @staticmethod
    def create_attention_mask(raw_img, mapped_points, radius=5, line_thickness=20, blur_ksize=51, blur_sigma=10):
        if len(raw_img.shape) == 3:
            mask = np.full(raw_img.shape[:2], fill_value=0, dtype=np.float32)
        else:
            mask = np.full((336, 336), fill_value=0, dtype=np.float32)
        for x, y in mapped_points:
            if 0 <= int(y) < mask.shape[0] and 0 <= int(x) < mask.shape[1]:
                mask[int(y), int(x)] = 1.0
                # cv2.circle(mask, (int(x), int(y)), radius, 1.0, -1)
        return mask

    @staticmethod
    def create_measurement_point_masks(
        raw_img: np.ndarray,
        mapped_points,
        sigma: float = 3.0,
        point_count: int = 2,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(raw_img.shape) == 3:
            height, width = raw_img.shape[:2]
        else:
            height, width = raw_img.shape[:2] if raw_img.ndim == 2 else (336, 336)

        target = np.zeros((point_count, height, width), dtype=np.float32)
        valid_points = [
            (float(x), float(y))
            for x, y in mapped_points[:point_count]
            if 0 <= float(x) < width and 0 <= float(y) < height
        ]
        if len(valid_points) < point_count:
            return torch.from_numpy(target), torch.tensor(0.0, dtype=torch.float32)

        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        sigma_sq = max(float(sigma) ** 2, 1e-6)
        for channel, (x, y) in enumerate(valid_points[:point_count]):
            heat = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2.0 * sigma_sq))
            max_val = float(heat.max())
            if max_val > 0.0:
                heat = heat / max_val
            target[channel] = heat.astype(np.float32)
        return torch.from_numpy(target), torch.tensor(1.0, dtype=torch.float32)

    @staticmethod
    def create_measurement_distance_targets(
        raw_img: np.ndarray,
        mapped_points,
        scale: float = 1.0,
        max_distances: int = 10,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(raw_img.shape) == 3:
            height, width = raw_img.shape[:2]
        else:
            height, width = raw_img.shape[:2] if raw_img.ndim == 2 else (336, 336)

        valid_points = [
            (float(x), float(y))
            for x, y in mapped_points
            if 0 <= float(x) < width and 0 <= float(y) < height
        ]
        distances = np.zeros((max_distances,), dtype=np.float32)
        distance_mask = np.zeros((max_distances,), dtype=np.float32)
        if len(valid_points) < 2:
            return torch.from_numpy(distances), torch.from_numpy(distance_mask)

        scale_value = float(scale) if math.isfinite(float(scale)) else 1.0
        scale_value = max(scale_value, 1e-8)
        distance_values = []
        for idx_a in range(len(valid_points)):
            x_a, y_a = valid_points[idx_a]
            for idx_b in range(idx_a + 1, len(valid_points)):
                x_b, y_b = valid_points[idx_b]
                distance_values.append(math.sqrt((x_b - x_a) ** 2 + (y_b - y_a) ** 2) * scale_value)

        if not distance_values:
            return torch.from_numpy(distances), torch.from_numpy(distance_mask)
        distance_values = distance_values[:max_distances]
        distances[:len(distance_values)] = np.asarray(distance_values, dtype=np.float32)
        distance_mask[:len(distance_values)] = 1.0
        return torch.from_numpy(distances), torch.from_numpy(distance_mask)

    def print_point_loss_annotation_examples(self, max_examples: int = 5) -> None:
        shown = 0
        overlay_dir = os.path.join("point_loss_annotation_examples", self.dataset_type.lower())
        os.makedirs(overlay_dir, exist_ok=True)
        print(f"[point_loss] Example annotations for {self.dataset_type} dataset:")
        for entry in self.data:
            image_entry, label, _scale, patient_id, mapped_points, file_path, _has_single_distance, exam_id = entry
            if len(mapped_points) < 2:
                continue
            raw_scale = float(_scale) * float(self.scale_std) + float(self.scale_mean)
            if isinstance(image_entry, torch.Tensor):
                height, width = int(image_entry.shape[-2]), int(image_entry.shape[-1])
                image_np = np.zeros((height, width, 3), dtype=np.uint8)
            else:
                image_np = np.asarray(image_entry, dtype=np.uint8)
            distances, distance_mask = self.create_measurement_distance_targets(image_np, mapped_points, scale=raw_scale)
            valid_distances = distances[distance_mask > 0.5].tolist()
            if not valid_distances:
                continue
            index_image = file_path.replace(".hdf5", ".index.jpg")
            if not os.path.exists(index_image):
                index_image = file_path.replace(".hdf5", ".raw").replace(".raw", ".index.jpg")
            rounded_points = [(round(float(x), 2), round(float(y), 2)) for x, y in mapped_points]
            rounded_distances = [round(float(value), 5) for value in valid_distances]
            overlay = self.render_mapped_point_overlay(image_np, mapped_points)
            overlay_name = f"{shown + 1:02d}_{hashlib.sha1(file_path.encode('utf-8')).hexdigest()[:10]}.jpg"
            overlay_path = os.path.join(overlay_dir, overlay_name)
            cv2.imwrite(overlay_path, overlay)
            print(
                f"[point_loss] {shown + 1}/{max_examples} | source={self.dataset_type} | "
                f"label={label} | patient={patient_id} | exam={exam_id}"
            )
            print(f"[point_loss]   data={file_path}")
            print(f"[point_loss]   index_image={index_image}")
            print(f"[point_loss]   overlay_image={overlay_path}")
            print(f"[point_loss]   mapped_points={rounded_points}")
            print(f"[point_loss]   scaled_pair_distances={rounded_distances}")
            shown += 1
            if shown >= max_examples:
                break
        if shown == 0:
            print(f"[point_loss] No examples with at least two mapped annotation points found in {self.dataset_type}.")

    @staticmethod
    def render_mapped_point_overlay(image_np: np.ndarray, mapped_points) -> np.ndarray:
        image = np.asarray(image_np)
        if image.ndim == 2:
            overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[-1] == 3:
            overlay = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            overlay = image[..., :3].copy()
        overlay = np.ascontiguousarray(overlay)
        height, width = overlay.shape[:2]
        valid_points = [
            (int(round(float(x))), int(round(float(y))))
            for x, y in mapped_points
            if 0 <= float(x) < width and 0 <= float(y) < height
        ]
        for idx_a in range(len(valid_points)):
            for idx_b in range(idx_a + 1, len(valid_points)):
                cv2.line(overlay, valid_points[idx_a], valid_points[idx_b], (255, 220, 0), 1, lineType=cv2.LINE_AA)
        for idx, (x, y) in enumerate(valid_points, start=1):
            cv2.circle(overlay, (x, y), 6, (0, 0, 255), thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(overlay, (x, y), 8, (255, 255, 255), thickness=1, lineType=cv2.LINE_AA)
            cv2.putText(
                overlay,
                str(idx),
                (min(x + 8, width - 12), max(y - 8, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                lineType=cv2.LINE_AA,
            )
        return overlay

    def set_augmentation_phase(self, phase: str):
        if phase not in {"train", "eval"}:
            raise ValueError("phase must be 'train' or 'eval'")
        self._current_phase = phase

    def get_augmentation_phase(self) -> str:
        return self._current_phase

    def _is_augmentation_active(self) -> bool:
        if self._augment_mode == "never":
            return False
        if self._augment_mode == "train_only" and self._current_phase != "train":
            return False
        return True

    @staticmethod
    def _haar_decompose_2d(channel: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        even_h = channel.shape[0] - (channel.shape[0] % 2)
        even_w = channel.shape[1] - (channel.shape[1] % 2)
        x = channel[:even_h, :even_w]
        a = x[0::2, 0::2]
        b = x[0::2, 1::2]
        c = x[1::2, 0::2]
        d = x[1::2, 1::2]
        ll = (a + b + c + d) * 0.5
        lh = (a - b + c - d) * 0.5
        hl = (a + b - c - d) * 0.5
        hh = (a - b - c + d) * 0.5
        return ll, lh, hl, hh

    @staticmethod
    def _haar_reconstruct_2d(
        ll: np.ndarray,
        lh: np.ndarray,
        hl: np.ndarray,
        hh: np.ndarray,
        output_shape: Tuple[int, int],
    ) -> np.ndarray:
        a = (ll + lh + hl + hh) * 0.5
        b = (ll - lh + hl - hh) * 0.5
        c = (ll + lh - hl - hh) * 0.5
        d = (ll - lh - hl + hh) * 0.5
        out = np.zeros((ll.shape[0] * 2, ll.shape[1] * 2), dtype=np.float32)
        out[0::2, 0::2] = a
        out[0::2, 1::2] = b
        out[1::2, 0::2] = c
        out[1::2, 1::2] = d
        return out[:output_shape[0], :output_shape[1]]

    @classmethod
    def _enhance_channel_with_haar(
        cls,
        channel: np.ndarray,
        strength: float,
        levels: int,
    ) -> np.ndarray:
        original_shape = channel.shape
        work = channel.astype(np.float32)
        pad_h = work.shape[0] % 2
        pad_w = work.shape[1] % 2
        if pad_h or pad_w:
            work = np.pad(work, ((0, pad_h), (0, pad_w)), mode="edge")

        details = []
        approx = work
        max_levels = max(1, int(levels))
        for _ in range(max_levels):
            if min(approx.shape) < 2:
                break
            level_shape = approx.shape
            ll, lh, hl, hh = cls._haar_decompose_2d(approx)
            details.append((lh, hl, hh, level_shape))
            approx = ll

        detail_gain = 1.0 + float(strength)
        for lh, hl, hh, level_shape in reversed(details):
            approx = cls._haar_reconstruct_2d(
                approx,
                lh * detail_gain,
                hl * detail_gain,
                hh * detail_gain,
                level_shape,
            )
        return approx[:original_shape[0], :original_shape[1]]

    @classmethod
    def enhance_image_with_wavelet(
        cls,
        image_np: np.ndarray,
        strength: float = 0.35,
        levels: int = 1,
    ) -> np.ndarray:
        if strength <= 0.0:
            return image_np
        if image_np.ndim == 2:
            enhanced = cls._enhance_channel_with_haar(image_np, strength, levels)
            return np.clip(enhanced, 0, 255).astype(np.uint8)

        ycrcb = cv2.cvtColor(image_np, cv2.COLOR_RGB2YCrCb)
        y = ycrcb[..., 0]
        ycrcb[..., 0] = np.clip(
            cls._enhance_channel_with_haar(y, strength, levels),
            0,
            255,
        ).astype(np.uint8)
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)

    def _process_file_single_image(self, file_path, measurement_df, patient_ids_set, labels_by_patient_date, processor=None):
        results = []
        try:
            with h5py.File(file_path, 'r') as f:
                patient_id = f['patient_id'][()].decode('utf-8').lstrip('0')
                date_str = f['date_str'][()].decode('utf-8')
                scale = measurement_df.loc[measurement_df['FilePath'] == file_path, 'Scale'].values[0]
                if patient_id not in patient_ids_set:
                    return None
                if (patient_id, date_str) not in labels_by_patient_date:
                    return None
                label = labels_by_patient_date[(patient_id, date_str)]
                scale_standardized = (scale - self.scale_mean) / self.scale_std
                image = np.fliplr(f['image'][:]).astype(np.uint8)
                image = cv2.cvtColor(
                    cv2.resize(image, (336, 336), interpolation=cv2.INTER_CUBIC),
                    cv2.COLOR_GRAY2RGB
                )
                raw_path = file_path.replace('.hdf5', '.raw')
                jpg_path = raw_path.replace('.raw', '.index.jpg')
                centroids = []
                mapped_points = []
                if os.path.exists(jpg_path) and not 'Healthy' in jpg_path:
                    centroids = self.extract_yellow_centroids(jpg_path, debug=False)
                    index_img = cv2.imread(jpg_path)
                    raw_img = image
                    if index_img is not None and raw_img is not None and centroids:
                        mapped_points = self.map_points_by_similarity(index_img, raw_img, centroids, False)
                        if isinstance(self.transform, transforms.Compose):
                            crop_t = next((t for t in self.transform.transforms
                                           if isinstance(t, transforms.CenterCrop)), None)
                            if crop_t is not None:
                                if isinstance(crop_t.size, (tuple, list)):
                                    crop_h, crop_w = crop_t.size
                                else:
                                    crop_h = crop_w = crop_t.size
                                raw_h, raw_w = raw_img.shape[:2]
                                offset_y = (raw_h - crop_h) // 2
                                offset_x = (raw_w - crop_w) // 2
                                mapped_points = [
                                    (x - offset_x, y - offset_y)
                                    for x, y in mapped_points
                                ]
                                mapped_points = [
                                    (x, y) for x, y in mapped_points
                                    if 0 <= x < crop_w and 0 <= y < crop_h
                                ]
                has_single_distance = False
                if file_path in measurement_df['FilePath'].values:
                    has_single_distance = measurement_df.loc[measurement_df['FilePath'] == file_path, 'HasSingleDistance'].values[0]
                exam_id = f"{patient_id}_{date_str}"
                scan_mask = self.create_scan_mask(image)
                results.append((image.copy(), label, torch.tensor(scale_standardized, dtype=torch.float32),
                                patient_id, mapped_points, file_path, has_single_distance, exam_id, scan_mask))
            return results
        except Exception as e:
            print(f"Exception processing file {file_path}: {str(e)}")
            exit()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_entry, label, scale, patient_id, mapped_points, file_path, has_single_distance, exam_id = self.data[idx]
        raw_scale = float(scale) * float(self.scale_std) + float(self.scale_mean)
        depth = -999
        depth_val = getattr(self, "depth_by_exam_id", {}).get(exam_id, np.nan)
        if pd.notna(depth_val) and math.isfinite(float(depth_val)):
            depth = depth_val
        elif self.classification_target == "pre_post":
            patient_rows = getattr(self, "patient_df", pd.DataFrame())
            patient_match = patient_rows.loc[patient_rows["PatientenID"] == patient_id] if not patient_rows.empty else patient_rows
            if not patient_match.empty:
                if label == 1:
                    depth = patient_match["depth_pre_OP"].values[0]
                elif label == 0:
                    depth = patient_match["depth_post_OP"].values[0]
        if isinstance(image_entry, torch.Tensor):
            image_np = image_entry.detach().cpu().clamp(0, 1)
            image_np = (image_np.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        else:
            image_np = np.array(image_entry, dtype=np.uint8)

        mask_np = self.create_attention_mask(image_np, mapped_points)
        point_mask_tensor, point_mask_valid = self.create_measurement_point_masks(image_np, mapped_points)
        point_distance_targets, point_distance_mask = self.create_measurement_distance_targets(
            image_np,
            mapped_points,
            scale=raw_scale,
        )
        scan_mask_np = self.scan_masks[idx]
        # Dont use
        # image_np = self.apply_scan_background_mask(image_np, scan_mask_np)
        if self.wavelet_enhance:
            image_np = self.enhance_image_with_wavelet(
                image_np,
                strength=self.wavelet_strength,
                levels=self.wavelet_levels,
            )
        image_pil = Image.fromarray(image_np)
        mask_pil = Image.fromarray((mask_np * 255).astype(np.uint8), mode="L")

        if self.transform is not None and self._is_augmentation_active():
            if isinstance(self.transform, A.Compose):
                transform_kwargs = {"image": image_np}
                additional_targets = getattr(self.transform, "additional_targets", {}) or {}
                if "scan_mask" in additional_targets:
                    transform_kwargs["scan_mask"] = scan_mask_np.copy()
                transformed = self.transform(**transform_kwargs)
                image_tensor = transformed["image"]
            else:
                image_tensor = self.transform(image_pil)
        else:
            image_tensor = self._fallback_normalize(self._fallback_to_tensor(image_pil))
            # !!!
            # image_tensor = self._fallback_to_tensor(image_pil)

        mask_array = np.array(mask_pil, dtype=np.float32)
        mask_array = (mask_array > 0.5).astype(np.float32)
        mask_tensor = torch.from_numpy(mask_array).unsqueeze(0)

        return (
            image_tensor,
            float(label),
            depth,
            scale,
            patient_id,
            self.dataset_type,
            mask_tensor,
            file_path,
            has_single_distance,
            exam_id,
            point_mask_tensor,
            point_mask_valid,
            point_distance_targets,
            point_distance_mask,
            torch.tensor(raw_scale, dtype=torch.float32),
        )

    # !!!
    @staticmethod
    def apply_scan_background_mask(image_np: np.ndarray, scan_mask_np: Optional[np.ndarray]) -> np.ndarray:
        if scan_mask_np is None:
            return image_np

        mask = np.asarray(scan_mask_np)
        if mask.ndim == 3:
            mask = mask[..., 0]
        if mask.shape[:2] != image_np.shape[:2]:
            mask = cv2.resize(
                mask.astype(np.uint8),
                (image_np.shape[1], image_np.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        mask_bool = mask > 0
        if not mask_bool.any():
            return image_np

        masked = image_np.copy()
        if masked.ndim == 2:
            fill_value = int(round(float(IMAGENET_MEAN_RGB_255.mean())))
            masked[~mask_bool] = fill_value
        else:
            fill = np.clip(IMAGENET_MEAN_RGB_255, 0, 255).astype(masked.dtype, copy=False)
            masked[~mask_bool] = fill
        return masked

    @staticmethod
    def _largest_connected_component(mask: np.ndarray) -> np.ndarray:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if num_labels <= 1:
            return mask.astype(np.uint8)
        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return (labels == largest_label).astype(np.uint8)

    @staticmethod
    def _fill_binary_holes(mask: np.ndarray) -> np.ndarray:
        mask_u8 = (mask > 0).astype(np.uint8)
        h, w = mask_u8.shape[:2]
        flood = (mask_u8 * 255).copy()
        flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        cv2.floodFill(flood, flood_mask, (0, 0), 255)
        holes = cv2.bitwise_not(flood)
        return ((mask_u8 * 255) | holes).astype(np.uint8) // 255

    @classmethod
    def create_scan_mask(cls, image_np: np.ndarray) -> np.ndarray:
        if image_np.ndim == 3:
            gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_np.copy()

        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        threshold = 3
        nonzero = blurred[blurred > 0]
        if nonzero.size:
            threshold = int(max(3, min(12, np.percentile(nonzero, 1))))

        mask = (blurred > threshold).astype(np.uint8)
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
        mask = cls._largest_connected_component(mask)
        mask = cls._fill_binary_holes(mask)
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.dilate(mask, kernel_dilate, iterations=1)
        mask = (mask > 0).astype(np.uint8)

        if mask.mean() < 0.05:
            nonzero = np.argwhere(gray > 0)
            if nonzero.size:
                y_min, x_min = nonzero.min(axis=0)
                y_max, x_max = nonzero.max(axis=0)
                mask[y_min:y_max + 1, x_min:x_max + 1] = 1
            else:
                mask[:] = 1

        return mask

    def get_label_counts(self):
        return self.positive_count, self.negative_count


def _set_dataset_phase(dataset, phase: str):
    if isinstance(dataset, Subset):
        _set_dataset_phase(dataset.dataset, phase)
    elif isinstance(dataset, ConcatDataset):
        for sub_ds in dataset.datasets:
            _set_dataset_phase(sub_ds, phase)
    elif isinstance(dataset, ExamBagDataset):
        dataset.set_phase(phase)
    elif isinstance(dataset, UltrasoundDataset):
        dataset.set_augmentation_phase(phase)
    elif hasattr(dataset, "set_phase"):
        dataset.set_phase(phase)
    elif hasattr(dataset, "set_augmentation_phase"):
        dataset.set_augmentation_phase(phase)


def _get_dataset_phase(dataset) -> str:
    if isinstance(dataset, Subset):
        return _get_dataset_phase(dataset.dataset)
    if isinstance(dataset, ConcatDataset):
        if not dataset.datasets:
            return "train"
        return _get_dataset_phase(dataset.datasets[0])
    if isinstance(dataset, ExamBagDataset):
        return dataset.get_phase()
    if isinstance(dataset, UltrasoundDataset):
        return dataset.get_augmentation_phase()
    if hasattr(dataset, "get_phase"):
        return dataset.get_phase()
    if hasattr(dataset, "get_augmentation_phase"):
        return dataset.get_augmentation_phase()
    return "train"


def _set_dataset_epoch(dataset, epoch: int) -> None:
    if hasattr(dataset, "set_epoch"):
        dataset.set_epoch(epoch)
    if isinstance(dataset, Subset):
        _set_dataset_epoch(dataset.dataset, epoch)
    elif isinstance(dataset, ConcatDataset):
        for sub_ds in dataset.datasets:
            _set_dataset_epoch(sub_ds, epoch)


class EpochResampledSubset(Dataset):
    def __init__(self, dataset: Dataset, sample_count: int, seed: int = 0):
        if sample_count < 1:
            raise ValueError("sample_count must be >= 1")
        self.dataset = dataset
        self.sample_count = int(sample_count)
        self.seed = int(seed)
        self.indices: list[int] = []
        self.sampling_mode = "without replacement"
        self.set_epoch(0)

    def __len__(self):
        return self.sample_count

    def set_epoch(self, epoch: int) -> None:
        pool_size = len(self.dataset)
        if pool_size < 1:
            self.indices = []
            return
        rng = random.Random(self.seed + int(epoch) * 1009)
        if self.sample_count <= pool_size:
            self.indices = rng.sample(range(pool_size), self.sample_count)
            self.sampling_mode = "without replacement"
        else:
            self.indices = [rng.randrange(pool_size) for _ in range(self.sample_count)]
            self.sampling_mode = "with replacement"

    def set_phase(self, phase: str) -> None:
        _set_dataset_phase(self.dataset, phase)

    def get_phase(self) -> str:
        return _get_dataset_phase(self.dataset)

    def __getitem__(self, index):
        if not self.indices:
            raise IndexError("EpochResampledSubset has no sampled indices")
        return self.dataset[self.indices[int(index)]]


class EpochClassBalancedSubset(Dataset):
    def __init__(self, dataset: Dataset, labels, seed: int = 0):
        self.dataset = dataset
        self.seed = int(seed)
        self.indices_by_label = defaultdict(list)
        for idx, label in enumerate(labels):
            if label is None:
                continue
            self.indices_by_label[int(label)].append(int(idx))
        if len(self.indices_by_label) < 2:
            raise ValueError("EpochClassBalancedSubset requires at least two non-empty classes")
        self.sample_count_per_class = min(len(indices) for indices in self.indices_by_label.values())
        if self.sample_count_per_class < 1:
            raise ValueError("EpochClassBalancedSubset requires at least one sample per class")
        self.indices: list[int] = []
        self.set_epoch(0)

    def __len__(self):
        return len(self.indices)

    def set_epoch(self, epoch: int) -> None:
        _set_dataset_epoch(self.dataset, epoch)
        rng = random.Random(self.seed + int(epoch) * 1009)
        sampled = []
        for label in sorted(self.indices_by_label):
            pool = self.indices_by_label[label]
            sampled.extend(rng.sample(pool, self.sample_count_per_class))
        rng.shuffle(sampled)
        self.indices = sampled

    def set_phase(self, phase: str) -> None:
        _set_dataset_phase(self.dataset, phase)

    def get_phase(self) -> str:
        return _get_dataset_phase(self.dataset)

    def get_exam_patient_code_by_index(self, index: int) -> int:
        dataset_index = self.indices[int(index)]
        if hasattr(self.dataset, "get_exam_patient_code_by_index"):
            return int(self.dataset.get_exam_patient_code_by_index(dataset_index))
        raise AttributeError("Wrapped dataset does not provide patient codes")

    def __getitem__(self, index):
        if not self.indices:
            raise IndexError("EpochClassBalancedSubset has no sampled indices")
        return self.dataset[self.indices[int(index)]]


class SamePatientPairBatchSampler(Sampler[list[int]]):
    """Batch sampler that groups exams from the same patient for paired losses."""

    def __init__(self, dataset: Dataset, batch_size: int, seed: int = 0, drop_singletons: bool = False):
        if batch_size < 1:
            raise ValueError("SamePatientPairBatchSampler requires batch_size >= 1")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_singletons = bool(drop_singletons)
        self.epoch = 0
        self.patient_to_indices = self._build_patient_index(dataset)

    @staticmethod
    def _patient_code_for_dataset_index(dataset: Dataset, index: int) -> Optional[int]:
        if isinstance(dataset, ExamBagDataset):
            return dataset.get_exam_patient_code_by_index(index)
        if isinstance(dataset, Subset):
            return SamePatientPairBatchSampler._patient_code_for_dataset_index(dataset.dataset, int(dataset.indices[index]))
        if hasattr(dataset, "get_exam_patient_code_by_index"):
            return int(dataset.get_exam_patient_code_by_index(index))
        return None

    @classmethod
    def _build_patient_index(cls, dataset: Dataset) -> Dict[int, list[int]]:
        patient_to_indices: Dict[int, list[int]] = defaultdict(list)
        if isinstance(dataset, ConcatDataset):
            offset = 0
            for sub_ds in dataset.datasets:
                sub_index = cls._build_patient_index(sub_ds)
                for patient_code, indices in sub_index.items():
                    patient_to_indices[patient_code].extend([offset + idx for idx in indices])
                offset += len(sub_ds)
            return patient_to_indices

        for idx in range(len(dataset)):
            patient_code = cls._patient_code_for_dataset_index(dataset, idx)
            if patient_code is not None:
                patient_to_indices[int(patient_code)].append(idx)
        return patient_to_indices

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 1009)
        patient_codes = list(self.patient_to_indices.keys())
        rng.shuffle(patient_codes)
        for patient_code in patient_codes:
            indices = list(self.patient_to_indices[patient_code])
            if len(indices) < 2 and self.drop_singletons:
                continue
            rng.shuffle(indices)
            for start in range(0, len(indices), self.batch_size):
                batch = indices[start:start + self.batch_size]
                if len(batch) < 2 and self.drop_singletons:
                    continue
                yield batch

    def __len__(self):
        total = 0
        for indices in self.patient_to_indices.values():
            if len(indices) < 2 and self.drop_singletons:
                continue
            full, rem = divmod(len(indices), self.batch_size)
            total += full
            if rem >= 2 or (rem > 0 and not self.drop_singletons):
                total += 1
        return total


class ExamBagDataset(Dataset):
    def __init__(
        self,
        base_dataset: UltrasoundDataset,
        exam_ids,
        label_map=None,
        exam_label_lookup=None,
        disable_depth: bool = False,
        domain_label: float = 0.0,
        sample_weight: float = 1.0,
        classification_mask_override: Optional[float] = None,
        uncertainty_curriculum: bool = False,
        uncertainty_curriculum_epochs: int = 8,
        uncertainty_curriculum_start_weight: float = 0.0,
    ):
        self.base_dataset = base_dataset
        self.label_map = label_map or {0: 0, 1: 1, 2: 2}
        self.exam_ids = [self._normalize_exam_id(eid) for eid in exam_ids]
        self.exam_label_lookup = self._init_exam_label_lookup(exam_label_lookup)
        self.exam_patient_lookup = self._init_exam_patient_lookup()
        self.disable_depth = bool(disable_depth)
        self.domain_label = float(domain_label)
        self.sample_weight = float(sample_weight)
        self.classification_mask_override = (
            None if classification_mask_override is None else float(classification_mask_override)
        )
        self.uncertainty_curriculum = bool(uncertainty_curriculum)
        self.uncertainty_curriculum_epochs = int(max(1, uncertainty_curriculum_epochs))
        self.uncertainty_curriculum_start_weight = float(uncertainty_curriculum_start_weight)
        if not (0.0 <= self.uncertainty_curriculum_start_weight <= 1.0):
            raise ValueError(
                "uncertainty_curriculum_start_weight must be in [0, 1], "
                f"got {self.uncertainty_curriculum_start_weight}"
            )
        self._epoch = 0
        self._phase = "train"

    def set_phase(self, phase: str) -> None:
        if phase not in {"train", "eval"}:
            raise ValueError(f"Unsupported phase '{phase}'")
        self._phase = phase

    def get_phase(self) -> str:
        return self._phase

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(max(0, epoch))

    def _effective_gray_area_loss_weight(self) -> float:
        target_weight = float(getattr(self.base_dataset, "gray_area_loss_weight", 1.0))
        target_weight = min(1.0, max(0.0, target_weight))
        if not self.uncertainty_curriculum or self._phase != "train":
            return target_weight
        progress = min(1.0, max(0.0, float(self._epoch) / float(self.uncertainty_curriculum_epochs)))
        ramp = progress * progress
        start = min(1.0, max(0.0, self.uncertainty_curriculum_start_weight))
        return start + (target_weight - start) * ramp

    def __len__(self):
        return len(self.exam_ids)

    def __getitem__(self, index):
        exam_id = self.exam_ids[index]
        sample_indices = self.base_dataset.exam_to_indices.get(exam_id, [])
        if not sample_indices:
            raise KeyError(f"Exam ID {exam_id} not found in base dataset")

        previous_phase = _get_dataset_phase(self.base_dataset)
        desired_phase = self._phase
        restore_required = previous_phase != desired_phase
        if restore_required:
            _set_dataset_phase(self.base_dataset, desired_phase)

        images = []
        scales = []
        raw_scales = []
        label = None
        depth_values = []
        try:
            for sample_idx in sample_indices:
                sample = self.base_dataset[sample_idx]
                image_tensor = sample[0]
                sample_label = int(sample[1])
                scale_val = float(sample[3])
                raw_scale_val = float(sample[14]) if len(sample) > 14 else (
                    scale_val * float(getattr(self.base_dataset, "scale_std", 1.0))
                    + float(getattr(self.base_dataset, "scale_mean", 0.0))
                )
                sample_depth = float(sample[2])

                if not torch.is_tensor(image_tensor):
                    if isinstance(image_tensor, np.ndarray):
                        image_tensor = torch.from_numpy(image_tensor)
                    elif isinstance(image_tensor, Image.Image):
                        image_tensor = transforms.ToTensor()(image_tensor)
                    else:
                        raise TypeError(f"Unsupported image type: {type(image_tensor)}")

                images.append(image_tensor.float())
                scales.append(scale_val)
                raw_scales.append(raw_scale_val)
                if not self.disable_depth and sample_depth > -998.0 and math.isfinite(sample_depth):
                    depth_values.append(sample_depth)
                if label is None:
                    label = sample_label
        finally:
            if restore_required:
                _set_dataset_phase(self.base_dataset, previous_phase)

        stack_images = torch.stack(images, dim=0)
        scale_tensor = torch.tensor(scales, dtype=torch.float32).unsqueeze(-1)
        raw_scale_tensor = torch.tensor(raw_scales, dtype=torch.float32).unsqueeze(-1)
        mapped_label = self.exam_label_lookup.get(exam_id)
        if mapped_label is None:
            mapped_label = self.label_map.get(label, label)
        hard_label_value = float(mapped_label)
        label_tensor = torch.tensor(hard_label_value, dtype=torch.float32)
        hard_label_tensor = torch.tensor(hard_label_value, dtype=torch.float32)
        classification_mask_value = self.get_exam_classification_mask(exam_id)
        classification_mask_tensor = torch.tensor(classification_mask_value, dtype=torch.float32)
        borderline_depth_value = getattr(self.base_dataset, "borderline_depth_by_exam_id", {}).get(exam_id, False)
        borderline_depth_tensor = torch.tensor(float(bool(borderline_depth_value)), dtype=torch.float32)
        label_uncertainty_value = getattr(self.base_dataset, "label_uncertainty_by_exam_id", {}).get(exam_id, 0.0)
        if pd.notna(label_uncertainty_value) and math.isfinite(float(label_uncertainty_value)):
            label_uncertainty_value = min(1.0, max(0.0, float(label_uncertainty_value)))
        else:
            label_uncertainty_value = 0.0
        label_uncertainty_tensor = torch.tensor(label_uncertainty_value, dtype=torch.float32)
        label_disagreement_entropy_value = getattr(self.base_dataset, "label_disagreement_entropy_by_exam_id", {}).get(exam_id, 0.0)
        if pd.notna(label_disagreement_entropy_value) and math.isfinite(float(label_disagreement_entropy_value)):
            label_disagreement_entropy_value = min(1.0, max(0.0, float(label_disagreement_entropy_value)))
        else:
            label_disagreement_entropy_value = 0.0
        label_disagreement_entropy_tensor = torch.tensor(label_disagreement_entropy_value, dtype=torch.float32)
        gray_area_loss_weight = self._effective_gray_area_loss_weight()
        combined_uncertainty = max(label_uncertainty_value, label_disagreement_entropy_value)
        uncertainty_weight = 1.0 - combined_uncertainty * (1.0 - gray_area_loss_weight)
        timepoint_value = getattr(self.base_dataset, "timepoint_by_exam_id", {}).get(exam_id, np.nan)
        if pd.notna(timepoint_value) and math.isfinite(float(timepoint_value)):
            timepoint_tensor = torch.tensor(float(timepoint_value), dtype=torch.float32)
            timepoint_mask_tensor = torch.tensor(1.0, dtype=torch.float32)
        else:
            timepoint_tensor = torch.tensor(0.0, dtype=torch.float32)
            timepoint_mask_tensor = torch.tensor(0.0, dtype=torch.float32)
        if depth_values:
            depth_value = float(np.mean(depth_values))
            depth_mask = 1.0
        else:
            depth_value = 0.0
            depth_mask = 0.0
        depth_tensor = torch.tensor(depth_value, dtype=torch.float32)
        depth_mask_tensor = torch.tensor(depth_mask, dtype=torch.float32)

        return {
            "images": stack_images,
            "scales": scale_tensor,
            "raw_scales": raw_scale_tensor,
            "Y": label_tensor,
            "classification_target": hard_label_tensor,
            "classification_mask": classification_mask_tensor,
            "borderline_depth": borderline_depth_tensor,
            "label_uncertainty": label_uncertainty_tensor,
            "label_disagreement_entropy": label_disagreement_entropy_tensor,
            "timepoint_Y": timepoint_tensor,
            "timepoint_mask": timepoint_mask_tensor,
            "depth": depth_tensor,
            "depth_mask": depth_mask_tensor,
            "domain": torch.tensor(self.domain_label, dtype=torch.float32),
            "is_synthetic": torch.tensor(0.0, dtype=torch.float32),
            "sample_weight": torch.tensor(
                self.sample_weight * classification_mask_value * uncertainty_weight,
                dtype=torch.float32,
            ),
            "uncertainty_weight": torch.tensor(uncertainty_weight, dtype=torch.float32),
            "contrastive_patient": torch.tensor([self.get_exam_patient_code(exam_id)], dtype=torch.long),
            "contrastive_exam": torch.tensor([self.get_exam_code(exam_id)], dtype=torch.long),
        }

    @staticmethod
    def _normalize_exam_id(exam_id):
        if isinstance(exam_id, bytes):
            return exam_id.decode("utf-8")
        if isinstance(exam_id, np.generic):
            return str(exam_id.item())
        return str(exam_id)

    def _init_exam_label_lookup(self, external_lookup):
        lookup = {}
        normalized_external = {}
        if external_lookup:
            normalized_external = {
                self._normalize_exam_id(key): int(val)
                for key, val in external_lookup.items()
            }
        for exam_id in self.exam_ids:
            if exam_id in normalized_external:
                lookup[exam_id] = int(normalized_external[exam_id])
            else:
                lookup[exam_id] = int(self._infer_exam_label(exam_id))
        return lookup

    def _infer_exam_label(self, exam_id):
        indices = self.base_dataset.exam_to_indices.get(exam_id, [])
        for sample_idx in indices:
            entry = self.base_dataset.data[sample_idx]
            raw_label = int(entry[1]) if len(entry) > 1 else 0
            return self.label_map.get(raw_label, raw_label)
        return 0

    def get_exam_label(self, exam_id):
        normalized = self._normalize_exam_id(exam_id)
        return self.exam_label_lookup.get(normalized, 0)

    def get_exam_classification_mask(self, exam_id, phase: Optional[str] = None) -> float:
        if self.classification_mask_override is not None:
            return float(self.classification_mask_override)
        normalized = self._normalize_exam_id(exam_id)
        mask_phase = self._phase if phase is None else str(phase)
        mask_attr = (
            "classification_mask_by_exam_id"
            if mask_phase == "train"
            else "classification_eval_mask_by_exam_id"
        )
        mask_value = getattr(self.base_dataset, mask_attr, {}).get(normalized, 1.0)
        if pd.notna(mask_value) and math.isfinite(float(mask_value)):
            return float(mask_value)
        return 1.0

    def _init_exam_patient_lookup(self) -> Dict[str, str]:
        return {exam_id: self._infer_exam_patient(exam_id) for exam_id in self.exam_ids}

    def _infer_exam_patient(self, exam_id: str) -> str:
        indices = self.base_dataset.exam_to_indices.get(exam_id, [])
        for sample_idx in indices:
            entry = self.base_dataset.data[sample_idx]
            if len(entry) > 3:
                return str(entry[3])
        return str(exam_id).split("_", 1)[0]

    def get_exam_patient_code(self, exam_id) -> int:
        normalized = self._normalize_exam_id(exam_id)
        patient_id = self.exam_patient_lookup.get(normalized, str(normalized).split("_", 1)[0])
        digest = hashlib.blake2b(str(patient_id).encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, byteorder="big", signed=False) & ((1 << 63) - 1)

    def get_exam_patient_code_by_index(self, index: int) -> int:
        exam_id = self.exam_ids[int(index)]
        return self.get_exam_patient_code(exam_id)

    def get_exam_code(self, exam_id) -> int:
        normalized = self._normalize_exam_id(exam_id)
        digest = hashlib.blake2b(str(normalized).encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, byteorder="big", signed=False) & ((1 << 63) - 1)


def gather_exam_metadata(dataset: UltrasoundDataset, label_map):
    exam_ids = []
    labels = []
    patients = []
    for exam_id, indices in dataset.exam_to_indices.items():
        if not indices:
            continue
        sample = dataset[indices[0]]
        raw_label = int(sample[1])
        patient_id = sample[4]
        exam_ids.append(exam_id)
        labels.append(label_map.get(raw_label, raw_label))
        patients.append(patient_id)
    return exam_ids, labels, patients


def split_train_val_indices(indices, labels, groups, val_frac=0.1, seed=42):
    if len(indices) < 2:
        return indices, []
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    idx_array = np.array(indices)
    label_array = np.array(labels)[idx_array]
    group_array = np.array(groups)[idx_array]
    train_idx, val_idx = next(splitter.split(np.zeros(len(idx_array)), label_array, group_array))
    return idx_array[train_idx].tolist(), idx_array[val_idx].tolist()


def build_exam_dataloader(dataset, batch_size, shuffle, num_workers, batch_sampler=None):
    if batch_sampler is not None:
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=False,
            collate_fn=collate_fn,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
        collate_fn=collate_fn,
    )
