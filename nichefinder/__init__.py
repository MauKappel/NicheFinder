"""Ultrasound multiple-instance learning toolkit.

The public API is loaded lazily so importing :mod:`nichefinder` does not eagerly
initialize every optional imaging and training dependency.
"""

from importlib import import_module


_PUBLIC_API = {
    "HardSampleWeightedBCEWithLogitsLoss": "losses",
    "FlexibleInstanceCrossEntropyLoss": "losses",
    "create_op_date_dict": "data",
    "calculate_auc_safely": "data",
    "normalize_patient_id": "data",
    "normalize_hdf5_path": "data",
    "export_used_excel": "data",
    "UltrasoundDataset": "data",
    "EpochResampledSubset": "data",
    "SamePatientPairBatchSampler": "data",
    "ExamBagDataset": "data",
    "gather_exam_metadata": "data",
    "split_train_val_indices": "data",
    "build_exam_dataloader": "data",
    "unpack_encoder_output": "contrastive",
    "append_aux_features": "contrastive",
    "GradientReversal": "contrastive",
    "DynamicSyntheticExamDataset": "diffusion",
    "StableDiffusionMILBalancer": "diffusion",
    "visualize_top_bag_instances": "visualization",
    "EfficientNetInstanceEncoder": "encoders",
    "DINOv3InstanceEncoder": "encoders",
    "ImageABMILModel": "models",
    "TransformerABMILModel": "models",
    "ImageClamSBModel": "models",
    "MeanPool": "models",
    "MaxPool": "models",
    "ImageMeanPoolMILModel": "models",
    "ImageMaxPoolMILModel": "models",
    "GaussianProcessAttention": "models",
    "AGPMILModel": "models",
    "LogitBinaryAccuracy": "training",
    "AMPTrainer": "training",
    "run_abmil_pipeline": "workflows",
    "run_model_crossval": "workflows",
    "run_model_suite": "workflows",
}

__all__ = list(_PUBLIC_API)


def __getattr__(name):
    module_name = _PUBLIC_API.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module_name}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
