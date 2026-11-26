"""Command-line entry point for MIL experiments."""

import os
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt
import random
import json
import pandas as pd
from argparse import ArgumentParser, BooleanOptionalAction
import sys
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedGroupKFold
import glob
from .config import DEFAULT_DIFFUSION_BASE_MODEL, DEFAULT_DIFFUSION_CACHE_DIR, DEFAULT_DIFFUSION_PROMPT, DIFFUSERS_AVAILABLE, IMAGENET_MEAN, IMAGENET_STD, PEFT_AVAILABLE
from .data import UltrasoundDataset, create_op_date_dict, export_used_excel
from .workflows import _parse_index_list, run_model_crossval, run_model_suite

def main(argv=None):
    parser = ArgumentParser()
    parser.add_argument("-d", "--data_dir", dest="data_dir",
                    help="Directory containing data files", metavar="DIR")
    parser.add_argument("-e", "--excel", dest="excel_path",
                    help="Path to the Excel file", metavar="FILE")
    parser.add_argument("-f", "--device", dest="device",
                    default="cuda" if torch.cuda.is_available() else "cpu",
                    help="Device to use", metavar="DEVICE")
    parser.add_argument("--augment-train-only", dest="augment_train_only", action="store_true",
                    help="Apply stochastic augmentations only during training phase", default=True)
    parser.add_argument("--inspect-gradients", dest="inspect_gradients", action="store_true",
                    help="Print gradient stats for the MIL attention MLP before training", default=True)
    parser.add_argument("--label-smoothing", dest="label_smoothing", type=float, default=0.05,
                    help="Label smoothing factor for multiclass CE targets; binary BCE uses hard-sample weighting")
    parser.add_argument("--learning-rate", dest="learning_rate", type=float, default=1e-4,
                    help="Initial learning rate for MIL model AdamW optimizer")
    parser.add_argument("--min-learning-rate", "--min-lr", dest="min_learning_rate", type=float, default=0.0,
                    help="Minimum learning rate for cosine annealing")
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=8,
                    help="Batch size for MIL model training and evaluation")
    parser.add_argument("--hard-sample-gamma", dest="hard_sample_gamma", type=float, default=2.0,
                    help="Focal-style hard-sample weighting gamma for binary classification; 0 recovers BCE")
    parser.add_argument("--hard-sample-min-weight", dest="hard_sample_min_weight", type=float, default=0.0,
                    help="Minimum hard-sample weight for binary classification examples")
    parser.add_argument("--class-weighting", choices=("none", "balanced"), default="none",
                    help="Weight binary classification by inverse training-exam frequency (balanced); default none")
    parser.add_argument("--l1-lambda", dest="l1_lambda", type=float, default=0.0,
                    help="L1 regularization strength applied during training (0 disables it)")
    parser.add_argument("--depth-loss-weight", dest="depth_loss_weight", type=float, default=0.0,
                    help="Auxiliary regression loss weight for pre/post residual-myometrium depth (0 disables it)")
    parser.add_argument("--classify-by-depth-threshold", dest="classify_by_depth_threshold", action="store_true",
                    help="Use pre-OP as positive; keep post-OP as negative only with finite niche depth <= threshold, otherwise exclude the post-OP exam",
                    default=False)
    parser.add_argument("--classify-by-depth-and-timepoint", dest="classify_by_depth_and_timepoint", action="store_true",
                    help="Train on the asymmetric pre-OP/post-OP depth objective plus an auxiliary pre/post timepoint classification target",
                    default=False)
    parser.add_argument("--classify-by-excel-column", metavar="COLUMN", default=None,
                    help="Filter post-OP exams using a 0/1 column in Complete_final and --excel-filter-missing; by default keep 0 as negative and exclude 1; pre-OP stays positive")
    parser.add_argument("--excel-filter-missing", choices=("strict", "depth-threshold", "depth-threshold-required"), default="strict",
                    help="strict (default): exclude missing Excel values; depth-threshold: use depth only for missing values; depth-threshold-required: exclude missing values and use depth for every remaining post-OP exam, regardless of 0/1")
    parser.add_argument("--depth-classification-threshold", dest="depth_classification_threshold", type=float, default=2.0,
                    help="Depth threshold in mm for depth-threshold classification modes")
    parser.add_argument("--depth-classification-gray-zone-upper", dest="depth_classification_gray_zone_upper",
                    type=float, default=None,
                    help="Optional upper bound for post-OP borderline depth reporting; with threshold 2 and upper 3, post-OP depths in (2, 3) train normally and are flagged as borderline")
    parser.add_argument("--gray-area-loss-weight", dest="gray_area_loss_weight", type=float, default=1.0,
                    help="Minimum classification loss weight for post-OP gray-area samples near the threshold; 1 disables uncertainty weighting")
    parser.add_argument("--uncertainty-curriculum", dest="uncertainty_curriculum", action="store_true",
                    help="Ramp uncertain gray-area sample weights from a low start value toward --gray-area-loss-weight over early epochs",
                    default=False)
    parser.add_argument("--uncertainty-curriculum-epochs", dest="uncertainty_curriculum_epochs", type=int, default=8,
                    help="Number of epochs used to ramp uncertain gray-area sample weights")
    parser.add_argument("--uncertainty-curriculum-start-weight", dest="uncertainty_curriculum_start_weight", type=float, default=0.0,
                    help="Initial minimum loss weight for maximally uncertain gray-area samples when --uncertainty-curriculum is enabled")
    parser.add_argument("--timepoint-loss-weight", dest="timepoint_loss_weight", type=float, default=1.0,
                    help="Auxiliary timepoint classification loss weight for --classify-by-depth-and-timepoint")
    parser.add_argument("--models", dest="model_list", type=str, default="abmil,clam_sb,transformerabmil,mean,max,agpmil",
                    help="Comma-separated list of MIL models to run")
    parser.add_argument("--checkpoint-root", dest="checkpoint_root", type=str, default="runs_new",
                    help="Root directory for saving checkpoints, metrics, and visualizations")
    parser.add_argument("--run-name", dest="run_name", type=str, default=None,
                    help="Suffix to append to the model output directory name, e.g. agpmil_change")
    parser.add_argument("--encoder", "--encoder-type", dest="encoder_type", type=str, default="efficientnet",
                    help="Instance encoder to use: efficientnet or dinov3")
    parser.add_argument("--encoder-kwargs", dest="encoder_kwargs_json", type=str, default=None,
                    help="Optional JSON object merged into encoder kwargs")
    parser.add_argument("--agp-eval-samples", dest="agp_eval_samples", type=str, default=None,
                    help="Comma-separated AGPMIL Monte Carlo sample indices to use during evaluation only; default uses all")
    parser.add_argument("--agp-mean-type", dest="agp_mean_type", type=str, default="constant",
                    choices=("constant", "linear"),
                    help="AGP variational posterior mean: constant vanilla AGP or linear LM feature-scaling term")
    parser.add_argument("--agp-post-activation", dest="agp_post_activation", type=str, default="softmax",
                    choices=("softmax", "sigmoid"),
                    help="Post-SGP attention activation for AGP variants")
    parser.add_argument("--agp-covariance-type", dest="agp_covariance_type", type=str, default="diag",
                    choices=("diag", "full"),
                    help="AGP posterior sampling covariance: diagonal approximation or full bag covariance")
    parser.add_argument("--same-patient-contrastive", dest="same_patient_contrastive", action="store_true",
                    help="Enable paired same-patient batches and add contrastive instance loss",
                    default=False)
    parser.add_argument("--contrastive-loss-weight", dest="contrastive_loss_weight", type=float, default=0.1,
                    help="Weight for same-patient contrastive loss when enabled")
    parser.add_argument("--contrastive-topk", dest="contrastive_topk", type=int, default=4,
                    help="Number of top MIL-attention instances used for positive and negative contrastive terms")
    parser.add_argument("--contrastive-temperature", dest="contrastive_temperature", type=float, default=0.1,
                    help="InfoNCE temperature for same-patient contrastive loss")
    parser.add_argument("--domain-adversarial-weight", dest="domain_adversarial_weight", type=float, default=0.0,
                    help="Weight for adversarial domain classifier loss; 0 disables domain-invariant training")
    parser.add_argument("--instance-domain-adversarial-weight", dest="instance_domain_adversarial_weight", type=float, default=0.0,
                    help="Weight for instance-level adversarial domain classifier loss; 0 disables it")
    parser.add_argument("--synthetic-domain-adversarial-weight", dest="synthetic_domain_adversarial_weight", type=float, default=0.0,
                    help="Weight for class-conditioned adversarial real-vs-synthetic loss; 0 disables it")
    parser.add_argument("--eval-only", dest="eval_only", action="store_true",
                    help="Skip training, evaluate saved fold checkpoints, and generate full-test-set Grad-CAMs where supported",
                    default=False)
    parser.add_argument("--eval-only-combined-gradcam", dest="eval_only_combined_gradcam_dir", metavar="DIR",
                    help="Write one combined Grad-CAM contact sheet per fold and supported model under DIR; requires --eval-only")
    parser.add_argument("--gradcam-postprocess", action=BooleanOptionalAction, default=True,
                    help="For positive labels only, zero the upper-left 15% by 15% corner of Grad-CAM; negative heatmaps stay unmasked (default: enabled)")
    parser.add_argument("--run-suite", dest="run_suite", action="store_true",
                    help="Run the full MIL model suite; omitted to skip any training/eval", default=False)
    parser.add_argument("--resume-suite", dest="resume_suite", action="store_true",
                    help="With --run-suite, skip methods with results.json and folds with metrics.json",
                    default=False)
    parser.add_argument("--fill-underrepresented-with-healthy", dest="fill_underrepresented_with_healthy", action="store_true",
                    help="Sample healthy_dataset exams into supervised training each epoch until label 0 reaches the majority train count",
                    default=False)
    parser.add_argument("--concat-healthy-to-train", dest="concat_healthy_to_train", action="store_true",
                    help="Append the complete healthy dataset to each training fold as label 0 with depth supervision disabled",
                    default=False)
    parser.add_argument("--healthy-sample-weight", dest="healthy_sample_weight", type=float, default=1.0,
                    help="Per-exam classification loss weight for healthy_dataset samples mixed into training")
    parser.add_argument("--balance-train-classes-per-epoch", dest="balance_train_classes_per_epoch", action="store_true",
                    help="Subsample training exams each epoch to the minority valid classification class count",
                    default=False)
    parser.add_argument("--balance-train-classes-fold", dest="balance_train_classes_fold", action="store_true",
                    help="Downsample each training fold once to the minority classification class count",
                    default=False)
    parser.add_argument("--enable-diffusion-balancing", dest="enable_diffusion_balancing", action="store_true",
                    help="Train a Stable Diffusion 1.5 LoRA alongside MIL and synthesize minority-class bags from high-impact instances",
                    default=False)
    parser.add_argument("--diffusion-base-model", dest="diffusion_base_model", type=str, default=DEFAULT_DIFFUSION_BASE_MODEL,
                    help="Stable Diffusion base model used for LoRA fine-tuning")
    parser.add_argument("--diffusion-prompt", dest="diffusion_prompt", type=str, default=DEFAULT_DIFFUSION_PROMPT,
                    help="Base text prompt for diffusion LoRA training and generation")
    parser.add_argument("--diffusion-cache-dir", dest="diffusion_cache_dir", type=str, default=DEFAULT_DIFFUSION_CACHE_DIR,
                    help="Cache directory for diffusers model files")
    parser.add_argument("--diffusion-resume-lora-path", dest="diffusion_resume_lora_path", type=str, default=None,
                    help="Optional existing LoRA directory or safetensors file to load before training")
    parser.add_argument("--diffusion-refresh-interval", dest="diffusion_refresh_interval", type=int, default=10,
                    help="Refresh high-importance MIL source instances every N epochs")
    parser.add_argument("--diffusion-top-instances-per-class", dest="diffusion_top_instances_per_class", type=int, default=512,
                    help="Number of highest-scoring source instances retained per class")
    parser.add_argument("--diffusion-train-steps-per-epoch", dest="diffusion_train_steps_per_epoch", type=int, default=300,
                    help="SD1.5 LoRA optimization steps to run before each MIL epoch")
    parser.add_argument("--diffusion-train-batch-size", dest="diffusion_train_batch_size", type=int, default=1,
                    help="Batch size for SD1.5 LoRA training")
    parser.add_argument("--diffusion-learning-rate", dest="diffusion_learning_rate", type=float, default=1e-4,
                    help="Learning rate for SD1.5 LoRA training")
    parser.add_argument("--diffusion-image-size", dest="diffusion_image_size", type=int, default=336,
                    help="Square image size used by SD1.5 LoRA training and generation")
    parser.add_argument("--diffusion-inference-steps", dest="diffusion_inference_steps", type=int, default=40,
                    help="Diffusion inference steps for generated balancing images")
    parser.add_argument("--diffusion-postprocess", dest="diffusion_postprocess", action=BooleanOptionalAction, default=True,
                    help="Detect and blacken generated ultrasound background; use --no-diffusion-postprocess to disable")
    parser.add_argument("--diffusion-guidance-scale", dest="diffusion_guidance_scale", type=float, default=7.0,
                    help="Classifier-free guidance scale for generated balancing images")
    parser.add_argument("--diffusion-lora-rank", dest="diffusion_lora_rank", type=int, default=4,
                    help="LoRA rank for SD1.5 UNet attention projections")
    parser.add_argument("--diffusion-lora-alpha", dest="diffusion_lora_alpha", type=int, default=4,
                    help="LoRA alpha for SD1.5 UNet attention projections")
    parser.add_argument("--diffusion-synthetic-instances-per-exam", dest="diffusion_synthetic_instances_per_exam", type=int, default=4,
                    help="Number of generated images placed in each synthetic MIL bag")
    parser.add_argument("--diffusion-attention-source", "--diffusion-lora-source", dest="diffusion_attention_source", type=str, default="train",
                    choices=("healthy", "train"),
                    help="Dataset used for MIL instance scoring and SD1.5 LoRA training")
    parser.add_argument("--filter-rmt", dest="filter_rmt", action="store_true",
                    help="Filter out patients with post-OP RMT not greater than pre-OP RMT",
                    default=False)
    parser.add_argument("--used-excel-output", dest="used_excel_output", type=str, default=None,
                    help="Write a filtered copy of the input workbook containing only patients/exams used by the current dataset parameters")
    parser.add_argument("--export-used-excel-only", dest="export_used_excel_only", action="store_true",
                    help="Write the filtered workbook and exit before training/evaluation",
                    default=False)
    args = parser.parse_args(argv)
    if args.eval_only_combined_gradcam_dir is not None:
        if not args.eval_only:
            parser.error("--eval-only-combined-gradcam requires --eval-only")
        if not args.eval_only_combined_gradcam_dir.strip():
            parser.error("--eval-only-combined-gradcam requires a non-empty directory")
        args.eval_only_combined_gradcam_dir = args.eval_only_combined_gradcam_dir.strip()
    if args.run_name is not None and not args.run_name.strip():
        parser.error("--run-name requires a non-empty name")
    if args.run_name is not None:
        args.run_name = args.run_name.strip()
    if args.classify_by_excel_column is not None:
        if not args.classify_by_excel_column.strip():
            parser.error("--classify-by-excel-column requires a non-empty column name")
        if args.classify_by_depth_threshold or args.classify_by_depth_and_timepoint:
            parser.error("--classify-by-excel-column cannot be combined with depth classification modes")
    elif args.excel_filter_missing != "strict":
        parser.error(f"--excel-filter-missing {args.excel_filter_missing} requires --classify-by-excel-column")
    if not (0.0 <= args.label_smoothing < 1.0):
        raise ValueError(f"label_smoothing must be in [0, 1), got {args.label_smoothing}")
    if args.learning_rate <= 0.0:
        raise ValueError(f"learning_rate must be positive, got {args.learning_rate}")
    if args.min_learning_rate < 0.0:
        raise ValueError(f"min_learning_rate must be non-negative, got {args.min_learning_rate}")
    if args.min_learning_rate > args.learning_rate:
        raise ValueError(
            f"min_learning_rate must be <= learning_rate, got {args.min_learning_rate} > {args.learning_rate}"
        )
    if args.batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {args.batch_size}")
    if args.hard_sample_gamma < 0.0:
        raise ValueError(f"hard_sample_gamma must be non-negative, got {args.hard_sample_gamma}")
    if not (0.0 <= args.hard_sample_min_weight <= 1.0):
        raise ValueError(f"hard_sample_min_weight must be in [0, 1], got {args.hard_sample_min_weight}")
    if args.l1_lambda < 0:
        raise ValueError(f"l1_lambda must be non-negative, got {args.l1_lambda}")
    if args.depth_loss_weight < 0.0:
        raise ValueError(f"depth_loss_weight must be non-negative, got {args.depth_loss_weight}")
    if args.timepoint_loss_weight < 0.0:
        raise ValueError(f"timepoint_loss_weight must be non-negative, got {args.timepoint_loss_weight}")
    if not np.isfinite(args.depth_classification_threshold):
        raise ValueError(
            f"depth_classification_threshold must be finite, got {args.depth_classification_threshold}"
        )
    if args.depth_classification_gray_zone_upper is not None:
        if not np.isfinite(args.depth_classification_gray_zone_upper):
            raise ValueError(
                "depth_classification_gray_zone_upper must be finite, "
                f"got {args.depth_classification_gray_zone_upper}"
            )
        if args.depth_classification_gray_zone_upper <= args.depth_classification_threshold:
            raise ValueError(
                "depth_classification_gray_zone_upper must be greater than "
                f"depth_classification_threshold ({args.depth_classification_threshold:g}), "
                f"got {args.depth_classification_gray_zone_upper:g}"
            )
    if not (0.0 <= args.gray_area_loss_weight <= 1.0):
        raise ValueError(f"gray_area_loss_weight must be in [0, 1], got {args.gray_area_loss_weight}")
    if args.uncertainty_curriculum_epochs < 1:
        raise ValueError(
            "uncertainty_curriculum_epochs must be positive, "
            f"got {args.uncertainty_curriculum_epochs}"
        )
    if not (0.0 <= args.uncertainty_curriculum_start_weight <= 1.0):
        raise ValueError(
            "uncertainty_curriculum_start_weight must be in [0, 1], "
            f"got {args.uncertainty_curriculum_start_weight}"
        )
    if args.contrastive_loss_weight < 0.0:
        raise ValueError(f"contrastive_loss_weight must be non-negative, got {args.contrastive_loss_weight}")
    if args.contrastive_topk < 1:
        raise ValueError(f"contrastive_topk must be positive, got {args.contrastive_topk}")
    if args.contrastive_temperature <= 0.0:
        raise ValueError(f"contrastive_temperature must be positive, got {args.contrastive_temperature}")
    if args.domain_adversarial_weight < 0.0:
        raise ValueError(f"domain_adversarial_weight must be non-negative, got {args.domain_adversarial_weight}")
    if args.instance_domain_adversarial_weight < 0.0:
        raise ValueError(
            f"instance_domain_adversarial_weight must be non-negative, got {args.instance_domain_adversarial_weight}"
        )
    if not np.isfinite(args.synthetic_domain_adversarial_weight) or args.synthetic_domain_adversarial_weight < 0.0:
        raise ValueError(
            "synthetic_domain_adversarial_weight must be non-negative, "
            f"got {args.synthetic_domain_adversarial_weight}"
        )
    if args.synthetic_domain_adversarial_weight > 0.0 and not args.enable_diffusion_balancing:
        raise ValueError(
            "--synthetic-domain-adversarial-weight requires --enable-diffusion-balancing"
        )
    if (args.domain_adversarial_weight > 0.0 or args.instance_domain_adversarial_weight > 0.0) and not (
        args.fill_underrepresented_with_healthy or args.concat_healthy_to_train
    ):
        print(
            "Domain-adversarial training is enabled, but no healthy-domain training data is mixed in. "
            "Use --concat-healthy-to-train or --fill-underrepresented-with-healthy for a meaningful domain signal."
        )
    if args.healthy_sample_weight < 0.0:
        raise ValueError(f"healthy_sample_weight must be non-negative, got {args.healthy_sample_weight}")
    if args.enable_diffusion_balancing and (not DIFFUSERS_AVAILABLE or not PEFT_AVAILABLE):
        raise ImportError("--enable-diffusion-balancing requires both diffusers and peft to be installed")
    if args.diffusion_refresh_interval < 1:
        raise ValueError(f"diffusion_refresh_interval must be positive, got {args.diffusion_refresh_interval}")
    if args.diffusion_top_instances_per_class < 1:
        raise ValueError(f"diffusion_top_instances_per_class must be positive, got {args.diffusion_top_instances_per_class}")
    if args.diffusion_train_steps_per_epoch < 0:
        raise ValueError(f"diffusion_train_steps_per_epoch must be non-negative, got {args.diffusion_train_steps_per_epoch}")
    if args.diffusion_train_batch_size < 1:
        raise ValueError(f"diffusion_train_batch_size must be positive, got {args.diffusion_train_batch_size}")
    if args.diffusion_learning_rate <= 0.0:
        raise ValueError(f"diffusion_learning_rate must be positive, got {args.diffusion_learning_rate}")
    if args.diffusion_image_size < 64:
        raise ValueError(f"diffusion_image_size must be at least 64, got {args.diffusion_image_size}")
    if args.diffusion_inference_steps < 1:
        raise ValueError(f"diffusion_inference_steps must be positive, got {args.diffusion_inference_steps}")
    if args.diffusion_guidance_scale <= 0.0:
        raise ValueError(f"diffusion_guidance_scale must be positive, got {args.diffusion_guidance_scale}")
    if args.diffusion_lora_rank < 1:
        raise ValueError(f"diffusion_lora_rank must be positive, got {args.diffusion_lora_rank}")
    if args.diffusion_lora_alpha < 1:
        raise ValueError(f"diffusion_lora_alpha must be positive, got {args.diffusion_lora_alpha}")
    if args.diffusion_synthetic_instances_per_exam < 1:
        raise ValueError(
            f"diffusion_synthetic_instances_per_exam must be positive, got {args.diffusion_synthetic_instances_per_exam}"
        )
    agp_eval_sample_indices = _parse_index_list(args.agp_eval_samples)
    device = torch.device(args.device)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    augment_mode = "train_only"
    transform = transforms.Compose([
        transforms.Resize((336, 336)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    file_path_meas = '/home/kam39793/image_ml/measurement_data_concat.csv'
    df = pd.read_csv(file_path_meas)
    file_path_meas_healthy = '/home/kam39793/image_ml/measurement_data_healthy.csv'
    df_healthy = pd.read_csv(file_path_meas_healthy, sep=';')

    def visualize_primary_healthy_images(dataset, save_path="primary_healthy_images.png", max_images=100):
        healthy_indices = [i for i, data in enumerate(dataset.data) if data[1] == 2]
        num_images = min(len(healthy_indices), max_images)
        grid_size = int(np.ceil(np.sqrt(num_images)))
        plt.figure(figsize=(20, 20))
        for idx, img_idx in enumerate(healthy_indices[:num_images]):
            image_entry = dataset.data[img_idx][0]
            patient_id = dataset.data[img_idx][3]
            if isinstance(image_entry, torch.Tensor):
                img_tensor = image_entry.detach().cpu()
                mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
                std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
                img_tensor = img_tensor * std + mean
                img_tensor = torch.clamp(img_tensor, 0.0, 1.0)
                img = img_tensor.permute(1, 2, 0).numpy().astype(np.float32)
            else:
                img = np.array(image_entry, dtype=np.float32) / 255.0
            plt.subplot(grid_size, grid_size, idx + 1)

            plt.imshow(np.flipud(img))
            plt.title(f"ID: {patient_id}", fontsize=8)
            plt.axis('off')
        plt.tight_layout()
        plt.savefig(save_path, dpi=200)
        plt.close()
        print(f"Primary healthy images visualization saved to {save_path}")

    def replace_paths(file_paths):
        return file_paths.str.replace(
            "/Users/maukap/Documents/Samples_24_11", "/loctmp/kam39793/data"
        ).str.replace(
            ".raw", ".hdf5"
        ).tolist()

    def create_balanced_group_split(dataset, val_size=0.1, random_state=42):
        n = len(dataset)
        labels = [dataset[i][1] for i in range(n)]
        groups = [dataset[i][4] for i in range(n)]  # patient_id
        splitter = GroupKFold(n_splits=max(2, int(1/val_size)))
        train_idx, val_idx = next(splitter.split(np.zeros(n), labels, groups))
        return Subset(dataset, train_idx), Subset(dataset, val_idx)

    file_paths_healthy = replace_paths(df_healthy['FilePath'])
    healthy_file_paths = list(set([p for p in file_paths_healthy if os.path.exists(p)]))
    healthy_date_dict = create_op_date_dict(healthy_file_paths)

    use_secondary_data = False
    all_file_paths = pd.Series(glob.glob('/loctmp/kam39793/data/Run*/**/*.hdf5', recursive=True))

    all_file_paths_primary_secondary = replace_paths(all_file_paths)
    all_file_paths_primary_secondary = [p for p in all_file_paths_primary_secondary if os.path.exists(p)]
    all_file_paths_primary_secondary_dict = create_op_date_dict(all_file_paths_primary_secondary)
    classification_target = "pre_post"
    if args.classify_by_depth_and_timepoint:
        classification_target = "depth_timepoint"
    elif args.classify_by_depth_threshold:
        classification_target = "depth_threshold"
    elif args.classify_by_excel_column is not None:
        classification_target = "excel_column"
    timepoint_loss_weight = args.timepoint_loss_weight if args.classify_by_depth_and_timepoint else 0.0

    primary_dataset = UltrasoundDataset(
        all_file_paths_primary_secondary,
        list(all_file_paths_primary_secondary_dict.keys()),
        transform=transform,
        measurement_df=df,
        excel_path=args.excel_path,
        dataset_type="Primary",
        processor=None,
        fixed_depth_mean=4.0,
        fixed_depth_std=2.0,
        fixed_scale_mean=0.00802197294600925,
        fixed_scale_std=0.00184067376403848,
        augment_mode=augment_mode,
        filter_rmt=args.filter_rmt,
        classification_target=classification_target,
        classification_excel_column=args.classify_by_excel_column,
        excel_filter_missing=args.excel_filter_missing,
        depth_classification_threshold=args.depth_classification_threshold,
        depth_classification_gray_zone_upper=args.depth_classification_gray_zone_upper,
        gray_area_loss_weight=args.gray_area_loss_weight,
    )

    all_dataset = primary_dataset

    if args.used_excel_output or args.export_used_excel_only:
        if not args.excel_path:
            raise ValueError("--used-excel-output/--export-used-excel-only requires --excel")
        used_excel_output = args.used_excel_output
        if used_excel_output is None:
            excel_root, excel_ext = os.path.splitext(os.path.expanduser(args.excel_path))
            used_excel_output = f"{excel_root}_used{excel_ext or '.xlsx'}"
        export_info = export_used_excel(
            args.excel_path,
            used_excel_output,
            primary_dataset,
        )
        print(
            "Filtered workbook saved to "
            f"{export_info['output_path']} "
            f"({export_info['patient_count']} patients, {export_info['exam_count']} exams)."
        )
        if args.export_used_excel_only:
            sys.exit(0)

    load_healthy_for_balancing = (
        (
            args.fill_underrepresented_with_healthy
            or args.concat_healthy_to_train
            or (args.enable_diffusion_balancing and args.diffusion_attention_source == "healthy")
        )
        and bool(healthy_file_paths)
    )
    if use_secondary_data or load_healthy_for_balancing:
        healthy_dataset = UltrasoundDataset(
            healthy_file_paths,
            list(healthy_date_dict.keys()),
            transform=transform,
            measurement_df=df_healthy,            
            excel_path=args.excel_path,
            dataset_type="Secondary",
            processor=None,
            fixed_depth_mean=4.0,
            fixed_depth_std=2.0,
            fixed_scale_mean=0.00802197294600925,
            fixed_scale_std=0.00184067376403848,
            augment_mode=augment_mode,
            classification_target=classification_target,
            classification_excel_column=args.classify_by_excel_column,
            excel_filter_missing=args.excel_filter_missing,
            depth_classification_threshold=args.depth_classification_threshold,
            depth_classification_gray_zone_upper=args.depth_classification_gray_zone_upper,
            gray_area_loss_weight=args.gray_area_loss_weight,
        )
    else:
        if args.fill_underrepresented_with_healthy:
            print("Healthy balancing requested, but no healthy files were found.")
        if args.concat_healthy_to_train:
            print("Healthy train concat requested, but no healthy files were found.")
        if args.enable_diffusion_balancing and args.diffusion_attention_source == "healthy":
            print("Diffusion healthy source requested, but no healthy files were found.")
        needs_empty_healthy_dataset = (
            args.fill_underrepresented_with_healthy
            or args.concat_healthy_to_train
            or (args.enable_diffusion_balancing and args.diffusion_attention_source == "healthy")
        )
        if needs_empty_healthy_dataset:
            healthy_dataset = UltrasoundDataset(
                [],
                [],
                transform=transform,
                measurement_df=df_healthy,
                excel_path=args.excel_path,
                dataset_type="Secondary",
                processor=None,
                fixed_depth_mean=4.0,
                fixed_depth_std=2.0,
                fixed_scale_mean=0.00802197294600925,
                fixed_scale_std=0.00184067376403848,
                augment_mode=augment_mode,
                classification_target=classification_target,
                classification_excel_column=args.classify_by_excel_column,
                excel_filter_missing=args.excel_filter_missing,
                depth_classification_threshold=args.depth_classification_threshold,
                depth_classification_gray_zone_upper=args.depth_classification_gray_zone_upper,
                gray_area_loss_weight=args.gray_area_loss_weight,
            )
        else:
            healthy_dataset = None

    print(f"Dataset size: {len(all_dataset)}")

    encoder_choice = args.encoder_type
    encoder_kwargs = {}
    if args.encoder_kwargs_json:
        try:
            encoder_kwargs = json.loads(args.encoder_kwargs_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"--encoder-kwargs must be valid JSON: {exc}") from exc
        if not isinstance(encoder_kwargs, dict):
            raise ValueError("--encoder-kwargs must decode to a JSON object")

    encoder_kwargs = encoder_kwargs or None
    model_list = [m.strip() for m in args.model_list.split(",") if m.strip()]

    if args.run_suite:
        run_model_suite(
            base_dataset=all_dataset,
            healthy_dataset=healthy_dataset,
            device=device,
            model_names=model_list,
            output_root=args.checkpoint_root,
            run_name=args.run_name,
            num_epochs=100,
            batch_size=args.batch_size,
            num_workers=0,
            val_fraction=0.1,
            random_seed=42,
            encoder_type=encoder_choice,
            encoder_kwargs=encoder_kwargs,
            label_smoothing=args.label_smoothing,
            learning_rate=args.learning_rate,
            min_learning_rate=args.min_learning_rate,
            hard_sample_gamma=args.hard_sample_gamma,
            hard_sample_min_weight=args.hard_sample_min_weight,
            class_weighting=args.class_weighting,
            l1_lambda=args.l1_lambda,
            depth_loss_weight=args.depth_loss_weight,
            timepoint_loss_weight=timepoint_loss_weight,
            scale_reg_weight=0.0,
            balance_train_classes_per_epoch=args.balance_train_classes_per_epoch,
            balance_train_classes_fold=args.balance_train_classes_fold,
            uncertainty_curriculum=args.uncertainty_curriculum,
            uncertainty_curriculum_epochs=args.uncertainty_curriculum_epochs,
            uncertainty_curriculum_start_weight=args.uncertainty_curriculum_start_weight,
            fill_underrepresented_with_healthy=args.fill_underrepresented_with_healthy,
            concat_healthy_to_train=args.concat_healthy_to_train,
            healthy_sample_weight=args.healthy_sample_weight,
            eval_only=args.eval_only,
            eval_only_combined_gradcam_dir=args.eval_only_combined_gradcam_dir,
            gradcam_postprocess=args.gradcam_postprocess,
            diffusion_postprocess=args.diffusion_postprocess,
            agp_eval_sample_indices=agp_eval_sample_indices,
            agp_mean_type=args.agp_mean_type,
            agp_post_activation=args.agp_post_activation,
            agp_covariance_type=args.agp_covariance_type,
            same_patient_contrastive=args.same_patient_contrastive,
            contrastive_loss_weight=args.contrastive_loss_weight,
            contrastive_topk=args.contrastive_topk,
            contrastive_temperature=args.contrastive_temperature,
            domain_adversarial_weight=args.domain_adversarial_weight,
            instance_domain_adversarial_weight=args.instance_domain_adversarial_weight,
            synthetic_domain_adversarial_weight=args.synthetic_domain_adversarial_weight,
            enable_diffusion_balancing=args.enable_diffusion_balancing,
            diffusion_base_model=args.diffusion_base_model,
            diffusion_prompt=args.diffusion_prompt,
            diffusion_cache_dir=args.diffusion_cache_dir,
            diffusion_resume_lora_path=args.diffusion_resume_lora_path,
            diffusion_refresh_interval=args.diffusion_refresh_interval,
            diffusion_top_instances_per_class=args.diffusion_top_instances_per_class,
            diffusion_train_steps_per_epoch=args.diffusion_train_steps_per_epoch,
            diffusion_train_batch_size=args.diffusion_train_batch_size,
            diffusion_learning_rate=args.diffusion_learning_rate,
            diffusion_image_size=args.diffusion_image_size,
            diffusion_inference_steps=args.diffusion_inference_steps,
            diffusion_guidance_scale=args.diffusion_guidance_scale,
            diffusion_lora_rank=args.diffusion_lora_rank,
            diffusion_lora_alpha=args.diffusion_lora_alpha,
            diffusion_synthetic_instances_per_exam=args.diffusion_synthetic_instances_per_exam,
            diffusion_attention_source=args.diffusion_attention_source,
            resume_existing=args.resume_suite,
        )
    else:
        if not model_list:
            raise ValueError("No model specified; provide --models or enable --run-suite.")
        primary_model = "agpmil" if args.model_list == parser.get_default("model_list") else model_list[0]
        print(f"Running single model: {primary_model}")
        run_model_crossval(
            model_name=primary_model,
            base_dataset=all_dataset,
            device=device,
            output_root=args.checkpoint_root,
            run_name=args.run_name,
            num_epochs=100,
            batch_size=args.batch_size,
            num_workers=0,
            val_fraction=0.1,
            random_seed=42,
            encoder_type=encoder_choice,
            encoder_kwargs=encoder_kwargs,
            label_smoothing=args.label_smoothing,
            learning_rate=args.learning_rate,
            min_learning_rate=args.min_learning_rate,
            hard_sample_gamma=args.hard_sample_gamma,
            hard_sample_min_weight=args.hard_sample_min_weight,
            class_weighting=args.class_weighting,
            l1_lambda=args.l1_lambda,
            depth_loss_weight=args.depth_loss_weight,
            timepoint_loss_weight=timepoint_loss_weight,
            scale_reg_weight=0.0,
            balance_train_classes_per_epoch=args.balance_train_classes_per_epoch,
            balance_train_classes_fold=args.balance_train_classes_fold,
            healthy_dataset=healthy_dataset,
            uncertainty_curriculum=args.uncertainty_curriculum,
            uncertainty_curriculum_epochs=args.uncertainty_curriculum_epochs,
            uncertainty_curriculum_start_weight=args.uncertainty_curriculum_start_weight,
            fill_underrepresented_with_healthy=args.fill_underrepresented_with_healthy,
            concat_healthy_to_train=args.concat_healthy_to_train,
            healthy_sample_weight=args.healthy_sample_weight,
            eval_only=args.eval_only,
            eval_only_combined_gradcam_dir=args.eval_only_combined_gradcam_dir,
            gradcam_postprocess=args.gradcam_postprocess,
            diffusion_postprocess=args.diffusion_postprocess,
            agp_eval_sample_indices=agp_eval_sample_indices,
            agp_mean_type=args.agp_mean_type,
            agp_post_activation=args.agp_post_activation,
            agp_covariance_type=args.agp_covariance_type,
            same_patient_contrastive=args.same_patient_contrastive,
            contrastive_loss_weight=args.contrastive_loss_weight,
            contrastive_topk=args.contrastive_topk,
            contrastive_temperature=args.contrastive_temperature,
            domain_adversarial_weight=args.domain_adversarial_weight,
            instance_domain_adversarial_weight=args.instance_domain_adversarial_weight,
            synthetic_domain_adversarial_weight=args.synthetic_domain_adversarial_weight,
            enable_diffusion_balancing=args.enable_diffusion_balancing,
            diffusion_base_model=args.diffusion_base_model,
            diffusion_prompt=args.diffusion_prompt,
            diffusion_cache_dir=args.diffusion_cache_dir,
            diffusion_resume_lora_path=args.diffusion_resume_lora_path,
            diffusion_refresh_interval=args.diffusion_refresh_interval,
            diffusion_top_instances_per_class=args.diffusion_top_instances_per_class,
            diffusion_train_steps_per_epoch=args.diffusion_train_steps_per_epoch,
            diffusion_train_batch_size=args.diffusion_train_batch_size,
            diffusion_learning_rate=args.diffusion_learning_rate,
            diffusion_image_size=args.diffusion_image_size,
            diffusion_inference_steps=args.diffusion_inference_steps,
            diffusion_guidance_scale=args.diffusion_guidance_scale,
            diffusion_lora_rank=args.diffusion_lora_rank,
            diffusion_lora_alpha=args.diffusion_lora_alpha,
            diffusion_synthetic_instances_per_exam=args.diffusion_synthetic_instances_per_exam,
            diffusion_attention_source=args.diffusion_attention_source,
        )
    sys.exit(0)


if __name__ == "__main__":
    main()
