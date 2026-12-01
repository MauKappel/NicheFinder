"""Shared constants and optional dependency detection."""

import numpy as np

try:
    from diffusers import StableDiffusionPipeline, DDPMScheduler
    from diffusers.utils import convert_state_dict_to_diffusers
    DIFFUSERS_AVAILABLE = True
except Exception:
    StableDiffusionPipeline = None
    DDPMScheduler = None
    convert_state_dict_to_diffusers = None
    DIFFUSERS_AVAILABLE = False

try:
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    PEFT_AVAILABLE = True
except Exception:
    LoraConfig = None
    get_peft_model_state_dict = None
    PEFT_AVAILABLE = False

DEFAULT_DIFFUSION_BASE_MODEL = "runwayml/stable-diffusion-v1-5"
DEFAULT_DIFFUSION_PROMPT = "medical healthy uterine ultrasound scan grayscale on uniform black background"
DEFAULT_DIFFUSION_CACHE_DIR = "/loctmp/kam39793/image_ml/data/diffusers_cache"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGENET_MEAN_RGB_255 = np.array(IMAGENET_MEAN, dtype=np.float32) * 255.0
IMAGENET_MEAN_RGB_INT = tuple(int(round(value * 255.0)) for value in IMAGENET_MEAN)
