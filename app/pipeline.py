# ---------------------------------------------------------------------
# Stable Diffusion Pipeline
# Text-to-image generation using ONNX models on NPU/CPU
# Zero dependency on torch/transformers/diffusers
# Compatible with Qualcomm AI Hub pre-compiled models
# ---------------------------------------------------------------------

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from tokenizers import Tokenizer

from .npu_engine import NPUEngine
from .scheduler import EulerDiscreteSchedulerNumpy

logger = logging.getLogger(__name__)


def _quantize(arr: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """Quantize float32 array to uint16 with given scale and zero_point."""
    q = np.round(arr / scale + zero_point).astype(np.float64)
    return np.clip(q, 0, 65535).astype(np.uint16)


def _dequantize(arr: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """Dequantize uint16 array to float32 with given scale and zero_point."""
    return (arr.astype(np.float32) - zero_point) * scale


# Quantization parameters from metadata.yaml (Snapdragon X Elite PRECOMPILED_QNN_ONNX)
Q_TEXT_ENC_OUT  = (0.00036291510332375765, 25915)   # text_embedding
Q_UNET_IN_LAT  = (0.0003279144875705242,  34760)   # unet latent input
Q_UNET_IN_TS   = (0.014770733192563057,   0)        # unet timestep input
Q_UNET_IN_EMB  = (0.00034632044844329357, 23638)    # unet text_emb input
Q_UNET_OUT     = (0.00018409450422041118, 30388)     # unet output_latent
Q_VAE_IN       = (0.0003278455988038331,  34752)     # vae latent input
Q_VAE_OUT      = (1.5259021893143654e-05, 0)         # vae image output

# Stable Diffusion v2.1 constants
SD_HEIGHT = 512
SD_WIDTH = 512
LATENT_C = 4
LATENT_H = SD_HEIGHT // 8  # 64
LATENT_W = SD_WIDTH // 8   # 64
MAX_TOKEN_LENGTH = 77

# CLIP special tokens
PAD_TOKEN_ID = 49407
BOS_TOKEN_ID = 49406
EOS_TOKEN_ID = 49407


@dataclass
class GenerationConfig:
    """Parameters for image generation."""

    prompt: str = "A girl taking a walk at sunset"
    num_steps: int = 20
    guidance_scale: float = 7.5
    seed: int = 47
    height: int = SD_HEIGHT
    width: int = SD_WIDTH


@dataclass
class GenerationResult:
    """Result of image generation including image and performance data."""

    image: np.ndarray  # uint8 HWC RGB image
    total_time_ms: float
    text_encode_time_ms: float
    denoise_time_ms: float
    vae_decode_time_ms: float
    steps_completed: int
    provider: str


def _tokenize_clip(tokenizer: Tokenizer, text: str) -> np.ndarray:
    """
    Tokenize text for CLIP text encoder.
    Returns int32 array of shape (1, 77).
    """
    encoded = tokenizer.encode(text)
    token_ids = [BOS_TOKEN_ID] + encoded.ids[:MAX_TOKEN_LENGTH - 2] + [EOS_TOKEN_ID]
    # Pad to MAX_TOKEN_LENGTH
    while len(token_ids) < MAX_TOKEN_LENGTH:
        token_ids.append(PAD_TOKEN_ID)
    return np.array([token_ids[:MAX_TOKEN_LENGTH]], dtype=np.int32)


class StableDiffusionPipeline:
    """
    Stable Diffusion v2.1 pipeline running on ONNX Runtime.
    Supports Qualcomm NPU acceleration via QNN execution provider.
    Uses pure numpy scheduler — no torch dependency needed.
    """

    MODEL_NAMES = ("text_encoder", "unet", "vae")

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self.engine = NPUEngine()
        self._tokenizer: Tokenizer | None = None
        self._scheduler: EulerDiscreteSchedulerNumpy | None = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def device_info(self) -> str:
        return self.engine.active_provider_name

    def load(self, progress_callback: Callable[[str, float], None] | None = None):
        """
        Load all models and initialize tokenizer/scheduler.

        Args:
            progress_callback: Optional (status_text, progress_fraction) callback
        """
        def _report(msg: str, frac: float):
            logger.info(msg)
            if progress_callback:
                progress_callback(msg, frac)

        _report("正在加载 Tokenizer...", 0.0)
        self._load_tokenizer()

        _report("正在初始化调度器...", 0.1)
        self._scheduler = EulerDiscreteSchedulerNumpy(
            num_train_timesteps=1000,
            beta_start=0.00085,
            beta_end=0.012,
            beta_schedule="scaled_linear",
            prediction_type="epsilon",  # Qualcomm quantized model uses epsilon prediction
        )

        model_files = {
            "text_encoder": self.model_dir / "text_encoder.onnx",
            "unet": self.model_dir / "unet.onnx",
            "vae": self.model_dir / "vae.onnx",
        }

        for i, (name, path) in enumerate(model_files.items()):
            frac = 0.2 + (i / len(model_files)) * 0.7
            _report(f"正在加载模型: {name}...", frac)
            if not self.engine.load_model(name, path):
                raise FileNotFoundError(
                    f"无法加载模型 '{name}'。请确保 {path} 存在。\n"
                    f"请从 HuggingFace 下载预编译模型到 {self.model_dir} 目录。"
                )

        _report("所有模型加载完成!", 1.0)
        self._loaded = True

    def _load_tokenizer(self):
        """Load CLIP tokenizer from local file or download from HuggingFace."""
        tokenizer_path = self.model_dir / "tokenizer.json"
        if tokenizer_path.exists():
            self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
            logger.info(f"Loaded tokenizer from {tokenizer_path}")
        else:
            # Try to download from HuggingFace
            try:
                from huggingface_hub import hf_hub_download
                local_file = hf_hub_download(
                    repo_id="openai/clip-vit-large-patch14",
                    filename="tokenizer.json",
                )
                self._tokenizer = Tokenizer.from_file(local_file)
                logger.info("Downloaded CLIP tokenizer from HuggingFace")
            except Exception as e:
                raise RuntimeError(
                    f"无法加载 tokenizer。请将 tokenizer.json 放入 {self.model_dir} 目录，"
                    f"或确保能访问 HuggingFace。错误: {e}"
                )

    def generate(
        self,
        config: GenerationConfig,
        step_callback: Callable[[int, int, float], None] | None = None,
    ) -> GenerationResult:
        if not self._loaded:
            raise RuntimeError("Pipeline not loaded. Call load() first.")

        total_start = time.perf_counter()

        # --- 1. Text Encoding (returns dequantized float32) ---
        te_start = time.perf_counter()
        uncond_emb_f, cond_emb_f = self._encode_text(config.prompt)
        te_time = (time.perf_counter() - te_start) * 1000

        # --- 2. Prepare latents in NCHW float32 (scheduler domain) ---
        rng = np.random.RandomState(config.seed)
        latents = rng.randn(1, LATENT_C, LATENT_H, LATENT_W).astype(np.float32)

        # --- 3. Setup scheduler ---
        self._scheduler.set_timesteps(config.num_steps)
        latents = latents * self._scheduler.init_noise_sigma

        # --- 4. Denoising loop ---
        denoise_start = time.perf_counter()
        for i, t in enumerate(self._scheduler.timesteps):
            step_start = time.perf_counter()

            # Scale model input (in NCHW float32)
            latent_scaled = self._scheduler.scale_model_input(latents, i)

            # Convert NCHW -> NHWC, then quantize for UNet
            latent_nhwc = np.ascontiguousarray(
                latent_scaled.transpose(0, 2, 3, 1)  # [1,4,64,64] -> [1,64,64,4]
            )
            latent_u16 = _quantize(latent_nhwc, *Q_UNET_IN_LAT)

            # Quantize timestep [1,1]
            timestep_u16 = _quantize(np.array([[t]], dtype=np.float32), *Q_UNET_IN_TS)

            # Requantize text embeddings from text_encoder space to UNet space
            uncond_emb_u16 = _quantize(uncond_emb_f, *Q_UNET_IN_EMB)
            cond_emb_u16 = _quantize(cond_emb_f, *Q_UNET_IN_EMB)

            # Run UNet: unconditional
            noise_uncond_u16 = self.engine.run(
                "unet",
                {"latent": latent_u16, "timestep": timestep_u16, "text_emb": uncond_emb_u16},
            )[0]

            # Run UNet: conditional
            noise_cond_u16 = self.engine.run(
                "unet",
                {"latent": latent_u16, "timestep": timestep_u16, "text_emb": cond_emb_u16},
            )[0]

            # Dequantize UNet outputs NHWC -> float32
            noise_uncond_f = _dequantize(noise_uncond_u16, *Q_UNET_OUT)
            noise_cond_f_ = _dequantize(noise_cond_u16, *Q_UNET_OUT)

            # Classifier-free guidance in float32 NHWC
            noise_pred_nhwc = noise_uncond_f + config.guidance_scale * (
                noise_cond_f_ - noise_uncond_f
            )

            # Convert NHWC -> NCHW for scheduler
            noise_pred_nchw = noise_pred_nhwc.transpose(0, 3, 1, 2)

            # Euler scheduler step in NCHW float32
            latents = self._scheduler.step(noise_pred_nchw, i, latents)

            step_elapsed = (time.perf_counter() - step_start) * 1000
            if step_callback:
                step_callback(i + 1, config.num_steps, step_elapsed)

        denoise_time = (time.perf_counter() - denoise_start) * 1000

        # --- 5. VAE Decode ---
        vae_start = time.perf_counter()
        image = self._decode_latents(latents)
        vae_time = (time.perf_counter() - vae_start) * 1000

        total_time = (time.perf_counter() - total_start) * 1000

        return GenerationResult(
            image=image,
            total_time_ms=total_time,
            text_encode_time_ms=te_time,
            denoise_time_ms=denoise_time,
            vae_decode_time_ms=vae_time,
            steps_completed=config.num_steps,
            provider=self.engine.active_provider_name,
        )

    def _encode_text(self, prompt: str) -> tuple[np.ndarray, np.ndarray]:
        """Encode prompt. Returns (uncond_float32, cond_float32) dequantized embeddings."""
        uncond_ids = _tokenize_clip(self._tokenizer, "")
        text_ids = _tokenize_clip(self._tokenizer, prompt)

        # Run text encoder (outputs uint16 quantized)
        uncond_u16 = self.engine.run("text_encoder", {"tokens": uncond_ids})[0]
        cond_u16 = self.engine.run("text_encoder", {"tokens": text_ids})[0]

        # Dequantize to float32
        uncond_f = _dequantize(uncond_u16, *Q_TEXT_ENC_OUT)
        cond_f = _dequantize(cond_u16, *Q_TEXT_ENC_OUT)
        return uncond_f, cond_f

    def _decode_latents(self, latents: np.ndarray) -> np.ndarray:
        """Decode NCHW float32 latents to uint8 RGB image via VAE."""
        # Note: Qualcomm quantized model already includes the 1/0.18215 scaling
        # Do NOT divide by 0.18215 here

        # Convert NCHW -> NHWC, then quantize for VAE
        latents_nhwc = np.ascontiguousarray(latents.transpose(0, 2, 3, 1))
        latent_u16 = _quantize(latents_nhwc, *Q_VAE_IN)

        decoded_u16 = self.engine.run("vae", {"latent": latent_u16})[0]

        # Dequantize VAE output -> float32 NHWC [1, 512, 512, 3]
        # Output range is [0, 1] (not [-1, 1]) due to quantization params
        decoded_f = _dequantize(decoded_u16, *Q_VAE_OUT)
        if decoded_f.ndim == 4:
            decoded_f = decoded_f[0]  # [512, 512, 3]

        # Output is already [0, 1], just scale to [0, 255]
        return np.clip(decoded_f * 255.0, 0, 255).astype(np.uint8)

    def get_performance_summary(self) -> dict:
        """Get a summary of all model performance metrics."""
        summary = {
            "provider": self.engine.active_provider_name,
            "npu_available": self.engine.is_npu_available,
            "models": {},
        }
        for name in self.MODEL_NAMES:
            metrics = self.engine.get_metrics(name)
            if metrics:
                summary["models"][name] = {
                    "load_time_ms": metrics.load_time_ms,
                    "avg_inference_ms": metrics.avg_inference_ms,
                    "total_inferences": len(metrics.inference_times_ms),
                    "actual_provider": metrics.provider,
                }
        return summary
