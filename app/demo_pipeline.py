# ---------------------------------------------------------------------
# Demo Pipeline - Simulates Stable Diffusion for UI demonstration
# Generates procedural images without requiring any ONNX models
# Used when model files are not available or in demo mode
# ---------------------------------------------------------------------

import hashlib
import logging
import math
import time
from typing import Callable

import numpy as np

from .pipeline import GenerationConfig, GenerationResult

logger = logging.getLogger(__name__)


class DemoPipeline:
    """
    Simulates the Stable Diffusion pipeline for UI demonstration.
    Generates procedural art images based on the prompt text,
    with realistic timing simulation to showcase the UI workflow.
    """

    def __init__(self):
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def device_info(self) -> str:
        return "演示模式 (Demo Mode)"

    @property
    def is_npu_available(self) -> bool:
        return False

    def load(self, progress_callback: Callable[[str, float], None] | None = None):
        """Simulate model loading with progress."""
        stages = [
            ("正在初始化演示模式...", 0.0),
            ("正在准备图像生成器...", 0.3),
            ("正在加载颜色映射...", 0.6),
            ("演示模式就绪!", 1.0),
        ]
        for msg, frac in stages:
            logger.info(msg)
            if progress_callback:
                progress_callback(msg, frac)
            time.sleep(0.3)
        self._loaded = True

    def generate(
        self,
        config: GenerationConfig,
        step_callback: Callable[[int, int, float], None] | None = None,
    ) -> GenerationResult:
        """Generate a procedural art image based on the prompt."""
        if not self._loaded:
            raise RuntimeError("Demo pipeline not loaded.")

        total_start = time.perf_counter()

        # Use prompt hash as deterministic seed mixed with user seed
        prompt_hash = int(hashlib.sha256(config.prompt.encode()).hexdigest()[:8], 16)
        seed = (config.seed + prompt_hash) % (2**31)
        rng = np.random.RandomState(seed)

        # Simulate text encoding
        te_start = time.perf_counter()
        time.sleep(0.05)
        te_time = (time.perf_counter() - te_start) * 1000

        # Generate image progressively through "denoising steps"
        h, w = config.height, config.width
        image = rng.randn(h, w, 3).astype(np.float32) * 0.5

        # Choose color palette based on prompt content
        palette = self._prompt_to_palette(config.prompt, rng)

        denoise_start = time.perf_counter()
        for step in range(config.num_steps):
            step_start = time.perf_counter()

            # Progressive refinement - blend noise toward target pattern
            t = (step + 1) / config.num_steps
            target = self._generate_pattern(h, w, palette, seed, t, rng)

            # Smooth denoising simulation
            alpha = t ** 0.7
            image = image * (1 - alpha) + target * alpha

            # Add diminishing noise
            noise_scale = 0.1 * (1 - t) ** 2
            image += rng.randn(h, w, 3).astype(np.float32) * noise_scale

            step_elapsed = (time.perf_counter() - step_start) * 1000
            # Add small delay to simulate real inference
            time.sleep(0.03)
            step_elapsed = (time.perf_counter() - step_start) * 1000

            if step_callback:
                step_callback(step + 1, config.num_steps, step_elapsed)

        denoise_time = (time.perf_counter() - denoise_start) * 1000

        # Simulate VAE decode
        vae_start = time.perf_counter()
        time.sleep(0.05)
        output = np.clip(image * 255, 0, 255).astype(np.uint8)
        vae_time = (time.perf_counter() - vae_start) * 1000

        total_time = (time.perf_counter() - total_start) * 1000

        return GenerationResult(
            image=output,
            total_time_ms=total_time,
            text_encode_time_ms=te_time,
            denoise_time_ms=denoise_time,
            vae_decode_time_ms=vae_time,
            steps_completed=config.num_steps,
            provider="演示模式 (Demo)",
        )

    def _prompt_to_palette(self, prompt: str, rng: np.random.RandomState) -> list:
        """Derive a color palette from the prompt text."""
        prompt_lower = prompt.lower()

        # Keyword-based palette selection
        if any(w in prompt_lower for w in ["sunset", "日落", "golden", "warm"]):
            return [(1.0, 0.6, 0.2), (0.9, 0.3, 0.1), (0.3, 0.1, 0.4), (1.0, 0.85, 0.4)]
        elif any(w in prompt_lower for w in ["ocean", "sea", "water", "海"]):
            return [(0.1, 0.3, 0.7), (0.2, 0.6, 0.8), (0.9, 0.95, 1.0), (0.05, 0.15, 0.4)]
        elif any(w in prompt_lower for w in ["mountain", "山", "snow", "雪"]):
            return [(0.3, 0.4, 0.3), (0.7, 0.75, 0.8), (1.0, 1.0, 1.0), (0.15, 0.2, 0.15)]
        elif any(w in prompt_lower for w in ["night", "夜", "cyberpunk", "neon", "城市"]):
            return [(0.05, 0.0, 0.15), (0.8, 0.1, 0.9), (0.1, 0.8, 0.9), (0.2, 0.0, 0.3)]
        elif any(w in prompt_lower for w in ["cat", "猫", "animal", "cute"]):
            return [(0.9, 0.7, 0.5), (0.4, 0.3, 0.2), (1.0, 0.9, 0.8), (0.2, 0.15, 0.1)]
        elif any(w in prompt_lower for w in ["forest", "tree", "green", "森林"]):
            return [(0.1, 0.5, 0.15), (0.2, 0.7, 0.3), (0.05, 0.3, 0.1), (0.6, 0.8, 0.3)]
        else:
            # Generate palette from prompt hash
            return [
                (rng.random(), rng.random(), rng.random())
                for _ in range(4)
            ]

    def _generate_pattern(
        self, h: int, w: int, palette: list, seed: int, t: float,
        rng: np.random.RandomState,
    ) -> np.ndarray:
        """Generate a procedural pattern blending multiple techniques."""
        image = np.zeros((h, w, 3), dtype=np.float32)

        # Create coordinate grids
        y = np.linspace(0, 1, h)[:, None]
        x = np.linspace(0, 1, w)[None, :]

        # Layer 1: Gradient base
        c1 = np.array(palette[0])
        c2 = np.array(palette[1])
        gradient = y * c1 + (1 - y) * c2
        image += gradient * 0.4

        # Layer 2: Radial patterns
        cx, cy = 0.5 + 0.2 * math.sin(seed * 0.1), 0.5 + 0.2 * math.cos(seed * 0.1)
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        c3 = np.array(palette[2])
        radial = np.exp(-dist * 3.0)[:, :, None] * c3
        image += radial * 0.3

        # Layer 3: Wave patterns
        freq = 4.0 + (seed % 10)
        wave = np.sin(x * freq * math.pi + seed * 0.3) * np.cos(y * freq * math.pi * 0.7)
        c4 = np.array(palette[3])
        image += wave[:, :, None] * c4 * 0.15

        # Layer 4: Noise texture (decreases with t for "denoising" effect)
        noise = rng.randn(h, w, 3).astype(np.float32) * 0.08 * (1 - t)
        image += noise

        # Normalize
        image = np.clip(image, 0, 1)
        return image
