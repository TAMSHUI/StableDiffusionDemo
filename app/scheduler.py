# ---------------------------------------------------------------------
# Euler Discrete Scheduler - Pure NumPy Implementation
# No torch/diffusers dependency required
# Based on the Euler Discrete scheduler algorithm from diffusers
# Supports both epsilon and v-prediction types
# ---------------------------------------------------------------------

import numpy as np


class EulerDiscreteSchedulerNumpy:
    """
    Pure numpy implementation of Euler Discrete Scheduler
    for Stable Diffusion denoising loop.
    SD v2.1 uses v-prediction type.
    """

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        beta_start: float = 0.00085,
        beta_end: float = 0.012,
        beta_schedule: str = "scaled_linear",
        prediction_type: str = "v_prediction",
    ):
        self.num_train_timesteps = num_train_timesteps
        self.prediction_type = prediction_type

        if beta_schedule == "scaled_linear":
            betas = np.linspace(beta_start**0.5, beta_end**0.5, num_train_timesteps) ** 2
        elif beta_schedule == "linear":
            betas = np.linspace(beta_start, beta_end, num_train_timesteps)
        else:
            raise ValueError(f"Unknown beta_schedule: {beta_schedule}")

        self.betas = betas.astype(np.float64)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = np.cumprod(self.alphas)

        # Compute sigmas
        self._sigmas = ((1 - self.alphas_cumprod) / self.alphas_cumprod) ** 0.5

        self.timesteps = np.array([], dtype=np.float32)
        self.sigmas = np.array([], dtype=np.float32)
        self.init_noise_sigma = 1.0

    def set_timesteps(self, num_inference_steps: int):
        """Set the discrete timesteps for the diffusion chain."""
        self.num_inference_steps = num_inference_steps

        step_ratio = self.num_train_timesteps / num_inference_steps
        timesteps = np.arange(0, num_inference_steps) * step_ratio
        timesteps = np.round(timesteps)[::-1].copy()

        sigmas = np.interp(timesteps, np.arange(len(self._sigmas)), self._sigmas)
        sigmas = np.concatenate([sigmas, [0.0]])
        self.sigmas = sigmas.astype(np.float32)

        self.timesteps = timesteps.astype(np.float32)
        self.init_noise_sigma = float(np.max(self.sigmas))

    def scale_model_input(self, sample: np.ndarray, timestep_idx: int) -> np.ndarray:
        """Scale the denoising model input by (sigma^2 + 1)^-0.5."""
        sigma = self.sigmas[timestep_idx]
        sample = sample / ((sigma**2 + 1) ** 0.5)
        return sample.astype(np.float32)

    def step(
        self,
        model_output: np.ndarray,
        timestep_idx: int,
        sample: np.ndarray,
    ) -> np.ndarray:
        """
        Predict the sample at the previous timestep by reversing the SDE.
        Using Euler method. Supports epsilon and v-prediction.

        Args:
            model_output: Output from the UNet model
            timestep_idx: Index into the sigmas array
            sample: Current noisy sample (unscaled latent)

        Returns:
            prev_sample: Denoised sample at previous timestep
        """
        sigma = float(self.sigmas[timestep_idx])
        sigma_next = float(self.sigmas[timestep_idx + 1])

        # 1. Compute predicted original sample (x_0)
        if self.prediction_type == "epsilon":
            pred_original_sample = sample - sigma * model_output

        elif self.prediction_type == "v_prediction":
            # SD v2.1 uses v-prediction
            # x_0 = model_output * (-sigma / sqrt(sigma^2 + 1)) + sample / (sigma^2 + 1)
            pred_original_sample = (
                model_output * (-sigma / (sigma**2 + 1) ** 0.5)
                + sample / (sigma**2 + 1)
            )

        elif self.prediction_type == "sample":
            pred_original_sample = model_output

        else:
            raise ValueError(f"Unknown prediction_type: {self.prediction_type}")

        # 2. Compute derivative (dx/dsigma)
        derivative = (sample - pred_original_sample) / sigma

        # 3. Take Euler step
        dt = sigma_next - sigma
        prev_sample = sample + derivative * dt

        return prev_sample.astype(np.float32)
