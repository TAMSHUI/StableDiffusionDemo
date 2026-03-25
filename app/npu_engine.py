# ---------------------------------------------------------------------
# NPU Inference Engine - ONNX Runtime with QNN Execution Provider
# Manages ONNX model loading and NPU/CPU inference sessions
# ---------------------------------------------------------------------

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np
import onnxruntime as ort

logger = logging.getLogger(__name__)


class ExecutionProvider(Enum):
    """Supported execution providers."""

    NPU = "QNNExecutionProvider"
    CPU = "CPUExecutionProvider"


@dataclass
class InferenceMetrics:
    """Tracks inference performance metrics."""

    load_time_ms: float = 0.0
    inference_times_ms: list[float] = field(default_factory=list)
    provider: str = ""
    model_name: str = ""

    @property
    def avg_inference_ms(self) -> float:
        if not self.inference_times_ms:
            return 0.0
        return sum(self.inference_times_ms) / len(self.inference_times_ms)

    @property
    def last_inference_ms(self) -> float:
        if not self.inference_times_ms:
            return 0.0
        return self.inference_times_ms[-1]


class NPUEngine:
    """
    Manages ONNX Runtime sessions targeting Qualcomm NPU via QNN EP.
    Falls back to CPU execution provider if NPU is not available.
    """

    def __init__(self):
        self._sessions: dict[str, ort.InferenceSession] = {}
        self._metrics: dict[str, InferenceMetrics] = {}
        self._active_provider = ExecutionProvider.CPU
        self._detect_npu()

    def _detect_npu(self):
        """Detect available execution providers and prefer NPU."""
        available = ort.get_available_providers()
        logger.info(f"Available ONNX Runtime providers: {available}")
        if ExecutionProvider.NPU.value in available:
            self._active_provider = ExecutionProvider.NPU
            logger.info("NPU (QNN) execution provider detected and selected.")
        else:
            self._active_provider = ExecutionProvider.CPU
            logger.warning(
                "NPU not available. Falling back to CPU execution provider. "
                "Install onnxruntime-qnn for NPU support."
            )

    @property
    def is_npu_available(self) -> bool:
        return self._active_provider == ExecutionProvider.NPU

    @property
    def active_provider_name(self) -> str:
        if self._active_provider == ExecutionProvider.NPU:
            return "Qualcomm NPU (QNN)"
        return "CPU"

    def _get_session_options(self) -> ort.SessionOptions:
        """Create optimized session options."""
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.log_severity_level = 3  # Warning level
        return opts

    def _get_provider_options(self) -> list:
        """Build provider list with options."""
        providers = []
        if self._active_provider == ExecutionProvider.NPU:
            providers.append(
                (
                    ExecutionProvider.NPU.value,
                    {
                        "backend_path": "QnnHtp.dll",
                        "htp_performance_mode": "burst",
                    },
                )
            )
        providers.append(ExecutionProvider.CPU.value)
        return providers

    def load_model(self, name: str, model_path: str | Path) -> bool:
        """
        Load an ONNX model into an inference session.

        Args:
            name: Identifier for the model (e.g., 'text_encoder', 'unet', 'vae')
            model_path: Path to the .onnx model file

        Returns:
            True if model loaded successfully
        """
        model_path = Path(model_path)
        if not model_path.exists():
            logger.error(f"Model file not found: {model_path}")
            return False

        start = time.perf_counter()
        try:
            session = ort.InferenceSession(
                str(model_path),
                sess_options=self._get_session_options(),
                providers=self._get_provider_options(),
            )
            elapsed = (time.perf_counter() - start) * 1000

            actual_provider = session.get_providers()[0] if session.get_providers() else "Unknown"
            self._sessions[name] = session
            self._metrics[name] = InferenceMetrics(
                load_time_ms=elapsed,
                provider=actual_provider,
                model_name=name,
            )

            logger.info(
                f"Loaded model '{name}' from {model_path} "
                f"in {elapsed:.1f}ms (provider: {actual_provider})"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to load model '{name}': {e}")
            return False

    def run(self, name: str, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        """
        Run inference on a loaded model.

        Args:
            name: Model identifier
            inputs: Dict mapping input names to numpy arrays

        Returns:
            List of output numpy arrays
        """
        session = self._sessions.get(name)
        if session is None:
            raise RuntimeError(f"Model '{name}' is not loaded.")

        start = time.perf_counter()
        outputs = session.run(None, inputs)
        elapsed = (time.perf_counter() - start) * 1000

        self._metrics[name].inference_times_ms.append(elapsed)
        return outputs

    def get_metrics(self, name: str) -> InferenceMetrics | None:
        return self._metrics.get(name)

    def get_all_metrics(self) -> dict[str, InferenceMetrics]:
        return dict(self._metrics)

    def get_input_info(self, name: str) -> list[dict]:
        """Get input tensor information for a loaded model."""
        session = self._sessions.get(name)
        if session is None:
            return []
        return [
            {"name": inp.name, "shape": inp.shape, "type": inp.type}
            for inp in session.get_inputs()
        ]

    def get_output_info(self, name: str) -> list[dict]:
        """Get output tensor information for a loaded model."""
        session = self._sessions.get(name)
        if session is None:
            return []
        return [
            {"name": out.name, "shape": out.shape, "type": out.type}
            for out in session.get_outputs()
        ]

    def unload_all(self):
        """Release all loaded sessions."""
        self._sessions.clear()
        self._metrics.clear()
