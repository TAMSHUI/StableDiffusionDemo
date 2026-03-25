# ---------------------------------------------------------------------
# Chinese-to-English Translator using MarianMT (ONNX)
# Helsinki-NLP/opus-mt-zh-en quantized INT8
# Runs on CPU, no NPU needed (~0.5s per sentence)
# ---------------------------------------------------------------------

import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

logger = logging.getLogger(__name__)

# Model constants
DEFAULT_TRANSLATOR_DIR = Path(__file__).parent.parent / "model" / "translator"
DECODER_START_TOKEN_ID = 65000
EOS_TOKEN_ID = 0
PAD_TOKEN_ID = 65000
MAX_LENGTH = 200
NUM_LAYERS = 6
NUM_HEADS = 8
HEAD_DIM = 64


def _is_chinese(text: str) -> bool:
    """Check if text contains Chinese characters."""
    return bool(re.search(r'[\u4e00-\u9fff\u3400-\u4dbf]', text))


class MarianTokenizer:
    """Tokenizer for MarianMT using sentencepiece + vocab.json mapping."""

    def __init__(self, model_dir: Path):
        self._sp = spm.SentencePieceProcessor()
        self._sp.Load(str(model_dir / "source.spm"))

        self._sp_target = spm.SentencePieceProcessor()
        self._sp_target.Load(str(model_dir / "target.spm"))

        with open(model_dir / "vocab.json", encoding="utf-8") as f:
            self._vocab = json.load(f)
        self._inv_vocab = {v: k for k, v in self._vocab.items()}

    def encode_source(self, text: str) -> list[int]:
        """Encode source text to token ids using spm + vocab mapping."""
        pieces = self._sp.EncodeAsPieces(text)
        ids = []
        for piece in pieces:
            if piece in self._vocab:
                ids.append(self._vocab[piece])
            else:
                ids.append(self._vocab.get("<unk>", 1))
        ids.append(EOS_TOKEN_ID)  # </s>
        return ids

    def decode_target(self, ids: list[int]) -> str:
        """Decode target token ids to text."""
        # Convert ids back to pieces via vocab
        pieces = []
        for tid in ids:
            token = self._inv_vocab.get(tid, "")
            if token in ("</s>", "<pad>", "<unk>"):
                continue
            pieces.append(token)
        # Join and clean sentencepiece markers
        text = "".join(pieces).replace("▁", " ").strip()
        return text


class Translator:
    """
    Chinese-to-English translator using ONNX Runtime on CPU.
    Uses Helsinki-NLP/opus-mt-zh-en (MarianMT) INT8 quantized.
    """

    def __init__(self, model_dir: str | Path | None = None):
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_TRANSLATOR_DIR
        self._encoder: ort.InferenceSession | None = None
        self._decoder: ort.InferenceSession | None = None
        self._tokenizer: MarianTokenizer | None = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self):
        """Load encoder, decoder, and tokenizers."""
        logger.info("Loading translator models...")
        start = time.perf_counter()

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ["CPUExecutionProvider"]

        self._encoder = ort.InferenceSession(
            str(self.model_dir / "encoder.onnx"), sess_options=opts, providers=providers
        )
        self._decoder = ort.InferenceSession(
            str(self.model_dir / "decoder_no_past.onnx"), sess_options=opts, providers=providers
        )

        self._tokenizer = MarianTokenizer(self.model_dir)

        elapsed = (time.perf_counter() - start) * 1000
        logger.info(f"Translator loaded in {elapsed:.0f}ms")
        self._loaded = True

    def translate(self, text: str) -> str:
        """
        Translate Chinese text to English.
        If text is not Chinese, returns it unchanged.
        """
        if not self._loaded:
            raise RuntimeError("Translator not loaded. Call load() first.")

        text = text.strip()
        if not text:
            return ""

        if not _is_chinese(text):
            return text

        start = time.perf_counter()

        # Tokenize source
        token_ids = self._tokenizer.encode_source(text)
        input_ids = np.array([token_ids], dtype=np.int64)
        attention_mask = np.ones_like(input_ids, dtype=np.int64)

        # Encode
        encoder_out = self._encoder.run(
            None,
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )[0]  # [1, seq_len, 512]

        # Autoregressive decode (no KV cache, simpler but slightly slower)
        decoder_ids = [DECODER_START_TOKEN_ID]

        for step in range(MAX_LENGTH):
            dec_input = np.array([decoder_ids], dtype=np.int64)

            logits = self._decoder.run(
                None,
                {
                    "input_ids": dec_input,
                    "encoder_attention_mask": attention_mask,
                    "encoder_hidden_states": encoder_out,
                },
            )[0]  # [1, seq_len, vocab]

            # Greedy: take argmax of last token
            next_token = int(np.argmax(logits[0, -1, :]))

            if next_token == EOS_TOKEN_ID:
                break

            decoder_ids.append(next_token)

        # Decode output tokens (skip the start token)
        result = self._tokenizer.decode_target(decoder_ids[1:])

        elapsed = (time.perf_counter() - start) * 1000
        logger.info(f"Translated in {elapsed:.0f}ms: '{text}' -> '{result}'")
        return result
