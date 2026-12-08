"""Local ONNX Runtime loader shared by the embedder and the reranker.

Why ONNX Runtime instead of sentence-transformers: PyTorch publishes no wheels for the
Intel-macOS / Python 3.13 development environment. The same pinned model weights are used
(their official ONNX exports), so results match the original models. The embedder and reranker
sit behind small interfaces, so a sentence-transformers backend can replace this module.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnxruntime as ort  # type: ignore[import-untyped]  # ships no type information
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

logger = logging.getLogger(__name__)

ONNX_FILE = "onnx/model.onnx"
TOKENIZER_FILE = "tokenizer.json"
PAD_TOKEN = "[PAD]"

FloatArray = npt.NDArray[np.float32]


class ModelLoadError(RuntimeError):
    """A model or tokenizer could not be found, downloaded or loaded."""


class ModelInferenceError(RuntimeError):
    """Inference failed or returned an unusable result."""


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    revision: str
    max_tokens: int


def model_directory(spec: ModelSpec, models_dir: Path) -> Path:
    safe_name = spec.model_id.replace("/", "__")
    return models_dir / safe_name / spec.revision[:12]


def ensure_model_files(spec: ModelSpec, models_dir: Path, *, allow_download: bool = True) -> Path:
    """Return the local model directory, downloading pinned files if they are missing."""
    directory = model_directory(spec, models_dir)
    missing = [name for name in (ONNX_FILE, TOKENIZER_FILE) if not (directory / name).is_file()]
    if not missing:
        return directory
    if not allow_download:
        raise ModelLoadError(f"model files for {spec.model_id} are missing and downloads are off")
    try:
        for name in missing:
            hf_hub_download(
                repo_id=spec.model_id,
                filename=name,
                revision=spec.revision,
                local_dir=directory,
            )
    except Exception as error:
        raise ModelLoadError(f"could not download model {spec.model_id}") from error
    return directory


class OnnxEncoder:
    """Tokenizer + ONNX session. Thread-safe for inference (ONNX Runtime sessions are)."""

    def __init__(self, spec: ModelSpec, models_dir: Path, *, allow_download: bool = True) -> None:
        directory = ensure_model_files(spec, models_dir, allow_download=allow_download)
        try:
            tokenizer = Tokenizer.from_file(str(directory / TOKENIZER_FILE))
            tokenizer.enable_truncation(max_length=spec.max_tokens)
            tokenizer.enable_padding(
                pad_id=tokenizer.token_to_id(PAD_TOKEN) or 0, pad_token=PAD_TOKEN
            )
            options = ort.SessionOptions()
            options.log_severity_level = 3
            session = ort.InferenceSession(
                str(directory / ONNX_FILE), options, providers=["CPUExecutionProvider"]
            )
        except Exception as error:
            raise ModelLoadError(f"could not load model {spec.model_id}") from error
        self._tokenizer = tokenizer
        self._session = session
        self._input_names = {item.name for item in session.get_inputs()}
        self._output_names = [item.name for item in session.get_outputs()]
        self.spec = spec

    @property
    def output_names(self) -> list[str]:
        return list(self._output_names)

    def run(self, batch: Sequence[str] | Sequence[tuple[str, str]]) -> dict[str, FloatArray]:
        """Tokenize a batch of texts (or text pairs) and return all model outputs by name."""
        if not batch:
            raise ModelInferenceError("empty batch")
        try:
            encodings = self._tokenizer.encode_batch(list(batch))
            inputs: dict[str, npt.NDArray[np.int64]] = {
                "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
            }
            feed = {name: value for name, value in inputs.items() if name in self._input_names}
            outputs = self._session.run(self._output_names, feed)
        except Exception as error:
            raise ModelInferenceError("model inference failed") from error
        return {
            name: np.asarray(value, dtype=np.float32)
            for name, value in zip(self._output_names, outputs, strict=True)
        }
