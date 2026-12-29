from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from youtube_analytics.analysis.transformers_sentiment import bf16_supported, models_dir

BGE_M3 = "BAAI/bge-m3"


class TextEncoder:
    def __init__(
        self,
        model_name: str = BGE_M3,
        *,
        device: str = "auto",
        precision: Literal["auto", "fp32", "bf16"] = "auto",
        batch_size: int = 32,
        max_length: int = 512,
        cache_dir: Path | None = None,
    ) -> None:
        if batch_size < 1 or max_length < 8:
            raise ValueError("Некорректный размер пакета или длина текста")
        if precision not in ("auto", "fp32", "bf16"):
            raise ValueError("Точность должна быть auto, fp32 или bf16")
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self._device_name = device
        self._precision_name = precision
        self._cache_dir = models_dir() if cache_dir is None else cache_dir
        self._runtime: tuple[str, str] | None = None
        self._loaded: tuple[Any, Any, Any] | None = None

    def _resolve(self) -> tuple[str, str]:
        if self._runtime is None:
            import torch

            device = self._device_name
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            precision = self._precision_name
            if precision == "auto":
                precision = "bf16" if bf16_supported(torch, device) else "fp32"
            elif precision == "bf16" and not bf16_supported(torch, device):
                raise ValueError("Устройство не поддерживает bf16")
            self._runtime = (device, precision)
        return self._runtime

    @property
    def device(self) -> str:
        return self._resolve()[0]

    @property
    def precision(self) -> str:
        return self._resolve()[1]

    @property
    def encoder_id(self) -> str:
        return f"{self.model_name}@{self.precision}"

    def _load(self) -> tuple[Any, Any, Any]:
        if self._loaded is None:
            import torch
            from transformers import AutoModel, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, cache_dir=self._cache_dir
            )
            model = AutoModel.from_pretrained(
                self.model_name, cache_dir=self._cache_dir
            )
            model.to(self.device).eval()
            self._loaded = (torch, tokenizer, model)
        return self._loaded

    def encode(self, texts: Sequence[str]) -> Any:
        import numpy

        if not texts:
            return numpy.zeros((0, 0), dtype=numpy.float32)
        torch, tokenizer, model = self._load()
        device, precision = self._resolve()
        unique = sorted(set(texts), key=lambda text: (len(text), text))
        vectors: dict[str, Any] = {}
        with (
            torch.inference_mode(),
            torch.autocast(
                device.split(":")[0],
                dtype=torch.bfloat16,
                enabled=precision == "bf16",
            ),
        ):
            for start in range(0, len(unique), self.batch_size):
                batch = unique[start : start + self.batch_size]
                encoded = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(model.device)
                hidden = model(**encoded).last_hidden_state[:, 0].float()
                normalized = torch.nn.functional.normalize(hidden, dim=-1)
                for text, row in zip(batch, normalized.cpu().numpy(), strict=True):
                    vectors[text] = row
        return numpy.stack([vectors[text] for text in texts]).astype(numpy.float32)
