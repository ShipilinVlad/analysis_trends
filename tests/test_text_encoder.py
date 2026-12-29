import os

import pytest

from youtube_analytics.analysis import BGE_M3, TextEncoder

torch = pytest.importorskip("torch")
numpy = pytest.importorskip("numpy")


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    def __call__(self, texts, **options):
        self.calls = getattr(self, "calls", []) + [list(texts)]
        lengths = torch.tensor([float(len(text)) for text in texts])
        return FakeBatch({"lengths": lengths})


class FakeOutput:
    def __init__(self, hidden):
        self.last_hidden_state = hidden


class FakeModel:
    device = "cpu"

    def __call__(self, lengths):
        first = torch.stack([lengths, torch.ones_like(lengths)], dim=1)
        return FakeOutput(torch.stack([first, first * 0], dim=1))


def fake_encoder(batch_size=2):
    encoder = TextEncoder("fake", batch_size=batch_size, device="cpu", precision="fp32")
    tokenizer = FakeTokenizer()
    encoder._loaded = (torch, tokenizer, FakeModel())
    return encoder, tokenizer


def test_vectors_are_normalized_cls_tokens_in_input_order():
    encoder, tokenizer = fake_encoder()

    vectors = encoder.encode(["длинный", "да", "длинный", "a"])

    assert vectors.shape == (4, 2)
    assert vectors.dtype == numpy.float32
    assert numpy.allclose(numpy.linalg.norm(vectors, axis=1), 1)
    assert numpy.allclose(vectors[0], vectors[2])
    assert vectors[0][0] > vectors[1][0] > vectors[3][0]
    assert tokenizer.calls == [["a", "да"], ["длинный"]]


def test_empty_input_gives_empty_matrix():
    encoder, _ = fake_encoder()

    assert encoder.encode([]).shape == (0, 0)


def test_encoder_id_includes_precision():
    encoder = TextEncoder(device="cpu", precision="fp32")

    assert encoder.model_name == BGE_M3
    assert encoder.encoder_id == f"{BGE_M3}@fp32"
    assert encoder._loaded is None


@pytest.mark.parametrize(
    "options", [{"batch_size": 0}, {"max_length": 4}, {"precision": "int8"}]
)
def test_invalid_options_are_rejected(options):
    with pytest.raises(ValueError):
        TextEncoder("fake", **options)


@pytest.mark.skipif(
    not os.environ.get("YOUTUBE_ANALYTICS_MODEL_TESTS"),
    reason="Нужна скачанная модель: YOUTUBE_ANALYTICS_MODEL_TESTS=1",
)
def test_real_encoder_places_translations_close():
    vectors = TextEncoder().encode(
        ["Спасибо за видео!", "Thanks for the video!", "Погода сегодня дождливая"]
    )

    assert vectors.shape == (3, 1024)
    assert vectors[0] @ vectors[1] > vectors[0] @ vectors[2]
