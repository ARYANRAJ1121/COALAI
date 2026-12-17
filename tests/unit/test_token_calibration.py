from coalai.models.contracts import Message
from coalai.reliability.context import estimate_tokens
from coalai.reliability.tokens import (
    DEFAULT_CHARS_PER_TOKEN,
    MIN_SAMPLES,
    RATIO_FLOOR,
    TokenCalibrator,
)


def _feed(cal: TokenCalibrator, key: str, chars: int, tokens: int, times: int) -> None:
    for _ in range(times):
        cal.observe(key, chars, tokens)


def test_unknown_or_new_model_uses_default_ratio() -> None:
    cal = TokenCalibrator()
    assert cal.chars_per_token("groq:x") == DEFAULT_CHARS_PER_TOKEN
    assert cal.chars_per_token(None) == DEFAULT_CHARS_PER_TOKEN
    _feed(cal, "groq:x", 4000, 1000, MIN_SAMPLES - 1)
    assert cal.chars_per_token("groq:x") == DEFAULT_CHARS_PER_TOKEN


def test_plain_english_learns_a_higher_ratio_and_estimates_fewer_tokens() -> None:
    cal = TokenCalibrator()
    _feed(cal, "m", 4400, 1000, 10)  # 4.4 chars per token
    cpt = cal.chars_per_token("m")
    assert DEFAULT_CHARS_PER_TOKEN < cpt < 4.4  # shaded down by the safety margin
    msgs = [Message(role="user", content="x" * 4400)]
    assert estimate_tokens(msgs, cpt) < estimate_tokens(msgs)


def test_dense_text_learns_a_lower_ratio_and_estimates_more_tokens() -> None:
    cal = TokenCalibrator()
    _feed(cal, "m", 2000, 1000, 10)  # 2.0 chars per token (code, CJK)
    cpt = cal.chars_per_token("m")
    assert cpt < DEFAULT_CHARS_PER_TOKEN
    msgs = [Message(role="user", content="x" * 2000)]
    assert estimate_tokens(msgs, cpt) > estimate_tokens(msgs)


def test_learned_estimate_never_below_real_count_for_steady_traffic() -> None:
    cal = TokenCalibrator()
    _feed(cal, "m", 4400, 1000, 20)
    assert 4400 / cal.chars_per_token("m") >= 1000


def test_bad_samples_are_ignored() -> None:
    cal = TokenCalibrator()
    for chars, tokens in ((50, 20), (4000, 0), (4000, None), (4000, -5)):
        cal.observe("m", chars, tokens)  # type: ignore[arg-type]
    cal.observe("m", 4000, 10, overhead_tokens=50)  # overhead exceeds the real count
    assert cal.snapshot() == {}


def test_ratio_is_clamped() -> None:
    cal = TokenCalibrator()
    _feed(cal, "m", 400, 4000, 10)  # absurd: 0.1 chars per token
    assert cal.chars_per_token("m") == RATIO_FLOOR


def test_models_are_tracked_separately() -> None:
    cal = TokenCalibrator()
    _feed(cal, "a", 4400, 1000, 10)
    _feed(cal, "b", 2000, 1000, 10)
    assert cal.chars_per_token("a") > cal.chars_per_token("b")
