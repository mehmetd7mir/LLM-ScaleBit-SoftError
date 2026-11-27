import math

from scalebit.paper import model_key, num, pct, ratio


def test_num():
    assert num(0) == "0"
    assert num(0.30) == "0.30"
    assert num(0.0585938) == "0.059"
    assert num(0.00429688) == r"\ensuremath{4.3\times10^{-3}}"
    assert num(9.96e-4) == r"\ensuremath{1.0\times10^{-3}}"
    assert num(math.nan) == "--"


def test_ratio_pct_model():
    assert ratio(69.8) == r"70\ensuremath{\times}"
    assert ratio(5.12) == r"5.1\ensuremath{\times}"
    assert ratio(math.nan) == "--"
    assert pct(0.374) == "37"
    assert model_key("Qwen2.5-7B-Instruct") == "qwen7b"
    assert model_key("Qwen2.5-3B-Instruct") == "qwen3b"
    assert model_key("Llama-3.1-8B-Instruct") == "llama8b"
