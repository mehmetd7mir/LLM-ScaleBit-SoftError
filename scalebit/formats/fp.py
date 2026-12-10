"""Unquantized baseline: weights stored in the compute dtype (FP16 or BF16)."""

import torch

from ..bits import float_role, xor_bit
from .base import Format, Layer, fmt_value

LAYOUT = {  # dtype -> ({class: (first bit, width)}, mantissa bits, word bits, name)
    torch.float16: ({"sign": (15, 1), "exponent": (10, 5), "mantissa": (0, 10)}, 10, 16, "fp16"),
    torch.bfloat16: ({"sign": (15, 1), "exponent": (7, 8), "mantissa": (0, 7)}, 7, 16, "bf16"),
    # float32 is only for quick CPU tests (FP16 matmuls are very slow on CPU)
    torch.float32: ({"sign": (31, 1), "exponent": (23, 8), "mantissa": (0, 23)}, 23, 32, "fp32"),
}


class FP(Format):
    def __init__(self, dtype):
        super().__init__(dtype)
        if dtype not in LAYOUT:
            raise ValueError(f"unsupported dtype {dtype}")
        self.layout, self.mant_bits, self.word_bits, self.name = LAYOUT[dtype]
        self.classes = {c: w for c, (_, w) in self.layout.items()}
        self.sanity = ("exponent", self.classes["exponent"] - 1)
        self.metadata_classes = ()

    def prepare(self, model, targets):
        for name, mod in targets:
            assert mod.weight.dtype == self.dtype, (name, mod.weight.dtype)
            self.layers.append(Layer(name, mod))
        return {}

    @torch.no_grad()
    def enable_ceiling(self):
        """Same rule applied to the weights themselves: the limit is the layer's largest |weight|.
        Lets the uncompressed model be compared under the same protection."""
        for layer in self.layers:
            layer.scale_max = float(layer.module.weight.data.abs().max())
        self.ceiling = True

    def field_counts(self, cls):
        return [l.out_features * l.in_features for l in self.layers]

    def word_bit(self, cls, bit):
        return self.layout[cls][0] + bit

    def stored_words(self, layer, cls):
        first, width = self.layout[cls]
        w = layer.module.weight.data.view(torch.int16 if self.word_bits == 16 else torch.int32)
        return (w >> first) & ((1 << width) - 1)

    def bit_role(self, cls, bit):
        return float_role(self.word_bit(cls, bit), self.mant_bits, self.word_bits)

    @torch.no_grad()
    def flip(self, L, cls, field, bit, extra=()):
        """The weight is its own stored word: flip the bit(s) in place. With clamp on, the read
        value is guarded; restore writes the saved raw word back, so it is bit-exact either way."""
        layer = self.layers[L]
        o, i = divmod(field, layer.in_features)
        w = layer.module.weight.data
        raw = w[o, i].clone()
        old_v = float(raw)
        for b in (bit, *extra):
            xor_bit(w, (o, i), self.word_bit(cls, b))
        new_v = float(w[o, i])
        if self.ceiling and not abs(new_v) <= layer.scale_max:
            w[o, i] = 0.0  # out of the layer's range or NaN; 0 is the middle of the weights
        if self.clamp:
            w[o, i] = self._guard(w[o, i:i + 1].float(), layer)[0].to(w.dtype)
        return {"L": L, "o": o, "i": i, "raw": raw,
                "old_value": fmt_value(old_v), "new_value": fmt_value(new_v)}

    @torch.no_grad()
    def restore(self, h):
        self.layers[h["L"]].module.weight.data[h["o"], h["i"]] = h["raw"]
