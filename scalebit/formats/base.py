"""Common machinery for all formats.

A format keeps the stored representation of each target layer (codes, scales, ...) on the
CPU and the dequantized weight inside the model on the GPU. A fault flips one bit of the
stored representation, recomputes only the weights that depend on it, and writes them into
the model. Restoring flips the bit back and copies the saved weights back, so the model is
bit-exact again after every trial.

Field indices are row-major over the stored array of each class, e.g. for a per-block scale
`field = row * n_blocks + block`.

Clamp (an optional read-side guard, used as a baseline for constant-bit protection): every
recomputed weight is put through nan_to_num(0) and clamped to the fault-free [min, max] of its
layer. Turn it on with `enable_clamp()` after `prepare()`, while the model is still fault-free.

Ceiling (our read-side guard): each layer keeps two extra numbers, its largest and its median
fault-free scale. A scale that reads outside [0, largest], or NaN, is taken as faulty and the
median is used instead. Both numbers come from the model being protected, so nothing is tuned to
a particular model. Turn it on with `enable_ceiling()`, like the clamp.
"""

import zlib

import torch

from ..bits import xor_bit


class Layer:
    def __init__(self, name, module):
        self.name = name
        self.module = module
        self.out_features, self.in_features = module.weight.shape
        self.store = {}


class Format:
    name = None
    classes = {}           # bit class -> width in bits
    metadata_classes = ()  # classes that are not weight elements
    sanity = None          # (class, bit) that must visibly change the output when flipped

    def __init__(self, dtype):
        self.dtype = dtype
        self.layers = []
        self.clamp = False
        self.ceiling = False

    # -- to implement -------------------------------------------------------------
    def prepare(self, model, targets):
        raise NotImplementedError

    def field_counts(self, cls):
        raise NotImplementedError

    def bit_role(self, cls, bit):
        raise NotImplementedError

    def _apply(self, layer, cls, field, bit):
        """Flip the stored bit. Return (undo list, weight region, old value, new value)."""
        raise NotImplementedError

    def _recompute(self, layer, region):
        """Dequantize `region` from the stored representation (values in self.dtype, CPU or GPU)."""
        raise NotImplementedError

    def scale_values(self, layer):
        """The stored scales of one layer, in the form `_recompute` passes to `_guard_scale`."""
        raise NotImplementedError

    # -- shared -------------------------------------------------------------------
    def word_bit(self, cls, bit):
        return bit

    def bits_per_weight(self):
        n_weights = sum(l.out_features * l.in_features for l in self.layers)
        return {c: sum(self.field_counts(c)) * w / n_weights for c, w in self.classes.items()}

    def total_bits(self, cls):
        return sum(self.field_counts(cls)) * self.classes[cls]

    @staticmethod
    def _get(w, region):
        o, cols = region
        if o is None:
            return w
        return w[o, cols]

    @staticmethod
    def _set(w, region, values):
        o, cols = region
        if o is None:
            w.copy_(values)
        else:
            w[o, cols] = values

    # -- clamp guard ----------------------------------------------------------------
    @torch.no_grad()
    def enable_clamp(self):
        """Record each layer's fault-free weight range; from now on every recomputed weight is
        clamped into it (NaN -> 0). Call on the fault-free model."""
        for layer in self.layers:
            w = layer.module.weight.data
            finite = w[torch.isfinite(w)]
            layer.wrange = (float(finite.min()), float(finite.max()))
        self.clamp = True

    def _guard(self, values, layer):
        if not self.clamp:
            return values
        lo, hi = layer.wrange
        return torch.nan_to_num(values, nan=0.0).clamp(lo, hi)

    # -- ceiling guard --------------------------------------------------------------
    @torch.no_grad()
    def enable_ceiling(self):
        """Record each layer's largest and median fault-free scale. Call on the fault-free
        model."""
        for layer in self.layers:
            s = self.scale_values(layer).flatten()
            layer.scale_max, layer.scale_median = float(s.max()), float(s.median())
        self.ceiling = True

    def _guard_scale(self, s, layer):
        if not self.ceiling:
            return s
        # A scale is never negative, so a negative one lost only its sign bit: |s| is the exact
        # stored value (v3.1.1; v3.1.0 sent it to the median, which broke 2 BF16 INT4 trials).
        s = torch.where(s < 0, -s, s)
        bad = ~(s <= layer.scale_max)  # also true for NaN
        return torch.where(bad, torch.full_like(s, layer.scale_median), s)

    @property
    def seed_name(self):
        """Name used in the trial seeds. Two formats with the same seed name get the same trials
        (same layer, field, bit and question), so they can be compared pair by pair."""
        return self.name

    @torch.no_grad()
    def flip(self, L, cls, field, bit, extra=()):
        """Flip `bit` (and the bits in `extra`, same field) of one stored value; recompute the
        weights that depend on it. Several bits give a multi-bit fault in one word."""
        layer = self.layers[L]
        undo, old_v, new_v, region = [], None, None, None
        for b in (bit, *extra):
            u, region, ov, nv = self._apply(layer, cls, field, b)
            undo += u
            old_v = ov if old_v is None else old_v
            new_v = nv
        w = layer.module.weight.data
        saved = self._get(w, region).clone()
        values = self._guard(self._recompute(layer, region), layer)
        self._set(w, region, values.to(device=w.device, dtype=w.dtype))
        return {"L": L, "undo": undo, "region": region, "saved": saved,
                "old_value": old_v, "new_value": new_v}

    @torch.no_grad()
    def restore(self, h):
        layer = self.layers[h["L"]]
        for t, idx, bit in reversed(h["undo"]):
            xor_bit(t, idx, bit)
        self._set(layer.module.weight.data, h["region"], h["saved"])

    def stored_words(self, layer, cls):
        """Raw stored values of one class in one layer, as integers (for bit statistics)."""
        raise NotImplementedError

    @staticmethod
    def _const_of(w, width):
        const = {}
        for b in range(width):
            bits = (w >> b) & 1
            lo, hi = int(bits.min()), int(bits.max())
            if lo == hi:
                const[b] = lo
        return const

    @torch.no_grad()
    def constant_bits(self, classes=None):
        """For every layer and class: the bit positions that hold the same value in all fields,
        and that value. A decoder that forces these bits back to their known value corrects any
        flip in them at no memory cost (one small pattern per tensor).

        A class with a single value per layer (the NVFP4 tensor scale) has nothing to compare
        inside a layer, so it is checked across all layers of the model instead: the pattern is
        then one per model, and every layer gets the same dict."""
        out = {}
        for cls in classes or self.metadata_classes:
            width = self.classes[cls]
            # One layer at a time: holding the words of every layer at once needs as much GPU
            # memory as the model itself (FP16 baseline of a 7B model runs out of memory on L4).
            per_layer, singles = [], []
            for layer in self.layers:
                w = self.stored_words(layer, cls).flatten()
                if w.numel() > 1:
                    per_layer.append(self._const_of(w, width))
                    singles = None
                else:
                    per_layer.append({})
                    if singles is not None:
                        singles.append(w)
                del w
            if self.layers and singles is not None:
                const = self._const_of(torch.cat(singles), width) if len(singles) > 1 else {}
                out[cls] = [dict(const) for _ in self.layers]
                continue
            out[cls] = per_layer
        return out

    def model_wide_classes(self):
        """Classes whose constant bits are computed across layers (one value per layer)."""
        return [c for c in self.classes
                if self.layers and all(n <= 1 for n in self.field_counts(c))]

    @torch.no_grad()
    def fingerprint(self):
        """Checksum of all target weights and stored arrays. Any single bit left flipped changes
        it, so comparing before and after a run catches a missed restore."""
        acc = []
        for l in self.layers:
            w = l.module.weight.data
            acc.append(int(w.view(torch.int16).to(torch.int32).sum()))
            for t in l.store.values():
                acc.append(zlib.crc32(t.contiguous().view(torch.uint8).numpy()))
        return acc

def fmt_value(x):
    if isinstance(x, float):
        return f"{x:.6g}"
    return str(x)
