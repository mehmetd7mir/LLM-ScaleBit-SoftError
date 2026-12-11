# LLM-ScaleBit-SoftError

Single-bit fault injection into the stored weights of 4-bit LLMs, **including the metadata**
(scales, zero points) that most fault-injection studies leave out. The goal is a fair,
bit-count-aware comparison of 4-bit formats against an FP16 baseline.

## Formats

| name | elements | metadata | bits/weight |
|---|---|---|---|
| `fp` | FP16 or BF16 weights | none | 16 |
| `int4_rtn` | INT4, group 128 | FP16 scale + 4-bit zero point per group | 4.156 |
| `int4_gptq` | same layout, loaded from a published GPTQ checkpoint | same | 4.156 |
| `mxfp4` | E2M1, block 32 (OCP MX v1.0) | E8M0 scale per block | 4.25 |
| `nvfp4` | E2M1, block 16 | E4M3 scale per block + FP32 scale per tensor | 4.5 |

`int4_rtn`, `mxfp4` and `nvfp4` use round-to-nearest, so the main comparison differs only in
the format. `int4_gptq` shares the `int4_rtn` layout and isolates the effect of a
calibrated quantizer. Checks against reference implementations:

- MXFP4 matches torchao bit for bit.
- NVFP4 matches compressed-tensors (llm-compressor) in scales and values.
- INT4 reads the AutoGPTQ v1 layout, with the stored zero point plus one.

## Fault model

- **One trial:** one bit of one stored value flips, one question is evaluated, and the bit is
  restored. After every trial the model is bit-exact again.
- **Targets:** all linear layers inside the transformer blocks (q, k, v, o, gate, up, down).
- **Sampling:** each bit position of each class (for example the 8 bits of an MXFP4 scale) gets
  the same number of trials. Within a trial the layer is picked in proportion to its number of
  fields, then the field and the question are drawn uniformly.
- **Outcomes:**
  - `masked`: same answer as the fault-free run.
  - `sdc`: the answer changed silently.
  - `visible`: NaN or Inf appeared.
  - `benign`: GSM8K only; the text changed but the final answer did not.

Two extra measurements:

- **Constant bits.** At setup, every tensor's stored metadata is scanned for bit positions that
  never change (for example the E8M0 MSB, which is 0 unless a block holds a weight of 8 or
  more). They are saved to `constant_bits.json`. The analysis then reports the FIT a decoder
  would have if it forced those bits back to their known value, using the same trials.
- **Persistent faults.** `Experiment.run_persistent(cls, bit)` keeps one flip in place while
  every question is answered, since a memory fault lasts until the model is reloaded.

The NVFP4 tensor scale has one value per layer, so its constant bits are checked across all
layers of the model (one pattern per model).

## Variants

Set in `Config`; each variant writes to its own folder (`<format>_<dtype>_<variant>`). Variant
trials use the same seeds as the main run, so they hit the same layer, field and question.

| setting | meaning |
|---|---|
| `fault="double"` | bit `b` and bit `b-1` of the same stored word flip together (SECDED detects, cannot correct) |
| `protection="constant"` | the decoder forces bits that are constant in the tensor back to their value |
| `protection="constant+tmr"` | as above, and the NVFP4 tensor scale is kept in three copies (majority vote) |
| `protection="clamp"` | every recomputed weight is clamped to the fault-free range of its layer, NaN -> 0 |
| `protection="ceiling"` | a negative scale (only its sign bit flipped) becomes `abs(s)`; a scale above the largest fault-free scale of its layer, or NaN, is replaced by the layer's median scale (v3.1.1; v3.1.0 also sent negative scales to the median) |
| `fmt="nvfp4_safe"` | NVFP4 converted so that no block scale is one bit flip away from NaN |
| `site="nan"` | NVFP4 block scales: hit only blocks one flip from NaN, with that flip |
| `target="head"` | faults in `lm_head` instead of the transformer layers (`fmt="fp"` only) |
| `bits={"scale": [14]}` | run only these bit positions of a class |

For single-bit faults, constant-bit protection is exact, so the analysis also computes it from
the main trials (`fit_constant_bits_protected`, `fit_constant_bits_tmr_protected`). A run with
protection on is needed only for double faults. `scalebit.overhead.benchmark()` times the
read-side cost of each protection on one large layer.

## Main experiment: work packages

`scalebit/packages.py` splits the main experiment into three independent packages, one model
each. Open `notebooks/run_package.ipynb` in Colab (L4), set `PERSON`, *Run all*. Results go to
the person's own Drive; a complete run gets a `DONE` file and is skipped on the next *Run all*.
At the end the notebook writes a zip to `LLM-ScaleBit-Results/GONDERILECEKLER/` ("to send"). The lead puts all zips
in `LLM-ScaleBit-Results/_incoming/` and runs `notebooks/analyze.ipynb`.

| package | model | runs | L4 hours [estimate] |
|---|---|---|---|
| `zulal` | Qwen2.5-3B-Instruct | MMLU + ARC + GSM8K (5 formats), BF16 sub-study, clamp and 2-bit runs, cost benchmark | ~8 |
| `mehmet` | Qwen2.5-7B-Instruct | MMLU + ARC + GSM8K (5 formats) | ~8.5 |
| `mustafa` | Llama-3.1-8B-Instruct | MMLU + ARC + GSM8K (5 formats) | ~9.5 |

Trials per bit position: MMLU 300 (element 1000, tensor scale 30); ARC 200 (element 500,
tensor scale 20); GSM8K 100 (element 300, tensor scale 10). Persistent faults: 20 on the critical bit of each format, MMLU.

Second round (`notebooks/run_round2.ipynb`, packages `zulal2`, `mehmet2`, `mustafa2`): the two
protections above, faults in `lm_head`, the margin of every generated GSM8K token, and BF16 compute
for the 7B and 8B models. About 3, 6 and 6 L4 hours [estimate].

The stored arrays live on the CPU and the dequantized weights live on the GPU. A flip
recomputes only the weights that depend on the flipped bit: one element, one block or group,
or, for the NVFP4 tensor scale, the whole layer.

## Tasks

- **`mmlu`:** MMLU (`cais/mmlu`), 500 test questions drawn evenly from the 57 subjects with a
  fixed seed; the standard 5-shot prompt (identical to tinyMMLU's). One forward pass picks the
  answer from the logits of A/B/C/D.
- **`arc`:** ARC-Challenge (`allenai/ai2_arc`), 500 of the 4-choice test questions with a fixed
  seed, 5-shot prompt in the same format.
- **`tinymmlu`:** tinyMMLU, 100 questions (used by the pilot and the October comparison).
- **`gsm8k`:** tinyGSM8K, 100 questions, greedy decoding (up to 512 tokens; goldens that hit
  the limit are left out of the trials). A faulty run is first checked with a
  single teacher-forced pass over the golden tokens. If every argmax matches, the output is
  identical and no generation is needed. Otherwise generation continues from the first
  divergent token and the final number is compared with the golden answer.

A trial evaluates one question, so a larger question pool costs only the golden run.
Persistent faults use the first 100 questions of the (balanced, shuffled) MMLU list. Dataset
revisions are pinned in `scalebit/tasks.py`. Result folders written before v3.0.0 (whose `mmlu`
was tinyMMLU) are refused by the package runner and by `scalebit.paper`.

## Running on Colab

For the main experiment use `notebooks/run_package.ipynb` (above). For a single run, open
`notebooks/run_experiment.ipynb` in Colab with an L4 runtime, set the config cell and run
all cells. The notebook clones this repository, writes results to Google Drive and resumes
after a disconnect. `notebooks/analyze.ipynb` builds the tables and plots from all runs.

Class-level AVF intervals are Clopper-Pearson on the pooled counts of the class. This is valid
because every bit position of a class gets the same number of trials.

Results layout:

```
<results_root>/<study>/<model>/<task>/<format>_<dtype>[_<variant>]/
    run_info.json       settings, versions, GPU, git commit
    golden.jsonl        fault-free output per question
    constant_bits.json  bit positions that never change, per tensor and class
    trials_<class>.csv  one row per trial
    persistent_<class>_b<bit>.csv   optional persistent-fault runs
    DONE / FAILED       written by the package runner
```

The analysis also reports every table with near-tie questions left out (MMLU questions whose
two best letters are within 0.1 in logit at golden; suffix `_no_near_tie`).

## Paper files

`scalebit/paper.py` turns the analysis into what the paper includes, on a laptop (CPU, no model):

```
python -m scalebit.paper --paper path/to/paper zulal_*.zip mehmet_*.zip mustafa_*.zip
```

It merges the zips into `<folder of the first zip>/_merged/`, writes the CSV tables there, and
writes `path/to/paper/results/`: `tables/*.tex` (bare `tabular`s), `figures/*.pdf` and
`numbers.tex`, which defines every number the text uses as `\R{key}` (all keys are listed at the
top of the file). Only `results/` is replaced, and only if this tool made it. The last cell of
`notebooks/analyze.ipynb` does the same on Colab.

## Local tests

```
pip install -r requirements.txt pytest
python -m pytest tests
```

The tests run on the CPU in a few seconds. `float32` is accepted as a compute dtype for quick
CPU runs only; the experiments use `float16` (and `bfloat16` for the dtype sub-study).

## Status

Research code for a paper in preparation (Ankara Yıldırım Beyazıt University).
