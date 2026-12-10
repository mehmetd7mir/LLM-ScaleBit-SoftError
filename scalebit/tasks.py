"""Evaluation tasks. Each task gives a golden (fault-free) reference per question and judges a
faulty run against it.

mmlu      MMLU (cais/mmlu), 500 test questions drawn evenly from the 57 subjects (fixed seed),
          5-shot prompt from the dev split of the same subject, ending in "Answer:". The prompt is
          character-for-character the tinyMMLU / lm-eval format. One forward pass; the prediction
          is the argmax over the logits of " A", " B", " C", " D".
arc       ARC-Challenge (allenai/ai2_arc), 500 of the 4-choice test questions (fixed seed),
          5-shot prompt from the first 4-choice train questions, same answer format as mmlu.
tinymmlu  tinyMMLU, 100 questions (the pilot and the 27 Oct comparison used it).
gsm8k     tinyGSM8K, 100 questions, 5-shot prompt, greedy generation. A faulty run is first
          checked with a single teacher-forced pass over prompt + golden tokens: if the argmax at
          every position equals the golden token, greedy decoding would produce exactly the golden
          text, so the fault is masked. Only when the tokens diverge do we generate from the
          divergence point and compare the final numeric answer.

Outcomes: masked (identical output), benign (gsm8k only: text changed, same answer),
sdc (answer changed silently), visible (NaN/Inf in the logits).

Item order: mmlu and arc items are in a fixed shuffled order (mmlu: one question per subject in
turn), so the first k items are a balanced subset; persistent faults use the first 100.
"""

import re

import numpy as np
import torch

TINY_MMLU_ID = ("tinyBenchmarks/tinyMMLU", "all", "test")
MMLU_ID = ("cais/mmlu", "all")
ARC_ID = ("allenai/ai2_arc", "ARC-Challenge")
GSM8K_ID = ("tinyBenchmarks/tinyGSM8K", "main", "test")
# dataset revisions are pinned so every session (and every person) sees the same questions
REVISION = {"tinyBenchmarks/tinyMMLU": "cd6a8ee9e1e6f3f18f683535f6c096c386a85da3",
            "cais/mmlu": "c30699e8356da336a370243923dbaf21066bb9fe",
            "allenai/ai2_arc": "210d026faf9955653af8916fad021475a3f00453",
            "tinyBenchmarks/tinyGSM8K": "b870449ed96ee3e308748b550908332450ec4098"}
MC_QUESTIONS = 500
SAMPLE_SEED = 2026
LETTERS = "ABCD"


def _forward(model, ids, keep):
    try:
        return model(ids, use_cache=False, logits_to_keep=keep).logits[0]
    except TypeError:  # older transformers
        return model(ids, use_cache=False).logits[0, -keep:]


def mc_block(question, choices, answer=None):
    """One question in the MMLU 5-shot format; with `answer` it is a solved shot."""
    s = question.strip() + "\n" + "".join(f"{L}. {c}\n" for L, c in zip(LETTERS, choices))
    return s + ("Answer:" if answer is None else f"Answer: {LETTERS[answer]}\n\n")


def mc_prompt(topic, shots, question, choices):
    head = f"The following are multiple choice questions (with answers) about {topic}.\n\n"
    return head + "".join(mc_block(*x) for x in shots) + mc_block(question, choices)


def mmlu_sample(test_subjects, n=MC_QUESTIONS, seed=SAMPLE_SEED):
    """Indices of n test questions, one subject at a time in turn (subjects sorted, questions of
    each subject shuffled with a fixed seed), so every subject gets n/57 questions or one more."""
    rng = np.random.default_rng(seed)
    by = {}
    for i, s in enumerate(test_subjects):
        by.setdefault(s, []).append(i)
    queues = {s: list(rng.permutation(v)) for s, v in sorted(by.items())}
    out = []
    while len(out) < n and any(queues.values()):
        for s in sorted(queues):
            if queues[s] and len(out) < n:
                out.append(int(queues[s].pop(0)))
    return out


def arc_rows(rows):
    """(question, 4 choices, answer index, id) for the 4-choice ARC questions, labels A-D or
    1-4."""
    out = []
    for r in rows:
        labels, texts = list(r["choices"]["label"]), list(r["choices"]["text"])
        if len(labels) != 4:
            continue
        out.append((r["question"], texts, labels.index(r["answerKey"]), r["id"]))
    return out


class MultipleChoice:
    """Prompts ending in "Answer:"; the prediction is the best of the letter logits A-D."""
    name = None

    def _setup_letters(self, tok, device):
        letters = []
        for L in LETTERS:
            ids = tok.encode(" " + L, add_special_tokens=False)
            assert len(ids) == 1, (L, ids)
            letters.append(ids[0])
        self.letters = torch.tensor(letters, device=device)

    def _add(self, tok, device, prompt, answer, n_questions, **meta):
        if n_questions is not None and len(self.items) >= n_questions:
            return False
        assert prompt.endswith("Answer:")
        ids = tok.encode(prompt)  # adds BOS where the model uses one (Llama)
        self.items.append({"qid": len(self.items), "ids": torch.tensor([ids], device=device),
                           "answer": int(answer), **meta})
        return True

    @torch.no_grad()
    def _predict(self, model, item):
        logits = _forward(model, item["ids"], 1)[-1].float()
        if not bool(torch.isfinite(logits).all()):
            return None, None
        l4 = logits[self.letters]
        top2 = l4.topk(2).values
        return int(l4.argmax()), float(top2[0] - top2[1])

    def golden(self, model, item):
        pred, margin = self._predict(model, item)
        g = {"qid": item["qid"], "pred": pred, "finite": pred is not None,
             "correct": pred == item["answer"], "margin": margin}
        if "src" in item:
            g["src"] = item["src"]
        return g

    def judge(self, model, item, gold):
        pred, _ = self._predict(model, item)
        if pred is None:
            outcome = "visible"
        elif pred == gold["pred"]:
            outcome = "masked"
        else:
            outcome = "sdc"
        return {"outcome": outcome, "pred": "" if pred is None else pred,
                "faulty_correct": int(pred == item["answer"]), "diverge_pos": ""}


class MMLU(MultipleChoice):
    name = "mmlu"

    def __init__(self, tok, device, n_questions=None):
        from datasets import load_dataset
        n = MC_QUESTIONS if n_questions is None else n_questions
        test = load_dataset(*MMLU_ID, split="test", revision=REVISION[MMLU_ID[0]])
        dev = load_dataset(*MMLU_ID, split="dev", revision=REVISION[MMLU_ID[0]])
        shots = {}
        for r in dev:
            shots.setdefault(r["subject"], []).append((r["question"], r["choices"], r["answer"]))
        self._setup_letters(tok, device)
        self.items = []
        for i in mmlu_sample(test["subject"], n):
            r = test[i]
            p = mc_prompt(r["subject"].replace("_", " "), shots[r["subject"]][:5], r["question"],
                          r["choices"])
            self._add(tok, device, p, r["answer"], n, src=i, subject=r["subject"])
        self.info = {"dataset": "cais/mmlu (all, test)", "questions": len(self.items),
                     "sample_seed": SAMPLE_SEED, "shots": 5,
                     "subjects": len({it["subject"] for it in self.items})}


class ARC(MultipleChoice):
    name = "arc"

    def __init__(self, tok, device, n_questions=None):
        from datasets import load_dataset
        n = MC_QUESTIONS if n_questions is None else n_questions
        test = arc_rows(load_dataset(*ARC_ID, split="test", revision=REVISION[ARC_ID[0]]))
        shots = [x[:3] for x in arc_rows(load_dataset(*ARC_ID, split="train",
                                                      revision=REVISION[ARC_ID[0]]))[:5]]
        self._setup_letters(tok, device)
        self.items = []
        order = np.random.default_rng(SAMPLE_SEED).permutation(len(test))
        for i in order[:n]:
            q, choices, ans, arc_id = test[int(i)]
            self._add(tok, device, mc_prompt("science", shots, q, choices), ans, n, src=arc_id)
        self.info = {"dataset": "allenai/ai2_arc (ARC-Challenge, test, 4-choice)",
                     "questions": len(self.items), "sample_seed": SAMPLE_SEED, "shots": 5}


class TinyMMLU(MultipleChoice):
    name = "tinymmlu"

    def __init__(self, tok, device, n_questions=None):
        from datasets import load_dataset
        ds = load_dataset(*TINY_MMLU_ID[:2], split=TINY_MMLU_ID[2],
                          revision=REVISION[TINY_MMLU_ID[0]])
        self._setup_letters(tok, device)
        self.items = []
        for r in ds:
            if not self._add(tok, device, r["input_formatted"], r["answer"], n_questions):
                break
        self.info = {"dataset": "tinyBenchmarks/tinyMMLU", "questions": len(self.items)}


_NUM = re.compile(r"-?[\d,]*\.?\d+")
_STRICT = re.compile(r"####\s*(-?[\d,]*\.?\d+)")
_DONE = re.compile(r"####[^\n]*\d[^\n]*\n")


def extract_answer(text):
    m = _STRICT.search(text)
    if m:
        s = m.group(1)
    else:
        nums = _NUM.findall(text.split("Question:")[0])
        if not nums:
            return ""
        s = nums[-1]
    s = s.replace(",", "").rstrip(".")
    try:
        x = float(s)
        # a faulty model can print hundreds of digits: float() gives inf, and int(inf) raises
        return str(int(x)) if x.is_integer() else str(x)
    except ValueError:
        return s


class GSM8K:
    name = "gsm8k"

    def __init__(self, tok, device, n_questions=None, max_new_tokens=512, eos_ids=()):
        from datasets import load_dataset
        ds = load_dataset(*GSM8K_ID[:2], split=GSM8K_ID[2], revision=REVISION[GSM8K_ID[0]])
        self.tok = tok
        self.max_new = max_new_tokens
        self.eos = set(eos_ids) | ({tok.eos_token_id} if tok.eos_token_id is not None else set())
        self.items = []
        for i, r in enumerate(ds):
            if n_questions is not None and i >= n_questions:
                break
            ids = tok.encode(r["input_formatted"])  # adds BOS where the model uses one (Llama)
            self.items.append({"qid": i, "ids": torch.tensor([ids], device=device),
                               "answer": extract_answer(r["answer"])})
        self.info = {"dataset": "tinyBenchmarks/tinyGSM8K", "questions": len(self.items),
                     "max_new_tokens": max_new_tokens}

    def _stop(self, tokens):
        if tokens and tokens[-1] in self.eos:
            return True
        text = self.tok.decode(tokens, skip_special_tokens=True)
        return bool(_DONE.search(text)) or "Question:" in text

    @torch.no_grad()
    def _generate(self, model, ids, prefix):
        """Greedy decoding with KV cache, starting after `prefix` (list of already fixed tokens).
        Returns (tokens, finite)."""
        tokens = list(prefix)
        if tokens and self._stop(tokens):
            return tokens, True
        full = torch.cat([ids, torch.tensor([tokens], dtype=ids.dtype, device=ids.device)], 1) \
            if tokens else ids
        out = model(full, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        logits = out.logits[0, -1]
        while len(tokens) < self.max_new:
            if not bool(torch.isfinite(logits).all()):
                return tokens, False
            t = int(logits.argmax())
            tokens.append(t)
            if self._stop(tokens):
                break
            out = model(torch.tensor([[t]], device=ids.device), past_key_values=past,
                        use_cache=True)
            past = out.past_key_values
            logits = out.logits[0, -1]
        return tokens, True

    @torch.no_grad()
    def _teacher_forced(self, model, ids, tokens):
        """Argmax at every golden position in one pass. Returns (argmax list, finite)."""
        if not tokens:
            return [], True
        full = torch.cat([ids, torch.tensor([tokens], dtype=ids.dtype, device=ids.device)], 1)
        logits = _forward(model, full, len(tokens) + 1)[:-1]
        if not bool(torch.isfinite(logits).all()):
            return None, False
        return logits.argmax(-1).tolist(), True

    @torch.no_grad()
    def margins(self, model, item, tokens):
        """(matches, margins): does greedy decoding still give exactly `tokens`, and how far the
        best token is ahead of the second best at each of them. A trial that diverges where this
        is tiny is a near-tie, not damage (the multiple-choice margin, per generated token)."""
        if not tokens:
            return False, []
        full = torch.cat([item["ids"], torch.tensor([tokens], dtype=item["ids"].dtype,
                                                    device=item["ids"].device)], 1)
        logits = _forward(model, full, len(tokens) + 1)[:-1]
        top2 = logits.topk(2, dim=-1)
        m = (top2.values[:, 0].float() - top2.values[:, 1].float()).tolist()
        # argmax, not topk: the two may order an exact tie differently
        return logits.argmax(-1).tolist() == list(tokens), [round(x, 4) for x in m]

    def golden(self, model, item, max_fix=8):
        tokens, finite = self._generate(model, item["ids"], [])
        # Cached decoding and a full forward pass can disagree on near-ties. The golden sequence
        # is made consistent with the teacher-forced check, so a fault-free run is always masked.
        fixes = 0
        while finite and fixes < max_fix:
            am, finite = self._teacher_forced(model, item["ids"], tokens)
            if not finite:
                break
            p = next((k for k, (a, b) in enumerate(zip(am, tokens)) if a != b), None)
            if p is None:
                break
            fixes += 1
            tokens, finite = self._generate(model, item["ids"], tokens[:p] + [am[p]])
        text = self.tok.decode(tokens, skip_special_tokens=True)
        pred = extract_answer(text)
        # hit the token limit before finishing: the "answer" would be a number cut mid-reasoning
        truncated = len(tokens) >= self.max_new and not self._stop(tokens)
        return {"qid": item["qid"], "tokens": tokens, "pred": pred, "finite": finite,
                "correct": pred == item["answer"], "fixes": fixes, "truncated": truncated,
                "stable": finite and fixes < max_fix}

    def judge(self, model, item, gold):
        tokens = gold["tokens"]
        am, finite = self._teacher_forced(model, item["ids"], tokens)
        if not finite:
            return {"outcome": "visible", "pred": "", "faulty_correct": 0, "diverge_pos": ""}
        p = next((k for k, (a, b) in enumerate(zip(am, tokens)) if a != b), None)
        if p is None:
            return {"outcome": "masked", "pred": gold["pred"],
                    "faulty_correct": int(gold["correct"]), "diverge_pos": ""}
        new, finite = self._generate(model, item["ids"], tokens[:p] + [am[p]])
        if not finite:
            return {"outcome": "visible", "pred": "", "faulty_correct": 0, "diverge_pos": p}
        pred = extract_answer(self.tok.decode(new, skip_special_tokens=True))
        outcome = "benign" if pred == gold["pred"] else "sdc"
        return {"outcome": outcome, "pred": pred, "faulty_correct": int(pred == item["answer"]),
                "diverge_pos": p}


def make_task(name, tok, device, n_questions=None, max_new_tokens=512, eos_ids=()):
    if name == "mmlu":
        return MMLU(tok, device, n_questions)
    if name == "arc":
        return ARC(tok, device, n_questions)
    if name == "tinymmlu":
        return TinyMMLU(tok, device, n_questions)
    if name == "gsm8k":
        return GSM8K(tok, device, n_questions, max_new_tokens, eos_ids)
    raise ValueError(name)
