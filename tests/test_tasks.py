from collections import Counter

from scalebit.tasks import arc_rows, extract_answer, mc_block, mc_prompt, mmlu_sample


def test_mmlu_sample_is_balanced_and_fixed():
    subjects = [f"s{i % 57:02d}" for i in range(14042)]
    a = mmlu_sample(subjects, 500)
    assert len(a) == len(set(a)) == 500
    c = Counter(subjects[i] for i in a)
    assert len(c) == 57 and max(c.values()) - min(c.values()) <= 1
    assert a == mmlu_sample(subjects, 500)                   # same seed, same questions
    assert len({subjects[i] for i in a[:57]}) == 57          # first block covers every subject


def test_mc_prompt_format():
    p = mc_prompt("high school physics", [("Q1?", ["a", "b", "c", "d"], 2)], " Q2? ",
                  ["w", "x", "y", "z"])
    assert p == ("The following are multiple choice questions (with answers) about high school "
                 "physics.\n\nQ1?\nA. a\nB. b\nC. c\nD. d\nAnswer: C\n\n"
                 "Q2?\nA. w\nB. x\nC. y\nD. z\nAnswer:")
    assert mc_block("Q", ["1", "2", "3", "4"]).endswith("D. 4\nAnswer:")


def test_arc_rows_maps_labels_and_skips_other_sizes():
    rows = [{"question": "q1", "answerKey": "3",
             "choices": {"label": ["1", "2", "3", "4"], "text": ["a", "b", "c", "d"]}},
            {"question": "q2", "answerKey": "B",
             "choices": {"label": ["A", "B", "C"], "text": ["a", "b", "c"]}},
            {"question": "q3", "answerKey": "D",
             "choices": {"label": ["A", "B", "C", "D"], "text": ["a", "b", "c", "d"]}}]
    for r, i in zip(rows, ("x1", "x2", "x3")):
        r["id"] = i
    assert arc_rows(rows) == [("q1", ["a", "b", "c", "d"], 2, "x1"),
                              ("q3", ["a", "b", "c", "d"], 3, "x3")]


def test_extract_answer_survives_a_number_too_large_for_a_float():
    assert extract_answer("#### " + "9" * 400 + "\n") == "inf"
    assert extract_answer("#### -" + "9" * 400 + "\n") == "-inf"
    assert extract_answer("so the answer is " + "1" * 500) == "inf"


def test_extract_answer_normal_numbers():
    for text, want in (("#### 1,920\n", "1920"), ("#### 106.12\n", "106.12"), ("#### 5.00\n", "5"),
                       ("it is -3.0", "-3"), ("no number", "")):
        assert extract_answer(text) == want
