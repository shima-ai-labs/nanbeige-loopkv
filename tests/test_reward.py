"""Unit tests for Stage 3B verifiable reward (math, MC, format, length)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import reward
from reward import (
    RewardConfig,
    check_format,
    compute_reward,
    extract_boxed,
    extract_mc_letter,
    length_shaping,
    normalize_math_answer,
    select_final_boxed,
    verify_math,
    verify_mc,
)


def test_boxed_nested_and_multi():
    text = r"step 1 \boxed{3} then \boxed{\frac{1}{2}} done"
    assert extract_boxed(text) == ["3", r"\frac{1}{2}"]
    # Last boxed wins (answer section preferred).
    assert select_final_boxed(text) == r"\frac{1}{2}"
    # Balanced nested braces inside one boxed.
    assert extract_boxed(r"\boxed{\frac{1}{2} + \sqrt{4}}") == [r"\frac{1}{2} + \sqrt{4}"]
    # Malformed / unbalanced braces: no crash, no bogus payload.
    assert extract_boxed(r"\boxed{") == []
    assert extract_boxed(r"\boxed{1") == []
    assert extract_boxed("") == []
    # Multi-boxed separated by think close: answer section wins.
    txt = r"reason \boxed{9}  The answer is \boxed{7}"
    assert select_final_boxed(txt) == "7"


def test_math_normalization_and_verify():
    assert normalize_math_answer(r"\frac{1}{2}") == "((1)/(2))"
    assert verify_math(r"\frac{1}{2}", "0.5")
    assert verify_math("50\\%", "0.5")
    assert verify_math(r"\sqrt{4}", "2")
    assert verify_math("1,000", "1000")
    assert verify_math("2^10", "1024")
    assert verify_math("-3", "-3")
    assert not verify_math(r"\frac{1}{2}", "0.51")
    assert not verify_math(None, "1")
    assert not verify_math("", "")
    # Malicious / unsafe strings must be rejected, never evaluated.
    assert normalize_math_answer("__import__('os').system('id')") is None
    assert normalize_math_answer(r"\frac{1}{2}") is not None
    assert normalize_math_answer("x" * 500) is None
    assert not verify_math("__import__('os').system('true')", "1")


def test_format_checks():
    good = "thinking here\n</think >\nThe answer is \\boxed{42}."
    assert check_format(good)[0] is True
    # The tokenizer emits the close tag without a space too.
    assert check_format("thinking here\n</think >\n\\boxed{42}")[0] is True

    assert check_format("")[0] is False
    assert check_format("   ")[0] is False
    # Truncated (no close tag) -> format invalid.
    assert check_format("still thinking forever")[0] is False
    # Close tag but empty answer -> format invalid.
    assert check_format("x </think > ")[0] is False
    # Empty boxed -> invalid.
    assert check_format("x </think > \\boxed{}")[0] is False
    # Stray opening tag only -> invalid.
    assert check_format("<think >unclosed")[0] is False
    # An opening tag plus a close tag is fine only with exactly one close.
    assert check_format("a </think > \\boxed{1}")[0] is True
    assert check_format("a </think > b </think > \\boxed{1}")[0] is False


def test_mc_letter_extraction():
    assert extract_mc_letter("reason\n</think >\n\\boxed{C}") == "C"
    assert extract_mc_letter("reason\n</think >\nAnswer: b") == "B"
    assert extract_mc_letter("reason</think >Option D") == "D"
    assert extract_mc_letter("reason</think >\nD") == "D"
    assert extract_mc_letter("") is None
    assert extract_mc_letter("reason</think >\nI cannot determine this.") is None
    # Two candidate letters: explicit pattern is used deterministically (last).
    assert extract_mc_letter("A </think > Answer: C") == "C"
    assert verify_mc("x</think >\\boxed{A}", "a")
    assert not verify_mc("x</think >\\boxed{A}", "B")


def test_length_shaping_boundaries():
    cfg = RewardConfig()
    assert length_shaping(0, True, cfg) == 0.0
    assert length_shaping(8000, True, cfg) == 0.0
    assert abs(length_shaping(9000, True, cfg) - (-0.1)) < 1e-9
    assert abs(length_shaping(12000, True, cfg) - (-0.4)) < 1e-9
    # Hits max_new without EOS: extra -0.2 on top of length excess.
    assert abs(length_shaping(12000, False, cfg) - (-0.6)) < 1e-9
    assert abs(length_shaping(8500, False, cfg) - (-0.05)) < 1e-9  # not at cap
    # Truncated at 16K (possible in 3A rollouts) keeps accumulating.
    assert abs(length_shaping(16000, False, cfg) - (-0.8 - 0.2)) < 1e-9


def test_compute_reward_end_to_end():
    good = "think\n</think >\nFinal answer: \\boxed{\\frac{1}{2}}"
    r = compute_reward(good, "0.5", kind="math", token_count=100, hit_eos=True)
    assert r.matched and r.format_valid
    assert abs(r.correct - 1.0) < 1e-9
    assert abs(r.format - 0.1) < 1e-9
    assert abs(r.total - 1.1) < 1e-9

    wrong = "think\n</think >\nFinal answer: \\boxed{2}"
    r = compute_reward(wrong, "0.5", kind="math", token_count=100, hit_eos=True)
    assert not r.matched and r.format_valid
    assert abs(r.correct - 0.0) < 1e-9
    assert abs(r.total - 0.1) < 1e-9

    truncated = "think think think"
    r = compute_reward(truncated, "0.5", kind="math", token_count=12000, hit_eos=False)
    assert not r.matched and not r.format_valid
    assert abs(r.total - (-0.4 - 0.2)) < 1e-9

    mc = "think\n</think >\n\\boxed{B}"
    r = compute_reward(mc, "B", kind="mc", token_count=10, hit_eos=True)
    assert r.matched and abs(r.total - 1.1) < 1e-9

    # Format bonus cannot dominate correctness: correct-but-sloppy > wrong-but-pretty.
    sloppy = "think\n</think >\n42"
    r_sloppy = compute_reward(sloppy, "42", kind="math", token_count=10)
    r_pretty_wrong = compute_reward("think\n</think >\n\\boxed{41}", "42", kind="math", token_count=10)
    assert r_sloppy.total > r_pretty_wrong.total


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok:", name)
    print("all reward tests passed")
