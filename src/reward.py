"""Verifiable-reward helpers for Stage 3B (gated LoRA-GRPO).

Everything here is pure-Python / sympy and works offline, so it can be unit
tested on the local machine before renting an A100.

Reward terms (matching STAGE3_PLAN.md section 4):

* ``+1.0`` exact verifier match (sympy for math, exact letter for MC);
* ``+0.1`` valid thinking-close tag + non-empty ``\\boxed{...}`` format;
* ``0.0`` for wrong answers (no partial credit);
* length shaping: 0 below 8K tokens, ``-0.1`` per 1K tokens above 8K, and an
  extra ``-0.2`` when the rollout hits ``max_new`` without EOS.

Untrusted model text must never reach ``eval``; ``_safe_sympify`` whitelists
the small set of characters and identifiers that can appear in math answers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import sympy


# Closing tags emitted by the model / chat template.  The tokenizer uses
# ``</think >`` sometimes with a space before the bracket, so accept both.
_THINK_CLOSE_RE = re.compile(r"</\s*think\s*>")
_MC_LETTERS = "ABCDEFGHIJ"
_MC_EXPLICIT_RE = re.compile(
    r"(?:final\s+)?answer\s*(?:is|:|=|-)?\s*\(?([A-J])\)?(?![A-Za-z])",
    re.IGNORECASE,
)
_MC_CHOICE_RE = re.compile(r"(?:option|choice)\s*([A-J])(?![A-Za-z])", re.IGNORECASE)


@dataclass
class RewardConfig:
    correct_reward: float = 1.0
    format_reward: float = 0.1
    length_free_tokens: int = 8000
    length_penalty_per_1k: float = 0.1
    max_new_tokens: int = 12000
    no_eos_penalty: float = 0.2


@dataclass
class RewardBreakdown:
    total: float
    correct: float
    format: float
    length: float
    matched: bool
    format_valid: bool
    boxed: Optional[str]


def _strip_think_prefix(text: str) -> str:
    """Return the answer section: text after the last closing think tag."""
    matches = list(_THINK_CLOSE_RE.finditer(text))
    if not matches:
        return text
    return text[matches[-1].end():]


def has_valid_think_close(text: str) -> bool:
    """True when there is exactly one thinking-close tag with content before it."""
    matches = list(_THINK_CLOSE_RE.finditer(text))
    if len(matches) != 1:
        return False
    return matches[0].start() > 0


def extract_boxed(text: str) -> List[str]:
    """Extract all ``\\boxed{...}`` payloads, supporting nested braces.

    Returns payloads in order of appearance.  Unbalanced / malformed braces are
    skipped rather than raising.
    """
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        idx = text.find("\\boxed", i)
        if idx < 0:
            break
        j = idx + len("\\boxed")
        while j < n and text[j] in " \t":
            j += 1
        if j >= n or text[j] != "{":
            i = j
            continue
        depth = 0
        k = j
        while k < n:
            ch = text[k]
            if ch == "\\" and k + 1 < n and text[k + 1] in "{}":
                k += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    out.append(text[j + 1:k])
                    break
            k += 1
        else:
            # Unbalanced opening brace: stop (don't guess a payload).
            break
        i = k + 1
    return out


def select_final_boxed(text: str) -> Optional[str]:
    """Pick the final boxed answer.

    Prefer the last boxed expression after the thinking-close tag (the answer
    section); fall back to the last boxed expression in the whole text.
    """
    answer_part = _strip_think_prefix(text)
    boxes = extract_boxed(answer_part)
    if not boxes:
        boxes = extract_boxed(text)
    if not boxes:
        return None
    payload = boxes[-1].strip()
    return payload if payload else None


def select_answer_candidate(text: str) -> Optional[str]:
    """Answer used for math verification: last boxed, else last answer line.

    Falls back to the last non-empty line of the answer section so a correct
    unboxed answer still earns the correctness reward (it just misses the
    ``+0.1`` format bonus).
    """
    boxed = select_final_boxed(text)
    if boxed:
        return boxed
    answer_part = _strip_think_prefix(text)
    lines = [ln.strip() for ln in answer_part.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    cand = lines[-1].strip(" .:;")
    return cand[:200] if cand else None


def check_format(text: str) -> Tuple[bool, Optional[str]]:
    """Check ``<think content>close-tag + \\boxed{non-empty}`` format."""
    if not text or not text.strip():
        return False, None
    if not has_valid_think_close(text):
        return False, select_final_boxed(text)
    boxed = select_final_boxed(text)
    if not boxed:
        return False, None
    return True, boxed


# ---------------------------------------------------------------------------
# Math answer normalization / verification
# ---------------------------------------------------------------------------

_SAFE_IDENTIFIERS = {
    "pi", "oo", "sqrt", "sin", "cos", "tan", "cot", "sec", "csc",
    "log", "ln", "exp", "abs", "factorial", "Rational", "Integer",
    "e", "i",
}
_SAFE_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_ALLOWED_CHARS_RE = re.compile(r"^[0-9A-Za-z_+\-*/().^ ,]*$")


def _unwrap_latex_commands(s: str) -> str:
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\pi", " pi ").replace("\\infty", " oo ")
    for cmd in ("\\,", "\\;", "\\!", "\\quad", "\\qquad", "\\ "):
        s = s.replace(cmd, " ")
    # \text{...} / \mathrm{...} -> inner content
    s = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\s*\{([^{}]*)\}", r"\1", s)
    return s


def _replace_fracs(s: str) -> str:
    """Replace \\frac{A}{B} innermost-first with ((A)/(B))."""
    pattern = re.compile(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
    for _ in range(16):
        new = pattern.sub(r"((\1)/(\2))", s)
        if new == s:
            break
        s = new
    return s


def _replace_sqrts(s: str) -> str:
    s = re.sub(r"\\sqrt\s*\[([^\]]*)\]\s*\{([^{}]*)\}", r"((\2)**(1/(\1)))", s)
    pattern = re.compile(r"\\sqrt\s*\{([^{}]*)\}")
    for _ in range(16):
        new = pattern.sub(r"sqrt(\1)", s)
        if new == s:
            break
        s = new
    return s


def normalize_math_answer(ans: Optional[str]) -> Optional[str]:
    """Convert a LaTeX-ish answer into a safe sympy-parseable expression.

    Returns ``None`` when the answer is empty or contains unsupported tokens.
    """
    if ans is None:
        return None
    s = str(ans).strip()
    if not s:
        return None
    # Drop outer $...$ / \(...\) wrappers.
    s = s.strip("$")
    s = re.sub(r"^\\\((.*)\\\)$", r"\1", s, flags=re.S)
    s = s.replace("$", "")
    s = _unwrap_latex_commands(s)
    s = _replace_fracs(s)
    s = _replace_sqrts(s)
    s = s.replace("\\%", "%").replace("%", "/100")
    s = s.replace("{", "(").replace("}", ")")
    s = s.replace("^", "**")
    # Thousands separators inside numbers.
    s = re.sub(r"(?<=\d),(?=\d{3}(\D|$))", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return None
    if len(s) > 400:
        return None
    if not _ALLOWED_CHARS_RE.match(s):
        return None
    for ident in _SAFE_IDENT_RE.findall(s):
        if ident not in _SAFE_IDENTIFIERS and not (
            len(ident) == 1 and ident.isalpha()
        ):
            return None
    return s


def _safe_sympify(expr: str):
    locals_map = {
        "pi": sympy.pi,
        "oo": sympy.oo,
        "e": sympy.E,
        "i": sympy.I,
        "sqrt": sympy.sqrt,
        "sin": sympy.sin,
        "cos": sympy.cos,
        "tan": sympy.tan,
        "cot": sympy.cot,
        "sec": sympy.sec,
        "csc": sympy.csc,
        "log": sympy.log,
        "ln": sympy.log,
        "exp": sympy.exp,
        "abs": sympy.Abs,
        "factorial": sympy.factorial,
        "Rational": sympy.Rational,
        "Integer": sympy.Integer,
    }
    # Single-letter variables are allowed as free symbols by normalize_math_answer.
    syms = {
        c: sympy.Symbol(c)
        for c in _SAFE_IDENT_RE.findall(expr)
        if len(c) == 1 and c.isalpha() and c not in locals_map
    }
    locals_map.update(syms)
    return sympy.sympify(expr, locals=locals_map, evaluate=True)


def verify_math(predicted: Optional[str], gold: Optional[str]) -> bool:
    """Exact symbolic / string match between predicted and gold math answers."""
    p = normalize_math_answer(predicted)
    g = normalize_math_answer(gold)
    if p is None or g is None:
        return False
    if p == g:
        return True
    try:
        pe = _safe_sympify(p)
        ge = _safe_sympify(g)
    except Exception:
        return False
    try:
        if pe == ge:
            return True
        diff = sympy.simplify(pe - ge)
        return bool(diff == 0)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Multiple-choice letter verification
# ---------------------------------------------------------------------------


def extract_mc_letter(text: str) -> Optional[str]:
    """Extract a single choice letter (A-J) from a model response.

    Order of preference: last boxed answer, explicit "Answer: X" / "Option X"
    in the answer section, then a standalone letter on the last non-empty line.
    Returns None for empty, malformed, or multi-letter ambiguity.
    """
    if not text or not text.strip():
        return None
    answer_part = _strip_think_prefix(text)
    boxed = extract_boxed(answer_part) or extract_boxed(text)
    if boxed:
        cand = boxed[-1].strip().strip("()").strip()
        m = re.fullmatch(r"([A-J])", cand, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()
    for regex in (_MC_EXPLICIT_RE, _MC_CHOICE_RE):
        matches = list(regex.finditer(answer_part))
        if matches:
            return matches[-1].group(1).upper()
    lines = [ln.strip() for ln in answer_part.strip().splitlines() if ln.strip()]
    if lines:
        last = lines[-1].strip(" .:;()")
        m = re.fullmatch(r"(?:answer\s*(?:is|:)?\s*)?([A-J])", last, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()
    return None


def verify_mc(predicted_text: str, gold_letter: str) -> bool:
    pred = extract_mc_letter(predicted_text)
    gold = str(gold_letter).strip().strip("()").upper()
    return pred is not None and pred == gold


# ---------------------------------------------------------------------------
# Length shaping and combined reward
# ---------------------------------------------------------------------------


def length_shaping(
    token_count: int,
    hit_eos: bool,
    cfg: Optional[RewardConfig] = None,
) -> float:
    """Length penalty: 0 below 8K, -0.1 per 1K above 8K, -0.2 if max_new w/o EOS."""
    cfg = cfg or RewardConfig()
    penalty = 0.0
    if token_count > cfg.length_free_tokens:
        excess_k = (token_count - cfg.length_free_tokens) / 1000.0
        penalty -= cfg.length_penalty_per_1k * excess_k
    if not hit_eos and token_count >= cfg.max_new_tokens:
        penalty -= cfg.no_eos_penalty
    return penalty


def compute_reward(
    response_text: str,
    gold: str,
    kind: str = "math",
    token_count: Optional[int] = None,
    hit_eos: bool = True,
    cfg: Optional[RewardConfig] = None,
) -> RewardBreakdown:
    """Compute the full Stage 3B reward for one rollout.

    ``kind`` is ``"math"``, ``"mc"``, or ``"format_only"`` (no verifier).  If
    ``token_count`` is None it falls back to whitespace word count (for smoke
    tests only; real rollouts pass tokenizer token counts).
    """
    cfg = cfg or RewardConfig()
    if kind not in ("math", "mc", "format_only"):
        raise ValueError(f"unknown reward kind: {kind!r}")
    if token_count is None:
        token_count = len(response_text.split()) if response_text else 0

    fmt_ok, boxed = check_format(response_text)
    if kind == "math":
        candidate = select_answer_candidate(response_text)
        matched = verify_math(candidate, gold)
    elif kind == "mc":
        matched = verify_mc(response_text, gold)
    else:
        matched = fmt_ok

    correct_term = cfg.correct_reward if matched else 0.0
    format_term = cfg.format_reward if fmt_ok else 0.0
    length_term = length_shaping(token_count, hit_eos, cfg)
    total = correct_term + format_term + length_term
    return RewardBreakdown(
        total=total,
        correct=correct_term,
        format=format_term,
        length=length_term,
        matched=matched,
        format_valid=fmt_ok,
        boxed=boxed,
    )
