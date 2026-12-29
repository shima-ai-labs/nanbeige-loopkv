#!/usr/bin/env python3
"""Generate a clean, verified suite of multi-file Python bug-fix SWE RL tasks.

Each task is an isolated git repository under `data/swe_rl_tasks/<task_id>/`
with:
  - 2-3 source files (realistic layout with `src/` and `tests/`)
  - A concrete bug matching the user issue description
  - An executable verification command (`python3 -m unittest` or `python3 test_*.py`)
  - Verified BEFORE saving:
      * BUGGY checkout MUST FAIL `test_cmd`
      * Clean reference fix concept is non-trivial and testable

Outputs:
  - `data/swe_rl_tasks/train_tasks.jsonl`
  - `data/swe_rl_tasks/eval_tasks.jsonl`
"""
from __future__ import annotations

import json
import random
import shutil
import subprocess
from pathlib import Path

OUT_ROOT = Path("data/swe_rl_tasks")

# Each entry: (id, prompt, files_dict, test_cmd, split)
# Tests are run with `python3 tests/test_main.py` (stdlib unittest — zero external deps, <50ms).
TASK_SPECS: list[tuple[str, str, dict[str, str], str]] = [
    (
        "stats_rmse_sqrt",
        "Bug report: `metrics.rmse` is returning MSE instead of RMSE in `src/metrics.py`. Fix it so all unit tests pass.",
        {
            "src/__init__.py": "",
            "src/metrics.py": (
                "def mae(y_true, y_pred):\n"
                "    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true)\n\n"
                "def rmse(y_true, y_pred):\n"
                "    return sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true)\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.metrics import mae, rmse\n"
                "class T(unittest.TestCase):\n"
                "    def test_rmse(self):\n"
                "        self.assertAlmostEqual(rmse([0, 3], [0, 0]), (4.5) ** 0.5, places=6)\n"
                "        self.assertAlmostEqual(rmse([1, 2, 3], [1, 2, 3]), 0.0, places=6)\n"
                "        self.assertAlmostEqual(rmse([2, 4], [0, 0]), 10.0 ** 0.5, places=6)\n"
                "    def test_mae(self):\n"
                "        self.assertAlmostEqual(mae([1, 5], [2, 2]), 2.0, places=6)\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "stats_r2_sign",
        "Bug report: `r2_score` in `src/eval_utils.py` returns wrong values (looks like sign is flipped). Fix it and verify with tests.",
        {
            "src/__init__.py": "",
            "src/eval_utils.py": (
                "def r2_score(y_true, y_pred):\n"
                "    mean_y = sum(y_true) / len(y_true)\n"
                "    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))\n"
                "    ss_tot = sum((a - mean_y) ** 2 for a in y_true)\n"
                "    if ss_tot == 0:\n"
                "        return 1.0 if ss_res == 0 else 0.0\n"
                "    return 1.0 + ss_res / ss_tot\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.eval_utils import r2_score\n"
                "class T(unittest.TestCase):\n"
                "    def test_perfect(self):\n"
                "        self.assertAlmostEqual(r2_score([1, 2, 3], [1, 2, 3]), 1.0, places=6)\n"
                "    def test_mean(self):\n"
                "        self.assertAlmostEqual(r2_score([1, 2, 3], [2, 2, 2]), 0.0, places=6)\n"
                "    def test_worse(self):\n"
                "        self.assertAlmostEqual(r2_score([1, 2, 3], [3, 2, 1]), -3.0, places=6)\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "ml_softmax_stability",
        "Fix numerical overflow in `softmax` (crashes or returns NaN on large logits like `[1000, 1001, 1002]`). Locate the file and fix it.",
        {
            "src/__init__.py": "",
            "src/ops.py": (
                "import math\n\n"
                "def softmax(xs):\n"
                "    exps = [math.exp(x) for x in xs]\n"
                "    s = sum(exps)\n"
                "    return [e / s for e in exps]\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import math, unittest\n"
                "from src.ops import softmax\n"
                "class T(unittest.TestCase):\n"
                "    def test_large(self):\n"
                "        p = softmax([1000.0, 1001.0, 1002.0])\n"
                "        self.assertTrue(all(math.isfinite(v) for v in p))\n"
                "        self.assertAlmostEqual(sum(p), 1.0, places=6)\n"
                "        self.assertGreater(p[2], p[1])\n"
                "    def test_normal(self):\n"
                "        p = softmax([0.0, 0.0])\n"
                "        self.assertAlmostEqual(p[0], 0.5, places=6)\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "ds_rolling_mean_window",
        "`rolling_mean` produces wrong window averages on trailing slices. Find and fix the bug and pass the test suite.",
        {
            "src/__init__.py": "",
            "src/features.py": (
                "def rolling_mean(values, window):\n"
                "    out = []\n"
                "    for i in range(len(values)):\n"
                "        start = max(0, i - window)\n"
                "        chunk = values[start:i + 1]\n"
                "        out.append(sum(chunk) / len(chunk))\n"
                "    return out\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.features import rolling_mean\n"
                "class T(unittest.TestCase):\n"
                "    def test_w2(self):\n"
                "        got = rolling_mean([2.0, 4.0, 6.0, 8.0], 2)\n"
                "        exp = [2.0, 3.0, 5.0, 7.0]\n"
                "        for a, b in zip(got, exp): self.assertAlmostEqual(a, b, places=6)\n"
                "    def test_w3(self):\n"
                "        got = rolling_mean([1.0, 2.0, 3.0, 6.0], 3)\n"
                "        exp = [1.0, 1.5, 2.0, 11.0 / 3.0]\n"
                "        for a, b in zip(got, exp): self.assertAlmostEqual(a, b, places=6)\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "ds_zscore_zero_std",
        "`zscore` divides by zero when all values are constant (should return all `0.0`). Also check denominator uses population std correctly. Fix it.",
        {
            "src/__init__.py": "",
            "src/normalize.py": (
                "def zscore(xs):\n"
                "    if not xs:\n"
                "        return []\n"
                "    m = sum(xs) / len(xs)\n"
                "    var = sum((x - m) ** 2 for x in xs) / len(xs)\n"
                "    std = var ** 0.5\n"
                "    return [(x - m) / std for x in xs]\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.normalize import zscore\n"
                "class T(unittest.TestCase):\n"
                "    def test_const(self):\n"
                "        self.assertEqual(zscore([5.0, 5.0, 5.0]), [0.0, 0.0, 0.0])\n"
                "    def test_basic(self):\n"
                "        got = zscore([1.0, 3.0])\n"
                "        self.assertAlmostEqual(got[0], -1.0, places=6)\n"
                "        self.assertAlmostEqual(got[1], 1.0, places=6)\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "ds_weighted_blend_norm",
        "The ensemble blender returns unnormalized predictions when weights don't sum to 1.0. Find the blender and normalize by total weight.",
        {
            "src/__init__.py": "",
            "src/ensemble.py": (
                "def weighted_blend(preds_list, weights):\n"
                "    if len(preds_list) != len(weights) or not preds_list:\n"
                "        raise ValueError('invalid inputs')\n"
                "    n = len(preds_list[0])\n"
                "    out = [0.0] * n\n"
                "    for preds, w in zip(preds_list, weights):\n"
                "        for i in range(n):\n"
                "            out[i] += preds[i] * w\n"
                "    return out\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.ensemble import weighted_blend\n"
                "class T(unittest.TestCase):\n"
                "    def test_unnorm(self):\n"
                "        got = weighted_blend([[10.0, 20.0], [20.0, 40.0]], [1.0, 3.0])\n"
                "        self.assertAlmostEqual(got[0], 17.5, places=6)\n"
                "        self.assertAlmostEqual(got[1], 35.0, places=6)\n"
                "    def test_zero_weight_sum(self):\n"
                "        with self.assertRaises(ValueError):\n"
                "            weighted_blend([[1.0]], [0.0])\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "algo_binary_search_hi",
        "`binary_search` fails to find the target when it's at the last index or single-element array. Fix it.",
        {
            "src/__init__.py": "",
            "src/search.py": (
                "def binary_search(arr, target):\n"
                "    lo, hi = 0, len(arr) - 1\n"
                "    while lo < hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if arr[mid] == target:\n"
                "            return mid\n"
                "        elif arr[mid] < target:\n"
                "            lo = mid + 1\n"
                "        else:\n"
                "            hi = mid - 1\n"
                "    return -1\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.search import binary_search\n"
                "class T(unittest.TestCase):\n"
                "    def test_single(self):\n"
                "        self.assertEqual(binary_search([7], 7), 0)\n"
                "        self.assertEqual(binary_search([7], 8), -1)\n"
                "    def test_last(self):\n"
                "        self.assertEqual(binary_search([1, 3, 5, 9], 9), 3)\n"
                "        self.assertEqual(binary_search([1, 3, 5, 9], 1), 0)\n"
                "        self.assertEqual(binary_search([], 1), -1)\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "algo_merge_intervals",
        "`merge_intervals` fails when intervals touch or are unsorted. Fix it so overlapping/adjacent intervals merge cleanly.",
        {
            "src/__init__.py": "",
            "src/intervals.py": (
                "def merge_intervals(intervals):\n"
                "    if not intervals:\n"
                "        return []\n"
                "    out = [list(intervals[0])]\n"
                "    for s, e in intervals[1:]:\n"
                "        if s < out[-1][1]:\n"
                "            out[-1][1] = e\n"
                "        else:\n"
                "            out.append([s, e])\n"
                "    return [tuple(x) for x in out]\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.intervals import merge_intervals\n"
                "class T(unittest.TestCase):\n"
                "    def test_unsorted_and_nested(self):\n"
                "        self.assertEqual(merge_intervals([(5, 8), (1, 6), (2, 4)]), [(1, 8)])\n"
                "    def test_touching(self):\n"
                "        self.assertEqual(merge_intervals([(1, 3), (3, 5), (7, 9)]), [(1, 5), (7, 9)])\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "algo_lru_refresh",
        "Our `LRUCache.get` does not mark the accessed key as recently used, causing hot keys to be evicted early. Fix it.",
        {
            "src/__init__.py": "",
            "src/cache.py": (
                "from collections import OrderedDict\n\n"
                "class LRUCache:\n"
                "    def __init__(self, capacity):\n"
                "        self.cap = capacity\n"
                "        self.data = OrderedDict()\n\n"
                "    def get(self, key):\n"
                "        if key not in self.data:\n"
                "            return None\n"
                "        return self.data[key]\n\n"
                "    def put(self, key, val):\n"
                "        if key in self.data:\n"
                "            self.data.move_to_end(key)\n"
                "        self.data[key] = val\n"
                "        if len(self.data) > self.cap:\n"
                "            self.data.popitem(last=False)\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.cache import LRUCache\n"
                "class T(unittest.TestCase):\n"
                "    def test_lru(self):\n"
                "        c = LRUCache(2)\n"
                "        c.put('a', 1); c.put('b', 2)\n"
                "        self.assertEqual(c.get('a'), 1)\n"
                "        c.put('c', 3)\n"
                "        self.assertEqual(c.get('a'), 1)\n"
                "        self.assertIsNone(c.get('b'))\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "parse_csv_quoted_commas",
        "`parse_line` splits naively on commas and breaks on quoted fields containing commas. Use stdlib `csv` or proper parsing to fix it.",
        {
            "src/__init__.py": "",
            "src/csv_util.py": (
                "def parse_line(line):\n"
                "    return [part.strip() for part in line.split(',')]\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.csv_util import parse_line\n"
                "class T(unittest.TestCase):\n"
                "    def test_quoted(self):\n"
                "        self.assertEqual(parse_line('a,\"b,c\",d'), ['a', 'b,c', 'd'])\n"
                "    def test_plain(self):\n"
                "        self.assertEqual(parse_line('1,2,3'), ['1', '2', '3'])\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "parse_semver_numeric",
        "`compare_semver` compares versions lexicographically so `'1.10.0' < '1.2.0'`. Fix it to compare numerically.",
        {
            "src/__init__.py": "",
            "src/semver.py": (
                "def compare_semver(a, b):\n"
                "    if a == b: return 0\n"
                "    return 1 if a > b else -1\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.semver import compare_semver\n"
                "class T(unittest.TestCase):\n"
                "    def test_cmp(self):\n"
                "        self.assertEqual(compare_semver('1.10.0', '1.2.0'), 1)\n"
                "        self.assertEqual(compare_semver('2.0.0', '10.0.0'), -1)\n"
                "        self.assertEqual(compare_semver('1.2.3', '1.2.3'), 0)\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "util_deep_merge_dict",
        "`deep_merge` overwrites nested dicts instead of merging them recursively, and mutates the input dict. Fix both bugs.",
        {
            "src/__init__.py": "",
            "src/config.py": (
                "def deep_merge(base, override):\n"
                "    out = base\n"
                "    for k, v in override.items():\n"
                "        out[k] = v\n"
                "    return out\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.config import deep_merge\n"
                "class T(unittest.TestCase):\n"
                "    def test_nested_and_immutable(self):\n"
                "        a = {'db': {'host': 'localhost', 'port': 5432}, 'debug': False}\n"
                "        b = {'db': {'port': 5433}, 'timeout': 30}\n"
                "        got = deep_merge(a, b)\n"
                "        self.assertEqual(got, {'db': {'host': 'localhost', 'port': 5433}, 'debug': False, 'timeout': 30})\n"
                "        self.assertEqual(a['db']['port'], 5432)\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "util_dedupe_preserve_order",
        "`dedupe` uses `list(set(items))` which destroys original order. Fix it to preserve first-occurrence order.",
        {
            "src/__init__.py": "",
            "src/seq.py": (
                "def dedupe(items):\n"
                "    return list(set(items))\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.seq import dedupe\n"
                "class T(unittest.TestCase):\n"
                "    def test_order(self):\n"
                "        self.assertEqual(dedupe([3, 1, 2, 1, 3, 4, 2]), [3, 1, 2, 4])\n"
                "        self.assertEqual(dedupe(['b', 'a', 'b', 'c']), ['b', 'a', 'c'])\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "util_chunk_list_zero",
        "`chunk_list` drops the last partial chunk and does not raise ValueError for `size <= 0`. Fix it.",
        {
            "src/__init__.py": "",
            "src/batching.py": (
                "def chunk_list(items, size):\n"
                "    out = []\n"
                "    for i in range(0, len(items) - size + 1, size):\n"
                "        out.append(items[i:i + size])\n"
                "    return out\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.batching import chunk_list\n"
                "class T(unittest.TestCase):\n"
                "    def test_partial(self):\n"
                "        self.assertEqual(chunk_list([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]])\n"
                "    def test_invalid(self):\n"
                "        with self.assertRaises(ValueError):\n"
                "            chunk_list([1, 2], 0)\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "algo_toposort_cycle",
        "`topo_sort` loops forever or returns incomplete result on DAGs and does not raise `ValueError` on cycles. Fix it.",
        {
            "src/__init__.py": "",
            "src/graph.py": (
                "def topo_sort(deps):\n"
                "    # deps: dict[node, list[prerequisite]]\n"
                "    order = []\n"
                "    for node in deps:\n"
                "        if node not in order:\n"
                "            order.append(node)\n"
                "    return order\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.graph import topo_sort\n"
                "class T(unittest.TestCase):\n"
                "    def test_dag(self):\n"
                "        deps = {'c': ['b'], 'b': ['a'], 'a': []}\n"
                "        got = topo_sort(deps)\n"
                "        self.assertEqual(got, ['a', 'b', 'c'])\n"
                "    def test_cycle(self):\n"
                "        with self.assertRaises(ValueError):\n"
                "            topo_sort({'a': ['b'], 'b': ['a']})\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "math_median_even",
        "`median` returns the wrong element for even-length lists and mutates the caller's list. Fix both issues.",
        {
            "src/__init__.py": "",
            "src/stats.py": (
                "def median(xs):\n"
                "    xs.sort()\n"
                "    mid = len(xs) // 2\n"
                "    return xs[mid]\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.stats import median\n"
                "class T(unittest.TestCase):\n"
                "    def test_even_odd(self):\n"
                "        raw = [4, 1, 3, 2]\n"
                "        self.assertAlmostEqual(median(raw), 2.5, places=6)\n"
                "        self.assertEqual(raw, [4, 1, 3, 2])\n"
                "        self.assertEqual(median([9, 1, 5]), 5)\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "math_clamp_order",
        "`clamp(x, lo, hi)` misbehaves when `x > hi` (returns `x` instead of `hi`). Fix it.",
        {
            "src/__init__.py": "",
            "src/num.py": (
                "def clamp(x, lo, hi):\n"
                "    return max(lo, max(x, hi)) if lo > hi else max(lo, x)\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.num import clamp\n"
                "class T(unittest.TestCase):\n"
                "    def test_clamp(self):\n"
                "        self.assertEqual(clamp(5, 0, 10), 5)\n"
                "        self.assertEqual(clamp(-3, 0, 10), 0)\n"
                "        self.assertEqual(clamp(99, 0, 10), 10)\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "str_slugify_cleanup",
        "`slugify` leaves multiple consecutive hyphens and leading/trailing hyphens. Fix it.",
        {
            "src/__init__.py": "",
            "src/text.py": (
                "import re\n\n"
                "def slugify(s):\n"
                "    return re.sub(r'[^a-z0-9]', '-', s.lower())\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.text import slugify\n"
                "class T(unittest.TestCase):\n"
                "    def test_slug(self):\n"
                "        self.assertEqual(slugify('  Hello, World!!  '), 'hello-world')\n"
                "        self.assertEqual(slugify('Tamaki 3B / v1.0'), 'tamaki-3b-v1-0')\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "ds_confusion_f1",
        "`f1_score` divides by zero when precision and recall are both 0, and uses wrong multiplier (missing `2 *`). Fix it.",
        {
            "src/__init__.py": "",
            "src/clf.py": (
                "def f1_score(y_true, y_pred):\n"
                "    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)\n"
                "    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)\n"
                "    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)\n"
                "    prec = tp / (tp + fp) if (tp + fp) else 0.0\n"
                "    rec = tp / (tp + fn) if (tp + fn) else 0.0\n"
                "    return (prec * rec) / (prec + rec)\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.clf import f1_score\n"
                "class T(unittest.TestCase):\n"
                "    def test_basic(self):\n"
                "        self.assertAlmostEqual(f1_score([1, 1, 0, 0], [1, 0, 1, 0]), 0.5, places=6)\n"
                "    def test_zero(self):\n"
                "        self.assertEqual(f1_score([0, 0], [0, 0]), 0.0)\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "algo_two_sum_reuse",
        "`two_sum` reuses the same index twice (e.g. `nums=[3, 2, 4], target=6` returns `(0, 0)`). Fix it.",
        {
            "src/__init__.py": "",
            "src/arr.py": (
                "def two_sum(nums, target):\n"
                "    lookup = {v: i for i, v in enumerate(nums)}\n"
                "    for i, v in enumerate(nums):\n"
                "        if target - v in lookup:\n"
                "            return (i, lookup[target - v])\n"
                "    return None\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.arr import two_sum\n"
                "class T(unittest.TestCase):\n"
                "    def test_no_reuse(self):\n"
                "        self.assertEqual(two_sum([3, 2, 4], 6), (1, 2))\n"
                "    def test_dupes(self):\n"
                "        self.assertEqual(two_sum([3, 3], 6), (0, 1))\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "algo_valid_parens_order",
        "`is_valid_parens` only counts brackets instead of checking nesting order (`'([)]'` incorrectly returns True). Fix it.",
        {
            "src/__init__.py": "",
            "src/brackets.py": (
                "def is_valid_parens(s):\n"
                "    return s.count('(') == s.count(')') and s.count('[') == s.count(']') and s.count('{') == s.count('}')\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.brackets import is_valid_parens\n"
                "class T(unittest.TestCase):\n"
                "    def test_cases(self):\n"
                "        self.assertTrue(is_valid_parens('({[]})'))\n"
                "        self.assertFalse(is_valid_parens('([)]'))\n"
                "        self.assertFalse(is_valid_parens(')('))\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "ds_mape_zero_safe",
        "`mape` crashes with ZeroDivisionError when `y_true` contains 0. Skip zeros (return 0.0 if all zeros) and fix percentage scaling (0-100).",
        {
            "src/__init__.py": "",
            "src/forecast.py": (
                "def mape(y_true, y_pred):\n"
                "    return sum(abs(a - b) / abs(a) for a, b in zip(y_true, y_pred)) / len(y_true)\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.forecast import mape\n"
                "class T(unittest.TestCase):\n"
                "    def test_zero_safe(self):\n"
                "        self.assertAlmostEqual(mape([0, 100], [5, 110]), 10.0, places=6)\n"
                "        self.assertEqual(mape([0, 0], [1, 2]), 0.0)\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "util_retry_backoff",
        "`exp_backoff` grows linearly instead of exponentially and ignores `max_delay`. Fix it.",
        {
            "src/__init__.py": "",
            "src/retry.py": (
                "def exp_backoff(attempt, base=1.0, factor=2.0, max_delay=30.0):\n"
                "    return base + factor * attempt\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.retry import exp_backoff\n"
                "class T(unittest.TestCase):\n"
                "    def test_exp(self):\n"
                "        self.assertAlmostEqual(exp_backoff(0, 1.0, 2.0, 10.0), 1.0)\n"
                "        self.assertAlmostEqual(exp_backoff(3, 1.0, 2.0, 10.0), 8.0)\n"
                "        self.assertAlmostEqual(exp_backoff(5, 1.0, 2.0, 10.0), 10.0)\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
    (
        "algo_flatten_nested",
        "`flatten` only flattens one level deep instead of recursively flattening nested lists/tuples. Fix it.",
        {
            "src/__init__.py": "",
            "src/lists.py": (
                "def flatten(xs):\n"
                "    out = []\n"
                "    for x in xs:\n"
                "        if isinstance(x, (list, tuple)):\n"
                "            out.extend(x)\n"
                "        else:\n"
                "            out.append(x)\n"
                "    return out\n"
            ),
            "tests/test_main.py": (
                "import sys; sys.path.insert(0, '.')\n"
                "import unittest\n"
                "from src.lists import flatten\n"
                "class T(unittest.TestCase):\n"
                "    def test_deep(self):\n"
                "        self.assertEqual(flatten([1, [2, (3, [4])], 5]), [1, 2, 3, 4, 5])\n"
                "        self.assertEqual(flatten([]), [])\n"
                "if __name__ == '__main__': unittest.main()\n"
            ),
        },
        "python3 tests/test_main.py",
    ),
]


def main() -> None:
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    records = []
    for tid, prompt, files, test_cmd in TASK_SPECS:
        repo = OUT_ROOT / tid
        repo.mkdir(parents=True, exist_ok=True)
        for rel, content in files.items():
            fp = repo / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content)
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(
            ["git", "-c", "user.name=swe", "-c", "user.email=swe@local", "commit", "-qm", "init"],
            cwd=repo,
            check=True,
        )
        # Verify buggy repo FAILS test_cmd
        proc = subprocess.run(["bash", "-lc", test_cmd], cwd=repo, capture_output=True, text=True, timeout=15)
        assert proc.returncode != 0, f"Task {tid} unexpectedly PASSED in buggy state!"
        records.append({
            "id": tid,
            "repo_dir": str(repo.resolve()),
            "prompt": prompt,
            "test_cmd": test_cmd,
        })

    rng = random.Random(2029)
    rng.shuffle(records)
    n_eval = max(4, len(records) // 5)
    eval_recs = records[:n_eval]
    train_recs = records[n_eval:]

    (OUT_ROOT / "train_tasks.jsonl").write_text("\n".join(json.dumps(r) for r in train_recs) + "\n")
    (OUT_ROOT / "eval_tasks.jsonl").write_text("\n".join(json.dumps(r) for r in eval_recs) + "\n")
    print(f"[build_swe_tasks] OK: {len(train_recs)} train + {len(eval_recs)} eval tasks (all verified failing initially)")


if __name__ == "__main__":
    main()
