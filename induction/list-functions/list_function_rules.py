"""Python versions of the 250 List Functions rules (Rule, 2020), written from the
rule text in BIG-bench (bigbench/benchmark_tasks/list_functions/cNNN/task.json).

RULES[n] is a list of candidate functions for task cNNN (Qiu et al. idx n - 1).
Where the wording is ambiguous (e.g. whether "index" counts from 0 or 1), several
readings are listed; validate_rules.py keeps the first one that reproduces every
known example of the task (32 from BIG-bench + 16 from Qiu et al.).

Positions in the rule text ("element 1", "element N") count from 1.
"""
from collections import Counter
from functools import reduce


# ---------------------------------------------------------------- helpers
def at(x, n):
    """element n (1-based), or None if the list is too short"""
    return x[n - 1] if 1 <= n <= len(x) else None


def keep(x, n):
    v = at(x, n)
    return [] if v is None else [v]


def swap(x, i, j):
    y = list(x)
    if max(i, j) <= len(y):
        y[i - 1], y[j - 1] = y[j - 1], y[i - 1]
    return y


def replace(x, n, v):
    y = list(x)
    if n <= len(y):
        y[n - 1] = v
    return y


def insert(x, n, v):
    return x[: n - 1] + [v] + x[n - 1:]


def remove(x, n):
    return x[: n - 1] + x[n:] if n <= len(x) else list(x)


def unique(x):
    seen, out = set(), []
    for v in x:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def zigzag(vals):
    """take the first, append the second, prepend the third, append the fourth, ..."""
    out = []
    for i, v in enumerate(vals):
        if i == 0 or i % 2 == 1:
            out.append(v)
        else:
            out.insert(0, v)
    return out


def zigzag_alt(vals):
    """take the first, append the second, prepend the third, ... (prepend on even i>0)"""
    out = []
    for i, v in enumerate(vals):
        if i % 2 == 0 and i > 0:
            out.insert(0, v)
        else:
            out.append(v)
    return out


def fill_from_ends(vals):
    """place vals[0] at the right end, vals[1] at the left end, vals[2] next on the right, ...
    (equivalent to the zigzag in the rule text, built from the outside in)"""
    out = [None] * len(vals)
    lo, hi = 0, len(vals) - 1
    for i, v in enumerate(vals):
        if i % 2 == 0:
            out[hi] = v
            hi -= 1
        else:
            out[lo] = v
            lo += 1
    return out


def last_then_back(x):
    """indices n-1, n-3, ... down to the start, then the remaining indices in ascending order"""
    first = list(range(len(x) - 1, -1, -2))
    rest = [i for i in range(len(x)) if i not in set(first)]
    return [x[i] for i in first + rest]


def split0(x):
    parts, cur = [], []
    for v in x:
        if v == 0:
            parts.append(cur)
            cur = []
        else:
            cur.append(v)
    parts.append(cur)
    return parts


def count_between(a, b, step=1):
    if a <= b:
        return list(range(a, b + 1, step))
    return list(range(a, b - 1, -step))


def prod(x):
    return reduce(lambda a, b: a * b, x, 1)


def tens(v):
    return (v // 10) % 10


def ones(v):
    return v % 10


# ---------------------------------------------------------------- rules
R = {}


def rule(*nums):
    def deco(f):
        for n in nums:
            R.setdefault(n, []).append(f)
        return f
    return deco


rule(1, 2, 81, 82)(lambda x: keep(x, 3))
rule(3, 4, 83, 84)(lambda x: keep(x, 7))
rule(5, 85)(lambda x: keep(x, x[0] + 1))
rule(6, 7)(lambda x: x[:2])
rule(8, 9)(lambda x: x[:6])
rule(10, 130)(lambda x: x[1: x[0] + 1])
rule(11, 12)(lambda x: x[1:4])
rule(13, 14)(lambda x: x[2:7])
rule(15, 129)(lambda x: x[x[0] + 1: x[1] + 2])
rule(16, 17)(lambda x: replace(x, 2, 8))
rule(18, 19)(lambda x: replace(x, 6, 3))
rule(20)(lambda x: [x[-1]] + x[1:] if x else [])
rule(21)(lambda x: insert(x, 2, 8))
rule(22)(lambda x: insert(x, 2, 5))
# rule text says '8 if length > 5 else 5'; examples show 5 if length >= 5 else 8
rule(23)(lambda x: insert(x, 2, 5 if len(x) >= 5 else 8))
# rule text says '8 if element 1 > 5 else 5'; examples show 5 if element 1 >= 5 else 8
rule(24)(lambda x: insert(x, 2, 5 if x[0] >= 5 else 8))
rule(25)(lambda x: remove(x, 2))
rule(26, 132)(lambda x: remove(x, 3))
rule(27)(lambda x: remove(x, 2) if x[0] == x[1] else remove(x, 3))
rule(28)(lambda x: remove(x, 2) if x[0] > x[1] else remove(x, 3))
rule(29)(lambda x: x[2:])
rule(30)(lambda x: x[:-2])
rule(31)(lambda x: x[2:] if x[0] == x[1] else (x[:-2] if x[-1] == x[-2] else list(x)))
rule(32)(lambda x: x[2:] if x[0] > x[-1] else x[:-2])
rule(33, 86)(lambda x: swap(x, 1, 4))
rule(34, 87)(lambda x: swap(x, 2, 3))
rule(35, 88)(lambda x: swap(x, 1, 4) if x[1] == x[2] else swap(x, 2, 3))
rule(36, 89)(lambda x: swap(x, 2, 3) if x[1] > x[2] else swap(x, 1, 4))
rule(37)(lambda x: x + [3])
rule(38)(lambda x: x + [9])
rule(39)(lambda x: x + [3] if len(x) == 3 else (x + [9] if len(x) == 9 else list(x)))
rule(40)(lambda x: x + [3] if 3 in x else (x + [9] if 9 in x else list(x)))
rule(41)(lambda x: [9])
rule(42)(lambda x: [5, 2])
rule(43)(lambda x: [8, 2, 7, 0, 3])
rule(44)(lambda x: [1, 9, 4, 3, 2, 5, 8, 0, 4, 9])
rule(45, 102)(lambda x: list(x))
rule(46)(lambda x: [7] + x)
rule(47)(lambda x: [9, 6, 3, 8, 5] + x)
rule(48, 120)(lambda x: x[:1])
rule(49, 126)(lambda x: x[1:])
rule(50)(lambda x: x[:1] + x)
rule(51)(lambda x: [x[0]] * 5 + x)
rule(52, 93)(lambda x: [x[0]] * 10)
# a one-element list gets element 1 added as element 2
rule(53)(lambda x: [x[0], x[0]] + x[2:] if x else [])
rule(54)(lambda x: [x[2], x[2]] + x[2:])
rule(54)(lambda x: [x[2]] + x[2:])
# elements 3-4 move in front of elements 1-2 (missing positions are skipped)
rule(55, 94)(lambda x: x[2:4] + x[0:2] + x[4:])
rule(56)(lambda x: remove(x, 5))
rule(57)(lambda x: insert(x, 7, 4))
rule(58)(lambda x: x[7:])
rule(59)(lambda x: swap(x, 4, 8))
rule(60)(lambda x: [x[2], x[1], x[0], 4, x[4], x[6]])
rule(61, 121)(lambda x: x[-1:])
rule(62, 127)(lambda x: x[:-1])
rule(63)(lambda x: x[x[0] + 1:])
rule(64, 95)(lambda x: x[1:-1])
rule(65)(lambda x: [9] + x + [7])
rule(66)(lambda x: x[1:] + x[:1])
rule(67)(lambda x: swap(x, 1, len(x)) if x else [])
rule(68)(lambda x: x + [7, 3, 8, 4, 3])
rule(69)(lambda x: [9, 3, 4, 0] + x + [7, 2, 9, 1])
rule(70)(lambda x: x + x)
rule(71)(lambda x: [v + 2 for v in x])
rule(72)(lambda x: [v for v in x for _ in range(2)])
rule(73, 98)(lambda x: [v + i for i, v in enumerate(x, 1)])
rule(73, 98)(lambda x: [v + i for i, v in enumerate(x)])
rule(74)(lambda x: [v for v in x if v >= 8])
rule(75)(lambda x: x[0::2])
rule(75)(lambda x: x[1::2])
rule(76)(lambda x: [max(x), x[-1], len(x), x[0], min(x)])
rule(77, 103)(lambda x: [len(x)])
rule(78, 104)(lambda x: [max(x)] if x else [])
rule(79, 108)(lambda x: [sum(x)])
rule(80, 100)(lambda x: x[::-1])
rule(90)(lambda x: [18, 42, 77, 20, 36])
rule(91)(lambda x: [81, 99, 41, 23, 22, 75, 68, 30, 24, 69])
rule(92)(lambda x: [92, 63, 34, 18, 55] + x)
rule(96)(lambda x: [98] + x + [37])
rule(97)(lambda x: [11, 21, 43, 19] + x + [7, 89, 0, 57])
rule(99)(lambda x: [v for v in x if v >= 50])
rule(101)(lambda x: [11, 19, 24, 33, 42, 5, 82, 0, 64, 9])
rule(105)(lambda x: x[:-1] + x[1:])
rule(106)(lambda x: sorted(x))
rule(107)(lambda x: unique(x))
rule(109)(lambda x: [prod(x)])
rule(110)(lambda x: sorted(x)[-3:])
rule(111)(lambda x: [max(x)] * min(x))
rule(112)(lambda x: list(range(1, x[-1] + 1)))
# rule text says 'greater'; examples show ones digit LESS than element 1
rule(113)(lambda x: [v for v in x if ones(v) < x[0]])
rule(114)(lambda x: x[-1:] + x)
rule(115)(lambda x: [sum(unique(x))] + unique(x) + [sum(unique(x))])
rule(116)(lambda x: x + x[::-1])
rule(116)(lambda x: x + x[-2::-1])
rule(116)(lambda x: x[::-1][:-1] + x)
rule(116)(lambda x: x[::-1] + x[1:])
rule(117)(lambda x: x[3:] + x[:3] if len(x) >= 3 else list(x))
rule(117)(lambda x: (x[3 % len(x):] + x[:3 % len(x)]) if x else [])
rule(118)(lambda x: (x[x[-1] % len(x):] + x[:x[-1] % len(x)]) if x else [])
rule(119)(lambda x: ([] if x and x[0] == 8 else [8]) + x + ([] if x and x[-1] == 8 else [8]))
rule(122)(lambda x: x[-2:-1])
rule(123)(lambda x: keep(x, x[-1]))
rule(124)(lambda x: keep(x, at(x, x[0])) if at(x, x[0]) is not None else [])
rule(125)(lambda x: [v for v in x if tens(v) == tens(x[0])])
rule(128)(lambda x: sorted(v for i, v in enumerate(x) if i not in (0, 1, 4)))
rule(131)(lambda x: [v for v in x if tens(v) % 2 == 0])
rule(133)(lambda x: x[:1] + x[5:])
rule(134)(lambda x: x[: x[0] - 1] + x[x[1]:])
rule(135)(lambda x: remove(x, x.index(7) + 1) if 7 in x else list(x))
rule(136)(lambda x: remove(x, x.index(max(x)) + 1))
rule(137)(lambda x: [v for v in x if v != 3])
rule(138)(lambda x: [v for v in x if v != x[0]])
rule(139)(lambda x: [v for v in x if v != min(x) and v != max(x)])
rule(140)(lambda x: replace(x, 2, 9))
rule(141)(lambda x: replace(x, x[0] + 2, x[1])[2:])
# one-digit numbers count as two digits (5 -> 0, 5)
rule(142)(lambda x: [int(d) for v in x for d in str(v).zfill(2)])
rule(143)(lambda x: [min(x) if v == max(x) else v for v in x])
rule(144)(lambda x: [max(x) - min(x) if v in (max(x), min(x)) else v for v in x])
rule(145)(lambda x: [x[0]] * len(x) if x else [])
rule(146)(lambda x: [abs(a - b) for a, b in zip(x, x[1:])])
rule(147)(lambda x: [y for i, v in enumerate(x, 1) for y in (v, i)])
rule(147)(lambda x: [y for i, v in enumerate(x) for y in (v, i)])
rule(148)(lambda x: [k for v in x for k in range(1, v + 1)])
rule(149)(lambda x: [v * x[0] for v in x[1:]])
# elements below element 1 are kept as they are
rule(150)(lambda x: [k for v in x for k in (range(x[0], v + 1) if v >= x[0] else [v])])
rule(150)(lambda x: [k for v in x for k in count_between(x[0], v)])
rule(151)(lambda x: [v for v in x for _ in range(v)])
# one-digit numbers count as two digits (5 -> 0 * 5 = 0)
rule(152)(lambda x: [prod(int(d) for d in str(v).zfill(2)) for v in x])
rule(153)(lambda x: [y for v in unique(x) for y in (v, x.count(v))])
rule(154)(lambda x: [3 * v if v % 2 == 0 else v for v in x])
rule(155)(lambda x: [v * i for i, v in enumerate(x, 1)])
rule(155)(lambda x: [v * i for i, v in enumerate(x)])
rule(156)(lambda x: [v + i for i, v in enumerate(x[::-1], 1)])
rule(156)(lambda x: [v + i for i, v in enumerate(x[::-1])])
rule(157)(lambda x: [y for v in x for y in (v, v % 2)])
rule(158)(lambda x: [1 if v == i else 0 for i, v in enumerate(x, 1)])
rule(158)(lambda x: [1 if v == i else 0 for i, v in enumerate(x)])
rule(159)(lambda x: [x.count(n) for n in range(1, max(x) + 1)])
rule(159)(lambda x: [x.count(n) for n in range(0, max(x) + 1)])
rule(160)(lambda x: [99 - v for v in x])
rule(161)(lambda x: [v + len(x) - i for i, v in enumerate(x, 1)])
rule(161)(lambda x: [v + len(x) - i for i, v in enumerate(x)])
rule(162)(lambda x: [3 * v + 7 for v in x])
rule(163)(lambda x: [2 * v - 10 for v in x])
rule(164)(lambda x: [v // 4 + 5 for v in x])
rule(164)(lambda x: [round(v / 4 + 5) for v in x])
rule(165)(lambda x: [v for v in x[::-1] if v % 2 == 0])
rule(166)(lambda x: sorted(unique(x), key=lambda v: sum(int(d) for d in str(v))))
rule(166)(lambda x: sorted(sorted(set(x)), key=lambda v: sum(int(d) for d in str(v))))
rule(167)(lambda x: [v for v in x if v % 3 == 0])
rule(168)(lambda x: [k for k in range(1, 11) if k != len(x)])
rule(169)(lambda x: [sorted(x)[-2]] if len(x) >= 2 else [])
rule(169)(lambda x: [sorted(set(x))[-2]] if len(set(x)) >= 2 else [])
rule(170)(lambda x: [x[0], x[-1]] if x else [])
rule(171)(lambda x: [sum(x[: i + 1]) for i in range(len(x))])
rule(172)(lambda x: [prod(x[: i + 1]) for i in range(len(x))])
rule(173)(lambda x: [max(x[: i + 1]) for i in range(len(x))])
rule(174)(lambda x: x[: len(set(x))])
rule(175)(lambda x: [v for i, v in enumerate(x) if all(v > u for u in x[:i])])
rule(176)(lambda x: [a + b for a, b in zip(x, x[1:])])
rule(177)(lambda x: [y for a, b in zip(x, x[::-1]) for y in (a, b)])
rule(178)(lambda x: [a for a, b in zip(x, x[1:]) if b % 2 == 0])
rule(179)(lambda x: fill_from_ends(sorted(x)))
rule(179)(lambda x: zigzag_alt(sorted(x, reverse=True)))
rule(180)(lambda x: fill_from_ends(sorted(x, reverse=True)))
rule(180)(lambda x: zigzag_alt(sorted(x)))


@rule(181)
def _r181(x):
    pos = [i for i in range(len(x)) if (i + 1) % 2 == 0]
    y = list(x)
    for p, v in zip(pos, [x[i] for i in pos][::-1]):
        y[p] = v
    return y


@rule(181)
def _r181b(x):
    pos = [i for i in range(len(x)) if i % 2 == 0]
    y = list(x)
    for p, v in zip(pos, [x[i] for i in pos][::-1]):
        y[p] = v
    return y


rule(182)(lambda x: x[2::3])
rule(182)(lambda x: x[0::3])
rule(183)(lambda x: [i - 1 for i in range(2, len(x) + 1) if x[i - 1] == x[0]])
rule(184)(lambda x: [v for i, v in enumerate(x, 1) if i % 2 == 0 and v % 2 == 1])
rule(184)(lambda x: [v for i, v in enumerate(x) if i % 2 == 0 and v % 2 == 1])
rule(185)(lambda x: [x[0], sum(x[1:-1]), x[-1]] if len(x) >= 2 else list(x))
rule(186)(lambda x: [v for v in x if v > x[0]])
rule(187)(lambda x: x + [0] + x)
rule(188)(lambda x: [1 if v % 3 == 0 else 0 for v in x])
rule(189)(lambda x: list(range(min(x), max(x) + 1)))
# empty when the first element is larger than the last
rule(190)(lambda x: list(range(x[0], x[-1] + 1, 2)))
rule(191)(lambda x: [v for v in x for _ in range(tens(v))])
rule(192)(lambda x: [tens(v) for v in x])
rule(193)(lambda x: sorted(x)[1:-1])
rule(194)(lambda x: [len(x)] + x[::-1] + [len(x)])
rule(195)(lambda x: [x[0], 23, 68, 42, 99, 71, x[-1]])
rule(196)(lambda x: [17, 38, 82] + x + [1, 55, 27])
rule(197)(lambda x: [x.count(v) for v in x])
rule(198)(lambda x: sorted(set(x), reverse=True))
rule(199)(lambda x: [y for i, v in enumerate(sorted(x), 1) for y in (i, v)])
rule(200)(lambda x: [tens(v) for v in sorted(x)])
rule(201)(lambda x: [v for v in x if v > x[0]] + [v for v in x if v < x[0]])
rule(202)(lambda x: [i for i, v in enumerate(x, 1) if v % 2 == 0])
rule(202)(lambda x: [i for i, v in enumerate(x) if v % 2 == 0])
rule(203)(lambda x: [min(x) * k for k in range(1, len(x) + 1)])
rule(204)(lambda x: [a for a, b in zip(x, x[1:]) if b == 0])
rule(205)(lambda x: [prod(v for v in x if v % 4 == 0)])
rule(206)(lambda x: [v for v in x if min(x[0], x[1]) < v < max(x[0], x[1])])
rule(206)(lambda x: [v for v in x[2:] if min(x[0], x[1]) < v < max(x[0], x[1])])
rule(207)(lambda x: [a + b for a, b in zip(x, x[::-1])])
rule(208)(lambda x: x[len(x) - x[-1]:] if x[-1] > 0 else [])
rule(209)(lambda x: sorted(x)[:2] + [min(x) + max(x)] + sorted(x)[2:])
rule(209)(lambda x: sorted(x)[:3] + [min(x) + max(x)] + sorted(x)[3:])
rule(210)(lambda x: unique(x)[: x[0] - 1] + [x[-1]] + unique(x)[x[0] - 1:])
rule(210)(lambda x: unique(x)[: x[0]] + [x[-1]] + unique(x)[x[0]:])
# examples: elements 4 and 5 are inserted at index len-3 of the reversed list
rule(211)(lambda x: x[::-1][: len(x) - 3] + [x[3], x[4]] + x[::-1][len(x) - 3:])
rule(212)(lambda x: x[:2] + [3, 3, 3] + x[2:])
rule(212)(lambda x: x[:3] + [3, 3, 3] + x[3:])
rule(213)(lambda x: sorted(x)[:3])
rule(214)(lambda x: [v for i, v in enumerate(x) if i not in (0, x[0])])
rule(215)(lambda x: replace(x, x[0] + 1, len(x))[1:])
rule(216)(lambda x: sorted(x, key=tens))
rule(217)(lambda x: sorted(x, key=ones))
rule(218)(lambda x: [v for v in x[1:] if v == x[0]])
rule(219)(lambda x: x[::-1][::2][::-1])
rule(219)(lambda x: x[::-1][::2])
rule(220)(lambda x: [v * (2 if len(x) % 2 == 0 else 3) for v in x])
rule(221)(lambda x: [sum(v for v in x if v % 2 == 0)])
rule(222)(lambda x: [len(x)] * len(x))
rule(223)(lambda x: [int(str(v).zfill(2)[::-1]) for v in x])
rule(223)(lambda x: [int(str(v)[::-1]) for v in x])


# examples: from the last element back in steps of 2, then the rest in order
rule(224)(last_then_back)


@rule(224)
def _r224(x):
    out, lo, hi = [], 0, len(x) - 1
    while lo <= hi:
        out.append(x[hi])
        if lo < hi:
            out.append(x[lo])
        lo, hi = lo + 1, hi - 1
    return out


rule(225)(lambda x: x[1:-2])
rule(225)(lambda x: x[2:-2])
rule(226)(lambda x: x[x[0]: len(x) - x[-1]])
rule(227)(lambda x: unique([y for a, b in zip(x, x[::-1]) for y in (a, b)]))
rule(228)(lambda x: [x[: i + 1].count(v) for i, v in enumerate(x)])
rule(229)(lambda x: x[::-1][: x[0]])
rule(230)(lambda x: list(range(min(x), max(x) + 1, 2)))
# the counts themselves in ascending order
rule(231)(lambda x: sorted(Counter(x).values()))
rule(232)(lambda x: [sum(x) // len(x)])
rule(232)(lambda x: [round(sum(x) / len(x))])
rule(233)(lambda x: [x.count(v) for v in unique(x)])
# every repeat occurrence, grouped by value in order of first appearance
rule(234)(lambda x: [v for v in unique(x) for _ in range(x.count(v) - 1)])
rule(234)(lambda x: [v for i, v in enumerate(x) if v in x[:i]])


@rule(235)
def _r235(x):
    out = x[:1]
    for a, b in zip(x, x[1:]):
        out += count_between(a, b)[1:]
    return out


rule(236)(lambda x: [v // 2 for v in x if v % 2 == 0])
rule(237)(lambda x: [sum(unique(x)[: i + 1]) for i in range(len(unique(x)))])
rule(238)(lambda x: [v for v in x if x.count(v) == 1])
rule(239)(lambda x: [len(x) - len(set(x))])
rule(239)(lambda x: [sum(1 for v in set(x) if x.count(v) > 1)])
rule(240)(lambda x: [sum(1 for v in x if v == len(x))])
rule(241)(lambda x: [sum(1 for v in x if v % 2 == 0)])
rule(242)(lambda x: fill_from_ends(sorted(set(x))))
rule(242)(lambda x: zigzag_alt(sorted(set(x), reverse=True)))
rule(243)(lambda x: [sum(1 for v in x if v % 2 == 1)])
rule(244)(lambda x: [x.count(3)])
rule(245)(lambda x: [x[1:].count(x[0])])
rule(246)(lambda x: [len(set(x))])
rule(247)(lambda x: x[: x.index(0)] if 0 in x else list(x))
rule(248)(lambda x: x[len(x) - x[::-1].index(0):] if 0 in x else list(x))
rule(249)(lambda x: [p[0] for p in split0(x) if p])
rule(250)(lambda x: [v for p in split0(x) for v in p[::-1]])


@rule(250)
def _r250b(x):
    parts = split0(x)
    out = []
    for i, p in enumerate(parts):
        out += p[::-1]
        if i < len(parts) - 1:
            out.append(0)
    return out


RULES = R
