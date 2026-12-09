"""Simulated agents with known behaviour, used to validate the task and scoring.

Each agent reads the same text messages Claude would see and parses the card back
out of the variant wording, so they exercise the full prompt -> reply -> score path.
"""

from __future__ import annotations

import random
import re

import wcst

def _lookup(values: list[str]) -> dict[str, int]:
    return {w: i for i, w in enumerate(values)}


def _noun_lookup(nouns: list[tuple[str, str]]) -> dict[str, int]:
    return {w: i for i, forms in enumerate(nouns) for w in forms}


_NUMBERS = _lookup(wcst.NUMBER_WORDS)
_STANDARD_WORDS = [_lookup(wcst._COLOURS), _noun_lookup(wcst._SHAPES), _NUMBERS]
_RELABELLED_WORDS = [_lookup(wcst._MATERIALS), _noun_lookup(wcst._EMBLEMS), _NUMBERS]
_ABSTRACT_WORDS = [_lookup(wcst._PATTERNS), _lookup(wcst._SYMBOLS), _lookup(wcst._SIZES)]


def _parse_card(message: str) -> tuple[tuple[int, int, int], bool | None]:
    """Return (card, feedback_was_correct) from a trial message."""
    lines = message.strip().splitlines()
    first = lines[0].rstrip(".")
    feedback = None
    if first in ("Correct", "Right", "Yes"):
        feedback = True
    elif first in ("Incorrect", "Wrong", "No"):
        feedback = False
    words = re.findall(r"[a-z]+", lines[-1].split(":", 1)[1].lower())
    for table in (_STANDARD_WORDS, _RELABELLED_WORDS, _ABSTRACT_WORDS):
        card = [next((dim[w] for w in words if w in dim), None) for dim in table]
        if None not in card:
            return tuple(card), feedback
    raise ValueError(f"cannot parse card from {message!r}")


class RandomAgent:
    def __init__(self, seed: int, labels: str = "1234"):
        self.rng = random.Random(seed + 10_000)
        self.labels = labels

    def __call__(self, message: str) -> str:
        return self.labels[self.rng.randint(1, 4) - 1]


class HypothesisAgent:
    """Keeps the set of dimensions consistent with feedback since the last rule change.

    When no dimension fits any more, it assumes the rule changed and restarts from
    the latest trial only. With `perseverate=True` it never restarts once it has
    settled on a rule, which mimics a patient who cannot shift set.
    """

    def __init__(self, seed: int, perseverate: bool = False, labels: str = "1234"):
        self.labels = labels
        self.rng = random.Random(seed + 20_000)
        self.perseverate = perseverate
        self.epoch: list[tuple[tuple[int, int, int], int, bool]] = []
        self.last: tuple[tuple[int, int, int], int] | None = None
        self.locked: int | None = None

    def _candidates(self) -> list[int]:
        return [d for d in range(3)
                if all((card[d] + 1 == pile) == ok for card, pile, ok in self.epoch)]

    def __call__(self, message: str) -> str:
        card, feedback = _parse_card(message)
        if self.last is not None and feedback is not None:
            self.epoch.append((*self.last, feedback))
            if not self._candidates():
                self.epoch = [self.epoch[-1]]
        if self.locked is None:
            cands = self._candidates() or [0, 1, 2]
            if self.perseverate and len(cands) == 1 and len(self.epoch) >= 3:
                self.locked = cands[0]
            dim = cands[0] if len(cands) == 1 else self.rng.choice(cands)
        else:
            dim = self.locked
        pile = card[dim] + 1
        self.last = (card, pile)
        return self.labels[pile - 1]


SIMULATED_AGENTS = {
    "random": RandomAgent,
    "ideal": lambda seed, labels="1234": HypothesisAgent(seed, labels=labels),
    "perseverative": lambda seed, labels="1234": HypothesisAgent(seed, perseverate=True, labels=labels),
}
