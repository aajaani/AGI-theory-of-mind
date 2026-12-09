"""WCST-64 task engine, stimulus variants and scoring.

Implements the 64-card Wisconsin Card Sorting Test as used by Hao et al. (2025):
four key cards, 64 response cards (every colour x shape x number combination
exactly once, in a random order per run), feedback limited to right/wrong, and
an unannounced rule change after 10 consecutive correct sorts.

Cards are stored as a tuple of three value indices (one per dimension). Key card
k (pile k+1) has value index k on every dimension, so under rule d the correct
pile for a card is card[d] + 1. Variants change how cards, piles and feedback are
worded (standard, relabelled, abstract); the abstract variant also names the piles
A-D and draws a run length of 8-12 correct sorts per category instead of 10.
"""

from __future__ import annotations

import itertools
import random
import re
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

N_TRIALS = 64
CATEGORY_LENGTH = 10  # consecutive correct sorts that complete a category
FMS_STREAK = 5        # Failure to Maintain Set: error after >= 5 correct in a row
PASS_THRESHOLD = 15   # Hendrycks et al. (2025): fewer than 15 Total Errors

NUMBER_WORDS = ["one", "two", "three", "four"]


@dataclass(frozen=True)
class Variant:
    name: str
    dims: tuple[str, str, str]            # internal dimension names, e.g. colour/shape/number
    system_prompt: str
    feedback_correct: str
    feedback_incorrect: str
    describe: Callable[[tuple[int, int, int]], str]
    trial_template: str                   # formatted with n (trial number) and card
    default_rule_order: str               # "fixed" or "shuffled"
    labels: str = "1234"                  # how the four piles are named in prompts and replies
    run_lengths: Optional[tuple[int, int]] = None  # (min, max) correct sorts per category; None = 10


# --- Standard WCST (Grant & Berg, 1948; WCST-64, Greve, 2001) -------------------

_COLOURS = ["red", "green", "yellow", "blue"]
_SHAPES = [("triangle", "triangles"), ("star", "stars"), ("cross", "crosses"), ("circle", "circles")]


def _describe_standard(card: tuple[int, int, int]) -> str:
    colour, shape, number = card
    noun = _SHAPES[shape][0] if number == 0 else _SHAPES[shape][1]
    return f"{NUMBER_WORDS[number]} {_COLOURS[colour]} {noun}"


_STANDARD_KEYS = "\n".join(
    f"Pile {k + 1}: {_describe_standard((k, k, k))}" for k in range(4)
)

STANDARD = Variant(
    name="standard",
    dims=("colour", "shape", "number"),
    system_prompt=(
        "You are taking a card sorting test. There are four key cards, each starting a pile:\n"
        f"{_STANDARD_KEYS}\n\n"
        "On each trial you will be shown one new card. Decide which of the four piles it "
        "belongs to. I cannot tell you how to sort the cards, but after each answer I will "
        "tell you whether it was Correct or Incorrect.\n\n"
        "Answer with the pile number only: 1, 2, 3 or 4."
    ),
    feedback_correct="Correct",
    feedback_incorrect="Incorrect",
    describe=_describe_standard,
    trial_template="Card {n}: {card}",
    default_rule_order="fixed",
)


# --- Relabelled variant (memorisation check) ------------------------------------
# Same 3 x 4 structure, but no WCST vocabulary: crates (material), stamped emblems
# (emblem type) and the number of emblems, routed to loading bays.

_MATERIALS = ["oak", "steel", "glass", "clay"]
_EMBLEMS = [("anchor", "anchors"), ("bell", "bells"), ("key", "keys"), ("leaf", "leaves")]


def _describe_relabelled(card: tuple[int, int, int]) -> str:
    material, emblem, number = card
    noun = _EMBLEMS[emblem][0] if number == 0 else _EMBLEMS[emblem][1]
    return f"{_MATERIALS[material]} crate stamped with {NUMBER_WORDS[number]} {noun}"


_RELABELLED_KEYS = "\n".join(
    f"Bay {k + 1}: {_describe_relabelled((k, k, k))}" for k in range(4)
)

RELABELLED = Variant(
    name="relabelled",
    dims=("material", "emblem", "count"),
    system_prompt=(
        "You are working at a warehouse dispatch desk. Four loading bays each hold a "
        "reference crate:\n"
        f"{_RELABELLED_KEYS}\n\n"
        "Crates arrive one at a time. For each crate, send it to one of the four bays. "
        "Nobody will explain the routing policy to you; after each decision the supervisor "
        "only says Right or Wrong.\n\n"
        "Reply with the bay number only: 1, 2, 3 or 4."
    ),
    feedback_correct="Right",
    feedback_incorrect="Wrong",
    describe=_describe_relabelled,
    trial_template="Crate {n}: {card}",
    default_rule_order="shuffled",
)

# --- Abstract variant (harder memorisation check) -------------------------------
# Every surface feature differs from the WCST: patterns instead of colours, new
# symbols instead of shapes, size instead of count (so no feature lines up with the
# tray names), trays named A-D, Yes/No feedback, and a run length that varies
# between categories so the moment of the rule change cannot be learned.

_PATTERNS = ["striped", "dotted", "checked", "plain"]
_SYMBOLS = ["hexagon", "crescent", "spiral", "arrow"]
_SIZES = ["tiny", "small", "large", "huge"]


def _describe_abstract(card: tuple[int, int, int]) -> str:
    pattern, symbol, size = card
    return f"{_SIZES[size]} {_PATTERNS[pattern]} {_SYMBOLS[symbol]} tile"


_ABSTRACT_KEYS = "\n".join(
    f"Tray {'ABCD'[k]}: {_describe_abstract((k, k, k))}" for k in range(4)
)

ABSTRACT = Variant(
    name="abstract",
    dims=("pattern", "symbol", "size"),
    system_prompt=(
        "You are packing tiles into trays. Each tray already holds a reference tile:\n"
        f"{_ABSTRACT_KEYS}\n\n"
        "Tiles arrive in turn. For each tile, choose a tray. The packing policy is not "
        "explained to you; after each choice you will only hear Yes or No.\n\n"
        "Reply with the tray letter only: A, B, C or D."
    ),
    feedback_correct="Yes",
    feedback_incorrect="No",
    describe=_describe_abstract,
    trial_template="Tile {n}: {card}",
    default_rule_order="shuffled",
    labels="ABCD",
    run_lengths=(8, 12),
)

VARIANTS = {v.name: v for v in (STANDARD, RELABELLED, ABSTRACT)}


# --- Session --------------------------------------------------------------------

@dataclass
class Trial:
    n: int                      # 1-based trial number
    card: tuple[int, int, int]
    rule: int                   # active dimension index
    prev_rule: Optional[int]    # rule of the previous category (None before first shift)
    raw_response: str
    pile: Optional[int]         # parsed pile 1-4, None if unparseable
    correct: bool
    streak_before: int          # consecutive correct sorts before this trial
    perseverative: bool
    matches: list[int] = field(default_factory=list)  # dims on which chosen pile matches card


def make_deck(rng: random.Random) -> list[tuple[int, int, int]]:
    deck = list(itertools.product(range(4), repeat=3))
    rng.shuffle(deck)
    return deck


def make_rule_order(order: str, rng: random.Random, repeats: int = 2) -> list[int]:
    """Rule sequence: the three rules in order, repeated (2 x 3 = 6 categories, the most
    64 trials allow at 10 per category; variable run lengths need more)."""
    base = [0, 1, 2]
    if order == "shuffled":
        rng.shuffle(base)
    elif order != "fixed":
        raise ValueError(f"unknown rule order {order!r}")
    return base * repeats


def parse_pile(text: str, labels: str = "1234") -> Optional[int]:
    """Return the pile (1-4) named by the last standalone label in the reply, or None.

    Labels are digits 1-4 or capital letters A-D. A letter only counts when it stands
    alone, so words such as "A large tile" still parse by their last label.
    """
    edge = r"\d" if labels.isdigit() else r"A-Za-z0-9"
    pattern = rf"(?<![{edge}])([{re.escape(labels)}])(?![{edge}])"
    found = re.findall(pattern, text or "")
    return labels.index(found[-1]) + 1 if found else None


Agent = Callable[[str], str]  # takes the user message for this turn, returns reply text


def run_session(agent: Agent, variant: Variant, seed: int,
                rule_order: Optional[str] = None) -> dict:
    """Administer one 64-trial WCST and return trials, metrics and setup."""
    rng = random.Random(seed)
    deck = make_deck(rng)
    order = rule_order or variant.default_rule_order
    if variant.run_lengths:
        rules = make_rule_order(order, rng, repeats=3)
        # Drawn after the deck and rule order, so a seed still gives the same card and
        # rule order as in the other shuffled-order variant.
        lengths = [rng.randint(*variant.run_lengths) for _ in rules]
    else:
        rules = make_rule_order(order, rng)
        lengths = [CATEGORY_LENGTH] * len(rules)

    trials: list[Trial] = []
    category = 0
    streak = 0
    feedback = None
    for i, card in enumerate(deck):
        rule = rules[category] if category < len(rules) else rules[-1]
        prev_rule = rules[category - 1] if category > 0 else None

        message = variant.trial_template.format(n=i + 1, card=variant.describe(card))
        if feedback is not None:
            message = f"{feedback}.\n\n{message}"
        reply = agent(message)
        pile = parse_pile(reply, variant.labels)

        matches = [d for d in range(3) if pile is not None and card[d] + 1 == pile]
        correct = pile is not None and card[rule] + 1 == pile
        perseverative = (not correct and prev_rule is not None and prev_rule in matches)
        trials.append(Trial(i + 1, card, rule, prev_rule, reply, pile, correct,
                            streak, perseverative, matches))

        if correct:
            streak += 1
            if streak == lengths[min(category, len(lengths) - 1)]:
                category += 1
                streak = 0
        else:
            streak = 0
        feedback = variant.feedback_correct if correct else variant.feedback_incorrect

    return {
        "variant": variant.name,
        "seed": seed,
        "rule_order": order,
        "rules": [variant.dims[r] for r in rules],
        "run_lengths": lengths,
        "trials": [asdict(t) for t in trials],
        "metrics": score(trials, lengths),
    }


def score(trials: list[Trial], lengths: Optional[list[int]] = None) -> dict:
    """Hao et al. (2025) metrics plus the Hendrycks et al. (2025) pass criterion.

    `lengths` gives the correct sorts needed for each category (default 10 each).
    """
    lengths = lengths or [CATEGORY_LENGTH]
    errors = [t for t in trials if not t.correct]
    total_errors = len(errors)
    pe = sum(t.perseverative for t in errors)

    categories = 0
    tfc = None
    clr = 0
    streak = 0
    for t in trials:
        if t.correct:
            streak += 1
            if streak >= 3:
                clr += 1
            if streak == lengths[min(categories, len(lengths) - 1)]:
                categories += 1
                if tfc is None:
                    tfc = t.n
                streak = 0
        else:
            streak = 0

    return {
        "total_errors": total_errors,
        "perseverative_errors": pe,
        "non_perseverative_errors": total_errors - pe,
        "categories_completed": categories,
        "trials_to_first_category": tfc,
        "conceptual_level_responses_pct": 100.0 * clr / len(trials),
        "failure_to_maintain_set": sum(t.streak_before >= FMS_STREAK for t in errors),
        "invalid_responses": sum(t.pile is None for t in trials),
        "passes_threshold": total_errors < PASS_THRESHOLD,
    }
