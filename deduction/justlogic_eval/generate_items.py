"""
Generate fresh JustLogic items with the authors' generator (JustLogic/create_dataset), unchanged.

Why a wrapper instead of `python create_dataset/template.py -maxd 7 -mind 1 -dsample 43`:
template.py ignores its --seed flag and re-seeds every depth with `seed = depth - 1`, so the
default command always produces the same items. Run as-is, 21 of its 301 items are verbatim
copies of paragraphs in the public train/validation CSVs, and the rest are the same for anyone
who runs the command, so they are not guaranteed fresh. This script imports the authors' ArgTemplate
and SentGen without modification and repeats the generation loop from template.py's __main__,
changing only the per-depth seed to `BASE_SEED + depth - 1`. It then drops any item whose
paragraph appears in the public files (none are expected).

Outputs (in justlogic_eval/data/):
    items.jsonl      all items: id, paragraph, question, label, depth, arg  (+ premises, conclusion)
    pki_items.jsonl  100 items sampled with --pki-seed, balanced across depths
    generation_info.json

Usage (from deduction/):
    justlogic_eval/.venv/Scripts/python justlogic_eval/generate_items.py
"""
import argparse
import datetime
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / "JustLogic"
sys.path.insert(0, str(REPO / "create_dataset"))
os.chdir(REPO)  # logic.py opens 'create_dataset/expressions.json' relative to the repo root

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402
from template import ArgTemplate  # noqa: E402  (authors' code, unmodified)
from natural_lang import SentGen  # noqa: E402

LABELS = {"true": "True", "false": "False", "uncertain": "Uncertain"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-depth", type=int, default=1)
    ap.add_argument("--max-depth", type=int, default=7)
    ap.add_argument("--per-depth", type=int, default=43)
    ap.add_argument("--base-seed", type=int, default=20261130)
    ap.add_argument("--pki-n", type=int, default=100)
    ap.add_argument("--pki-seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(HERE / "data"))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    sentgen = SentGen()
    rows = []
    for depth in range(args.min_depth, args.max_depth + 1):
        seed = args.base_seed + depth - 1  # template.py uses depth - 1
        random.seed(seed)
        np.random.seed(seed)
        for i in tqdm(range(args.per_depth), desc=f"Depth={depth}"):
            t = ArgTemplate(depth=depth, sentgen=sentgen)
            premises = [p.nl() for p in t.leaf_premises]
            rows.append({
                "id": f"d{depth}_{i:03d}",
                "paragraph": " ".join(premises),  # same as template.py's clean()
                "question": t.question,
                "label": LABELS[str(t.q_type).lower()],
                "depth": depth,
                "arg": str(t),
                "premises": premises,
                "conclusion": t.arg.conclusion.nl(),
            })

    # Contamination check against everything the authors published.
    public = set()
    for f in ["dataset/train_dataset.csv", "dataset/validate_dataset.csv",
              "dataset/very_hard_dataset.csv"]:  # root dataset.csv: depth 11, no paragraph col
        public |= set(pd.read_csv(REPO / f).paragraph.dropna())
    overlap = [r["id"] for r in rows if r["paragraph"] in public]
    rows = [r for r in rows if r["paragraph"] not in public]
    dupes = len(rows) - len({r["paragraph"] for r in rows})

    with open(out / "items.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # PKI subset: as balanced across depths as possible, sampled with pki_seed.
    rng = random.Random(args.pki_seed)
    depths = sorted({r["depth"] for r in rows})
    base, extra = divmod(args.pki_n, len(depths))
    extra_depths = set(rng.sample(depths, extra))
    pki = []
    for d in depths:
        pool = [r for r in rows if r["depth"] == d]
        pki += rng.sample(pool, base + (d in extra_depths))
    with open(out / "pki_items.jsonl", "w", encoding="utf-8") as f:
        for r in pki:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    info = {
        "generated_on": datetime.date.today().isoformat(),
        "generator": "JustLogic/create_dataset (ArgTemplate, SentGen) unmodified; "
                     "seed per depth = base_seed + depth - 1",
        "base_seed": args.base_seed,
        "per_depth": args.per_depth,
        "depths": [args.min_depth, args.max_depth],
        "n_items": len(rows),
        "dropped_public_overlap": overlap,
        "duplicate_paragraphs": dupes,
        "label_counts": pd.Series([r["label"] for r in rows]).value_counts().to_dict(),
        "pki_n": len(pki),
        "pki_seed": args.pki_seed,
        "pki_depth_counts": pd.Series([r["depth"] for r in pki]).value_counts().sort_index()
                              .to_dict(),
        "pki_label_counts": pd.Series([r["label"] for r in pki]).value_counts().to_dict(),
    }
    (out / "generation_info.json").write_text(json.dumps(info, indent=2, default=int),
                                              encoding="utf-8")
    print(json.dumps(info, indent=2, default=int))


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    main()
