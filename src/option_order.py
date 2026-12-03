"""Official EgoStream option order.

Every question is shown with one fixed option order, the same for all models and runs. The
order balances the position of the correct answer inside every recall regime (and per number
of options), so that no answer slot is favoured in any regime:

* questions are visited rarest regime first (ultra_long_term, long_term_recall, ...), and in a
  seed-42 hash order inside each group;
* each question puts its correct answer in the position used least so far across all the
  regimes it is evaluated in (ties: least used overall, then a seeded per-question offset);
* the distractors keep a seed-42 shuffle per question.

The order depends only on `annotation_id`, `correct_answer`, `wrong_answers` and on which
regimes have a query time, so it is fully reproducible from the annotation file.

Rebuild the released order file (it must match the shipped one byte for byte):

    python -m src.option_order \
        --annotations data/annotations/egostream_annotations.json \
        --output data/annotations/egostream_option_order.json
"""
import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict

SEED = 42
OFFICIAL_ORDER_FILE = "data/annotations/egostream_option_order.json"
RARITY = [
    "ultra_long_term",
    "long_term_recall",
    "mid_long_term_recall",
    "mid_term_recall",
    "short_mid_term_recall",
    "short_term_recall",
    "instant_recall",
]


def evaluated_regimes(annotation):
    return [r for r, t in (annotation.get("absolute_question_times") or {}).items() if t is not None]


def build_option_order(annotations, seed=SEED):
    """Return {str(annotation_id): [options in display order]} for the whole annotation set."""

    def hash_key(a):
        return hashlib.sha256(f"{seed}::{a['annotation_id']}".encode()).hexdigest()

    def rarest_regime(a):
        return min([RARITY.index(r) for r in evaluated_regimes(a)] or [len(RARITY)])

    count = defaultdict(Counter)  # (regime, n_options) -> correct-position counts
    total = defaultdict(Counter)  # n_options -> correct-position counts
    order = {}
    for a in sorted(annotations, key=lambda a: (rarest_regime(a), hash_key(a))):
        wrong = list(a["wrong_answers"])
        n = len(wrong) + 1
        regimes = evaluated_regimes(a)
        rng = random.Random(f"{seed}::{a['annotation_id']}")
        rng.shuffle(wrong)
        pos = min(
            range(n),
            key=lambda p: (sum(count[(r, n)][p] for r in regimes), total[n][p], (p - rng.randrange(n)) % n),
        )
        for r in regimes:
            count[(r, n)][pos] += 1
        total[n][pos] += 1
        order[str(a["annotation_id"])] = wrong[:pos] + [a["correct_answer"]] + wrong[pos:]
    return order


_ORDER_CACHE = {}


def load_option_order(path=OFFICIAL_ORDER_FILE):
    if path not in _ORDER_CACHE:
        try:
            with open(path, "r", encoding="utf-8") as f:
                _ORDER_CACHE[path] = json.load(f)
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"Option order file not found: {path}. Rebuild it with "
                "`python -m src.option_order --annotations <annotations.json> --output <path>`."
            ) from e
    return _ORDER_CACHE[path]


def ordered_options(element, path=OFFICIAL_ORDER_FILE):
    """Options of one annotation in the official display order."""
    annotation_id = str(element.get("annotation_id"))
    correct_answer = element.get("correct_answer", element.get("answer"))
    options = list(element.get("wrong_answers", [])) + [correct_answer]
    order = load_option_order(path)
    if annotation_id not in order:
        raise KeyError(f"annotation {annotation_id} is missing from the option order file {path}")
    fixed = list(order[annotation_id])
    if sorted(fixed) != sorted(options):
        raise ValueError(f"option order file {path} does not match the options of annotation {annotation_id}")
    return fixed


def print_balance(annotations, order):
    count = defaultdict(Counter)
    for a in annotations:
        opts = order[str(a["annotation_id"])]
        for r in evaluated_regimes(a):
            count[(r, len(opts))][opts.index(a["correct_answer"])] += 1
    for (r, n), c in sorted(count.items()):
        tot = sum(c.values())
        print(f"{r:24s} n_opt={n} evals={tot:5d}  " + " ".join(f"{p + 1}:{100 * c[p] / tot:5.1f}%" for p in range(n)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotations", default="data/annotations/egostream_annotations.json")
    parser.add_argument("--output", default=OFFICIAL_ORDER_FILE)
    args = parser.parse_args()
    with open(args.annotations, "r", encoding="utf-8") as f:
        annotations = json.load(f)
    order = build_option_order(annotations)
    with open(args.output, "w", encoding="utf-8", newline="\n") as f:
        json.dump(order, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print_balance(annotations, order)
    print(f"wrote {len(order)} option orders to {args.output}")


if __name__ == "__main__":
    main()
