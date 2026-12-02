# Not in the original FANToM repository. Compares the swapped names run with the
# full run on the same 100 sets (both scored with --first-line-answer).
import json
from collections import defaultdict

from scipy.stats import binomtest

RESULTS = "data/results/evaluated_responses_short_input_claude-opus-5-5_cot-False_{}_firstline.json"
HUMAN_TYPES = ["tom:belief:inaccessible:multiple-choice", "tom:answerability:list", "tom:info_accessibility:list"]


def by_set(tag, set_ids):
    questions = defaultdict(list)
    for qa in json.load(open(RESULTS.format(tag)))["results"]:
        if qa["set_id"] in set_ids:
            questions[qa["set_id"]].append(qa)
    return questions


set_ids = set(open("subsets/swap100_sets.txt").read().split())
original = by_set("all", set_ids)
swapped = by_set("swapped", set_ids)

pairs = []
for set_id in sorted(set_ids):
    assert len(original[set_id]) == len(swapped[set_id]), set_id
    for a, b in zip(original[set_id], swapped[set_id]):
        assert a["question_type"] == b["question_type"], set_id
        if not a["question_type"].endswith(":list"):
            assert a["correct_answer"] == b["correct_answer"], set_id
        pairs.append((a, b))

print("{} questions from {} sets".format(len(pairs), len(set_ids)))
for name, types in [("All (human question types)", HUMAN_TYPES), ("All (with yes/no)", None)]:
    scores = []
    for i in range(2):
        sets = defaultdict(list)
        for pair in pairs:
            if types is None or pair[i]["question_type"] in types:
                sets[pair[i]["set_id"]].append(bool(pair[i]["result"]))
        scores.append(100 * sum(all(v) for v in sets.values()) / len(sets))
    print("{}: original {:.1f}, swapped {:.1f}".format(name, *scores))

right_to_wrong = sum(bool(a["result"]) and not b["result"] for a, b in pairs)
wrong_to_right = sum(not a["result"] and bool(b["result"]) for a, b in pairs)
print("questions: original {}, swapped {} right".format(sum(bool(a["result"]) for a, _ in pairs), sum(bool(b["result"]) for _, b in pairs)))
print("right to wrong {}, wrong to right {}".format(right_to_wrong, wrong_to_right))
if right_to_wrong + wrong_to_right:
    # McNemar exact test
    print("p = {:.2f}".format(binomtest(right_to_wrong, right_to_wrong + wrong_to_right).pvalue))
