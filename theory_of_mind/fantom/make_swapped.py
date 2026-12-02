# Not in the original FANToM repository. Makes a copy of the data where the
# characters have new names, for the memorization test. 100 conversations are
# picked at random and one scored set from each is asked; every set of those
# conversations gets the same new names, all other sets stay as they are, so the
# multiple-choice option order is the same as in the full run.
import json
import random
import re
from collections import defaultdict

DATA = "data/fantom/fantom_v1.json"
RESULTS = "data/results/evaluated_responses_short_input_claude-opus-5-5_cot-False_all_firstline.json"
NEW_NAMES = ("Arden Blair Briar Campbell Ellis Emerson Finley Hollis Indigo Jules Kai Lennon Marlowe "
             "Oakley Reese Rowan Shiloh Tatum Wren Ainsley Baylor Callan Darby Ferris Greer Harlow Ira "
             "Jessamy Kendry Larkin Merritt Noor Perrin Remy Tamsin Wynn Yael Zephyr Auden Bexley Corin "
             "Eames Fallon Ivo Jem Nell Orrin Teo Vale").split()

data = json.load(open(DATA))
text = json.dumps(data)
for name in NEW_NAMES:
    assert not re.search(r"\b{}\b".format(name), text), name

# The characters of each conversation: everyone in the list answers of its sets.
characters = defaultdict(set)
for s in data:
    for key in ["answerabilityQA_list", "infoAccessibilityQA_list"]:
        if s[key]:
            characters[s["conv_id"]] |= set(s[key]["correct_answer"]) | set(s[key]["wrong_answer"])

# Names that are also normal words (Joy, Justice, Harmony...) would be swapped in
# the wrong places, so those conversations are not used.
def is_word(name):
    return re.search(r"\b{}\b".format(name.lower()), text) is not None

scored_sets = sorted({q["set_id"] for q in json.load(open(RESULTS))["results"]})
sets_by_conv = defaultdict(list)
for set_id in scored_sets:
    sets_by_conv[int(set_id.split("-")[0])].append(set_id)
usable = sorted(c for c in sets_by_conv if not any(is_word(n) for n in characters[c]))
print("{} of {} conversations usable".format(len(usable), len(sets_by_conv)))

rng = random.Random(42)
convs = sorted(rng.sample(usable, 100))
picked = [rng.choice(sets_by_conv[c]) for c in convs]
mapping = {}
for c in convs:
    new = rng.sample(NEW_NAMES, len(characters[c]))
    mapping[c] = dict(zip(sorted(characters[c]), new))

def swap(value, names):
    if isinstance(value, str):
        for old, new in names.items():
            value = re.sub(r"\b{}\b".format(re.escape(old)), new, value)
        return value
    if isinstance(value, list):
        return [swap(v, names) for v in value]
    if isinstance(value, dict):
        return {k: swap(v, names) for k, v in value.items()}
    return value

swapped = [swap(s, mapping[s["conv_id"]]) if s["conv_id"] in mapping else s for s in data]
json.dump(swapped, open("data/fantom/fantom_v1_swapped.json", "w"), indent=4)
with open("subsets/swap100_sets.txt", "w") as f:
    f.write("\n".join(picked) + "\n")
json.dump({str(c): mapping[c] for c in convs}, open("subsets/swap100_names.json", "w"), indent=1)
print("wrote {} sets".format(len(picked)))
