### Main evaluation (paragraph + statement)

- Results file: `main.jsonl`
- Model: claude-opus-5-5 (CLI `--model opus`), effort: medium
- Prompt: `prompt_3_shot_cot_w_depth.txt` (sha256 febf99f872fd...)
- Items: 500

| | n | Accuracy | 95% CI (Wilson) |
|---|---|---|---|
| **Overall** | 500 | 95.4% | 93.2% - 96.9% |

Unparseable replies (counted wrong): 2. Accuracy with the authors' own lenient parsing rule: 95.2% (476/500).

**Significance (exact two-sided binomial test)**

| Null hypothesis | Accuracy | p-value |
|---|---|---|
| Chance (33.3%) | 95.4% | 6.5e-193 |
| Human average (73.0%) | 95.4% | 2.7e-39 |

**Accuracy by reasoning depth**

| Depth | n | Accuracy | 95% CI |
|---|---|---|---|
| 1 | 72 | 98.6% | 92.5% - 99.8% |
| 2 | 72 | 94.4% | 86.6% - 97.8% |
| 3 | 72 | 98.6% | 92.5% - 99.8% |
| 4 | 71 | 95.8% | 88.3% - 98.6% |
| 5 | 71 | 94.4% | 86.4% - 97.8% |
| 6 | 71 | 97.2% | 90.3% - 99.2% |
| 7 | 71 | 88.7% | 79.3% - 94.2% |

**Accuracy by gold label**

| Gold label | n | Accuracy | 95% CI |
|---|---|---|---|
| True | 175 | 98.3% | 95.1% - 99.4% |
| False | 155 | 94.8% | 90.1% - 97.4% |
| Uncertain | 170 | 92.9% | 88.1% - 95.9% |

Confusion matrix (rows = gold, columns = prediction):

| Gold \ Pred | True | False | Uncertain | Unparsed |
|---|---|---|---|---|
| True | 172 | 1 | 1 | 1 |
| False | 2 | 147 | 5 | 1 |
| Uncertain | 11 | 1 | 158 | 0 |

**Accuracy by whether the gold label matches real-world facts** (the authors' factually-accurate / -inaccurate conclusion split)

| Items | n | Accuracy | 95% CI |
|---|---|---|---|
| True/False items, label = what world knowledge says | 206 | 96.6% | 93.2% - 98.3% |
| True/False items, label = opposite of world knowledge | 124 | 96.8% | 92.0% - 98.7% |
| Uncertain items (related real sentence) | 170 | 92.9% | 88.1% - 95.9% |

Of the 330 True/False items, 206 (62.4%) have a gold label that matches world knowledge, so answering from world knowledge alone would be right about that often on them. Accuracy on True/False items: 96.7% (p = 1.0e-79 vs 50%).

Accuracy expected if predictions were unrelated to the items but kept the same label frequencies: 33.3%.

**Accuracy by argument form, depth 1 only** (as in the paper's error analysis: each depth-1 item uses exactly one form)

| Argument form | n | Accuracy | 95% CI |
|---|---|---|---|
| Modus Ponens | 16 | 100.0% | 80.6% - 100.0% |
| Modus Tollens | 17 | 94.1% | 73.0% - 99.0% |
| Hypothetical Syllogism | 0 | n/a | n/a - n/a |
| Disjunctive Syllogism | 16 | 100.0% | 80.6% - 100.0% |
| Reductio ad absurdum | 11 | 100.0% | 74.1% - 100.0% |
| Constructive Dilemma | 0 | n/a | n/a - n/a |
| Disjunction Elimination | 12 | 100.0% | 75.8% - 100.0% |

**Accuracy by argument form, all depths** (an item counts for every form that appears anywhere in its argument, so rows overlap)

| Argument form | n | Accuracy | 95% CI |
|---|---|---|---|
| Modus Ponens | 247 | 94.3% | 90.7% - 96.6% |
| Modus Tollens | 261 | 96.2% | 93.1% - 97.9% |
| Hypothetical Syllogism | 125 | 92.0% | 85.9% - 95.6% |
| Disjunctive Syllogism | 247 | 95.5% | 92.2% - 97.5% |
| Reductio ad absurdum | 250 | 93.6% | 89.9% - 96.0% |
| Constructive Dilemma | 41 | 95.1% | 83.9% - 98.7% |
| Disjunction Elimination | 270 | 94.8% | 91.5% - 96.9% |

**Usage**

| | Total | Per item |
|---|---|---|
| Input tokens (uncached) | 1,000 | 2 |
| Cache write tokens | 1,313,797 | 2,628 |
| Cache read tokens | 6,080 | 12 |
| Output tokens | 381,639 | 763 |
| API-equivalent cost | $18.15 | $0.036 |
| Wall time | 54.7 min | 6.6 s |

