### Prior-knowledge independence test (statement only)

- Results file: `pki.jsonl`
- Model: claude-opus-5-5 (CLI `--model opus`), effort: medium
- Prompt: `prompt.txt` (sha256 35e608895672...)
- Items: 500

| | n | Accuracy | 95% CI (Wilson) |
|---|---|---|---|
| **Overall** | 500 | 43.0% | 38.7% - 47.4% |

Unparseable replies (counted wrong): 0. Accuracy with the authors' own lenient parsing rule: 42.6% (213/500).

**Significance (exact two-sided binomial test)**

| Null hypothesis | Accuracy | p-value |
|---|---|---|
| Chance (33.3%) | 43.0% | 7.7e-06 |

For reference, in the paper's version of this test GPT-4 scored 33.7% on JustLogic (chance 33.3%) and 52.1% on LogiQA 2.0 (chance 25%). Accuracy near chance means prior knowledge does not help answer the questions.

**Accuracy by reasoning depth**

| Depth | n | Accuracy | 95% CI |
|---|---|---|---|
| 1 | 72 | 41.7% | 31.0% - 53.2% |
| 2 | 72 | 52.8% | 41.4% - 63.9% |
| 3 | 72 | 41.7% | 31.0% - 53.2% |
| 4 | 71 | 35.2% | 25.1% - 46.8% |
| 5 | 71 | 46.5% | 35.4% - 58.0% |
| 6 | 71 | 50.7% | 39.3% - 62.0% |
| 7 | 71 | 32.4% | 22.7% - 43.9% |

**Accuracy by gold label**

| Gold label | n | Accuracy | 95% CI |
|---|---|---|---|
| True | 175 | 52.6% | 45.2% - 59.8% |
| False | 155 | 49.7% | 41.9% - 57.5% |
| Uncertain | 170 | 27.1% | 20.9% - 34.2% |

Confusion matrix (rows = gold, columns = prediction):

| Gold \ Pred | True | False | Uncertain | Unparsed |
|---|---|---|---|---|
| True | 92 | 44 | 39 | 0 |
| False | 36 | 77 | 42 | 0 |
| Uncertain | 81 | 43 | 46 | 0 |

**Accuracy by whether the gold label matches real-world facts** (the authors' factually-accurate / -inaccurate conclusion split)

| Items | n | Accuracy | 95% CI |
|---|---|---|---|
| True/False items, label = what world knowledge says | 206 | 72.3% | 65.9% - 78.0% |
| True/False items, label = opposite of world knowledge | 124 | 16.1% | 10.7% - 23.6% |
| Uncertain items (related real sentence) | 170 | 27.1% | 20.9% - 34.2% |

Of the 330 True/False items, 206 (62.4%) have a gold label that matches world knowledge, so answering from world knowledge alone would be right about that often on them. Accuracy on True/False items: 51.2% (p = 0.7 vs 50%).

Accuracy expected if predictions were unrelated to the items but kept the same label frequencies: 33.4%.

**Usage**

| | Total | Per item |
|---|---|---|
| Input tokens (uncached) | 1,000 | 2 |
| Cache write tokens | 480,663 | 961 |
| Cache read tokens | 1,776 | 4 |
| Output tokens | 116,150 | 232 |
| API-equivalent cost | $6.17 | $0.012 |
| Wall time | 26.8 min | 3.2 s |

