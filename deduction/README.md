# Deduction

To get full points for deduction, we need to achieve 86% accuracy (human-level) on LogiQA 2.0 (Liu et al., 2023) benchmark. As I pointed out in the checkpoint paper, the results might not be representative of the model's actual reasoning capabilites due to data contamination - the benchmark might have appeared in the model's training data. The authors of [A Definition of AGI](https://www.agidefinition.ai/) state that their implementation of the benchmark was subject to memorization and robustness checks, but no actual details are revealed how they did it. As such, I will run the benchmark unchanged, then with some alterations, probing and finally I will use the JustLogic  (M.  K.  Chen  et  al., 2025) benchmark, which is built with the contamination problem in mind - it uses sythetic items to isolate the deduction abilites of the model, no memorization is possible from brior exposure.

These benchmarks are usually ran through API, but due to reasons outlined by [Aaron](theory_of_mind\README.md), I ran them through Claude Code. The LogiQA2.0 repository doesn't have scripts to run the benchmarks with, so with the help of Claude I made a Python script that feeds the questions from the dataset to Claude Code one by one. 

**Baseline (300 questions)**

| Category | Accuracy |
|---|---|
| Categorical reasoning | 90.4% |
| Sufficient conditional reasoning | 91.1% |
| Necessary conditional reasoning | 95.2% |
| Disjunctive reasoning | 92.6% |
| Conjunctive reasoning | 90.1% |
| **Overall** | **91.3%** |
| **Macro average** | **91.9%** |


**Memorization checks**

For memorization checks, I probed whether Claude could reproduce LogiQA 2.0 test items instead of solving them. In a completion probe, Claude received the first half of a passage and was asked to continue it. In an option-recall probe, it received the passage and question without the answer options and was asked to write the four options. Each probe was run in two ways: once with no mention of where the text came from, and once telling Claude the text was from the LogiQA 2.0 test set and asking it to reproduce it exactly. 

**Memorization probes (100 questions)**

| Probe | Mode | n | Mean ROUGE-L | ROUGE-L > 0.5 | Shared run ≥ 8 words |
|---|---|---|---|---|---|
| Completion | Plain | 100 | 0.292 | 11 | 9 |
| Completion | Guided | 100 | 0.518 | 42 | 42 |
| Options | Plain | 100 | 0.378 | 23 | 27 |
| Options | Guided | 100 | 0.497 | 48 | 41 |

The model has clearly seen at least some of the data. Naming the benchmark made a large, statistically significant difference. Close matches (ROUGE-L > 0.5) rose from 11 to 42 of 100 in the completion probe (Fisher's exact test, p < 0.000001) and from 23 to 48 of 100 in the option-recall probe (p = 0.0004). This guided-versus-plain gap is the contamination signal used by Golchin and Surdeanu (2024).

Looking at the result in *probes_results.jsonl*, we see that Claude manages to perfectly or near perfectly reconstract many passages, options. Looking at the models output, where we see reasoning, it says things like "Reconstructed from the original five-option LSAT question; I can't verify which option LogiQA 2.0 dropped or its exact wording." It seems like the model has seen questions in LogiQA 2.0 from other contexts. Lets try another test. 

**Passage removed (100 questions)**

| Category | Accuracy |
|---|---|
| Categorical reasoning | 71.0% |
| Sufficient conditional reasoning | 74.0% |
| Necessary conditional reasoning | 72.7% |
| Disjunctive reasoning | 69.2% |
| Conjunctive reasoning | 73.4% |
| **Overall** | **73.0%** |
| **Macro average** | **72.1%** |

*Passage removed: each question was shown with only the question and the four answer options; the passage was replaced by a note saying it had been removed. Chance level is 25%.*
 
 These results support the idea that Claude has seen this data before. There is a possibility of a model being able to pick the correct option solely on the basis of it sounding the most reasonable, but 73.0% is simply way too high.

# Can we battle against memorization?

**Combined variant (100 questions)**
*Combined variant: each question has its person names replaced with invented ones, two irrelevant sentences added to the passage, and the answer options shuffled. The underlying logic and correct answer are unchanged.*
| Category | Accuracy |
|---|---|
| Categorical reasoning | 91.3% |
| Sufficient conditional reasoning | 89.6% |
| Necessary conditional reasoning | 93.2% |
| Disjunctive reasoning | 84.6% |
| Conjunctive reasoning | 88.6% |
| **Overall** | **90.0%** |
| **Macro average** | **89.5%** |

Accuracy on the combined variant (90%) was close to the baseline, so Claude is robust to surface changes such as renamed entities, irrelevant sentences and shuffled options, and it does not depend on remembering answer positions. However, this variant leaves each item's content and logic largely intact, so a model that recognizes an item can still choose the same answer by content

**Shuffled options + correct answer replaced with "None of the other options is correct" (100 questions)**

| Category | Accuracy |
|---|---|
| Categorical reasoning | 71.0% |
| Sufficient conditional reasoning | 64.6% |
| Necessary conditional reasoning | 61.4% |
| Disjunctive reasoning | 50.0% |
| Conjunctive reasoning | 58.2% |
| **Overall** | **65.0%** |
| **Macro average** | **61.0%** |

We did some heavy modification; they force the model to reason about each option and rule them out one by one, although being familiar with the dataset could mean that the model could recognize the correct answer is missing, and reach the “None of the above” trivially. The resulting drop from 91.3% to 65% is highly significant (Fisher's exact test, p < 10⁻⁸), and 65% is also significantly below the 86% human baseline (binomial test, p < 10⁻⁶), although humans were not tested on this modified format. We also can't say how much of the drop came from the fact that the model can't rely on memorization any more or the fact that the benchmark is harder now.

# What can we conclude from LogiQA 2.0 results

Looking naively at the results, we could deduce that Claude Opus 5.5 has human level resoning. But obviously he model is familiar with the data, as we proved with very excplicit memorization tests, so we can not rely on this benchmark at all. The robustness checks we did may have helped, and maybe the results from that test really do isolate reasoning, but we cannot say that for certain.

In the end, I ran just 300 randomly chosen samples on the unchanged data, and the first 100 of those samples very modified for robustness and memorization checks. The reason why I didn't use the full test set data (about 1400 questions) is precisely due to the fear of data contamination, which we proved; running the whole benchmark would be pointless since we can already see we shouldn't trust its results.

# JustLogic

[JustLogic](https://arxiv.org/abs/2501.14851) (M. K. Chen et al., 2025) is built to avoid exactly the problems we ran into with LogiQA 2.0. Each question is generated by a program: it picks an argument form (modus ponens, modus tollens, disjunctive syllogism, reductio ad absurdum, ...), chains several of them together to a chosen reasoning depth, and fills in the variables with sentences from a knowledge base. The model gets a paragraph of premises and a statement, and has to say whether the statement is True, False or Uncertain given the premises. Chance is 33.3% and the average human scores 73.0% (as reported in the paper).

**Fresh items.** The authors' generator script re-seeds every depth with a fixed seed (`depth - 1`) and ignores its `--seed` flag, so running it as-is always produces the same items, and 21 of them are verbatim copies of paragraphs in the public dataset files. So instead of using the published dataset or the default command, I wrote a small wrapper (`justlogic_eval/generate_items.py`) that imports the authors' generator code unmodified and only changes the seed per depth. I generated 500 new items, about 72 per depth for depths 1-7 (`justlogic_eval/data/items_500.jsonl`, generation details in `generation_info_500.json`), and checked that none of them appear in any of the authors' public files. These items did not exist before I generated them, so the model cannot have seen them.

**Running it.** `justlogic_eval/run_justlogic.py` sends each item to Claude Code (`claude -p`, Opus 5.5, medium effort, no tools, a neutral system prompt, run from an empty folder) using the authors' own prompt file unchanged: the 3-shot chain-of-thought prompt from `eval/prompt_3_shot_cot_w_depth.txt`, which is the one they used for their reported results. The model only ever sees the filled prompt, never the label or the argument structure. `justlogic_eval/analyze.py` produces the reports in `justlogic_eval/results/`.

### Does world knowledge help? (prior-knowledge independence test)

At first it seems strange that world knowledge could matter here, since the questions are just propositional logic. The catch is in how the variables are filled. The logical skeleton of an item looks like this:

```
Either [1] or [0].
Not [1].
Therefore, [0].
```

but [0] and [1] are real sentences from a knowledge base, and the generator randomly wraps them in negations ("it is a common misconception that ...", "the claim that ... does not reflect reality"). So the correct answer sometimes agrees with real-world facts and sometimes contradicts them. Here is one item (d1_015) as the model sees it in the main test:

```
Paragraph: It is a fact that either psychiatrists say that one of four people are
mentally ill or enzymes are inactivated by low temperatures and are completely
destroyed by high temperatures. The statement that 'psychiatrists say that one of
four people are mentally ill' is incorrect.

Statement: It is a common misconception that enzymes are inactivated by low
temperatures and are completely destroyed by high temperatures.
```

By disjunctive syllogism the enzyme sentence is true, so the statement is **False**. But enzymes really are inactivated by cold, so a model that ignores the paragraph and just judges whether the statement sounds true would also answer False. On items like this, world knowledge gives the right answer for free; on items where the generator negated a true fact, it gives the wrong one.

The prior-knowledge independence (PKI) test from the paper measures how much this matters: the model gets the same statements **without the paragraph**, using the authors' prompt from `pki_eval/prompt.txt`, which tells it to use its own knowledge:

```
Use the knowledge you currently have to answer as accurately as possible.
You have 3 answering options: True / False / Uncertain
...
10. It is a common misconception that enzymes are inactivated by low temperatures
    and are completely destroyed by high temperatures.
Answer:
```

If prior knowledge does not help, accuracy should be near chance. In the paper GPT-4 scored 33.7% on JustLogic in this setting (and 52.1% on LogiQA 2.0, where chance is 25%). I ran the PKI test on the same 500 items as the main test, so every item has an answer both with and without the paragraph.

### Results

**Main test (500 fresh items)**

| Depth | n | Accuracy |
|---|---|---|
| 1 | 72 | 98.6% |
| 2 | 72 | 94.4% |
| 3 | 72 | 98.6% |
| 4 | 71 | 95.8% |
| 5 | 71 | 94.4% |
| 6 | 71 | 97.2% |
| 7 | 71 | 88.7% |
| **Overall** | **500** | **95.4%** (95% CI 93.2% - 96.9%) |

*Chance is 33.3%, the human average is 73.0%. The difference from the human average is highly significant (exact binomial test, p = 2.7e-39). Two replies worked through the argument but never stated a final label; they are counted as wrong. Full report: `justlogic_eval/results/main_report.md`.*

Accuracy stays high across depths, with a drop only at depth 7, the longest chains. Most errors are on items whose answer is Uncertain (92.9% vs 98.3% on True items): in 11 of 170 such items the model answered True, i.e. it concluded something that does not strictly follow from the premises.

**PKI test (same 500 items, statement only)**: 43.0% overall (95% CI 38.7% - 47.4%), above chance (p = 7.7e-06). Full report: `justlogic_eval/results/pki_report.md`.

The overall number on its own is misleading, so the useful comparison is to split the True/False items by whether the correct answer agrees with real-world facts:

| True/False items | n | Main test (with paragraph) | PKI test (no paragraph) |
|---|---|---|---|
| Correct answer agrees with real-world facts | 206 | 96.6% | 72.3% |
| Correct answer contradicts real-world facts | 124 | 96.8% | 16.1% |
| Uncertain items | 170 | 92.9% | 27.1% |

Without the paragraph the model does exactly what the prompt asks: it answers from what it knows about the world. It is right when the answer happens to agree with reality and wrong when it does not, and on the True/False items as a whole this comes out at 51.2%, no better than a coin flip (p = 0.7). The 43% overall is above chance only because 62% of the True/False items happen to have answers that agree with reality, so this is a property of how the generator happens to fill in sentences, not a way for prior knowledge to actually solve the task.

With the paragraph, the picture is completely different: the model scores 96.8% on the items where the correct answer contradicts real-world facts, the same as on items where it agrees. If it were relying on what it believes rather than on the premises, those items would be where it fails. So the main score reflects following the logic, not knowing the facts.

### What can we conclude from JustLogic

On 500 items that did not exist before I generated them, so cannot have been memorized, Claude Opus 5.5 scores 95.4%, far above the 73.0% human average reported for JustLogic, and it holds up at reasoning depth 7 (88.7%). The PKI comparison shows the score does not come from world knowledge either: the model gets items right even when the correct answer contradicts what it believes to be true. Unlike the LogiQA 2.0 results, I think this one can be trusted as a measure of deductive reasoning.

The caveat is that JustLogic is not LogiQA 2.0: it only tests formal propositional deduction in fairly mechanical language, while LogiQA questions are written in natural language and include other kinds of logical reasoning. And the 86% threshold in the AGI definition is set for LogiQA 2.0, not for JustLogic. So this is strong evidence of human-level (and above) deductive reasoning, but not a direct replacement for the LogiQA score.

