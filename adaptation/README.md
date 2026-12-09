# Adaptation

Adaptation is the ability to find a new rule from simple feedback and to drop it when the rule changes without warning. To get the 1% for adaptation in [A Definition of AGI](https://www.agidefinition.ai/), a model has to make fewer than 15 Total Errors on the 64-card Wisconsin Card Sorting Test (WCST-64; Grant & Berg, 1948). I use the text version of the test described by Hao et al. (2025). The model is Claude Opus 5.5 with medium effort, run through Claude Code with every tool turned off.

The results come from two versions of the test, the standard WCST and an abstract version, 25 runs each, in which every request went to Opus 5.5.

## Benchmark

**Standard WCST-64.** Four key cards start four piles: one red triangle, two green stars, three yellow crosses and four blue circles. The 64 response cards are every colour × shape × number combination, each shown once, in a new random order for every run. On each trial the model sees one card and answers with a pile number. The program only says "Correct" or "Incorrect". After 10 correct answers in a row, the sorting rule changes without warning, in the order colour → shape → number → colour …. A run is one conversation of 64 turns: each turn gives the feedback for the last card and shows the next one.

**Abstract version (memorization check).** There is no public answer key to memorise, but the WCST is one of the best-known tests in psychology, so the model has surely read about it. The abstract version keeps the structure but changes every surface detail and removes two regularities of the standard test:

- *New features.* The tiles have a pattern (striped, dotted, checked, plain), a symbol (hexagon, crescent, spiral, arrow) and a size (tiny, small, large, huge), and go to trays A–D. The feedback is "Yes" or "No". No WCST words appear in the prompt.
- *No count.* Size replaces the number of shapes, and the trays have letters. In the standard test, "two stars" go to pile 2, so the number feature lines up with the pile names; here no feature does.
- *Unpredictable rule changes.* The rule order is shuffled for every run, and the rule changes after 8–12 correct answers (drawn per category) instead of always 10. The moment of the change therefore cannot be learned.

| | Standard | Abstract |
|---|---|---|
| Features | colour, shape, number | pattern, symbol, size |
| Piles | 1–4 | trays A–D |
| Feedback | Correct / Incorrect | Yes / No |
| Rule changes after | 10 correct | 8–12 correct |
| Rule order | fixed | shuffled |

Each version was run 25 times (seeds 1–25). The same seed gives the same card order in both versions, so runs can be compared pairwise by seed.

## Scoring

[wcst.py](wcst.py) scores each run with the measures of Hao et al. (2025):

- Total Errors, split into perseverative errors (the chosen pile matches the previous rule) and other errors.
- Categories completed and trials to the first category.
- Conceptual level responses: the % of trials inside a run of three or more correct answers.
- Failure to maintain set: an error after five or more correct answers in a row.

A reply counts as the last pile name in it, and a reply without one counts as an error.

As a check of the task and the scoring, I ran simulated agents through the same prompts ([agents.py](agents.py)):

- An optimal rule-tracker, which can only find a new rule by making an error, makes 7.6 errors on the standard version and 7.2 on the abstract one (range 5–10). The two versions are equally hard for a player that only follows the feedback.
- An agent that never switches makes about 41 errors, and random guessing about 48–49.

32 automated tests ([tests/test_wcst.py](tests/test_wcst.py)) cover the deck, the rule changes, the scoring, the answer parsing, the Claude Code calls, and that the abstract prompt contains no WCST words.

Statistics: a one-sided Wilcoxon signed-rank test of whether median Total Errors is below 15, with the pass rate and a 95% Wilson confidence interval. The two versions are compared with a paired Wilcoxon test on the same seeds, a Mann-Whitney U test and an equivalence test (TOST) with a margin of ±3 errors.

## How to run

```
python -m venv .venv                    # once, in the repository root
.venv\Scripts\pip install -r adaptation\requirements.txt
cd adaptation
python -m pytest -q
python run_wcst.py --variant standard --runs 25 --backend cli --suffix opusonly
python run_wcst.py --variant abstract --runs 25 --backend cli
python extra_analysis.py
```

`--backend cli` needs the `claude` command (Claude Code 2.1.280 or newer for Opus 5.5) logged in to a Claude subscription, or `CLAUDE_BIN` pointing to it. Each trial is one `claude -p` call that continues the run's conversation. The calls are made from an empty folder with tools, MCP servers, settings files, customisations (`--safe-mode`) and the advisor tool off, with the task prompt as the system prompt. Claude Code's own background requests are switched off or sent to Opus 5.5, and a trial that reports any model other than Opus 5.5 is thrown away. Re-running a command continues where it stopped, for example after hitting a usage limit; a run that was interrupted is redone from the start. Without `--backend cli`, the runs use the API (needs `ANTHROPIC_API_KEY`).

[extra_analysis.py](extra_analysis.py) writes [results/summary.md](results/summary.md), prints the full analysis (saved in [results/extra_analysis_output.txt](results/extra_analysis_output.txt)) and draws the figure. `python analyze.py` writes [results/per_run.csv](results/per_run.csv).

## Results

All 50 runs were done with Claude Opus 5.5 (medium effort, Claude Code, no tools), and the usage logs list only Opus 5.5 on every trial. No run was refused, and no reply was invalid.

| Version | Runs | Total Errors, mean (SD) | Median | Range | Runs with < 15 errors | 95% CI (Wilson) |
|---|---|---|---|---|---|---|
| **Standard** | 25 | **4.36** (1.15) | 5 | 2–6 | **25/25** | 87–100% |
| **Abstract** | 25 | **6.24** (0.72) | 6 | 5–7 | **25/25** | 87–100% |

![Total Errors per run](figures/total_errors.png)

*Each dot is one run, and the black bars are medians. The dashed line is the criterion of fewer than 15 errors. The dotted line is the simulated optimal rule-tracker on the standard version.*

Every run in both versions made fewer than 15 errors (one-sided Wilcoxon, both *p* < .001), so Claude Opus 5.5 earns the 1% for adaptation. There were no failures to maintain set. Most errors were the one error that reveals each unannounced rule change, which no player can avoid. Details are in [results/summary.md](results/summary.md).

**Memorization check.** The abstract version cost 1.9 more errors per run:

- Paired by seed: Wilcoxon *W* = 0, *p* < .001.
- Unpaired: Mann-Whitney *U* = 56, *p* < .001, rank-biserial *r* = −.82.
- The mean difference of 1.88 errors (90% CI 1.42–2.34) is inside the ±3-error equivalence margin (TOST *p* < .001), and it does not change the pass.

**Where the extra errors come from.** Claude used two regularities of the standard test:

- *The first rule.* In the standard version Claude's first answer was the colour pile in 22 of the 25 runs ("Start with color: red → pile 1"), and colour is also the first rule. It made 0.12 errors before finishing the first category, compared with 0.72 in the abstract version.
- *The 10-trial rule changes.* In the standard version Claude sometimes switched rules right after the 10th correct answer, before any error. This happened on 13 of the 87 rule changes (15%) where the old and the new rule point to different piles. In the abstract version, where the run length varies, it happened on 0 of 91 (Fisher's exact *p* < .001).

After the first category, the abstract version cost 5.52 errors against 4.24 in the standard (paired Wilcoxon *p* < .001). Without these two shortcuts, Claude behaves like a player that only follows the feedback: about one error per rule change (5.20 perseverative errors, with about 5 rule changes per run) and about one more error per run. That is still below the simulated optimal agent (7.2). Claude never named the test in either version.

**Limitations.**

- *Several changes at once.* The abstract version changes several things together, so the extra errors cannot be pinned on a single change.
- *Human norms.* These exist only for the standard WCST-64, so the criterion of fewer than 15 errors is borrowed for the abstract version.
- *Claude Code instead of the API.* Claude Code gives no thinking summaries, so only the replies could be studied.
- *The last rule stays after six categories.* In the standard version the rule stays the same after all six categories are done. Switching away from it cost 2 errors in 2 runs. This makes the test slightly harder, not easier.
- *The advisor tool.* The runs were made before the advisor tool was explicitly switched off in [run_wcst.py](run_wcst.py). The usage logs list only Opus 5.5 on every trial, so no other model was consulted.
- *Run count and settings.* 25 runs per version, at medium effort only.

## Files

- `results/standard_medium_cli_opusonly/` and `results/abstract_medium_cli/`: one `run_<seed>.json` per run, with every card, reply, score and the token use per trial.
- `results/summary.md`, `results/per_run.csv`, `results/*_output.txt`: the analysis output.
- `figures/total_errors.png`: the figure above.
- [wcst.py](wcst.py) also contains a relabelled version of the test (`--variant relabelled`), which is not part of these results.

## References

Grant, D. A., & Berg, E. A. (1948). A behavioral analysis of degree of reinforcement and ease of shifting to new responses in a Weigl-type card-sorting problem. *Journal of Experimental Psychology, 38*(4), 404–411. https://doi.org/10.1037/h0059831

Hao, G., Alexandre, F., & Yu, S. (2025). *Visual large language models exhibit human-level cognitive flexibility in the Wisconsin Card Sorting Test* (arXiv:2505.22112). https://doi.org/10.48550/arXiv.2505.22112

Hendrycks, D., et al. (2025). *A definition of AGI* (arXiv:2510.18212). https://doi.org/10.48550/arXiv.2510.18212
