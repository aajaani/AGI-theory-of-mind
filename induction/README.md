# Induction
Induction is the capacity to determine general rules and principles underlying a problem or phenomenon, based on specific observations. To test for induction, I have used the ARC-AGI-2 Public Evaluation dataset containing 120 tasks. Each task contains "train" and "test" data: demonstration and test input/output pairs constiting of grids, which each cell mapped to a specific color. The test can be considered passed if the taker picks the right grid size and the correct colors for each cell in the grid, corresponding to the right answer based on the input. ARC-AGI-2 Human testing dataset was used to establish a human baseline. Thus, full points for induction can be obtained if the model performs better than the 90th percentile. 

Hendrycks et al. (2025) used a private dataset when benchmarking for induction. The problem with using the public ARC-AGI-2 dataset is contamination, as it is possible that Anthropic's Claude Opus 5.5 model might have been trained on the data already. To try and see if the model recalls answers or applies inductive reasoning, I have applied transformations in order to disguise the original data from the evaluation dataset: randomly remapping the colors and either flipping the grid either horizontally/vertically, or applying a 180-degree rotation. 

To run the benchmark, for reasons already outlined in the project, I have used Claude Code instead of Claude API. To this end, I had Claude adapt a Python script for running the test in the ARC-AGI Benchmarking repository through Claude Code instead of API.

## Disguised data

This is an example of what data looks like before and after the transformations. To generate this output I have used the visualization tool provided in the ARC-AGI Benchmarking repo. 

<img width="498" height="479" alt="Screenshot 2026-11-16 at 19 02 50" src="https://github.com/user-attachments/assets/fcd9f3da-e8d3-4030-92ed-a62219b3f0b9" />
<img width="496" height="482" alt="Screenshot 2026-11-16 at 19 03 13" src="https://github.com/user-attachments/assets/067c097e-8227-414c-b5bc-3f7040ca9d18" />


The transformations do not alter the grid dimensions, nor do they change the nature of the problem at hand. I have kept track of the transformations applied to each task so as to observe their effect on the results.

## Results
### Original & disguised

The benchmark was run using 120 tasks from the ARC-AGI-2 Public Evaluation dataset, containing a total of 167 test pairs.

| Data      | Accuracy (task-level) | 95% CI      | Avg. tokens per task |
|-----------|----------------------:|------------:|---------------------:|
| Original  | 80.7%                 | 74.4–86.7   | 17076               |
| Disguised | 83.6%                 | 77.6–89.2   | 17637               |


| Disguise                 | n   | Original | Disguised | Gap  |
|--------------------------|----:|---------:|----------:|-----:|
| Background 0 kept        | 17  | 91.2%    | 91.2%     | +0.0 |
| Background 0 remapped    | 103 | 79.0%    | 82.4%     | −3.4 |
| Flip: mirror horizontal  | 35  | 88.1%    | 85.2%     | +2.9 |
| Flip: mirror vertical    | 36  | 65.3%    | 73.6%     | −8.3 |
| Flip: rotate 180°        | 49  | 86.7%    | 89.8%     | −3.1 |

Using one attempt at passing the test for purposes of subscription usage (pass1), the model scored 80.7% (95% confidence interval 74.4-86.7%) on the original tasks and 83.6% (77.6-89.2%) on the disguised tasks. The difference of −2.9 points (95% CI −8.8 to +2.9) is not statistically significant (p = 0.345). This can point to the model's capacity to infer rules from the pairs without recalling previous answers. The upper bound of the interval indicates that any advantage from memorisation is at most about 3 points, so the effect is quite small.

### Comparing to human baseline

131 out of the 167 test outputs were correct for the model running on pass1. The human comparison uses a per-test-input score (78.9% on the 161 inputs with human data) rather than ARC's per-task score (80.7%), because human results are recorded per test input.

| Human rule | Human avg | Model, same pairs | Participants | Model percentile | Humans at 100% |
|------------|----------:|------------------:|-------------:|-----------------:|---------------:|
| pass1      | 41.2%     | 78.9%             | 187          | 88.2%            | 4.8%           |
| pass2      | 56.0%     | 78.9%             | 187          | 75.7%            | 9.6%           |
| any        | 65.7%     | 78.9%             | 187          | 61.5%            | 24.6%          |

Using both pass1 and pass2 as human testing baseline, the model running on pass1 scores below the 90th percentile, but above the human average. That would imply **a 20% increase of the total On-the-Spot reasoning score**. Running the benchmark on pass2 would allow for a direct comparison to the pass2 human rule.

The model may be familiar with the data, since ARC-AGI is a widely used benchmark for AI models. The second iteration of tests, ARC-AGI-2, is already over a year old and has been run on most frontier models with private testing datasets; ARC Prize Foundation's testing of Claude Opus 5.5 Medium on a semi-private dataset yielded a score of 87.5% on pass2.

# Further benchmarking

ARC-AGI-2 is the benchmark the AGI definition uses for induction, but it only tests one kind of induction (grid transformations), and our version of it is public. To see whether the result holds more broadly, I ran three more benchmarks from Section 4.1 of the survey of inductive reasoning in LLMs by K. Chen et al. (2026), which lists 17 benchmarks. I chose them on four criteria: a human baseline if possible, automatic exact scoring, data or code that is publicly available, and a size that fits a Claude subscription.

To substantiate the claim about inductive reasoning, I ran three more benchmarks from the survey by K. Chen et al. (2026), more precisely List Functions (Rule, 2020), MiniSCAN (Lake et al., 2019) and InductioBench (Hua et al., 2025). These had publicly available data, and similarly to the previous ARC-AGI benchmark, I have adapted them using Claude to run without API calls directly into Claude Code. 

## List Functions

### Task

For this benchmark, a task consists of a hidden rule that has to be infered from lists of numbers taken as inputs and outputs. There are 8 example pairs of inputs and outputs, and the model has to provide the output for 8 more input lists. Below is an example for task c005, with rule "remove all but element N + 1, where N = element 1": 

```
Input: [2, 5, 3, 9]        Output: [3]
Input: [0, 7, 4]           Output: [0]
...
Input: [1, 8, 6, 2]        Output: ?      (answer: [8])
```

These rules range from simple ("remove all but element 3", "add 2 to every element") to complex ("take the largest element, append the second largest, prepend the third largest, and so on"). The tasks from c001 to c100 use digits and are described as easier, while c101–c250 use numbers from 0 to 99.

### Data and human baseline

The rules were written by Rule (2020) and were tested people on them: participants saw examples one at a time, predicted each output and were told the right answer. They averaged 45.9%. I use the version prepared by Qiu et al. (2024), 250 tasks with 8 example and 8 test pairs each, because it comes with a GPT-4 baseline in the same format (65.1% of test outputs, 39.6% of tasks fully correct). The original rule texts come from BIG-bench, which stores 32 examples per task.

### How the questions were asked

I used Qiu et al.'s plain input-output prompt in the version their code uses for Claude:

```
Generate an output corresponding to the given input. Each output is generated by applying the same function to the respective inputs.

Input: [3, 4, 1, 5, 2, 0, 8, 6, 9]
Output: [1]
... (8 example pairs)

Your input:
Input: [4, 7, 6, 3, 8]

Please format your output as follows:

Output: <Your output>
```

Qiu et al. send this once per test input, so 8 calls per task (2,000 in total). To be most cost efficient with tokens, I asked for all 8 test outputs of a task in one call ("Input 1: … Input 8: …", answered as "Output 1: … Output 8: …"), 250 calls in total. To check that this did not change the result, I also ran their exact one-call-per-input protocol on 25 random tasks.

Two scores are reported, as in Qiu et al., **raw accuracy**, the share of test outputs that are right (averaged over tasks), and **task accuracy**, the share of tasks with all test outputs right.

### Memorisation check using fresh test pairs

List Functions has been public since 2020 and is part of BIG-bench, so the model may have seen the test answers. Recolouring or flipping, as for ARC, does not work for numbers, because many rules depend on the values themselves. Instead I made **new test pairs whose answers have never been published**:

With the help of Claude I wrote each of the 250 rules as a Python function and checked each one against all 48 known examples of its task (32 from BIG-bench + 16 from Qiu et al.) All 250 reproduce every example.

For each of the 8 original test inputs I drew a random new list with the same length, the same pattern of repeated values and zeros, the same answers to the conditions the rules depend on (for example whether element 1 is larger than element 2, or whether a number named in the rule is present), the same output length, and values drawn from the task's own known inputs. No new input is one of the 48 known inputs.

Each new output was computed by the checked Python rule.

The 8 example pairs stay exactly the same, so the only difference from the original run is that the test inputs and answers are new. 1,841 of the 2,000 pairs (92%) met every requirement; for the other 147, the requirements were relaxed step by step (the level used is recorded per pair in `data/list_function_fresh_meta.json`). 12 test inputs were empty lists, which cannot be made new, and were kept as they were. The fresh set matches the original closely: average input length 6.15 vs 6.15, output length 4.89 vs 4.89, average value 23.6 vs 23.0, values below 10: 61% vs 62%.

While writing the rules I found that **17 of the BIG-bench rule texts disagree with their own examples**. For example, c023 says "insert 8 if the list length > 5, else 5" while the examples show 5 for length ≥ 5 and 8 otherwise, and c113 says "greater than" where the examples show "less than". The fresh set follows the examples, since those are what the model sees. Each correction is commented in `list_function_rules.py`.

### Generalisation check with longer lists (OOD)

Qiu et al. also provide an out-of-distribution set: the same rules and example pairs, but 6 test inputs per task that are about three times longer (17.5 numbers on average against 6.1). This tests whether a rule found from short lists is still applied correctly to long ones. Since its test pairs differ from the original ones, it is compared per task.

### Results

| Set | Tasks | Raw accuracy (95% CI) | Task accuracy (95% CI) | Output tokens per task |
|---|---:|---|---|---:|
| Original | 250 | **97.9%** [96.5, 99.1] | 94.0% [90.8, 96.8] | 554 |
| Fresh test pairs | 250 | **97.4%** [95.7, 98.8] | 93.2% [90.0, 96.0] | 564 |
| Longer lists (OOD, 6 tests per task) | 250 | **93.8%** [91.1, 96.2] | 89.6% [85.6, 93.2] | 1,072 |
| *GPT-4, IO prompting (Qiu et al.)* | 250 | *65.1%* | *39.6%* | |
| *Humans (Rule, 2020)* | | *45.9%* | | |

On the fresh test pairs the model scored 0.5 points lower (95% CI −1.8 to +0.6). Of the 2,000 matching test pairs, 1,933 were right in both runs, 25 only in the original, 15 only in the fresh run and 27 in neither (exact McNemar p = 0.154). The pairs that met every generation requirement score the same 97.4%.

On the OOD set, accuracy fell by 4.1 points per task (95% CI −6.8 to −1.7; 24 tasks worse, 9 better, sign test p = 0.014), and the model used about twice as many output tokens. The model finds the rules but it starts ot make mistakes when applying them to long lists. Nevertheless, the model did as well on the harder tasks c101–c250 (98.3%) as on c001–c100 (97.2%).

15 tasks had at least one wrong output on the original set, 17 on the fresh set and 26 on the OOD set. 7 tasks failed on all three, so the errors come from specific rules rather than chance: for example c028 ("remove element 2 if element 1 > element 2, else remove element 3"; 0/8 on both the original and fresh sets), c210 ("unique elements with the last element inserted at index M, where M is element 1"; 2/8 on both) and c014 ("remove all but elements 3 through 7"; 6/8, but 0/6 on long lists).

### What can we conclude from List Functions

Claude Opus 5.5 on medium gets 97.9% of test outputs right, significantly above both the human average (45.9%) and GPT-4 (65.1%). The score on new test pairs is the same, which can mean that the model applies induction rather than recall of the benchmark. Only one weakness was found, when applying a rule correctly to much longer inputs than it was shown.

## MiniSCAN

### Task

Each task is a small invented language. The model sees 14 examples that translate phrases of made-up words into sequences of colours, and has to translate 10 new phrases. To do this it has to work out what each word means and how words combine, for example:

```
Input: pioff                 Output: RED
Input: siun                  Output: BLUE
Input: mckieks               Output: YELLOW
Input: siun mcneilt          Output: BLUE BLUE BLUE
Input: pioff mcneilt         Output: RED RED RED
... (14 examples)
Input: mckieks mcneilt       Output: ?      (answer: YELLOW YELLOW YELLOW)
Input: mckieks voinn siun    Output: ?      (answer: YELLOW BLUE YELLOW)
```

In this task (the first of the 100), "mcneilt" means "three times" and "voinn" puts the word before it on both sides of the word after it. The test phrases combine the words in ways not shown in the examples.

### Data and human baseline

MiniSCAN is the small, human-testable version of SCAN (Lake & Baroni, 2018), which the survey lists. Lake et al. (2019) taught people one such grammar; they averaged about 80% (range about 65–88%). I use the 100 grammars of the same design prepared by Qiu et al. (2024), each with its own random made-up words, 14 example and 10 test pairs per task. GPT-4 with the same prompt type scored 61.7% of test outputs and fully solved none of the tasks (0%).

### Memorisation check with random output words

Qiu et al. also provide a version of the same 100 grammars in which the colour words are replaced by random made-up words (`scan_rand.jsonl`), for example "skaiosch skaiosch skaiosch" instead of "YELLOW YELLOW YELLOW". This removes any help from knowing what the output words mean, similar to recolouring the ARC grids.

The prompt is Qiu et al.'s MiniSCAN prompt ("Generate an output corresponding to the given input based on the following examples."), grouped in the same way as for List Functions: one call per task, 100 calls per set. An answer counts as right only if the whole word sequence matches.

### Results

| Set | Tasks | Raw accuracy | Task accuracy |
|---|---:|---:|---:|
| Colour words | 100 | **100%** (1,000/1,000) | **100%** |
| Random output words | 100 | **100%** (1,000/1,000) | **100%** |
| *GPT-4, IO prompting (Qiu et al.)* | 100 | *61.7%* | *0%* |
| *Humans (Lake et al., 2019, one grammar)* | | *about 80%* | |

I checked the perfect score: no test phrase appears among the examples of its task, no test answer appears in its prompt, and every answer matches the full expected sequence.

### What can we conclude from MiniSCAN

Even when the output words have no meaning, the model is able to learn the grammars from the examples and succefully solve the tasks. The benchmark can't show just how much the model is above human level since the test phrases are at most six words long. Also, the human comparison is approximate since Lake et al. tested a single grammar rather than these 100.

## InductionBench

### Task

Each task is a hidden function that rewrites strings of letters, for example "a becomes b when it comes after a" (`aa -> b`) or "a becomes e when it comes after d" (`da -> e`). The model sees many input-output strings and has to **write down the exact rules**, in the form `left -> right`:

```
(input: dab, output: deb)
(input: edaa, output: edeb)
(input: ee, output: ea)
... (50 to 7,800 pairs, depending on the setting)

<START>
ee -> a
da -> e
aa -> b
<END>
```

The functions come from the simplest classes of the "subregular hierarchy" used in linguistics: Input Strictly Local (ISL; a letter changes depending on the input letters before it), and Left / Right Output Strictly Local (L_OSL / R_OSL; it depends on the output letters before / after it). Settings vary the rule length k, the alphabet size and the number of rules (the upstream standard benchmark uses k = 2–4, 5–8 letters and 3–5 rules). Hua et al. (2025) report that the best models of the time did badly: on their standard benchmark, o3-mini found 29% of the rules (recall 0.29), and its rules reproduced all shown examples in only 6% of tasks (compatibility 0.06).

### How it was run

The tasks are **generated** by the benchmark's own code for every run, from a fixed seed, so they cannot have been seen in training. No separate memorisation check is needed. I used the upstream generator, prompt and scorer unchanged ([vendor/](inductionbench/vendor/)), except for two small fixes noted in the code: one import of a function that does not exist upstream, and an optional progress bar. Only the model call was replaced by Claude Code.

Three scores per task, from the upstream code:
- **recall**: share of the hidden rules found exactly,
- **precision**: share of the model's rules that are hidden rules,
- **compatibility**: 1 if the model's rules reproduce every input-output pair shown, else 0. This is the closest to "solved".

The full upstream grid would be 1,080 calls with prompts of up to about 60,000 tokens, which does not fit a subscription. I ran two smaller grids: a **main grid** of 3 function types × k = 2, 3, 4 × 5 letters × 3 rules × 5 tasks (45 calls), and a **hard grid** at the hardest corner of the upstream benchmark: 3 types × k = 3, 4 × 8 letters × 5 rules × 3 tasks (18 calls). At k = 4 with 8 letters, a prompt shows about 7,600 input-output pairs (about 60,000 tokens).

### Results

| Grid | Calls | Pairs shown | Recall | Precision | Compatibility |
|---|---:|---:|---:|---:|---:|
| Main: k = 2 / 3 / 4, 5 letters, 3 rules | 45 | 50 / 250 / 1,250 | 0.99 | 1.00 | **1.00** |
| Hard: k = 3, 8 letters, 5 rules | 9 | ~960 | 1.00 | 1.00 | **1.00** |
| Hard: k = 4, 8 letters, 5 rules | 9 | ~7,600 | 0.98 | 1.00 | **0.89** |
| *o3-mini, full standard grid (Hua et al.)* | | | *0.29* | *0.43* | *0.06* |


In one task (R_OSL, k = 4) the model found 2 of 3 hidden rules, but its rules still reproduce every example. The missed rule (`eeaa -> d`) can never apply, because the benchmark's own rule-application code always uses the shorter rule `eea -> c` first. The model gave the smaller correct rule set; this is a flaw in the generator, not a mistake by the model.

For the hard grid, the one failure (ISL, k = 4, 8 letters, 5 rules) found 4 of the 5 rules but missed a deletion rule (`bacc -> ""`), so its rules do not reproduce all examples. All L_OSL and R_OSL tasks were solved, also at k = 4.

Answers stayed short (about 750–2,100 output tokens) even with 7,600 pairs in the prompt, and each call took 8–24 seconds.

### What can we conclude from InductionBench

On tasks generated for this run, the model writes down the exact hidden rules in 62 of 63 tasks, including the hardest setting of the upstream standard benchmark, where models tested by the benchmark's authors mostly failed. The only failure came at the largest setting (k = 4, 8 letters, 5 rules). There is no human baseline, so this does not change the score under the AGI definition, but this benchmark also offers evidence that the model's capacity is of performing induction, and not just memorisation, since these tasks were generated on the spot.

The limitations are the small number of tasks per setting (3 in the hard grid, so one failure moves a setting by 0.33) and that only part of the upstream grid was run.

# What the results mean for induction

| Benchmark | Claude Opus 5.5 | Human reference | Memorisation check |
|---|---|---|---|
| ARC-AGI-2 (public evaluation, pass@1) | 80.7% of tasks (78.9% of test inputs) | 41.2% average, model at the 88.2th percentile (pass1 rule) | disguised grids: 83.6%, no difference (p = 0.34) |
| List Functions | 97.9% of test outputs | 45.9% average | fresh test pairs: 97.4%, no difference (p = 0.15) |
| List Functions, longer lists | 93.8% | – | – (generalisation: −4.1 points, p = 0.014) |
| MiniSCAN | 100% | about 80% average | random output words: 100% |
| InductionBench | 62 of 63 tasks fully solved | – | not needed: tasks generated for this run |

**Under the AGI definition**, induction is scored on ARC-AGI-2 against the 90th percentile of humans. There, the model is above the human average but just below the 90th percentile (88.2th on the pass1 rule).

Using a similar approach as in the AGI paper, based on the ARC-AGI-2 benchmark ran, induction would score above the human average but below the 90th percentile. Taking the results from the other benchmarks, the model is definitely far above human averages and older models such as GPT-4 or 03-mini. For each benchmark, the model was tested on data that it cannot exactly have seen before (color and rotation transformations for ARC-AGI, newly computed List Functions test pairs, random output words for MiniSCAN, and newly generated InductionBench tasks) and the score largely stayed the same. 

A percentile can only be computed for the ARC benchmark, as stated previously. The other benchmarks are at ceiling, therefore not much can be learned about the limitations of the model. What could be seen from List Functions is that the model started to fail when applying a rule to inputs much longer than the examples. Also the only InductionBench failure came at the largest setting.
