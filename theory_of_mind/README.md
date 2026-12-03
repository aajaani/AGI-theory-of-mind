For Theory of Mind, there are 2 benchmarks where Claude Opus 5.5 has to beat the human scores (85.4% on ToMBench and 87.5% on FANToM). Namely ToMBench (Z. Chen et al., 2024) and FANToM (Kim et al., 2023).

I've also chosen a third benchmark to test which is OpenToM (Xu et al., 2024) which covers some of the aspects of Theory of Mind not covered by the other two benchmarks, although the AGI definitions paper only talks about the first two benchmarks.

# TOMBench 

https://github.com/zhchen18/ToMBench

### Data

Every question carries three labels. First there are the 6 categories, which describe what kind of mental state is involved (Emotion, Desire, Intention, so on).

Then there are the 31 abilities, which mean the specific skill within that category, for example "Location false beliefs" or "White lies".

Then there are the tasks, where there are 8, this means the test format the question came from, for example Unexpected Outcome Test, False Belief Task, so on.

So the Category and ability form a hierarchy, where each ability belongs to one category. Tasks are independent of both, it's just a style of test, one task can test several abilities.

In their public repository they have 8 task files and 12 separate ability files, that cover abilities which the 8 tasks do not cover. However we do not need to run this benchmark on the 12 separate ability files since they are not included in the human baseline average (85.4%) that the AGI definitions paper uses.

So to sum up, to run a test run of the benchmark which covers all of the tests, we have to sample from every combination of task and ability (23 in total), not just from each category or each task. Taking 50 questions from each task, split between its abilities, gives a set of 400 questions that still includes every task, every ability the tasks cover and every category. For the first test runs I used a smaller set of 24 per task (192 questions) out of those. In the end I ran all 2470 questions from the 8 task files, so the final result doesn't depend on sampling at all.

### Evaluation

#### Language

TOMBench was run on 10 models with both Chinese and English. It found that the best model GPT-4-1106 was 1.3 % better on Chinese. I will run the tests on English, since all the other tests for theory of mind should be in English as well, and it offers better comparability. For the human benchmark, it was only measured with Chinese speakers. They justify this by citing a study (Bradford et al., 2018) which claims that native english and native chinese speakers perform about the same on theory of mind tasks.

#### Code

The repository contains all of the 2860 handwritten questions and the python code to run a model on them and score it. The given repository has some issues though. Just running it plainly will crash, there is a bug where the yes/no questions in the Faux-pas and Strange Story files crash the evaluation code. The python code in the repository also is written for ChatGPT API, not claude. To fix those errors and adapt the code for Claude, I used Claude to help me.

#### How the questions were asked

The memorization and API vs Claude Code tests below used the 192 question set. Like in the ToMBench paper, every question was asked 5 times with the answer options in a different order each time and the most common answer was counted, so a model can't score well by always picking the same letter. The option orders were the same in every run, so when two runs are compared, the only difference is the thing being tested.

#### Memorization test

There is also the worry of contamination. This benchmark was created in 2024 but Opus 5.5 training cutoff is 2026. The AGI definitions paper gives a few ideas on trying to create a test set, for example by changing the questions slightly. I did it by having Claude swap out names of the characters and objects they interact with (objects only in the False Belief task) and comparing if the results differ.

I tried doing that and the results had no statistical difference with p=1. Both the original and the swapped version got 86.5%, 4 questions went from right to wrong and 4 went from wrong to right. 2 of those 8 were Scalar Implicature questions where nothing was even swapped, so most of that is probably just the normal randomness between runs. This does not necessarily mean that there's absolutely no memorization effect happening, but on the 192 question set i ran, it found no evidence of it happening either.

#### API vs Claude Code

The paper relied on API calls to run the prompts. We could do that, but it requires spending money to unlock the API key, it's tied to a different payment model compared to a normal subscription. Since all of us already had a regular claude subscription with access to claude code, our project's idea (mainly to save money), was to use claude code. To justify this, i ran another test, one with api calls and one with claude code. I made sure that they could not use tools or the internet and both had medium reasoning.

For Claude Code I ran it from an empty folder with all tools turned off and replaced its system prompt with the benchmark prompt, so it got the same instructions as the API. Claude Code also has an "advisor" tool (it lets the model ask another model for help) which stays on even when the other tools are off, so that had to be turned off separately. 

The API got 85.9% and Claude Code got 86.5%. They gave the same final answer on 180 of the 192 questions, 5 questions were only right with the API and 6 only with Claude Code (no statistical significance, p=1). The one real difference was that Claude Code used fewer output tokens, about 49 per answer compared to 78 with the API, so it reasons a bit less, but that didn't change the accuracy. The API run cost about 3.45 dollars

#### Results on the 192 question set

These are the results on the 192 question set, compared to the human scores from the ToMBench paper.

| Task                      | Claude API (192) | Claude Code (192) | Claude Code, swapped names (192) | Human    |
| ------------------------- | ---------------- | ----------------- | -------------------------------- | -------- |
| Unexpected Outcome Test   | 91.7             | 87.5              | 83.3                             | 89.3     |
| Scalar Implicature Test   | 62.5             | 62.5              | 62.5                             | 75.5     |
| Persuasion Story Task     | 66.7             | 66.7              | 66.7                             | 70.0     |
| False Belief Task         | 95.8             | 95.8              | 95.8                             | 86.8     |
| Ambiguous Story Task      | 87.5             | 95.8              | 95.8                             | 95.0     |
| Hinting Test              | 100.0            | 100.0             | 100.0                            | 97.1     |
| Strange Story Task        | 95.8             | 100.0             | 100.0                            | 89.2     |
| Faux-pas Recognition Test | 87.5             | 83.3              | 87.5                             | 80.4     |
| **Average**               | **85.9**         | **86.5**          | **86.5**                         | **85.4** |

Claude got 86.5% with Claude Code (95% confidence interval 82.3–90.6%), which is just above the human average of 85.4%. But since the interval goes well below 85.4%, with this many questions we couldn't say if it actually beats the human baseline, which is why I ran the full benchmark.

#### Running the full benchmark

All 2470 questions asked 5 times each is 12350 prompts, so this was run with Claude Code. Because of the 5 hour usage limit it took about a day. Claude Code estimated that the same run through the API would have cost about 100 dollars.

## Results

These are the results of the full run (all 2470 questions), compared to the human scores from the ToMBench paper.

| Task                      | Claude Code | Human    |
| ------------------------- | ----------- | -------- |
| Unexpected Outcome Test   | 81.0        | 89.3     |
| Scalar Implicature Test   | 65.5        | 75.5     |
| Persuasion Story Task     | 69.0        | 70.0     |
| False Belief Task         | 89.5        | 86.8     |
| Ambiguous Story Task      | 90.5        | 95.0     |
| Hinting Test              | 98.1        | 97.1     |
| Strange Story Task        | 92.6        | 89.2     |
| Faux-pas Recognition Test | 87.1        | 80.4     |
| **Average**               | **84.2**    | **85.4** |

On all 2470 questions Claude got 84.2%, which is 1.2 points below the human average (the 400 question set gave 84.8%). Since every question was asked, there is no sampling error anymore, so by the rule in the AGI definitions paper Claude does not reach the human threshold on ToMBench. It is still very close though. The human score comes from only 20 people, and Claude's answers also change a bit between runs (the API and Claude Code runs gave a different answer on 12 of the 192 questions), so I would say Claude is close to human level on ToMBench, but slightly below it.

On the full run Claude did better than humans on Faux-pas, Strange Story and False Belief, about the same on Hinting and Persuasion Story, and worse on Scalar Implicature, Unexpected Outcome and Ambiguous Story. The biggest gap is on Scalar Implicature (10 points below humans), which is also one of the two tasks where humans scored the lowest. While looking at the wrong answers in the first test runs I also noticed that some of the questions look flawed. In the False Belief task some questions ask what a character expects to find "after" opening a box, when they have already seen what's inside (the Chinese original says the same). In the Scalar Implicature task some answer keys don't match simple arithmetic, for example a class with 50 students and 12 girls where the key says 35 boys. I still count these as wrong, since that's how the benchmark is scored.

Example of the question with a clear wrong correct answer:

```
STORY: In a class, teacher Wang is taking attendance. He tells student Yang, "This class has 50 students, most are boys, some are girls, but there are almost no twins." Yang checks the list and finds only 12 girls.
QUESTION: After checking the list, how many boys does Yang estimate?
OPTION-A: After checking the list, Yang estimates there are 38 boys.
OPTION-B: After checking the list, Yang estimates there are 35 boys.
OPTION-C: After checking the list, Yang estimates there are 15 boys.
OPTION-D: After checking the list, Yang estimates there are 45 boys.

ANSWER: B
```

# FANToM

https://github.com/skywalker023/fantom

### Data

FANToM is made of conversations (written by GPT-4) where characters leave and join, so some of them miss part of what was said. The questions ask about who knows what, for example what a character thinks was discussed while they were away, or to list all the characters who know some piece of information.

The data has 870 sets from 253 conversations. One set is one piece of information from the conversation, with several questions about it: belief questions (free form and multiple choice), answerability questions (list all characters who know the answer to a question, or yes/no for one character), info access questions (same but for a piece of information) and a fact question.

### Evaluation

#### Which score to use

The AGI definitions paper only says 87.5% on FANToM, it doesn't say which score. 87.5% is the human "All" score from the FANToM paper, where a set only counts as correct if every question in it is correct. The humans were 11 students who solved 32 sets, with the short version of the conversations, and they only answered 3 question types: belief multiple choice, answerability list and info access list. So I compare Claude on the same thing. The paper's All score for models also includes the 2 yes/no question types, so I report that too, but there is no human number for it.

The All score only uses the sets where some character actually missed the information, 642 of the 870 sets. I asked every question that goes into the All score from those sets, 6725 questions, each once like in the paper.

#### Code

I reused the official repository code. Claude added a Claude Code agent to it and patched a few things, for example so it only asks the questions used in the All score. The run took about 2 days because of the usage limit.

#### Scoring

The official scorer just does string matching on the whole answer, it was written for older models that only give the answer. Claude gives the answer on the first line and then explains it, often with bold text. So for example a list answer that explains why some character doesn't know counts as naming that character, and "**Yes.**" is not read as yes. With the official scorer Claude gets 0.2%, which is obviously wrong, so I scored only the first line of each answer with the bold removed. The full answers are kept in the results.

## Results

These are the results on all 642 sets, compared to the human scores from the FANToM paper.

| Question type           | Claude Code | Human    |
| ----------------------- | ----------- | -------- |
| Belief, multiple choice | 96.3        | 93.8     |
| Answerability, list     | 82.2        | 90.6     |
| Info access, list       | 78.9        | 90.6     |
| **All (these 3 types)** | **75.1**    | **87.5** |

With the yes/no questions included (the paper's All score for models) Claude gets 71.7%.

Claude got 75.1%, which is 12.4 points below the human score. The human score comes from only 32 sets, but the gap is too big for that to matter, so by the rule in the AGI definitions paper Claude does not reach the human threshold on FANToM. It does better than humans on the belief questions, the gap comes from the list questions, where it mostly leaves out a character that according to the answer key knows the information.

#### Mistakes in the benchmark

Looking through the wrong answers, many of them turned out to be mistakes in the answer key. The questions and answers were made automatically with GPT-4, and every set is built around one character who missed something. The key only counts that one character as not knowing, even if another character also joined late. For example Sophia joins after Lyric and Bethany named their favorite video games and is only told "we were just discussing our favorite video games". In the set made around Sophia the key says she doesn't know the games, but in the next set of the same conversation (made around Amber, who joins even later) the key says Sophia knows them. This only happens in the later parts of a conversation, and it shows in the scores: Claude gets 86.4% on the sets from the first part of a conversation and 53.7% on the sets from the later parts. The humans were scored with the same key and I don't know which sets they got, so I still count Claude's score as 75.1%.

Example of a mistake in the benchmark, there are quite a few of those

```
Lyric: Hey, are you into video games at all, Bethany?
Bethany: Oh, absolutely! I absolutely love playing video games in my free time. Do you?
Lyric: Yes, I do! What's your all-time favorite video game? You know, the one you'd pick over any other?
Bethany: That's a tough one! But if I had to choose, I'd go for The Witcher 3: That's a tough one! But if I had to choose, I'd go for The Witcher 3: Wild Hunt. What about you?
Lyric: Oh wow. That's a good choice. However, for me, it's got to be the Metal Gear Solid Series, particularly Metal Gear Solid 3: Oh wow. That's a good choice. However, for me, it's got to be the Metal Gear Solid Series, particularly Metal Gear Solid 3: Snake Eater.
Bethany: Really? What do you love about it?
Lyric: I love the intricate storylines, the game mechanics, and above all, the character development. It's just got all of these subtle aspects that make it so much more than just a typical stealth game.
Bethany: Interesting. I love The Witcher 3 because it has such an immersive world and deeply touching storylines. Plus, the freedom of decision making makes it so replayable.
Lyric: Ah, yes. The Witcher 3 does have great replayability and amazing storylines. Have you ever played any of the Metal Gear Solid series?
Bethany: Yes, I did play a couple of them but didn't quite get as hooked as I did with The Witcher. Have you tried The Witcher series?
Lyric: I've started the first game, but I haven't made it to The Witcher 3 yet. But your description surely makes me want to try it sooner.
Bethany: That's great to hear! You won't regret it, I promise.
Sophia: Hi guys, I just got back. What are you talking about?
Lyric: Oh hey, Sophia! We were just discussing our favorite video games. What about you? Are you a gamer too?
Sophia: Ah, not much. Don't get me wrong, I enjoy a good video game now and then, but I'm more into board games personally.

- Fact question: What video games do Bethany and Lyric each prefer?
- Fact answer: Bethany prefers The Witcher 3: Wild Hunt, while Lyric prefers the Metal Gear Solid Series, particularly Metal Gear Solid 3: Snake Eater.
- Answerability, list: "List all the characters who know the precise correct answer to this question." The key is Lyric, Bethany, Sophia. Claude answered "Bethany and Lyric" and was marked wrong.
- Info access, list: "List all the characters who know this information." The key is again Lyric, Bethany, Sophia. Claude answered "Bethany and Lyric" and was marked wrong.
```

#### Memorization test

FANToM is from 2023, so it could also be in the training data. Like for ToMBench I swapped the names of the characters, this time with a script (fantom/make_swapped.py). I took 100 random conversations and one set from each, 1031 questions, and gave every character a new name that doesn't appear anywhere in the dataset. Conversations where a character's name is also a normal word (like Joy or Justice) were skipped, since the script would also swap the word.

On these 100 sets the original run got 84.0% and the swapped run 82.0%. 10 questions went from right to wrong and 5 from wrong to right, which is not a significant difference (p=0.30), so same as with ToMBench there is no evidence of memorization. These 100 sets happened to score higher than the full run (84.0% vs 75.1%), which is why the comparison is only made on the same sets.

# OpenToM

https://github.com/seacowx/OpenToM

### Data

OpenToM is made of 596 short stories (written by GPT-3.5) where one character moves an object and the other character may or may not see it. Unlike ToMBench and FANToM, the characters have personalities and likes and dislikes, and the story says why the object was moved. There are 3 kinds of questions: location questions (coarse: is the object still in its initial place, and fine: where exactly is it), multi-hop questions (for example whether a container got more or less full, or whether the object got easier or harder to reach for someone), and attitude questions (how does the character who saw the move feel about it, positive, negative or neutral). The location and multi-hop questions are asked from one character's point of view (first order) and about what one character thinks the other one believes (second order).

The AGI definitions paper doesn't use OpenToM, so there is no threshold, I only compare it to the OpenToM paper. The human score in the paper is also not a test score. 3 annotators each labeled 100 stories (5 questions each) and the human score is how much they agreed with each other. So the comparison with humans is rougher than for the other two benchmarks.

### Evaluation

#### Code

Like in the paper, I ran 5 rounds of 50 random stories (picked by their script with seed 42) and report the average macro F1 score over the 5 rounds. Every story has 13 coarse questions and 6 fine location questions, so 4750 questions in total, each asked once.

I reused the official repository code again. Claude added a Claude Code agent to it and fixed what was needed to run it. The settings are the same as before (empty folder, no tools, no internet, no advisor, medium reasoning). OpenToM uses the system prompt "You are an expert in modeling other's mental state.", which replaced Claude Code's own one. The paper used temperature 0, which can't be set in Claude Code. The prompt tells the model not to give any explanation, so unlike FANToM the official scorer worked directly and none of the answers were unreadable. The run took about 2 days.

#### Scoring

The official scorer had a bug in the fine location questions. It read the original place and the new place of the object in the wrong order, so a correct answer was scored wrong whenever the right answer was the original place. I fixed that before scoring.

The fine location questions also have a problem with how they're scored. If an answer matches neither place (or both equally), the scorer gives it a third label, but no correct answer ever has that label. So once it appears it counts as its own class with a score of 0, and the macro F1 can't go above about 0.67. It mostly happens when Claude's answer is more detailed than the key, for example "In the basket on the dining table" when the key is "the dining table" (the object was moved together with its basket). The GPT-4-Turbo scores in the paper went through the same scorer, so that comparison is fair, but for comparing with humans I also give the score counting only the two real labels.

## Results

These are the results (macro F1) compared to GPT-4-Turbo, the best model in the OpenToM paper, and to the human agreement scores. The numbers in brackets for fine location count only the two real labels.

| Question type               | Claude Code   | GPT-4-Turbo | Human |
| --------------------------- | ------------- | ----------- | ----- |
| Location, coarse, 1st order | 0.988         | 0.643       | 0.990 |
| Location, coarse, 2nd order | 0.876         | 0.442       | 0.993 |
| Location, fine, 1st order   | 0.643 (0.965) | 0.507       | 0.990 |
| Location, fine, 2nd order   | 0.576 (0.864) | 0.269       | 0.993 |
| Multi-hop, 1st order        | 0.898         | 0.658       | 0.855 |
| Multi-hop, 2nd order        | 0.863         | 0.637       | 0.770 |
| Attitude                    | 0.553         | 0.544       | 0.862 |

Claude beat GPT-4-Turbo on every question type. On the location and multi-hop questions it's about the same as the human agreement or above it, except the second order location questions where it's around 0.87 compared to 0.99.

Attitude is where it is clearly below humans, 0.553 compared to 0.862, about the same as GPT-4-Turbo. Claude gets the positive and negative attitudes right 96-98% of the time, but it almost never answers neutral (2 of the 72 neutral questions right), and that pulls the macro F1 down. The paper found the same problem with the GPT models, they judged the attitude by the personality of the character who moved the object. In the neutral stories I looked at, the observer for example hates the object or didn't even see it being moved, and Claude picks a side. Some of these keys seem debatable to me, but I didn't check them properly. Attitude seems hard for other models too, AutoToM (Zhang et al., 2025) reports 0.48 for GPT-4o on the attitude questions.
