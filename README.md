# Masai School | Reading the comments behind NPS

At Masai, I used Python, spaCy, regular expressions and pandas to analyse free-text Net Promoter Score feedback. Reviewing responses by theme and tone helped the team identify recurring issues. I reported **19+ staff hours saved per month** on manual analysis. [Historical project description](https://github.com/ShinyDhar/Portfolio/blob/main/ShinyDhar_Portfolio.jsx)

[Read the executed case study](Feedback.ipynb) · [Inspect the 17-field survey](data/semester.csv) · [Check the labour calculations](results/time_scenarios.csv)

> **Data note** · The original responses and time logs are confidential. This reconstruction uses 2,400 synthetic semester records and new text models. Findings below describe the example. Course ratings cannot recover NPS, and the workload scenarios cannot verify the original saving.

## What should reviewers see?

A learner writes *“I felt comfortable asking for help. The grading seemed unfair.”* The classifier scores the comment as positive enough to skip. The course lead could miss a grading dispute.

**Pilot suggested tags while keeping every comment visible.** The selective review policy sent 426 of 480 test comments to staff but still missed 13 assessment concerns and five support concerns.

| Question | Evidence from the notebook | Decision |
| --- | --- | --- |
| Can one theme per comment work? | 1,347 comments span several themes. Pace and practice appear together 460 times. | Let a reviewer assign several owners. |
| Would low ratings catch most problems? | Ratings of 1 or 2 capture 398 of 1,272 concerns. Another 438 appear alongside ratings of 4 or 5. | Read the text even when scores are high. |
| Do marks explain complaints? | Concern rates are 51.5% in the lowest mark band and 52.7% in the highest. | Leave marks out of the review model. |
| Can a rating safeguard repair the queue? | Adding all ratings of 3 or below leaves two concerns unread and saves only 31 reads. | Test faster tagging before reducing coverage. |

## What the model learned

| Task | Training majority baseline, macro F1 | Selected model, macro F1 | Test observations |
|---|---:|---:|---|
| Tag one or more themes | 0.166 | 0.881 | Recall for assessment was only 0.645 despite strong performance on pace. |
| Classify positive, negative or mixed tone | 0.213 | 0.582 | The model tagged 42 of 115 negative comments as positive. |

The pipeline compares word and character TF–IDF features with logistic regression. The training, development and test sets use distinct clause libraries. The models see only comment text after removing the course code. The test set includes typos and repeated phrases. An exploratory keyword list achieved 0.949 theme macro F1 after exposure to the example vocabulary. Test it on fresh responses before choosing a tool.

### What staff would see

![Counts of suggested tags in the review queue and negative clauses by theme on 480 simulated test comments](results/workload.png)

Blue counts suggested tags on comments sent for review. Orange counts negative clauses for each theme in **all** test comments. One comment can mention multiple topics. A large queue can reflect praise, mixed tone, misclassification or audit workload. It cannot by itself establish how often learners encounter a problem.

## How the work relates to 19+ staff hours saved monthly

**Independent feasibility calculation.** Let *N* be monthly comments, *b* the seconds to read and tag one manually, *r* the fraction reviewed with assistance including audits, *a* the seconds per assisted review including corrections, and *h* fixed monthly staff hours for monitoring and reporting.

    Net hours saved = N × (b − r × a) / 3,600 − h

For illustration, suppose a team receives 2,400 comments per month, takes 45 seconds each manually and spends two hours on monthly oversight. The manual baseline is 30 hours. To save at least 19 hours with full coverage, staff have nine hours left to read and correct suggestions, or **13.5 seconds per comment**. This is a required speed under assumed conditions. No timing study was available.

| Illustrative workflow | Assisted staff hours | Net hours saved |
|---|---:|---:|
| Read all, 10 seconds each plus overhead | 8.67 | 21.33 |
| Read all, 15 seconds each plus overhead | 12.00 | 18.00 |
| Read all, 30 seconds each plus overhead | 22.00 | 8.00 |
| Review 88.75%, 60 seconds each plus overhead | 37.50 | −7.50 |

At 15 seconds, full coverage falls short of 19 hours. At one minute per queued comment, triage actually adds work. This sensitivity is why counting automatically tagged rows alone is inadequate evidence of savings.

**Validation plan.** Compare equal-sized batches matched on language, length and issue mix. Rotate reviewers across manual and assisted conditions using different comments to reduce recall effects. Log reading, corrections, audit and reporting time. Have independent reviewers adjudicate missed concerns and incorrect routing, including a random sample of deferred comments. Report paired differences in time and coverage across batches with uncertainty. Pause any rollout that compromises the agreed quality requirements. Never use these synthetic results to rank trainers or evaluate students.

## Data contract

The semester file contains one row per learner. The separate labels file keeps reference annotations out of the 17 survey fields.

| Fields | Meaning |
|---|---|
| UserID, Gender, Years_of_Experience | Fictional ID, sample category and simulated years from 0 to 15. |
| AP Test marks, TC001 marks, TC005 marks, DS201 marks, CS marks | Simulated integer marks from 0 to 100. |
| Feedback for the semester | A course code and one to three generated clauses. |
| Rating TC001, Rating TC005, Rating DS201, Rating CS | Course ratings from 1 to 5. |
| Rating Trainer TC001, Rating Trainer TC005, Rating Trainer DS201, Rating Trainer CS | Trainer ratings from 1 to 5. |

[Labels](data/labels.csv) are stored separately by ID. They record the split, overall tone, four theme indicators and four negative-clause indicators. These are generator labels before spelling noise. The model never uses the negative-clause indicators, ratings or marks as predictors. For real evaluation, independent human annotations would need to cover neutral, ambiguous, multilingual and urgent comments as well.

## Reproduce locally

Download the full repository and keep the folders together. The notebook includes all executed results. With Python 3.10 and the packages installed, it runs offline using the bundled files. From the project root run the commands below, then choose **Restart Kernel and Run All Cells** in JupyterLab.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python -m jupyterlab Feedback.ipynb
```

Optionally run `python generate.py` to recreate the bundled CSVs. The [generator](generate.py) uses seed 816 and the [clause library](clauses.txt). The [routing code](triage.py) uses seed 79 for audits. The [tests](test_feedback.py) check exact regeneration, schema, split isolation, text-only features, routing and the labour formula. No API key or private dataset is required.
