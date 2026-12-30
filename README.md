# Which student comments need a second look?

**Masai School · Student feedback analytics · Synthetic reconstruction**

[Read the executed notebook](Feedback.ipynb) · [Inspect the generated records](data/semester.csv) · [Check the labour calculations](results/time_scenarios.csv)

A student writes *“I felt comfortable asking for help. The grading seemed unfair.”* An automated system could misread the positive opening and bury the complaint. That happened in this simulation. The practical question is whether a course team should let the model decide what to skip or use it to suggest tags as they read.

**Recommendation — pilot suggested tags with a human reading every comment.** In a test of 480 synthetic comments, a selective review policy sent 426 to staff and still missed 18 of the 254 comments containing criticism. The small reduction in reading volume gives little room for extra checking time.

## What the model learned

| Task | Training majority baseline, macro F1 | Selected model, macro F1 | Test observations |
|---|---:|---:|---|
| Tag one or more themes | 0.166 | 0.881 | Recall for assessment was only 0.645 despite strong performance on pace. |
| Classify positive, negative or mixed tone | 0.213 | 0.582 | The model tagged 42 of 115 negative comments as positive. |

The pipeline compares word and character TF–IDF features with logistic regression. The training, development and test sets use distinct clause libraries. The models see only comment text after removing the course code. The test set includes typos and repeated phrases. These scores describe the generator and cannot establish performance with real students.

### What staff would see

![Counts of suggested tags in the review queue and negative clauses by theme on 480 simulated test comments](results/workload.png)

Blue counts suggested tags on comments sent for review. Orange counts negative clauses for each theme in **all** test comments. One comment can mention multiple topics. A large queue can reflect praise, mixed tone, misclassification or audit workload. It cannot by itself establish how often learners encounter a problem.

## How the work relates to 19+ staff hours saved monthly

**Historical context.** Shiny Dhar reports saving 19+ staff hours per month analysing free-text NPS responses at Masai using Python, spaCy, pandas and regular expressions. See the [public project description](https://github.com/ShinyDhar/Portfolio/blob/main/ShinyDhar_Portfolio.jsx). The original comments, production code and time logs remain outside this repository. The notebook reconstructs the decision using new models and synthetic semester feedback. The schema lacks an NPS recommendation score, so there is no NPS estimate.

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

All sentences were written for the simulation. No historical learner data or comments were used. The generated semester file has **2,400 rows and 17 fields**. The volume, scales and distributions are illustrative assumptions.

| Fields | Meaning |
|---|---|
| UserID, Gender, Years_of_Experience | Fictional ID, sample category and simulated years from 0 to 15. |
| AP Test marks, TC001 marks, TC005 marks, DS201 marks, CS marks | Simulated integer marks from 0 to 100. |
| Feedback for the semester | A course code and one to three generated clauses. |
| Rating TC001, Rating TC005, Rating DS201, Rating CS | Course ratings from 1 to 5. |
| Rating Trainer TC001, Rating Trainer TC005, Rating Trainer DS201, Rating Trainer CS | Trainer ratings from 1 to 5. |

[Labels](data/labels.csv) are stored separately by ID. They record the split, overall tone, four theme indicators and four negative-clause indicators. These are generator labels before spelling noise. The model never uses the negative-clause indicators, ratings or marks as predictors. For real evaluation, independent human annotations would need to cover neutral, ambiguous, multilingual and urgent comments as well.

## Reproduce locally

Use Python 3.10 in a clean virtual environment. From the repository root, run the commands below and choose **Restart Kernel and Run All Cells** in JupyterLab.

```bash
python -m pip install -r requirements.txt
python generate.py
python -m unittest -v
python -m jupyterlab Feedback.ipynb
```

The [generator](generate.py) uses seed 816 and the [clause library](clauses.txt). The [routing code](triage.py) uses seed 79 for audits. The [tests](test_feedback.py) check exact regeneration, schema, split isolation, text-only features, routing and the labour formula. No API key or private dataset is required.
