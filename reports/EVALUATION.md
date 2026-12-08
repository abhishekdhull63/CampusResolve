# CampusResolve evaluation

Both pipelines fit the same 512 synthetic tickets. The next 128 tickets served as validation. The primary held-out test contains 160 tickets, 40 per class. The routing development set contains 24 separate cases. The final challenge contains 44 separately drafted cases.

| Model | Validation macro F1 | Held-out accuracy | Held-out macro F1 |
| --- | ---: | ---: | ---: |
| Multinomial Naive Bayes | 0.7828 | 88.125% | 0.8816 |
| Logistic Regression | 0.7917 | 86.250% | 0.8635 |

Logistic Regression won on validation macro F1 and remains the selected model. Naive Bayes scored higher on the held-out test. The model and thresholds were fixed before predicting either final set.

## Held-out confusion matrices

Each row is a true category and each column is a predicted category. These are raw four-class predictions before the review rule.

### Multinomial Naive Bayes

| Actual / predicted | Academics | Administration | Hostel | Technical Support |
| --- | ---: | ---: | ---: | ---: |
| Academics | 34 | 1 | 5 | 0 |
| Administration | 3 | 35 | 1 | 1 |
| Hostel | 2 | 0 | 36 | 2 |
| Technical Support | 1 | 2 | 1 | 36 |

### Logistic Regression

| Actual / predicted | Academics | Administration | Hostel | Technical Support |
| --- | ---: | ---: | ---: | ---: |
| Academics | 34 | 1 | 5 | 0 |
| Administration | 5 | 33 | 1 | 1 |
| Hostel | 2 | 0 | 36 | 2 |
| Technical Support | 2 | 1 | 2 | 35 |

## Held-out category metrics

| Model | Category | Precision | Recall | F1 | Support |
| --- | --- | ---: | ---: | ---: | ---: |
| Multinomial Naive Bayes | Academics | 0.850 | 0.850 | 0.850 | 40 |
| Multinomial Naive Bayes | Administration | 0.921 | 0.875 | 0.897 | 40 |
| Multinomial Naive Bayes | Hostel | 0.837 | 0.900 | 0.867 | 40 |
| Multinomial Naive Bayes | Technical Support | 0.923 | 0.900 | 0.911 | 40 |
| Logistic Regression | Academics | 0.791 | 0.850 | 0.819 | 40 |
| Logistic Regression | Administration | 0.943 | 0.825 | 0.880 | 40 |
| Logistic Regression | Hostel | 0.818 | 0.900 | 0.857 | 40 |
| Logistic Regression | Technical Support | 0.921 | 0.875 | 0.897 | 40 |

## Confidence and routing

The deployed rule requires at least three distinct words, a top model score of 0.40, a 0.20 gap to the runner-up, and 40% of the distinct words in the fitted vocabulary. These values are lower bounds. The 200 combinations in the grid include 0.70 confidence and a 0.15 margin. Selection maximises the average of two rates. The first is validation (correct automatic routes minus wrong automatic routes) divided by all validation tickets. The second is recall for review on the development set. Exact ties prefer fewer wrong validation routes, then more detected development cases, then more correct automatic routes and stricter thresholds. The selected policy auto-routed 60 correctly and 2 incorrectly on validation and caught 22 of 24 development review cases.

| Evaluation slice | Automatic / total (coverage) | Correct / automatic (accuracy) | Review detected / expected |
| --- | ---: | ---: | ---: |
| Primary test | 83/160 (51.9%) | 80/83 (96.4%) | — |
| Challenge overall | 15/44 (34.1%) | 9/15 (60.0%) | 19/24 |
| Challenge clear | 10/20 (50.0%) | 9/10 (90.0%) | — |
| Challenge ambiguous | 3/12 (25.0%) | 0/3 (0.0%) | 9/12 |
| Challenge irrelevant | 2/12 (16.7%) | 0/2 (0.0%) | 10/12 |

Automatic coverage uses all requests in each row as its denominator. Accuracy among automatic routes penalises any automatic assignment for a case expected to go to review. The test set contains only in-scope tickets, so its coverage is a measure of how often the rule accepts a valid department request.

The challenge had six incorrect automatic routes. The model followed “warden” and “key” on a deposit refund and routed it to Hostel. It confidently routed a mixed timetable and dining complaint to Hostel and interpreted a driving licence correction as Administration. An additional exploratory prompt after evaluation, “The student thing isn't right. Can someone check?”, went to Technical Support at 46.6% despite vague intent. No thresholds were changed in response to these results.

## Three actual mistakes from the primary test

### academics-21-4

> Is the Tuesday drawing workshop in room 210 or the seminar block?

**Expected:** Academics. **Predicted:** Hostel. **Model confidence:** 50.2%. **Routing outcome:** Hostel.

The strongest features include “room” and “block”. The model picked up on location words and missed that the student was asking where a taught workshop meets.

**Possible improvement.** Add more faculty timetable and venue questions, especially ones framed around room and building names.

### technical-29-3

> The warden accepted my leave, but the application tracker returns a server error

**Expected:** Technical Support. **Predicted:** Hostel. **Model confidence:** 33.1%. **Routing outcome:** Manual Review.

The model gave weight to “the warden” and “leave”. Those describe the original request, while the current issue is a server error.

**Possible improvement.** Collect paired cases in which an approved residence request is followed by a software failure.

### administration-20-4

> Water ruined my final semester grade card, so I need an officially reissued copy.

**Expected:** Administration. **Predicted:** Academics. **Model confidence:** 50.8%. **Routing outcome:** Academics.

The text mentions a final semester grade. The model leaned on “grade”, “final” and “semester” and underweighted the request for a reissued official document.

**Possible improvement.** Collect document replacement requests that mention grades without asking for a change to the result.

## Limits and reproducibility

These are separate synthetic evaluation sets written with shared authorship. A high automatic-routing accuracy on the primary test gives no estimate of performance on actual university traffic. The small challenge shows several ways the review rule can fail, and its observed rates are sensitive to a handful of cases. Probabilities have not been calibrated. Word-feature contributions describe what moved the model's score and do not establish causality. This application recommends a route for a demo and has no downstream ticket submission or review queue.

Rebuild with `python generate_dataset.py --check` followed by `python train.py`. [Machine-readable scores and input hashes](evaluation.json) · [Per-ticket predictions and signals](predictions.csv) · [Dataset methodology](../docs/DATASET.md)
