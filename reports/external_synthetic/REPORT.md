# CampusResolve external synthetic benchmark v1

The deployed Logistic Regression model classified **35 of 40 departmental complaints correctly**. Its existing routing policy automatically routed **26 of 50** complaints, with **25 correct routes**. It caught **9 of 10** complaints labelled Manual Review, but also sent **15 of 40** departmental complaints to review.

## Frozen inputs and scope

The user supplied 50 synthetic complaints and their expected labels. According to the user, another AI generated them without access to CampusResolve's data, implementation or evaluation results. Each of the four departments has 10 complaints, and another 10 are labelled Manual Review. The supplied CSV was preserved byte for byte and committed before inference. There were no exact matches after case and whitespace normalisation with the original training, validation, test, routing development or challenge records. The sets can still share topics and phrasing patterns.

Both existing model files were loaded for inference. The deployed policy was applied only to Logistic Regression, the current application model. The model files, thresholds, labels, original benchmark inputs and frontend were unchanged. The policy still requires at least three distinct terms, 40% top confidence, a 20 percentage point lead over the runner-up and 40% vocabulary coverage. [Frozen input](../../data/external_synthetic/complaints.csv) · [Provenance and SHA-256 hashes](../../data/external_synthetic/freeze.json)

## Four-department classification

These scores use the raw top department, even when the routing policy would defer it. Manual Review rows are excluded because the two classifiers each predict only four departments.

| Model | External correct | External accuracy | External macro F1 | Original held-out accuracy | Original held-out macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multinomial Naive Bayes | 34/40 | 85.00% | 0.8474 | 88.125% | 0.8816 |
| Logistic Regression (deployed) | 35/40 | 87.50% | 0.8710 | 86.250% | 0.8635 |

On the external set, Logistic Regression led by **one complaint**. Naive Bayes led on the original held-out test. On the 20 departmental complaints in the original challenge, the saved Logistic Regression predictions gave **17/20 (85.00%)** accuracy and **0.8495** macro F1. The existing challenge run did not include Naive Bayes predictions.

## Automatic routing and Manual Review

Automatic coverage is the share of all complaints in the row routed to a department. Automatic accuracy is the share of those routes that matched the expected department. A department assignment for a row labelled Manual Review counts as an incorrect automatic route. Manual Review precision measures the share of flagged requests that were expected to need review. Recall measures the share of expected review requests that were flagged.

| Evaluation | Automatic coverage | Automatic accuracy | Review precision | Review recall | Review F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| External, all 50 | 26/50 (52.0%) | 25/26 (96.2%) | 9/24 (37.5%) | 9/10 (90.0%) | 0.5294 |
| Original held-out test, all 160 in scope | 83/160 (51.9%) | 80/83 (96.4%) | 0/77 (0.0%) | N/A | 0.0000 |
| Original challenge, all 44 | 15/44 (34.1%) | 9/15 (60.0%) | 19/29 (65.5%) | 19/24 (79.2%) | 0.7170 |

The held-out test contains zero expected review cases, so its review recall is undefined. Its precision and F1 are zero because 77 cases were deferred and none were labelled for review. On in-scope cases alone, the external benchmark routed **25/40 (62.5%)** automatically and got all 25 right. The original challenge routed **10/20 (50.0%)** of its in-scope cases and got **9/10 (90.0%)** right.

The external review confusion counts are **9 true positives, 15 false positives, 1 false negative, and 25 true negatives**. All five Logistic Regression raw department errors were deferred. Ten correctly classified departmental complaints were also deferred. The 20-point margin check fired on all 15 deferrals, and ten additionally missed the 40% confidence threshold. Administration generated six of the 15 deferrals. The external set has a lower share of expected review cases than the original challenge (20.0% versus 54.5%), which affects review precision and limits direct comparison.

## Every incorrect prediction or routing decision

This table covers **all 16 affected complaints**. It includes the six Naive Bayes raw department errors, the five Logistic Regression raw department errors, and every deployed routing mismatch. A dash in the Naive Bayes column means there was no raw department error to report for that row, or that the expected result was Manual Review. For a deferred request, confidence is the top department's score. Manual Review has no separate model score. Likely reasons are interpretations of the text, feature contributions and threshold checks. Scores are uncalibrated.

| ID and complaint | Expected | Naive Bayes raw error | Logistic Regression top department | Deployed decision | Likely reason |
| --- | --- | --- | --- | --- | --- |
| EXT-01 · VTOP 502 while downloading hall ticket | Technical Support | — | Technical Support (40.9%) | Manual Review | “Error” and “load” supported the correct class, but its lead over Hostel was 15.4 points, below the 20-point cutoff. |
| EXT-03 · Missing Calculus attendance | Academics | Hostel (30.9%) | Academics (32.9%) | Manual Review | For Naive Bayes, “row,” “yesterday” and generic location phrasing supported Hostel. Logistic Regression picked up “lecture” but led Hostel by only 3.6 points and had low confidence. |
| EXT-06 · Noisy roommate and room change | Hostel | Academics (33.5%) | Academics (33.4%) | Manual Review | In both models, “exam” and “change” favoured Academics even though “exam week” describes when the disturbance happened. Hostel was the runner-up and the rule deferred. |
| EXT-10 · University shuttle missed pickup | Administration | Hostel (36.1%) | Hostel (33.3%) | Manual Review | “Pickup” and “shuttle” did not produce a strong signal for university transport administration. Both models ranked Hostel first, and Logistic Regression's score and margin were low. |
| EXT-11 · Incomplete course material before CAT-2 | Academics | — | Academics (41.4%) | Manual Review | “Module” and “notes” supported Academics. Its lead over Hostel was 14.4 points. |
| EXT-14 · Duplicate UPI tuition debit and refund | Administration | — | Administration (41.7%) | Manual Review | “Fee,” “bank” and “tuition” pointed to Administration, but the model led Academics by only 8.9 points. |
| EXT-20 · Campus parking sticker | Administration | Academics (32.7%) | Academics (32.6%) | Manual Review | Both models weighted phrasing such as “how do” and “two” toward Academics. The parking permit intent did not dominate, and the chosen model had low confidence and a narrow lead over Hostel. |
| EXT-23 · University Microsoft 365 licence | Technical Support | — | Technical Support (50.8%) | Manual Review | “Email” and “sign in” supported Technical Support, but the 17.2-point lead over Administration fell short. |
| EXT-28 · Warden approval for weekend outing | Hostel | Technical Support (38.2%) | Technical Support (39.2%) | Manual Review | Both models favoured “app” and “email.” The app was where the approval was pending. The request concerned the warden's decision, and low confidence and margin triggered review. |
| EXT-30 · Replacement student ID card | Administration | — | Administration (46.2%) | Manual Review | “Card” and “issued” supported the correct destination. The 19.3-point lead over Hostel was just below the cutoff. |
| EXT-32 · Residence lift malfunction | Hostel | — | Hostel (39.4%) | Manual Review | “Lift” and “block” supported Hostel. Its confidence was below 40% and its lead over Technical Support was only 7.5 points. |
| EXT-39 · Cricket screening and streaming question | Manual Review | — | Hostel (46.7%) | Hostel | “Near the” and “canteen” pushed it toward Hostel. The 27.7-point lead and 54.2% vocabulary coverage passed the rule even though this was a sports question. |
| EXT-40 · Scholarship verification form pending at counter | Administration | Technical Support (31.0%) | Technical Support (37.4%) | Manual Review | “Portal,” “form” and “verification” supported Technical Support in both models. The portal deadline was context for an administrative stamping delay. The deployed rule deferred. |
| EXT-41 · Ethernet port shows no cable | Technical Support | — | Technical Support (37.9%) | Manual Review | “Port” and “cable” supported Technical Support, but its lead over Hostel was only 10.0 points despite 87.5% vocabulary coverage. |
| EXT-44 · Return of hostel caution deposit | Administration | — | Administration (39.7%) | Manual Review | “Bank” and “deposit” supported Administration, with Hostel competing because the request describes vacating a room. Both score and margin missed the cutoffs. |
| EXT-49 · Passing criteria for soft skills | Academics | — | Academics (37.1%) | Manual Review | “Class” and “criteria” supported the right department, but the top score was low and only 7.4 points ahead of Hostel. |

## Reproduction

Run `.venv/bin/python evaluate_external.py` from the repository root, or use `python evaluate_external.py` in the installed project environment. The evaluator checks the complaint file and baseline SHA-256 hashes, then writes only the external report's machine-readable outputs. It reads the original predictions to compute comparable review metrics. This benchmark measures performance on a different synthetic sample. Four-class accuracy moves by 2.5 percentage points per complaint, and review recall moves by 10 points per expected review case. These results do not establish performance on real university traffic. [Per-ticket predictions and feature contributions](predictions.csv) · [Metrics JSON](metrics.json)
