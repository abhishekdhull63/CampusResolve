# Dataset methodology

The 800 English-language requests model common issues in Indian university settings, including examples inspired by VIT Bhopal-style residential, academic and administrative workflows. They are fictional and contain no real student records. Codex wrote the six source files with the project brief and labelling guide as context. The four departmental files contain varied requests written in full, with four formulations per scenario. The export script expands the complete source records, assigns IDs and saves the CSVs. Regeneration needs no AI call or internet access.

| Dataset | Size | Use |
| --- | ---: | --- |
| Department tickets | 800, 200 per class | 512 training, 128 validation, 160 held-out test |
| Routing development | 24 | 12 ambiguous and 12 irrelevant requests for threshold selection |
| Challenge | 44 | 20 clear but difficult, 12 ambiguous, 12 irrelevant requests for final evaluation |

The challenge requests were drafted separately from the departmental families and the development prompts, with no automated paraphrasing of their records. All source files, exported splits and prompts were committed before training in `01c0c74`. The same AI assistant drafted and labelled all sets, so the challenge is independent of model fitting and threshold selection, with shared authorship and no external annotation.

## Label by the action requested

| Label | Use when |
| --- | --- |
| Academics | The request concerns teaching, assessment, attendance, credits or course rules. |
| Hostel | The request concerns a physical residence, room allocation, meals, the warden or maintenance. |
| Technical Support | A software, account, device or network failure is blocking the requested task. Hostel Wi-Fi and a payment gateway failure before debit go here. |
| Administration | The student needs official records, finance reconciliation, receipts, refunds or paperwork. Successful payment with a missing ledger credit goes here. |
| Manual Review (expected evaluation outcome) | The intent is unclear, the student names multiple unrelated actions, or the issue is outside university support. This is a routing outcome only. |

Examples of overlap include a missing attendance app upload (Technical Support) versus an incorrect attendance entry (Academics), a bad mark (Academics) versus an official reprint (Administration), and a mess meal concern (Hostel) versus a mess refund (Administration).

## Isolation and audit

At seed 42, stratification selects 10 of 50 scenario families per department for test, then 8 of the remaining 40 for validation. The final counts per department are 128 train, 32 validation and 40 test. The two models only see the fitting split. Shared subject vocabulary is expected across different requests.

The audit checks normalised duplicates across the main, development and challenge texts, conflicting labels inside a family, family isolation and explicit routing annotations. It flags character 3–5 gram TF-IDF cosine similarity of 0.72 or above between different families, including standalone review prompts. The highest observed score was 0.4846. The similarity pass catches closely repeated wording and is not an exhaustive semantic paraphrase detector. The audit vectorizer is separate from the predictive pipelines and none of its features or weights are used for modelling. Terms like “hostel” occur as location context in multiple labels. See [audit results](../data/audit.json).

The synthetic writing style, balanced classes, vocabulary and decisions about ticket ownership may differ from actual support traffic. Informal English and a few misspellings are present. Multilingual and code-switched requests are outside the current evaluation. Review real, appropriately de-identified and re-labelled tickets before using the system operationally.
