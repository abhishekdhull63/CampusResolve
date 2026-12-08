# CampusResolve interview guide

Start with a complaint and a concrete question. Which staff team can take the next action? The model compares four classes. The policy checks whether to trust its top match enough to recommend automatic routing.

| Likely question | Short answer | Where to look |
| --- | --- | --- |
| 1. What problem are you solving? | Student tickets often mention classes, residence and software together. The app recommends the team responsible for the next action or asks for review. | [App](../streamlit_app.py) |
| 2. What is NLP? | Natural language processing lets computers process text. Here we convert a complaint into numerical features and classify it. | [Training](../train.py) |
| 3. How do you clean the text? | I lowercase it and collapse repeated whitespace. There is no stop-word list, so a word like “not” can still contribute. | [Classifier](../classifier.py) |
| 4. What is TF-IDF? | It combines how often a word or phrase occurs in this text with how uncommon it is across fitting requests. The model receives a sparse vector of these scores. | [Training](../train.py) |
| 5. Why use unigrams and bigrams? | Unigrams give the model individual words like “receipt”. Bigrams add adjacent phrases like “server error”, which supply a little context. | [Training](../train.py) |
| 6. How does Naive Bayes work? | It estimates how likely features are under each class, combines the evidence in log space with a class prior, and ranks the classes. Its “naive” assumption treats the features as conditionally independent. | [Training](../train.py) |
| 7. How does Logistic Regression work? | It assigns a learned weight per feature per class, adds up the weights times the feature values plus an intercept, and converts the class scores into probabilities. | [Training](../train.py) |
| 8. Why compare two models? | Naive Bayes is a straightforward text baseline. Logistic Regression learns different feature weights from the same data, which lets me test whether the alternative improves validation performance. | [Evaluation](../reports/EVALUATION.md) |
| 9. Why split the dataset three ways? | Train data teaches the model, validation helps choose the method and review rule, and test gives a held-out check after those choices. | [Training](../train.py) |
| 10. What is stratification? | It maintains class balance across the splits. We apply it to whole scenario families so similar variants stay together. | [Dataset script](../generate_dataset.py) |
| 11. What is data leakage? | It is when information about held-out examples informs training. A fitting-only vocabulary and family-based grouping reduce two ways that leakage can happen. | [Dataset methodology](DATASET.md) |
| 12. How do accuracy and macro F1 differ? | Accuracy is the share of all tickets classified correctly. Macro F1 computes F1 from precision and recall separately for each department and averages the four scores equally. | [Training](../train.py) |
| 13. How do you read the confusion matrix? | Rows are true categories and columns are predictions. Diagonal counts are correct. An off-diagonal count shows how one department was confused with another. | [Model Lab](../streamlit_app.py) |
| 14. Why use Logistic Regression if Bayes won on test? | Logistic Regression won on the validation metric I selected in advance. Changing the winner because of the test would use the held-out test for selection. | [Evaluation](../reports/EVALUATION.md) |
| 15. How does Manual Review work? | The rule checks top probability, the gap to second place, vocabulary coverage, and a minimum number of distinct terms. Any failing check results in Manual Review. | [Classifier](../classifier.py) |
| 16. How did you pick thresholds? | I tried a small grid. The score balances correct routes minus wrong routes on validation with review recall on separate development requests. Challenge and test were held back. | [Training](../train.py) |
| 17. Can 75% confidence be read as 75% likely to be correct? | The 75% is the model's top class score. We did not measure calibration, so observed accuracy and these scores should be reported separately. | [Classifier](../classifier.py) |
| 18. Where do the highlighted phrases come from? | I multiply each active TF-IDF value by the winner's weight minus the runner-up's weight. The five largest positive values show which features widened that score gap. | [Classifier](../classifier.py) |
| 19. Why no LLM or API at runtime? | The task needs four categories and a review rule. Both fitted models do that on the local CPU, and the weights are easy to inspect. Codex was used to build the project and author synthetic data. | [README](../README.md) |
| 20. What does the project still get wrong? | It can latch onto a word like “room” or a dominant intent in a mixed request. Synthetic performance does not tell us what a real campus deployment would achieve. I would collect authorised, de-identified tickets and evaluate with an independently labelled holdout. | [Evaluation](../reports/EVALUATION.md) |
