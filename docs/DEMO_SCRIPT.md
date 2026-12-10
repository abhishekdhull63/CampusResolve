# Three-minute live demo

Open the [public Vercel demo](https://campusresolve-gdgc.vercel.app/) or start the local Streamlit app from the README.

1. **Problem (20 seconds).** Explain that a campus ticket can mention several departments. The system recommends a destination based on the request and asks for human review when the model signals are weak.
2. **Unseen request (35 seconds).** Paste “The campus Wi-Fi keeps disconnecting and the network login page will not load on my laptop.” Click **Classify request**. In this build it recommends Technical Support at 73.8% model confidence. The feature table shows which matching words pushed it ahead of the runner-up. This demo sentence is outside the fitting, validation, test and challenge sets.
3. **Manual Review (30 seconds).** Clear the result, select **Ambiguous request**, then classify. “My hostel gateway request is stuck.” could refer to several workflows. The top scores are too close, so the app requests review. This sample is a known challenge item, with no role in threshold selection.
4. **Evaluation (40 seconds).** Open **Model Lab**. Compare validation macro F1 and held-out scores. Explain that Logistic Regression was selected before test evaluation even though Naive Bayes did better on the test. Read one confusion-matrix cell as an actual class on the row and a predicted class on the column. Show the primary test and harder challenge routing figures.
5. **Real error (25 seconds).** Open **Academics → Hostel**. The request asks for a drawing workshop venue, but the model followed “room” and “block” cues. This was an automatic misroute. Show the original text, 50.2% model confidence and the possible data improvement.
6. **Limitations (30 seconds).** In **External synthetic benchmark**, show that 25 of 26 automatic routes were correct, and that 15 of 40 departmental requests still went to review. Explain that these are results on synthetic complaints. A campus rollout would need evaluation with appropriately de-identified real tickets.

For a practice run, use “Water is dripping from the pipe above the sink in my hostel bathroom. The floor has been wet since yesterday.” The public demo returned **Hostel**. Try another request of your own, and explain why the result and its highlighted words make sense.
