# One project from laboratory comparison to practical URL screening

Public site: https://mohammed-ab-alyousef.github.io/phishing-lab/

The CSC3303 project now includes both the original three-model laboratory and a practical URL checker. The practical component extends the problem, preparation, evaluation and interpretation workflow into an interface accepting a raw URL. It uses an additional independently trained model because the original 111 precomputed features cannot be reconstructed faithfully from URL text alone.

| Component | Academic comparison | Practical URL checker |
|---|---|---|
| Source | Vrbančič published small variant, Kaggle mirror | PhiUSIIL, Prasad and Chandra, UCI |
| Total after preparation | 58,645 records | 79,335 URLs |
| Training | 35,187 | 47,601 |
| Validation | 11,730 | 15,867 |
| Test | 11,728 | 15,867 |
| Input | 111 supplied numerical features | Host, path and query parameter names |
| Families | Logistic regression, approximate RBF SVM, decision tree | Additional logistic regression on character TF-IDF |
| Evaluation grouping | Identical predictor vectors | Registered domains |
| Main role | Lab-based comparative study | User-facing application extension |

The additional model does not reuse the fitted academic LR coefficients, invent the missing 111 measurements, or inherit the SVM's test performance. Its results and thresholds remain separately identified. The academic frozen model files and evaluation have not changed. The project report describes the official academic comparison; this application extension should not be represented as a fourth model in that comparison.

Both site sections have shared branding and reciprocal navigation. The public site repository, https://github.com/Mohammed-ab-alyousef/phishing-lab, contains only already-public client assets, numeric model parameters and demonstration samples. Academic training data, notebooks and the report remain in this private repository. The public repository has fresh history and contains no private repository history or Gmail account configuration.

Verified on 2026-11-30: GitHub Pages completed successfully with HTTPS enforced. The academic sample produced predictions from all three models, and the linked practical checker processed Wikipedia as URL text. No destination website was visited. Gmail URL screening was subsequently enabled in the owner's private Google Apps Script project after the owner authorized Google permissions. Five-message read-only preview and one successful Time-Driven run were verified. It checks new inbox mail approximately every five minutes and only adds message labels. It is not enabled for public website visitors. See personal/gmail/setup-status.json.
