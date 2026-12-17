# Lab Assignment 3 – Unsupervised Learning: Clustering Emails with K-Means

Can K-Means separate **Promotional/Spam blasts**, **Urgent/Aggressive emails** and **Normal office communication** without labelled training data? The dataset is `spambase.csv`.

Notebook: [`Abhishek_LabAssignment3.ipynb`](Abhishek_LabAssignment3.ipynb)

**Features used:** `word_freq_free`, `word_freq_money`, `word_freq_meeting`, `word_freq_business`, `char_freq_%21` ("!"), `capital_run_length_average`. The `class` label was hidden from the model.

| Cluster (k=3) | Name | Emails | Actual spam % |
|---|---|---|---|
| 0 | Promotional / Spam blast (most "!", free, money, business) | 316 | 88.9% |
| 1 | Normal office communication (most "meeting") | 4,276 | 35.6% |
| 2 | Urgent / Aggressive (ALL-CAPS average run length 622) | 9 | 100% |

## Key findings
- Scaling is required because `capital_run_length_average` (max 1102.5) dwarfs the word percentages.
- The clusters are very uneven: one large normal group and two small, specialised groups.
- The Silhouette Score goes **up** from 0.705 (k=3) to 0.906 (k=2), but k=2 only splits off 9 outliers.
- Without ever seeing the labels, K-Means isolated high-spam clusters (89% and 100%) from the low-spam normal group (36%).
- **Bonus:** applying `log1p` before scaling gives cleaner groups: a 92% spam cluster, a 0% spam "meeting" cluster and a general-mail cluster.
