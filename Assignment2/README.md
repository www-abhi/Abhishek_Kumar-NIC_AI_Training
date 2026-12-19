# Lab Assignment 2 – Supervised Learning: Predicting SLA Breaches

A Decision Tree and a Logistic Regression model, trained on e-Office logs (`eoffice_logs.csv`), flag incoming files at risk of breaching their SLA deadline.

Notebook: [`Abhishek_LabAssignment2.ipynb`](Abhishek_LabAssignment2.ipynb)

| Step | Result |
|---|---|
| 1. Load & inspect `eoffice_logs.csv` | 400 rows, 7 columns, no missing values (225 breached, 175 on time) |
| 2. `df.describe().round(1)` | Average `days_pending` = **5.0**, average `inter_dept_hops` = **4.0** |
| 3. Features vs label | **X:** `doc_pages`, `attachments`, `inter_dept_hops`, `days_pending`, `officer_workload`, `is_urgent_marked` · **y:** `sla_breached` |
| 4. Models | Decision Tree (depth 3): 72.5% accuracy · Logistic Regression: 90% accuracy |
| 5. Root of the Decision Tree | `days_pending <= 4.25`: **days pending** is the strongest predictor of an SLA breach |
| 6. Class 1 (Breached) | Decision Tree: precision 0.87, recall 0.60 · Logistic Regression: precision 0.91, recall 0.91 |

**Conclusion:** recall matters most for an SLA early-warning system, because a missed breach costs more than a false alarm. Logistic Regression catches 91% of breaches, compared with 60% for the Decision Tree.
