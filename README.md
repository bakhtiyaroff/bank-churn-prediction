# Bank Customer Churn Prediction
 
An end-to-end analysis of customer churn at a bank: who leaves, why, and what the bank should do about it. The analytics part (EDA, segmentation, statistical hypothesis testing, business recommendations) is the core of the project; a machine learning model with SHAP explanations confirms the findings and scores individual customers by churn risk.
 
| Part | Author | Where |
|---|---|---|
| Data analytics: EDA, segmentation, hypothesis tests, director's summary | **Bakdaulet Bakhtiyar** | `notebooks/analytics/`, `reports/summary.md` |
| Machine learning: baselines, imbalance handling, tuning, final model, SHAP | **Michał Gołdyn** | `notebooks/ml/` |
 
## Key findings
 
Dataset: `Customer-Churn-Records.csv`, 10,000 customers, 2,038 of whom left (**20.38% churn rate**, i.e. 1 in 5 customers).
 
1. **Data leakage found early.** The `Complain` column matches `Exited` in 9,986 of 10,000 rows, so it was excluded from all models.
2. **Worst segment: Germany, ages 45-60, 67% churn**, more than three times the bank average.
3. **Number of products:** customers with 2 products are the most loyal (8% churn), while those with 3 and 4 products churn at 83% and 100%.
4. **Age is the strongest factor:** churned customers are on average 7 years older (44.8 vs 37.4). Cohen's d = 0.74, a large effect.
5. **Geography:** customers in Germany churn about twice as often as in France or Spain (32% vs 16%).
6. **Balance:** churned customers hold a higher average balance (~91k vs ~73k), a small-to-medium effect (d = 0.30).
7. **Activity and gender matter, but weakly:** inactive members churn more (26.8% vs 14.2%, Cramér's V = 0.156); women churn more than men (25% vs 16%, Cramér's V = 0.106).
8. **Credit score is practically irrelevant**, despite a statistically significant p-value (d = 0.066).
 
---
 
## 1. Data quality and leakage
 
The dataset has 10,000 rows, 18 columns and no missing values.
 
The first check that mattered: **`Complain` equals `Exited` for 9,986 of 10,000 customers** (correlation 1.00). Almost every customer who left had filed a complaint, and the bank cannot know in advance that a customer is about to complain. A model trained with this column would "see the future": a Random Forest jumps from PR-AUC ~0.67 to ~0.996. The column was flagged and removed before modelling.
 
## 2. Exploratory analysis
 
<img src="reports/figures/Customer_Churn_Distribution.png" width="400" alt="Customer churn distribution">
 
**Categorical features**
 
| Feature | Churn rate | Takeaway |
|---|---|---|
| Geography | Germany 32% · France / Spain 16% | Germany churns twice as often |
| Gender | Female 25% · Male 16% | Women churn more often |
| IsActiveMember | Inactive 26.8% · Active 14.2% | Inactive customers churn almost twice as often |
| HasCrCard | 20.2% vs 20.8% | No real difference |
| Card Type | ~20% for every type | No impact |
 
**Numerical features**
 
<img src="reports/figures/Numerical_Features_Distribution.png" width="800" alt="Distributions of numerical features by churn status">
 
- Customers with a **zero balance churn less often**.
- Customers with **3 or 4 products churn much more often** than those with 1 or 2.
- **CreditScore**, **EstimatedSalary**, **Tenure** and **Point Earned** look almost the same for both groups.
 
**Correlations with `Exited`:** Complain 1.00 (leakage), Age 0.29, IsActiveMember −0.16, Balance 0.12.
 
## 3. Segmentation
 
**Age group.** The 45-60 group has the highest churn: **51%**, so 1 in 2 customers in this group leaves.
 
**Age group × geography.** Combining the two strongest signals shows the most critical segment in the bank: **45-60 in Germany, 67% churn**.
 
<img src="reports/figures/Churn_Rate_by_Age_and_Geography.png" width="560" alt="Churn rate by age group and geography">
 
**Number of products.** Churn drops to 8% at 2 products, then jumps to 83% at 3 and 100% at 4.
 
<img src="reports/figures/Churn_Rate_by_NumOfProducts.png" width="440" alt="Churn rate by number of products">
 
Possible explanations: customers with more products may pay more in combined fees, or products 3 and 4 may have worse terms. The dataset does not say what these products are, so this needs checking with the bank.
 
## 4. Hypothesis tests
 
With 10,000 customers almost any difference is statistically significant, so each test reports an **effect size** next to the p-value. The effect size answers the business question: is the difference big enough to act on?
 
- Categorical features: chi-square test + Cramér's V
- Numerical features: independent t-test + Cohen's d (0.2 small, 0.5 medium, 0.8 large)
 
| Hypothesis | Test | p-value | Effect size | Strength |
|---|---|---|---|---|
| Age differs between churned and retained (44.8 vs 37.4) | t-test | ~0 | Cohen's d = 0.739 | **Large** |
| Higher balance increases churn (91,109 vs 72,743) | t-test | ~0 | Cohen's d = 0.296 | Small-medium |
| Active members churn less | Chi-square | ~0 | Cramér's V = 0.156 | Weak |
| Gender affects churn | Chi-square | ~0 | Cramér's V = 0.106 | Weak |
| Higher credit score reduces churn (645 vs 652) | t-test | 0.0074 | Cohen's d = 0.066 | Negligible |
 
Credit score is the clearest example of why effect size matters: the result is significant, but a 6-point difference has no practical value for the bank.
 
## 5. Recommendations for the bank
 
1. **Investigate senior customers in Germany (45-60).** With 67% churn this is the single most critical segment. Are product terms competitive with local German banks?
2. **Review products 3 and 4.** Churn of 83-100% suggests these products actively drive customers away. Check their fees and requirements.
3. **Review conditions for older customers in general.** Age is the strongest churn factor, and current offers may not meet their needs.
 
The full summary for the bank director is in [`reports/summary.md`](reports/summary.md).
 
---
 
## 6. Machine learning: confirming the findings
 
The ML part predicts churn for individual customers and checks whether a model trained independently learns the same patterns as the analysis.
 
- **Metric:** PR-AUC, because only ~20% of customers churn and accuracy would be misleading. A no-skill model scores ~0.20.
- **Models compared** (5-fold CV): Logistic Regression ~0.46, Random Forest 0.670, imbalance techniques (class weights, SMOTE) did not help, **LightGBM tuned with Optuna 0.702**.
- **Final model:** tuned LightGBM, **PR-AUC 0.7233 on the held-out 20% test set**.
- **Threshold 0.50:** the model **finds ~78% of customers who leave, and about half of the customers it flags really do leave** (recall 77.9%, precision 52.2%). Lowering it to 0.40 would add only 5.9 points of recall at the cost of 9.0 points of precision.
- **Calibration:** the model is overconfident (an expected effect of `scale_pos_weight`), so it is best used to rank customers by risk.
 
<img src="reports/figures/shap_global.png" width="600" alt="SHAP global summary">
 
**The model learned what the analysis found:**
 
| Finding from the analytics | What the model shows |
|---|---|
| 3-4 products → 83-100% churn | `NumOfProducts` is the #1 SHAP feature |
| Age is the strongest factor (d = 0.74) | `Age` is the #2 SHAP feature |
| Inactive members churn almost twice as often | `IsActiveMember` is the #3 SHAP feature |
| Credit score has a negligible effect (d = 0.066) | `CreditScore` has little influence on predictions |
| `Complain` leaks the target | PR-AUC jumps to 0.996 with it, so it was removed |
 
Full model comparison, threshold analysis and individual SHAP explanations are in `notebooks/ml/`.
 
## Limitations
 
- `Satisfaction Score` should be checked for leakage: if it is recorded after a complaint, it may carry information about the outcome, like `Complain`.
- `Balance` has many zero values, so a non-parametric test (Mann-Whitney U) would be a useful robustness check for the balance hypothesis.
- Age groups are built with `pd.cut` on bins starting at 18 and closed on the right, so customers aged exactly 18 fall outside every group.
- The data is a single snapshot with no time dimension, so the results show associations, not causes.
 
## Repository structure
 
```
notebooks/
  analytics/
    01_eda.ipynb               # data quality, leakage check, distributions, correlations
    02_segmentation.ipynb      # churn by geography, age group, number of products
    03_hypotheses.ipynb        # chi-square and t-tests with effect sizes
  ml/
    01_baseline.ipynb          # Logistic Regression & Random Forest, leakage demo
    02_imbalance_tuning.ipynb  # class weights, SMOTE, XGBoost/LightGBM, Optuna
    03_final_model.ipynb       # final model, threshold tuning, SHAP
reports/
  summary.md                   # findings and recommendations for the bank director
  figures/                     # all charts used above
requirements.txt
```
 
## Tech stack
 
Python, pandas, NumPy, SciPy, matplotlib, seaborn, Jupyter · scikit-learn, imbalanced-learn, XGBoost, LightGBM, Optuna, SHAP.
 
## How to run
 
The dataset and the trained model are not stored in the repository (`data/` and `models/` are git-ignored).
 
```bash
pip install -r requirements.txt
mkdir -p data models
# place Customer-Churn-Records.csv in data/
jupyter notebook notebooks/
```
 
Run the notebooks in order within each folder. `03_final_model.ipynb` saves the trained pipeline to `models/final_model.pkl`.
 
## Authors
 
- **Bakdaulet Bakhtiyar**: analytics, segmentation, statistical testing, business recommendations
- **Michał Gołdyn**: machine learning, tuning, model interpretation
 
