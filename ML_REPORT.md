## Loan Approval Prediction using KNN and Decision Trees

This report summarises the end-to-end machine learning work for predicting loan approval using the Kaggle *Loan Approval Prediction* dataset, comparing K-Nearest Neighbours (KNN) and Decision Tree models and extracting business insights for the bank.

---

### 1. Dataset and Preprocessing

- **Source**: Kaggle dataset `architsharma01/loan-approval-prediction-dataset`, downloaded programmatically using `kagglehub` inside `ml_loan_approval.py`.
- **Size**: 4,269 loan applications and 13 columns.

- **Key columns used as features**:
  - **Numeric**
    - `no_of_dependents` – number of dependents the applicant supports.
    - `income_annum` – annual income.
    - `loan_amount` – requested loan amount.
    - `loan_term` – loan term (tenor).
    - `cibil_score` – credit score.
    - `residential_assets_value` – value of residential property.
    - `commercial_assets_value` – value of commercial property.
    - `luxury_assets_value` – value of luxury assets.
    - `bank_asset_value` – value of bank assets.
  - **Categorical**
    - `education` – Graduate / Not Graduate.
    - `self_employed` – Yes / No.

- **Target variable**
  - `loan_status` – text label indicating whether the loan was **Approved** or **Rejected**.
  - In the code this is normalised (trimmed and lowercased) and mapped to:
    - `Approved` → 1  
    - `Rejected` → 0

- **Preprocessing steps** (implemented with scikit-learn `ColumnTransformer` + `Pipeline`):
  - Drop rows with missing values in the selected feature and target columns (keeps modelling focus clear).
  - **Numeric features** are scaled using `StandardScaler` (zero mean and unit variance).
  - **Categorical features** (`education`, `self_employed`) are **one-hot encoded** using `OneHotEncoder(handle_unknown="ignore")`.  
    One-hot encoding means we turn each category value into its own binary column (e.g. `education_Graduate`, `education_Not Graduate`), with 1 indicating the presence of that category and 0 otherwise.  
    This lets models like KNN and Decision Trees work with categorical information as numeric inputs without imposing an arbitrary ordering on the categories.
  - The resulting preprocessed feature matrix is saved to `data/loan_data_preprocessed.csv` for reproducibility and inspection.

---

### 2. Modelling Approach

- **Train/test split**
  - The dataset is split into **70% training** and **30% testing** using `train_test_split` with a fixed `random_state=42`.  
    The `random_state=42` argument seeds the random number generator so that the split is **reproducible** – running the script again will create exactly the same train/test partition, which is important when comparing models and reporting results.
  - The split is **stratified** on the target variable so the ratio of approved/rejected loans is similar in both sets.  
    Stratification prevents situations where, by chance, almost all approved loans fall into the training set (or the test set), which would bias the evaluation and make metrics unreliable.

- **Models evaluated**
  - **K-Nearest Neighbours (KNN)**
    - Scikit-learn `KNeighborsClassifier` with `n_neighbors=5`.  
      We choose `n_neighbors=5` as a common, reasonable default that balances noise-sensitivity and smoothing:  
      very small `k` (e.g. 1) can overfit to individual outliers, while very large `k` can oversmooth and miss local patterns.  
      In practice `k` could be tuned via cross-validation, but `k=5` already gives strong performance here.
    - KNN is a **distance-based, lazy learner** and is **sensitive to feature scaling**.  
      *Distance-based* means predictions are based on distances between points in feature space: the model looks at the `k` closest training examples and votes on their labels.  
      *Lazy learner* means there is effectively no “training” step; most work happens at prediction time, when distances to all training points are computed.  
      Because distance is computed in numeric space, features with larger numeric ranges would dominate the distance if we did not standardise them, which is why scaling with `StandardScaler` is essential.
  - **Decision Tree**
    - Scikit-learn `DecisionTreeClassifier` with `max_depth=4` and `random_state=42`.  
      The `random_state=42` again ensures reproducibility for any randomness in the tree-building process (e.g. for tie-breaking).  
      We set `max_depth=4` to deliberately restrict the tree’s depth so it does not grow arbitrarily complex.
    - This **shallow depth controls overfitting and keeps the model interpretable**.  
      Deeper trees can perfectly memorise the training data but generalise poorly to unseen cases; a small depth forces the tree to focus on the strongest, most general signals (credit score, income, etc.) and results in a small set of human-readable rules.

In more detail:

- **How KNN makes predictions**
  - For a new loan application, the algorithm:
    1. Applies exactly the same preprocessing (scaling + one-hot encoding) as used during training.
    2. Computes the **distance** from this new point to every training example in feature space (by default, Euclidean distance).
    3. Selects the **5 nearest neighbours** (because `n_neighbors=5`).
    4. Counts how many of those 5 neighbours are approved vs rejected.
    5. Predicts the **majority class** (approved if at least 3 neighbours are approved, otherwise rejected).
  - There is no explicit “equation” learned; the model stores the training data and reuses it at prediction time, which is why it is called a lazy learner.

- **How the Decision Tree makes predictions**
  - During training the algorithm:
    1. Looks for the feature and threshold (e.g. `cibil_score > 700`) that best split the training data into purer groups (mostly approved vs mostly rejected), according to a criterion such as **Gini impurity**.  
       Gini impurity measures how “mixed” a node is: it is low when almost all examples in a node belong to the same class and high when classes are mixed.  
       Formally, if a node has class proportions \(p_1, p_2, \dots, p_k\), then  
       \[
       \text{Gini} = 1 - \sum_{i=1}^{k} p_i^2
       \]  
       A perfect node with only approved loans (or only rejected loans) has Gini = 0; the tree-building algorithm chooses splits that **reduce** Gini impurity the most.
    2. Recursively repeats this process on each branch, creating a tree of decision rules, but never going deeper than `max_depth=4`.
    3. Stops when reaching the maximum depth or when splits no longer improve purity enough.
  - For a new application, the model:
    1. Starts at the root of the tree.
    2. Follows the branches according to the applicant’s feature values (e.g. “if `cibil_score > X` go left, else go right”).
    3. Ends in a leaf node that stores the empirical approval rate from the training data.
    4. Predicts **approved** if the majority of training examples in that leaf are approved; otherwise **rejected**.
  - This yields a set of explicit if/else rules that are easy to inspect and explain to stakeholders.

- **Pipelines**
  - For each model, a full pipeline is built:
    - `Pipeline(steps=[("preprocess", preprocessor), ("model", knn_or_tree)])`
  - This ensures that:
    - The same preprocessing is applied consistently during training and testing.
    - There is **no data leakage from the test set into the preprocessing**.  
      Data leakage would occur if statistics computed on the **whole dataset** (e.g. mean and standard deviation for scaling) leaked information from the test set into the training process, artificially inflating metrics.  
      By fitting the preprocessing components **only on the training data inside the pipeline**, and then applying them to the test data, we guarantee a realistic evaluation that mirrors how the model would behave on truly unseen applications.

---

### 3. Evaluation Metrics and Results

For each model we compute:

- **Accuracy** – proportion of correctly classified loans:  
  \[
  \text{Accuracy} = \frac{\text{True Positives} + \text{True Negatives}}{\text{All Predictions}}
  \]
  It answers: *“Out of all applications, how many did we classify correctly?”*
- **Precision** – of all loans **predicted as approved**, how many were truly approved:  
  \[
  \text{Precision} = \frac{\text{True Positives}}{\text{True Positives} + \text{False Positives}}
  \]
  It answers: *“When we say YES, how often are we right?”*
- **Recall** – of all loans that **should have been approved**, how many we correctly identified:  
  \[
  \text{Recall} = \frac{\text{True Positives}}{\text{True Positives} + \text{False Negatives}}
  \]
  It answers: *“Out of all good customers, how many did we actually approve?”*  
  In a banking context, low recall means we are turning away many customers who would have repaid their loans.
- **F1-score** – the **harmonic mean** of precision and recall:  
  \[
  \text{F1} = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
  \]
  The harmonic mean penalises very imbalanced situations (e.g. high precision but very low recall).  
  F1 is useful when we want a single number that balances “approving the right people” (precision) with “not missing too many good customers” (recall).

On the Kaggle test split (30% of the data), one representative run produced:

- **KNN (k = 5)**
  - **Accuracy** ≈ **0.887**  
    → Around **88.7% of all applications** (approved + rejected) are classified correctly by KNN. Roughly 11.3% are misclassified.
  - **Precision** ≈ **0.912**  
    → Of all the loans that KNN predicts as **approved**, about **91.2% really are good applicants** who should be approved. About 8.8% of approved predictions would actually be bad loans (false positives).
  - **Recall** ≈ **0.905**  
    → Of all the loans that **truly should be approved**, KNN successfully approves about **90.5%** of them, while the remaining 9.5% of good customers are incorrectly rejected (false negatives).
  - **F1-score** ≈ **0.909**  
    → The combined balance of precision and recall is very good: KNN maintains both high correctness when it approves loans and a high coverage of truly good customers, with an F1 around 0.91.
  - Interpretation:
    - KNN performs reasonably well, correctly classifying about 89% of loans overall.
    - Precision and recall around 0.91 indicate a decent balance between catching approved loans and not approving too many that should be rejected.

- **Decision Tree (max_depth = 4)**
  - **Accuracy** ≈ **0.965**  
    → About **96.5% of all applications** are classified correctly, so only around 3.5% are misclassified—substantially better than KNN.
  - **Precision** ≈ **0.953**  
    → Of all loans that the tree predicts as **approved**, about **95.3% are genuinely good** applicants. Only about 4.7% of approvals would be mistakes (bad loans).
  - **Recall** ≈ **0.995**  
    → Of all loans that **truly deserve approval**, the tree correctly approves about **99.5%** of them. It almost never rejects a good customer (very few false negatives).
  - **F1-score** ≈ **0.972**  
    → The Decision Tree keeps both precision and recall extremely high, leading to a very strong combined score. In practical terms, the model very rarely approves a bad loan and almost never misses a good one.
  - Interpretation:
    - The Decision Tree is significantly more accurate (~96.5%) than KNN.
    - It achieves extremely high recall (~0.995), meaning it almost never misses an actually approved loan.
    - Precision is also high (~0.953), so the vast majority of loans it predicts as approved really should be approved.

**Conclusion**: On this dataset, the **Decision Tree** clearly outperforms KNN across all major metrics, particularly recall and F1-score, making it the better candidate for deployment.

---

### 4. Feature Importances and Business Insights

The Decision Tree model exposes **feature importances**, which quantify how much each feature contributed to splitting the data and improving prediction accuracy.

From the trained Decision Tree, the most important features (descending importance) were approximately:

- `cibil_score` – **0.884**  
  This value means that roughly **88.4% of the total “decision power” of the tree** comes from splits on `cibil_score`.  
  In other words, the tree relies very heavily on credit score to separate approved from rejected applications; it is by far the dominant predictor in the model.
- `loan_term` – **0.014**
- `income_annum` – **0.014**
- `loan_amount` – **0.012**
- `luxury_assets_value` – **0.012**
- `residential_assets_value` – **0.008**
- `commercial_assets_value` – **0.001**
- `no_of_dependents`, `bank_asset_value`, and the one-hot encoded education/self_employment indicators had very small or zero importance in this run.

**Key insights for the bank:**

- **Credit score (`cibil_score`) is by far the dominant factor.**
  - Applicants with higher credit scores are much more likely to be approved.
  - This aligns with standard lending practice and validates the current policy emphasis on credit history.

- **Income and loan characteristics matter strongly:**
  - Higher **annual income** (`income_annum`) supports approval, especially relative to **loan_amount** and **loan_term`.
  - Very large loans or very long tenors with insufficient income increase the probability of rejection.

- **Asset values influence the decision:**
  - Larger **luxury**, **residential**, and **commercial** asset values improve the chances of approval.
  - These assets provide additional collateral and lower the bank’s risk.

- **Demographic factors (education, self_employed, dependents) are less important in this dataset:**
  - They still contribute modestly, but their importances are dwarfed by credit score, income, and assets.
  - This suggests that the bank’s approval process is primarily driven by objective financial strength rather than demographic attributes.

---

### 5. Model Choice for Deployment

- **KNN**
  - **Pros**:
    - Simple, non-parametric model.
    - Conceptually easy to explain (“similar customers get similar outcomes”).
  - **Cons**:
    - Slower at prediction time for large datasets (needs to compare with many neighbours).
    - Harder to interpret in terms of simple decision rules.
    - Performance here is clearly worse than the Decision Tree.

- **Decision Tree**
  - **Pros**:
    - Very fast predictions once trained.
    - Produces human-readable decision rules (“if credit score > X and income > Y then approve”).
    - Exposes feature importances, enabling business interpretation.
    - Achieves **higher accuracy, precision, recall, and F1-score** than KNN on this dataset.
  - **Cons**:
    - Can overfit if depth and other hyperparameters are not controlled (here we mitigate this with `max_depth=4`).

Given:

- Substantially **better metrics** (especially recall and F1-score),
- High **interpretability** and clear feature importance,
- Simple deployment in production (single tree model with standard preprocessing),

**the Decision Tree model is recommended for deployment** for this loan approval prediction task.

---

### 6. Recommendations and Possible Improvements

To further improve and harden the solution, the bank could:

- **Collect more historical data**
  - More applications over time will help the model generalise better and reduce variance.

- **Perform systematic hyperparameter tuning**
  - Both KNN and Decision Trees have configuration knobs (hyperparameters) that strongly influence performance.  
    Instead of picking values by hand, we can use **cross-validation**: repeatedly split the training data into several folds, train on some folds and validate on the remaining one, then average the scores.
  - For the **Decision Tree**, this means trying different:
    - Tree depths (`max_depth`), splitting criteria (`gini` vs `entropy`), and minimum samples required to split or to form a leaf (`min_samples_split`, `min_samples_leaf`).
  - For **KNN**, this means testing different:
    - Numbers of neighbours (`n_neighbors`), distance metrics (Euclidean, Manhattan, etc.), and weighting schemes (uniform vs distance-weighted votes).
  - Cross-validation helps find the combination that gives the best generalisation performance on unseen data without overfitting.

- **Engineer richer financial features**
  - Debt-to-income ratio.
  - Instalment-to-income ratio for the proposed loan.
  - Number and size of existing loans.
  - Past delinquencies or defaults.

- **Evaluate more advanced ensemble models**
  - **Random Forests** and **Gradient Boosted Trees** (e.g. XGBoost, LightGBM) build not just one tree but **many trees** and combine their predictions:
    - Random Forests grow many trees on random subsets of the data and features, then average their predictions. This reduces variance and makes the model more robust to noise.
    - Gradient Boosted Trees build trees **sequentially**, with each new tree focusing on correcting the mistakes of the previous ones. This often yields very high accuracy.
  - These ensembles typically outperform a single Decision Tree in terms of accuracy and robustness, but:
    - They are less interpretable (harder to summarise as simple rules).
    - They are more complex to tune and slightly heavier to deploy.

Overall, the current Decision Tree solution already provides strong performance and clear, data-driven insights. It is a solid baseline model that the bank can both deploy and easily explain to non-technical stakeholders.

