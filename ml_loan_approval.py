"""
Machine Learning task: Predict loan approval using KNN and Decision Tree,
using the Kaggle dataset "loan-approval-prediction-dataset".

Steps:
- Load and preprocess the dataset from CSV
- Split into train and test sets
- Train KNN and DecisionTreeClassifier models
- Evaluate using accuracy, precision, recall, and F1-score
- Compare models and inspect feature importances (Decision Tree)
"""

import os
import pandas as pd
import kagglehub
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from joblib import dump


def load_kaggle_dataset() -> pd.DataFrame:
    """
    Download and load the Kaggle loan approval prediction dataset.

    We use kagglehub to download the dataset locally. The dataset used here
    is "architsharma01/loan-approval-prediction-dataset", which is a common
    loan-application dataset containing demographic and financial features.
    """
    path = kagglehub.dataset_download("architsharma01/loan-approval-prediction-dataset")
    print("Downloaded Kaggle dataset to:", path)

    # The dataset contains a single CSV file. We look for the first CSV file
    # in the downloaded directory to keep this robust to small filename changes.
    csv_files = [f for f in os.listdir(path) if f.lower().endswith(".csv")]
    if not csv_files:
        raise FileNotFoundError("No CSV files found in Kaggle dataset directory.")

    csv_path = os.path.join(path, csv_files[0])
    print("Using CSV file:", csv_path)
    df = pd.read_csv(csv_path)
    # Some Kaggle datasets include leading/trailing spaces in column names;
    # normalise them so later code can refer to clean names.
    df.columns = df.columns.str.strip()
    return df


def build_preprocessing_pipeline(numeric_features, categorical_features):
    """
    Build a preprocessing pipeline that:
    - scales numeric features
    - one-hot encodes the categorical feature columns
    """
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return preprocessor


def train_and_evaluate(X_train, X_test, y_train, y_test, model, model_name: str):
    """
    Fit the given model and print evaluation metrics.
    Returns dict of metrics and the fitted model.
    """
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"\n===== {model_name} Evaluation =====")
    print(f"Accuracy : {acc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall   : {rec:.3f}")
    print(f"F1-score : {f1:.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    return {
        "name": model_name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }, model


def main():
    # -------------------------------------------------------------------------
    # Load and inspect data
    # -------------------------------------------------------------------------
    df = load_kaggle_dataset()
    print("Loaded dataset with shape:", df.shape)
    print(df.head())

    target_col = "loan_status"

    if target_col not in df.columns:
        raise KeyError(
            f"Expected target column '{target_col}' not found in Kaggle dataset. "
            f"Available columns: {list(df.columns)}"
        )

    # Drop rows with missing values in the target column.
    df = df.dropna(subset=[target_col])

    # Automatically infer numeric and categorical feature columns
    feature_df = df.drop(columns=[target_col])

    # Exclude obvious identifier column if present
    if "loan_id" in feature_df.columns:
        feature_df = feature_df.drop(columns=["loan_id"])

    feature_cols_numeric = feature_df.select_dtypes(include=["number"]).columns.tolist()
    feature_cols_categorical = feature_df.select_dtypes(exclude=["number"]).columns.tolist()

    if not feature_cols_numeric and not feature_cols_categorical:
        raise KeyError(
            "No feature columns found in Kaggle dataset after inspection. "
            f"Available columns: {list(df.columns)}"
        )

    # Drop rows with any missing values in the selected feature columns
    df = df[feature_cols_numeric + feature_cols_categorical + [target_col]].dropna()

    # Normalise target labels and map loan_status to binary.
    # We strip spaces and lower-case so values like "approved " or "APPROVED"
    # are handled correctly.
    loan_status_normalised = df[target_col].astype(str).str.strip().str.lower()
    mapping = {"approved": 1, "rejected": 0}
    y = loan_status_normalised.map(mapping)
    if y.isnull().any():
        unexpected = sorted(loan_status_normalised.unique().tolist())
        raise ValueError(
            f"Unexpected values in loan_status column after normalisation: {unexpected}"
        )

    X = df[feature_cols_numeric + feature_cols_categorical]

    # -------------------------------------------------------------------------
    # Train-test split
    # -------------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # -------------------------------------------------------------------------
    # Preprocessing + model pipelines
    # -------------------------------------------------------------------------
    preprocessor = build_preprocessing_pipeline(feature_cols_numeric, feature_cols_categorical)

    knn_clf = KNeighborsClassifier(n_neighbors=5)
    dt_clf = DecisionTreeClassifier(max_depth=4, random_state=42)

    knn_pipeline = Pipeline(steps=[("preprocess", preprocessor), ("model", knn_clf)])
    dt_pipeline = Pipeline(steps=[("preprocess", preprocessor), ("model", dt_clf)])

    # -------------------------------------------------------------------------
    # Train and evaluate both models
    # -------------------------------------------------------------------------
    knn_metrics, knn_model = train_and_evaluate(
        X_train, X_test, y_train, y_test, knn_pipeline, "KNN"
    )
    dt_metrics, dt_model = train_and_evaluate(
        X_train, X_test, y_train, y_test, dt_pipeline, "Decision Tree"
    )

    # -------------------------------------------------------------------------
    # Compare models and choose best by F1-score
    # -------------------------------------------------------------------------
    best = max([knn_metrics, dt_metrics], key=lambda m: m["f1"])
    print("\n===== Model Comparison =====")
    print("KNN:", knn_metrics)
    print("Decision Tree:", dt_metrics)
    print(f"\nBest model by F1-score: {best['name']}")

    # -------------------------------------------------------------------------
    # Feature importance from Decision Tree
    # -------------------------------------------------------------------------
    print("\n===== Feature Importances (Decision Tree) =====")
    # Fit preprocessing separately to inspect feature names
    preprocessor.fit(X_train)
    # Get transformed feature names
    num_features = feature_cols_numeric
    cat_encoder: OneHotEncoder = preprocessor.named_transformers_["cat"]
    cat_feature_names = list(cat_encoder.get_feature_names_out(feature_cols_categorical))
    all_feature_names = num_features + cat_feature_names

    # Extract the underlying decision tree from the pipeline
    tree_model: DecisionTreeClassifier = dt_model.named_steps["model"]
    importances = tree_model.feature_importances_

    for name, imp in sorted(zip(all_feature_names, importances), key=lambda x: x[1], reverse=True):
        print(f"{name:30s}: {imp:.3f}")

    # -------------------------------------------------------------------------
    # Save preprocessed dataset and models (optional but useful for deliverables)
    # -------------------------------------------------------------------------
    transformed = preprocessor.transform(X)
    transformed_df = pd.DataFrame(
        transformed.toarray() if hasattr(transformed, "toarray") else transformed
    )
    os.makedirs("data", exist_ok=True)
    transformed_df.to_csv(os.path.join("data", "loan_data_preprocessed.csv"), index=False)
    print("\nSaved preprocessed dataset to data/loan_data_preprocessed.csv")

    os.makedirs("models", exist_ok=True)
    dump(knn_model, os.path.join("models", "knn_model.joblib"))
    dump(dt_model, os.path.join("models", "decision_tree_model.joblib"))
    print("Saved trained models to models/ directory")


if __name__ == "__main__":
    main()

