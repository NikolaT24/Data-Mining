import argparse
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, precision_recall_curve
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, ExtraTreesClassifier
from sklearn.ensemble import IsolationForest, VotingClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier

RANDOM_STATE = 42
OUTPUT_DIR = Path("mega_data_mining_outputs")


def save_text(name, text):
    with open(OUTPUT_DIR / name, "w", encoding="utf-8") as file:
        file.write(text)


def save_json(name, data):
    with open(OUTPUT_DIR / name, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def save_dataframe(name, dataframe):
    dataframe.to_csv(OUTPUT_DIR / name, index=False)


def make_plot_path(filename):
    return OUTPUT_DIR / filename


def generate_dataset():
    X, y = make_classification(
        n_samples=30000,
        n_features=45,
        n_informative=20,
        n_redundant=12,
        n_classes=2,
        weights=[0.87, 0.13],
        class_sep=1.25,
        flip_y=0.02,
        random_state=RANDOM_STATE
    )

    columns = [f"feature_{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=columns)
    df["target"] = y

    rng = np.random.default_rng(RANDOM_STATE)

    for col in columns[:18]:
        missing_rows = rng.choice(df.index, size=700, replace=False)
        df.loc[missing_rows, col] = np.nan

    for col in columns[18:30]:
        outlier_rows = rng.choice(df.index, size=180, replace=False)
        df.loc[outlier_rows, col] = df.loc[outlier_rows, col] * rng.uniform(4, 9)

    duplicate_rows = df.sample(500, random_state=RANDOM_STATE)
    df = pd.concat([df, duplicate_rows], ignore_index=True)

    return df


def explore_dataset(df):
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isnull().sum(),
        "missing_rate": df.isnull().mean(),
        "unique": df.nunique()
    })

    numeric_summary = df.describe().T
    numeric_summary["skew"] = df.skew(numeric_only=True)
    numeric_summary["kurtosis"] = df.kurtosis(numeric_only=True)

    save_dataframe("data_quality_summary.csv", summary.reset_index().rename(columns={"index": "column"}))
    save_dataframe("numeric_summary.csv", numeric_summary.reset_index().rename(columns={"index": "column"}))

    class_distribution = df["target"].value_counts().reset_index()
    class_distribution.columns = ["class", "count"]
    save_dataframe("class_distribution.csv", class_distribution)

    plt.figure(figsize=(6, 4))
    plt.bar(class_distribution["class"].astype(str), class_distribution["count"])
    plt.title("Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(make_plot_path("class_distribution.png"))
    plt.close()

    corr = df.corr(numeric_only=True)

    plt.figure(figsize=(12, 10))
    plt.imshow(corr, aspect="auto")
    plt.colorbar()
    plt.title("Correlation Matrix")
    plt.tight_layout()
    plt.savefig(make_plot_path("correlation_matrix.png"))
    plt.close()


def prepare_data(df):
    df = df.drop_duplicates()

    X = df.drop("target", axis=1)
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    return X, y, X_train, X_test, y_train, y_test


def build_preprocessor(scaler_name="standard"):
    if scaler_name == "standard":
        scaler = StandardScaler()
    elif scaler_name == "minmax":
        scaler = MinMaxScaler()
    elif scaler_name == "robust":
        scaler = RobustScaler()
    else:
        scaler = StandardScaler()

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", scaler)
    ])


def build_models():
    standard = build_preprocessor("standard")
    robust = build_preprocessor("robust")

    models = {
        "Logistic Regression": Pipeline([
            ("preprocessor", standard),
            ("selector", SelectKBest(score_func=f_classif, k=30)),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))
        ]),
        "SGD Classifier": Pipeline([
            ("preprocessor", standard),
            ("selector", SelectKBest(score_func=f_classif, k=30)),
            ("model", SGDClassifier(loss="log_loss", class_weight="balanced", random_state=RANDOM_STATE))
        ]),
        "KNN": Pipeline([
            ("preprocessor", standard),
            ("selector", SelectKBest(score_func=f_classif, k=30)),
            ("model", KNeighborsClassifier(n_neighbors=9))
        ]),
        "Naive Bayes": Pipeline([
            ("preprocessor", standard),
            ("selector", SelectKBest(score_func=f_classif, k=30)),
            ("model", GaussianNB())
        ]),
        "SVM": Pipeline([
            ("preprocessor", robust),
            ("selector", SelectKBest(score_func=f_classif, k=30)),
            ("model", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=RANDOM_STATE))
        ]),
        "Decision Tree": Pipeline([
            ("preprocessor", standard),
            ("selector", SelectKBest(score_func=f_classif, k=30)),
            ("model", DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE))
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", standard),
            ("selector", SelectKBest(score_func=f_classif, k=30)),
            ("model", RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=RANDOM_STATE))
        ]),
        "Extra Trees": Pipeline([
            ("preprocessor", standard),
            ("selector", SelectKBest(score_func=f_classif, k=30)),
            ("model", ExtraTreesClassifier(n_estimators=250, class_weight="balanced", random_state=RANDOM_STATE))
        ]),
        "AdaBoost": Pipeline([
            ("preprocessor", standard),
            ("selector", SelectKBest(score_func=f_classif, k=30)),
            ("model", AdaBoostClassifier(random_state=RANDOM_STATE))
        ]),
        "Gradient Boosting": Pipeline([
            ("preprocessor", standard),
            ("selector", SelectKBest(score_func=f_classif, k=30)),
            ("model", GradientBoostingClassifier(random_state=RANDOM_STATE))
        ]),
        "MLP Neural Network": Pipeline([
            ("preprocessor", standard),
            ("selector", SelectKBest(score_func=f_classif, k=30)),
            ("model", MLPClassifier(hidden_layer_sizes=(96, 48, 24), max_iter=500, random_state=RANDOM_STATE))
        ])
    }

    return models


def evaluate_models(models, X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    rows = []

    for name, model in models.items():
        start = time.time()

        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            error_score="raise",
        )

        elapsed = time.time() - start

        rows.append({
            "model": name,
            "accuracy": scores["test_accuracy"].mean(),
            "precision": scores["test_precision"].mean(),
            "recall": scores["test_recall"].mean(),
            "f1": scores["test_f1"].mean(),
            "roc_auc": scores["test_roc_auc"].mean(),
            "fit_time": scores["fit_time"].mean(),
            "score_time": scores["score_time"].mean(),
            "total_seconds": elapsed
        })

    results = pd.DataFrame(rows).sort_values(by="roc_auc", ascending=False)
    save_dataframe("cross_validation_model_comparison.csv", results)

    return results


def evaluate_final_model(name, model, X_test, y_test):
    predictions = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_test)[:, 1]
    else:
        probabilities = predictions

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities)
    }

    report = classification_report(y_test, predictions)
    save_text(f"{name.lower().replace(' ', '_')}_classification_report.txt", report)

    prediction_df = pd.DataFrame({
        "actual": y_test.values,
        "prediction": predictions,
        "probability": probabilities
    })

    save_dataframe(f"{name.lower().replace(' ', '_')}_predictions.csv", prediction_df)

    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(6, 5))
    plt.imshow(cm)
    plt.title(f"{name} Confusion Matrix")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(make_plot_path(f"{name.lower().replace(' ', '_')}_confusion_matrix.png"))
    plt.close()

    fpr, tpr, _ = roc_curve(y_test, probabilities)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title(f"{name} ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.tight_layout()
    plt.savefig(make_plot_path(f"{name.lower().replace(' ', '_')}_roc_curve.png"))
    plt.close()

    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision)
    plt.title(f"{name} Precision Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.tight_layout()
    plt.savefig(make_plot_path(f"{name.lower().replace(' ', '_')}_precision_recall.png"))
    plt.close()

    return metrics, prediction_df


def tune_random_forest(X_train, y_train):
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("selector", SelectKBest(score_func=f_classif)),
        ("model", RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE))
    ])

    params = {
        "selector__k": [20, 25, 30, 35, "all"],
        "model__n_estimators": [150, 250, 350],
        "model__max_depth": [None, 8, 12, 18],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", "log2"]
    }

    search = RandomizedSearchCV(
        pipeline,
        params,
        n_iter=20,
        scoring="roc_auc",
        cv=5,
        n_jobs=-1,
        random_state=RANDOM_STATE
    )

    search.fit(X_train, y_train)
    save_json("random_forest_best_params.json", search.best_params_)

    return search.best_estimator_, search.best_score_


def tune_gradient_boosting(X_train, y_train):
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("selector", SelectKBest(score_func=f_classif)),
        ("model", GradientBoostingClassifier(random_state=RANDOM_STATE))
    ])

    params = {
        "selector__k": [20, 25, 30, 35, "all"],
        "model__n_estimators": [100, 200, 300],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__max_depth": [2, 3, 4],
        "model__subsample": [0.8, 0.9, 1.0],
        "model__min_samples_split": [2, 5, 10]
    }

    search = RandomizedSearchCV(
        pipeline,
        params,
        n_iter=20,
        scoring="roc_auc",
        cv=5,
        n_jobs=-1,
        random_state=RANDOM_STATE
    )

    search.fit(X_train, y_train)
    save_json("gradient_boosting_best_params.json", search.best_params_)

    return search.best_estimator_, search.best_score_


def build_ensemble(best_rf, best_gb, X_train, y_train):
    lr = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("selector", SelectKBest(score_func=f_classif, k=30)),
        ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))
    ])

    voting = VotingClassifier(
        estimators=[
            ("rf", best_rf),
            ("gb", best_gb),
            ("lr", lr)
        ],
        voting="soft",
        n_jobs=-1
    )

    stacking = StackingClassifier(
        estimators=[
            ("rf", best_rf),
            ("gb", best_gb),
            ("lr", lr)
        ],
        final_estimator=LogisticRegression(max_iter=2000),
        cv=5,
        n_jobs=-1
    )

    voting.fit(X_train, y_train)
    stacking.fit(X_train, y_train)

    return voting, stacking


def threshold_analysis(probabilities, y_test):
    rows = []

    for threshold in np.arange(0.05, 0.96, 0.05):
        preds = (probabilities >= threshold).astype(int)

        rows.append({
            "threshold": threshold,
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds, zero_division=0),
            "recall": recall_score(y_test, preds, zero_division=0),
            "f1": f1_score(y_test, preds, zero_division=0)
        })

    df = pd.DataFrame(rows)
    save_dataframe("threshold_analysis.csv", df)

    plt.figure(figsize=(8, 6))
    plt.plot(df["threshold"], df["precision"], label="Precision")
    plt.plot(df["threshold"], df["recall"], label="Recall")
    plt.plot(df["threshold"], df["f1"], label="F1")
    plt.title("Threshold Analysis")
    plt.xlabel("Threshold")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(make_plot_path("threshold_analysis.png"))
    plt.close()

    return df


def run_dimensionality_reduction(X):
    processor = build_preprocessor("standard")
    X_processed = processor.fit_transform(X)

    pca_full = PCA(random_state=RANDOM_STATE)
    pca_full.fit(X_processed)

    explained = pd.DataFrame({
        "component": np.arange(1, len(pca_full.explained_variance_ratio_) + 1),
        "explained_variance_ratio": pca_full.explained_variance_ratio_,
        "cumulative_variance": np.cumsum(pca_full.explained_variance_ratio_)
    })

    save_dataframe("pca_explained_variance.csv", explained)

    plt.figure(figsize=(8, 5))
    plt.plot(explained["component"], explained["cumulative_variance"])
    plt.title("PCA Cumulative Explained Variance")
    plt.xlabel("Component")
    plt.ylabel("Cumulative Variance")
    plt.tight_layout()
    plt.savefig(make_plot_path("pca_cumulative_variance.png"))
    plt.close()

    pca_2 = PCA(n_components=2, random_state=RANDOM_STATE)
    reduced = pca_2.fit_transform(X_processed)

    reduced_df = pd.DataFrame(reduced, columns=["PC1", "PC2"])
    save_dataframe("pca_2d_projection.csv", reduced_df)

    return explained, reduced_df


def dbscan_scores(features, labels, eps):
    """Count no cluster for noise and give each unassigned point zero silhouette."""
    assigned = labels != -1
    x, y = features[assigned], labels[assigned]
    clusters = len(np.unique(y))
    if not 2 <= clusters < len(y):
        return None
    return {
        "algorithm": "DBSCAN",
        "eps": eps,
        "clusters": clusters,
        "noise_points": int((~assigned).sum()),
        "silhouette": silhouette_score(x, y) * assigned.mean(),
        "davies_bouldin": davies_bouldin_score(x, y),
        "calinski_harabasz": calinski_harabasz_score(x, y),
    }


def run_clustering(X):
    processor = build_preprocessor("standard")
    X_processed = processor.fit_transform(X)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_processed)

    rows = []

    for k in range(2, 13):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = model.fit_predict(X_processed)

        rows.append({
            "algorithm": "KMeans",
            "clusters": k,
            "noise_points": 0,
            "silhouette": silhouette_score(X_processed, labels),
            "davies_bouldin": davies_bouldin_score(X_processed, labels),
            "calinski_harabasz": calinski_harabasz_score(X_processed, labels)
        })

    for k in range(2, 13):
        model = AgglomerativeClustering(n_clusters=k)
        labels = model.fit_predict(X_processed)

        rows.append({
            "algorithm": "Agglomerative",
            "clusters": k,
            "noise_points": 0,
            "silhouette": silhouette_score(X_processed, labels),
            "davies_bouldin": davies_bouldin_score(X_processed, labels),
            "calinski_harabasz": calinski_harabasz_score(X_processed, labels)
        })

    for eps in [1.5, 2.0, 2.5, 3.0, 3.5]:
        model = DBSCAN(eps=eps, min_samples=10)
        labels = model.fit_predict(X_processed)
        row = dbscan_scores(X_processed, labels, eps)
        if row is not None:
            rows.append(row)

    clustering_df = pd.DataFrame(rows)
    save_dataframe("clustering_comparison.csv", clustering_df)

    best = clustering_df.loc[clustering_df["silhouette"].idxmax()]

    if best["algorithm"] == "KMeans":
        best_cluster_model = KMeans(n_clusters=int(best["clusters"]), random_state=RANDOM_STATE, n_init=10)
    elif best["algorithm"] == "Agglomerative":
        best_cluster_model = AgglomerativeClustering(n_clusters=int(best["clusters"]))
    else:
        best_cluster_model = DBSCAN(eps=best["eps"], min_samples=10)

    labels = best_cluster_model.fit_predict(X_processed)

    cluster_df = pd.DataFrame(X.copy())
    cluster_df["cluster"] = labels
    cluster_summary = cluster_df.groupby("cluster").mean(numeric_only=True)

    save_dataframe("cluster_assignments.csv", cluster_df)
    save_dataframe("cluster_summary.csv", cluster_summary.reset_index())

    plt.figure(figsize=(8, 6))
    plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, alpha=0.5)
    plt.title("Best Clustering Result")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig(make_plot_path("best_clustering.png"))
    plt.close()

    return clustering_df, cluster_df


def run_outlier_detection(X):
    processor = build_preprocessor("standard")
    X_processed = processor.fit_transform(X)

    isolation = IsolationForest(contamination=0.08, random_state=RANDOM_STATE)
    iso_labels = isolation.fit_predict(X_processed)
    iso_scores = isolation.decision_function(X_processed)

    lof = LocalOutlierFactor(n_neighbors=30, contamination=0.08)
    lof_labels = lof.fit_predict(X_processed)

    outlier_df = X.copy()
    outlier_df["isolation_label"] = iso_labels
    outlier_df["isolation_score"] = iso_scores
    outlier_df["lof_label"] = lof_labels
    outlier_df["possible_outlier"] = ((iso_labels == -1) | (lof_labels == -1)).astype(int)

    save_dataframe("outlier_detection_results.csv", outlier_df)

    return outlier_df


def feature_importance_report(model, X):
    try:
        selector = model.named_steps.get("selector")
        estimator = model.named_steps.get("model")

        if selector is not None:
            mask = selector.get_support()
            selected_columns = X.columns[mask]
        else:
            selected_columns = X.columns

        if hasattr(estimator, "feature_importances_"):
            importances = estimator.feature_importances_
        elif hasattr(estimator, "coef_"):
            importances = np.abs(estimator.coef_).ravel()
        else:
            return None

        importance_df = pd.DataFrame({
            "feature": selected_columns,
            "importance": importances
        }).sort_values(by="importance", ascending=False)

        save_dataframe("feature_importance.csv", importance_df)

        plt.figure(figsize=(10, 8))
        plt.barh(importance_df["feature"], importance_df["importance"])
        plt.gca().invert_yaxis()
        plt.title("Feature Importance")
        plt.xlabel("Importance")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.savefig(make_plot_path("feature_importance.png"))
        plt.close()

        return importance_df
    except Exception:
        return None



def segment_report(df, block_id):
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    report_rows = []
    for column in numeric_columns:
        series = df[column]
        report_rows.append({
            "segment": block_id,
            "column": column,
            "mean": series.mean(),
            "median": series.median(),
            "std": series.std(),
            "min": series.min(),
            "max": series.max(),
            "missing": series.isnull().sum()
        })
    report = pd.DataFrame(report_rows)
    save_dataframe(f"segment_report_{block_id}.csv", report)
    return report


def audit_block(df, block_id):
    audit = {
        "block": block_id,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_total": int(df.isnull().sum().sum()),
        "duplicate_total": int(df.duplicated().sum())
    }
    save_json(f"audit_block_{block_id}.json", audit)
    return audit


def export_diagnostics(df):
    # Keep the global audit because duplicate pairs can span two segments.
    audit_block(df, "all")
    for block_id, positions in enumerate(np.array_split(np.arange(len(df)), 5), start=1):
        if positions.size:
            segment = df.iloc[positions]
            audit_block(segment, block_id)
            segment_report(segment, block_id)

    features = df.drop(columns="target", errors="ignore").select_dtypes(include=[np.number])
    enriched = df.copy()
    for block_id, column in enumerate(features.columns[:3], start=1):
        series = features[column]
        enriched[f"{column}_abs_{block_id}"] = series.abs()
        enriched[f"{column}_squared_{block_id}"] = series ** 2
        enriched[f"{column}_rank_{block_id}"] = series.rank(method="average")
    save_dataframe("enriched_dataset_sample.csv", enriched.head(1000))


def create_final_report(metadata):
    lines = []
    lines.append("Data mining experiment report")
    lines.append("=" * 80)
    lines.append(f"Created: {datetime.now()}")
    lines.append("")
    for key, value in metadata.items():
        lines.append(f"{key}: {value}")
    lines.append("")
    lines.append("Files generated in mega_data_mining_outputs/")
    lines.append("=" * 80)

    for file in sorted(OUTPUT_DIR.iterdir()):
        lines.append(file.name)

    save_text("README_REPORT.txt", "\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Evaluate classifiers on seeded synthetic data.")
    parser.add_argument("--quick", action="store_true", help="Run the five-fold logistic regression benchmark only.")
    args = parser.parse_args()
    df = generate_dataset()
    if args.quick:
        _, _, X_train, X_test, y_train, _ = prepare_data(df)
        scores = cross_validate(
            build_models()["Logistic Regression"], X_train, y_train,
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
            scoring=("roc_auc", "f1"), error_score="raise",
        )
        print(f"Training rows: {len(X_train):,} | Held out: {len(X_test):,}")
        print(f"Five-fold ROC AUC: {scores['test_roc_auc'].mean():.3f}")
        print(f"Five-fold F1: {scores['test_f1'].mean():.3f}")
        return

    OUTPUT_DIR.mkdir(exist_ok=True)
    save_dataframe("raw_dataset.csv", df)

    explore_dataset(df)

    export_diagnostics(df)

    X, y, X_train, X_test, y_train, y_test = prepare_data(df)

    save_dataframe("clean_features.csv", X)
    save_dataframe("clean_target.csv", pd.DataFrame({"target": y}))

    run_dimensionality_reduction(X)

    models = build_models()
    cv_results = evaluate_models(models, X_train, y_train)

    best_model_name = cv_results.iloc[0]["model"]
    best_model = models[best_model_name]
    best_model.fit(X_train, y_train)

    base_metrics, base_predictions = evaluate_final_model(
        best_model_name,
        best_model,
        X_test,
        y_test
    )

    best_rf, rf_cv_score = tune_random_forest(X_train, y_train)

    rf_metrics, rf_predictions = evaluate_final_model(
        "Tuned Random Forest",
        best_rf,
        X_test,
        y_test
    )

    best_gb, gb_cv_score = tune_gradient_boosting(X_train, y_train)

    gb_metrics, gb_predictions = evaluate_final_model(
        "Tuned Gradient Boosting",
        best_gb,
        X_test,
        y_test
    )

    voting, stacking = build_ensemble(best_rf, best_gb, X_train, y_train)

    voting_metrics, voting_predictions = evaluate_final_model(
        "Voting Ensemble",
        voting,
        X_test,
        y_test
    )

    stacking_metrics, stacking_predictions = evaluate_final_model(
        "Stacking Ensemble",
        stacking,
        X_test,
        y_test
    )

    final_results = pd.DataFrame([
        base_metrics,
        rf_metrics,
        gb_metrics,
        voting_metrics,
        stacking_metrics
    ]).sort_values(by="roc_auc", ascending=False)

    save_dataframe("final_model_results.csv", final_results)

    # The tuned and ensemble models are comparisons. Keep the model selected
    # by training-fold scores, even if a different one tops the test table.
    final_model = best_model

    final_probs = final_model.predict_proba(X_test)[:, 1]
    threshold_analysis(final_probs, y_test)

    run_clustering(X)
    run_outlier_detection(X)
    feature_importance_report(final_model, X)

    joblib.dump(final_model, OUTPUT_DIR / "best_final_model.pkl")
    joblib.dump(best_rf, OUTPUT_DIR / "best_random_forest.pkl")
    joblib.dump(best_gb, OUTPUT_DIR / "best_gradient_boosting.pkl")
    joblib.dump(voting, OUTPUT_DIR / "voting_ensemble.pkl")
    joblib.dump(stacking, OUTPUT_DIR / "stacking_ensemble.pkl")

    metadata = {
        "dataset_rows": len(df),
        "dataset_columns": len(df.columns),
        "best_cv_model": best_model_name,
        "best_final_model": best_model_name,
        "random_forest_cv_auc": float(rf_cv_score),
        "gradient_boosting_cv_auc": float(gb_cv_score),
        "selected_model_test_roc_auc": float(base_metrics["roc_auc"])
    }

    save_json("project_metadata.json", metadata)
    create_final_report(metadata)

    print("Done.")
    print("Best final model:", best_model_name)
    print(final_results)
    print("Outputs saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
