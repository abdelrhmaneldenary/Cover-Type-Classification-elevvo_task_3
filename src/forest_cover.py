# src/forest_cover.py

from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

def load_data():
    """Load the Covertype dataset."""
    data = fetch_covtype(as_frame=True)
    X = data.data
    y = data.target
    return X, y

def preprocess_data(X, y):
    """Scale features and split into train/test."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    return X_train, X_test, y_train, y_test

def train_and_evaluate(X_train, X_test, y_train, y_test):
    """Train RandomForest and evaluate."""
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    joblib.dump(model, "results/model.pkl")

    with open("results/metrics.txt", "w") as f:
        f.write(report)

    return model, cm, report

def plot_confusion_matrix(cm):
    """Save confusion matrix plot."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.savefig("results/confusion_matrix.png")
    plt.close()

def plot_feature_importance(model, feature_names):
    """Save feature importance plot."""
    importances = model.feature_importances_
    sorted_idx = importances.argsort()

    plt.figure(figsize=(10, 8))
    plt.barh(range(len(importances)), importances[sorted_idx])
    plt.yticks(range(len(importances)), [feature_names[i] for i in sorted_idx])
    plt.xlabel("Feature Importance")
    plt.savefig("results/feature_importance.png")
    plt.close()

def main():
    """Full pipeline — returns values for notebook use."""
    X, y = load_data()
    X_train, X_test, y_train, y_test = preprocess_data(X, y)
    model, cm, report = train_and_evaluate(X_train, X_test, y_train, y_test)

    plot_confusion_matrix(cm)
    plot_feature_importance(model, X.columns)

    return model, cm, report, X.columns

if __name__ == "__main__":
    main()
