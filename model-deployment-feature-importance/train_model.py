from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

def main():
    df = pd.read_csv(BASE / "data" / "iris.csv")
    print("Dataset shape:", df.shape)
    print("\nFirst five rows:\n", df.head())
    print("\nMissing values:\n", df.isnull().sum())

    df = df.dropna(subset=FEATURES + ["species"])
    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    y = df["species"].astype(str)
    valid = X.notna().all(axis=1)
    X, y = X.loc[valid], y.loc[valid]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print("\nAccuracy:", round(accuracy_score(y_test, predictions), 3))
    print("\nClassification report:\n", classification_report(y_test, predictions))
    print("Confusion matrix (class order", list(model.classes_), "):\n",
          confusion_matrix(y_test, predictions, labels=model.classes_))

    joblib.dump({"model": model, "features": FEATURES}, BASE / "iris_model.joblib")
    print("\nSaved iris_model.joblib")

    importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    plt.figure(figsize=(8, 5))
    importance.plot(kind="barh")
    plt.title("Iris Model - Feature Importance")
    plt.xlabel("Importance score")
    plt.ylabel("Input feature")
    plt.tight_layout()
    plt.savefig(BASE / "feature_importance.png", dpi=160, bbox_inches="tight")
    plt.close()
    print("Saved feature_importance.png")
    print("Saved model reload check:", bool(joblib.load(BASE / "iris_model.joblib")["model"]))

if __name__ == "__main__":
    main()
