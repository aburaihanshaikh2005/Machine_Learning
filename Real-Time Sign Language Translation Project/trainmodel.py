import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)

DATA_FILE = "dataset/alphabet_data.csv"
MODEL_FILE = "models/random_forest_model.pkl"
GRAPH_DIR = "graphs"

os.makedirs("models", exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)

if not os.path.exists(DATA_FILE):
    raise SystemExit("Dataset not found. Run collect_data.py first.")

df = pd.read_csv(DATA_FILE, header=None)
if df.empty or df.shape[1] != 64:
    raise SystemExit("Dataset is empty or invalid. Expected 1 label + 63 landmark values.")

df = df.dropna()
X = df.iloc[:, 1:].astype(float).values
y = df.iloc[:, 0].astype(str).values

class_counts = pd.Series(y).value_counts().sort_index()
print("\nSamples per sign:")
print(class_counts)

if len(class_counts) < 2:
    raise SystemExit(
        "\nYou have collected only one sign. Collect at least TWO different signs "
        "before training a classifier."
    )
if class_counts.min() < 2:
    raise SystemExit(
        "\nEvery sign needs at least 2 samples for a stratified train/test split. "
        "Collect more samples for: " +
        ", ".join(class_counts[class_counts < 2].index.astype(str))
    )

# Stratified split keeps examples of each sign in both sets.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions) * 100

print(f"\nTest accuracy: {accuracy:.2f}%")
print("\nClassification report:")
print(classification_report(y_test, predictions, zero_division=0))

joblib.dump(model, MODEL_FILE)
print(f"\nModel saved to: {MODEL_FILE}")

# Graph 1: number of samples collected for each sign.
plt.figure(figsize=(10, 5))
class_counts.plot(kind="bar")
plt.title("Number of Training Samples per Sign")
plt.xlabel("Sign")
plt.ylabel("Number of samples")
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "class_distribution.png"), dpi=150)
plt.close()

# Graph 2: confusion matrix.
cm = confusion_matrix(y_test, predictions, labels=model.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
fig, ax = plt.subplots(figsize=(max(6, len(model.classes_) * 0.7),
                                max(5, len(model.classes_) * 0.6)))
disp.plot(ax=ax, cmap="Blues", values_format="d", xticks_rotation=45)
plt.title("Random Forest Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "confusion_matrix.png"), dpi=150)
plt.close()

# Graph 3: top 20 landmark-coordinate feature importances.
importances = pd.Series(model.feature_importances_).sort_values(ascending=False).head(20)
plt.figure(figsize=(10, 6))
importances.sort_values().plot(kind="barh")
plt.title("Top 20 Important Hand Landmark Features")
plt.xlabel("Feature importance")
plt.ylabel("Feature index")
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "feature_importance.png"), dpi=150)
plt.close()

# Text file with accuracy for later reference.
with open(os.path.join(GRAPH_DIR, "training_results.txt"), "w") as f:
    f.write(f"Test accuracy: {accuracy:.2f}%\n\n")
    f.write(classification_report(y_test, predictions, zero_division=0))

print("\nGraphs saved in the 'graphs' folder:")
print("1. class_distribution.png")
print("2. confusion_matrix.png")
print("3. feature_importance.png")
print("\nYou can now run real_time.py.")
