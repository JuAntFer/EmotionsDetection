import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import sklearn


def train_model(data_file="data.txt", model_file="model.pkl", plot_cm=True):
    """
    Train a RandomForest model on landmark dataset safely.
    """

    print(f"📝 Scikit-learn version: {sklearn.__version__}")
    # Load dataset
    data = np.loadtxt(data_file)
    X, Y = data[:, :-1], data[:, -1]

    # Split data
    x_train, x_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.2, stratify=Y, random_state=42
    )

    # Define model
    rf_classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )

    # Train
    rf_classifier.fit(x_train, y_train)

    # Evaluate
    y_pred = rf_classifier.predict(x_test)
    print(f"✅ Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")
    print("\n📊 Classification Report:\n", classification_report(y_test, y_pred))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    if plot_cm:
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.title("Confusion Matrix")
        plt.show()

    # Cross-validation
    scores = cross_val_score(rf_classifier, X, Y, cv=5)
    print(f"🔄 Cross-validation Accuracy: {scores.mean()*100:.2f}% (+/- {scores.std()*100:.2f})")

    # Save model with joblib
    joblib.dump(rf_classifier, model_file, protocol=4)  # protocol=4 ensures backward compatibility
    print(f"💾 Model saved to {model_file} (sklearn {sklearn.__version__})")

    return rf_classifier


if __name__ == "__main__":
    train_model()


