import os
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)

# =========================
# PATHS
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_DIR = os.path.join(BASE_DIR, "dataset_split", "test")
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")

CONF_MATRIX_DIR = os.path.join(BASE_DIR, "outputs", "confusion_matrices")
GRAPHS_DIR = os.path.join(BASE_DIR, "outputs", "graphs")
REPORTS_DIR = os.path.join(BASE_DIR, "outputs", "reports")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

os.makedirs(CONF_MATRIX_DIR, exist_ok=True)
os.makedirs(GRAPHS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


def main():
    # =========================
    # DATA LOADER
    # =========================
    test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1.0 / 255)

    test_gen = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        shuffle=False,
    )

    y_true = test_gen.classes
    class_names = list(test_gen.class_indices.keys())

    # =========================
    # LOAD MODELS
    # =========================
    models = {
        "CNN_scratch": tf.keras.models.load_model(
            os.path.join(MODELS_DIR, "cnn_scratch.keras")
        ),
        "MobileNet": tf.keras.models.load_model(
            os.path.join(MODELS_DIR, "best_mobilenet.keras")
        ),
    }

    results = {}

    # =========================
    # EVALUATION LOOP
    # =========================
    for name, model in models.items():
        print(f"\nEvaluating {name}...")

        y_prob = model.predict(test_gen).flatten()
        y_pred = (y_prob > 0.5).astype(int)

        # METRICS
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred)
        rec = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        auc = roc_auc_score(y_true, y_prob)

        results[name] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "roc_auc": auc,
        }

        cls_report = classification_report(y_true, y_pred, target_names=class_names)

        print(f"\n{name} Results")
        print(f"Accuracy : {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall   : {rec:.4f}")
        print(f"F1-score : {f1:.4f}")
        print(f"ROC AUC  : {auc:.4f}")
        print("\nClassification Report:")
        print(cls_report)

        # CONFUSION MATRIX
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
        )
        plt.title(f"{name} Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(os.path.join(CONF_MATRIX_DIR, f"{name}_confusion_matrix.png"))
        plt.close()

        # ROC CURVE
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})")
        plt.plot([0, 1], [0, 1], "k--", label="Random")
        plt.title(f"{name} ROC Curve")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(os.path.join(GRAPHS_DIR, f"{name}_roc_curve.png"))
        plt.close()

        # SAVE REPORT
        report_path = os.path.join(REPORTS_DIR, f"{name}_report.txt")
        with open(report_path, "w") as f:
            f.write(f"{name} Evaluation Report\n\n")
            f.write(f"Accuracy : {acc:.4f}\n")
            f.write(f"Precision: {prec:.4f}\n")
            f.write(f"Recall   : {rec:.4f}\n")
            f.write(f"F1-score : {f1:.4f}\n")
            f.write(f"ROC AUC  : {auc:.4f}\n\n")
            f.write(cls_report)

    # FINAL COMPARISON REPORT
    comparison_path = os.path.join(REPORTS_DIR, "final_comparison.txt")
    lines = ["FINAL MODEL COMPARISON\n"]
    for name, metrics in results.items():
        lines.append(f"\n{name}\n")
        lines.append(f"Accuracy : {metrics['accuracy']:.4f}\n")
        lines.append(f"Precision: {metrics['precision']:.4f}\n")
        lines.append(f"Recall   : {metrics['recall']:.4f}\n")
        lines.append(f"F1-score : {metrics['f1']:.4f}\n")
        lines.append(f"ROC AUC  : {metrics['roc_auc']:.4f}\n")
        lines.append("\n--------------------------\n")

    with open(comparison_path, "w") as f:
        f.writelines(lines)

    print("\n" + "".join(lines))


if __name__ == "__main__":
    main()
