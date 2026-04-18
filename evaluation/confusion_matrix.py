import os
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


def plot_confusion_matrix(y_true, y_pred, classes, normalize=True, save_path=None):

    if save_path is None:
        save_path = os.path.join("outputs", "plots", "confusion_matrix.png")

    save_path = os.path.abspath(save_path)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)

    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    plt.figure(figsize=(22, 18))

    sns.heatmap(
        cm,
        cmap="Blues",
        annot=False,
        xticklabels=classes,
        yticklabels=classes,
        linewidths=0.3
    )

    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("PlantVillage Confusion Matrix")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("✅ Saved confusion matrix at:", save_path)