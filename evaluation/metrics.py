import numpy as np
from sklearn.metrics import confusion_matrix


def compute_confusion_matrix(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)


def class_accuracy(cm, classes):
    acc = cm.diagonal() / cm.sum(axis=1)

    print("\n📊 Class-wise Accuracy:\n")
    for i, c in enumerate(classes):
        print(f"{c}: {acc[i]:.2f}")


def top_confusions(cm, classes, k=10):
    cm_copy = cm.copy()
    np.fill_diagonal(cm_copy, 0)

    pairs = []

    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm_copy[i][j] > 0:
                pairs.append((classes[i], classes[j], cm_copy[i][j]))

    pairs.sort(key=lambda x: x[2], reverse=True)

    print("\n🔥 Top Confusions:")
    for p in pairs[:k]:
        print(f"{p[0]} → {p[1]} : {p[2]}")