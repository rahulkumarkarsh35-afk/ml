import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

def plot_confusion_matrix(y_true,y_pred,classes):

    cm = confusion_matrix(y_true,y_pred)

    plt.figure(figsize=(8,6))

    sns.heatmap(cm,annot=True,cmap="Blues",
                xticklabels=classes,
                yticklabels=classes)

    plt.xlabel("Predicted")
    plt.ylabel("True")

    plt.savefig("outputs/plots/confusion_matrix.png",dpi=300)