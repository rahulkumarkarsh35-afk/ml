import os
import torch
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "outputs", "model.pth")
DATA_PATH = os.path.join(BASE_DIR, "dataset", "test")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "plots")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading model...")

model = torchvision.models.efficientnet_b0()
model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 38)

state_dict = torch.load(MODEL_PATH, map_location="cpu")

new_state_dict = {}

for k, v in state_dict.items():
    if k.startswith("model."):
        new_key = k.replace("model.", "")
    else:
        new_key = k
    new_state_dict[new_key] = v

model.load_state_dict(new_state_dict)

model.eval()

print("Model loaded successfully")

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

dataset = ImageFolder(DATA_PATH, transform=transform)
loader = DataLoader(dataset, batch_size=32, shuffle=False)

classes = dataset.classes

y_true = []
y_pred = []

print("Running evaluation...")

with torch.no_grad():

    for images, labels in loader:

        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)

        y_true.extend(labels.numpy())
        y_pred.extend(preds.numpy())

y_true = np.array(y_true)
y_pred = np.array(y_pred)

cm = confusion_matrix(y_true, y_pred)

print("\nClass Accuracy")

acc = cm.diagonal() / cm.sum(axis=1)

for i, c in enumerate(classes):
    print(c, ":", round(acc[i],3))

plt.figure(figsize=(22,18))

sns.heatmap(
    cm,
    cmap="Blues",
    annot=True,          # shows numbers inside boxes
    fmt="d",             # integer format
    xticklabels=classes,
    yticklabels=classes,
    linewidths=0.5,
    linecolor="gray"
)

plt.xticks(rotation=90, fontsize=6)
plt.yticks(rotation=0, fontsize=6)

plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("PlantVillage Confusion Matrix")

save_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")

plt.tight_layout()
plt.savefig(save_path, dpi=300)

print("\nConfusion matrix saved to:")
print(save_path)