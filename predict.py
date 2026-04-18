import torch
import numpy as np
import cv2
import torch.nn.functional as F
import os

from models.efficientnet_model import EfficientNetClassifier

# visualization modules
from visualization.gradcam import GradCAM, save_gradcam
from visualization.contour_segmentation import extract_regions
from visualization.feature_maps import visualize_feature_maps


# -----------------------------
# PlantVillage Classes
# -----------------------------
CLASSES = [
"Apple___Apple_scab",
"Apple___Black_rot",
"Apple___Cedar_apple_rust",
"Apple___healthy",
"Blueberry___healthy",
"Cherry_(including_sour)___Powdery_mildew",
"Cherry_(including_sour)___healthy",
"Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
"Corn_(maize)___Common_rust",
"Corn_(maize)___Northern_Leaf_Blight",
"Corn_(maize)___healthy",
"Grape___Black_rot",
"Grape___Esca_(Black_Measles)",
"Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
"Grape___healthy",
"Orange___Haunglongbing_(Citrus_greening)",
"Peach___Bacterial_spot",
"Peach___healthy",
"Pepper,_bell___Bacterial_spot",
"Pepper,_bell___healthy",
"Potato___Early_blight",
"Potato___Late_blight",
"Potato___healthy",
"Raspberry___healthy",
"Soybean___healthy",
"Squash___Powdery_mildew",
"Strawberry___Leaf_scorch",
"Strawberry___healthy",
"Tomato___Bacterial_spot",
"Tomato___Early_blight",
"Tomato___Late_blight",
"Tomato___Leaf_Mold",
"Tomato___Septoria_leaf_spot",
"Tomato___Spider_mites Two-spotted_spider_mite",
"Tomato___Target_Spot",
"Tomato___Tomato_Yellow_Leaf_Curl_Virus",
"Tomato___Tomato_mosaic_virus",
"Tomato___healthy"
]


# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------
# Load Model
# -----------------------------
model = EfficientNetClassifier(num_classes=len(CLASSES))

model.load_state_dict(
    torch.load("outputs/model.pth", map_location=device)
)

model.to(device)
model.eval()


# -----------------------------
# GradCAM Setup
# -----------------------------
target_layer = model.model.features[-1]

gradcam = GradCAM(model, target_layer)


# -----------------------------
# Output Directories
# -----------------------------
os.makedirs("outputs/plots", exist_ok=True)
os.makedirs("outputs/feature_maps", exist_ok=True)


# -----------------------------
# Image Preprocessing
# -----------------------------
def preprocess(image):

    img = cv2.resize(image, (224, 224))

    img = img.astype(np.float32) / 255.0

    tensor = torch.from_numpy(img).permute(2,0,1)

    tensor = tensor.unsqueeze(0)

    tensor = tensor.to(device)

    return tensor


# -----------------------------
# Prediction Function
# -----------------------------
def predict(image):

    # ensure uint8 image
    image = np.clip(image, 0, 255).astype("uint8")

    tensor = preprocess(image)

    # -----------------------------
    # Model Prediction
    # -----------------------------
    with torch.no_grad():

        output = model(tensor)

    probs = F.softmax(output, dim=1)

    pred_index = torch.argmax(probs).item()

    pred_class = CLASSES[pred_index]

    prob_dict = {
        CLASSES[i]: float(probs[0][i])
        for i in range(len(CLASSES))
    }

    image_resized = cv2.resize(image, (224,224))


    # -----------------------------
    # GradCAM Visualization
    # -----------------------------
    heatmap = gradcam.generate(tensor, pred_index)

    save_gradcam(
        image_resized,
        heatmap,
        "outputs/plots/gradcam.png"
    )

    heatmap_img = cv2.imread("outputs/plots/gradcam.png")


    # -----------------------------
    # Contour Segmentation
    # -----------------------------
    contour_img = extract_regions(image_resized, heatmap)

    cv2.imwrite(
        "outputs/plots/contours.png",
        contour_img
    )


    # -----------------------------
    # Feature Map Visualization
    # -----------------------------
    visualize_feature_maps(
        model,
        preprocess(image_resized).squeeze(0),
        layer=model.model.features[0]
    )


    # -----------------------------
    # Return Results (for Gradio UI)
    # -----------------------------
    return pred_class, prob_dict, heatmap_img, contour_img