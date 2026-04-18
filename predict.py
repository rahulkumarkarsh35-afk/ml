import torch
import numpy as np
import cv2
import torch.nn.functional as F
from models.efficientnet_model import EfficientNetClassifier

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
model.load_state_dict(torch.load("outputs/model.pth", map_location=device))
model.to(device)
model.eval()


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
# Heatmap generation
# -----------------------------
def generate_heatmap(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    heatmap = cv2.applyColorMap(gray, cv2.COLORMAP_JET)

    heatmap = cv2.addWeighted(image, 0.6, heatmap, 0.4, 0)

    return heatmap


# -----------------------------
# Contour detection
# -----------------------------
def generate_contour(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (5,5), 0)

    edges = cv2.Canny(blur, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    contour_img = image.copy()

    cv2.drawContours(contour_img, contours, -1, (0,255,0), 2)

    return contour_img


# -----------------------------
# Prediction Function
# -----------------------------
def predict(image):

    tensor = preprocess(image)

    with torch.no_grad():
        output = model(tensor)

    probs = F.softmax(output, dim=1)

    pred_index = torch.argmax(probs).item()
    pred_class = CLASSES[pred_index]

    prob_dict = {
        CLASSES[i]: float(probs[0][i])
        for i in range(len(CLASSES))
    }

    heatmap = generate_heatmap(image)
    contour_img = generate_contour(image)

    return pred_class, prob_dict, heatmap, contour_img