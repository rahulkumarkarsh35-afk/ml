import gradio as gr
import torch
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from models.efficientnet_model import EfficientNetClassifier
from visualization.gradcam import GradCAM
from visualization.contour_segmentation import extract_regions


MODEL_PATH = "outputs/checkpoints/best_model.pth"
CLASSES = ["class1", "class2", "class3"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = EfficientNetClassifier("efficientnet_b0", len(CLASSES))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()


# GradCAM target layer
target_layer = model.model.features[-1]

gradcam = GradCAM(model, target_layer)


def preprocess(image):

    image = cv2.resize(image, (224,224))

    tensor = torch.tensor(image).permute(2,0,1).float()/255
    tensor = tensor.unsqueeze(0)

    return tensor.to(device)


def predict(image):

    img = np.array(image)

    tensor = preprocess(img)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs,1)[0]

    pred_idx = torch.argmax(probs).item()

    pred_class = CLASSES[pred_idx]

    prob_dict = {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}

    # GradCAM
    heatmap = gradcam.generate(tensor, pred_idx)

    heatmap = cv2.resize(heatmap,(224,224))

    heatmap_color = cv2.applyColorMap(
        np.uint8(255*heatmap),
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(img,0.6,heatmap_color,0.4,0)

    contour_img = extract_regions(img.copy(), heatmap)

    return pred_class, prob_dict, overlay, contour_img


with gr.Blocks(title="EfficientNet Visual AI Explorer") as demo:

    gr.Markdown("# EfficientNet Image Classification + Explainability")

    with gr.Row():

        image_input = gr.Image(type="pil", label="Upload Image")

    with gr.Row():

        pred_label = gr.Label(num_top_classes=3)

    with gr.Row():

        heatmap_img = gr.Image(label="Grad-CAM Attention")
        contour_img = gr.Image(label="Detected Regions")

    btn = gr.Button("Run Inference")

    btn.click(
        predict,
        inputs=image_input,
        outputs=[pred_label, pred_label, heatmap_img, contour_img]
    )

demo.launch()