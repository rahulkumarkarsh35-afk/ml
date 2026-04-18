import sys
import os

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import gradio as gr
import cv2
from predict import predict


def inference(image):
    """
    Runs model prediction on uploaded image
    """

    # Convert RGB (Gradio) to BGR (OpenCV)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    pred_class, prob_dict, heatmap, contour = predict(image)

    return pred_class, prob_dict, heatmap, contour


with gr.Blocks() as demo:

    gr.Markdown("# 🌿 Plant Disease Detection")
    gr.Markdown("Upload a leaf image to detect plant disease.")

    with gr.Row():
        image_input = gr.Image(type="numpy", label="Upload Leaf Image")

    with gr.Row():
        pred_label = gr.Textbox(label="Prediction")
        prob_label = gr.Label(num_top_classes=5)

    with gr.Row():
        heatmap_img = gr.Image(label="Heatmap")
        contour_img = gr.Image(label="Contour")

    predict_btn = gr.Button("Predict")

    predict_btn.click(
        inference,
        inputs=image_input,
        outputs=[pred_label, prob_label, heatmap_img, contour_img]
    )


if __name__ == "__main__":
    demo.launch()