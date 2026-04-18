import torch
import torch.nn.functional as F
import numpy as np
import cv2
import os


class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer

        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):

        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):

        self.gradients = grad_output[0]

    def generate(self, image, class_idx=None):

        self.model.eval()

        output = self.model(image)

        if class_idx is None:
            class_idx = torch.argmax(output)

        self.model.zero_grad()

        loss = output[:, class_idx]
        loss.backward()

        gradients = self.gradients
        activations = self.activations

        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)

        cam = torch.sum(weights * activations, dim=1)

        cam = F.relu(cam)

        cam = cam.squeeze().detach().cpu().numpy()

        cam = cv2.resize(cam, (224, 224))

        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam


def save_gradcam(image, heatmap, path="outputs/plots/gradcam.png"):

    os.makedirs("outputs/plots", exist_ok=True)

    heatmap = np.uint8(255 * heatmap)

    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    overlay = heatmap * 0.4 + image * 0.6

    cv2.imwrite(path, overlay)