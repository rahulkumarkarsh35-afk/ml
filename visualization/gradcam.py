import torch
import cv2
import numpy as np

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.gradients = None

        target_layer.register_backward_hook(self.save_gradient)

    def save_gradient(self,module,grad_input,grad_output):

        self.gradients = grad_output[0]

    def generate(self, image, class_idx):

        output = self.model(image)

        self.model.zero_grad()

        loss = output[:,class_idx]

        loss.backward()

        gradients = self.gradients

        weights = torch.mean(gradients, dim=(2,3))

        cam = torch.sum(weights[:,:,None,None] *
                        image, dim=1)

        cam = cam.squeeze().detach().cpu().numpy()

        cam = cv2.resize(cam,(224,224))

        cam = (cam - cam.min())/(cam.max()-cam.min())

        return cam