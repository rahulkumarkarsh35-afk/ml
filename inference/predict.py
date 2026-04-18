import torch
import cv2
from models.efficientnet_model import EfficientNetClassifier

def predict(image_path,model_path,classes):

    model = EfficientNetClassifier("efficientnet_b0",len(classes))

    model.load_state_dict(torch.load(model_path))
    model.eval()

    image = cv2.imread(image_path)

    image = cv2.resize(image,(224,224))

    tensor = torch.tensor(image).permute(2,0,1).float()/255
    tensor = tensor.unsqueeze(0)

    output = model(tensor)

    prob = torch.softmax(output,1)

    pred = torch.argmax(prob)

    print("Prediction:",classes[pred])