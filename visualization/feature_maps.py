import torch
import matplotlib.pyplot as plt

def visualize_feature_maps(model, image):

    features = []

    def hook(module,input,output):
        features.append(output)

    handle = model.model.features[0].register_forward_hook(hook)

    model(image.unsqueeze(0))

    fmap = features[0][0]

    fig, ax = plt.subplots(4,4, figsize=(8,8))

    for i in range(16):

        ax[i//4,i%4].imshow(fmap[i].cpu().detach())
        ax[i//4,i%4].axis("off")

    plt.savefig("outputs/feature_maps/maps.png")