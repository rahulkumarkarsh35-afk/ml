import torch
import matplotlib.pyplot as plt
import os


def visualize_feature_maps(model, image, layer=None):

    os.makedirs("outputs/feature_maps", exist_ok=True)

    features = []

    if layer is None:
        layer = model.model.features[0]

    def hook(module, input, output):

        features.append(output.detach())

    handle = layer.register_forward_hook(hook)

    model.eval()

    with torch.no_grad():

        model(image.unsqueeze(0))

    handle.remove()

    fmap = features[0][0]

    num_maps = min(16, fmap.shape[0])

    fig, ax = plt.subplots(4, 4, figsize=(8, 8))

    for i in range(num_maps):

        ax[i // 4, i % 4].imshow(fmap[i].cpu(), cmap="viridis")
        ax[i // 4, i % 4].axis("off")

    plt.tight_layout()

    plt.savefig("outputs/feature_maps/maps.png")

    plt.close()