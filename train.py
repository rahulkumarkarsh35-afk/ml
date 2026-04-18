import yaml
import torch
import os
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from data.dataset_loader import ImageDataset
from data.augmentations import train_transforms, val_transforms
from models.efficientnet_model import EfficientNetClassifier
from training.trainer import Trainer
from training.losses import get_loss
from training.scheduler import get_scheduler


def main():

    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs("outputs", exist_ok=True)

    # TensorBoard logger
    writer = SummaryWriter("runs/efficientnet_experiment")

    train_dataset = ImageDataset(
        root=f"{config['dataset']['root']}/train",
        transform=train_transforms(config['dataset']['image_size'])
    )

    val_dataset = ImageDataset(
        root=f"{config['dataset']['root']}/val",
        transform=val_transforms(config['dataset']['image_size'])
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['dataset']['batch_size'],
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['dataset']['batch_size']
    )

    model = EfficientNetClassifier(
        config['model']['backbone'],
        config['dataset']['num_classes']
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['training']['lr']
    )

    scheduler = get_scheduler(
        optimizer,
        config['training']['epochs']
    )

    loss_fn = get_loss(config['training']['label_smoothing'])

    trainer = Trainer(
        model,
        train_loader,
        val_loader,
        optimizer,
        scheduler,
        loss_fn,
        device
    )

    best_acc = 0

    for epoch in range(config['training']['epochs']):

        train_loss = trainer.train_epoch()
        val_acc = trainer.validate()

        print(f"Epoch {epoch+1}")
        print("Train Loss:", train_loss)
        print("Val Acc:", val_acc)

        # TensorBoard logs
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Accuracy/val", val_acc, epoch)

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "outputs/model.pth")
            print("✅ Best model saved")

        scheduler.step()

    writer.close()


if __name__ == "__main__":
    main()