import torch
from torch.cuda.amp import GradScaler, autocast
from sklearn.metrics import accuracy_score
from tqdm import tqdm

class Trainer:

    def __init__(self, model, train_loader, val_loader,
                 optimizer, scheduler, loss_fn, device):

        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.device = device

        self.scaler = GradScaler()

    def train_epoch(self):

        self.model.train()

        losses = []

        for images, labels in tqdm(self.train_loader):

            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            with autocast():

                outputs = self.model(images)

                loss = self.loss_fn(outputs, labels)

            self.scaler.scale(loss).backward()

            self.scaler.step(self.optimizer)
            self.scaler.update()

            losses.append(loss.item())

        return sum(losses)/len(losses)

    def validate(self):

        self.model.eval()

        preds = []
        targets = []

        with torch.no_grad():

            for images, labels in self.val_loader:

                images = images.to(self.device)

                outputs = self.model(images)

                pred = torch.argmax(outputs,1).cpu()

                preds.extend(pred.numpy())
                targets.extend(labels.numpy())

        acc = accuracy_score(targets,preds)

        return acc