from .ImageModel import ImageModel
import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm


class _ImageDataset(Dataset):

    def __init__(self, images, labels, transform):

        if len(images) != len(labels) or len(images) == 0:

            raise ValueError("Supply a nonempty image collection with one label per image.")

        self.images = images

        self.labels = torch.as_tensor(labels, dtype=torch.long)

        self.transform = transform

    def __len__(self):

        return len(self.images)

    def __getitem__(self, index):

        return self.transform(self.images[index]), self.labels[index]


class NeuralImageModel(nn.Module, ImageModel):

    def __init__(self, model: nn.Module, mean, std, epochs=10,
                 batch_size=16, learning_rate=1e-4, device="cpu"):

        super().__init__()

        if epochs < 1 or batch_size < 1 or learning_rate <= 0:

            raise ValueError("epochs, batch_size and learning_rate must be positive.")

        self.model = model

        self.epochs = epochs

        self.batch_size = batch_size

        self.learning_rate = learning_rate

        self.to(device)

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    def _prepare_image(self, image: npt.NDArray[np.uint8]) -> torch.Tensor:

        return self.transform(image)

    def forward(self, images: torch.Tensor) -> torch.Tensor:

        return self.model(images)

    def fit(self, images, labels, validation_data=None):

        train_loader = DataLoader(
            _ImageDataset(images, labels, self.transform),
            batch_size=self.batch_size, shuffle=True,
        )

        val_loader = None

        if validation_data is not None:

            val_images, val_labels = validation_data

            val_loader = DataLoader(
                _ImageDataset(val_images, val_labels, self.transform),
                batch_size=self.batch_size, shuffle=False,
            )

        device = next(self.parameters()).device

        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)

        criterion = nn.CrossEntropyLoss()

        self.history_ = []

        best_loss = float("inf")

        best_weights = None

        epoch_progress = tqdm(
            range(self.epochs), desc=f"{type(self).__name__} epochs", unit="epoch"
        )

        for epoch in epoch_progress:

            self.train()

            total_loss = 0.0

            train_progress = tqdm(
                train_loader, desc="Training batches", unit="batch", leave=False
            )

            for batch, targets in train_progress:

                batch, targets = batch.to(device), targets.to(device)

                optimizer.zero_grad(set_to_none=True)

                loss = criterion(self(batch), targets)

                loss.backward()

                optimizer.step()

                total_loss += loss.item() * targets.size(0)

                train_progress.set_postfix(loss=f"{loss.item():.4f}", refresh=False)

            metrics = {
                "epoch": epoch + 1,
                "train_loss": total_loss / len(train_loader.dataset),
            }

            if val_loader is not None:

                self.eval()

                val_loss = 0.0

                correct = 0

                with torch.inference_mode():

                    for batch, targets in tqdm(
                        val_loader, desc="Validation batches", unit="batch", leave=False
                    ):

                        batch, targets = batch.to(device), targets.to(device)

                        logits = self(batch)

                        val_loss += criterion(logits, targets).item() * targets.size(0)

                        correct += (logits.argmax(dim=1) == targets).sum().item()

                val_loss /= len(val_loader.dataset)

                metrics["val_loss"] = val_loss

                metrics["val_accuracy"] = correct / len(val_loader.dataset)

                if val_loss < best_loss:

                    best_loss = val_loss

                    best_weights = {
                        key: value.detach().cpu().clone()
                        for key, value in self.state_dict().items()
                    }

            self.history_.append(metrics)

            progress_metrics = {"loss": f"{metrics['train_loss']:.4f}"}

            if val_loader is not None:

                progress_metrics.update(
                    val_loss=f"{metrics['val_loss']:.4f}",
                    val_accuracy=f"{metrics['val_accuracy']:.2%}",
                )

            epoch_progress.set_postfix(progress_metrics)

        if best_weights is not None:

            self.load_state_dict(best_weights)

        self.eval()

        return self

    def predict(self, image: npt.NDArray[np.uint8], return_scores=False):

        device = next(self.parameters()).device

        batch = self._prepare_image(image).unsqueeze(0).to(device)

        was_training = self.training

        self.eval()

        try:

            with torch.inference_mode():

                probabilities = self(batch).softmax(dim=1)[0].cpu().numpy()

                prediction = int(probabilities.argmax())

                if return_scores:

                    return prediction, probabilities

                return prediction
        finally:

            self.train(was_training)
