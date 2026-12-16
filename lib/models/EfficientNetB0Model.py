from .NeuralImageModel import NeuralImageModel
from torch import nn
from torchvision import models


class EfficientNetB0Model(NeuralImageModel):

    def __init__(self, num_classes: int = 3, pretrained: bool = True,
                 epochs=10, batch_size=16, learning_rate=1e-4, device="cpu"):

        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1

        model = models.efficientnet_b0(weights=weights if pretrained else None)

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features, num_classes
        )

        input_config = weights.transforms()

        super().__init__(model, mean=input_config.mean, std=input_config.std,
                         epochs=epochs, batch_size=batch_size,
                         learning_rate=learning_rate, device=device)


