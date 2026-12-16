from .NeuralImageModel import NeuralImageModel
import timm


class DeiTTinyModel(NeuralImageModel):

    def __init__(self, num_classes: int = 3, pretrained: bool = True,
                 epochs=10, batch_size=16, learning_rate=1e-4, device="cpu"):

        model = timm.create_model(
            "deit_tiny_patch16_224.fb_in1k",
            pretrained=pretrained,
            num_classes=num_classes,
        )

        input_config = timm.data.resolve_model_data_config(model)

        super().__init__(
            model, mean=input_config["mean"], std=input_config["std"],
            epochs=epochs, batch_size=batch_size,
            learning_rate=learning_rate, device=device,
        )
