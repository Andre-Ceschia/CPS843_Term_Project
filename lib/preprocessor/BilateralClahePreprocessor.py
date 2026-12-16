from .ImagePreprocessor import ImagePreprocessor
from .BilateralFilterPreprocessor import BilateralFilterPreprocessor
from .ClahePreprocessor import ClahePreprocessor
import numpy as np
import numpy.typing as npt


class BilateralClahePreprocessor(ImagePreprocessor):

    def __init__(self):
        self.bilateral_preprocessor = BilateralFilterPreprocessor()
        self.clahe_preprocessor = ClahePreprocessor()

    def process(self, image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        filtered_img = self.bilateral_preprocessor.process(image)
        return self.clahe_preprocessor.process(filtered_img)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    pre = BilateralClahePreprocessor()
    og_img = pre.load_image("./data/raw/malignant/malignant (1).png")
    post_img = pre.process(og_img)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(og_img, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original")
    axes[1].imshow(post_img, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Bilateral + CLAHE")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    plt.show()
