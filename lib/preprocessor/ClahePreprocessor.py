from .ImagePreprocessor import ImagePreprocessor
import numpy as np
import numpy.typing as npt
import cv2

class ClahePreprocessor(ImagePreprocessor):

    def __init__(self):

        self.clahe_inst = cv2.createCLAHE(
            clipLimit=1.0,
            tileGridSize=(4, 4)
        )

    def process(self, image: npt.NDArray[np.uint8]):

        return self.clahe_inst.apply(image)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    pre = ClahePreprocessor()

    og_img = ClahePreprocessor.load_image("./data/raw/malignant/malignant (1).png")
    post_img = pre.process(og_img)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(og_img, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original")
    axes[1].imshow(post_img, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("CLAHE")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    plt.show()




