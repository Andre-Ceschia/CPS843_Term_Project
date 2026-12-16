from .ImagePreprocessor import ImagePreprocessor
import numpy as np
import numpy.typing as npt
import cv2


class CannyPreprocessor(ImagePreprocessor):

    def __init__(self):
        self.threshold1 = 30
        self.threshold2 = 75
        self.gaussian_kernel_size = (9, 9)
        self.gaussian_sigma = 2.0

    def process(self, image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        smoothed_img = cv2.GaussianBlur(
            image, self.gaussian_kernel_size, sigmaX=self.gaussian_sigma
        )
        return cv2.Canny(smoothed_img, self.threshold1, self.threshold2)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    pre = CannyPreprocessor()
    og_img = pre.load_image("./data/raw/malignant/malignant (1).png")
    post_img = pre.process(og_img)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(og_img, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original")
    axes[1].imshow(post_img, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Gaussian smoothing + Canny")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    plt.show()
