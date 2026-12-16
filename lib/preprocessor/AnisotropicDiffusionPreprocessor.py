from .ImagePreprocessor import ImagePreprocessor
import numpy as np
import numpy.typing as npt
import SimpleITK as sitk


class AnisotropicDiffusionPreprocessor(ImagePreprocessor):

    def __init__(self):
        self.diffusion_inst = sitk.GradientAnisotropicDiffusionImageFilter()
        self.diffusion_inst.SetNumberOfIterations(5)
        self.diffusion_inst.SetTimeStep(0.0625)
        self.diffusion_inst.SetConductanceParameter(3.0)

    def process(self, image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        sitk_image = sitk.GetImageFromArray(image.astype(np.float32))
        processed_img = self.diffusion_inst.Execute(sitk_image)
        processed_img = sitk.GetArrayFromImage(processed_img)
        return self.normalize_image(processed_img)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    pre = AnisotropicDiffusionPreprocessor()
    og_img = pre.load_image("./data/raw/malignant/malignant (1).png")
    post_img = pre.process(og_img)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(og_img, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original")
    axes[1].imshow(post_img, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Anisotropic diffusion")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    plt.show()
