from .ImagePreprocessor import ImagePreprocessor
import numpy as np
import numpy.typing as npt

class IdentityPreproccessor(ImagePreprocessor):

    def __init__(self):
        pass

    def process(self, image: npt.NDArray[np.uint8]):

        return image

if __name__ == "__main__":

    pro = IdentityPreproccessor()

    ret = pro.load_image("./data/train/normal/normal (2).png")

    print(pro.process(ret))