from abc import abstractmethod
import numpy as np
import numpy.typing as npt
import cv2

class ImagePreprocessor():

    @staticmethod
    def load_image(image_path: str) -> npt.NDArray[np.uint8]:

        return cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    @staticmethod
    def normalize_image(image: npt.NDArray[np.float32]) -> npt.NDArray[np.uint8]:
        min_val = np.min(image)

        normalized_img = image - min_val

        return ((normalized_img / np.max(normalized_img)) * 255).astype(np.uint8)


    @abstractmethod
    def process(self, image: npt.NDArray[np.uint8]):
        pass
