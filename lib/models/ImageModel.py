from abc import ABC, abstractmethod
import numpy as np
import numpy.typing as npt


class ImageModel(ABC):

    @abstractmethod
    def fit(self, images, labels, validation_data=None):

        pass

    @abstractmethod
    def predict(self, image: npt.NDArray[np.uint8], return_scores=False):

        pass
