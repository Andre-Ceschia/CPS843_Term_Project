from .ImageModel import ImageModel
import cv2
import numpy as np
import numpy.typing as npt
from skimage.feature import hog
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm.auto import tqdm


class HogSvmModel(ImageModel):

    def __init__(self, C: float = 1.0, kernel: str = "rbf"):

        self.image_size = (224, 224)

        self.orientations = 9

        self.pixels_per_cell = (8, 8)

        self.cells_per_block = (2, 2)

        self.model = make_pipeline(
            StandardScaler(),
            SVC(C=C, kernel=kernel, gamma="scale", class_weight="balanced"),
        )

    def _extract_features(self, image: npt.NDArray[np.uint8]):

        resized_img = cv2.resize(image, self.image_size, interpolation=cv2.INTER_LINEAR)

        return hog(
            resized_img,
            orientations=self.orientations,
            pixels_per_cell=self.pixels_per_cell,
            cells_per_block=self.cells_per_block,
            block_norm="L2-Hys",
            feature_vector=True,
        )

    def fit(self, images, labels, validation_data=None):

        features = np.stack([
            self._extract_features(image) for image in tqdm(
                images, desc="Training HOG features", unit="image", leave=False
            )
        ])

        self.model.fit(features, labels)

        self.validation_accuracy_ = None

        if validation_data is not None:

            val_images, val_labels = validation_data

            val_features = np.stack([
                self._extract_features(image) for image in tqdm(
                    val_images, desc="Validation HOG features", unit="image", leave=False
                )
            ])

            self.validation_accuracy_ = self.model.score(val_features, val_labels)

        return self

    def predict(self, image: npt.NDArray[np.uint8], return_scores=False):

        features = self._extract_features(image).reshape(1, -1)

        prediction = int(self.model.predict(features)[0])

        if return_scores:

            scores = self.model.decision_function(features)[0]

            if np.ndim(scores) == 0:

                scores = np.array([-scores, scores])

            return prediction, scores

        return prediction

    def decision_function(self, image: npt.NDArray[np.uint8]):

        features = self._extract_features(image).reshape(1, -1)

        scores = self.model.decision_function(features)[0]

        return float(scores) if np.ndim(scores) == 0 else scores


