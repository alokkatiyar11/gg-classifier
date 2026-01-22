"""
CNN Model Service for Image Classification
@author: Alok Katiyar
Seattle University, ARIN 5360
@see: https://catalog.seattleu.edu/preview_course_nopop.php?catoid=55&coid=190380
@version: 0.1.0+w26
"""

import io
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sympy import true
from torchvision import transforms


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 10, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(10, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)  # flatten all dimensions except batch
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class ModelService:
    """Service for loading model and running inference."""

    def __init__(self, model_path: str):
        """
        Initialize the model service.
        Args:
        model_path: Path to the saved model weights (.pt or .pth file)
        """
        self.model = Net()
        self.model_path = model_path
        self.net = Net()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.classes = [
            "plane",
            "car",
            "bird",
            "cat",
            "deer",
            "dog",
            "frog",
            "horse",
            "ship",
            "truck",
        ]
        self.transform = transforms.Compose(
            [
                transforms.Resize((32, 32)),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )
        self.load_model()  # last step in setting up

    def load_model(self):
        """Load the trained model from disk."""
        # Load the model weights from disk here
        try:
            self.model = Net()
            self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        except Exception as e:
            logging.error(f"Error loading model: {e}")
            raise e

    def preprocess_image(self, image_bytes: bytes) -> torch.Tensor:
        """
        Preprocess image for model inference.
        Args:
        image_bytes: Raw image bytes from upload
        Returns:
        Preprocessed image tensor ready for the model
        """
        image = Image.open(io.BytesIO(image_bytes))
        image = image.convert("RGB")

        # Apply transformations and add batch dimension
        image_tensor = self.transform(image)
        image_tensor = image_tensor.unsqueeze_(0)

        # move to GPU if available
        image_tensor = image_tensor.to(self.device)
        return image_tensor

    def predict(self, image_bytes: bytes) -> tuple[str, float, list[tuple[str, float]]]:
        """
        Run inference on an image.
        Args:
        image_bytes: Raw image bytes
        Returns:
        Tuple of (predicted_class, confidence, top_5_predictions)
        where top_5_predictions is a list of (class_name, probability)
        tuples
        """
        if self.model is None:
            logging.error("No model loaded")
            raise Exception("No model loaded")
        try:
            image_tensor = self.preprocess_image(image_bytes)
            with torch.no_grad():
                output = self.model(image_tensor)
            probabilities = F.softmax(output, dim=1)
            top5_probs, top5_indices = probabilities.topk(k=5, dim=1)

            # Convert to class names ad probabilities
            to5_predictions = [
                (self.classes[idx], prob.item())
                for idx, prob in zip(top5_indices[0], top5_probs[0], strict=true)
            ]

            # Get the top prediction
            predicted_classes = to5_predictions[0][0]
            confidences = to5_predictions[0][1]

            return predicted_classes, confidences, to5_predictions

        except Exception as e:
            logging.error(f"Error loading model: {e}")
            raise


def demo() -> None:  # pragma: no cover
    """Local demo runner for manual debugging."""
    service = ModelService(model_path="src/model/gg_classifier.pt")
    with open("../testImage/testImage.png", "rb") as f:
        image_bytes = f.read()

    predicted_class, confidence, top5_predictions = service.predict(image_bytes)
    print(f"\nPrediction: {predicted_class}")
    print(f"Confidence: {confidence:.4f}")
    print("\nTop5_predictions:")
    for class_name, probability in top5_predictions:
        print(f"{class_name} : {probability:.2%}")


if __name__ == "__main__":  # pragma: no cover
    demo()
