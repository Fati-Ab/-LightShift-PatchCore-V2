from PIL import Image
from torchvision import transforms
from src.config import IMAGE_SIZE

# Normalisation ImageNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Pipeline de prétraitement
preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )
])


def load_image(image_path):
    """Charge une image RGB et referme le fichier."""
    with Image.open(image_path) as image:
        return image.convert("RGB")


def preprocess_image(image):
    """Renvoie un tenseur RGB normalisé de forme (1, 3, 224, 224)."""
    return preprocess(image.convert("RGB")).unsqueeze(0)
