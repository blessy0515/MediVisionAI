"""Shared constants for the MediVision ML pipeline."""

# Order matters: index i in model output == CLASSES[i].
# Names match the labels the React frontend already displays.
CLASSES = ["Normal", "Bacterial Pneumonia", "Viral Pneumonia"]
NUM_CLASSES = len(CLASSES)

# ImageNet statistics (used by all torchvision pretrained backbones).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_IMG_SIZE = 224

SUPPORTED_MODELS = ["simple_cnn", "resnet50", "efficientnet_b0", "densenet121", "resnet18"]
