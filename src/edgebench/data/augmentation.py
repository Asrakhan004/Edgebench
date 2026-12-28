import random

from PIL import Image, ImageOps


def augment_training_image(image: Image.Image, rng: random.Random) -> Image.Image:
    if rng.random() < 0.5:
        return ImageOps.mirror(image)

    return image.copy()
