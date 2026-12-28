import random

from PIL import Image

from edgebench.data.augmentation import augment_training_image


def test_image_is_flipped():
    image = Image.new("RGB", (2, 1))
    image.putpixel((0, 0), (255, 0, 0))

    result = augment_training_image(image, random.Random(1))

    assert result.getpixel((1, 0)) == (255, 0, 0)


def test_image_is_not_flipped():
    image = Image.new("RGB", (2, 1))
    image.putpixel((0, 0), (255, 0, 0))

    result = augment_training_image(image, random.Random(2))

    assert result.getpixel((0, 0)) == (255, 0, 0)
