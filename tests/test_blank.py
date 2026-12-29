from PIL import Image

from surya.common.blank import is_blank_region, near_white_fraction


def test_near_white_requires_every_channel_at_threshold():
    image = Image.new("RGB", (4, 1))
    image.putdata([(200, 200, 200), (199, 255, 255), (255, 199, 255), (255, 255, 199)])
    assert near_white_fraction(image, white_threshold=200) == 0.25


def test_blank_region_uses_strict_fraction_on_grayscale():
    image = Image.new("L", (4, 1), 255)
    image.putpixel((0, 0), 0)
    assert near_white_fraction(image) == 0.75
    assert not is_blank_region(image, blank_pixel_fraction=0.75)
    assert is_blank_region(image, blank_pixel_fraction=0.74)


def test_blank_region_keeps_uniform_color_fallback():
    image = Image.new("RGB", (5, 3), (245, 0, 245))
    assert near_white_fraction(image) == 0.0
    assert is_blank_region(image)
