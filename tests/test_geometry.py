import pytest

from clickwise.geometry import Geometry, in_box, on_screen, smart_resize, to_native, to_pixels


def test_smart_resize_rounds_to_the_patch_grid():
    assert smart_resize(1080, 1920, factor=32, min_pixels=65536, max_pixels=16777216) == (1088, 1920)
    assert smart_resize(2400, 1080, factor=28, min_pixels=3136, max_pixels=12845056) == (2408, 1092)


def test_smart_resize_respects_the_pixel_limit():
    height, width = smart_resize(2400, 1080, factor=28, min_pixels=3136, max_pixels=2116800)
    assert (width, height) == (952, 2156) and width * height <= 2116800


def test_frames_convert_to_screenshot_pixels():
    geometry = Geometry(1920, 1080, 1932, 1092)
    assert to_pixels((500, 500), "normalized_1000", geometry) == (960.0, 540.0)
    assert to_pixels((966, 546), "resized_pixels", geometry) == (960.0, 540.0)
    assert to_native((960, 540), "resized_pixels", geometry) == (966.0, 546.0)
    assert to_pixels((12.5, 7.25), "original_pixels", Geometry(1920, 1080, 1920, 1080)) == (12.5, 7.25)


def test_edges_count_as_inside():
    assert in_box((100, 200), (100, 100, 200, 200)) and in_box((200, 100), (100, 100, 200, 200))
    assert (
        not in_box((200.5, 150), (100, 100, 200, 200)) and not in_box(None, (0, 0, 1, 1)) and not in_box((1, 1), None)
    )
    geometry = Geometry(1920, 1080, 1920, 1088)
    assert on_screen((1920, 1080), geometry) and not on_screen((1920.1, 5), geometry)


def test_an_unknown_frame_is_an_error():
    geometry = Geometry(1920, 1080, 1932, 1092)
    for convert in (to_pixels, to_native):
        with pytest.raises(ValueError, match="unknown coordinate frame 'pixels'"):
            convert((1, 1), "pixels", geometry)
