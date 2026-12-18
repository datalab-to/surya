import numpy as np
import pytest

from surya.common.polygon import PolygonBox


@pytest.mark.parametrize("dtype", [np.int32, np.float32])
def test_numpy_bbox_matches_list(dtype):
    bbox = np.array([1, 2, 7, 9], dtype=dtype)
    expected = PolygonBox(polygon=bbox.tolist())
    assert PolygonBox(polygon=bbox).polygon == expected.polygon
    assert PolygonBox(polygon=np.array(expected.polygon)).polygon == expected.polygon


def test_reject_invalid_array_shape():
    with pytest.raises(ValueError):
        PolygonBox(polygon=np.zeros((2, 2)))
