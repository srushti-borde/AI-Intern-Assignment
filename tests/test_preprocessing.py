import numpy as np
from src.preprocessing import transform_image_and_boxes


def test_resize_keeps_box_inside_canvas():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    processed, boxes = transform_image_and_boxes(image, np.array([[20, 10, 50, 40]], dtype=np.float32), size=128)
    assert processed.shape == (128, 128, 3)
    assert boxes.shape == (1, 4)
    assert boxes[0, 2] > 0 and boxes[0, 3] > 0
