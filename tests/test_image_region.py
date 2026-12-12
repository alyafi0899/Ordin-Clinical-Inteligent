import io
import unittest

import numpy as np
from PIL import Image

import image_region


class ImageRegionTests(unittest.TestCase):
    def test_maps_canvas_rectangle_to_source_image_pixels(self):
        box = image_region.selection_box_from_canvas(
            {"objects": [{
                "type": "rect",
                "left": 10,
                "top": 5,
                "width": 20,
                "height": 10,
                "scaleX": 1,
                "scaleY": 1,
            }]},
            canvas_size=(100, 50),
            image_size=(1000, 500),
        )

        self.assertEqual(box, {"x1": 100.0, "y1": 50.0, "x2": 300.0, "y2": 150.0})

    def test_combines_freehand_stroke_bounds_and_clips_to_image(self):
        box = image_region.selection_box_from_canvas(
            {"objects": [
                {"type": "path", "left": 90, "top": 40, "width": 20, "height": 20},
                {"type": "path", "left": 10, "top": 5, "width": 5, "height": 5},
            ]},
            canvas_size=(100, 50),
            image_size=(200, 100),
        )

        self.assertEqual(box, {"x1": 20.0, "y1": 10.0, "x2": 200.0, "y2": 100.0})

    def test_empty_canvas_has_no_selection(self):
        self.assertIsNone(
            image_region.selection_box_from_canvas(
                {"objects": []},
                canvas_size=(100, 50),
                image_size=(200, 100),
            )
        )

    def test_crops_selected_region_with_context(self):
        source = io.BytesIO()
        Image.new("RGB", (100, 60), "white").save(source, format="PNG")

        crop = image_region.crop_image_region(
            source.getvalue(),
            {"x1": 20, "y1": 10, "x2": 60, "y2": 40},
        )

        with Image.open(io.BytesIO(crop)) as result:
            self.assertEqual(result.size, (50, 38))

    def test_selection_overlay_preserves_mark_on_source_dimensions(self):
        source = io.BytesIO()
        Image.new("RGB", (40, 20), "black").save(source, format="PNG")
        drawing = np.zeros((10, 20, 4), dtype=np.uint8)
        drawing[2:5, 4:8] = (255, 190, 45, 255)

        marked = image_region.create_selection_overlay(
            source.getvalue(),
            drawing,
            canvas_size=(20, 10),
        )

        with Image.open(io.BytesIO(marked)) as result:
            self.assertEqual(result.size, (40, 20))
            self.assertEqual(result.getpixel((10, 5)), (255, 190, 45))
