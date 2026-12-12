import base64
import binascii
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import streamlit.components.v1 as components
from PIL import Image


_COMPONENT = components.declare_component(
    "ordin_image_canvas",
    path=str(Path(__file__).resolve().parent / "image_canvas_component"),
)
MAX_CANVAS_IMAGE_BYTES = 8 * 1024 * 1024


@dataclass
class CanvasResult:
    image_data: np.ndarray = None
    json_data: dict = None


def drawable_canvas(background_image, width, height, drawing_mode, key):
    background = io.BytesIO()
    background_image.save(background, format="PNG")
    background_data = base64.b64encode(background.getvalue()).decode("ascii")
    result = _COMPONENT(
        background_image=f"data:image/png;base64,{background_data}",
        canvas_width=width,
        canvas_height=height,
        drawing_mode=drawing_mode,
        component_key=key,
        key=key,
        default=None,
    )
    if not isinstance(result, dict):
        return CanvasResult()

    image_data_url = result.get("image_data")
    if not isinstance(image_data_url, str) or not image_data_url.startswith(
        "data:image/png;base64,"
    ):
        raise ValueError("The canvas returned an invalid selection image.")
    try:
        image_bytes = base64.b64decode(image_data_url.split(",", 1)[1], validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError("The canvas returned invalid image data.") from error
    if not image_bytes or len(image_bytes) > MAX_CANVAS_IMAGE_BYTES:
        raise ValueError("The canvas selection exceeds the supported size.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            if image.format != "PNG" or image.size != (width, height):
                raise ValueError("The canvas selection has unexpected dimensions.")
            image.load()
            drawing = np.asarray(image.convert("RGBA"))
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("The canvas selection image could not be read.") from error

    json_data = result.get("json_data")
    if not isinstance(json_data, dict):
        raise ValueError("The canvas returned invalid selection coordinates.")
    return CanvasResult(image_data=drawing, json_data=json_data)
