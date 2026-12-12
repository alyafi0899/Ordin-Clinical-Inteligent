import io
import math

from PIL import Image, ImageDraw, ImageOps


def selection_box_from_canvas(json_data, canvas_size, image_size):
    if not isinstance(json_data, dict) or not isinstance(json_data.get("objects"), list):
        return None

    canvas_width, canvas_height = canvas_size
    image_width, image_height = image_size
    if min(canvas_width, canvas_height, image_width, image_height) <= 0:
        raise ValueError("Canvas and image dimensions must be positive.")

    boxes = []
    for item in json_data["objects"]:
        if not isinstance(item, dict):
            continue
        try:
            left = float(item["left"])
            top = float(item["top"])
            scale_x = float(item.get("scaleX", 1))
            scale_y = float(item.get("scaleY", 1))
            width = float(item["width"]) * scale_x
            height = float(item["height"]) * scale_y
            if item.get("type") == "path":
                stroke_width = float(item.get("strokeWidth", 1))
                width = max(width, stroke_width * scale_x)
                height = max(height, stroke_width * scale_y)
            angle = math.radians(float(item.get("angle", 0)))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        values = (left, top, width, height, angle)
        if not all(math.isfinite(value) for value in values) or width <= 0 or height <= 0:
            continue

        if item.get("originX") == "center":
            left -= width / 2
        if item.get("originY") == "center":
            top -= height / 2

        rotated_width = abs(width * math.cos(angle)) + abs(height * math.sin(angle))
        rotated_height = abs(width * math.sin(angle)) + abs(height * math.cos(angle))
        scale_x = image_width / canvas_width
        scale_y = image_height / canvas_height
        boxes.append((
            max(0.0, left * scale_x),
            max(0.0, top * scale_y),
            min(float(image_width), (left + rotated_width) * scale_x),
            min(float(image_height), (top + rotated_height) * scale_y),
        ))

    if not boxes:
        return None
    x1 = min(box[0] for box in boxes)
    y1 = min(box[1] for box in boxes)
    x2 = max(box[2] for box in boxes)
    y2 = max(box[3] for box in boxes)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


def crop_image_region(image_data, box, padding=0.12):
    if not isinstance(image_data, bytes) or not image_data:
        raise ValueError("Select a readable image first.")
    if not isinstance(box, dict):
        raise ValueError("A selected image region is required.")
    try:
        with Image.open(io.BytesIO(image_data)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("The selected image could not be read.") from error

    width, height = image.size
    values = [box.get(key) for key in ("x1", "y1", "x2", "y2")]
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        raise ValueError("The selected region has invalid coordinates.")
    x1, y1, x2, y2 = map(float, values)
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        raise ValueError("The selected region has invalid coordinates.")
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height or x2 <= x1 or y2 <= y1:
        raise ValueError("The selected region is outside the image.")

    pad_x = (x2 - x1) * padding
    pad_y = (y2 - y1) * padding
    crop = image.crop((
        max(0, int(x1 - pad_x)),
        max(0, int(y1 - pad_y)),
        min(width, int(math.ceil(x2 + pad_x))),
        min(height, int(math.ceil(y2 + pad_y))),
    ))
    output = io.BytesIO()
    crop.save(output, format="PNG")
    return output.getvalue()


def draw_region_overlay(image_data, box):
    with Image.open(io.BytesIO(image_data)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    draw = ImageDraw.Draw(image)
    x1, y1, x2, y2 = (int(round(box[key])) for key in ("x1", "y1", "x2", "y2"))
    line_width = max(2, round(min(image.size) / 300))
    draw.rectangle((x1, y1, x2, y2), outline=(255, 190, 45), width=line_width)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def create_selection_overlay(image_data, drawing_data, canvas_size):
    if not isinstance(image_data, bytes) or not image_data:
        raise ValueError("Select a readable image first.")
    if drawing_data is None:
        raise ValueError("Draw on the canvas before using the selected area.")
    try:
        import numpy as np

        drawing = Image.fromarray(np.asarray(drawing_data).astype("uint8")).convert("RGBA")
        with Image.open(io.BytesIO(image_data)) as source:
            image = ImageOps.exif_transpose(source).convert("RGBA")
    except (OSError, TypeError, ValueError, Image.DecompressionBombError) as error:
        raise ValueError("The canvas selection could not be read.") from error

    canvas_width, canvas_height = canvas_size
    if drawing.size != (canvas_width, canvas_height):
        drawing = drawing.resize(
            (canvas_width, canvas_height),
            Image.Resampling.NEAREST,
        )
    drawing = drawing.resize(image.size, Image.Resampling.NEAREST)
    if drawing.getbbox() is None:
        raise ValueError("Draw on the canvas before using the selected area.")
    overlay = Image.alpha_composite(image, drawing)
    output = io.BytesIO()
    overlay.convert("RGB").save(output, format="PNG")
    return output.getvalue()
