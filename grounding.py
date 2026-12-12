"""Flow 3: MedGemma explains, the user picks a point, the image shows where."""

import hashlib
import io
import json
import logging

import streamlit as st
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

import image_region
import medsam2_client

MAX_FINDINGS = 5
ACCENT = (0, 229, 255)

PROMPT = """Look at the attached image and answer the request below.
Reply with JSON only, without any other text:
{"summary": "<two or three sentences>", "findings": [{"title": "<short name>", "explanation": "<one to three sentences>", "box_2d": [y0, x0, y1, x1]}]}
box_2d holds integers from 0 to 1000, relative to the image height (y) and width (x).
Give at most 5 findings. Use null for box_2d when a point concerns the whole image
or you cannot tell where it is. Never guess a box.
Write summary, title and explanation in the language of the request.

Request: """


def build_prompt(request):
    return PROMPT + request


def _valid_box(box):
    if not isinstance(box, list) or len(box) != 4:
        return None
    if not all(isinstance(v, (int, float)) and 0 <= v <= 1000 for v in box):
        return None
    y0, x0, y1, x1 = box
    return [y0, x0, y1, x1] if y1 > y0 and x1 > x0 else None


def _json_objects(text):
    decoder = json.JSONDecoder()
    position = text.find("{")
    while position != -1:
        try:
            value, end = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            # Step inside: a cut-off answer can still hold complete findings.
            position = text.find("{", position + 1)
            continue
        if isinstance(value, dict):
            yield value
        position = text.find("{", end)


def parse(raw):
    """Return {"summary", "findings"} or None when the answer is not usable."""
    summary, items = "", []
    for value in _json_objects(raw):
        if isinstance(value.get("findings"), list):
            summary = str(value.get("summary", ""))
            items = value["findings"]
            break
        if "title" in value:
            items.append(value)
    findings = [
        {
            "title": str(item.get("title") or "Finding").strip(),
            "explanation": str(item.get("explanation", "")).strip(),
            "box": _valid_box(item.get("box_2d")),
        }
        for item in items[:MAX_FINDINGS]
        if isinstance(item, dict)
    ]
    return {"summary": summary.strip(), "findings": findings} if findings else None


def to_markdown(result):
    """Plain-text form, used for recaps and saved chats."""
    lines = [result["summary"], ""] if result["summary"] else []
    for number, finding in enumerate(result["findings"], 1):
        lines.append(f"{number}. **{finding['title']}**: {finding['explanation']}")
    return "\n".join(lines)


def _open(image_bytes):
    with Image.open(io.BytesIO(image_bytes)) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def _pixels(box, size):
    width, height = size
    y0, x0, y1, x1 = box
    return (
        round(x0 * width / 1000),
        round(y0 * height / 1000),
        round(x1 * width / 1000),
        round(y1 * height / 1000),
    )


def _draw_box(image, box, label):
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = _pixels(box, image.size)
    line = max(2, round(max(image.size) / 250))
    draw.rectangle((left, top, right, bottom), outline=ACCENT, width=line)
    size = max(14, round(max(image.size) / 35))
    font = ImageFont.load_default(size=size)
    draw.rectangle((left, top, left + size * 1.3, top + size * 1.3), fill=ACCENT)
    draw.text((left + size * 0.35, top + size * 0.05), label, fill="black", font=font)


def highlight(image_bytes, findings, selected, base_png=None):
    """Draw the selected finding, or every finding when selected is None."""
    image = _open(base_png or image_bytes)
    if selected is None:
        for number, finding in enumerate(findings, 1):
            if finding["box"]:
                _draw_box(image, finding["box"], str(number))
        return image
    box = findings[selected]["box"]
    if not box:
        return image
    if base_png is None:
        # Dim everything outside the box so the eye lands on it.
        area = _pixels(box, image.size)
        dimmed = ImageEnhance.Brightness(image).enhance(0.45)
        dimmed.paste(image.crop(area), area[:2])
        image = dimmed
    _draw_box(image, box, str(selected + 1))
    return image


def _medsam2_mask(image_bytes, box):
    size = _open(image_bytes).size
    left, top, right, bottom = _pixels(box, size)
    # Reuse the canvas converter so MedSAM2 gets the region format it expects.
    canvas_json = {
        "objects": [
            {
                "type": "rect",
                "left": left,
                "top": top,
                "width": right - left,
                "height": bottom - top,
                "scaleX": 1,
                "scaleY": 1,
                "angle": 0,
                "strokeWidth": 0,
            }
        ]
    }
    region = image_region.selection_box_from_canvas(canvas_json, size, size)
    if region is None:
        raise ValueError("The box is too small to outline.")
    result = medsam2_client.segment_2d(image_bytes, region)
    return medsam2_client.fetch_mask_artifact(result["result"]["mask_artifact_id"])


def render(grounded, image_bytes, key, medsam2_ready, make_overlay):
    findings = grounded["findings"]
    digest = hashlib.sha256(
        image_bytes + json.dumps(findings, sort_keys=True).encode()
    ).hexdigest()[:12]
    image_column, text_column = st.columns([1.05, 1], gap="medium")

    with text_column, st.container(border=True):
        st.markdown("#### Findings")
        if grounded["summary"]:
            st.markdown(grounded["summary"])
        choice = st.radio(
            "Choose a point to see where it is",
            options=list(range(len(findings))) + [len(findings)],
            format_func=lambda i: (
                "Show all locations"
                if i == len(findings)
                else f"{i + 1}. {findings[i]['title']}"
                + ("" if findings[i]["box"] else " (no location)")
            ),
            key=f"grounded-{key}-{digest}",
        )
        selected = None if choice == len(findings) else choice
        if selected is not None:
            st.markdown(findings[selected]["explanation"])

    with image_column, st.container(border=True):
        mask_overlay = None
        can_outline = (
            medsam2_ready
            and grounded.get("deidentified")
            and selected is not None
            and findings[selected]["box"]
        )
        if can_outline and st.toggle(
            "Outline with MedSAM2", key=f"outline-{key}-{digest}"
        ):
            cache = st.session_state.setdefault("grounded_masks", {})
            cache_key = f"{digest}-{selected}"
            try:
                if cache_key not in cache:
                    with st.spinner("Outlining the area..."):
                        cache[cache_key] = _medsam2_mask(
                            image_bytes, findings[selected]["box"]
                        )
                mask_overlay = make_overlay(image_bytes, cache[cache_key])
            except (medsam2_client.MedSAM2Error, ValueError) as error:
                logging.warning("Could not outline a finding: %s", error)
                st.warning("MedSAM2 could not outline this area. The box is shown.")
        st.image(
            highlight(image_bytes, findings, selected, mask_overlay),
            width="stretch",
        )
        if selected is not None and not findings[selected]["box"]:
            st.caption("MedGemma gave no location for this point.")
        st.caption(
            "Locations are MedGemma's own estimate and may be wrong. A MedSAM2 "
            "outline follows that box; it does not confirm the finding."
        )