import os
import streamlit.components.v1 as components

_COMPONENT_DIR = os.path.dirname(os.path.abspath(__file__))

_brush_func = components.declare_component(
    "manga_brush_canvas",
    path=_COMPONENT_DIR
)

def st_brush_canvas(image_b64: str, mime_type: str = "image/jpeg", brush_size: int = 30, key=None):
    return _brush_func(
        image_b64=image_b64,
        mime_type=mime_type,
        brush_size=brush_size,
        key=key,
        default=None
    )
