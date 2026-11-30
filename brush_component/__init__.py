import os
import streamlit.components.v1 as components

_COMPONENT_DIR = os.path.dirname(os.path.abspath(__file__))

_rect_func = components.declare_component(
    "manga_rect_canvas",
    path=_COMPONENT_DIR
)

def st_rect_canvas(image_b64: str, mime_type: str = "image/jpeg", key=None):
    return _rect_func(
        image_b64=image_b64,
        mime_type=mime_type,
        key=key,
        default=None
    )
