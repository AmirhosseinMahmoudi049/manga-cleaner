import os
import streamlit.components.v1 as components

_COMPONENT_DIR = os.path.dirname(os.path.abspath(__file__))

_canvas_func = components.declare_component(
    "manga_editor_canvas",
    path=_COMPONENT_DIR
)

def st_editor_canvas(
    image_b64: str,
    mode: str = "rect",
    mask_b64: str = "",
    mime_type: str = "image/jpeg",
    brush_size: int = 24,
    key=None
):
    return _canvas_func(
        image_b64=image_b64,
        mode=mode,
        mask_b64=mask_b64,
        mime_type=mime_type,
        brush_size=brush_size,
        key=key,
        default=None
    )
