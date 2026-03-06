"""
Static (non-differentiable) Time Series Renderer

Fast PIL-based rendering for data preprocessing.
NOT part of the computation graph — used in dataset __getitem__.
"""

import numpy as np
from typing import Tuple
from PIL import Image, ImageDraw


_CHANNEL_COLORS = [
    (31, 119, 180),
    (255, 127, 14),
    (44, 160, 44),
    (214, 39, 40),
    (148, 103, 189),
    (140, 86, 75),
    (227, 119, 194),
    (127, 127, 127),
    (188, 189, 34),
    (23, 190, 207),
]


def render_ts_to_image(
    time_series: np.ndarray,
    height: int = 224,
    width: int = 224,
    line_width: int = 2,
    bg_color: Tuple[int, int, int] = (255, 255, 255),
    layout: str = "stacked",
) -> np.ndarray:
    """
    Render time series as a line chart image.

    Args:
        time_series: (C, T) numpy array
        height, width: Image dimensions
        line_width: Line width in pixels
        bg_color: Background RGB color
        layout: "stacked" or "overlay"

    Returns:
        (3, H, W) float32 numpy array in [0, 1]
    """
    C, T = time_series.shape
    img = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(img)

    if layout == "stacked":
        _draw_stacked(draw, time_series, C, T, height, width, line_width)
    else:
        _draw_overlay(draw, time_series, C, T, height, width, line_width)

    return np.array(img, dtype=np.float32).transpose(2, 0, 1) / 255.0


def _draw_stacked(draw, ts, C, T, H, W, line_width):
    channel_height = H / C
    margin = channel_height * 0.08

    for c in range(C):
        y_offset = c * channel_height
        color = _CHANNEL_COLORS[c % len(_CHANNEL_COLORS)]

        ch = ts[c]
        ch_min, ch_max = ch.min(), ch.max()
        if ch_max - ch_min > 1e-8:
            ch_norm = (ch - ch_min) / (ch_max - ch_min)
        else:
            ch_norm = np.full_like(ch, 0.5)

        x_coords = np.linspace(0, W - 1, T)
        y_coords = y_offset + margin + (1.0 - ch_norm) * (channel_height - 2 * margin)

        points = list(zip(x_coords.tolist(), y_coords.tolist()))
        draw.line(points, fill=color, width=line_width)


def _draw_overlay(draw, ts, C, T, H, W, line_width):
    margin = H * 0.05

    for c in range(C):
        color = _CHANNEL_COLORS[c % len(_CHANNEL_COLORS)]

        ch = ts[c]
        ch_min, ch_max = ch.min(), ch.max()
        if ch_max - ch_min > 1e-8:
            ch_norm = (ch - ch_min) / (ch_max - ch_min)
        else:
            ch_norm = np.full_like(ch, 0.5)

        x_coords = np.linspace(0, W - 1, T)
        y_coords = margin + (1.0 - ch_norm) * (H - 2 * margin)

        points = list(zip(x_coords.tolist(), y_coords.tolist()))
        draw.line(points, fill=color, width=line_width)
