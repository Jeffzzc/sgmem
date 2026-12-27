"""Pie chart rendering with Pillow (fallback: SVG only). No GPU dependency."""

from __future__ import annotations

import math
from pathlib import Path

PALETTE = [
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
    (174, 199, 232),
    (255, 187, 120),
    (152, 223, 138),
    (255, 152, 150),
    (197, 176, 213),
    (196, 156, 148),
    (247, 182, 210),
    (199, 199, 199),
    (219, 219, 141),
    (158, 218, 229),
]


def _fmt_bytes(n: int) -> str:
    n = int(n)
    if abs(n) >= 1024**3:
        return f"{n / 1024**3:.2f} GiB"
    if abs(n) >= 1024**2:
        return f"{n / 1024**2:.1f} MiB"
    if abs(n) >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


def _svg_arc_path(cx, cy, r, start_deg, end_deg):
    x1 = cx + r * math.cos(math.radians(start_deg))
    y1 = cy + r * math.sin(math.radians(start_deg))
    x2 = cx + r * math.cos(math.radians(end_deg))
    y2 = cy + r * math.sin(math.radians(end_deg))
    large = 1 if (end_deg - start_deg) > 180 else 0
    return f"M {cx} {cy} L {x1:.2f} {y1:.2f} A {r} {r} 0 {large} 1 {x2:.2f} {y2:.2f} Z"


def _fmt_pct(pct: float, decimals: int = 1) -> str:
    if pct > 0 and pct < 0.5 * (10.0 ** (-decimals)):
        return f"<{10.0 ** (-decimals):.{decimals}f}%"
    return f"{pct:.{decimals}f}%"


def draw_pie(png_path: Path | str, svg_path: Path | str, *, title: str, subtitle: str, slices: list[dict], pct_decimals: int = 1) -> dict:
    png_path = Path(png_path)
    svg_path = Path(svg_path)
    total = sum(max(int(s.get("bytes") or 0), 0) for s in slices)
    if total <= 0:
        slices = [{"label": "empty", "bytes": 1, "color": PALETTE[0]}]
        total = 1
    # SVG
    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="900" viewBox="0 0 1400 900">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="40" y="48" font-family="sans-serif" font-size="26" font-weight="bold">{_escape(title)}</text>',
        f'<text x="40" y="76" font-family="sans-serif" font-size="16" fill="#444">{_escape(subtitle)}</text>',
    ]
    cx, cy, r = 400, 480, 300
    angle = -90.0
    legend_y = 120
    for idx, item in enumerate(slices):
        val = max(int(item.get("bytes") or 0), 0)
        if val <= 0:
            continue
        color = item.get("color") or PALETTE[idx % len(PALETTE)]
        frac = val / total
        sweep = frac * 360.0
        start = angle
        end = angle + sweep
        angle = end
        hexcolor = "#%02x%02x%02x" % color
        if frac >= 0.9999:
            svg_parts.append(
                f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{hexcolor}" stroke="white" stroke-width="2"/>'
            )
        else:
            svg_parts.append(
                f'<path d="{_svg_arc_path(cx, cy, r, start, end)}" fill="{hexcolor}" stroke="white" stroke-width="2"/>'
            )
        pct = 100.0 * frac
        svg_parts.append(
            f'<rect x="860" y="{legend_y - 14}" width="18" height="18" fill="{hexcolor}"/>'
        )
        svg_parts.append(
            f'<text x="888" y="{legend_y}" font-family="sans-serif" font-size="16">'
            f'{_escape(str(item.get("label")))}: {_escape(_fmt_bytes(val))} ({_fmt_pct(pct, pct_decimals)})</text>'
        )
        legend_y += 28
    svg_parts.append("</svg>")
    svg_path.write_text("\n".join(svg_parts), encoding="utf-8")

    result = {"png": None, "svg": str(svg_path), "total_bytes": total, "slices": len(slices)}
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return result
    width, height = 1400, 900
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    try:
        font_title = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26
        )
        font_sub = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16
        )
        font_leg = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16
        )
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()
        font_leg = ImageFont.load_default()
    draw.text((40, 28), title, fill=(20, 20, 20), font=font_title)
    draw.text((40, 64), subtitle, fill=(70, 70, 70), font=font_sub)
    start = -90.0
    for idx, item in enumerate(slices):
        val = max(int(item.get("bytes") or 0), 0)
        if val <= 0:
            continue
        color = item.get("color") or PALETTE[idx % len(PALETTE)]
        frac = val / total
        end = start + frac * 360.0
        if frac >= 0.9999:
            draw.ellipse(
                [cx - r, cy - r, cx + r, cy + r],
                fill=color,
                outline=(255, 255, 255),
                width=2,
            )
        else:
            draw.pieslice(
                [cx - r, cy - r, cx + r, cy + r],
                start=start,
                end=end,
                fill=color,
                outline=(255, 255, 255),
                width=2,
            )
        start = end
    y = 110
    for idx, item in enumerate(slices):
        val = max(int(item.get("bytes") or 0), 0)
        if val <= 0:
            continue
        color = item.get("color") or PALETTE[idx % len(PALETTE)]
        pct = 100.0 * val / total
        draw.rectangle([860, y - 12, 878, y + 6], fill=color)
        label = f"{item.get('label')}: {_fmt_bytes(val)} ({_fmt_pct(pct, pct_decimals)})"
        draw.text((888, y - 12), label, fill=(20, 20, 20), font=font_leg)
        y += 28
        if y > height - 40:
            break
    img.save(png_path, format="PNG")
    result["png"] = str(png_path)
    return result


def _escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
