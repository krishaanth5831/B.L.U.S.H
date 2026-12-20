"""Print-ready colour pages for crumpled-paper tomato props (real-rig stand-ins, 2026-12-09).

Writes paper_tomato_pages.pdf next to this script: A4, one-sided, no text on any page.
Order: 10 red, 3 orange, 5 yellow, 10 green (28 pages), grouped so they come out in stacks.

Each page is a soft top-to-bottom shade change between two tomato tones, and the tone pairs rotate
from page to page, so the crumpled balls don't all look identical. No libraries needed:

    python make_pages.py
"""

from pathlib import Path

A4_W, A4_H = 595.28, 841.89  # points
BANDS = 60

# (light, dark) RGB pairs per colour: chosen by eye as cherry-tomato tones (unverified against photos or a print)
SHADES = {
    "red": [((212, 42, 30), (168, 22, 16)), ((200, 32, 24), (150, 16, 12)), ((222, 58, 36), (182, 30, 20))],
    "orange": [((242, 128, 42), (218, 88, 28)), ((236, 112, 36), (204, 78, 24))],
    "yellow": [((246, 202, 52), (230, 168, 30)), ((240, 190, 42), (224, 158, 26))],
    "green": [((142, 180, 72), (100, 144, 50)), ((122, 164, 60), (84, 128, 40)), ((156, 190, 86), (114, 154, 54))],
}
PAGES = [("red", 10), ("orange", 3), ("yellow", 5), ("green", 10)]  # K7 2026-12-09: half of 20/5/10/20, orange rounded up


def page_stream(light, dark):
    ops = []
    band_h = A4_H / BANDS
    for i in range(BANDS):
        t = i / (BANDS - 1)
        r, g, b = (light[k] + (dark[k] - light[k]) * t for k in range(3))
        y = A4_H - (i + 1) * band_h
        # bands overlap by 1 pt so no white hairlines show between them
        ops.append(f"{r / 255:.4f} {g / 255:.4f} {b / 255:.4f} rg 0 {y - 1:.2f} {A4_W:.2f} {band_h + 2:.2f} re f")
    return "\n".join(ops).encode()


def build(out):
    pages = []
    for colour, n in PAGES:
        for i in range(n):
            light, dark = SHADES[colour][i % len(SHADES[colour])]
            # flip every other page so the lighter part isn't always on top
            pages.append(page_stream(light, dark) if (i // len(SHADES[colour])) % 2 == 0 else page_stream(dark, light))

    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", None]  # 1: catalog, 2: page tree (filled in below)
    kids = []
    for stream in pages:
        content_id = len(objs) + 1
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        page_id = len(objs) + 1
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {A4_W} {A4_H}] /Contents {content_id} 0 R >>".encode()
        )
        kids.append(f"{page_id} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>".encode()

    data = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objs, start=1):
        offsets.append(len(data))
        data += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(data)
    data += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    data += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    data += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    out.write_bytes(data)
    return len(pages)


if __name__ == "__main__":
    out = Path(__file__).with_name("paper_tomato_pages.pdf")
    print(f"{build(out)} pages -> {out}")
