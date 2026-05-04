#!/usr/bin/env python3
import argparse
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


DET_RE = re.compile(
    r"^\s*(?P<label>.+?)\s+prob=(?P<prob>\d+(?:\.\d+)?)%\s+box=\[x=(?P<x>\d+(?:\.\d+)?)\s+y=(?P<y>\d+(?:\.\d+)?)\s+w=(?P<w>\d+(?:\.\d+)?)\s+h=(?P<h>\d+(?:\.\d+)?)\]\s*$"
)


PALETTE = [
    (255, 99, 71),
    (30, 144, 255),
    (50, 205, 50),
    (255, 165, 0),
    (186, 85, 211),
    (255, 215, 0),
    (0, 206, 209),
    (220, 20, 60),
]


def parse_detections(text: str):
    dets = []
    for line in text.splitlines():
        m = DET_RE.match(line)
        if not m:
            continue
        dets.append(
            {
                "label": m.group("label").strip(),
                "prob": float(m.group("prob")),
                "x": float(m.group("x")),
                "y": float(m.group("y")),
                "w": float(m.group("w")),
                "h": float(m.group("h")),
            }
        )
    return dets


def color_for_label(label: str):
    return PALETTE[sum(ord(c) for c in label) % len(PALETTE)]


def draw_boxes(image_path: Path, detections_path: Path, output_path: Path):
    dets = parse_detections(detections_path.read_text(encoding="utf-8"))
    if not dets:
        raise SystemExit(f"No detections parsed from {detections_path}")

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    width, height = image.size

    for det in dets:
        cx = det["x"] * width
        cy = det["y"] * height
        bw = det["w"] * width
        bh = det["h"] * height

        x0 = max(0, int(round(cx - bw / 2)))
        y0 = max(0, int(round(cy - bh / 2)))
        x1 = min(width - 1, int(round(cx + bw / 2)))
        y1 = min(height - 1, int(round(cy + bh / 2)))

        color = color_for_label(det["label"])
        text = f'{det["label"]} {det["prob"]:.2f}%'

        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)

        tx0, ty0, tx1, ty1 = draw.textbbox((0, 0), text, font=font)
        tw = tx1 - tx0
        th = ty1 - ty0
        label_y0 = max(0, y0 - th - 6)
        label_y1 = label_y0 + th + 6
        label_x1 = min(width - 1, x0 + tw + 8)

        draw.rectangle([x0, label_y0, label_x1, label_y1], fill=color)
        draw.text((x0 + 4, label_y0 + 3), text, fill=(255, 255, 255), font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    print(f"Saved annotated image to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Draw YOLO detection boxes from text log onto an image.")
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument("--detections", required=True, help="Text file with detection lines")
    parser.add_argument("--output", required=True, help="Output image path")
    args = parser.parse_args()

    draw_boxes(Path(args.image), Path(args.detections), Path(args.output))


if __name__ == "__main__":
    main()
