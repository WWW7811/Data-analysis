import math
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


OUTPUT_DIR = Path(
    r"C:\Users\1\Documents\Codex\2026-10-12\zhe\outputs\Titanic_LogReg"
)
INPUT = OUTPUT_DIR / "loss_curve.csv"
OUTPUT = OUTPUT_DIR / "loss_curves.png"

WIDTH, HEIGHT = 1800, 1050
COLORS = {
    "BGD": "#2563EB",
    "SGD": "#C2413A",
    "Mini-batch": "#0F766E",
}


def font(size, bold=False):
    path = r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc"
    return ImageFont.truetype(path, size=size)


def draw_panel(draw, frame, title, fields, bounds, font_regular, font_bold):
    left, top, right, bottom = bounds
    draw.text((left, top - 56), title, fill="#253238", font=font_bold)
    chart_left = left + 92
    chart_right = right - 18
    chart_top = top
    chart_bottom = bottom - 62
    values = []
    for field in fields.values():
        values.extend(frame[field].astype(float).tolist())
    low = 0.35
    high = 0.70
    if min(values) < low or max(values) > high:
        low = math.floor((min(values) - 0.01) * 20) / 20
        high = math.ceil((max(values) + 0.01) * 20) / 20
    ticks = []
    tick = math.ceil(low * 20) / 20
    while tick <= high + 1e-9:
        ticks.append(round(tick, 2))
        tick += 0.05

    for value in ticks:
        y = chart_bottom - (value - low) / (high - low) * (chart_bottom - chart_top)
        y = int(round(y))
        draw.line((chart_left, y, chart_right, y), fill="#E4E9EC", width=1)
        label = f"{value:.2f}"
        draw.text(
            (chart_left - 76, y - 13),
            label,
            fill="#5B6770",
            font=font_regular,
        )

    draw.line(
        (chart_left, chart_top, chart_left, chart_bottom),
        fill="#7B878D",
        width=2,
    )
    draw.line(
        (chart_left, chart_bottom, chart_right, chart_bottom),
        fill="#7B878D",
        width=2,
    )

    epochs = frame["Epoch"].to_numpy(dtype=float)
    max_epoch = float(epochs.max())
    for epoch in range(0, int(max_epoch) + 1, 100):
        x = chart_left + epoch / max_epoch * (chart_right - chart_left)
        x = int(round(x))
        draw.line(
            (x, chart_bottom, x, chart_bottom + 7),
            fill="#7B878D",
            width=2,
        )
        label = str(epoch)
        box = draw.textbbox((0, 0), label, font=font_regular)
        text_width = box[2] - box[0]
        draw.text(
            (x - text_width / 2, chart_bottom + 14),
            label,
            fill="#5B6770",
            font=font_regular,
        )

    count = len(epochs)
    for method, field in fields.items():
        series = frame[field].to_numpy(dtype=float)
        points = []
        for index, value in enumerate(series):
            x = chart_left + epochs[index] / max_epoch * (chart_right - chart_left)
            y = chart_bottom - (value - low) / (high - low) * (
                chart_bottom - chart_top
            )
            points.append((int(round(x)), int(round(y))))
        draw.line(points, fill=COLORS[method], width=3, joint="curve")

    draw.text(
        ((chart_left + chart_right) / 2 - 46, chart_bottom + 47),
        "Epoch",
        fill="#253238",
        font=font_regular,
    )
def main():
    frame = pd.read_csv(INPUT, encoding="utf-8-sig")
    expected = {
        "Epoch",
        "BGD train",
        "SGD train",
        "Mini-batch train",
        "BGD validation",
        "SGD validation",
        "Mini-batch validation",
    }
    if not expected.issubset(frame.columns):
        raise ValueError(f"Missing loss columns: {expected - set(frame.columns)}")
    if len(frame) != 501 or frame["Epoch"].iloc[0] != 0 or frame["Epoch"].iloc[-1] != 500:
        raise ValueError("Expected raw loss values for epoch 0 through 500")

    image = Image.new("RGB", (WIDTH, HEIGHT), "#FFFFFF")
    draw = ImageDraw.Draw(image)
    regular = font(19)
    body = font(21)
    heading = font(29, bold=True)
    title = font(36, bold=True)

    draw.text(
        (74, 34),
        "Titanic Logistic Regression",
        fill="#253238",
        font=title,
    )
    draw.text(
        (76, 92),
        "Three gradient-descent updates | same model, split, initialization and fixed learning rate 0.20",
        fill="#5B6770",
        font=body,
    )
    draw.text(
        (76, 123),
        "Loss: full-set binary cross-entropy + L2 penalty; methods share a y-scale within each panel.",
        fill="#5B6770",
        font=regular,
    )

    legend_y = 157
    legend_x = 76
    for method in ["BGD", "SGD", "Mini-batch"]:
        color = COLORS[method]
        draw.line((legend_x, legend_y + 12, legend_x + 42, legend_y + 12), fill=color, width=4)
        draw.text((legend_x + 54, legend_y - 1), method, fill="#253238", font=body)
        legend_x += 245

    train_fields = {
        "BGD": "BGD train",
        "SGD": "SGD train",
        "Mini-batch": "Mini-batch train",
    }
    valid_fields = {
        "BGD": "BGD validation",
        "SGD": "SGD validation",
        "Mini-batch": "Mini-batch validation",
    }
    draw_panel(
        draw,
        frame,
        "Training objective",
        train_fields,
        (72, 265, 878, 860),
        regular,
        heading,
    )
    draw_panel(
        draw,
        frame,
        "Validation objective",
        valid_fields,
        (925, 265, 1730, 860),
        regular,
        heading,
    )
    draw.text(
        (76, 925),
        "Raw epoch loss; no smoothing. SGD and mini-batch can rise between epochs because stochastic updates introduce gradient noise.",
        fill="#253238",
        font=body,
    )
    draw.text(
        (76, 970),
        "Within each panel, the three methods share a y-scale. Epoch 0 is the common zero-weight, zero-bias initialization.",
        fill="#5B6770",
        font=regular,
    )
    image.save(OUTPUT, format="PNG", optimize=True)
    print("SAVED", OUTPUT, "size", image.size, "points", len(frame))
    for method, field in {
        "BGD": "BGD train",
        "SGD": "SGD train",
        "Mini-batch": "Mini-batch train",
    }.items():
        values = frame[field]
        print(
            method,
            "start",
            float(values.iloc[0]),
            "end",
            float(values.iloc[-1]),
            "increases",
            int((values.diff() > 1e-10).sum()),
        )


if __name__ == "__main__":
    main()
