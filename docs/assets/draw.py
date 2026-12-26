"""Draw the README artwork: python docs/assets/draw.py

The numbers in figures.json come from GPT-2 small, measured with NNDbg. The
banner's cells are its confidence at each layer (row) and token (column). Needs
Inkscape and the Inter and JetBrains Mono fonts, because text is converted to
outlines so that it looks the same on every machine.
"""
import json
import subprocess
import tempfile
from html import escape
from pathlib import Path

HERE = Path(__file__).parent
DATA = json.loads((HERE / "figures.json").read_text())
SANS, MONO = "Inter", "JetBrainsMono Nerd Font"
CHAR = 0.6  # width of a JetBrains Mono character, in ems

NAVY, PANEL, WHITE, SOFT = "#121c40", "#1a2650", "#ffffff", "#a9b7e6"
CORAL, YELLOW, RED = "#e8604c", "#ffc857", "#ff5a4f"
HEAT = ("#22316a", "#3451b8", CORAL, YELLOW)  # low to high; lightness rises steadily

ICONS = {
    "inspect": '<circle cx="14" cy="14" r="9"/><path d="M21 21l8 8"/>',
    "explain": '<circle cx="7" cy="8" r="4"/><circle cx="7" cy="25" r="4"/><circle cx="26" cy="16.5" r="4"/>'
               '<path d="M11 9.7l11.3 5M11 23.3l11.3-5"/>',
    "intervene": '<path d="M4 10h14M26 10h4M4 23h4M16 23h14"/><circle cx="22" cy="10" r="4"/><circle cx="12" cy="23" r="4"/>',
    "train": '<path d="M5 28V17M13 28V8M21 28V20M29 28V4"/>',
    "extend": '<rect x="4" y="4" width="10" height="10" rx="2"/><rect x="4" y="20" width="10" height="10" rx="2"/>'
              '<rect x="20" y="20" width="10" height="10" rx="2"/><path d="M25 4v10M20 9h10"/>',
    "automate": '<rect x="3" y="5" width="28" height="24" rx="3"/><path d="M9 13l4 4-4 4M17 21h7"/>',
}


def mix(a, b, t):
    pair = [(int(a[i:i + 2], 16), int(b[i:i + 2], 16)) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in pair)


def heat(value):
    at = min(max(value, 0), 0.9999) ** 0.8 * (len(HEAT) - 1)
    return mix(HEAT[int(at)], HEAT[int(at) + 1], at % 1)


def text(x, y, content, size, fill, *, font=SANS, weight=400, anchor="start", spacing=0):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" font-weight="{weight}" '
        f'letter-spacing="{spacing}" fill="{fill}" text-anchor="{anchor}" xml:space="preserve">{escape(content)}</text>'
    )


def rect(x, y, w, h, fill, r=3.0):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}"/>'


def banner():
    out = [rect(0, 0, 1280, 400, NAVY, 16)]
    for i, row in enumerate(DATA["lens"]):
        out += [rect(728 + 54 * j, 24 + 29.5 * i, 49, 25, heat(value), 5) for j, value in enumerate(row)]
    # a stack of layers with a breakpoint on one of them
    out += [rect(86, 113 + 17.5 * i, 53, 11, YELLOW if i == 2 else WHITE, 3) for i in range(4)]
    out.append(f'<circle cx="69" cy="153.5" r="8" fill="{RED}"/>')
    out += [
        text(160, 177, "NNDbg", 90, WHITE, weight=700, spacing=-3),
        text(62, 254, "Interpretability and debugging", 32, "#e3e9ff", weight=500, spacing=-0.4),
        text(62, 297, "for PyTorch and Hugging Face models", 32, "#e3e9ff", weight=500, spacing=-0.4),
    ]
    return 1280, 400, out


def results():
    out = [rect(0, 0, 1280, 460, NAVY, 16), rect(24, 24, 604, 412, PANEL, 10), rect(652, 24, 604, 412, PANEL, 10)]

    out.append(text(48, 66, "Where does the answer come from?", 22, WHITE, weight=600))
    left, top, w, h = 124, 92, 53.5, 22
    for i, row in enumerate(DATA["trace"]["recovery"]):
        if i % 2 == 0:
            out.append(text(left - 12, top + i * h + 16, f"layer {i}", 15, SOFT, anchor="end"))
        out += [rect(left + j * w, top + i * h, w - 3, h - 3, heat(value)) for j, value in enumerate(row)]
    for j, token in enumerate(DATA["trace"]["tokens"]):
        out.append(text(left + j * w + w / 2 - 1.5, top + 12 * h + 19, token, 14, WHITE, font=MONO, anchor="middle"))
    y = top + 12 * h + 42
    out.append(text(left, y + 12, "0% or less", 15, SOFT))
    out += [rect(left + 86 + 22 * k, y, 20, 14, heat(k / 7), 2) for k in range(8)]
    out.append(text(left + 274, y + 12, "100% of “Berlin” restored", 15, SOFT))

    out.append(text(676, 66, "What do the learned features mean?", 22, WHITE, weight=600))
    size = 16
    for i, feature in enumerate(DATA["features"]):
        row = 92 + 112 * i
        if i:
            out.append(f'<path d="M676 {row}H1232" stroke="#33437c"/>')
        out += [
            text(676, row + 40, f"#{feature['id']}", 17, YELLOW, font=MONO, weight=600),
            text(748, row + 40, feature["label"], 17, SOFT),
        ]
        x, y = 676.0, row + 76
        for k, (token, value) in enumerate(feature["passage"]):
            token = token.lstrip() if k == 0 else token
            width, strength = len(token) * CHAR * size, value / feature["max"]
            if x + width > 1236:
                break
            ink = WHITE
            if strength > 0.15:
                pad = CHAR * size if token[0] == " " else 0
                out.append(rect(x + pad - 1, y - 17, width - pad + 2, 24, heat(strength)))
                ink = NAVY if strength > 0.75 else WHITE
            out.append(text(x, y, token, size, ink, font=MONO, weight=600 if strength > 0.75 else 400))
            x += width
    return 1280, 460, out


for figure in (banner, results):
    width, height, parts = figure()
    with tempfile.NamedTemporaryFile("w", suffix=".svg") as source:
        source.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">' + "\n".join(parts) + "</svg>")
        source.flush()
        subprocess.run(
            ["inkscape", source.name, "--export-text-to-path", "--export-plain-svg",
             f"--export-filename={HERE / figure.__name__}.svg"],
            check=True, capture_output=True,
        )

for name, shape in ICONS.items():
    (HERE / f"icon-{name}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 34 34" fill="none" stroke="{CORAL}" stroke-width="2.6" '
        f'stroke-linecap="round" stroke-linejoin="round">{shape}</svg>\n'
    )
