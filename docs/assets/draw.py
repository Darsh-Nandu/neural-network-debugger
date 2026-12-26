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
    "guide": '<path d="M17 8c-4-3-8-3.5-13-3v21c5-.5 9 0 13 3c4-3 8-3.5 13-3V5c-5-.5-9 0-13 3zM17 8v21"/>',
    "example": '<path d="M12 4h10M14 4v9L5 27c-1 2 0 3 2 3h20c2 0 3-1 2-3l-9-14V4M10 21h14"/>',
    "compare": '<path d="M17 4v26M10 30h14M5 9h24M5 9L1.5 19h7zM29 9l-3.5 10h7z"/>',
    "roadmap": '<path d="M4 8l9-4l8 4l9-4v22l-9 4l-8-4l-9 4zM13 4v22M21 8v22"/>',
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


def lens():
    """The top prediction at each of the last layers."""
    out = [rect(0, 0, 1280, 372, NAVY, 16)]
    left, top, w, h, first = 132, 72, 111, 40, 5
    for j, token in enumerate(DATA["lens_tokens"]):
        out.append(text(left + j * w + w / 2 - 2, 52, token, 20, WHITE, font=MONO, weight=600, anchor="middle"))
    for i in range(first, 12):
        y = top + (i - first) * h
        out.append(text(left - 16, y + 25, f"layer {i}", 19, SOFT, anchor="end"))
        for j, (guess, p) in enumerate(zip(DATA["lens_guess"][i], DATA["lens"][i], strict=True)):
            ink = NAVY if p > 0.75 else WHITE
            out.append(rect(left + j * w, y, w - 5, h - 5, heat(p), 5))
            out.append(text(left + j * w + w / 2 - 2.5, y + 24, guess, 19, ink, font=MONO, weight=500, anchor="middle"))
    return 1280, 372, out


def tracing():
    """How much of the answer each activation restores."""
    out = [rect(0, 0, 1280, 460, NAVY, 16)]
    left, top, w, h = 132, 70, 82, 27
    for j, token in enumerate(DATA["trace"]["tokens"]):
        out.append(text(left + j * w + w / 2 - 2, 50, token, 18, WHITE, font=MONO, weight=600, anchor="middle"))
    for i, row in enumerate(DATA["trace"]["recovery"]):
        out.append(text(left - 16, top + i * h + 18, f"layer {i}", 17, SOFT, anchor="end"))
        out += [rect(left + j * w, top + i * h, w - 4, h - 4, heat(value), 4) for j, value in enumerate(row)]
    y = top + 12 * h + 22
    out.append(text(left, y + 14, "0% or less", 18, SOFT))
    out += [rect(left + 100 + 30 * k, y, 27, 17, heat(k / 7), 3) for k in range(8)]
    out.append(text(left + 352, y + 14, "100% of the answer restored", 18, SOFT))
    notes = [
        (112, CORAL, "Layers 0–5", "The answer depends on", "the landmark’s name."),
        (284, YELLOW, "Layers 8–11", "The answer has moved", "to the last token."),
    ]
    for y, color, title, *lines in notes:
        out += [rect(920, y - 22, 5, 92, color, 2), text(944, y, title, 25, WHITE, weight=700)]
        out += [text(944, y + 34 + 28 * k, line, 21, SOFT) for k, line in enumerate(lines)]
    return 1280, 460, out


def features():
    """Quality of a trained autoencoder and three of its features."""
    out = [rect(0, 0, 1280, 390, NAVY, 16), rect(24, 24, 330, 342, PANEL, 10)]
    for i, (label, value) in enumerate(DATA["sae"].items()):
        out += [
            text(52, 82 + 108 * i, value, 42, YELLOW, weight=700, spacing=-1),
            text(52, 112 + 108 * i, label, 19, SOFT),
        ]
    size = 19
    for i, feature in enumerate(DATA["features"]):
        row = 24 + 116 * i
        if i:
            out.append(f'<path d="M392 {row}H1250" stroke="#33437c"/>')
        out += [
            text(392, row + 40, f"#{feature['id']}", 20, YELLOW, font=MONO, weight=600),
            text(476, row + 40, feature["label"], 20, SOFT),
        ]
        x, y = 392.0, row + 80
        for k, (token, value) in enumerate(feature["passage"]):
            token = token.lstrip() if k == 0 else token
            width, strength = len(token) * CHAR * size, value / feature["max"]
            if x + width > 1256:
                break
            ink = WHITE
            if strength > 0.15:
                pad = CHAR * size if token[0] == " " else 0
                out.append(rect(x + pad - 1, y - 21, width - pad + 2, 29, heat(strength)))
                ink = NAVY if strength > 0.75 else WHITE
            out.append(text(x, y, token, size, ink, font=MONO, weight=600 if strength > 0.75 else 400))
            x += width
    return 1280, 390, out


def architecture():
    """How a model, the inspector, the analyses and the results connect."""
    out = [rect(0, 0, 1280, 452, NAVY, 16)]
    top, height = 36, 312
    middle = top + height / 2

    def box(x, w, title, lines):
        out.append(rect(x, top, w, height, PANEL, 10))
        out.append(text(x + 24, top + 46, title, 25, WHITE, weight=700))
        out.extend(text(x + 24, top + 92 + 34 * k, line, 20, SOFT) for k, line in enumerate(lines))

    def arrow(x):
        out.append(f'<path d="M{x + 8} {middle}h30m-10-9l10 9l-10 9" fill="none" stroke="{CORAL}" stroke-width="3.5" '
                   'stroke-linecap="round" stroke-linejoin="round"/>')

    box(32, 212, "Your model", ["PyTorch", "Hugging Face", "Any nn.Module"])
    arrow(244)
    box(290, 238, "Inspector", ["Finds the layers", "Reads activations", "Applies edits", "Runs generation"])
    arrow(528)
    box(574, 428, "Analyses", [])
    groups = [
        ("inspect", "Inspect", "predictions, concepts, neurons"),
        ("explain", "Explain", "causal tracing, input attribution"),
        ("intervene", "Intervene", "live edits, steering, concept erasure"),
        ("train", "Train", "autoencoders, transcoders, custom"),
    ]
    for k, (icon, title, modules) in enumerate(groups):
        y = top + 74 + 58 * k
        out.append(
            f'<g transform="translate(598 {y})" fill="none" stroke="{YELLOW}" stroke-width="2.6" '
            f'stroke-linecap="round" stroke-linejoin="round">{ICONS[icon]}</g>'
        )
        out += [text(648, y + 15, title, 20, WHITE, weight=600), text(648, y + 37, modules, 18, SOFT)]
    arrow(1002)
    box(1048, 200, "Results", ["Charts", "JSON files", "HTML reports", "Python objects"])
    y = top + height
    out.append(f'<path d="M788 {y + 10}v32H138v-32m-9 10l9-10l9 10" fill="none" stroke="{CORAL}" stroke-width="3.5" '
               'stroke-linecap="round" stroke-linejoin="round"/>')
    out.append(text(463, y + 74, "Edits and trained models run inside the network", 20, WHITE, weight=500, anchor="middle"))
    return 1280, 452, out


for figure in (banner, lens, tracing, features, architecture):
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
