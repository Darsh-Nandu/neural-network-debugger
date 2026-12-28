"""Draw the README banner: python docs/assets/banner.py

A debugger steps through GPT-2 small, one layer at a time, and stops at the layer
where its next word for "The Eiffel Tower is in the city of" becomes Paris. The
guesses come from figures.json, measured with NNDbg. Needs fonttools and a network
connection for the fonts, which are turned into outlines.
"""
import io
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

HERE = Path(__file__).parent
DATA = json.loads((HERE / "figures.json").read_text())

TITLE = "NNDbg"
TAGLINE = "Step through a neural network, layer by layer."
DETAIL = "Inspect, explain and edit PyTorch and Hugging Face models"
PROMPT = "The Eiffel Tower is in the city of"

DARK, LIGHT, SHADE = "#432580", "#5733a3", "#27134f"
WHITE, INK, SOFT, PALE = "#ffffff", "#151a26", "#6b7488", "#e3e7ef"
YELLOW, RED, GREEN = "#ffe45e", "#e0322f", "#128a5b"

FIRST, STOP, LAST = 6, 10, 11  # layers shown, and the one with the breakpoint
TOP, ROW = 124, 36
SECONDS = 11
STEP = 0.9  # seconds per layer


def load(family, weight, content):
    """A Google font with only the letters it needs. An old client is sent plain TrueType."""
    def get(url):
        request = urllib.request.Request(url, headers={"User-Agent": "Wget/1.21"})
        return urllib.request.urlopen(request).read()

    letters = urllib.parse.quote("".join(sorted(set(content))))
    css = get(f"https://fonts.googleapis.com/css2?family={family}:wght@{weight}&text={letters}")
    return TTFont(io.BytesIO(get(re.search(r"url\((.*?)\)", css.decode())[1])))


def number(value):
    return f"{value:.1f}".rstrip("0").rstrip(".")


def text(font, content, x, y, size, fill, *, end=False):
    glyphs, names, scale = font.getGlyphSet(), font.getBestCmap(), size / font["head"].unitsPerEm
    if end:
        x -= sum(glyphs[names[ord(c)]].width for c in content) * scale
    path = []
    for char in content:
        glyph, pen = glyphs[names[ord(char)]], SVGPathPen(glyphs, ntos=number)
        glyph.draw(TransformPen(pen, (scale, 0, 0, -scale, x, y)))
        path.append(pen.getCommands())
        x += glyph.width * scale
    return f'<path fill="{fill}" d="{"".join(path)}"/>'


def at(seconds):
    return f"{100 * seconds / SECONDS:.2f}%"


def draw():
    layers = range(FIRST, LAST + 1)
    guess = {i: DATA["lens_guess"][i][-1] for i in layers}
    mono = load("IBM+Plex+Mono", 500, "layer 0123456789" + PROMPT + "".join(guess.values()))
    bold = load("IBM+Plex+Mono", 700, "".join(guess.values()))
    y = {i: TOP + ROW * (i - FIRST) for i in layers}

    # Each guess appears when the debugger reaches its layer. The last layer never runs.
    begin, end = 0.8, SECONDS - 0.7
    reach = {i: begin + STEP * (i - FIRST) for i in layers}
    frames = "".join(
        f"{at(reach[i])},{at(reach[i] + STEP * 0.7)}{{transform:translateY({ROW * (i - FIRST)}px)}}"
        for i in range(FIRST, STOP)
    )
    css = (
        f".line{{transform:translateY({ROW * (STOP - FIRST)}px)}}"
        "@media (prefers-reduced-motion:no-preference){"
        f".line{{animation:line {SECONDS}s cubic-bezier(.5,0,.2,1) infinite}}"
        f"@keyframes line{{0%{{transform:none}}{frames}"
        f"{at(reach[STOP])},{at(end)}{{transform:translateY({ROW * (STOP - FIRST)}px)}}100%{{transform:none}}}}"
    )
    for i in range(FIRST + 1, STOP + 1):
        css += (
            f".g{i}{{animation:g{i} {SECONDS}s linear infinite}}@keyframes g{i}{{0%,{at(reach[i] - 0.12)}{{opacity:0}}"
            f"{at(reach[i])},{at(end)}{{opacity:1}}{at(end + 0.2)},100%{{opacity:0}}}}"
        )
    css += (
        f".hit{{transform-box:fill-box;transform-origin:center;animation:hit {SECONDS}s ease-out infinite}}"
        f"@keyframes hit{{0%,{at(reach[STOP])}{{transform:scale(1)}}{at(reach[STOP] + 0.2)}{{transform:scale(1.45)}}"
        f"{at(reach[STOP] + 0.6)},100%{{transform:scale(1)}}}}}}"
    )

    rows = []
    for i in layers:
        rows.append(text(mono, f"layer {i}", 838, y[i], 19, INK if i <= STOP else SOFT))
        if i > STOP:
            rows.append(f'<path d="M1088 {y[i] - 6}h.01M1101 {y[i] - 6}h.01M1114 {y[i] - 6}h.01" '
                        'stroke="#b9c2d3" stroke-width="5" stroke-linecap="round"/>')
        elif i == STOP:
            rows.append(f'<g class="g{i}"><rect x="1015" y="{y[i] - 22}" width="112" height="31" rx="5" fill="{GREEN}"/>'
                        + text(bold, guess[i], 1118, y[i], 20, WHITE, end=True)
                        + f'<path d="M1026 {y[i] - 7}l5 5.5 9-10" fill="none" stroke="{WHITE}" stroke-width="3.5" '
                        'stroke-linecap="round" stroke-linejoin="round"/></g>')
        else:
            rows.append(f'<g class="g{i}">{text(mono, guess[i], 1118, y[i], 20, INK, end=True)}</g>')

    sheet = (
        f'<rect x="785" y="51" width="372" height="340" rx="6" fill="{SHADE}" opacity=".55"/>'
        f'<rect x="776" y="42" width="372" height="340" rx="6" fill="{WHITE}"/>'
        f'<path d="M776 48q0-6 6-6h360q6 0 6 6v44H776z" fill="{PALE}"/><path d="M776 92h46v290h-46z" fill="#f1f3f8"/>'
        + text(mono, PROMPT, 796, 73, 16, INK)
        + f'<g class="line"><path d="M776 {TOP - 25}h372v{ROW}H776z" fill="{YELLOW}"/></g>'
        + f'<circle class="hit" cx="799" cy="{y[STOP] - 7}" r="9" fill="{RED}"/>'
        + "".join(rows)
    )
    icon = (
        '<g transform="translate(66 66)">'
        + "".join(f'<rect x="20" y="{11 * i}" width="36" height="7" rx="2" fill="{YELLOW if i == 2 else WHITE}"/>' for i in range(4))
        + '<circle cx="7" cy="25.5" r="6" fill="#ff6a5c"/></g>'
    )
    words = (
        text(load("Literata", 700, TITLE), TITLE, 63, 192, 80, WHITE)
        + text(load("Instrument+Sans", 600, TAGLINE), TAGLINE, 65, 241, 29, YELLOW)
        + text(load("Instrument+Sans", 400, DETAIL), DETAIL, 65, 281, 22, WHITE)
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 340" role="img"><title>{TITLE}. {TAGLINE}</title>\n'
        f"<style>{css}</style>\n"
        '<defs><clipPath id="c"><rect width="1200" height="340" rx="10"/></clipPath></defs>\n'
        f'<g clip-path="url(#c)"><path d="M0 0h1200v340H0z" fill="{DARK}"/><path d="M700 0h500v340H590z" fill="{LIGHT}"/>\n'
        f'<g transform="rotate(-2.5 960 200)">{sheet}</g>\n{icon}\n{words}</g></svg>\n'
    )


if __name__ == "__main__":
    (HERE / "banner.svg").write_text(draw())
