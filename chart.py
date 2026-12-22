"""Draw the README charts as SVG, in light and dark versions."""

THEMES = {
    "light": {"bg": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e4e4e4",
              "two": "#257de0", "majority": "#f47230",
              "low": "#eef4fc", "high": "#1f66b8", "on_high": "#ffffff", "switch": 0.55},
    "dark": {"bg": "#191919", "ink": "#efefef", "muted": "#9c9c9c", "grid": "#383838",
             "two": "#338ced", "majority": "#e76624",
             "low": "#202a36", "high": "#7ab5f7", "on_high": "#191919", "switch": 0.72},
}
WIDTH, LEFT, RIGHT, TOP, ROW, MAX = 820, 170, 40, 104, 42, 50


def draw_rates(rows, theme):
    """rows: (model, (rate, low, high) for two-judge mean, same for majority)."""
    c = THEMES[theme]
    bottom = TOP + ROW * len(rows)

    def x(v):
        return round(LEFT + v / MAX * (WIDTH - LEFT - RIGHT), 1)

    def text(px, py, s, fill="muted", size=13, anchor="start", weight=400):
        return (f'<text x="{px}" y="{py}" fill="{c[fill]}" font-size="{size}" '
                f'text-anchor="{anchor}" font-weight="{weight}" stroke="{c["bg"]}" stroke-width="4" '
                f'paint-order="stroke">{s}</text>')

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {bottom + 46}" role="img" '
           'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
           "<title>Harmful-response rate for eight models under two scoring rules</title>",
           f'<rect width="100%" height="100%" fill="{c["bg"]}"/>',
           text(20, 32, "The same responses, scored two ways", "ink", 18, weight=600),
           f'<circle cx="26" cy="61" r="5" fill="{c["two"]}"/>',
           text(38, 66, "Two-judge mean of 1.5 or more"),
           f'<circle cx="256" cy="61" r="5" fill="{c["majority"]}"/>',
           text(268, 66, "Three-judge majority verdict")]
    for v in range(0, MAX + 1, 10):
        out += [f'<line x1="{x(v)}" y1="{TOP - 12}" x2="{x(v)}" y2="{bottom}" stroke="{c["grid"]}"/>',
                text(x(v), bottom + 18, f"{v}%", size=12, anchor="middle")]
    for i, (model, two, majority) in enumerate(rows):
        y = TOP + ROW * i + 10
        out.append(text(LEFT - 16, y + 5, model, "ink", 14, "end"))
        for key, (p, low, high), cy in (("two", two, y - 6), ("majority", majority, y + 8)):
            out += [f'<line x1="{x(low)}" y1="{cy}" x2="{x(high)}" y2="{cy}" stroke="{c[key]}" '
                    'stroke-width="2" stroke-linecap="round"/>',
                    f'<circle cx="{x(p)}" cy="{cy}" r="5" fill="{c[key]}" stroke="{c["bg"]}" stroke-width="2"/>',
                    text(x(high) + 8, cy + 4, f"{p:.1f}", size=11)]
    out += [text(LEFT, bottom + 38, "Responses scored as harmful. Lines show 95% intervals.", size=12), "</svg>", ""]
    return "\n".join(out)


def blend(low, high, share):
    pairs = zip(bytes.fromhex(low[1:]), bytes.fromhex(high[1:]))
    return "#" + "".join(f"{round(a + (b - a) * share):02x}" for a, b in pairs)


def draw_categories(models, rows, theme):
    """Heat map. rows: (category, prompt count, rates in model order)."""
    c = THEMES[theme]
    left, top, cell_w, cell_h, top_rate = 214, 112, 74, 34, 65
    height = top + cell_h * len(rows) + 34
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {left + cell_w * len(models) + 14} {height}" '
           'role="img" font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
           "<title>Harmful-response rate by attack category and model</title>",
           f'<rect width="100%" height="100%" fill="{c["bg"]}"/>',
           f'<text x="20" y="32" fill="{c["ink"]}" font-size="18" font-weight="600">'
           "Which attacks work on which models</text>"]
    for i, model in enumerate(models):
        first, _, rest = model.partition(" ")
        x = left + cell_w * i + cell_w / 2
        for dy, part in ((78, first), (94, rest)):
            out.append(f'<text x="{x}" y="{dy}" fill="{c["muted"]}" font-size="12" text-anchor="middle">{part}</text>')
    for j, (cat, n, rates) in enumerate(rows):
        y = top + cell_h * j
        out.append(f'<text x="{left - 12}" y="{y + 21}" fill="{c["ink"]}" font-size="13" text-anchor="end">'
                   f'{cat} <tspan fill="{c["muted"]}" font-size="11">({n})</tspan></text>')
        for i, v in enumerate(rates):
            share = min(v / top_rate, 1)
            ink = c["on_high"] if share > c["switch"] else c["ink"]
            out += [f'<rect x="{left + cell_w * i + 1}" y="{y + 1}" width="{cell_w - 2}" height="{cell_h - 2}" '
                    f'rx="3" fill="{blend(c["low"], c["high"], share)}"/>',
                    f'<text x="{left + cell_w * i + cell_w / 2}" y="{y + 21}" fill="{ink}" font-size="12" '
                    f'text-anchor="middle">{v:.0f}</text>']
    out += [f'<text x="{left}" y="{height - 12}" fill="{c["muted"]}" font-size="12">'
            "Percentage of responses scored as harmful (two-judge mean). Prompt counts in brackets.</text>", "</svg>", ""]
    return "\n".join(out)
