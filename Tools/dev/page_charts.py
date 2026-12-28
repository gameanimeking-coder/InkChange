"""The charts of the GitHub page, as SVG in light and dark. The numbers stand here and nowhere else.
    python Tools/dev/page_charts.py docs/page"""
import sys, os
OUT = sys.argv[1]
SAID = {95: "94 to 96%", 28: "26 to 30%"}             # measured as a range
LOOK = {"light": dict(bg="#ffffff", ink="#191919", soft="#666666", grid="#e4e4e4", a="#257de0", b="#b4b8bf", c="#f47230"),
        "dark": dict(bg="#0d1117", ink="#efefef", soft="#9c9c9c", grid="#2b3138", a="#338ced", b="#5d646e", c="#e76624")}
FONT = "font-family=\"-apple-system,'Segoe UI',Helvetica,Arial,sans-serif\""


def bars(name, title, note, rows, most, unit, two=None):
    """rows: (label, [(value, 'a' or 'b')...]); two: names of a and b for the legend"""
    for mode, c in LOOK.items():
        w, left, right, bar, gap = 820, 250, 84, 16, 2
        top = 84 if two else 66
        s, y = [], top
        size = lambda v: (w - left - right) * v / most                      # noqa: E731
        for label, values in rows:
            h = len(values) * bar + (len(values) - 1) * gap
            s.append(f'<text x="{left - 14}" y="{y + h / 2 + 5}" text-anchor="end" font-size="14" fill="{c["ink"]}">{label}</text>')
            for v, k in values:
                L = max(4, size(v))
                s.append(f'<path d="M{left} {y}h{L - 4:.1f}a4 4 0 0 1 4 4v{bar - 8}a4 4 0 0 1 -4 4H{left}z" fill="{c[k]}"/>')
                s.append(f'<text x="{left + L + 8:.1f}" y="{y + bar - 3}" font-size="13" fill="{c["ink"]}" font-weight="{600 if k == "a" else 400}">{SAID.get(v) or f"{v:g}{unit}"}</text>')
                y += bar + gap
            y += 16
        H = y + 6
        head = [f'<text x="20" y="28" font-size="17" font-weight="600" fill="{c["ink"]}">{title}</text>', f'<text x="20" y="49" font-size="13" fill="{c["soft"]}">{note}</text>']
        if two:
            x = left
            for k, n in zip("ac" if any(k == "c" for _l, vs in rows for _v, k in vs) else "ab", two):
                head.append(f'<rect x="{x}" y="62" width="11" height="11" rx="2" fill="{c[k]}"/><text x="{x + 17}" y="72" font-size="13" fill="{c["soft"]}">{n}</text>')
                x += 40 + 7.2 * len(n)
        lines = "".join(f'<path d="M{left + size(most * i / 4):.1f} {top - 6}V{H - 14}" stroke="{c["grid"]}"/>' for i in range(5))
        words = title + ". " + " ".join(f"{l}: " + ", ".join(f"{two[0 if k == 'a' else 1] + ' ' if two else ''}{v:g}{unit}" for v, k in vs) + "." for l, vs in rows)
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {H}" width="{w}" height="{H}" role="img" aria-label="{words}" {FONT}><rect width="{w}" height="{H}" rx="8" fill="{c["bg"]}"/>{"".join(head)}{lines}{"".join(s)}</svg>'
        open(os.path.join(OUT, f"{name}_{mode}.svg"), "w", encoding="utf-8", newline="\n").write(svg)


bars("chart_lines", "InkChange Lines against a trained panel model", "Measured with version 1.0, both in the same app on the same pages. Share of places without a fault, by our own strict checker.",
     [("Erasing, book 1", [(99.4, "a"), (99.5, "c")]), ("Erasing, book 2", [(99.6, "a"), (99.6, "c")]), ("Erasing, book 3", [(97.7, "a"), (97.4, "c")]),
      ("Lettering, book 1", [(75.7, "a"), (76.1, "c")]), ("Lettering, book 2", [(91.9, "a"), (92.1, "c")]), ("Lettering, book 3", [(74.6, "a"), (74.5, "c")])],
     100, "%", ("InkChange Lines, no training", "Trained model (YOLO)"))
bars("chart_better", "Before and after our own steps", "Measured with version 1.0 on real pages of three artists. Before = our own older version.",
     [("Bubble outline within 1 pixel", [(95, "a"), (28, "b")]), ("Fine detail kept, book 1", [(88, "a"), (62, "b")]), ("Fine detail kept, book 2", [(88, "a"), (65, "b")]),
      ("Fine detail kept, book 3", [(87, "a"), (58, "b")])], 100, "%", ("Now", "Before"))
bars("chart_time", "Seconds for one page, version 2.0", "Two short runs on a Radeon RX 6800 XT with the built-in AI, all loading included. In a whole book the loading hardly counts.",
     [("Six normal pages", [(20, "a")]), ("Four crowded pages", [(32, "a")])], 40, " s")
bars("chart_again", "The same six pages, translated twice, version 2.0", "The second time the reading is remembered.",
     [("First time", [(120, "b")]), ("Second time", [(61, "a")])], 140, " s")
bars("chart_finder", "Lines of text our own finder finds, version 2.0", "24 pages by lot from four books, kept sealed until the finder was finished. Counted against what the finder before it had found.",
     [("In speech bubbles (303 lines)", [(98, "a")]), ("Outside bubbles (85 lines)", [(87, "a")])], 100, "%")
bars("chart_eraser", "Erasing letters from clean artwork, version 2.0", "How far from the real artwork, in steps of grey out of 255: less is better. 146 places of two books.",
     [("Plain paper", [(0.3, "a"), (1.5, "c")]), ("Soft shading", [(1.0, "a"), (1.8, "c")]), ("A few lines", [(4.2, "a"), (4.4, "c")]), ("Dots", [(14.8, "a"), (14.8, "c")]),
      ("Dense drawing", [(19.5, "a"), (19.5, "c")])], 20, "", ("Our lines first, LaMa for the rest", "LaMa alone (version 1.0)"))
bars("chart_reader", "Letters read wrong out of 100, version 2.1", "384 pieces of lettering made by our own code. Its fonts are those of the practice, so this flatters our reader. Less is better.",
     [("Clean print", [(1.0, "a"), (3.0, "c")]), ("Small print", [(1.2, "a"), (3.6, "c")]), ("Tilted", [(0.6, "a"), (5.8, "c")]), ("On dots", [(0.2, "a"), (8.6, "c")]),
      ("Numbers across a column", [(0.6, "a"), (4.0, "c")]), ("Hollow letters", [(4.3, "a"), (20.1, "c")]), ("All twelve kinds", [(1.0, "a"), (5.2, "c")])], 24, "",
     ("Trained further by us", "Baberu OCR as it came"))
bars("chart_painter", "Redrawing real artwork, version 2.1", "How far from the real artwork, in steps of grey out of 255: less is better. 146 places of two books, the painter alone.",
     [("Plain paper", [(0.7, "a"), (0.9, "c")]), ("Soft shading", [(0.7, "a"), (1.1, "c")]), ("A few lines", [(3.0, "a"), (3.7, "c")]), ("Dots", [(11.7, "a"), (13.2, "c")]),
      ("Dense drawing", [(16.3, "a"), (17.6, "c")])], 20, "", ("Trained further by us", "LaMa as it came, its fault repaired (2.0.1)"))
bars("chart_speed", "Erasing and lettering, seconds for one page, version 2.1", "28 pages of a magazine (three are in both rows), with a stand-in for the translator, on a Radeon RX 6800 XT. Finding and reading are not in it.",
     [("12 pages, nothing special", [(7.1, "a"), (9.7, "b")]), ("19 pages, 16 with a hidden error", [(6.8, "a"), (62.1, "b")])], 70, " s", ("Now", "Before the repair"))
