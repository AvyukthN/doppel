"""Draws docs/how_it_works.svg and its dark twin. Run: python docs/how_it_works.py docs"""
import sys
from pathlib import Path

SANS = '-apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif'
MONO = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace'
THEMES = {
 "light": dict(bg="none", card="#ffffff", cardS="#d0d7de", t="#1f2328", s="#656d76", h="#57606a", grp="#f6f8fa", grpS="#afb8c1",
               badge="#1f2328", bn="#ffffff", flow="#8c959f", fit="#2563eb", mea="#d9480f", chip="#ffffff", chipS="#d0d7de", chipT="#424a53"),
 "dark":  dict(bg="none", card="#161b22", cardS="#3d444d", t="#e6edf3", s="#9198a1", h="#9198a1", grp="#0d1117", grpS="#3d444d",
               badge="#e6edf3", bn="#0d1117", flow="#7d8590", fit="#4c8dff", mea="#ff8a4c", chip="#0d1117", chipS="#3d444d", chipT="#c9d1d9"),
}
def build(c):
    o = []
    a = o.append
    W, H = 950, 640
    a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
      'aria-label="Doppel pipeline. Prepare: two Inspect logs are loaded into transcripts and split. The fitting-set transcripts go to Discover, then Merge produces a frozen codebook. The measuring-set transcripts go to Annotate with that codebook, and the labels go to Compare.">')
    a('<defs>')
    for k in ("flow", "fit", "mea"):
        a(f'<marker id="m{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 1 L10 5 L0 9 z" fill="{c[k]}"/></marker>')
    a('</defs>')
    def text(x, y, s, size=13, w=400, fill=c["s"], font=SANS, anchor="start", extra=""):
        a(f'<text x="{x}" y="{y}" font-family=\'{font}\' font-size="{size}" font-weight="{w}" fill="{fill}" text-anchor="{anchor}"{extra}>{s}</text>')
    def group(x, y, w, h, label):
        a(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{c["grp"]}" stroke="{c["grpS"]}" stroke-width="1.2" stroke-dasharray="5 4"/>')
        text(x + 16, y - 10, label, 11, 700, c["h"], extra=' letter-spacing="1.2"')
    def card(x, y, w, n, title, sub):
        a(f'<rect x="{x}" y="{y}" width="{w}" height="60" rx="10" fill="{c["card"]}" stroke="{c["cardS"]}" stroke-width="1.2"/>')
        a(f'<circle cx="{x+26}" cy="{y+30}" r="12" fill="{c["badge"]}"/>')
        text(x + 26, y + 34, n, 11.5, 700, c["bn"], anchor="middle")
        text(x + 48, y + 26, title, 15, 600, c["t"])
        text(x + 48, y + 45, sub, 12.5)
    def cyl(x, y, w, h, title, sub):
        rx, ry = w / 2, 11
        a(f'<path d="M{x} {y+ry} A{rx} {ry} 0 0 1 {x+w} {y+ry} V{y+h-ry} A{rx} {ry} 0 0 1 {x} {y+h-ry} Z" fill="{c["card"]}" stroke="{c["cardS"]}" stroke-width="1.2"/>')
        a(f'<path d="M{x} {y+ry} A{rx} {ry} 0 0 0 {x+w} {y+ry}" fill="none" stroke="{c["cardS"]}" stroke-width="1.2"/>')
        text(x + w / 2, y + h / 2 + 6, title, 14.5, 600, c["t"], anchor="middle")
        text(x + w / 2, y + h / 2 + 24, sub, 12.5, anchor="middle")
    def chip(x, y, s, color=None, anchor="start"):
        w = len(s) * 6.75 + 16
        x0 = x if anchor == "start" else x - w / 2
        a(f'<rect x="{x0}" y="{y-11}" width="{w}" height="22" rx="11" fill="{c["chip"]}" stroke="{color or c["chipS"]}" stroke-width="1.1"/>')
        text(x0 + 8, y + 4, s, 11.5, 500, color or c["chipT"], MONO)
    def line(d, k="flow", wdt=1.6):
        a(f'<path d="{d}" fill="none" stroke="{c[k]}" stroke-width="{wdt}" stroke-linejoin="round" marker-end="url(#m{k})"/>')

    # containers
    group(20, 60, 300, 410, "PREPARE")
    group(580, 60, 350, 560, "ANALYSE")

    # transcript sets leaving Split (drawn first so cards sit on top)
    line("M300 396 H342 Q350 396 350 388 V32 Q350 24 358 24 H692 Q700 24 700 32 V80", "fit", 2.2)
    line("M300 428 H544 Q552 428 552 420 Q552 384 560 384 H632 Q640 384 640 392 V400", "mea", 2.2)
    chip(505, 24, "fitting-set transcripts", c["fit"], "middle")
    chip(426, 428, "measuring-set transcripts", c["mea"], "middle")

    # left column (x 40..300, centre 170)
    cyl(40, 84, 260, 76, "Two Inspect logs", "")
    text(170, 146, "baseline.eval · intervention.eval", 11.5, 500, c["s"], MONO, "middle")
    card(40, 240, 260, "1", "Load", "checked, counted, diffed")
    card(40, 380, 260, "2", "Split", "stratified by arm × outcome")
    line("M170 160 V236")
    chip(170, 200, "two EvalLogs", anchor="middle")
    line("M170 300 V376")
    chip(170, 340, "all transcripts", anchor="middle")

    # right column (x 600..910, centre 755)
    card(600, 84, 310, "3", "Discover", "patterns of reasoning, quoted")
    card(600, 214, 310, "4", "Merge", "merge requests, blind naming")
    cyl(640, 312, 230, 52, "", "")
    text(755, 344, "codebook.yaml · frozen by sha256", 11.5, 600, c["t"], MONO, "middle")
    card(600, 404, 310, "5", "Annotate", "one judge call per transcript")
    card(600, 534, 310, "6", "Compare", "rates, Wilson CIs, Fisher tests")
    line("M755 144 V210")
    chip(755, 177, "patterns + verified quotes", anchor="middle")
    line("M755 274 V308")
    line("M755 364 V400")
    line("M755 464 V530")
    chip(755, 497, "labels per transcript × code", anchor="middle")

    # legend
    ly = 520
    text(24, ly, "LEGEND", 11, 700, c["h"], extra=' letter-spacing="1.2"')
    for i, (k, s) in enumerate([("fit", "transcripts used to find patterns"), ("mea", "held-out transcripts that are counted"), ("flow", "artifact passed between steps")]):
        y = ly + 22 + i * 22
        a(f'<path d="M24 {y-4} H58" stroke="{c[k]}" stroke-width="{2.2 if k != "flow" else 1.6}" marker-end="url(#m{k})"/>')
        text(68, y, s, 12.5)
    a('</svg>')
    return "\n".join(o)
out = Path(sys.argv[1])
(out / "how_it_works.svg").write_text(build(THEMES["light"]))
(out / "how_it_works_dark.svg").write_text(build(THEMES["dark"]))
