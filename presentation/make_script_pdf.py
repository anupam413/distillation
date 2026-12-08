"""Printable speaker script: one page per slide, with the slide's picture and what to say under it.

    python -m presentation.make_script_pdf      # writes presentation/kd_distillation_talk_script.pdf

Needs Windows with PowerPoint (it exports the slide pictures through PowerPoint), pywin32 and PyMuPDF
(both come with Anaconda). The text comes from script.md, the same source as the speaker notes, so rebuild
the deck first (node presentation/build_deck.js) and then run this.
"""
from __future__ import annotations

import html
import re
import tempfile
from pathlib import Path

import fitz  # PyMuPDF

HERE = Path(__file__).resolve().parent
DECK = HERE / "kd_distillation_talk.pptx"
SCRIPT = HERE / "script.md"
OUT = HERE / "kd_distillation_talk_script.pdf"
FONTS = Path("C:/Windows/Fonts")  # Calibri, which has the Greek and math characters (τ, ½, −)

CSS = """
@font-face { font-family: body; src: url(calibri.ttf); }
@font-face { font-family: body; src: url(calibrib.ttf); font-weight: bold; }
@font-face { font-family: body; src: url(calibrii.ttf); font-style: italic; }
* { font-family: body; font-size: 12pt; line-height: 1.35; color: #14202E; }
p { margin: 0 0 7pt 0; }
li { margin: 0 0 4pt 0; }
.cue { color: #B4470F; font-style: italic; }
.code { color: #3C4757; background-color: #F0F2F5; }
.head { font-size: 15pt; font-weight: bold; margin: 0; }
.meta { font-size: 11pt; color: #5F6B7A; margin: 0 0 4pt 0; }
td, th { font-size: 11pt; padding: 2pt 8pt 2pt 0; text-align: left; }
"""


def export_slides(folder: Path) -> list[Path]:
    import win32com.client

    app = win32com.client.Dispatch("PowerPoint.Application")
    try:
        pres = app.Presentations.Open(str(DECK), True, False, False)  # read-only, no window
        paths = []
        for i in range(1, pres.Slides.Count + 1):
            p = folder / f"slide-{i:02d}.png"
            pres.Slides(i).Export(str(p), "PNG", 1600, 900)
            paths.append(p)
        pres.Close()
        return paths
    finally:
        app.Quit()


def inline(text: str) -> str:
    t = html.escape(text, quote=False)
    t = re.sub(r"`(.+?)`", r'<span class="code">\1</span>', t)
    t = re.sub(r"\*\[(.+?)\]\*", r'<span class="cue">[\1]</span>', t, flags=re.S)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t, flags=re.S)
    return re.sub(r"\*(.+?)\*", r"<i>\1</i>", t, flags=re.S)


def to_html(body: str) -> str:
    out = []
    for block in re.split(r"\n\s*\n", body.strip()):
        lines = block.split("\n")
        if lines[0].startswith("- "):
            items = re.split(r"\n(?=- )", block)
            out.append("<ul>" + "".join(f"<li>{inline(' '.join(i[2:].split()))}</li>" for i in items) + "</ul>")
        else:
            out.append(f"<p>{inline(' '.join(block.split()))}</p>")
    return "".join(out)


def read_script() -> tuple[str, list[dict]]:
    md = SCRIPT.read_text(encoding="utf-8")
    parts = re.split(r"^## ", md, flags=re.M)
    slides = []
    for part in parts[1:]:
        m = re.match(r"Slide (\d+) · ([^\n]*)\n(.*)", part, flags=re.S)
        if m:
            title, _, time = m.group(2).rpartition(" · ")
            slides.append({"n": int(m.group(1)), "title": title, "time": time, "body": m.group(3)})
    intro = parts[0].split("\n", 1)[1]  # drop the "# ..." line
    return intro, slides


def seconds(time: str) -> int:
    m = re.search(r"(\d+):(\d\d)", time)
    return int(m.group(1)) * 60 + int(m.group(2)) if m else 0


def main() -> None:
    intro, slides = read_script()
    archive = fitz.Archive(str(FONTS))
    doc = fitz.open()
    W, H, M = 612, 792, 50  # US Letter, points

    # Page 1: how to use it, and the timing plan
    page = doc.new_page(width=W, height=H)
    rows, total = [], 0
    for s in slides:
        total += seconds(s["time"])
        rows.append(f"<tr><td>{s['n']}</td><td>{html.escape(s['title'])}</td><td>{html.escape(s['time'])}</td>"
                    f"<td>{total // 60}:{total % 60:02d}</td></tr>")
    first = (f'<p class="head">Speaker script: When Does Distillation Pay Off?</p>{to_html(intro)}'
             "<table><tr><th>Slide</th><th>Title</th><th>Time</th><th>Elapsed</th></tr>" + "".join(rows) + "</table>")
    page.insert_htmlbox(fitz.Rect(M, M, W - M, H - M), first, css=CSS, archive=archive)

    with tempfile.TemporaryDirectory() as tmp:
        images = export_slides(Path(tmp))
        if len(images) != len(slides):
            raise SystemExit(f"the deck has {len(images)} slides but script.md has {len(slides)} slide sections")
        for s, img in zip(slides, images):
            page = doc.new_page(width=W, height=H)
            head = (f'<p class="head">Slide {s["n"]} of {len(slides)} · {html.escape(s["title"])}</p>'
                    f'<p class="meta">{html.escape(s["time"])}</p>')
            page.insert_htmlbox(fitz.Rect(M, M - 10, W - M, M + 40), head, css=CSS, archive=archive)
            iw = W - 2 * M
            ih = iw * 9 / 16
            box = fitz.Rect(M, M + 42, W - M, M + 42 + ih)
            page.insert_image(box, filename=str(img))
            page.draw_rect(box, color=(0.84, 0.85, 0.88), width=0.5)
            spare, _ = page.insert_htmlbox(fitz.Rect(M, box.y1 + 16, W - M, H - M), to_html(s["body"]),
                                           css=CSS, archive=archive)
            if spare < 0:
                raise SystemExit(f"slide {s['n']}: the script does not fit on one page; shorten it in script.md")
    doc.save(OUT)
    print(f"wrote {OUT} ({doc.page_count} pages)")


if __name__ == "__main__":
    main()
