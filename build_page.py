"""Render README.md into index.html (GitHub Pages) in the presentation's visual style.

    pip install markdown && python build_page.py
"""

import re
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent
md = (ROOT / "README.md").read_text(encoding="utf-8")

# Title and tagline become the hero; the rest is the body.
title = re.search(r"^# (.+)$", md, re.M).group(1)
body_md = md.split("\n", 1)[1]
html = markdown.markdown(body_md, extensions=["tables", "fenced_code", "toc", "attr_list"])

html = re.sub(r"<thead>\s*<tr>\s*(<th></th>\s*)+</tr>\s*</thead>", "", html)   # headerless link tables
# Images: a caption from the alt text, inside a figure.
html = re.sub(r'<p><img alt="([^"]*)" src="([^"]+)" ?/?></p>',
              r'<figure><img src="\2" alt="\1" loading="lazy"><figcaption>\1</figcaption></figure>', html)
# Section headings get the deck's gate-number kicker: "1. Introduction" -> kicker "01"
html = re.sub(r'<h2 id="([^"]+)">(\d)\. ([^<]+)</h2>',
              lambda m: f'<h2 id="{m.group(1)}"><span class="gate">0{m.group(2)}</span>{m.group(3)}</h2>', html)
head, rest = title.split(":", 1) if ":" in title else (title, "")
toc = "".join(f'<a href="#{i}">{t}</a>' for i, t in re.findall(r'<h2 id="([^"]+)">(?:<span class="gate">\d+</span>)?([^<]+)</h2>', html))

page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="Door-to-door US travel search that predicts first and checks last. CPSC 1710 final project.">
<style>
:root {{
  --bg: #050505; --panel: #0E1013; --line: #262A31; --text: #F5F7FA; --muted: #8C96A3;
  --blue: #3D8BFF; --blue-dim: #1D4E99; --sky: #A8D8FF; --cyan: #5CE1FF; --neon: #E8FF3B;
  --head: Bahnschrift, "DIN Alternate", "Avenir Next Condensed", "Segoe UI", Helvetica, Arial, sans-serif;
  --body: "Segoe UI", -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif;
  --mono: Consolas, "SF Mono", Menlo, "Courier New", monospace;
}}
* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; }}
body {{ margin: 0; background: var(--bg); color: var(--text); font: 17px/1.65 var(--body); }}
a {{ color: var(--sky); }}
.hero {{ padding: 80px 24px 40px; max-width: 1060px; margin: 0 auto; }}
.kicker {{ font-family: var(--mono); font-size: 14px; letter-spacing: 3px; color: var(--blue); text-transform: uppercase; }}
.hero h1 {{ font-family: var(--head); font-size: clamp(36px, 6vw, 64px); line-height: 1.04; margin: 14px 0 0; }}
.hero h1 .neon {{ color: var(--neon); }}
nav.toc {{ position: sticky; top: 0; z-index: 5; background: rgba(5,5,5,.88); backdrop-filter: blur(8px); border-bottom: 1px solid var(--line); }}
nav.toc div {{ max-width: 1060px; margin: 0 auto; padding: 10px 24px; display: flex; gap: 20px; overflow-x: auto; white-space: nowrap; }}
nav.toc a {{ color: var(--muted); text-decoration: none; font-size: 14px; }}
nav.toc a:hover {{ color: var(--text); }}
main {{ max-width: 1060px; margin: 0 auto; padding: 10px 24px 100px; }}
main > p:first-child strong {{ font-size: 21px; }}
h2 {{ font-family: var(--head); font-size: 34px; line-height: 1.1; margin: 64px 0 18px; scroll-margin-top: 60px; }}
h2 .gate {{ display: block; font-family: var(--mono); font-size: 14px; letter-spacing: 3px; color: var(--blue); margin-bottom: 8px; }}
h3 {{ font-family: var(--head); font-size: 22px; margin: 34px 0 10px; color: var(--text); }}
hr {{ border: 0; border-top: 1px solid var(--line); margin: 48px 0 0; }}
p, li {{ color: #D9DEE5; }}
strong {{ color: var(--text); }}
em {{ color: var(--sky); font-style: normal; }}
blockquote {{ margin: 18px 0; padding: 14px 18px; background: var(--panel); border-left: 3px solid var(--neon); border-radius: 8px; }}
blockquote p {{ margin: 0; }}
code {{ font-family: var(--mono); font-size: .88em; background: #0F2440; color: var(--sky); padding: 1px 6px; border-radius: 5px; }}
pre {{ background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 16px 18px; overflow-x: auto; }}
pre code {{ background: none; color: #D9DEE5; padding: 0; font-size: 13.5px; line-height: 1.55; }}
table {{ width: 100%; border-collapse: collapse; margin: 18px 0; font-size: 15px; background: var(--panel); border: 1px solid var(--line); border-radius: 12px; overflow: hidden; display: block; overflow-x: auto; }}
th, td {{ text-align: left; padding: 10px 14px; border-bottom: 1px solid var(--line); vertical-align: top; }}
th {{ font-family: var(--mono); font-size: 12px; letter-spacing: 1.5px; text-transform: uppercase; color: var(--muted); font-weight: 400; }}
tr:last-child td {{ border-bottom: 0; }}
figure {{ margin: 26px 0; }}
figure img {{ width: 100%; border-radius: 12px; border: 1px solid var(--line); display: block; }}
figcaption {{ color: var(--muted); font-size: 14px; margin-top: 8px; }}
footer {{ max-width: 1060px; margin: 0 auto; padding: 24px; color: var(--muted); font-size: 13px; border-top: 1px solid var(--line); }}
</style>
</head>
<body>
<header class="hero">
  <div class="kicker">CPSC 1710 · Final project · Showcase report</div>
  <h1>{head}{':' if rest else ''}<br><span class="neon">{rest.strip()}</span></h1>
</header>
<nav class="toc"><div>{toc}</div></nav>
<main>
{html}
</main>
<footer>Fairwinds Routefinder · Leopold Forest · December 2026 · generated from README.md by build_page.py</footer>
</body>
</html>
"""
(ROOT / "index.html").write_text(page, encoding="utf-8")
print("wrote index.html", len(page) // 1024, "KB")
