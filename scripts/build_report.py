"""Build reports/report.pdf from reports/report.md (Markdown -> HTML -> PDF via headless Chrome).

Run: python scripts/build_report.py
Needs Google Chrome; set CHROME=/path/to/chrome if it is not in the default macOS location.
"""

import html
import os
import re
import subprocess
from pathlib import Path

import mistune

REPORTS = Path(__file__).resolve().parents[1] / "reports"
CHROME = os.getenv("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

CSS = """
@page { size: A4; margin: 16mm 15mm; }
body { font: 10.5pt/1.5 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; color: #1f2328; }
h1 { font-size: 20pt; border-bottom: 2px solid #1f2328; padding-bottom: 4px; }
h2 { font-size: 14pt; margin-top: 22px; border-bottom: 1px solid #d0d7de; padding-bottom: 2px;
     break-after: avoid; }
table { border-collapse: collapse; margin: 8px 0; font-size: 9pt; break-inside: avoid; }
th, td { border: 1px solid #d0d7de; padding: 3px 7px; text-align: left; vertical-align: top; }
th { background: #f6f8fa; }
code { font: 8.8pt Menlo, Consolas, monospace; background: #f6f8fa; padding: 0 3px; }
pre { background: #f6f8fa; padding: 8px; white-space: pre-wrap; word-break: break-all;
      break-inside: avoid; }
pre code { padding: 0; }
img { max-width: 100%; max-height: 80mm; display: block; margin: 6px auto; break-inside: avoid; }
img[src^="screenshots/"] { border: 1px solid #d0d7de; max-height: 135mm; }
p:has(> img + img) { display: flex; gap: 4%; justify-content: center; }
p:has(> img + img) img { max-width: 46%; margin: 6px 0; }
p:has(> img) { break-inside: avoid; }
pre.mermaid { background: none; text-align: center; font-size: 13pt; }
"""


def main() -> None:
    text = (REPORTS / "report.md").read_text()
    diagrams: list[str] = []

    def stash(m: re.Match) -> str:
        diagrams.append(m.group(1))
        return f"MERMAID{len(diagrams) - 1}"

    text = re.sub(r"```mermaid\n(.*?)```", stash, text, flags=re.S)
    body = mistune.create_markdown(plugins=["table"], escape=False)(text)
    for i, d in enumerate(diagrams):
        body = body.replace(f"<p>MERMAID{i}</p>", f'<pre class="mermaid">{html.escape(d)}</pre>')

    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Heart Disease MLOps</title>
<style>{CSS}</style></head><body>{body}
<script src="https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.min.js"
 integrity="sha384-rbtjAdnIQE/aQJGEgXrVUlMibdfTSa4PQju4HDhN3sR2PmaKFzhEafuePsl9H/9I"
 crossorigin="anonymous"></script>
<script>mermaid.initialize({{startOnLoad: true, theme: "neutral"}});</script></body></html>"""
    tmp = REPORTS / ".report.html"  # next to report.md so relative image paths work
    tmp.write_text(page)
    try:
        subprocess.run(
            [CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
             "--virtual-time-budget=20000", f"--print-to-pdf={REPORTS / 'report.pdf'}",
             tmp.as_uri()],
            check=True, capture_output=True,
        )  # fmt: skip
    finally:
        tmp.unlink()
    print(f"wrote {REPORTS / 'report.pdf'}")


if __name__ == "__main__":
    main()
