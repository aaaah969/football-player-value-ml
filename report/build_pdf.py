"""Print the project report notebook to report/project_report.pdf.

Usage (from the repository root):   python report/build_pdf.py

What it does:
1. Exports report/project_report.ipynb to HTML without the "In [ ]" prompts (it does NOT re-run the notebook;
   run it first with `jupyter nbconvert --to notebook --execute --inplace report/project_report.ipynb`, from report/,
   if its outputs should be refreshed).
2. Adds print CSS: A4 pages, wrapped code and tables, figures never split, each "##" section on a new page.
3. Prints it with headless Google Chrome or Microsoft Edge through the DevTools protocol (the same method as
   docs/team_handbook/build_handbook.py), with page numbers in the footer.
4. If pymupdf is installed, adds a clickable outline (bookmarks) of the "#", "##" and "###" headings.

Needs: nbconvert and tornado (both in requirements-lock.txt), Chrome or Edge, optionally pymupdf.
Temporary files go to a system temp folder that is deleted at the end; only the PDF is written to the repo.
"""
from __future__ import annotations

import asyncio
import base64
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from tornado.websocket import websocket_connect

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "report" / "project_report.ipynb"
PDF = ROOT / "report" / "project_report.pdf"
TITLE = "Football Player Market Value – project report"
PORT = 9341

PRINT_CSS = """
<style>
@page { size: A4; margin: 14mm 12mm 16mm 12mm; }
@media print {
  body { font-size: 10pt; }
  .jp-Notebook, .jp-Cell { padding: 0 !important; }
  .jp-Cell { margin-bottom: 4px; }
  pre, .jp-OutputArea-output pre { white-space: pre-wrap !important; word-break: break-word; font-size: 7.6pt !important;
                                    line-height: 1.3 !important; }
  .jp-InputArea-editor { font-size: 7.6pt !important; }
  .jp-RenderedHTMLCommon table, table.dataframe { font-size: 7.2pt !important; table-layout: auto; max-width: 100%;
                                                  page-break-inside: auto; }
  .jp-RenderedHTMLCommon td, .jp-RenderedHTMLCommon th { white-space: normal !important; word-break: break-word;
                                                         padding: 2px 4px !important; }
  .jp-RenderedHTMLCommon tr { page-break-inside: avoid; }
  img { max-width: 100% !important; height: auto; page-break-inside: avoid; break-inside: avoid; }
  .jp-OutputArea-output img { display: block; }
  h1, h2, h3 { page-break-after: avoid; break-after: avoid; }
  h2 { page-break-before: always; break-before: page; }
  .jp-MarkdownCell:first-child h2 { page-break-before: avoid; }
}
</style>
"""

FOOTER = ('<div style="font-size:7pt;width:100%;padding:0 12mm;color:#777;display:flex;justify-content:space-between;">'
          f'<span>{TITLE}</span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>')


def find_browser() -> str:
    for p in [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              "/usr/bin/google-chrome", "/usr/bin/chromium", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]:
        if Path(p).exists():
            return p
    sys.exit("Google Chrome or Microsoft Edge is needed to print the PDF")


def export_html(work: Path) -> Path:
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", "--no-prompt",
                    "--output-dir", str(work), "--output", "report_print", str(NOTEBOOK)], check=True)
    html_path = work / "report_print.html"
    html = html_path.read_text(encoding="utf-8").replace("</head>", PRINT_CSS + "</head>", 1)
    html_path.write_text(html, encoding="utf-8")
    return html_path


def clean_outline(raw_toc: list) -> list:
    toc = []
    for level, title, page_no in raw_toc:
        title = title.replace("¶", "").strip()
        half = len(title) // 2              # Chrome sometimes repeats a heading's text: "AbcAbc" -> "Abc"
        if len(title) % 2 == 0 and title[:half] == title[half:]:
            title = title[:half]
        title = title.replace("fromRaw", "from Raw")    # the title wraps over two lines and Chrome drops the space
        if level <= 3:
            toc.append([level, title, page_no])
    return toc


async def print_pdf(page: dict, html_path: Path) -> None:
    ws = await websocket_connect(page["webSocketDebuggerUrl"], max_message_size=1024 * 2**20)
    n = 0

    async def cmd(method, **params):
        nonlocal n
        n += 1
        mid = n
        await ws.write_message(json.dumps({"id": mid, "method": method, "params": params}))
        while True:
            msg = json.loads(await ws.read_message())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg.get("result", {})

    await cmd("Page.enable")
    await cmd("Page.navigate", url=html_path.resolve().as_uri())
    for _ in range(240):
        r = await cmd("Runtime.evaluate", returnByValue=True,
                      expression="document.readyState === 'complete' && [...document.images].every(i => i.complete)")
        if r["result"].get("value"):
            break
        await asyncio.sleep(0.5)
    await asyncio.sleep(1.5)                # let fonts and math rendering settle

    async def pdf(tagged: bool) -> bytes:
        r = await cmd("Page.printToPDF", printBackground=True, preferCSSPageSize=True, displayHeaderFooter=True,
                      headerTemplate="<div></div>", footerTemplate=FOOTER, generateDocumentOutline=tagged,
                      generateTaggedPDF=tagged, transferMode="ReturnAsBase64")
        return base64.b64decode(r["data"])

    tagged = await pdf(True)                # has the outline but is larger
    try:
        import pymupdf                      # optional: copy the outline onto a small untagged print
    except ImportError:
        PDF.write_bytes(tagged)
    else:
        doc = pymupdf.open(stream=await pdf(False), filetype="pdf")
        doc.set_toc(clean_outline(pymupdf.open(stream=tagged, filetype="pdf").get_toc()))
        doc.set_metadata({"title": TITLE, "author": "Project B team", "subject": "Machine Learning course project",
                          "creator": "report/build_pdf.py"})
        PDF.write_bytes(doc.tobytes(garbage=4, deflate=True, clean=True))
    ws.close()


def main() -> None:
    if not NOTEBOOK.exists():
        sys.exit(f"missing {NOTEBOOK.relative_to(ROOT).as_posix()}")
    with tempfile.TemporaryDirectory(prefix="report_pdf_") as tmp:
        work = Path(tmp)
        html_path = export_html(work)
        proc = subprocess.Popen([find_browser(), "--headless=new", "--disable-gpu", f"--remote-debugging-port={PORT}",
                                 f"--user-data-dir={work / 'browser-profile'}", "--allow-file-access-from-files",
                                 "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            page = None
            for _ in range(80):
                try:
                    pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
                    page = next(t for t in pages if t["type"] == "page")
                    break
                except Exception:
                    time.sleep(0.25)
            if page is None:
                sys.exit("the browser did not start")
            asyncio.run(print_pdf(page, html_path))
        finally:
            proc.kill()
            proc.wait()
    print(f"wrote {PDF.relative_to(ROOT).as_posix()} ({PDF.stat().st_size / 2**20:.2f} MB)")


if __name__ == "__main__":
    main()
