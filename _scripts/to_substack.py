#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "python-substack==0.10.0",
#   "markdown-it-py",
#   "mdit-py-plugins",
#   "pillow",
#   "playwright",
#   "pyyaml",
# ]
# ///
"""Create an unpublished Substack draft from a Jekyll post.

    uv run _scripts/to_substack.py _posts/2026-10-29-flavor.md [--dry-run]

Substack's importer breaks root-relative images, can't take SVGs, flattens
tables into one paragraph, and leaves footnotes as dead links. So this rewrites
the post first: tables and SVGs become PNGs in _substack/<slug>/, <picture> and
<img> become Markdown images, and site links become absolute. python-substack
then uploads the images and creates the draft with native footnotes, using
Substack's undocumented API. Nothing here publishes or sends anything.

--dry-run stops after writing _substack/<slug>/ and doesn't need a login.
Re-running creates another draft, so delete the stale one in Substack.
"""
import argparse
import base64
import getpass
import html
import json
import os
import re
import shutil
import sys
import textwrap
from collections import Counter
from pathlib import Path

import yaml
from markdown_it import MarkdownIt
from mdit_py_plugins.footnote import footnote_plugin
from PIL import Image
from playwright.sync_api import sync_playwright
from substack import Api, mdrender
from substack.exceptions import SubstackAPIException, SubstackRequestException

ROOT = Path(__file__).resolve().parent.parent
SITE = "https://hbfreed.com"
PUBLICATION = "https://hbfreed.substack.com"
COOKIE_FILE = Path.home() / ".config/substack/cookie"

# Substack scales every image to its 728px column, so a table's width sets how
# big its text reads. 600 matches body text on desktop and stays legible on phones.
TABLE_WIDTH = 600
ALT_LIMIT = 500

# Images are drawn with the live site's stylesheet so they match the blog. These
# rules only drop its column padding and stop it from clipping wide tables.
SITE_CSS = f"{SITE}/assets/css/main.css"
CSS = f"""
#shot {{ display: table; width: {TABLE_WIDTH}px; padding: 0; }}
#shot table {{ max-width: none; }}
#shot svg {{ display: block; max-width: none; }}
"""


def with_typography(md):
    """Curl quotes and dashes like kramdown does on the site."""
    md.options["typographer"] = True
    return md.enable(["replacements", "smartquotes"])


MD = with_typography(MarkdownIt("commonmark").use(footnote_plugin).enable(["table", "strikethrough"]))
FOOTNOTE_REF = re.compile(r"\[\^[^\]\s]+\]")
IMAGE = re.compile(
    r'(?:<a\b[^>]*?\bhref="([^"]*)"[^>]*>\s*)?(?:<picture>.*?)?<img\b([^>]*)>'
    r"(?:\s*</picture>)?(?:\s*</a>)?"
)


def find_chromium():
    cached = sorted(Path.home().glob(".cache/ms-playwright/chromium-*/chrome-linux*/chrome"))
    if cached:
        return str(cached[-1])
    return next(filter(None, map(shutil.which, ["chromium", "google-chrome", "brave-browser"])), None)


def screenshot(page, body, out):
    page.set_content(
        f'<!doctype html><meta charset="utf-8"><style>{CSS}</style><div id="shot" class="page__content">{body}</div>'
    )
    page.add_style_tag(url=SITE_CSS)
    page.locator("#shot").screenshot(path=out)


def image_markdown(path, alt="", href=None):
    """A Markdown image plus the marker that gives Substack its real dimensions."""
    alt = re.sub(r"[\[\]`\\\n]", "", html.unescape(alt))
    out = f"![{alt}]({path})"
    if href:
        out = f"[{out}]({href})"
    if path.startswith("http"):
        return f"\n\n{out}\n\n"
    width, height = Image.open(path).size
    marker = base64.urlsafe_b64encode(json.dumps({"width": width, "height": height}).encode()).decode()
    return f"\n\n{out}\n\n<!-- python-substack-image:v1 {marker} -->\n\n"


def table_to_image(source, page, out, warn):
    refs = FOOTNOTE_REF.findall(source)
    rendered = MD.render(FOOTNOTE_REF.sub("", source))
    if "<a " in rendered:
        warn(f"{out.name}: links in this table won't be clickable in the image")
    screenshot(page, rendered, out)
    alt = textwrap.shorten(re.sub(r"<[^>]+>", " ", rendered), ALT_LIMIT, placeholder="…")
    result = image_markdown(str(out), "Table: " + alt)
    if refs:
        warn(f"{out.name}: moved footnote {' '.join(refs)} out of the table to a note below it")
        result += f"Note for the table above:{''.join(refs)}\n\n"
    return result


def convert_image(match, page, outdir, warn):
    href, attrs = match.group(1), dict(re.findall(r'([\w-]+)="([^"]*)"', match.group(2)))
    src = attrs.get("src", "")
    local = src.removeprefix(SITE).lstrip("/")
    if src.startswith("http") and not src.startswith(SITE):
        return image_markdown(src, attrs.get("alt", ""), href)
    if not Path(local).is_file():
        sys.exit(f"Image not found: {src}")
    if local.endswith(".svg"):
        out = outdir / f"{Path(local).stem}.png"
        screenshot(page, Path(local).read_text(), out)
        local = str(out)
    return image_markdown(local, attrs.get("alt", ""), href)


def heading_anchors(tokens):
    """Map each heading's site anchor to the nearest one Substack also anchors: it skips h5 and h6."""
    anchors, last = {}, None
    for token, inline in zip(tokens, tokens[1:]):
        if token.type != "heading_open":
            continue
        text = "".join(c.content for c in inline.children if c.type in ("text", "code_inline"))
        slug = re.sub(r"[^\w\- ]", "", text.lower()).replace(" ", "-")
        if int(token.tag[1]) <= 4:
            last = slug
        anchors[slug] = last
    return anchors


def prepare(body, slug, outdir, page, warn):
    tokens = MD.parse(body)
    lines = body.split("\n")
    code, tables = set(), {}
    for token in tokens:
        if token.type in ("fence", "code_block") and token.map:
            code.update(range(*token.map))
        elif token.type == "table_open" and token.level == 0:
            tables[token.map[0]] = token.map[1]
    anchors = heading_anchors(tokens)

    def fix_anchor(match):
        target = match.group(1)
        if target not in anchors:
            warn(f"#{target} doesn't match any heading, left as is")
            return match.group(0)
        if anchors[target] is None:
            warn(f"#{target} is an h5/h6 with no heading above it to fall back on, left as is")
            return match.group(0)
        if anchors[target] != target:
            warn(f"#{target} is an h5/h6, which Substack doesn't anchor; pointing it at #{anchors[target]}")
        return f"]({PUBLICATION}/p/{slug}#§{anchors[target]})"

    out, n_tables, i = [], 0, 0
    while i < len(lines):
        if i in tables:
            n_tables += 1
            path = outdir / f"table-{n_tables:02}.png"
            out.append(table_to_image("\n".join(lines[i : tables[i]]), page, path, warn))
            i = tables[i]
            continue
        line = lines[i]
        if i not in code:
            line = IMAGE.sub(lambda m: convert_image(m, page, outdir, warn), line)
            line = re.sub(r"\]\(#([^)\s]+)\)", fix_anchor, line)
            line = line.replace("](/", f"]({SITE}/")
        out.append(line)
        i += 1
    return "\n".join(out), n_tables


def walk(tokens):
    for token in tokens:
        yield token
        yield from walk(token.children or [])


def check(markdown, warn):
    """Report anything the converter would otherwise lose without saying so."""
    for token in walk(MD.parse(markdown)):
        if token.type in ("html_block", "html_inline") and not token.content.lstrip().startswith("<!--"):
            warn(f"raw HTML gets dropped: {token.content.strip()[:80]}")
        elif token.type == "table_open":
            warn(f"table nested in a list or quote stays as literal text (line {token.map[0] + 1} of post.md)")
        elif token.type == "text":
            for broken in re.findall(r"\[[^\]]*\]\([^)]*\)", token.content):
                warn(f"broken link stays as literal text: {broken}")


def load_cookie():
    if not COOKIE_FILE.exists():
        print("Substack login needed. In a signed-in browser, open DevTools > Application > Cookies >")
        print(f"https://substack.com and copy the value of substack.sid. It gets saved to {COOKIE_FILE}.")
        value = getpass.getpass("substack.sid: ").strip()
        if not value:
            sys.exit("No cookie given.")
        COOKIE_FILE.parent.mkdir(parents=True, exist_ok=True)
        COOKIE_FILE.touch(mode=0o600)
        COOKIE_FILE.write_text(value)
    return "substack.sid=" + COOKIE_FILE.read_text().strip()


def main():
    parser = argparse.ArgumentParser(description="Create an unpublished Substack draft from a Jekyll post.")
    parser.add_argument("post", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="write _substack/<slug>/ and stop")
    args = parser.parse_args()

    post = args.post.resolve()
    os.chdir(ROOT)
    front, body = re.match(r"---\n(.*?)\n---\n(.*)", post.read_text(), re.S).groups()
    meta = yaml.safe_load(front)
    slug = re.sub(r"^\d{4}-\d{2}-\d{2}-", "", post.stem)
    outdir = Path("_substack") / slug
    shutil.rmtree(outdir, ignore_errors=True)
    outdir.mkdir(parents=True)

    warnings = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=find_chromium())
        page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=2)
        markdown, n_tables = prepare(body, slug, outdir, page, warnings.append)
        browser.close()
    check(markdown, warnings.append)
    (outdir / "post.md").write_text(markdown)

    make_parser = mdrender._make_parser
    mdrender._make_parser = lambda: with_typography(make_parser())
    counts = Counter(node["type"] for node in mdrender.markdown_to_doc(markdown))
    print(
        f"{slug}: {counts['captionedImage']} images ({n_tables} of them tables), "
        f"{counts['footnote']} footnotes, written to {outdir}/"
    )
    for warning in warnings:
        print(f"  warning: {warning}")
    if args.dry_run:
        return

    try:
        api = Api(cookies_string=load_cookie(), publication_url=PUBLICATION)
        draft = api.create_draft_from_markdown(
            title=meta["title"],
            subtitle=meta.get("description", ""),
            markdown=markdown,
            slug=slug,
            search_engine_description=meta.get("description"),
        )["draft"]
    except (SubstackAPIException, SubstackRequestException, ValueError) as error:
        sys.exit(f"Substack said no: {error}\nIf your login expired, delete {COOKIE_FILE} and run this again.")
    print(f"Draft created, not published: {PUBLICATION}/publish/post/{draft['id']}")


if __name__ == "__main__":
    main()
