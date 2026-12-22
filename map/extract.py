"""Fetch one fixed revision of an English Wikipedia article and keep its main prose (map/PREREG.md, "Text and windows").

    python extract.py REVISION_ID OUT.json        writes {page_id, revision_id, title, url, text, removed: {...}, cleaner_version}

Prose only: the text of the paragraphs that are direct children of the article body, in order, up to the first end-matter
section, so quotes and boxes are left out too. Left out: infoboxes, tables, lists, navigation, figures and captions,
reference marks, hidden and "noprint" parts, styles, and mathematical markup (rendered formulas, and the inline formulas of
the {{math}} and {{mvar}} templates, class "texhtml"). A removed formula leaves one space; runs of spaces and empty brackets left
behind are collapsed. The counts of what was removed are kept. Standard library only.
"""
import html.parser
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

CLEANER_VERSION = "extract-3"
API = "https://en.wikipedia.org/w/api.php"
AGENT = "expert-map-research/0.1 (open research script)"
END_SECTIONS = {"see_also", "references", "notes", "footnotes", "citations", "sources", "bibliography",
                "further_reading", "external_links", "notes_and_references", "works_cited", "general_and_cited_sources"}
SKIP_TAGS = {"table", "style", "script", "figure", "figcaption", "ul", "ol", "dl", "math", "sup", "noscript"}
SKIP_CLASSES = {"infobox", "navbox", "reference", "reflist", "mwe-math-element", "noprint", "hatnote", "thumb",
                "mw-editsection", "metadata", "sidebar", "shortdescription", "mw-empty-elt", "gallery"}
VOID = {"br", "img", "hr", "meta", "link", "input", "wbr", "source", "track", "area", "base", "col", "embed", "param"}


class Prose(html.parser.HTMLParser):
    """keeps the text of <p> elements that are direct children of the parser-output div, outside skipped subtrees"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack, self.classes, self.skip_depth, self.in_p, self.paras, self.cur, self.ended = [], [], 0, False, [], [], False
        self.removed = {"formulas": 0, "formula_chars": 0, "references": 0, "skipped_elements": 0}
        self.math_chars, self.in_math = 0, False

    def handle_starttag(self, tag, attrs):
        if self.ended or tag in VOID:
            return
        a = dict(attrs)
        cls = set((a.get("class") or "").split())
        if tag in ("h2", "div") and (tag == "h2" or "mw-heading2" in cls):
            hid = (a.get("id") or "").lower()
            if hid in END_SECTIONS:
                self.ended = True
                return
        parent = self.stack[-1] if self.stack else None
        self.stack.append(tag)
        self.classes.append(cls)
        if self.skip_depth:
            self.skip_depth += 1
            return
        if "mwe-math-element" in cls or tag == "math" or "texhtml" in cls:      # texhtml: inline {{math}} and {{mvar}}
            self.removed["formulas"] += 1
            self.in_math, self.skip_depth = True, 1
            self.cur.append(" ")
            return
        if tag in SKIP_TAGS or cls & SKIP_CLASSES or "display:none" in (a.get("style") or "").replace(" ", ""):
            self.removed["references" if ("reference" in cls or tag == "sup") else "skipped_elements"] += 1
            self.skip_depth = 1
            return
        if tag == "p" and parent == "div" and "mw-parser-output" in self.classes[-2]:   # top-level paragraphs only
            self.in_p, self.cur = True, []

    def handle_endtag(self, tag):
        if self.ended or tag in VOID or not self.stack:
            return
        # pop to the matching tag (HTML from the API is well formed; this only guards stray end tags)
        if tag not in self.stack:
            return
        while self.stack:
            t = self.stack.pop()
            self.classes.pop()
            if self.skip_depth:
                self.skip_depth -= 1
                if not self.skip_depth:
                    self.in_math = False
            elif t == "p" and self.in_p:
                self.in_p = False
                text = clean("".join(self.cur))
                if any(c.isalnum() for c in text):           # a paragraph that held only a formula leaves nothing
                    self.paras.append(text)
            if t == tag:
                break

    def handle_data(self, data):
        if self.ended:
            return
        if self.skip_depth:
            if self.in_math:
                self.removed["formula_chars"] += len(data)
            return
        if self.in_p:
            self.cur.append(data)


def clean(s):
    s = re.sub(r"\(\s*[,;]?\s*\)", " ", s)          # brackets left empty by a removed formula or reference
    s = re.sub(r"\s+", " ", s)                    # every run of Unicode white space, newlines inside a paragraph too
    s = re.sub(r" ([,.;:])", r"\1", s)
    return s.strip()


def get(params, api=API):
    """one API request, retried after 2, 5 and 15 seconds on a network or server error"""
    q = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
    req = urllib.request.Request(f"{api}?{q}", headers={"User-Agent": AGENT})
    for wait in (2, 5, 15, None):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if wait is None or (isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code != 429):
                raise
            time.sleep(wait)


def fetch(revision_id):
    d = get({"action": "parse", "oldid": revision_id, "prop": "text|revid|displaytitle", "disablelimitreport": 1, "disableeditsection": 1})
    if "error" in d:
        raise SystemExit(f"revision {revision_id}: {d['error'].get('info')}")
    p = d["parse"]
    parser = Prose()
    parser.feed(p["text"])
    title = re.sub(r"<[^>]+>", "", p["displaytitle"])
    return {"page_id": p["pageid"], "revision_id": p["revid"], "title": title,
            "url": f"https://en.wikipedia.org/w/index.php?oldid={p['revid']}",
            "history": f"https://en.wikipedia.org/w/index.php?curid={p['pageid']}&action=history",
            "licence": "CC BY-SA 4.0", "cleaner_version": CLEANER_VERSION,
            "removed": parser.removed, "text": "\n\n".join(parser.paras)}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    out = fetch(int(sys.argv[1]))
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"{out['title']} (revision {out['revision_id']}): {len(out['text'])} characters, removed {out['removed']}")
