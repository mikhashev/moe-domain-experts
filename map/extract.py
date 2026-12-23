"""Fetch one fixed revision of an English Wikipedia article and keep its main prose (map/PREREG.md, "Text and windows").

    python extract.py REVISION_ID OUT.json        writes {page_id, revision_id, title, url, text, removed: {...}, cleaner_version}

Prose only: the text of the paragraphs that are direct children of the article body, in order, up to the first end-matter
section, so quotes and boxes are left out too. Left out: infoboxes, tables, lists, navigation, figures and captions,
reference marks, hidden and "noprint" parts, styles, and mathematical markup (rendered formulas, and the inline formulas of
the {{math}} and {{mvar}} templates, class "texhtml"). A removed formula leaves one space; runs of spaces, empty brackets and
runs of commas left behind are collapsed. A line break counts as a space. The counts of what was removed are kept.

Superscripts that are not reference marks (extract-4): a power after a digit, letter or closing bracket is written with a
caret ("10^8", "m^2", "kg^-1"); a charge ("Na+", "Ca2+"), an ordinal ("2nd") and a superscript at the start of a word (the
mass number in "14C") are joined to the text as they are; anything else is kept as text. Standard library only.
"""
import gzip
import html
import html.parser
import http.client
import json
import re
import socket
import sys
import time
import urllib.parse

CLEANER_VERSION = "extract-4"
API = "https://en.wikipedia.org/w/api.php"
AGENT = "expert-map-research/0.1 (https://github.com/mikhashev/moe-domain-experts)"
END_SECTIONS = {"see_also", "references", "notes", "footnotes", "citations", "sources", "bibliography",
                "further_reading", "external_links", "notes_and_references", "works_cited", "general_and_cited_sources"}
SKIP_TAGS = {"table", "style", "script", "figure", "figcaption", "ul", "ol", "dl", "math", "noscript"}
SKIP_CLASSES = {"infobox", "navbox", "reference", "reflist", "mwe-math-element", "noprint", "hatnote", "thumb",
                "mw-editsection", "metadata", "sidebar", "shortdescription", "mw-empty-elt", "gallery"}
SKIP_SUP_CLASSES = {"noexcerpt", "ext-phonos-attribution"}   # a superscript of audio or pronunciation attribution
CHARGE = re.compile(r"\d*[+\-\u2212]")
ORDINAL = {"st", "nd", "rd", "th"}


def section_id(raw):
    """a heading id as END_SECTIONS spells it: lower case, without the "_2" MediaWiki adds to a repeated heading"""
    return re.sub(r"_\d+$", "", (raw or "").lower())


def hidden(style):
    s = re.sub(r"\s+", "", (style or "").lower())
    return "display:none" in s or "visibility:hidden" in s


def superscript(t, before):
    """how a superscript that is not a reference mark is written, given the text before it"""
    t = re.sub(r"\s+", " ", t).strip()
    prev = before.rstrip()[-1:]
    if not t or t.startswith(":") or CHARGE.fullmatch(t):
        return t
    if prev.isdigit() and t.lower() in ORDINAL:
        return t
    if prev and (prev.isalnum() or prev in ")]|") and not before[-1:].isspace() and (
            any(ch.isdigit() for ch in t) or len(t.lstrip("+-−")) == 1 or t[0] in "+-−(" ):
        return "^" + t
    return t
VOID = {"br", "img", "hr", "meta", "link", "input", "wbr", "source", "track", "area", "base", "col", "embed", "param"}


class Prose(html.parser.HTMLParser):
    """keeps the text of <p> elements that are direct children of the parser-output div, outside skipped subtrees"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack, self.classes, self.skip_depth, self.in_p, self.paras, self.cur, self.ended = [], [], 0, False, [], [], False
        self.removed = {"formulas": 0, "formula_chars": 0, "references": 0, "skipped_elements": 0}
        self.kept = {"superscript_powers": 0, "superscripts_joined": 0}
        self.math_chars, self.in_math = 0, False
        self.sup, self.h2_depth = None, 0         # the text of the superscript being read; depth inside a level-2 heading

    def handle_starttag(self, tag, attrs):
        if self.ended:
            return
        if tag in VOID:
            if tag == "br" and self.in_p and not self.skip_depth:
                (self.sup if self.sup is not None else self.cur).append(" ")
            return
        a = dict(attrs)
        cls = set((a.get("class") or "").split())
        if (tag in ("h2", "div") and (tag == "h2" or "mw-heading2" in cls)) or (self.h2_depth and tag == "span"):
            if section_id(a.get("id")) in END_SECTIONS:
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
            (self.sup if self.sup is not None else self.cur).append(" ")
            return
        if tag in SKIP_TAGS or cls & SKIP_CLASSES or (tag == "sup" and cls & SKIP_SUP_CLASSES) or hidden(a.get("style")):
            self.removed["references" if "reference" in cls else "skipped_elements"] += 1
            self.skip_depth = 1
            return
        if tag == "h2" or "mw-heading2" in cls:
            self.h2_depth = len(self.stack)
        if tag == "sup" and self.in_p and self.sup is None:
            self.sup, self.sup_depth = [], len(self.stack)
        if tag == "p" and parent == "div" and "mw-parser-output" in self.classes[-2]:   # top-level paragraphs only
            self.in_p, self.cur = True, []

    def handle_endtag(self, tag):
        if self.ended or tag in VOID or not self.stack:
            return
        # pop to the matching tag (HTML from the API is well formed; this only guards stray end tags)
        if tag not in self.stack:
            return
        while self.stack:
            depth = len(self.stack)
            t = self.stack.pop()
            self.classes.pop()
            if self.h2_depth and depth == self.h2_depth:
                self.h2_depth = 0
            if self.sup is not None and not self.skip_depth and depth == self.sup_depth:
                text = "".join(self.sup)
                self.sup = None
                w = superscript(text, "".join(self.cur))
                if w.startswith(":"):                      # a page number after a reference mark, {{rp}}: ":58"
                    self.removed["references"] += 1
                elif w:
                    self.kept["superscript_powers" if w.startswith("^") else "superscripts_joined"] += 1
                    self.cur.append(w)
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
            (self.sup if self.sup is not None else self.cur).append(data)


def clean(s):
    s = re.sub(r"\(\s*[,;]?\s*\)|\[\s*[,;]?\s*\]|\{\s*[,;]?\s*\}", " ", s)   # brackets left empty by a removed formula
    s = re.sub(r"\s+", " ", s)                    # every run of Unicode white space, newlines inside a paragraph too
    s = re.sub(r",(\s*,)+", ",", s)               # commas left in a row where formulas were removed
    s = re.sub(r" ([,.;:])", r"\1", s)
    return s.strip()


RETRY_ERRORS = {"maxlag", "ratelimited", "readonly", "internal_api_error_DBQueryError"}
_conns = {}


class _IPv4(http.client.HTTPSConnection):
    """connects over IPv4 only: on a machine whose IPv6 route is dead every new socket would first wait out a 21 s timeout"""

    def connect(self):
        addr = socket.getaddrinfo(self.host, self.port, socket.AF_INET, socket.SOCK_STREAM)[0][4]
        self.sock = self._context.wrap_socket(socket.create_connection(addr, self.timeout), server_hostname=self.host)


def get(params, api=API):
    """one API request over a kept-open connection, gzip, retried after 2, 5 and 15 seconds on a network error, a server
    error, 429, or an API error that says to retry; any other API error is returned as it came"""
    u = urllib.parse.urlsplit(api)
    path = f"{u.path}?{urllib.parse.urlencode({**params, 'format': 'json', 'formatversion': '2'})}"
    headers = {"User-Agent": AGENT, "Accept-Encoding": "gzip"}
    for wait in (2, 5, 15, None):
        try:
            c = _conns.get(u.netloc) or _conns.setdefault(u.netloc, _IPv4(u.netloc, timeout=60))
            c.request("GET", path, headers=headers)
            r = c.getresponse()
            body = r.read()
            if r.status != 200:
                if r.status < 500 and r.status != 429:
                    raise SystemExit(f"{api}: HTTP {r.status}")
                raise ConnectionError(f"HTTP {r.status}")
            if (r.getheader("Content-Encoding") or "").lower() == "gzip":
                body = gzip.decompress(body)
            d = json.loads(body)
            if d.get("error", {}).get("code") in RETRY_ERRORS:
                raise ConnectionError(f"API error {d['error']['code']}")
            return d
        except (OSError, http.client.HTTPException, ValueError) as e:   # ValueError: a cut gzip or JSON answer
            _conns.pop(u.netloc, None)
            c.close()
            if wait is None:
                raise
            print(f"retry in {wait} s after {e!r}", file=sys.stderr, flush=True)
            time.sleep(wait)


def fetch_parse(revision_id):
    """the API's parse of one revision: {pageid, revid, title, displaytitle, text (HTML)}; kept as fetched"""
    d = get({"action": "parse", "oldid": revision_id, "prop": "text|revid|displaytitle", "disablelimitreport": 1, "disableeditsection": 1})
    if "error" in d:
        raise SystemExit(f"revision {revision_id}: {d['error'].get('info')}")
    return d["parse"]


def fetch(revision_id):
    return extract(fetch_parse(revision_id))


def extract(p):
    """the clean prose of a parse as fetch_parse returns it"""
    parser = Prose()
    parser.feed(p["text"])
    title = html.unescape(re.sub(r"<[^>]+>", "", p["displaytitle"]))   # since 2026-12-23: query q1 kept entities such as &#039;
    return {"page_id": p["pageid"], "revision_id": p["revid"], "title": title,
            "url": f"https://en.wikipedia.org/w/index.php?oldid={p['revid']}",
            "history": f"https://en.wikipedia.org/w/index.php?curid={p['pageid']}&action=history",
            "licence": "CC BY-SA 4.0", "cleaner_version": CLEANER_VERSION,
            "removed": parser.removed, "kept": parser.kept, "text": "\n\n".join(parser.paras)}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    out = fetch(int(sys.argv[1]))
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"{out['title']} (revision {out['revision_id']}): {len(out['text'])} characters, removed {out['removed']}")
