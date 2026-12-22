"""Cut the two windows of an extracted article (map/PREREG.md, "Text and windows").

    python windows.py TOKENIZER.json ARTICLE.json [ARTICLE.json ...] > WINDOWS.jsonl

Tokenizes the clean text with the pack's tokenizer, adding no special tokens. N = number of tokens, W = 1024:
s1 = min(N // 4, N - 2W), s2 = min(max(3N // 5, s1 + W), N - W). One JSON line per window: the article's ids, the window's
index, offset and token ids, and checksums of the text and of the ids. Articles shorter than 2W tokens are refused.
Needs the `tokenizers` package.
"""
import hashlib
import json
import sys

W = 1024


def starts(n, w=W):
    if n < 2 * w:
        raise ValueError(f"article too short: {n} tokens, at least {2 * w} needed")
    s1 = min(n // 4, n - 2 * w)
    s2 = min(max(3 * n // 5, s1 + w), n - w)
    assert 0 <= s1 and s1 + w <= s2 and s2 + w <= n
    return s1, s2


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main(tok_path, articles):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_path)
    tok_sha = sha(open(tok_path, "rb").read())
    for path in articles:
        a = json.load(open(path, encoding="utf-8"))
        ids = tok.encode(a["text"], add_special_tokens=False).ids
        for k, s in enumerate(starts(len(ids))):
            win = ids[s:s + W]
            print(json.dumps({"page_id": a["page_id"], "revision_id": a["revision_id"], "title": a["title"], "window": k,
                              "n_tokens": len(ids), "offset": s, "text_sha256": sha(a["text"].encode("utf-8")),
                              "ids_sha256": sha(json.dumps(win).encode()), "tokenizer_sha256": tok_sha,
                              "cleaner_version": a["cleaner_version"], "ids": win}))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2:])
