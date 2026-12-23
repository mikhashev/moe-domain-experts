# Candidate query of the English core v1 (map/PREREG.md, "Choosing the articles"; run 2026-12-23)

Written before the query is run. Run by `candidates.py`; it reads no routing and runs no model.

## Source and date

English Wikipedia and Wikidata through their public APIs, on the day the query is run; that date and each article's revision id at that moment are recorded. The revision is the article's latest revision on that day and is fixed from then on.

## Categories per domain

Articles (namespace 0) that are direct members of the listed categories, or of their direct subcategories (one level down). Nothing deeper.

| Domain | Categories |
|---|---|
| `physics` | Optics; Electromagnetism; Thermodynamics; Condensed matter physics |
| `astronomy` | Observational astronomy; Celestial mechanics; Solar System; Stellar astronomy |
| `molecular_biology` | Molecular biology; Cell biology; Genetics |
| `clinical_medicine` | Medical diagnosis; Medical treatments; Diseases and disorders |

"Solar System" stands where the first draft had "Planetary science": planetary science shares its subject with geology and atmospheric science, which would bring in border articles at the root rather than at the edges. Decided before the query ran.

Subcategories are not entered when their name is about people, publications or bodies rather than the subject: a name containing "people", "fellows", "biographies", "journals", "organizations"/"organisations", "society"/"societies", "awards", "stubs", "catalogues", "catalogs", "institutions", "companies", "professorships", "databases", "literature", "works", "education", "images", "by country", "by continent" or "in culture"/"in popular culture", starting with "List of", "Lists of" or "Wikipedia", or with a word ending in "-ists", "-ians", "astronomers", "scientists" or "researchers" (so "Thermodynamicists by nationality" is caught too). On the 334 subcategory names of the 14 categories on 2026-12-23 this skips 47, all about people, publications, bodies, lists, images or maintenance. The subcategories skipped this way are listed in `pools.json`. Names such as "History of …", "Observatories" or "Telescopes" are entered: PREREG leaves out instrument catalogues, not instruments, and the labelling decides those articles. Drug and pharmacology subcategories of "Medical treatments" are entered too: a drug is a treatment, which is the domain; whether an article is about its clinical use is again for the labelling.

An article found under the categories of two domains is a candidate of neither (border by construction).

## Filters, in this order, applied to every article of a domain in ascending `page_id`

1. Not found under two domains.
2. Not one of the calibration articles (Hanseatic League, Magna Carta, Ottoman Empire, Silk Road).
3. The page exists and has a latest revision; not a redirect, not a disambiguation page, not a list, index, outline, timeline or glossary (title starts with "List of", "Lists of", "Index of", "Outline of", "Timeline of", "Glossary of").
4. Not about a person: its Wikidata item is not an instance of human (P31 = Q5), and it is not in the categories "Living people", "NNNN births" or "NNNN deaths" (the fallback for an article without a Wikidata item).
5. Clean text by `extract.py` (cleaner `extract-3`) of at least 2,048 tokens with the pack tokenizer, no special tokens added.

The first **80** articles of each domain that pass all five are its candidates. The query stops a domain at 80; if a domain has fewer than 80, that is recorded.

Ascending `page_id` is a fixed order that nobody chose by looking at the articles, but it is not random: low page ids are the oldest articles, which lean toward the basic topics of a field.

## Output

Written as the query goes, so a broken run keeps what it has:

- `pools.json`: every article found per domain with the category it was found through, the skipped subcategories and the border articles; a later continuation of the query uses this pool, not a new one.
- `decisions.jsonl`: every article looked at, in order, with the filter that dropped it or "candidate".
- `candidates.jsonl`, one line per candidate: domain, page_id, revision_id, Wikidata id, title, URL of the revision, URL of its history, the category through which it was found, N tokens, removed formula count and characters, checksum of the clean text.
- `query.json` at the end: start and end time, counts per domain (pool, looked at, candidates), checksum of `candidates.jsonl`.

The clean texts stay in the working folder until the dataset upload. This file then gets the run date, the counts per domain and the checksum of `candidates.jsonl`.

## What the reviewers then get

Per domain, the 80 titles with links to the fixed revisions and the inclusion table of PREREG.md. Each reviewer labels every candidate in, out or border with one line of reason, without seeing the other's labels or any routing. The maintainer decides disagreements.

## Run, 2026-12-23

Query `q1`, from commit `3c43975`, 01:33:48 to 01:53:27 UTC, exit 0, no retries. Cleaner `extract-3`. `candidates.jsonl` sha256 `4243cbe21425139e2f7c715aa8bd7d8b1a8b19a19eef06daf23e2fd6015a43a6`. Border by construction (found under two domains): 536 articles of the pools.

| Domain | Pool | Looked at | Border | Person | List-like | Short (< 2,048 tokens) | Candidates | Subcategories skipped |
|---|---|---|---|---|---|---|---|---|
| `physics` | 4,678 | 116 | 9 | 3 | 0 | 24 | 80 | 15 |
| `astronomy` | 2,235 | 105 | 12 | 0 | 0 | 13 | 80 | 5 |
| `molecular_biology` | 4,770 | 116 | 4 | 1 | 0 | 31 | 80 | 22 |
| `clinical_medicine` | 3,405 | 115 | 7 | 1 | 2 | 25 | 80 | 6 |

Every Wikidata check found an item: no candidate lacks a QID. The `title` field of this run keeps HTML entities as the API gave them in the display title (`Maxwell&#039;s equations`); the sheet shows them decoded, and `extract.py` decodes them from 2026-12-23 on. The text, its checksum and the revision are not affected.
