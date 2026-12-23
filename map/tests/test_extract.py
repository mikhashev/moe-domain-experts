"""The cleaner on small HTML cases: the parser observations of the outside review (Golova, 2026-12-23) and the superscript
rule of extract-4. python -m unittest discover map/tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import extract


def prose(body):
    p = extract.Prose()
    p.feed(f'<div class="mw-parser-output">{body}</div>')
    return "\n\n".join(p.paras), p


class Superscripts(unittest.TestCase):
    def check(self, html, want):
        self.assertEqual(prose(f"<p>{html}</p>")[0], want)

    def test_power_of_ten(self):
        self.check("about 1.496×10<sup>8</sup> km", "about 1.496×10^8 km")
        self.check("an estimated 10<sup>22</sup> to 10<sup>24</sup> stars", "an estimated 10^22 to 10^24 stars")

    def test_unit_powers(self):
        self.check("in N/m<sup>2</sup> or J⋅kg<sup>−1</sup>⋅K<sup>−1</sup>", "in N/m^2 or J⋅kg^−1⋅K^−1")

    def test_signed_and_bracketed_exponents(self):
        self.check("e<sup>−α/T</sup> and χ<sup>(n)</sup> and |t|<sup>2</sup>", "e^−α/T and χ^(n) and |t|^2")

    def test_charges(self):
        self.check("Na<sup>+</sup> and Ca<sup>2+</sup> and O<sup>−</sup>", "Na+ and Ca2+ and O−")

    def test_ordinal(self):
        self.check("the 2<sup>nd</sup> and 21<sup>st</sup> century", "the 2nd and 21st century")

    def test_isotope(self):
        self.check("<sup>14</sup>C is measured; so is <sup>235</sup>U.", "14C is measured; so is 235U.")

    def test_long_letters_kept_as_text(self):
        self.check("Brand<sup>TM</sup> name", "BrandTM name")

    def test_reference_and_placeholder_still_removed(self):
        text, p = prose('<p>Fact.<sup class="reference"><a>[1]</a></sup> Claim.<sup class="noprint Inline-Template">'
                        '[<i>citation needed</i>]</sup> End.</p>')
        self.assertEqual(text, "Fact. Claim. End.")
        self.assertNotIn("citation needed", text)
        self.assertEqual(p.removed["references"], 1)

    def test_page_number_after_reference(self):
        text, p = prose('<p>young (30–40-year-old<sup class="reference"><a>[4]</a></sup><sup>:58</sup>), healthy</p>')
        self.assertEqual(text, "young (30–40-year-old), healthy")
        self.assertEqual(p.removed["references"], 2)

    def test_pronunciation_kept_attribution_removed(self):
        self.check('A <b>neutrino</b> (<span class="IPA nopopups noexcerpt">/njuːˈtriːnoʊ/</span>'
                   '<sup class="noexcerpt ext-phonos-attribution">ⓘ</sup>) is', "A neutrino (/njuːˈtriːnoʊ/) is")

    def test_formula_inside_superscript(self):
        self.check('e<sup><span class="texhtml">x</span></sup> grows', "e grows")

    def test_counts(self):
        _, p = prose("<p>10<sup>6</sup> Na<sup>+</sup></p>")
        self.assertEqual(p.kept, {"superscript_powers": 1, "superscripts_joined": 1})


class ReviewCases(unittest.TestCase):
    def test_end_section_on_heading(self):
        self.assertEqual(prose('<p>Main text.</p><div class="mw-heading mw-heading2"><h2 id="References">References</h2></div>'
                               '<p>SHOULD_NOT_REMAIN</p>')[0], "Main text.")

    def test_end_section_on_span_inside_heading(self):
        self.assertEqual(prose('<p>Main text.</p><h2><span id="References">References</span></h2><p>SHOULD_NOT_REMAIN</p>')[0],
                         "Main text.")

    def test_repeated_end_section_id(self):
        self.assertEqual(prose('<p>Main text.</p><div class="mw-heading mw-heading2"><h2 id="Notes_2">Notes</h2></div>'
                               '<p>SHOULD_NOT_REMAIN</p>')[0], "Main text.")

    def test_br_is_a_space(self):
        self.assertEqual(prose("<p>alpha<br>beta</p>")[0], "alpha beta")

    def test_empty_brackets(self):
        self.assertEqual(prose('<p>Quantity [<span class="texhtml">x</span>] and {<span class="texhtml">y</span>} here.</p>')[0],
                         "Quantity and here.")

    def test_commas_left_by_formulas(self):
        self.assertEqual(prose('<p>the fields <span class="texhtml">E</span>, <span class="texhtml">B</span>, and '
                               '<span class="texhtml">H</span> differ</p>')[0], "the fields, and differ")

    def test_hidden_any_case(self):
        self.assertEqual(prose('<p>Shown <span style="DISPLAY: none">HIDDEN</span> and <span style="visibility:hidden">X</span>'
                               ' end.</p>')[0], "Shown and end.")

    def test_only_direct_paragraphs(self):
        self.assertEqual(prose("<section><p>Nested prose.</p></section><blockquote><p>Quote.</p></blockquote><p>Direct.</p>")[0],
                         "Direct.")


if __name__ == "__main__":
    unittest.main()
