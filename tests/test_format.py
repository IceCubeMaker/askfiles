"""Output formatting helpers (plain mode) and source classification."""

import unittest
from pathlib import Path

from askfiles.config import classify
from askfiles.format import bar, highlight, trim_to_terms


class BarTest(unittest.TestCase):
    def test_fills_and_is_clamped(self):
        self.assertEqual(bar(0.0, 4), "░░░░")
        self.assertEqual(bar(1.0, 4), "████")
        self.assertEqual(bar(0.5, 4), "██░░")
        self.assertEqual(bar(-2.0, 3), "░░░")
        self.assertEqual(bar(9.0, 3), "███")


class HighlightTest(unittest.TestCase):
    def test_plain_mode_wraps_with_asterisks(self):
        self.assertEqual(
            highlight("the Oslo office", ["oslo"], color=False), "the *Oslo* office"
        )

    def test_whole_words_only(self):
        out = highlight("oslofjord Oslo", ["oslo"], color=False)
        self.assertNotIn("*oslofjord*", out)
        self.assertIn("*Oslo*", out)

    def test_no_terms_is_identity(self):
        self.assertEqual(highlight("unchanged", [], color=False), "unchanged")


class TrimTest(unittest.TestCase):
    def test_short_text_is_untouched(self):
        self.assertEqual(trim_to_terms("short", ["short"]), "short")

    def test_long_text_is_cut_around_the_terms(self):
        text = "filler " * 100 + "needle here " + "filler " * 100
        out = trim_to_terms(text, ["needle"], max_chars=60)
        self.assertIn("needle", out)
        self.assertLessEqual(len(out), 120)


class ClassifyTest(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(classify(Path("a.txt")), "text")
        self.assertEqual(classify(Path("a.pdf")), "pdf")
        self.assertEqual(classify(Path("a.docx")), "document")
        self.assertEqual(classify(Path("a.JPG")), "image")
        self.assertEqual(classify(Path("a.mp4")), "video")
        self.assertEqual(classify(Path("a.mp3")), "audio")
        self.assertEqual(classify(Path("a.bin")), "binary")


if __name__ == "__main__":
    unittest.main()
