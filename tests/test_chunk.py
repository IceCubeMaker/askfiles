"""Sentence splitting and passage building: the index's unit of retrieval."""

import unittest

from askfiles.chunk import build_passages, split_sentences
from askfiles.config import Config


class SplitSentencesTest(unittest.TestCase):
    def test_splits_on_terminators(self):
        sents = [s for _a, _b, s in split_sentences("One. Two! Three?")]
        self.assertEqual(sents, ["One.", "Two!", "Three?"])

    def test_keeps_abbreviations_together(self):
        sents = [s for _a, _b, s in split_sentences("See Dr. Smith today. Then leave.")]
        self.assertEqual(sents, ["See Dr. Smith today.", "Then leave."])

    def test_does_not_split_before_a_lowercase_word(self):
        sents = [s for _a, _b, s in split_sentences("Version 3.5 is out.")]
        self.assertEqual(sents, ["Version 3.5 is out."])

    def test_spans_point_into_the_text(self):
        text = "  Alpha. Beta.  "
        for start, end, sent in split_sentences(text):
            self.assertEqual(text[start:end], sent)

    def test_trailing_text_without_a_terminator_is_kept(self):
        sents = [s for _a, _b, s in split_sentences("Done. And then")]
        self.assertEqual(sents, ["Done.", "And then"])


class BuildPassagesTest(unittest.TestCase):
    def test_prose_becomes_passages_with_offsets(self):
        cfg = Config()
        text = "The capital of Norway is Oslo. It has about 700 000 people. Bergen is smaller."
        passages = build_passages(text, "notes.txt", cfg, ".txt")
        self.assertGreater(len(passages), 0)
        for p in passages:
            self.assertIn("text", p)
            self.assertTrue(p["text"])
            self.assertGreaterEqual(p["end"], p["start"])

    def test_code_is_breadcrumbed_not_sentenced(self):
        cfg = Config()
        text = "[kde]\nborder = rounded\ndecoration = yes\n"
        passages = build_passages(text, "kwinrc.ini", cfg, ".ini")
        joined = " ".join(p["text"] for p in passages)
        self.assertIn("kde", joined)


if __name__ == "__main__":
    unittest.main()
