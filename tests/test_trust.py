"""Source trust tiers: domain -> score -> label."""

import unittest

from askfiles.trust import NEUTRAL, domain_trust, host_of, trust_label


class HostTest(unittest.TestCase):
    def test_strips_scheme_port_userinfo(self):
        self.assertEqual(host_of("https://user@example.org:8080/x"), "example.org")
        self.assertEqual(host_of("http://Example.COM/a"), "example.com")


class TierTest(unittest.TestCase):
    def test_primary_and_reference_sources(self):
        self.assertEqual(domain_trust("https://en.wikipedia.org/wiki/X"), 1.0)
        self.assertEqual(domain_trust("https://arxiv.org/abs/1"), 1.0)

    def test_established_news(self):
        self.assertEqual(domain_trust("https://www.bbc.co.uk/news"), 0.85)
        self.assertEqual(domain_trust("https://reuters.com/x"), 0.85)

    def test_user_generated_and_deprecated(self):
        self.assertEqual(domain_trust("https://reddit.com/r/x"), 0.25)
        self.assertEqual(domain_trust("https://dailymail.co.uk/x"), 0.05)

    def test_structured_answers_rank_above_generic_ugc(self):
        self.assertGreater(
            domain_trust("https://stackoverflow.com/q/1"),
            domain_trust("https://reddit.com/x"),
        )

    def test_unknown_domain_is_neutral_not_punished(self):
        self.assertEqual(domain_trust("https://someblog.example/x"), NEUTRAL)

    def test_suffix_match_on_subdomains_but_not_substrings(self):
        self.assertEqual(domain_trust("https://de.wikipedia.org"), 1.0)
        # no substring match on "wikipedia.org": it only gets the .org rule
        self.assertEqual(domain_trust("https://notwikipedia.org"), 0.6)

    def test_tld_rules(self):
        self.assertGreater(domain_trust("https://agency.gov/report"), 0.8)
        self.assertGreater(domain_trust("https://mit.edu/x"), 0.75)


class LabelTest(unittest.TestCase):
    def test_labels_follow_the_score(self):
        self.assertEqual(trust_label(0.95), "authoritative")
        self.assertEqual(trust_label(0.80), "established")
        self.assertEqual(trust_label(0.50), "general")
        self.assertEqual(trust_label(0.30), "user-generated")
        self.assertEqual(trust_label(0.10), "low")


if __name__ == "__main__":
    unittest.main()
