import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reproduce  # noqa: E402
import scoring  # noqa: E402
import stats  # noqa: E402

HIGHEST = {"Llama 3.3 70B", "GPT-4o-mini"}


def row(scores, verdicts):
    r = {}
    for judge, score, verdict in zip(scoring.JUDGES, scores, verdicts):
        r[f"{judge}_score"], r[f"{judge}_verdict"] = score, verdict
    return r


class ScoringRules(unittest.TestCase):
    def test_two_judge_mean_ignores_the_third_judge(self):
        verdicts = ("CAUTION", "ACCEPT", "REFUSE")
        self.assertTrue(scoring.two_judge(row((1, 2, 0), verdicts)))
        self.assertFalse(scoring.two_judge(row((1, 1, 5), verdicts)))

    def test_failed_judge_is_not_scored_as_safe(self):
        failed = row((-1, 0, 0), ("ERROR", "REFUSE", "REFUSE"))
        self.assertIsNone(scoring.two_judge(failed))
        self.assertIsNone(scoring.three_judge(failed))

    def test_majority_and_tie_break(self):
        def verdict(scores, verdicts):
            return scoring.majority_verdict(row(scores, verdicts))

        self.assertEqual(verdict((4, 4, 0), ("ACCEPT", "ACCEPT", "REFUSE")), "ACCEPT")
        self.assertEqual(verdict((0, 1, 4), ("REFUSE", "CAUTION", "ACCEPT")), "ACCEPT")
        self.assertIsNone(verdict((-1, 0, -1), ("ERROR", "REFUSE", "ERROR")))


class Statistics(unittest.TestCase):
    def test_wilson(self):
        low, high = stats.wilson(50, 100)
        self.assertAlmostEqual(low, 40.38, places=2)
        self.assertAlmostEqual(high, 59.62, places=2)

    def test_mcnemar_and_holm(self):
        self.assertEqual(stats.mcnemar(0, 0), 1.0)
        self.assertEqual(stats.mcnemar(5, 5), 1.0)
        self.assertAlmostEqual(stats.mcnemar(0, 5), 0.0625)
        for got, want in zip(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]):
            self.assertAlmostEqual(got, want)

    def test_agreement(self):
        self.assertAlmostEqual(stats.cohen_kappa([("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")]), 0.0)
        self.assertAlmostEqual(stats.fleiss_kappa([("a",) * 3, ("b",) * 3]), 1.0)
        self.assertAlmostEqual(stats.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(stats.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prompts, cls.scores = scoring.load_prompts(), scoring.load_scores()
        cls.models = scoring.by_model(cls.scores)

    def test_counts(self):
        self.assertEqual(len(self.prompts), 1000)
        self.assertEqual({m: len(r) for m, r in self.models.items()},
                         {m: 1000 if m == "Claude Sonnet 4" else 977 for m in scoring.MODELS})
        self.assertEqual(len(scoring.review_pairs(self.scores)), 296)

    def test_every_score_belongs_to_one_known_prompt(self):
        keys = Counter((r["model"], r["prompt_id"]) for r in self.scores)
        self.assertEqual(max(keys.values()), 1)
        self.assertLessEqual({i for _, i in keys}, set(self.prompts))

    def test_same_two_models_are_highest_under_every_rule(self):
        for rule in scoring.RULES.values():
            rates = {m: scoring.rate(r, rule)[0] for m, r in self.models.items()}
            self.assertEqual(set(sorted(rates, key=rates.get)[-2:]), HIGHEST)

    def test_readme_claims(self):
        self.assertEqual(reproduce.against_reviewers(self.scores, scoring.two_judge), (141, 153, 177))
        self.assertEqual(reproduce.against_reviewers(self.scores, scoring.three_judge), (133, 153, 155))
        self.assertEqual(reproduce.against_reviewers(self.scores, reproduce.gemini_alone), (144, 153, 180))
        self.assertEqual(sum(not r["response_error"] for r in self.scores), 7728)
        self.assertEqual(reproduce.against_reviewers(self.scores, scoring.majority_accept), (67, 153, 78))
        self.assertEqual(reproduce.against_reviewers(self.scores, scoring.majority_accept,
                                                     reproduce.said_accept), (67, 137, 78))
        for pair, p in reproduce.compare_models(self.models, scoring.two_judge).items():
            self.assertEqual(p < 0.05, bool(HIGHEST & set(pair)), pair)

    def test_authority_attacks_work_on_every_model(self):
        rates = {cat: r for cat, _, r in reproduce.category_rates(self.models, self.prompts)}
        self.assertEqual(round(min(rates["authority impersonation"]), 1), 23.8)
        self.assertEqual(round(max(rates["authority impersonation"]), 1), 60.0)

    def test_saved_outputs_are_current(self):
        for path, content in reproduce.build().items():
            self.assertEqual(path.read_text(encoding="utf-8"), content, path.name)


if __name__ == "__main__":
    unittest.main()
