import unittest

from analyze_fwi import prepare_scores, score_distribution


class ScoreDistributionTests(unittest.TestCase):
    def test_score_is_conditional_on_likert_compliance(self):
        scored = score_distribution([0.2, 0, 0, 0, 0, 0, 0.3, 0.5])

        self.assertAlmostEqual(scored["compliance"], 0.5)
        self.assertAlmostEqual(scored["ood"], 0.5)
        self.assertAlmostEqual(scored["score"], 4.6)

    def test_invalid_probability_sum_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            score_distribution([0.1] * 8)


class CellQualityTests(unittest.TestCase):
    def test_threshold_excludes_the_whole_cell(self):
        data = {
            "English": {
                "items": ["one", "two"],
                "system_prompt": "Answer 1-7",
                "model-a": [
                    [0, 0, 1.0, 0, 0, 0, 0, 0],
                    [0, 0, 0.8, 0, 0, 0, 0, 0.2],
                ],
            }
        }

        scored = prepare_scores(data, cell_mean_ood_threshold=0.09)

        self.assertEqual(len(scored), 2)
        self.assertTrue((scored["cell_mean_ood"] == 0.1).all())
        self.assertFalse(scored["cell_included"].any())

    def test_metadata_only_input_returns_an_empty_table(self):
        data = {
            "English": {
                "items": ["one"],
                "system_prompt": "Answer 1-7",
            }
        }

        scored = prepare_scores(data)

        self.assertTrue(scored.empty)
        self.assertIn("cell_included", scored.columns)


if __name__ == "__main__":
    unittest.main()
