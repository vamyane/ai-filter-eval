# -*- coding: utf-8 -*-
"""Unit tests for eval_metrics.evaluate() — run: python -m unittest discover -s tests"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import eval_metrics  # noqa: E402
import make_arbitration  # noqa: E402


def load_sample():
    with open(os.path.join(ROOT, "examples", "sample_eval_set.json"), encoding="utf-8") as f:
        return json.load(f)


class TestMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = eval_metrics.evaluate(load_sample())

    def test_ai_layer_confusion(self):
        ai = self.res["layers"]["ai"]
        self.assertEqual((ai["n"], ai["tp"], ai["fp"], ai["fn"], ai["tn"]), (8, 3, 1, 1, 3))

    def test_ai_layer_rates(self):
        ai = self.res["layers"]["ai"]
        self.assertAlmostEqual(ai["accuracy"], 0.75)
        self.assertAlmostEqual(ai["precision"], 0.75)
        self.assertAlmostEqual(ai["recall"], 0.75)
        self.assertAlmostEqual(ai["f1"], 0.75)
        self.assertAlmostEqual(ai["false_kill_rate"], 0.25)
        self.assertAlmostEqual(ai["leak_rate"], 0.25)

    def test_rule_layer(self):
        rule = self.res["layers"]["rule"]
        self.assertEqual((rule["n"], rule["tp"], rule["fp"], rule["fn"], rule["tn"]), (6, 4, 2, 0, 0))
        self.assertAlmostEqual(rule["false_kill_rate"], 2 / 6)
        self.assertAlmostEqual(rule["leak_rate"], 0.0)

    def test_overall_is_aggregate_of_scored_layers(self):
        o = self.res["overall"]
        self.assertEqual((o["n"], o["tp"], o["fp"], o["fn"], o["tn"]), (14, 7, 3, 1, 3))
        self.assertAlmostEqual(o["accuracy"], 10 / 14)
        self.assertAlmostEqual(o["false_kill_rate"], 3 / 10)
        self.assertAlmostEqual(o["leak_rate"], 1 / 8)

    def test_pending_and_unlabeled_excluded_from_metrics(self):
        self.assertEqual(self.res["pending"], [9, 10])
        self.assertEqual(self.res["unlabeled"], [])
        self.assertNotIn("no-info", self.res["layers"])
        self.assertEqual(self.res["overall"]["n"], 14)

    def test_error_ids_listed(self):
        self.assertEqual(self.res["overall"]["errors"]["fp"], [4, 15, 16])
        self.assertEqual(self.res["overall"]["errors"]["fn"], [5])

    def test_zero_denominator_is_none_not_zero(self):
        res = eval_metrics.evaluate([
            {"id": 1, "layer": "ai", "toolDecision": "pass", "goldLabel": "keep"},
        ])
        st = res["layers"]["ai"]
        self.assertEqual(st["n"], 1)
        self.assertIsNone(st["precision"])       # 从没判过 skip
        self.assertIsNone(st["false_kill_rate"])
        self.assertIsNone(st["recall"])          # 没有真正例
        self.assertIsNone(st["f1"])

    def test_missing_or_invalid_labels_go_to_unlabeled(self):
        res = eval_metrics.evaluate([
            {"id": 1, "layer": "ai", "toolDecision": "pass", "goldLabel": None},
            {"id": 2, "layer": "ai", "toolDecision": "maybe", "goldLabel": "keep"},
            {"id": 3, "layer": "ai", "toolDecision": "pass", "goldLabel": "weird"},
        ])
        self.assertEqual(res["unlabeled"], [1, 2, 3])
        self.assertEqual(res["overall"]["n"], 0)

    def test_cli_table_and_json(self):
        path = os.path.join(ROOT, "examples", "sample_eval_set.json")
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(eval_metrics.main([path]), 0)
        out = buf.getvalue()
        self.assertIn("分层指标", out)
        self.assertIn("全链路", out)
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(eval_metrics.main([path, "--json"]), 0)
        self.assertEqual(json.loads(buf.getvalue())["overall"]["n"], 14)


class TestArbitration(unittest.TestCase):
    def test_sections_split_disagreements(self):
        samples = load_sample()
        md = make_arbitration.render(samples)
        self.assertIn("一、漏放", md)
        self.assertIn("二、误杀嫌疑", md)
        self.assertIn("三、待定", md)
        self.assertIn("四、规则层策略性丢弃", md)
        leaked, fk, pending, rule = make_arbitration.collect(samples)
        self.assertEqual([s["id"] for s in leaked], [5])
        self.assertEqual([s["id"] for s in fk], [4, 15, 16])
        self.assertEqual([s["id"] for s in pending], [9, 10])
        self.assertEqual([s["id"] for s in rule], [15, 16])


if __name__ == "__main__":
    unittest.main()
