import unittest
from pathlib import Path

from svlensbench.__main__ import read_tsv
from svlensbench.benchmark import evaluate
from svlensbench.metrics import counts_example, ranking
from svlensbench.review import cluster

DATA = Path(__file__).resolve().parents[1] / "examples"
METHODS = ["A", "B"]


class TestPanels(unittest.TestCase):
    def test_pooled_counts(self):
        x = counts_example(read_tsv(DATA / "pooled_counts.tsv"))
        self.assertEqual(x["B"]["n"], 8)
        self.assertEqual(x["B"]["no_calls"], 1)
        self.assertAlmostEqual(x["B"]["metrics"]["false_alt_at_ref"], 1 / 4)
        self.assertAlmostEqual(x["A"]["metrics"]["het_recall"], 1 / 2)
        rows = [dict(r, sample="pooled", record=r["sample"] + r["record"])
                for r in read_tsv(DATA / "genotype.tsv")]
        self.assertEqual(x, evaluate(rows, "genotype", METHODS)["samples"]["pooled"]["scores"])

    def test_classification(self):
        rows = list(read_tsv(DATA / "genotype.tsv"))
        result = evaluate(rows, "genotype", METHODS, draws=50)
        self.assertEqual(result, evaluate(reversed(rows), "genotype", METHODS, draws=50))
        stats = result["samples"]["X"]["scores"]["A"]
        self.assertEqual(stats["n"], 4)
        self.assertEqual(stats["no_calls"], 1)
        self.assertEqual(stats["metrics"]["het_recall"], 1.0)
        self.assertEqual(stats["metrics"]["false_alt_at_ref"], 0.5)
        self.assertEqual(stats["metrics"]["ref_failure"], 1.0)
        self.assertEqual(stats["metrics"]["accuracy"], 0.5)
        self.assertEqual(result["contrasts"][0]["left_minus_right"]["het_recall"]["mean"], 0)
        no_ref = evaluate(rows[1:3], "genotype", METHODS, draws=50)
        for key in ("macro_f1", "false_alt_at_ref"):
            self.assertIsNone(no_ref["equal_sample"]["A"][key]["mean"])
        self.assertIsNone(no_ref["equal_sample"]["A"]["accuracy"]["ci95"])

    def test_ties(self):
        self.assertEqual(ranking([1, 0, 0, 1], [1, 1, 1, 1]),
                         {"auroc": 0.5, "average_precision": 0.5})
        self.assertAlmostEqual(ranking([1, 0, 1], [3, 2, 1])["average_precision"], 5 / 6)
        self.assertIsNone(ranking([1, 1], [1, 2])["auroc"])
        rows = list(read_tsv(DATA / "review.tsv"))[:2]
        rows[1].update(A=rows[0]["A"], truth="1")
        o = evaluate(rows, "review", ["A"], slots=1)["samples"]["X"]["scores"]["A"]
        self.assertTrue(o["boundary_ties_split"])
        self.assertEqual(o["metrics"]["boundary_expected_discordance_per100"], 50)

    def test_loci(self):
        rows = list(read_tsv(DATA / "review.tsv"))
        self.assertEqual(len(set(cluster(rows[5:]).values())), 4)
        # Successive 500-base gaps bridge a span of 1,000 bases.
        rows[7]["left0"] = "1100"
        self.assertEqual(len(set(cluster(rows[5:]).values())), 3)
        with self.assertRaises(ValueError):
            cluster(rows)
        data = evaluate(rows, "review", METHODS, unit="locus", slots=2)
        x = data["samples"]["X"]
        self.assertEqual(x["scores"]["A"]["selected_ids"], ["a", "d"])
        self.assertEqual(x["scores"]["A"]["metrics"]["joint_conflict_loci_per100"], 50)
        split = x["overlap"][0]
        self.assertEqual(split["shared"]["n"], 0)
        self.assertEqual(split["loci"]["shared"], 1)
        self.assertEqual(split["left_only"]["ont"]["REF"], 1)
        self.assertEqual(split["right_only"]["assembly"]["U"], 1)
        record = evaluate(rows[:5], "review", ["A"], slots=2)
        self.assertEqual(record["samples"]["X"]["scores"]["A"]["selected_ids"], ["a", "b"])

    def test_remaining_endpoints(self):
        rows = [dict(sample="E", record=str(i), truth=str(int(i < 2)), A=str(3 - i), quartet="g")
                for i in range(4)]
        for task in ("fusion", "expression", "cnv", "repeat"):
            result = evaluate(rows, task, ["A"])["equal_sample"]["A"]
            self.assertEqual(result["auroc"]["mean"], 1)
            if task == "fusion":
                self.assertEqual(result["pairing_accuracy"]["mean"], 1)
        for r in rows:
            r["A"] = r["truth"]
        for task in ("presence", "insertion"):
            self.assertEqual(evaluate(rows, task, ["A"])["equal_sample"]["A"]["macro_f1"]["mean"], 1)

    def test_reject_unpaired(self):
        row = dict(sample="D", record="r", truth="1", A="1")
        with self.assertRaises(ValueError):
            evaluate([row], "cnv", METHODS)
        with self.assertRaises(ValueError):
            evaluate([row, row], "cnv", ["A"])
        with self.assertRaises(ValueError):
            evaluate([dict(row, A="nan")], "repeat", ["A"])
        with self.assertRaises(ValueError):
            evaluate([dict(row, truth=".")], "genotype", ["A"])
        with self.assertRaises(ValueError):
            evaluate([row], "presence", ["truth"])

