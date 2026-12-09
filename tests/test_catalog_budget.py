import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import catalog


class CatalogBudgetTests(unittest.TestCase):
    def run_cli(self, *args):
        with tempfile.TemporaryDirectory() as work:
            result = subprocess.run(
                [sys.executable, str(Path(catalog.__file__).resolve()), *args],
                cwd=work, capture_output=True, text=True, encoding="utf-8",
            )
            self.assertEqual(list(Path(work).iterdir()), [])
            return result

    def test_no_arguments_preserves_default_workload_estimates(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        expected = {m["id"]: m["monthly_cost"] for m in catalog.get_catalog_models()}
        self.assertEqual({m["id"]: m["monthly_cost"] for m in report["models"]}, expected)

    def test_cost_is_derived_from_workload_and_budget_is_inclusive(self):
        result = self.run_cli("--input-millions", "1", "--output-millions", "0", "--budget", "0.10")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        expected = sorted(
            (round(m["in_price"], 2), m["id"]) for m in catalog.RAW_MODELS
            if round(m["in_price"], 2) <= 0.10
        )
        self.assertTrue(expected)
        actual = [(m["monthly_cost"], m["id"]) for m in report["models"]]
        self.assertEqual(actual, expected)

    def test_zero_budget_and_invalid_numbers(self):
        result = self.run_cli("--input-millions", "0", "--output-millions", "0", "--budget", "0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(json.loads(result.stdout)["models"]), len(catalog.RAW_MODELS))
        for flag, value in [("--budget", "-1"), ("--input-millions", "nan"), ("--output-millions", "inf")]:
            with self.subTest(flag=flag, value=value):
                result = self.run_cli(flag, value)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
