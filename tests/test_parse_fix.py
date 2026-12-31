"""Offline regression tests for the saved-results scoring CLI.

Run with python -m unittest discover -s tests -v. Only unrelated GPU/model
imports and remote dataset acquisition are stubbed. The real parser entry
point, dataset loaders (on synthetic fixtures), and QA metrics execute.
"""
import ast
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


ROOT = Path(os.environ.get("RESTOREKV_TEST_ROOT", Path(__file__).resolve().parents[1]))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def unexpected_call(*args, **kwargs):
    raise AssertionError("Unexpected model, unrelated metric or dataset access")


class ParseFixTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.workdir = Path(self.tmp.name)
        self.saved_cwd = Path.cwd()
        os.chdir(self.workdir)
        self.addCleanup(os.chdir, self.saved_cwd)
        self.calls = []
        self.remote_rows = {}

        torch = types.ModuleType("torch")
        datasets = types.ModuleType("datasets")
        datasets.load_dataset = self.load_dataset
        rouge = types.ModuleType("rouge")
        rouge.Rouge = unexpected_call
        results = types.ModuleType("results")
        results.__path__ = [str(ROOT / "results")]
        repoqa = types.ModuleType("results.repo_qa_utils")
        repoqa.compute_score = unexpected_call
        data = types.ModuleType("data")
        data.__path__ = [str(ROOT / "data")]
        model = types.ModuleType("model")
        model.__path__ = []
        model_load = types.ModuleType("model.load")
        model_load.get_model_id = unexpected_call
        wrapper = types.ModuleType("data.wrapper")
        # Import the actual lightweight MCQ letter parser without initializing
        # its GPU/model dependencies (never replace scoring with a mock).
        tree = ast.parse((ROOT / "data" / "wrapper.py").read_text())
        letter = next(node for node in tree.body
                      if isinstance(node, ast.FunctionDef) and node.name == "parse_mcq_letter")
        exec(compile(ast.Module(body=[letter], type_ignores=[]),
                     str(ROOT / "data" / "wrapper.py"), "exec"), wrapper.__dict__)

        self.modules = patch.dict(sys.modules, {
            "torch": torch, "datasets": datasets, "rouge": rouge,
            "results": results, "results.repo_qa_utils": repoqa,
            "data": data, "model": model, "model.load": model_load,
            "data.wrapper": wrapper,
        })
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.data_loader = load_module("data.load", ROOT / "data" / "load.py")
        # Use actual loader logic, but point its local dataset paths at fixtures.
        self.data_loader._find_data_file = lambda name: str(self.workdir / name)
        self.metric = load_module("results.metric", ROOT / "results" / "metric.py")
        load_module("eval", ROOT / "eval.py")

    def load_dataset(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))
        if name == "Jang-Hyun/SCBench-preprocessed":
            return self.remote_rows[kwargs["data_files"]]
        if name == "simonjegou/ruler":
            return self.remote_rows[args[0]]
        return unexpected_call()

    def qasper(self, refs):
        fixture = {
            str(i): {
                "abstract": f"Synthetic context {i}",
                "qas": [{"question": "Which word?", "answers": [
                    {"answer": {"free_form_answer": word}}
                ]}],
            }
            for i, word in enumerate(refs)
        }
        (self.workdir / "qasper-dev-v0.3.json").write_text(json.dumps(fixture))

    def quality(self, refs):
        rows = []
        for i, label in enumerate(refs):
            rows.append(json.dumps({
                "article_id": i, "article": f"Synthetic article {i}",
                "questions": [{"question": "Which choice?", "options": ["apple", "banana"],
                               "gold_label": label}],
            }))
        (self.workdir / "QuALITY.v1.0.1.htmlstripped.dev").write_text("\n".join(rows))

    def result(self, dataset, idx, pred, answer=None, tag=""):
        # This is the JSON emitted by save_result / Evaluator in the repository.
        path = self.workdir / "results" / dataset / f"{idx}_llama3-8b{tag}"
        path.mkdir(parents=True)
        (path / "output-pair.json").write_text(json.dumps({
            "qa": [[[0.05, 0.05, 0.0], {
                "pruned": pred, "full__": pred,
                "answer": pred if answer is None else answer
            }]]
        }))

    def run_cli(self, dataset, *args):
        output = io.StringIO()
        with patch.object(sys, "argv", ["parse_fix.py", "-d", dataset, *args]), \
                contextlib.redirect_stdout(output):
            runpy.run_path(str(ROOT / "results" / "parse_fix.py"), run_name="__main__")
        return output.getvalue()

    def score(self, output):
        return float(next(line for line in output.splitlines()
                          if line.startswith("0.05 ")).split()[1])

    def test_shifted_qasper_sample_uses_absolute_index(self):
        self.qasper(["apple", "banana", "cherry"])
        self.result("qasper", 1, "banana")
        self.assertEqual(self.score(self.run_cli("qasper", "--idx", "1", "--num", "1")), 100)

    def test_sparse_qasper_indices_match_references(self):
        self.qasper(["apple", "banana", "cherry"])
        self.result("qasper", 0, "apple")
        self.result("qasper", 2, "cherry")
        self.assertEqual(self.score(self.run_cli("qasper")), 100)

    def test_contiguous_reference_scoring_unchanged(self):
        self.qasper(["apple", "banana", "cherry"])
        self.result("qasper", 0, "apple")
        self.result("qasper", 1, "cherry")
        self.result("qasper", 2, "cherry")
        self.assertAlmostEqual(self.score(self.run_cli("qasper")), 66.67, places=2)

    def test_reference_backed_subtask_labels_use_absolute_index(self):
        name = "scbench_summary_with_needles"
        self.remote_rows[name + ".parquet"] = [
            {"ground_truth": ["needle"], "task": ["scbench_kv"]},
            {"ground_truth": ["needle"], "task": ["scbench_mf"]},
        ]
        self.result(name, 1, "needle extra")
        # Exact-match task for index 1, not substring-match task for index 0.
        self.assertEqual(self.score(self.run_cli(name, "--idx", "1", "--num", "1")), 0)

    def test_mcq_gold_label_uses_absolute_index(self):
        self.quality([1, 2])
        self.result("quality", 1, "B", answer="banana")
        self.assertEqual(self.score(self.run_cli("quality", "--idx", "1", "--num", "1")), 100)

    def test_duplicate_numeric_sample_ids_rejected(self):
        self.qasper(["apple", "banana", "cherry"])
        self.result("qasper", 1, "banana")
        self.result("qasper", "01", "banana")
        with self.assertRaisesRegex(ValueError, "Duplicate result sample indices"):
            self.run_cli("qasper")

    def test_out_of_range_reference_rejected(self):
        self.qasper(["apple", "banana"])
        self.result("qasper", 5, "banana")
        with self.assertRaisesRegex(ValueError, "out of range"):
            self.run_cli("qasper", "--idx", "5", "--num", "1")

    def test_empty_reference_backed_cohort_not_fallback(self):
        self.qasper([])
        self.result("qasper", 0, "apple")
        with self.assertRaisesRegex(ValueError, "out of range"):
            self.run_cli("qasper")

    def test_negative_selection_rejected(self):
        self.qasper(["apple"])
        self.result("qasper", 0, "apple")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_cli("qasper", "--idx", "-1")

    def test_reference_count_expands_past_100(self):
        refs = ["apple"] * 103 + ["banana"]
        self.qasper(refs)
        self.result("qasper", 103, "banana")
        self.assertEqual(self.score(self.run_cli("qasper", "--idx", "103", "--num", "1")), 100)

    def test_ruler360_uses_generation_alias(self):
        for config, word in [("4096", "apple"), ("8192", "banana")]:
            self.remote_rows[config] = [{
                "task": "niah", "context": "Synthetic context",
                "question": "Which word?", "answer": [word],
            }]
        self.result("ruler360", 0, "banana")
        self.assertEqual(self.score(self.run_cli("ruler360")), 100)
        self.assertEqual(self.calls[0][1], ("8192",))

    def test_embedded_answers_continue_for_longbench(self):
        self.result("longbench:qasper", 42, "banana", answer="apple | banana")
        self.assertEqual(self.score(self.run_cli("longbench:qasper", "--idx", "42")), 100)
        self.assertEqual(self.calls, [])

    def test_range_filters_before_duplicate_and_reference_checks(self):
        self.qasper(["apple", "banana", "cherry"])
        self.result("qasper", 1, "banana")
        self.result("qasper", 98, "apple")
        self.result("qasper", "098", "apple")
        self.assertEqual(self.score(self.run_cli("qasper", "--idx", "1", "--num", "1")), 100)


if __name__ == "__main__":
    unittest.main()
