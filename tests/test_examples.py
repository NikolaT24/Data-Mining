"""Small, offline checks for the command-line exercises."""

import os
from pathlib import Path
import runpy
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


def run_script(name, text="", *args):
    env = os.environ.copy()
    env.pop("FMI_TIME_ONLY", None)
    result = subprocess.run(
        [sys.executable, str(ROOT / name), *args],
        input=text, capture_output=True, text=True, timeout=5, env=env,
    )
    if result.returncode:
        raise AssertionError(result.stderr)
    return result.stdout.strip()


class Examples(unittest.TestCase):
    def test_python_syntax(self):
        for folder in (ROOT, ROOT / "kNN_iris", ROOT / "Practicum", ROOT / "Practicum/Final-Project"):
            for path in folder.glob("*.py"):
                with self.subTest(script=path.name):
                    compile(path.read_text(encoding="utf-8"), str(path), "exec")

    def test_empty_knapsack(self):
        self.assertEqual(run_script("kp.py", "5 0\n").split(), ["0"] * 11)

    def test_reject_invalid_items_and_incomplete_boards(self):
        for name, data in [
            ("kp.py", "10 1\n-1 8\n"),
            ("kp.py", "10 2\n1 8\n"),
            ("npuzzle.py", "3\n-1\n1 2 0\n"),
        ]:
            with self.subTest(script=name, data=data):
                result = subprocess.run([sys.executable, str(ROOT / name)], input=data,
                                        capture_output=True, text=True, timeout=5)
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue(result.stderr.strip())
                self.assertNotIn("Traceback", result.stderr)

    def test_knapsack_does_not_reuse_an_item(self):
        result = run_script("kp.py", "6 2\n3 5\n4 6\n")
        self.assertEqual(result.splitlines()[-1], "6")

    def test_tictactoe_eof(self):
        board = "+---+---+---+\n" + "| _ | _ | _ |\n+---+---+---+\n" * 3
        self.assertEqual(run_script("tictactoe.py", "GAME\nFIRST X\nHUMAN X\n" + board), board.strip())

    def test_iris(self):
        result = run_script("kNN_iris/kNN_iris.py", "5\n")
        self.assertIn("Average Accuracy: 95.83%", result)
        self.assertEqual(result.count("Accuracy Fold"), 10)

    def test_apriori_lift_and_empty_lines(self):
        data = "a,b\na\nb\n\n"
        args = ("-f", "tsv", "-d", ",")
        result = run_script("Practicum/apriori-algorithm.py", data, *args)
        self.assertEqual(len(result.splitlines()), 2)
        self.assertEqual(result.splitlines()[0], "a\tb\t0.33333333\t0.50000000\t0.75000000")
        self.assertEqual(run_script("Practicum/apriori-algorithm.py", data, *args, "-t", "1"), "")

    def test_puzzle_tile_direction_and_unsolvable_parity(self):
        self.assertEqual(run_script("npuzzle.py", "8\n-1\n1 2 3 4 5 6 7 0 8\n"), "1\nleft")
        self.assertEqual(run_script("npuzzle.py", "8\n-1\n1 2 3 4 5 6 8 7 0\n"), "-1")

    def test_frog_path(self):
        solve = runpy.run_path(str(ROOT / "frog-leap.py"))["dfs_forced_path"]
        for n in range(1, 8):
            path, goal = solve(n)
            self.assertEqual(path[-1], goal)
            self.assertEqual(len(path) - 1, n * (n + 2))

    def test_queens(self):
        import json
        self.assertEqual(run_script("n-queens.py", "3\n"), "-1")
        rows = json.loads(run_script("n-queens.py", "8\n"))
        self.assertEqual(sorted(rows), list(range(8)))
        for sign in (-1, 1):
            self.assertEqual(len({r + sign * i for i, r in enumerate(rows)}), 8)


class EdgeCases(unittest.TestCase):
    def test_bad_inputs_report_an_error_without_a_traceback(self):
        for name, data in [
            ("n-queens.py", "not-a-number\n"),
            ("n-queens.py", ""),
            ("frog-leap.py", "-1\n"),
            ("frog-leap.py", "abc\n"),
            ("kNN_iris/kNN_iris.py", "0\n"),
            ("kNN_iris/kNN_iris.py", "109\n"),
            ("kNN_iris/kNN_iris.py", "2.5\n"),
            ("tictactoe.py", "JUDGE\nTURN X\n+---+---+---+\n"),
            ("tictactoe.py", "JUDGE\nTURN Z\n"),
            ("tictactoe.py", "GAME\nFIRST X\nHUMAN O\n+---+---+---+\n| _ | ? | _ |\n"),
            ("tictactoe.py", "JUDGE\nTURN X\n+---+---+---+\n| _ | _ |\n"),
        ]:
            with self.subTest(script=name, data=data):
                result = subprocess.run(
                    [sys.executable, str(ROOT / name)], input=data,
                    capture_output=True, text=True, timeout=5,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue(result.stderr.strip())
                self.assertNotIn("Traceback", result.stderr)

    def test_tictactoe_winning_move_on_compact_board(self):
        board = "+---+---+---+\n|X|X|_|\n+---+---+---+\n|O|O|_|\n+---+---+---+\n|_|_|_|\n+---+---+---+\n"
        self.assertEqual(run_script("tictactoe.py", "JUDGE\nTURN X\n" + board), "1 3")

    def test_full_size_iris_validation_fold(self):
        output = run_script("kNN_iris/kNN_iris.py", "108\n")
        self.assertIn("k = 108", output)
        self.assertEqual(output.count("Accuracy Fold"), 10)

    def test_huge_weight_units_and_zero_weight_items(self):
        unit = 10 ** 30
        data = f"{5 * unit} 4\n{3 * unit} 7\n{2 * unit} 6\n{4 * unit} 10\n0 4\n"
        self.assertEqual(run_script("kp.py", data).splitlines()[-1], "17")
        self.assertEqual(run_script("kp.py", f"{unit} 0\n").split(), ["0"] * 11)

    def test_both_knapsack_representations_match_exhaustive_search(self):
        import random
        rng = random.Random(70)
        solve = runpy.run_path(str(ROOT / "kp.py"))["best_values"]
        for _ in range(50):
            weights = [rng.randrange(8) for _ in range(7)]
            values = [rng.randrange(-5, 15) for _ in weights]
            capacity = rng.randrange(20)
            expected = []
            for length in range(1, len(weights) + 1):
                expected.append(max(
                    sum(values[i] for i in range(length) if subset & (1 << i))
                    for subset in range(1 << length)
                    if sum(weights[i] for i in range(length) if subset & (1 << i)) <= capacity
                ))
            for scale in (1, 10 ** 25):
                result = list(solve(capacity * scale, [w * scale for w in weights], values))
                self.assertEqual(result, expected)
