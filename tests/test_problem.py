"""Tests of the Problem class: loading and checking problem files."""

import tempfile
import unittest
from pathlib import Path

from my_evox.problem import Problem, ProblemError, StrategySettings, resolved

TOY = Path(__file__).parent / "toy"
CIRCLE_PACKING = Path(__file__).parent.parent / "problems" / "circle_packing"
MIN_MAX_MIN_DIST = Path(__file__).parent.parent / "problems" / "min_max_min_dist_3"

# A complete problem file, which each test breaks in its own way
VALID_FILE = """\
name: toy
description: Return a large number.
entry_functions: [solve]
llm:
  api_base: http://localhost:1/v1
  solution:
    - name: fake-model
  strategy:
    - name: fake-strategist
evaluation:
  timeout: 20
strategies:
  window: 3
  tau_relative: 0.5
"""


class ProblemTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.problem_file = Path(folder.name) / "problem.yaml"

    def load_text(self, text: str) -> Problem:
        """Write text as the problem file and load it with the toy's program and evaluator."""
        self.problem_file.write_text(text, encoding="utf-8")
        return Problem.load(self.problem_file, TOY / "initial_program.py", TOY / "evaluator")

    def test_a_valid_file_loads(self) -> None:
        problem = self.load_text(VALID_FILE)
        self.assertEqual(problem.name, "toy")
        self.assertEqual(problem.description, "Return a large number.")
        self.assertEqual(problem.llm.solution[0].name, "fake-model")
        self.assertEqual(problem.llm.strategy[0].name, "fake-strategist")
        self.assertEqual(problem.evaluator_script, TOY / "evaluator" / "evaluator.py")
        self.assertEqual(problem.strategies.window, 3)
        self.assertEqual(problem.strategies.tau_relative, 0.5)

    def test_the_problems_files_load(self) -> None:
        """The toy problem, circle packing and MinMaxMinDist, as committed, are valid."""
        toy = Problem.load(TOY / "problem.yaml", TOY / "initial_program.py", TOY / "evaluator")
        self.assertEqual(toy.name, "toy")
        circle_packing = Problem.load(
            CIRCLE_PACKING / "problem.yaml",
            CIRCLE_PACKING / "initial_program.py",
            CIRCLE_PACKING / "evaluator",
        )
        self.assertIn("26 circles", circle_packing.description)
        min_max_min_dist = Problem.load(
            MIN_MAX_MIN_DIST / "problem.yaml",
            MIN_MAX_MIN_DIST / "initial_program.py",
            MIN_MAX_MIN_DIST / "evaluator",
        )
        self.assertIn("exactly 14 points in 3D space", min_max_min_dist.description)
        self.assertEqual(min_max_min_dist.evaluation.timeout, 360)

    def with_llm_keys(self, shared: str = "", solution_model: str = "") -> Problem:
        """Load VALID_FILE with lines added to its llm section and to its solution model."""
        text = VALID_FILE.replace("  solution:\n", shared + "  solution:\n")
        text = text.replace("    - name: fake-model\n", "    - name: fake-model\n" + solution_model)
        return self.load_text(text)

    def test_a_missing_key_is_named_with_its_place(self) -> None:
        text = VALID_FILE.replace("  api_base: http://localhost:1/v1\n", "")
        missing = "missing key 'api_base' for solution model 1 of the llm section"
        with self.assertRaisesRegex(ProblemError, missing):
            self.load_text(text)

    def test_an_unknown_key_is_named_with_its_place(self) -> None:
        with self.assertRaisesRegex(ProblemError, "unknown key 'colour' in the problem file"):
            self.load_text(VALID_FILE + "colour: blue\n")
        with self.assertRaisesRegex(ProblemError, "unknown key 'temperature' in the llm section"):
            self.with_llm_keys(shared="  temperature: 0.7\n")

    def test_errors_name_the_file(self) -> None:
        with self.assertRaisesRegex(ProblemError, "problem.yaml"):
            self.load_text(VALID_FILE + "colour: blue\n")

    def test_text_values_must_be_text(self) -> None:
        with self.assertRaisesRegex(ProblemError, "'description' in the problem file"):
            self.load_text(VALID_FILE.replace("Return a large number.", "''"))
        with self.assertRaisesRegex(ProblemError, "'name' in strategy model 1 of the llm section"):
            self.load_text(VALID_FILE.replace("fake-strategist", "3"))

    def test_the_models_settings_have_skydiscovers_defaults(self) -> None:
        """D5: 32,000 tokens and 600 s; no key for a local server; the provider's effort."""
        model = self.load_text(VALID_FILE).llm.solution[0]
        settings = (model.api_key_env, model.max_tokens, model.timeout, model.weight)
        self.assertEqual(settings, (None, 32_000, 600.0, 1.0))
        self.assertEqual((model.reasoning, model.reasoning_effort), (False, None))
        self.assertEqual(self.load_text(VALID_FILE).llm.max_failures_in_a_row, 3)

    def test_shared_keys_apply_to_both_roles_unless_a_model_sets_its_own(self) -> None:
        shared = "  api_key: ${ANTHROPIC_API_KEY}\n  max_tokens: 16000\n  timeout: 300\n"
        problem = self.with_llm_keys(shared, solution_model="      max_tokens: 8000\n")
        solution, strategy = problem.llm.solution[0], problem.llm.strategy[0]
        self.assertEqual((solution.api_key_env, solution.max_tokens), ("ANTHROPIC_API_KEY", 8000))
        self.assertEqual((strategy.max_tokens, strategy.timeout), (16000, 300.0))

    def test_a_key_written_in_the_file_is_refused(self) -> None:
        for value in ("sk-ant-secret", "ANTHROPIC_API_KEY", "'${A}${B}'"):
            for place in ("shared", "model"):
                with self.subTest(value=value, place=place):
                    with self.assertRaisesRegex(ProblemError, "must name an environment variable"):
                        if place == "shared":
                            self.with_llm_keys(shared=f"  api_key: {value}\n")
                        else:
                            self.with_llm_keys(solution_model=f"      api_key: {value}\n")

    def test_numbers_are_checked(self) -> None:
        for line, key in [
            ("  max_tokens: 0\n", "max_tokens"),
            ("  timeout: -1\n", "timeout"),
            ("  max_failures_in_a_row: 0\n", "max_failures_in_a_row"),
        ]:
            with self.subTest(key=key), self.assertRaisesRegex(ProblemError, f"'{key}'"):
                self.with_llm_keys(shared=line)
        with self.assertRaisesRegex(ProblemError, "'weight' in solution model 1"):
            self.with_llm_keys(solution_model="      weight: 0\n")

    def test_a_role_is_a_list_of_models_with_distinct_names(self) -> None:
        with self.assertRaisesRegex(ProblemError, "'strategy' in the llm section must be a list"):
            self.load_text(VALID_FILE.replace("    - name: fake-strategist\n", "    []\n"))
        twice = VALID_FILE.replace("    - name: fake-model\n", "    - name: a\n    - name: a\n")
        with self.assertRaisesRegex(ProblemError, "two solution models .* the same name"):
            self.load_text(twice)

    def test_reasoning_models_are_guessed_from_their_names(self) -> None:
        """As in my-evolve: only reasoning models take a reasoning effort."""
        gpt = self.load_text(VALID_FILE.replace("fake-model", "openai/gpt-5")).llm.solution[0]
        self.assertTrue(gpt.reasoning)
        with self.assertRaisesRegex(ProblemError, "'reasoning_effort' is for reasoning models"):
            self.with_llm_keys(solution_model="      reasoning_effort: high\n")
        lines = "      reasoning: true\n      reasoning_effort: high\n"
        model = self.with_llm_keys(solution_model=lines).llm.solution[0]
        self.assertEqual((model.reasoning, model.reasoning_effort), (True, "high"))

    def test_the_time_limit_is_a_number_above_zero(self) -> None:
        self.assertEqual(self.load_text(VALID_FILE).evaluation.timeout, 20.0)
        for value in ("0", "-5", "soon"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ProblemError, "'timeout' in the evaluation section"):
                    self.load_text(VALID_FILE.replace("timeout: 20", f"timeout: {value}"))

    def test_overlays_are_merged_over_the_problem_file_in_turn(self) -> None:
        """A mapping key by key, a list replaced whole; the last overlay wins."""
        models = self.problem_file.with_name("models.yaml")
        models.write_text(
            "llm:\n  max_tokens: 32000\n  solution:\n    - name: gpt-5\n", encoding="utf-8"
        )
        ablation = self.problem_file.with_name("ablation.yaml")
        ablation.write_text("strategies:\n  directions: none\n  window: 4\n", encoding="utf-8")
        self.problem_file.write_text(VALID_FILE, encoding="utf-8")
        program, evaluator = TOY / "initial_program.py", TOY / "evaluator"
        problem = Problem.load(self.problem_file, program, evaluator, (models, ablation))
        self.assertEqual([model.name for model in problem.llm.solution], ["gpt-5"])
        self.assertEqual(problem.llm.solution[0].max_tokens, 32000)
        self.assertEqual(problem.llm.solution[0].api_base, "http://localhost:1/v1")
        self.assertEqual(problem.llm.strategy[0].name, "fake-strategist")
        strategies = problem.strategies
        self.assertEqual((strategies.directions, strategies.window), ("none", 4))
        self.assertEqual(strategies.tau_relative, 0.5)

    def test_an_error_names_the_problem_file_and_its_overlays(self) -> None:
        overlay = self.problem_file.with_name("broken.yaml")
        overlay.write_text("strategies:\n  colour: blue\n", encoding="utf-8")
        self.problem_file.write_text(VALID_FILE, encoding="utf-8")
        with self.assertRaisesRegex(ProblemError, "problem.yaml with .*broken.yaml: unknown"):
            Problem.load(
                self.problem_file, TOY / "initial_program.py", TOY / "evaluator", [overlay]
            )

    def test_the_experiments_overlays_load_over_every_problem(self) -> None:
        """experiments/gpt5.yaml and each ablation's, over each problem file (Phase 8)."""
        root = Path(__file__).parent.parent
        experiments = sorted((root / "experiments").glob("*.yaml"))
        self.assertGreaterEqual(len(experiments), 6)
        for folder in [CIRCLE_PACKING, MIN_MAX_MIN_DIST, *(root / "problems" / "ale").glob("ahc*")]:
            program = next(folder.glob("initial_program.*"))
            for overlay in experiments:
                with self.subTest(problem=folder.name, overlay=overlay.name):
                    problem = Problem.load(
                        folder / "problem.yaml", program, folder / "evaluator", [overlay]
                    )
                    self.assertEqual(problem.name, folder.name)
        with_gpt5 = Problem.load(
            CIRCLE_PACKING / "problem.yaml",
            CIRCLE_PACKING / "initial_program.py",
            CIRCLE_PACKING / "evaluator",
            [root / "experiments" / "gpt5.yaml"],
        )
        model = with_gpt5.llm.solution[0]
        self.assertEqual((model.name, model.reasoning, model.max_tokens), ("gpt-5", True, 32000))
        self.assertEqual((model.api_key_env, model.timeout), ("OPENAI_API_KEY", 600.0))

    def test_an_evaluator_starts_no_containers_unless_set(self) -> None:
        self.assertFalse(self.load_text(VALID_FILE).evaluation.starts_containers)
        given = VALID_FILE.replace("timeout: 20", "timeout: 20\n  starts_containers: true")
        self.assertTrue(self.load_text(given).evaluation.starts_containers)
        with self.assertRaisesRegex(ProblemError, "'starts_containers' in the evaluation"):
            self.load_text(given.replace("true", "yes please"))

    def test_the_prompt_section_is_optional(self) -> None:
        self.assertEqual(self.load_text(VALID_FILE).prompt.max_result_chars, 2000)
        problem = self.load_text(VALID_FILE + "prompt:\n  max_result_chars: 300\n")
        self.assertEqual(problem.prompt.max_result_chars, 300)
        with self.assertRaisesRegex(ProblemError, "'max_result_chars' in the prompt section"):
            self.load_text(VALID_FILE + "prompt:\n  max_result_chars: 0\n")

    def test_the_entry_functions_are_a_list_of_names(self) -> None:
        self.assertEqual(self.load_text(VALID_FILE).entry_functions, ("solve",))
        for value in ("[]", "solve", "[solve, 2]", "['not a name']"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ProblemError, "list of one or more function names"):
                    self.load_text(VALID_FILE.replace("[solve]", value))

    def test_attempts_per_selection_is_three_unless_set(self) -> None:
        """skydiscover's number of attempts (D35)."""
        self.assertEqual(self.load_text(VALID_FILE).attempts_per_selection, 3)
        problem = self.load_text(VALID_FILE + "attempts_per_selection: 1\n")
        self.assertEqual(problem.attempts_per_selection, 1)
        with self.assertRaisesRegex(ProblemError, "'attempts_per_selection' in the problem file"):
            self.load_text(VALID_FILE + "attempts_per_selection: 0\n")

    def test_a_snapshot_every_10_iterations_unless_set(self) -> None:
        """my-evolve's default (D41)."""
        self.assertEqual(self.load_text(VALID_FILE).snapshot_every, 10)
        self.assertEqual(self.load_text(VALID_FILE + "snapshot_every: 5\n").snapshot_every, 5)
        with self.assertRaisesRegex(ProblemError, "'snapshot_every' in the problem file"):
            self.load_text(VALID_FILE + "snapshot_every: 0\n")

    def test_3_errors_in_a_row_stop_a_run_unless_set(self) -> None:
        """my-evolve's default (ME-D38)."""
        self.assertEqual(self.load_text(VALID_FILE).max_errors_in_a_row, 3)
        problem = self.load_text(VALID_FILE + "max_errors_in_a_row: 5\n")
        self.assertEqual(problem.max_errors_in_a_row, 5)
        with self.assertRaisesRegex(ProblemError, "'max_errors_in_a_row' in the problem file"):
            self.load_text(VALID_FILE + "max_errors_in_a_row: 0\n")

    def test_the_strategies_time_limits_are_the_plans_unless_set(self) -> None:
        """P2: 5 s per select, 1 s per observe, 60 s for a whole replay."""
        settings = self.load_text(VALID_FILE).strategies
        limits = (settings.select_timeout, settings.observe_timeout, settings.replay_timeout)
        self.assertEqual(limits, (5.0, 1.0, 60.0))
        text = VALID_FILE.replace(
            "  tau_relative: 0.5\n", "  tau_relative: 0.5\n  select_timeout: 2\n"
        )
        self.assertEqual(self.load_text(text).strategies.select_timeout, 2.0)
        with self.assertRaisesRegex(ProblemError, "'observe_timeout' in the strategies section"):
            self.load_text(text.replace("select_timeout: 2", "observe_timeout: 0"))

    def test_w_is_10_percent_of_the_iterations_and_the_warm_up_w_unless_set(self) -> None:
        """D25, D20: resolved for the run's length."""
        default = StrategySettings()
        self.assertEqual((resolved(default, 50).window, resolved(default, 50).warm_up), (5, 5))
        self.assertEqual(resolved(default, 4).window, 1)
        set_ones = resolved(StrategySettings(window=3, warm_up=1), 50)
        self.assertEqual((set_ones.window, set_ones.warm_up), (3, 1))
        self.assertEqual(resolved(StrategySettings(window=3), 50).warm_up, 3)

    def test_the_rank_temperature_is_1_unless_set_and_above_0(self) -> None:
        """D27's T."""
        self.assertEqual(self.load_text(VALID_FILE).strategies.rank_temperature, 1.0)
        text = VALID_FILE.replace(
            "  tau_relative: 0.5\n", "  tau_relative: 0.5\n  rank_temperature: 2.5\n"
        )
        self.assertEqual(self.load_text(text).strategies.rank_temperature, 2.5)
        with self.assertRaisesRegex(ProblemError, "'rank_temperature' in the strategies"):
            self.load_text(text.replace("rank_temperature: 2.5", "rank_temperature: 0"))

    def test_the_round_robin_unless_the_bandit_is_set(self) -> None:
        """D20's two schedulers."""
        self.assertEqual(self.load_text(VALID_FILE).strategies.scheduler, "round_robin")
        line = "  tau_relative: 0.5" + chr(10)
        text = VALID_FILE.replace(line, line + "  scheduler: bandit" + chr(10))
        self.assertEqual(self.load_text(text).strategies.scheduler, "bandit")
        with self.assertRaisesRegex(ProblemError, "'scheduler' in the strategies"):
            self.load_text(text.replace("scheduler: bandit", "scheduler: lottery"))

    def test_one_active_strategy_unless_set(self) -> None:
        """D19's K: 1, EvoX's scheme."""
        self.assertEqual(self.load_text(VALID_FILE).strategies.active_strategies, 1)
        line = "  tau_relative: 0.5\n"
        text = VALID_FILE.replace(line, f"{line}  active_strategies: 3\n")
        self.assertEqual(self.load_text(text).strategies.active_strategies, 3)
        with self.assertRaisesRegex(ProblemError, "'active_strategies' in the strategies"):
            self.load_text(text.replace("active_strategies: 3", "active_strategies: 0"))

    def test_directions_are_evolved_unless_set(self) -> None:
        """D4's ablations: static, or none."""
        self.assertEqual(self.load_text(VALID_FILE).strategies.directions, "evolved")
        line = "  tau_relative: 0.5\n"
        for value in ("static", "none"):
            text = VALID_FILE.replace(line, f"{line}  directions: {value}\n")
            self.assertEqual(self.load_text(text).strategies.directions, value)
        wrong = VALID_FILE.replace(line, f"{line}  directions: some\n")
        with self.assertRaisesRegex(ProblemError, "'directions' in the strategies"):
            self.load_text(wrong)

    def test_score_clipping_is_off_unless_set(self) -> None:
        """D24: true gives skydiscover's score, for D4's ablation."""
        self.assertFalse(self.load_text(VALID_FILE).strategies.score_clipping)
        text = VALID_FILE.replace(
            "  tau_relative: 0.5\n", "  tau_relative: 0.5\n  score_clipping: true\n"
        )
        self.assertTrue(self.load_text(text).strategies.score_clipping)
        with self.assertRaisesRegex(ProblemError, "'score_clipping' .* must be true or false"):
            self.load_text(text.replace("score_clipping: true", "score_clipping: 1"))

    def test_the_initial_strategy_is_random_unless_set_to_weighted(self) -> None:
        """D17: the paper's random strategy, or my-evolve's parent rule."""
        self.assertEqual(self.load_text(VALID_FILE).strategies.initial_strategy, "random")
        line = "  tau_relative: 0.5\n  initial_strategy: weighted\n"
        text = VALID_FILE.replace("  tau_relative: 0.5\n", line)
        self.assertEqual(self.load_text(text).strategies.initial_strategy, "weighted")
        with self.assertRaisesRegex(ProblemError, "must be random or weighted, got 'greedy'"):
            self.load_text(text.replace("weighted", "greedy"))

    def test_the_prompts_budget_is_60000_characters_unless_set(self) -> None:
        """D38's budget for the whole solution prompt."""
        self.assertEqual(self.load_text(VALID_FILE).prompt.max_chars, 60_000)
        problem = self.load_text(VALID_FILE + "prompt:\n  max_chars: 5000\n")
        self.assertEqual(problem.prompt.max_chars, 5000)
        with self.assertRaisesRegex(ProblemError, "'max_chars' in the prompt section"):
            self.load_text(VALID_FILE + "prompt:\n  max_chars: -1\n")

    def test_the_operator_texts_are_generated_unless_set_to_generic(self) -> None:
        """Examples written by the strategy model (D14), or skydiscover's generic texts."""
        self.assertEqual(self.load_text(VALID_FILE).prompt.operator_texts, "generated")
        problem = self.load_text(VALID_FILE + "prompt:\n  operator_texts: generic\n")
        self.assertEqual(problem.prompt.operator_texts, "generic")
        with self.assertRaisesRegex(ProblemError, "must be generated or generic"):
            self.load_text(VALID_FILE + "prompt:\n  operator_texts: none\n")

    def test_the_packages_are_an_optional_list_of_names(self) -> None:
        self.assertEqual(self.load_text(VALID_FILE).packages, ())
        problem = self.load_text(VALID_FILE + "packages: [numpy, scipy]\n")
        self.assertEqual(problem.packages, ("numpy", "scipy"))
        with self.assertRaisesRegex(ProblemError, "'packages' in the problem file"):
            self.load_text(VALID_FILE + "packages: numpy\n")

    def test_the_edit_format_is_diff_unless_set_to_rewrite(self) -> None:
        """Diffs, as in the paper's runs (D37); full rewrites are a setting."""
        self.assertEqual(self.load_text(VALID_FILE).prompt.edit_format, "diff")
        problem = self.load_text(VALID_FILE + "prompt:\n  edit_format: rewrite\n")
        self.assertEqual(problem.prompt.edit_format, "rewrite")
        with self.assertRaisesRegex(ProblemError, "must be diff or rewrite, got 'patch'"):
            self.load_text(VALID_FILE + "prompt:\n  edit_format: patch\n")

    def test_the_window_is_a_whole_number_of_at_least_one(self) -> None:
        for value in ("0", "2.5", "true", "five"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ProblemError, "'window' in the strategies section"):
                    self.load_text(VALID_FILE.replace("window: 3", f"window: {value}"))

    def test_the_taus_are_numbers_of_zero_or_more(self) -> None:
        for value in ("-0.1", ".nan", "none"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ProblemError, "'tau_relative' in the strategies"):
                    self.load_text(
                        VALID_FILE.replace("tau_relative: 0.5", f"tau_relative: {value}")
                    )
        problem = self.load_text(VALID_FILE.replace("tau_relative: 0.5", "tau_floor: 0"))
        self.assertEqual(problem.strategies.tau_floor, 0.0)

    def test_a_section_must_be_a_mapping(self) -> None:
        with self.assertRaisesRegex(ProblemError, "the problem file must be a mapping"):
            self.load_text("- just\n- a list\n")

    def test_broken_yaml_is_refused(self) -> None:
        with self.assertRaisesRegex(ProblemError, "cannot be read"):
            self.load_text("name: [unclosed\n")

    def test_missing_paths_are_refused(self) -> None:
        self.problem_file.write_text(VALID_FILE, encoding="utf-8")
        with self.assertRaisesRegex(ProblemError, "initial program"):
            Problem.load(self.problem_file, TOY / "missing.py", TOY / "evaluator")
        with self.assertRaisesRegex(ProblemError, "has no evaluator.py"):
            Problem.load(self.problem_file, TOY / "initial_program.py", TOY)

    def test_the_language_is_the_initial_programs(self) -> None:
        """Python for a .py file; a program in no known language is refused (D2)."""
        self.assertEqual(self.load_text(VALID_FILE).language, "python")
        program = self.problem_file.with_name("initial_program.txt")
        program.write_text("x = 1\n", encoding="utf-8")
        with self.assertRaisesRegex(ProblemError, "no known language has the extension '.txt'"):
            Problem.load(self.problem_file, program, TOY / "evaluator")


if __name__ == "__main__":
    unittest.main()
