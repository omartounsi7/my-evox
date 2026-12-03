"""The Problem class: what to solve, read from a problem file and the command line.

The command line names the initial program and the evaluator folder; the problem file, written
in YAML, holds the rest. For now it holds:

    name: circle_packing                     # names the problem in messages
    description: |                           # what the program must do, shown to the
      ...                                    #   solution model in every prompt
    entry_functions: [run_packing]           # optional: the functions every child must define
                                             #   at its top level (D33); none if absent, as for
                                             #   a C++ problem, which may name none
    attempts_per_selection: 3                # optional: the most attempts at one selection,
                                             #   each an iteration (D35); 3 if absent
    snapshot_every: 10                       # optional: the completed iterations between two
                                             #   snapshots of the best solution, in best/ (10)
    max_errors_in_a_row: 3                   # optional: iterations in a row ending in an error
                                             #   not the program's fault that stop the run (3)
    packages: [numpy, scipy]                 # optional: the packages programs may import, as
                                             #   the benchmark's requirements.txt lists them
    llm:                                     # the models of both roles (D5); the keys up to
                                             #   solution apply to every model of both roles,
                                             #   unless a model sets its own
      api_base: https://api.anthropic.com/v1/  # the server's OpenAI-compatible address
      api_key: ${ANTHROPIC_API_KEY}          # optional: the environment variable holding the
                                             #   API key, never the key itself; a local server
                                             #   needs none
      max_tokens: 32000                      # optional: the longest reply, in tokens (32000)
      timeout: 600                           # optional: seconds to wait for a reply (600)
      reasoning_effort: medium               # optional, reasoning models only: the provider's
                                             #   default if absent
      price_input: 0.10                      # optional: dollars per million prompt tokens
      price_output: 0.50                     # optional: dollars per million reply tokens
      max_failures_in_a_row: 3               # optional: a model failing this often in a row
                                             #   is dropped; a role left with none stops the run
      solution:                              # the models that write children: one is drawn
        - name: claude-haiku-5-5             #   for each call, in proportion to its weight
          weight: 1                          # optional (1)
          reasoning: false                   # optional: guessed from the name if absent
      strategy:                              # the models that write strategies and the
        - name: claude-haiku-5-5             #   operator texts, laid out the same way
    evaluation:
      timeout: 360                           # seconds an evaluation may take; over it, the
                                             #   child gets the status timeout
      starts_containers: false               # optional: true for an evaluator that judges
                                             #   programs in containers of its own, such as
                                             #   ALE-Bench's (D3); its container then gets the
                                             #   Docker socket (false)
    strategies:                              # optional, as each of its keys
      window: 5                              # W: a strategy stagnates when none of its last
                                             #   W children set a record (D25); 10% of the
                                             #   run's iterations if absent
      active_strategies: 1                   # K: the strategies active at once, sharing the
                                             #   pool (D19; 1, EvoX's scheme)
      scheduler: round_robin                 # optional: round_robin, or bandit, which gives
                                             #   more iterations to the strategies whose recent
                                             #   children ranked higher (D20; round_robin)
      warm_up: 5                             # n_min: a new strategy's first iterations (D20);
                                             #   none is written when fewer remain (D25); W
      tau_relative: 0.01                     # tau, the smallest gain that is a record: this
      tau_floor: 1.0e-6                      #   share of the best score's size, and at least
                                             #   the floor (D25; 1% and 1e-6)
      select_timeout: 5                      # optional: seconds one select may take (5)
      observe_timeout: 1                     # optional: seconds one observe may take (1)
      replay_timeout: 60                     # optional: seconds the replay of the history
                                             #   may take, when a strategy is deployed (60)
      score_clipping: false                  # optional: true clips a score without records
                                             #   to 0, as skydiscover's is (D24; false)
      initial_strategy: random               # optional: the built-in that starts the run,
                                             #   random (the paper's) or weighted (D17)
      directions: evolved                    # optional: evolved, each strategy writes its own
                                             #   (the default); static, one written at the
                                             #   start from the problem alone; none (D4)
      direction_cap: 1500                    # optional: the longest direction, in characters
                                             #   (D13); a longer one fails its checks (1500)
      strategy_max_chars: 20000              # optional: the longest strategy code, in
                                             #   characters (D32; 20000)
      rank_temperature: 1                    # optional: T, the strategy to revise is drawn
                                             #   with p ~ exp(-rank / T) (D27; 1)
    prompt:                                  # optional
      max_result_chars: 2000                 # each result shown in a prompt is cut to this
      max_chars: 60000                       # the solution prompt's budget, both messages:
                                             #   over it, the other solutions lose their code
      edit_format: diff                      # diff: the model writes SEARCH/REPLACE changes
                                             #   to the parent (the default, D37); rewrite: it
                                             #   writes the whole program
      operator_texts: generated              # generated: the refine and diverge texts carry
                                             #   examples the strategy model writes at the
                                             #   start (the default, D14); generic: without

Every key is checked: a missing key, or one the code does not know, is an error that names it
and says where it is (D45). New keys arrive with the features that use them.

Overlays, other YAML files given on the command line, are merged over the problem file in turn
before it is checked: a mapping key by key, anything else replaced whole. So one file can give
every problem the experiments' models (experiments/gpt5.yaml), or an ablation's setting, without
copying the problems' files.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from my_evox.diffs import DIFF, EDIT_FORMATS
from my_evox.languages import CPP, UnknownLanguageError, language_of
from my_evox.operators import GENERATED, OPERATOR_TEXT_KINDS

# The file every evaluator folder must hold: the script that scores one program (D3)
EVALUATOR_SCRIPT = "evaluator.py"
# The most attempts at one selection when the problem file does not say (D35): skydiscover's
DEFAULT_ATTEMPTS = 3
# The completed iterations between two snapshots of the best solution when the problem file
# does not say: my-evolve's
DEFAULT_SNAPSHOT_EVERY = 10
# The errors in a row that stop a run when the problem file does not say: my-evolve's (ME-D38)
DEFAULT_MAX_ERRORS = 3
# An API key written as the environment variable holding it, such as ${ANTHROPIC_API_KEY}
KEY_VARIABLE_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
# The keys of the llm section that apply to every model of both roles, unless a model sets its
# own
SHARED_MODEL_KEYS = frozenset(
    {
        "api_base",
        "api_key",
        "max_tokens",
        "timeout",
        "reasoning_effort",
        "price_input",
        "price_output",
    }
)
# The beginnings of the names of OpenAI's reasoning models, which refuse max_tokens and need
# max_completion_tokens (as openevolve and my-evolve guess them)
REASONING_MODEL_PREFIXES = ("o1", "o3", "o4", "gpt-5", "gpt-oss")
# The optional time limits of the strategies section
TIMEOUT_KEYS = ("select_timeout", "observe_timeout", "replay_timeout")
# The built-in strategies a run can start with (D17)
INITIAL_STRATEGIES = ("random", "weighted")
# Where the solution model's direction comes from (D4's ablations): each strategy writes its
# own; one is written at the start of the run, from the problem alone; or there is none
EVOLVED = "evolved"
STATIC = "static"
NO_DIRECTION = "none"
DIRECTION_SETTINGS = (EVOLVED, STATIC, NO_DIRECTION)
# Which active strategy chooses each iteration after the warm-ups (D20): they take turns, or a
# bandit gives more to those whose recent children did well
ROUND_ROBIN = "round_robin"
BANDIT = "bandit"
SCHEDULERS = (ROUND_ROBIN, BANDIT)
# The strategies section's keys holding whole numbers of at least 1, and its tau keys
COUNT_KEYS = ("active_strategies", "window", "warm_up", "direction_cap", "strategy_max_chars")
TAU_KEYS = ("tau_relative", "tau_floor")


class ProblemError(ValueError):
    """Raised when a problem cannot be loaded; the message says what is wrong, and where."""


@dataclass(frozen=True)
class ModelSettings:
    """One model of a role: where to reach it, and how to ask it (D5, ME-D31 to ME-D33)."""

    # The model's name, as its server knows it
    name: str
    # The address of the server's OpenAI-compatible interface
    api_base: str
    # The environment variable holding the API key; None for a server that needs none. The key
    # itself is never written in the problem file (D45).
    api_key_env: str | None = None
    # The longest reply, in tokens: skydiscover's benchmark setting
    max_tokens: int = 32_000
    # How long to wait for one reply, in seconds: skydiscover's benchmark setting
    timeout: float = 600.0
    # True for a reasoning model, which takes max_completion_tokens and a reasoning effort
    reasoning: bool = False
    # How hard a reasoning model thinks ("low", "medium", "high"); None for the provider's
    # default, as in the paper's runs
    reasoning_effort: str | None = None
    # Dollars per million tokens of prompt and of reply, for the cost of each call (D6); None
    # when unknown
    price_input: float | None = None
    price_output: float | None = None
    # How often its role draws it, relative to the other models' weights
    weight: float = 1.0


@dataclass(frozen=True)
class LLMSettings:
    """The models of the two roles (D5): one or more each, drawn by weight."""

    # The models that write children
    solution: tuple[ModelSettings, ...]
    # The models that write strategies and the operator texts
    strategy: tuple[ModelSettings, ...]
    # A model failing this many calls in a row is dropped for the rest of the run (D39)
    max_failures_in_a_row: int = 3


@dataclass(frozen=True)
class EvaluationSettings:
    """How solutions are evaluated."""

    # The longest an evaluation may take, in seconds
    timeout: float
    # True for an evaluator that judges programs in containers of its own, as ALE-Bench's does
    # (D3): its container gets the Docker socket, and a folder those containers share with it
    starts_containers: bool = False


@dataclass(frozen=True)
class PromptSettings:
    """How the solution prompt is laid out (D38), and how the solution model replies (D37)."""

    # The longest any one result of a solution (a metric or an artifact) is shown, in characters
    max_result_chars: int = 2000
    # The budget of the whole prompt, both messages, in characters (D38, ME-D30): over it, the
    # other solutions are shown by score and description only, the last ones first
    max_chars: int = 60_000
    # "diff" when the model writes SEARCH/REPLACE changes to the parent, "rewrite" when it
    # writes the whole program; the experiments' problems use diffs, as the paper's runs did
    edit_format: str = DIFF
    # "generated" when the refine and diverge texts carry examples the strategy model writes at
    # the start of the run, "generic" for skydiscover's texts without examples (D14)
    operator_texts: str = GENERATED


@dataclass(frozen=True)
class StrategySettings:
    """How strategies are judged (D25), and how long their calls may take (D10)."""

    # W: how many of a strategy's last children the stagnation test looks at; None for 10% of
    # the run's iterations
    window: int | None = None
    # K: the strategies active at once, sharing one pool of solutions (D19); 1 is EvoX's scheme
    active_strategies: int = 1
    # Which active strategy chooses each iteration after the warm-ups (D20): "round_robin" or
    # "bandit"
    scheduler: str = ROUND_ROBIN
    # n_min: a new strategy's first iterations (D20); no strategy is written when fewer remain
    # (D25). None for W
    warm_up: int | None = None
    # tau, the smallest gain that is a record (D25): tau_relative of the best score's size, and
    # at least tau_floor (the plan's P4), so that the test means the same on every scale
    tau_relative: float = 0.01
    tau_floor: float = 1e-6
    # The time limits of one select, one observe, and the whole replay of the history, in
    # seconds (the plan's P2): past one, the strategy's worker is killed and the call fails
    select_timeout: float = 5.0
    observe_timeout: float = 1.0
    replay_timeout: float = 60.0
    # The built-in strategy that starts the run: "random", the paper's, or "weighted" (D17)
    initial_strategy: str = "random"
    # Where the solution model's direction comes from: "evolved", each strategy writes its
    # own; "static", one written at the start from the problem alone, strategies writing none;
    # "none", no direction at all (D4's ablations)
    directions: str = EVOLVED
    # True to clip the score of a strategy without records to 0, giving skydiscover's score (D24,
    # D4's ablation); false to keep its closest approach, negative
    score_clipping: bool = False
    # The longest direction and the longest strategy code, in characters (D13, D32; the plan's
    # P1): a strategy over either fails its checks
    direction_cap: int = 1500
    strategy_max_chars: int = 20_000
    # T: the strategy to revise is drawn with probability exp(-rank / T), rank 0 the best (D27)
    rank_temperature: float = 1.0


@dataclass(frozen=True)
class Problem:
    """A task to solve: an initial program, an evaluator and a description (and its model)."""

    # The problem's name, such as "circle_packing"
    name: str
    # What the program must do, shown to the solution model in every prompt
    description: str
    # The functions every child must define at its top level, such as ("run_packing",): those
    # the evaluator calls, and those the code outside the evolve blocks calls
    entry_functions: tuple[str, ...]
    # The program evolution starts from
    initial_program: Path
    # The folder holding the evaluator script, evaluator.py
    evaluator_folder: Path
    # The model that writes solutions
    llm: LLMSettings
    # How solutions are evaluated
    evaluation: EvaluationSettings
    # How strategies are judged
    strategies: StrategySettings
    # How the solution prompt is laid out
    prompt: PromptSettings
    # The most attempts the solution model gets at one selection, each an iteration (D35)
    attempts_per_selection: int = DEFAULT_ATTEMPTS
    # The completed iterations between two snapshots of the best solution, in best/ (D41)
    snapshot_every: int = DEFAULT_SNAPSHOT_EVERY
    # The iterations in a row ending in an error that is not the program's fault (in the
    # evaluator's container, the checks, or a call) that stop the run (ME-D38)
    max_errors_in_a_row: int = DEFAULT_MAX_ERRORS
    # The packages programs may import, as the benchmark's requirements.txt lists them; the
    # prompts name them (D14)
    packages: tuple[str, ...] = ()

    @property
    def evaluator_script(self) -> Path:
        """The script that scores a program: evaluator.py, in the evaluator folder."""
        return self.evaluator_folder / EVALUATOR_SCRIPT

    @property
    def language(self) -> str:
        """The language the solutions are written in: the initial program's (D2)."""
        return language_of(self.initial_program)

    @classmethod
    def load(
        cls,
        problem_file: Path,
        initial_program: Path,
        evaluator_folder: Path,
        overlays: Sequence[Path] = (),
    ) -> "Problem":
        """Read the problem file, merge each overlay over it in turn, and check every value and
        path.

        Raises ProblemError, naming the problem file and its overlays, if anything is wrong.
        """
        check_paths(initial_program, evaluator_folder)
        data = read_yaml(problem_file)
        for overlay in overlays:
            data = overlaid(data, read_yaml(overlay))
        try:
            return cls.from_data(data, initial_program, evaluator_folder)
        except ProblemError as error:
            files = " with ".join(str(path) for path in (problem_file, *overlays))
            raise ProblemError(f"{files}: {error}") from None

    @classmethod
    def from_data(cls, data: Any, initial_program: Path, evaluator_folder: Path) -> "Problem":
        """Build a problem from the parsed problem file, checking every value."""
        top = checked_section(
            data,
            "the problem file",
            required={"name", "description", "llm", "evaluation"},
            optional={
                "entry_functions",
                "prompt",
                "attempts_per_selection",
                "snapshot_every",
                "max_errors_in_a_row",
                "packages",
                "strategies",
            },
        )
        attempts = DEFAULT_ATTEMPTS
        if "attempts_per_selection" in top:
            attempts = checked_positive_integer(top, "attempts_per_selection", "the problem file")
        snapshot_every = DEFAULT_SNAPSHOT_EVERY
        if "snapshot_every" in top:
            snapshot_every = checked_positive_integer(top, "snapshot_every", "the problem file")
        max_errors = DEFAULT_MAX_ERRORS
        if "max_errors_in_a_row" in top:
            max_errors = checked_positive_integer(top, "max_errors_in_a_row", "the problem file")
        packages = (
            checked_packages(top, "packages", "the problem file") if "packages" in top else ()
        )
        entry_functions = checked_entry_functions(top, initial_program)
        return cls(
            name=checked_text(top, "name", "the problem file"),
            description=checked_text(top, "description", "the problem file"),
            entry_functions=entry_functions,
            initial_program=initial_program,
            evaluator_folder=evaluator_folder,
            llm=build_llm(top["llm"]),
            evaluation=build_evaluation(top["evaluation"]),
            strategies=build_strategies(top.get("strategies", {})),
            prompt=build_prompt(top.get("prompt", {})),
            attempts_per_selection=attempts,
            snapshot_every=snapshot_every,
            max_errors_in_a_row=max_errors,
            packages=packages,
        )


def build_llm(section: Any) -> LLMSettings:
    """Return the settings of the llm section, checked.

    The section's keys other than the roles and max_failures_in_a_row apply to every model of
    both roles; a model's own value wins over them, as in my-evolve.
    """
    where = "the llm section"
    optional = SHARED_MODEL_KEYS | {"max_failures_in_a_row"}
    llm = checked_section(section, where, required={"solution", "strategy"}, optional=optional)
    shared = {key: value for key, value in llm.items() if key in SHARED_MODEL_KEYS}
    max_failures = LLMSettings((), ()).max_failures_in_a_row
    if "max_failures_in_a_row" in llm:
        max_failures = checked_positive_integer(llm, "max_failures_in_a_row", where)
    return LLMSettings(
        solution=build_role(llm["solution"], "solution", shared),
        strategy=build_role(llm["strategy"], "strategy", shared),
        max_failures_in_a_row=max_failures,
    )


def build_role(entries: Any, role: str, shared: dict[str, Any]) -> tuple[ModelSettings, ...]:
    """Return the models of a role, each with the shared values it does not set itself."""
    if not isinstance(entries, list) or not entries:
        raise ProblemError(f"{role!r} in the llm section must be a list of one model or more")
    models = []
    for number, entry in enumerate(entries, start=1):
        where = f"{role} model {number} of the llm section"
        own_keys = SHARED_MODEL_KEYS | {"weight", "reasoning"}
        own = checked_section(entry, where, required={"name"}, optional=own_keys)
        models.append(build_model({**shared, **own}, where))
    names = [model.name for model in models]
    if len(set(names)) != len(names):
        raise ProblemError(f"two {role} models of the llm section have the same name")
    return tuple(models)


def build_model(values: dict[str, Any], where: str) -> ModelSettings:
    """Return one model's settings from its values and the shared ones, checked; the defaults
    for what neither gives."""
    if "api_base" not in values:
        raise ProblemError(f"missing key 'api_base' for {where}, or in the llm section")
    name = checked_text(values, "name", where)
    reasoning = checked_reasoning(values, name, where)
    given: dict[str, Any] = {"name": name, "reasoning": reasoning}
    given["api_base"] = checked_text(values, "api_base", where)
    if "api_key" in values:
        given["api_key_env"] = checked_key_variable(values, "api_key", where)
    if "max_tokens" in values:
        given["max_tokens"] = checked_positive_integer(values, "max_tokens", where)
    for key in ("timeout", "weight"):
        if key in values:
            given[key] = checked_positive_number(values, key, where)
    if "reasoning_effort" in values:
        given["reasoning_effort"] = checked_text(values, "reasoning_effort", where)
    given["price_input"] = optional_price(values, "price_input", where)
    given["price_output"] = optional_price(values, "price_output", where)
    return ModelSettings(**given)


def checked_reasoning(values: dict[str, Any], name: str, where: str) -> bool:
    """Return whether a model is a reasoning model: as set, or guessed from its name. Raises
    ProblemError for a reasoning effort given to a model that is not one."""
    reasoning = values.get("reasoning", is_reasoning_model(name))
    if not isinstance(reasoning, bool):
        raise ProblemError(f"'reasoning' in {where} must be true or false, got {reasoning!r}")
    if not reasoning and "reasoning_effort" in values:
        raise ProblemError(
            f"'reasoning_effort' is for reasoning models only, and {name} is not one "
            "(set 'reasoning: true' if it is)"
        )
    return reasoning


def is_reasoning_model(name: str) -> bool:
    """Guess from its name whether a model is one of OpenAI's reasoning models, as openevolve
    and my-evolve do; any provider prefix, such as "openai/", is ignored."""
    return name.rsplit("/", 1)[-1].lower().startswith(REASONING_MODEL_PREFIXES)


def optional_price(section: dict[str, Any], key: str, where: str) -> float | None:
    """Return a price of the llm section, a number of 0 or more; None if it is absent."""
    if key not in section:
        return None
    return checked_number_at_least_zero(section, key, where)


def build_evaluation(section: Any) -> EvaluationSettings:
    """Return the settings of the evaluation section, checked."""
    where = "the evaluation section"
    evaluation = checked_section(
        section, where, required={"timeout"}, optional={"starts_containers"}
    )
    starts_containers = False
    if "starts_containers" in evaluation:
        starts_containers = checked_flag(evaluation, "starts_containers", where)
    return EvaluationSettings(
        timeout=checked_positive_number(evaluation, "timeout", where),
        starts_containers=starts_containers,
    )


def build_prompt(section: Any) -> PromptSettings:
    """Return the settings of the prompt section, checked; the defaults for what it leaves out."""
    where = "the prompt section"
    optional = {"max_chars", "max_result_chars", "edit_format", "operator_texts"}
    prompt = checked_section(section, where, required=set(), optional=optional)
    # Only the keys the file gives; PromptSettings has the defaults of the others.
    given: dict[str, Any] = {}
    for key in ("max_chars", "max_result_chars"):
        if key in prompt:
            given[key] = checked_positive_integer(prompt, key, where)
    if "edit_format" in prompt:
        given["edit_format"] = checked_choice(prompt, "edit_format", EDIT_FORMATS, where)
    if "operator_texts" in prompt:
        kinds = OPERATOR_TEXT_KINDS
        given["operator_texts"] = checked_choice(prompt, "operator_texts", kinds, where)
    return PromptSettings(**given)


def build_strategies(section: Any) -> StrategySettings:
    """Return the settings of the strategies section, checked; the defaults for what it leaves
    out."""
    where = "the strategies section"
    keys = {*COUNT_KEYS, *TAU_KEYS, *TIMEOUT_KEYS, "initial_strategy", "score_clipping"}
    keys.update({"rank_temperature", "directions", "scheduler"})
    strategies = checked_section(section, where, required=set(), optional=keys)
    given = {key: checked_strategy_value(strategies, key, where) for key in strategies}
    return StrategySettings(**given)


def checked_strategy_value(strategies: dict[str, Any], key: str, where: str) -> Any:
    """Return one value of the strategies section, checked as its key requires."""
    if key in COUNT_KEYS:
        return checked_positive_integer(strategies, key, where)
    if key in TIMEOUT_KEYS or key == "rank_temperature":
        return checked_positive_number(strategies, key, where)
    if key in TAU_KEYS:
        return checked_number_at_least_zero(strategies, key, where)
    if key == "score_clipping":
        return checked_flag(strategies, key, where)
    if key == "directions":
        return checked_choice(strategies, key, DIRECTION_SETTINGS, where)
    if key == "scheduler":
        return checked_choice(strategies, key, SCHEDULERS, where)
    return checked_choice(strategies, key, INITIAL_STRATEGIES, where)


def resolved(settings: StrategySettings, iterations: int) -> StrategySettings:
    """Return the settings with W and the warm-up set for a run of this many iterations: W is
    10% of them unless the file sets it (D25), and the warm-up is W unless set (D20)."""
    window = settings.window or max(1, round(iterations / 10))
    return replace(settings, window=window, warm_up=settings.warm_up or window)


def check_paths(initial_program: Path, evaluator_folder: Path) -> None:
    """Raise ProblemError if the initial program or the evaluator script does not exist, or if
    the initial program is in no language my-evox handles."""
    if not initial_program.is_file():
        raise ProblemError(f"the initial program {initial_program} does not exist")
    try:
        language_of(initial_program)
    except UnknownLanguageError as error:
        raise ProblemError(str(error)) from None
    if not (evaluator_folder / EVALUATOR_SCRIPT).is_file():
        raise ProblemError(f"the evaluator folder {evaluator_folder} has no {EVALUATOR_SCRIPT}")


def overlaid(data: Any, overlay: Any) -> Any:
    """Return data with overlay merged over it: two mappings key by key, each value merged in
    turn; anything else is the overlay's."""
    if not isinstance(data, dict) or not isinstance(overlay, dict):
        return overlay
    merged = dict(data)
    for key, value in overlay.items():
        merged[key] = overlaid(data[key], value) if key in data else value
    return merged


def read_yaml(path: Path) -> Any:
    """Return the content of a YAML file as plain data. Raises ProblemError if it cannot be read."""
    try:
        # safe_load reads plain data only (text, numbers, lists, mappings), never objects.
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ProblemError(f"{path}: cannot be read: {error}") from None


def checked_section(
    section: Any, where: str, required: set[str], optional: frozenset[str] | set[str] = frozenset()
) -> dict[str, Any]:
    """Return a section of the file if it is a mapping holding every required key, and no key
    that is neither required nor optional.

    where names the section in error messages, such as "the llm section".
    """
    if not isinstance(section, dict):
        raise ProblemError(f"{where} must be a mapping of keys to values")
    unknown = sorted(str(key) for key in section if key not in required | optional)
    if unknown:
        raise ProblemError(f"unknown key {unknown[0]!r} in {where}")
    missing = sorted(required - set(section))
    if missing:
        raise ProblemError(f"missing key {missing[0]!r} in {where}")
    return section


def checked_text(section: dict[str, Any], key: str, where: str) -> str:
    """Return the value of a key that must hold some text."""
    value = section[key]
    if not isinstance(value, str) or not value.strip():
        raise ProblemError(f"{key!r} in {where} must be some text")
    return value


def checked_entry_functions(top: dict[str, Any], initial_program: Path) -> tuple[str, ...]:
    """Return the entry functions the problem file names, none if it names none. Raises
    ProblemError for a C++ problem that names some: my-evox cannot find C++ functions, and the
    compile check, which links the program, finds a missing main (D33)."""
    if "entry_functions" not in top:
        return ()
    names = checked_names(top, "entry_functions", "the problem file")
    if language_of(initial_program) == CPP:
        raise ProblemError("a C++ problem names no entry_functions: its programs are linked")
    return names


def checked_names(section: dict[str, Any], key: str, where: str) -> tuple[str, ...]:
    """Return the value of a key that must hold a list of one or more function names."""
    value = section[key]
    names_ok = isinstance(value, list) and value
    if not names_ok or not all(isinstance(name, str) and name.isidentifier() for name in value):
        message = f"{key!r} in {where} must be a list of one or more function names, got {value!r}"
        raise ProblemError(message)
    return tuple(value)


def checked_packages(section: dict[str, Any], key: str, where: str) -> tuple[str, ...]:
    """Return the value of a key that must hold a list of package names, maybe empty."""
    value = section[key]
    if not isinstance(value, list) or not all(isinstance(name, str) and name for name in value):
        raise ProblemError(f"{key!r} in {where} must be a list of package names, got {value!r}")
    return tuple(value)


def checked_flag(section: dict[str, Any], key: str, where: str) -> bool:
    """Return the value of a key that must hold true or false."""
    value = section[key]
    if not isinstance(value, bool):
        raise ProblemError(f"{key!r} in {where} must be true or false, got {value!r}")
    return value


def checked_choice(section: dict[str, Any], key: str, choices: tuple[str, ...], where: str) -> str:
    """Return the value of a key that must hold one of choices."""
    value = section[key]
    if value not in choices:
        allowed = " or ".join(choices)
        raise ProblemError(f"{key!r} in {where} must be {allowed}, got {value!r}")
    return str(value)


def checked_key_variable(section: dict[str, Any], key: str, where: str) -> str:
    """Return the name of the environment variable a key is written as, such as ${API_KEY}.

    Anything else is refused, so that no API key is ever written in a problem file (D45).
    """
    value = section[key]
    match = KEY_VARIABLE_PATTERN.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        message = (
            f"{key!r} in {where} must name an environment variable, as ${{VARIABLE}}; "
            "the key itself is never written in the file"
        )
        raise ProblemError(message)
    return match.group(1)


def checked_positive_integer(section: dict[str, Any], key: str, where: str) -> int:
    """Return the value of a key that must hold a whole number of at least 1."""
    value = section[key]
    # bool is a kind of int in Python, but "yes" is no count.
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        message = f"{key!r} in {where} must be a whole number of at least 1, got {value!r}"
        raise ProblemError(message)
    return value


def checked_positive_number(section: dict[str, Any], key: str, where: str) -> float:
    """Return the value of a key that must hold a number above 0."""
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0:
        raise ProblemError(f"{key!r} in {where} must be a number above 0, got {value!r}")
    return float(value)


def checked_number_at_least_zero(section: dict[str, Any], key: str, where: str) -> float:
    """Return the value of a key that must hold a number of 0 or more."""
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, int | float) or not value >= 0:
        raise ProblemError(f"{key!r} in {where} must be a number of 0 or more, got {value!r}")
    return float(value)
