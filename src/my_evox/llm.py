"""The LLM classes: send a prompt to a language model and return its reply, with what it cost.

Every model is reached through the OpenAI-compatible interface that Ollama and most cloud
providers offer, Anthropic's included. Each of the two roles (D5), solution and strategy, has an
ensemble of one model or more, as in my-evolve (ME-D31 to ME-D34): each call draws one, in
proportion to its weight. A model failing too many calls in a row is dropped for the rest of the
run, the others' weights rescaled; a role left without a model cannot go on (D39).

A model's API key, if it needs one, is read from the environment variable the problem file
names. OpenAI's reasoning models get their token limit as max_completion_tokens, and a reasoning
effort if one is set; the others get max_tokens.
"""

import os
import random
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import openai

from my_evox.problem import ModelSettings
from my_evox.prompt import Prompt

# Sent as the API key when none is needed: local servers such as Ollama ignore it, but the
# openai package needs one
PLACEHOLDER_API_KEY = "no-key-needed"
# Prices are given in dollars per million tokens
TOKENS_PER_PRICE_UNIT = 1_000_000
# The request every model gets before the first iteration, to check that it answers (D39)
CHECK_PROMPT = Prompt(system="You are a helpful assistant.", user="Reply with the word OK.")


@dataclass(frozen=True)
class LLMReply:
    """A model's reply to a prompt, and what it took."""

    # The reply's text
    text: str
    # The model that wrote it
    model: str
    # The tokens of the prompt and of the reply, as the server counted them (0 if it did not)
    input_tokens: int
    output_tokens: int
    # How long the call took, in seconds
    duration: float


class LLMError(Exception):
    """Raised when a model gave no usable reply; the message names the model and says why."""


class MissingKeyError(ValueError):
    """Raised when the environment variable that should hold a model's API key is not set."""


class NoModelLeft(Exception):
    """Raised when every model of a role has been dropped after failing too often in a row."""


class LLM(ABC):
    """What every LLM must be able to do: answer a prompt, and say what an answer cost."""

    def __init__(
        self, name: str, price_input: float | None = None, price_output: float | None = None
    ) -> None:
        # The model's name, as its server knows it
        self.name: str = name
        # Dollars per million tokens of prompt and of reply; None when unknown (D6)
        self.price_input: float | None = price_input
        self.price_output: float | None = price_output

    @abstractmethod
    def complete(self, prompt: Prompt) -> LLMReply:
        """Return the model's reply. Raises LLMError if there is none."""

    def cost(self, reply: LLMReply) -> float | None:
        """Return what the reply cost, in dollars; None when the prices are not known."""
        if self.price_input is None or self.price_output is None:
            return None
        spent = reply.input_tokens * self.price_input + reply.output_tokens * self.price_output
        return spent / TOKENS_PER_PRICE_UNIT


class OpenAICompatibleLLM(LLM):
    """A model reached through the OpenAI-compatible interface, such as Anthropic's."""

    def __init__(self, settings: ModelSettings) -> None:
        """Prepare to talk to the model. Nothing is sent yet.

        Raises MissingKeyError if the variable that should hold the model's key is not set.
        """
        super().__init__(settings.name, settings.price_input, settings.price_output)
        # How to ask this model
        self.settings: ModelSettings = settings
        # The openai package retries a failed request twice, waiting a little longer each time.
        self.client: openai.OpenAI = openai.OpenAI(
            base_url=settings.api_base, api_key=api_key(settings), timeout=settings.timeout
        )

    def generation_settings(self) -> dict[str, Any]:
        """Return the settings sent with every request: the token limit, under the name the
        model takes, and a reasoning model's effort if one is set."""
        if not self.settings.reasoning:
            return {"max_tokens": self.settings.max_tokens}
        sent: dict[str, Any] = {"max_completion_tokens": self.settings.max_tokens}
        if self.settings.reasoning_effort is not None:
            sent["reasoning_effort"] = self.settings.reasoning_effort
        return sent

    def complete(self, prompt: Prompt) -> LLMReply:
        """Send the system and user messages and return the reply, with its tokens and time.

        Raises LLMError if the request fails after its retries, or if the reply is empty.
        """
        started = time.monotonic()
        try:
            response = self.client.chat.completions.create(
                model=self.name,
                messages=conversation(prompt),  # type: ignore[arg-type]
                **self.generation_settings(),
            )
        except openai.OpenAIError as error:
            raise LLMError(f"{self.name}: {type(error).__name__}: {error}") from error
        text = response.choices[0].message.content if response.choices else None
        if not text:
            # A reasoning model can spend its whole token limit thinking: finish_reason "length"
            ended = response.choices[0].finish_reason if response.choices else None
            raise LLMError(f"{self.name}: the reply is empty (finish_reason: {ended})")
        usage = response.usage
        return LLMReply(
            text=text,
            model=self.name,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            duration=time.monotonic() - started,
        )


class Ensemble:
    """The models of one role, each drawn in proportion to its weight (ME-D31, ME-D34).

    Only the main thread uses it, so its counts need no locking. The run's random generator is
    passed to draw, so that every draw of the run comes from it (D44).
    """

    def __init__(
        self, models: Sequence[LLM], weights: Sequence[float] | None = None, max_failures: int = 3
    ) -> None:
        """Gather the models, equally weighted unless weights are given; a model failing
        max_failures calls in a row will be dropped."""
        weights = weights if weights is not None else [1.0] * len(models)
        if len(models) != len(weights) or not models:
            raise ValueError("an ensemble needs one model or more, and one weight per model")
        # The models, in the problem file's order
        self.models: list[LLM] = list(models)
        # Each model's weight, by name
        self.weights: dict[str, float] = {
            model.name: weight for model, weight in zip(models, weights, strict=True)
        }
        # The names of the models still in use
        self.active: list[str] = [model.name for model in models]
        # Each model's failures since its last success
        self.failures_in_a_row: dict[str, int] = {model.name: 0 for model in models}
        # How many failures in a row drop a model
        self.max_failures: int = max_failures

    @classmethod
    def from_settings(cls, models: Sequence[ModelSettings], max_failures: int) -> "Ensemble":
        """Return the ensemble of a role's models. Raises MissingKeyError if a model's key is
        not in its variable."""
        llms = [OpenAICompatibleLLM(model) for model in models]
        return cls(llms, [model.weight for model in models], max_failures)

    def draw(self, rng: random.Random) -> LLM:
        """Draw one active model, in proportion to the active models' weights: dropping a model
        thus rescales the others'. Raises NoModelLeft if every model has been dropped."""
        if not self.active:
            raise NoModelLeft(f"every model failed {self.max_failures} calls in a row")
        weights = [self.weights[name] for name in self.active]
        name = rng.choices(self.active, weights=weights)[0]
        return next(model for model in self.models if model.name == name)

    def record_success(self, name: str) -> None:
        """Note that a model replied: its count of failures in a row starts again."""
        self.failures_in_a_row[name] = 0

    def record_failure(self, name: str) -> None:
        """Note that a model gave no reply; drop it once it has failed too often in a row."""
        self.failures_in_a_row[name] += 1
        if self.failures_in_a_row[name] >= self.max_failures and name in self.active:
            self.active.remove(name)


def conversation(prompt: Prompt) -> list[dict[str, str]]:
    """Return a prompt's messages as the OpenAI-compatible interface takes them: the system
    message, each earlier turn's user message and reply, then the user message."""
    messages = [{"role": "system", "content": prompt.system}]
    for user, reply in prompt.earlier:
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": reply})
    messages.append({"role": "user", "content": prompt.user})
    return messages


def api_key(settings: ModelSettings) -> str:
    """Return the model's API key, read from its environment variable, or the placeholder.

    Raises MissingKeyError if the problem file names a variable that is not set.
    """
    if settings.api_key_env is None:
        return PLACEHOLDER_API_KEY
    key = os.environ.get(settings.api_key_env, "")
    if not key:
        raise MissingKeyError(
            f"the API key of {settings.name} should be in the environment variable "
            f"{settings.api_key_env}, which is not set"
        )
    return key
