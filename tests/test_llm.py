"""Tests of the LLMs: a model's API key and what it sends, and the ensemble of a role. No request
leaves the machine: the client's create method is replaced by one that records its arguments."""

import os
import random
import unittest
from dataclasses import replace
from typing import Any
from unittest import mock

from fakes import FakeLLM

from my_evox.llm import (
    PLACEHOLDER_API_KEY,
    Ensemble,
    LLMError,
    LLMReply,
    MissingKeyError,
    NoModelLeft,
    OpenAICompatibleLLM,
)
from my_evox.problem import ModelSettings
from my_evox.prompt import Prompt

# The variable the tests' settings name; never a real key's variable
KEY_VARIABLE = "MY_EVOX_TEST_API_KEY"

# A model on an address nothing listens to, with Haiku's prices
SETTINGS = ModelSettings("test-model", "http://localhost:1/v1", price_input=0.1, price_output=0.5)


def reply_with(text: str | None, finish_reason: str = "stop") -> Any:
    """Return an object shaped like the openai package's reply holding text, from a prompt of
    1,000 tokens and with 200 tokens of its own."""
    message = mock.Mock(content=text)
    usage = mock.Mock(prompt_tokens=1000, completion_tokens=200)
    choice = mock.Mock(message=message, finish_reason=finish_reason)
    return mock.Mock(choices=[choice], usage=usage)


class ApiKeyTest(unittest.TestCase):
    def test_without_a_variable_the_placeholder_is_sent(self) -> None:
        model = OpenAICompatibleLLM(SETTINGS)
        self.assertEqual(model.client.api_key, PLACEHOLDER_API_KEY)

    def test_the_key_comes_from_the_named_variable(self) -> None:
        with mock.patch.dict(os.environ, {KEY_VARIABLE: "secret"}):
            model = OpenAICompatibleLLM(replace(SETTINGS, api_key_env=KEY_VARIABLE))
        self.assertEqual(model.client.api_key, "secret")

    def test_a_variable_that_is_not_set_is_refused(self) -> None:
        with mock.patch.dict(os.environ, {KEY_VARIABLE: ""}):
            with self.assertRaisesRegex(MissingKeyError, KEY_VARIABLE):
                OpenAICompatibleLLM(replace(SETTINGS, api_key_env=KEY_VARIABLE))


class RequestTest(unittest.TestCase):
    def ask(self, settings: ModelSettings, reply: Any) -> tuple[LLMReply, dict[str, Any]]:
        """Ask a model with create replaced; return the reply and the arguments create got."""
        model = OpenAICompatibleLLM(settings)
        with mock.patch.object(
            model.client.chat.completions, "create", return_value=reply
        ) as create:
            answer = model.complete(Prompt(system="s", user="u"))
        return answer, dict(create.call_args.kwargs)

    def test_a_model_gets_its_token_limit_and_its_messages(self) -> None:
        answer, arguments = self.ask(replace(SETTINGS, max_tokens=16000), reply_with("hi"))
        self.assertEqual(answer.text, "hi")
        self.assertEqual(arguments["max_tokens"], 16000)
        self.assertEqual(arguments["messages"][0], {"role": "system", "content": "s"})
        self.assertNotIn("reasoning_effort", arguments)
        self.assertNotIn("max_completion_tokens", arguments)

    def test_a_reasoning_model_gets_max_completion_tokens_and_its_effort(self) -> None:
        settings = replace(SETTINGS, reasoning=True, reasoning_effort="high")
        _, arguments = self.ask(settings, reply_with("hi"))
        self.assertEqual(arguments["max_completion_tokens"], 32_000)
        self.assertEqual(arguments["reasoning_effort"], "high")
        self.assertNotIn("max_tokens", arguments)

    def test_without_an_effort_the_providers_default_applies(self) -> None:
        _, arguments = self.ask(replace(SETTINGS, reasoning=True), reply_with("hi"))
        self.assertNotIn("reasoning_effort", arguments)

    def test_the_timeout_goes_to_the_client(self) -> None:
        self.assertEqual(OpenAICompatibleLLM(replace(SETTINGS, timeout=42.0)).client.timeout, 42.0)

    def test_the_reply_carries_its_tokens_and_its_cost(self) -> None:
        """1,000 tokens at $0.10 per million, 200 at $0.50: $0.0002."""
        answer, _ = self.ask(SETTINGS, reply_with("hi"))
        self.assertEqual((answer.input_tokens, answer.output_tokens), (1000, 200))
        self.assertAlmostEqual(OpenAICompatibleLLM(SETTINGS).cost(answer) or 0.0, 0.0002)

    def test_no_cost_without_prices(self) -> None:
        model = OpenAICompatibleLLM(replace(SETTINGS, price_input=None))
        self.assertIsNone(model.cost(LLMReply("hi", "test-model", 1000, 200, 0.1)))

    def test_a_conversation_sends_its_earlier_turns_in_order(self) -> None:
        """A strategy's repair (D34): the request, the reply, then the repair message."""
        model = OpenAICompatibleLLM(SETTINGS)
        prompt = Prompt(system="s", user="u1").followed_by("r1", "u2")
        with mock.patch.object(
            model.client.chat.completions, "create", return_value=reply_with("hi")
        ) as create:
            model.complete(prompt)
        roles = [
            (message["role"], message["content"]) for message in create.call_args.kwargs["messages"]
        ]
        expected = [("system", "s"), ("user", "u1"), ("assistant", "r1"), ("user", "u2")]
        self.assertEqual(roles, expected)

    def test_an_empty_reply_is_an_error(self) -> None:
        with self.assertRaisesRegex(LLMError, "the reply is empty"):
            self.ask(SETTINGS, reply_with(None))

    def test_an_empty_reply_says_why_the_server_ended_it(self) -> None:
        """A reasoning model may spend its whole token limit thinking."""
        with self.assertRaisesRegex(LLMError, r"empty \(finish_reason: length\)"):
            self.ask(SETTINGS, reply_with("", "length"))


class EnsembleTest(unittest.TestCase):
    def test_models_are_drawn_in_proportion_to_their_weights(self) -> None:
        heavy, light = FakeLLM([], name="heavy"), FakeLLM([], name="light")
        ensemble = Ensemble([heavy, light], [9.0, 1.0])
        rng = random.Random(1)
        draws = [ensemble.draw(rng).name for _ in range(1000)]
        self.assertGreater(draws.count("heavy"), 850)
        self.assertGreater(draws.count("light"), 50)

    def test_a_model_failing_three_times_in_a_row_is_dropped(self) -> None:
        """A success in between starts its count again; once dropped, the other is drawn."""
        first, second = FakeLLM([], name="first"), FakeLLM([], name="second")
        ensemble = Ensemble([first, second])
        for _ in range(2):
            ensemble.record_failure("first")
        ensemble.record_success("first")
        ensemble.record_failure("first")
        self.assertEqual(ensemble.active, ["first", "second"])
        ensemble.record_failure("first")
        ensemble.record_failure("first")
        self.assertEqual(ensemble.active, ["second"])
        self.assertEqual(ensemble.draw(random.Random(1)).name, "second")

    def test_with_every_model_dropped_none_is_left(self) -> None:
        ensemble = Ensemble([FakeLLM([], name="only")], max_failures=1)
        ensemble.record_failure("only")
        with self.assertRaisesRegex(NoModelLeft, "failed 1 calls in a row"):
            ensemble.draw(random.Random(1))

    def test_an_ensemble_from_the_settings(self) -> None:
        models = [SETTINGS, replace(SETTINGS, name="other", weight=3.0)]
        ensemble = Ensemble.from_settings(models, max_failures=5)
        self.assertEqual([model.name for model in ensemble.models], ["test-model", "other"])
        self.assertEqual((ensemble.weights["other"], ensemble.max_failures), (3.0, 5))


if __name__ == "__main__":
    unittest.main()
