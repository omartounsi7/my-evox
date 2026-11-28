"""The strategy worker: holds one strategy, and answers the run's messages (D10, D11).

Run as `python -m my_evox.strategy_worker`. The run sends the strategy's code in a load message,
then one message at a time (see strategy_protocol): each child to observe, and each request to
select, with the run's and the strategy's facts. The worker keeps its own copy of the population,
built from the children it observes, and computes the view from it (view.py), as the run
computes its own: the run sends each child once, never the whole population.

The worker keeps standard input and output for the messages. The strategy gets an empty
standard input, and its standard output goes to standard error, so that nothing it reads or
prints can disturb the messages.

It imports nothing outside Python's standard library and my_evox's own modules that need
nothing more, so that it runs in an image holding Python alone.
"""

import os
import random
import sys
import traceback
from typing import IO

from my_evox.records import Solution
from my_evox.store import Store
from my_evox.strategy_loader import LoadedStrategy, StrategyError, load_strategy
from my_evox.strategy_protocol import Message, receive, selection_message, send
from my_evox.view import RunFacts, StrategyFacts, child_in_view


def serve(requests: IO[str], answers: IO[str]) -> None:
    """Load the strategy sent first, then answer every message until the run closes the stream."""
    message = receive(requests)
    if message is None or message.get("type") != "load":
        raise SystemExit("the first message must be a load message")
    try:
        strategy = load_strategy(message["code"], random.Random(message["seed"]))
    except StrategyError as error:
        send(answers, {"type": "load_failed", "error": str(error)})
        return
    send(answers, {"type": "loaded"})
    population = Store()
    while (message := receive(requests)) is not None:
        send(answers, answer(strategy, population, message))


def answer(strategy: LoadedStrategy, population: Store, message: Message) -> Message:
    """Carry out an observe or a select message, and return the answer to send."""
    try:
        if message.get("type") == "observe":
            population.add(Solution.from_dict(message["child"]))
            strategy.observe(child_in_view(population.all()))
            return {"type": "observed"}
        if message.get("type") == "select":
            run, facts = RunFacts(**message["run"]), StrategyFacts(**message["strategy"])
            return selection_message(strategy.select(population.view(run, facts)))
        return {"type": "raised", "error": f"unknown message {message.get('type')!r}"}
    except StrategyError as error:
        return {"type": "raised", "error": str(error), "traceback": cause_traceback(error)}


def cause_traceback(error: StrategyError) -> str:
    """Return the traceback of the strategy's own exception behind error, from the strategy's
    first frame on; empty if there is none."""
    cause = error.__cause__
    if cause is None or cause.__traceback__ is None:
        return ""
    # The first frame is the loader's line that called the strategy.
    trace = cause.__traceback__.tb_next
    return "".join(traceback.format_exception(type(cause), cause, trace))


def main() -> None:
    """Keep standard input and output for the messages, then serve."""
    # Private copies of the two streams, for the messages only.
    requests = os.fdopen(os.dup(0), "r", encoding="utf-8")
    answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
    # The strategy reads an empty input, and what it prints goes to standard error.
    empty_input = os.open(os.devnull, os.O_RDONLY)
    os.dup2(empty_input, 0)
    os.close(empty_input)
    os.dup2(2, 1)
    serve(requests, answers)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
