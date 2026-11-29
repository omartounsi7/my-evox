"""The strategy writer, basic: reads the strategy model's reply when it writes a new strategy.

The reply has three parts, in Appendix B's format: an analysis between <ANALYSIS> tags, a
direction between <DIRECTION> tags, then the class EvolvedSearchStrategy in a fenced code
block. In D4's ablations, where strategies write no direction, it has only the first and the
last. The loop asks the model, so that the call is recorded like every other. The reply's
direction and code are then held to their length limits (D13, D32), before any of its code runs.
A strategy that fails a check is sent back to the strategy model by the loop, in the same
conversation, with the error (D34).
"""

from dataclasses import dataclass

from my_evox.replies import extract_tagged, find_code_block, text_after
from my_evox.strategy_loader import StrategyError


@dataclass(frozen=True)
class StrategyReply:
    """The three parts of the strategy model's reply."""

    # Its analysis of the run: what has worked, what has not, what could
    analysis: str
    # What the solution model should pursue while the strategy is active (D13); None when
    # strategies write none (D4)
    direction: str | None
    # The code of the class EvolvedSearchStrategy
    code: str


def parse_strategy_reply(reply: str, with_direction: bool = True) -> StrategyReply:
    """Return the analysis, the direction and the code of a reply; without a direction, when
    strategies write none (D4), the analysis and the code. Raises StrategyError if a part is
    missing or empty."""
    analysis = extract_tagged(reply, "ANALYSIS")
    if not analysis:
        raise StrategyError("the reply has no <ANALYSIS> section, or an empty one")
    if not with_direction:
        code = find_code_block(text_after(reply, "</ANALYSIS>"))
        if code is None:
            raise StrategyError("the reply has no code block after its <ANALYSIS> section")
        return StrategyReply(analysis, None, code)
    direction = extract_tagged(reply, "DIRECTION")
    if not direction:
        raise StrategyError("the reply has no <DIRECTION> section, or an empty one")
    # The code is looked for after the direction, so that code quoted in the analysis is not
    # taken for the strategy.
    code = find_code_block(text_after(reply, "</DIRECTION>"))
    if code is None:
        raise StrategyError("the reply has no code block after its <DIRECTION> section")
    return StrategyReply(analysis, direction, code)


def check_lengths(reply: StrategyReply, direction_cap: int, max_code_chars: int) -> None:
    """Raise StrategyError if the reply's direction is over its cap, or its code over its
    length limit, both in characters."""
    if reply.direction is not None and len(reply.direction) > direction_cap:
        raise StrategyError(
            f"the direction has {len(reply.direction)} characters, more than its cap of "
            f"{direction_cap}"
        )
    if len(reply.code) > max_code_chars:
        raise StrategyError(
            f"the code has {len(reply.code)} characters, more than the limit of {max_code_chars}"
        )
