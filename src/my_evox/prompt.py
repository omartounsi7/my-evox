"""The Prompt record: the messages sent to an LLM, for solutions and strategies alike."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Prompt:
    """The messages of one LLM call: a system message, the conversation's earlier turns if it
    has any, and the user message to answer."""

    # Who the model is, what the task is and how to reply: the same for every call of a kind
    system: str
    # What to do this time
    user: str
    # The conversation's earlier turns, oldest first, each a user message and the model's reply
    # to it; none for a first call. A strategy's repair continues its conversation (D34).
    earlier: tuple[tuple[str, str], ...] = ()

    def followed_by(self, reply: str, user: str) -> "Prompt":
        """Return the prompt that continues this conversation: reply answered this prompt's
        user message, and user is the next one."""
        return Prompt(self.system, user, (*self.earlier, (self.user, reply)))
