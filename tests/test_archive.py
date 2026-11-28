"""Tests of the archive of deployed strategies (D26), and of its draws (D27, D28)."""

import math
import random
import unittest
from collections import Counter
from dataclasses import replace

from my_evox.archive import Archive
from my_evox.records import StrategyRecord, new_id

# Enough draws for frequencies within about 0.02 of their probabilities
DRAWS = 4000


def deployed(number: int, score: float | None = None, record: bool = False) -> StrategyRecord:
    """Return strategy number, deployed, with this score J, and one child, a record or not."""
    child = {"id": new_id(), "gain": score, "record": record}
    entry = StrategyRecord(new_id(), number, "active", "code", "A direction.", None, score=score)
    return replace(entry, children=(child,))


def archive_of(*entries: StrategyRecord) -> Archive:
    """Return an archive holding these entries, in this order."""
    archive = Archive()
    for entry in entries:
        archive.put(entry)
    return archive


class ArchiveTest(unittest.TestCase):
    def test_an_entry_is_replaced_by_its_current_state_in_its_place(self) -> None:
        archive = Archive()
        first, second = deployed(0), deployed(1)
        archive.put(first)
        archive.put(second)
        retired = replace(first, status="retired", reason="stagnated", score=0.3)
        archive.put(retired)
        self.assertEqual(archive.entries(), [retired, second])

    def test_a_rejected_strategy_is_no_entry(self) -> None:
        rejected = replace(deployed(2), status="rejected", error="no class")
        with self.assertRaisesRegex(ValueError, "strategy 2 was rejected"):
            Archive().put(rejected)

    def test_candidates_by_rank_the_built_ins_left_out_once_a_strategy_is_written(self) -> None:
        """D27: the initial strategy's J of 0.9 outranks the others', and is never drawn. Those
        with a record rank by J; those without one after them, the newest first, whatever
        their J (Milestone 4: noise of 2.6e-8 against 0)."""
        initial = deployed(0, 0.9, record=True)
        self.assertEqual(archive_of(initial).candidates(), [initial])
        low, high = deployed(1, 0.05, record=True), deployed(2, 0.3, record=True)
        noise, failing = deployed(3, 2.6e-8), deployed(4, None)
        archive = archive_of(initial, low, high, noise, failing)
        self.assertEqual(archive.candidates(), [high, low, failing, noise])


class DrawTest(unittest.TestCase):
    """D27, D28: three generated strategies ranked 0, 1 and 2, and the initial one."""

    def setUp(self) -> None:
        self.initial = deployed(0, 0.9)
        scores = (0.3, 0.2, 0.1)
        self.best, self.middle, self.ended = (
            deployed(number, score, record=True) for number, score in enumerate(scores, start=1)
        )
        self.archive = archive_of(self.initial, self.best, self.middle, self.ended)
        self.rng = random.Random(4)

    def draws(self, temperature: float = 1.0) -> list[tuple[StrategyRecord, list[StrategyRecord]]]:
        """Return DRAWS draws of the parent and the others, the worst strategy having ended."""
        ended = replace(self.ended, reason="stagnated")
        return [self.archive.draw_origins(ended, self.rng, temperature) for _ in range(DRAWS)]

    def test_the_parent_drawn_with_p_proportional_to_exp_minus_rank(self) -> None:
        counts = Counter(parent.number for parent, _ in self.draws())
        total = 1 + math.exp(-1) + math.exp(-2)
        for number, rank in [(1, 0), (2, 1), (3, 2)]:
            with self.subTest(number=number):
                self.assertAlmostEqual(counts[number] / DRAWS, math.exp(-rank) / total, delta=0.02)
        self.assertEqual(counts[0], 0)

    def test_a_higher_temperature_draws_more_evenly(self) -> None:
        counts = Counter(parent.number for parent, _ in self.draws(temperature=100.0))
        for number in (1, 2, 3):
            self.assertAlmostEqual(counts[number] / DRAWS, 1 / 3, delta=0.03)

    def test_the_strategy_that_just_ended_is_shown_whenever_it_is_not_the_parent(self) -> None:
        for parent, others in self.draws():
            ids = [other.id for other in others]
            self.assertNotIn(parent.id, ids)
            self.assertEqual((len(ids), len(set(ids))), (2, 2))
            if parent.id == self.ended.id:
                self.assertEqual(parent.reason, "stagnated")
            else:
                self.assertEqual((others[0].id, others[0].reason), (self.ended.id, "stagnated"))
            self.assertNotIn(self.initial.id, ids)

    def test_fewer_are_shown_when_the_archive_is_small(self) -> None:
        """The first replacement revises the initial strategy, and shows no other; the second
        revises the first strategy, and shows no other either: the initial one is left out."""
        initial = deployed(0, 0.9)
        first = self.archive_draw(archive_of(initial), initial)
        self.assertEqual((first[0].id, first[1]), (initial.id, []))
        written = deployed(1, 0.1)
        second = self.archive_draw(archive_of(initial, written), written)
        self.assertEqual((second[0].id, second[1]), (written.id, []))

    def archive_draw(
        self, archive: Archive, ended: StrategyRecord
    ) -> tuple[StrategyRecord, list[StrategyRecord]]:
        """Return one draw from archive, ended having stagnated."""
        return archive.draw_origins(replace(ended, reason="stagnated"), self.rng, 1.0)


if __name__ == "__main__":
    unittest.main()
