"""Tests of the run's records: Result, Solution and StrategyRecord."""

import json
import unittest

from my_evox.records import Result, Solution, Status, StrategyRecord, format_score, new_id


def child_solution() -> Solution:
    """Return a solution an LLM wrote, with every field set."""
    return Solution(
        id=new_id(),
        code="def solve():\n    return 3\n",
        result=Result.ok(0.3, metrics={"validity": 1.0}),
        parent_id=new_id(),
        iteration=7,
        strategy_id=new_id(),
        change="free",
    )


class ResultTest(unittest.TestCase):
    def test_only_an_ok_result_has_a_score(self) -> None:
        """Every combination that contradicts itself is refused."""
        with self.assertRaises(ValueError):
            Result(Status.OK)
        with self.assertRaises(ValueError):
            Result(Status.OK, score=0.5, error="it broke")
        with self.assertRaises(ValueError):
            Result(Status.FAILED, score=0.5, error="it broke")
        with self.assertRaises(ValueError):
            Result(Status.INVALID)

    def test_only_an_ok_result_works(self) -> None:
        self.assertTrue(Result.ok(0.0).works)
        for status in (Status.FAILED, Status.INVALID, Status.TIMEOUT, Status.ERROR):
            self.assertFalse(Result.failure(status, "it broke").works)

    def test_round_trip(self) -> None:
        for result in (Result.ok(0.5, {"n": 1.0}), Result.failure(Status.TIMEOUT, "too slow")):
            self.assertEqual(Result.from_dict(result.to_dict()), result)

    def test_the_status_is_saved_by_its_name(self) -> None:
        self.assertEqual(Result.failure(Status.INVALID, "overlap").to_dict()["status"], "invalid")


class SolutionTest(unittest.TestCase):
    def test_round_trip_through_json(self) -> None:
        """What to_dict writes, once through JSON, rebuilds the same solution."""
        solution = child_solution()
        line = json.dumps(solution.to_dict())
        self.assertEqual(Solution.from_dict(json.loads(line)), solution)

    def test_the_initial_program_round_trips(self) -> None:
        """The initial program has no parent, strategy or change: None survives the trip."""
        initial = Solution(new_id(), "code", Result.ok(1.0), None, 0, None, None)
        self.assertEqual(Solution.from_dict(initial.to_dict()), initial)

    def test_a_missing_key_is_named(self) -> None:
        data = child_solution().to_dict()
        del data["parent_id"]
        with self.assertRaisesRegex(ValueError, "parent_id"):
            Solution.from_dict(data)

    def test_score_is_the_result_score(self) -> None:
        self.assertEqual(child_solution().score, 0.3)

    def test_ids_are_unique(self) -> None:
        self.assertNotEqual(new_id(), new_id())


class StrategyRecordTest(unittest.TestCase):
    def test_round_trip_through_json_with_every_field_set(self) -> None:
        record = StrategyRecord(
            id=new_id(),
            number=2,
            status="retired",
            code="class EvolvedSearchStrategy: ...\n",
            direction="Explore.",
            analysis="It stagnated.",
            score=0.25,
            reason="stagnated",
            strikes=1,
            attempt=2,
            parent_id=new_id(),
            inspiration_ids=(new_id(), new_id()),
            call=7,
            first_iteration=4,
            last_iteration=9,
            children=({"id": new_id(), "gain": None, "record": False},),
            champion={"id": new_id(), "score": 0.5, "new_best": False},
            score_history=((4, None), (5, 0.25)),
            start_state={"budget_used": 0.1},
            end_state={"budget_used": 0.2},
        )
        line = json.dumps(record.to_dict())
        self.assertEqual(StrategyRecord.from_dict(json.loads(line)), record)

    def test_a_missing_key_is_named(self) -> None:
        data = StrategyRecord(new_id(), 0, "active", "code", None, None).to_dict()
        del data["champion"]
        with self.assertRaisesRegex(ValueError, "champion"):
            StrategyRecord.from_dict(data)


class FormatScoreTest(unittest.TestCase):
    def test_six_decimals_or_none(self) -> None:
        self.assertEqual(format_score(2.5), "2.500000")
        self.assertEqual(format_score(None), "none")


if __name__ == "__main__":
    unittest.main()
