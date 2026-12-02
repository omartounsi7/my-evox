"""Tests of diffs: reading SEARCH/REPLACE changes from a reply, and applying them in order."""

import unittest

from my_evox.diffs import DiffError, apply_changes, extract_changes

PARENT = "def solve():\n    a = 1\n    b = 2\n    return a + b\n"


def change(search: str, replace: str) -> str:
    """Return one change in the reply format."""
    return f"<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE\n"


class ExtractChangesTest(unittest.TestCase):
    def test_the_changes_in_order_with_text_around_them(self) -> None:
        reply = "First:\n" + change("a = 1", "a = 3") + "Then:\n" + change("b = 2", "b = 4")
        self.assertEqual(extract_changes(reply), [("a = 1", "a = 3"), ("b = 2", "b = 4")])

    def test_a_reply_without_a_change(self) -> None:
        self.assertEqual(extract_changes("```python\nx = 1\n```"), [])


class ApplyChangesTest(unittest.TestCase):
    def test_one_change_keeps_the_indentation_it_gives(self) -> None:
        changed = apply_changes(PARENT, extract_changes(change("    a = 1", "    a = 10")))
        self.assertEqual(changed, PARENT.replace("a = 1", "a = 10"))

    def test_several_changes_and_several_lines(self) -> None:
        first = change("    a = 1\n    b = 2", "    a = 5")
        second = change("    return a + b", "    return a * 2")
        changed = apply_changes(PARENT, extract_changes(first + second))
        self.assertEqual(changed, "def solve():\n    a = 5\n    return a * 2\n")

    def test_changes_apply_in_order_each_to_what_the_last_left(self) -> None:
        """The second change finds the text the first one wrote."""
        reply = change("    a = 1", "    a = 7") + change("    a = 7", "    a = 8")
        changed = apply_changes(PARENT, extract_changes(reply))
        self.assertEqual(changed, PARENT.replace("a = 1", "a = 8"))

    def test_only_the_first_occurrence_is_replaced(self) -> None:
        code = "x = 0\nx = 0\n"
        self.assertEqual(apply_changes(code, [("x = 0", "x = 1")]), "x = 1\nx = 0\n")

    def test_a_search_text_not_found_is_named(self) -> None:
        reply = change("    a = 1", "    a = 3") + change("    c = 9", "    c = 0")
        with self.assertRaisesRegex(DiffError, "change 2 of 2 does not apply: .*'c = 9'"):
            apply_changes(PARENT, extract_changes(reply))

    def test_a_search_text_must_match_whole_lines(self) -> None:
        """skydiscover's rule: the lines must be equal, indentation included."""
        with self.assertRaisesRegex(DiffError, "does not apply"):
            apply_changes(PARENT, [("a = 1", "a = 3")])

    def test_blank_space_at_the_ends_of_lines_does_not_matter(self) -> None:
        """Lines of the parent ending with spaces, as a fifth of ALE-Agent's do, match a
        SEARCH text without them, and the other way round; the REPLACE text is used as it is."""
        code = "int a = 1; \n  \nint b = 2;\n"
        changed = apply_changes(code, [("int a = 1;\n\nint b = 2;  ", "int a = 3;\nint b = 2;")])
        self.assertEqual(changed, "int a = 3;\nint b = 2;\n")

    def test_any_indentation_matches_where_it_means_nothing(self) -> None:
        """C++: a SEARCH line written without its indentation, as Haiku wrote 7 of Milestone
        7's, still matches; Python's indentation must match."""
        code = "int main() {\n    double cool_rate = 0.9999; \n}\n"
        change = [("double cool_rate = 0.9999;", "    double cool_rate = 0.999;")]
        expected = "int main() {\n    double cool_rate = 0.999;\n}\n"
        self.assertEqual(apply_changes(code, change, any_indentation=True), expected)
        with self.assertRaisesRegex(DiffError, "but with other indentation"):
            apply_changes(code, change)

    def test_the_error_says_why_a_search_text_was_not_found(self) -> None:
        """Milestone 2's misses: other indentation, another solution's code, or neither."""
        with self.assertRaisesRegex(DiffError, "is in the parent, but with other indentation"):
            apply_changes(PARENT, [("        a = 1", "    a = 3")])
        others = {"Solution 1": "x = 1\n", "Solution 2": "def other():\n    c = 9\n"}
        with self.assertRaisesRegex(DiffError, "is in Solution 2, not in the parent"):
            apply_changes(PARENT, [("    c = 9", "    c = 0")], others)
        with self.assertRaisesRegex(DiffError, "'zz = 1' is not in the parent: copy it exactly"):
            apply_changes(PARENT, [("zz = 1", "zz = 2")], others)

    def test_no_change_and_an_empty_search_text_are_refused(self) -> None:
        with self.assertRaisesRegex(DiffError, "no SEARCH/REPLACE change"):
            apply_changes(PARENT, [])
        with self.assertRaisesRegex(DiffError, "change 1 of 1 has an empty SEARCH text"):
            apply_changes(PARENT, [("", "x = 1")])


if __name__ == "__main__":
    unittest.main()
