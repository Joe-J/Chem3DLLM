import unittest

from evaluation_selection import select_rows


class SelectionTests(unittest.TestCase):
    def test_paired_and_order_independent(self):
        rows = [{"id": i, "representation": "rcmt"} for i in range(100)]
        other = [{"id": i, "representation": "sdf"} for i in reversed(range(100))]
        a = select_rows(rows, "validation", 20)
        b = select_rows(other, "validation", 20)
        self.assertEqual([r["id"] for r in a], [r["id"] for r in b])
        self.assertEqual(len(a), 20)

    def test_test_split_cannot_be_subset(self):
        with self.assertRaises(ValueError):
            select_rows([{"id": 1}], "test", 1)

    def test_approved_test1000(self):
        rows = [{"id": i} for i in range(13000)]
        a = select_rows(rows, "test", 1000)
        b = select_rows(list(reversed(rows)), "test", 1000)
        self.assertEqual(a, b)
        self.assertEqual(len({r["id"] for r in a}), 1000)
        self.assertNotEqual(a, select_rows(rows, "validation", 1000))

    def test_bad_inputs(self):
        for rows, limit in (([], None), ([{"id": 1}] * 2, None),
                            ([{"id": 1}], 0), ([{"id": 1}], 2)):
            with self.assertRaises(ValueError):
                select_rows(rows, "validation", limit)

    def test_full_split_preserves_order(self):
        rows = [{"id": 2}, {"id": 1}]
        self.assertEqual(select_rows(rows), rows)


if __name__ == "__main__":
    unittest.main()
