"""Engineering checks on the frozen EURUSD evaluator. No optimization or orders."""
import math
import unittest
from collections import Counter
from types import MappingProxyType

from fixed_matcher import Book, P80, audit


class FixedBookTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.book = Book.january()

    def test_constants(self):
        self.assertEqual(len(self.book.limits), 373)
        self.assertEqual(sum(v is not None for v in self.book.limits.values()), 128)
        self.assertEqual(Counter(x[0] for x in self.book.rules), {-1: 100, 1: 100})

    def test_cut_is_strict_and_symmetric(self):
        up = math.nextafter(P80, math.inf)
        for side in (-1, 1):
            rules = ((side, 0, 6, 12),)
            for weight, expected in ((P80, 0), (up, side)):
                book = Book(rules, (weight,), MappingProxyType({}))
                self.assertEqual(book.vote_for((0,)).side, expected)

    def test_bad_ids(self):
        for bad in ((-1,), (0, 0), (200,)):
            with self.assertRaises(ValueError):
                self.book.vote_for(bad)

    def test_boolean_and_tie(self):
        book = Book(((1, 0, 6, 12), (-1, 0, 6, 18)), (2, 2), MappingProxyType({}))
        self.assertEqual(book.match({0, 6}).active, ())
        self.assertEqual(book.match({0, 6, 12}).side, 1)
        self.assertEqual(book.match({0, 6, 12, 18}).side, 0)

    def test_comparators(self):
        # Standalone unit boundaries, including native-bar change sign.
        for kind, v, r, fails, dr in ((0, 0.25, 0, 0.24, 0), (1, 0.25, 0, 0.26, 0),
                                      (2, 1, 0, 0, 0), (3, -1, 0, 0, 0),
                                      (4, -1, 1, -1, 0), (5, 1, -1, 1, 0)):
            book = Book(((1, kind, 8, 14),), (2,),
                        MappingProxyType({kind: 0.25 if kind < 2 else None, 8: None, 14: None}))
            obs = {0: (v, r), 1: (1, 0), 2: (1, 0)}
            self.assertEqual(book.decide(obs).side, 1)
            obs[0] = (fails, dr)
            self.assertEqual(book.decide(obs).side, 0)
            obs[0] = (math.nan, r)
            self.assertEqual(book.decide(obs).side, 0)
            del obs[0]
            with self.assertRaises(KeyError):
                book.decide(obs)

    def test_export_reconciliation(self):
        result = audit()
        self.assertEqual(len(result), 107)
        counts = sum(result.values(), Counter())
        self.assertEqual(counts, Counter(scheduled=30251, abstain=25534,
                                         right=2164, wrong=2116, timeout=431, ambiguous=6))


if __name__ == "__main__":
    unittest.main()
