import math
import unittest
from evolve import Pool, closed_before


def pool(n=18, seed=62):
    groups = {i: (6*i,6*i+1) for i in range(n)}
    return Pool(groups, groups, seed)


class OperatorTests(unittest.TestCase):
    def test_exact(self):
        p = pool(5)
        for k,count in enumerate(p.counts(), 1):
            rows = list(p.exhaustive(k))
            self.assertEqual(len(rows), math.comb(5,k)*2**k)
            self.assertEqual(count, len(set(map(p.check, rows))))
            self.assertEqual(count, len(rows))

    def test_all_lengths_reversible(self):
        p = pool()
        g = (0,)
        for i in range(2,16):
            child = p.check(p.edit(g,"add"))
            self.assertTrue(set(g) < set(child))
            self.assertEqual(len(child),i)
            g = child
        with self.assertRaises(ValueError):
            p.edit(g,"add")
        for i in range(14,0,-1):
            child = p.check(p.edit(g,"drop"))
            self.assertTrue(set(child) < set(g))
            self.assertEqual(len(child),i)
            g = child
        with self.assertRaises(ValueError):
            p.edit(g,"drop")

    def test_swaps(self):
        p = pool()
        g = (0,6,12)
        for op in ("swap","variant"):
            x = p.check(p.edit(g,op))
            self.assertEqual(len(x),3)
            self.assertEqual(len(set(x)&set(g)),2)
            self.assertEqual({c//6 for c in x} == {0,1,2},op=="variant")

    def test_cross(self):
        p = pool()
        a,b = (0,6,12),(1,7,18)
        for _ in range(50):
            self.assertTrue(set(p.check(p.cross(a,b))) <= set(a+b))

    def test_reentry(self):
        p = pool(341)
        seen = set()
        for _ in range(341):
            _,_,x = p.propose({(0,):1, (6,):0},5)[1]
            seen.update(map(p.owner.get, p.check(x)))
        self.assertEqual(seen,set(range(341)))

    def test_trace(self):
        p,q = pool(),pool()
        scores = {(0,6):1,(12,18):2,(1,):0}
        a = p.propose(scores,100)
        self.assertEqual(a,q.propose(dict(reversed(list(scores.items()))),100))
        self.assertEqual(a[0][2],(12,18))
        self.assertEqual(sum(op=="fresh" for op,_,_ in a),20)
        for _,_,g in a:
            p.check(g)

    def test_validation(self):
        for groups in [{1:[0]}, {1:[0],2:[]}, {1:[0],2:[1]}, {1:[0],2:[0]}]:
            with self.assertRaises(ValueError):
                Pool([1,2],groups,62)
        p = pool()
        for g in [(0,1),(0,0),(),(6,0),(5000,),tuple(range(0,96,6))]:
            with self.assertRaises(ValueError):
                p.check(g)
        with self.assertRaises(ValueError):
            p.propose({(0,):float("nan")},10)

    def test_available(self):
        a = 1609459200000000
        rows = [(a-1,a),(a,a+2),(a+1,None),(a+3,a+5),(a+4,a+6),(a+5,a+7)]
        self.assertEqual(list(closed_before(rows,a,a+5)),[rows[1]])
        with self.assertRaises(ValueError):
            list(closed_before([(a,a-1)],a,a+5))
        with self.assertRaises(ValueError):
            list(closed_before([],a,1735689600000000))


if __name__ == "__main__":
    unittest.main()
