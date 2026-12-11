"""ReID lab scoring (surveillance/corridor/reid_lab.py): ranks, scores, paired comparison, centring, re-ranking."""

import unittest

import numpy as np

from surveillance.corridor import reid_lab as L


class TestScoring(unittest.TestCase):
    def test_ranks_and_summary(self):
        S = {("a", "b"): np.array([[0.9, 0.1], [0.5, 0.8], [0.7, 0.2]])}
        Q = [{"ca": "a", "cb": "b", "i": 0, "j": 0, "gated": [0, 1, 2]},      # best -> rank 1
             {"ca": "a", "cb": "b", "i": 2, "j": 1, "gated": [0, 1, 2]},      # 0.2: only 0.8 is higher -> rank 2
             {"ca": "a", "cb": "b", "i": 1, "j": 1, "gated": [0, 2]}]         # truth not in gallery
        r = L.ranks(Q, S, "gated")
        self.assertEqual(r, [1, 2, None])
        s = L.summarize(r)
        self.assertEqual(s["n"], 2)
        self.assertAlmostEqual(s["rank1"], 0.5)
        self.assertAlmostEqual(s["mAP"], 0.75)

    def test_paired(self):
        p = L.paired([1, 1, 2, 1], [2, 1, 1, 3])
        self.assertEqual((p["rank1_wins"], p["rank1_losses"]), (2, 1))
        self.assertGreater(p["d_mAP"], 0)

    def test_centre_removes_recording_bias(self):
        rng = np.random.default_rng(0)
        bias = rng.normal(size=16) * 3
        X = rng.normal(size=(50, 16)) + bias
        cams = {"c": [{"stem": "r1"} for _ in range(50)]}
        C = L.center_per_recording(cams, {"c": L._unit(X)})
        self.assertLess(np.linalg.norm(C["c"].mean(0)), 0.5)
        self.assertTrue(np.allclose(np.linalg.norm(C["c"], axis=1), 1, atol=1e-5))

    def test_rerank_finds_pairs(self):
        rng = np.random.default_rng(1)
        base = L._unit(rng.normal(size=(20, 32)))
        A = L._unit(base + 0.1 * rng.normal(size=base.shape))
        B = L._unit(base + 0.1 * rng.normal(size=base.shape))
        S = L.k_reciprocal({"a": A, "b": B}, [("a", "b")], k1=5, k2=3)[("a", "b")]
        self.assertEqual(S.shape, (20, 20))
        self.assertTrue((S.argmax(0) == np.arange(20)).mean() > 0.9)
        S2 = L.k_reciprocal({"a": A, "b": B}, [("a", "b")], k1=5, k2=3, cross_only=True)[("a", "b")]
        self.assertTrue((S2.argmax(0) == np.arange(20)).mean() > 0.9)


class TestPostprocess(unittest.TestCase):
    def test_centre_and_whiten_in_place(self):
        from surveillance.corridor import reid_post as RP
        rng = np.random.default_rng(2)
        cams = {c: [{"stem": c, "vec": rng.normal(size=32) + (5 if c == "a" else -5)} for _ in range(60)]
                for c in ("a", "b")}
        info = RP.postprocess(cams, dim=16, shrink=1.0)
        self.assertTrue(info["applied"])
        self.assertEqual(info["whiten_dims"], 16)
        X = np.stack([p["vec"] for ps in cams.values() for p in ps])
        self.assertEqual(X.shape, (120, 16))
        self.assertTrue(np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-5))
        info = RP.postprocess({"a": [{"stem": "a", "vec": np.ones(4)}]})
        self.assertFalse(info["applied"])


if __name__ == "__main__":
    unittest.main()
