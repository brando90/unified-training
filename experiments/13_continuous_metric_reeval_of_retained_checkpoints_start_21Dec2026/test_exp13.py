import math, sys, os, unittest
sys.path.insert(0, os.path.dirname(__file__))
import exp13_metrics as M

class T(unittest.TestCase):
    def test_strict(self):
        self.assertEqual(M.strict_extract("so 3+4=7\n#### 1,007"), "1007")
        self.assertEqual(M.strict_extract("the answer is 12.50"), "12.5")
        self.assertIsNone(M.strict_extract("no digits"))
        self.assertFalse(M.has_marker_answer("answer 5"))
        self.assertTrue(M.has_marker_answer("x #### 5"))
    def test_lenient(self):
        self.assertTrue(M.lenient_correct("it is 18 dollars", "18"))
        self.assertFalse(M.lenient_correct("it is 18 dollars", "19"))
        self.assertTrue(M.lenient_correct("x", "5", mv=lambda g, t: True))
    def test_cot(self):
        self.assertEqual(M.cot_strict("so. The answer is 1,200."), M.strict_extract("#### 1200"))
        self.assertIsNone(M.cot_strict("it is 5"))
    def test_nll(self):
        r = M.item_nll([math.log(.5)] * 4, [False, False, True, True])
        self.assertAlmostEqual(r["nll_tok"], math.log(2)); self.assertAlmostEqual(r["nll_ans"], 2 * math.log(2))
    def test_answer_mask(self):
        t = "ab #### 18"; offs = [(0, 2), (2, 4), (4, 8), (8, 10), (10, 11)]  # 'ab',' ##','##'...
        self.assertEqual(M.answer_mask([(0, 2), (2, 7), (7, 8), (8, 10)], t), [False, False, False, True])
    def test_samples(self):
        c = [[True, False], [True, False], [False, False]]; p = [["5", None], ["5", None], ["6", None]]
        rate, pk, maj = M.sample_metrics(c, p)
        self.assertAlmostEqual(rate[0], 2 / 3); self.assertEqual(pk, [True, False]); self.assertEqual(maj, ["5", None])
    def test_stats(self):
        self.assertAlmostEqual(M.signflip_p([1] * 6), 2 / 64)
        m, lo, hi = M.t_ci([1, 2, 3]); self.assertAlmostEqual(m, 2); self.assertTrue(lo < 2 < hi)
        self.assertEqual(M.classify(0.1, 0.5), "+"); self.assertEqual(M.classify(-1, 1), "0")
        m, lo, hi = M.item_bootstrap([1.0] * 10, B=200); self.assertEqual((m, lo, hi), (1.0, 1.0, 1.0))
    def test_parser_matches_jr1(self):
        try:
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "03_qwen_joint_reasoning_retention", "expt_v1"))
            from jr1.common import extract_answer
        except Exception:
            self.skipTest("jr1.common not importable here")
        for s in ["#### 5", "a 3/4 b", "x 1,234.50 #### 1,000", "none", "-7 and 8."]:
            self.assertEqual(M.strict_extract(s), extract_answer(s))
if __name__ == "__main__": unittest.main()
