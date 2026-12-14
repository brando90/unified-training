# Response to Gemini round 4 (0 BLOCKER, 2 MAJOR, 3 MINOR, 1 NIT; FAIL)
1. MAJOR drift-sign inverted: **accepted, fixed.** H200 is the subtrahend in both contrasts, so an H200 penalty overstates A1 and B1 (main.tex §4.5, results.md).
2. MAJOR Conclusion/§4.1/abstract dropped the cross-hardware UNRELIABLE caveat: **accepted, fixed** in all three places (direction-only language, p, lower bound).
3. MINOR residual pre-Exp-10 text (intro, work-matching, 11/11 denominator, Table ref, confounds): **accepted, fixed.** Hardware line (H100) left as is: it is true for Exps 03/04/07/08 and §4.5 states H200 for Exp 10. Exp 10 Part B charged work is not reported (stated explicitly in Setup) rather than adding an unverified number.
4. MINOR verify script did not assert the Exp 10 hash and lacked secondary contrasts: **accepted, fixed** (assert + 4 secondary contrasts). 74-cell preference count not extended (not claimed in the paper; the 63-cell statement stays labelled Exps 03/04/07/08).
5. MINOR "lr-matched" label on Part B, MATH-500 grouping, +10.34 reference: **accepted, fixed.**
6. NIT \ci ensuremath: **accepted, fixed.** Gridlines, README/Exp 09 sync: deferred (cosmetic / repo index).

# Response to Gemini round 5 (0 BLOCKER, 0 MAJOR, 2 MINOR, 2 NIT; PASS)
1. MINOR hardware line / "removes" / "code drift": **fixed** (H100 vs shared H200 stated in Setup; "tests"; "environment drift" with commit 7556ea4).
2. MINOR "lr-matched baseline" for aioli/fixed_joint: **fixed** (explicit about which arms are lr-matched; "These learning-rate controls do not erase...").
3. NIT footnote lettering: left. "interleaved replay" wording and verifier docstring: fixed. The ~167 RL-update figure for seq5e6 was not independently verified, so it is not added.
4. NIT TODO placeholders / path scrub / repo-index sync: expected pre-release items, left open.
