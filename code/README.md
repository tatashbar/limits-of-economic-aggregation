# Programs

Each program runs from the repository root with `python3 -I -B code/<folder>/<name>.py`, prints what it checks and ends with `RESULT: PASS`. Its saved output is `code/outputs/<name>.txt`. Section, statement, equation and figure numbers are those of the paper. Packages: see `requirements.txt` (sympy for exact algebra with square roots and for symbolic identities, mpmath (installed with sympy) for 60-digit spacings, z3-solver for the exact finite test of Section 6, numpy and scipy for floating-point simulations and one scalar maximization, matplotlib for the figures); everything else is the Python 3 standard library. Random instances use fixed seeds. Run times were measured on a laptop. `bash replay.sh` runs all of them (about 29 minutes).

The programs check computed statements and test the theorems on examples; the proofs are in the paper. "Exact" means rational arithmetic (Python fractions), integer arithmetic or exact algebraic numbers; "floating point" means double precision unless stated.

## figures

The three figures of the paper; each script checks the values it plots before it writes the PDF file into `paper/`.

- `figures/collision_pair.py`: draws Figure 1 (Section 2.3) into `paper/collision_pair.pdf`: the two disjoint laws of the explicit pair at k = 3 and the gap of their transfer curves in units of 2 eps_3; checks exactly (numbers a + b sqrt 2) that both are probability laws with disjoint supports, that their three stored coordinates of Theorem 2.1 agree, and that the gap is +-2 eps_3 with alternating signs at the nodes. Needs sympy and matplotlib. About 20 seconds.
- `figures/reversing_direction_path.py`: draws Figure 2 (Section 5.4) into `paper/reversing_direction_path.pdf`: the closed path of means of Theorem 5.7 and the continuous unit eigenvector w(t) of P along it; checks exactly at 961 points of the path that w(t) is an eigenvector with eigenvalue at least 1/8 (equality exactly at x = -1/4 and 1/4 on the top side), that P = 0 on the central square, and that w(1) = -w(0). Needs matplotlib. About 5 seconds.
- `figures/reform_path_errors.py`: draws Figure 3 (Section 11.2) into `paper/reform_path_errors.pdf`: the largest post-reform errors of bins, moments and the envelope code on the rank-adjustment path for k = 2, 4, 8, 16, 32, computed by the functions of `evidence/reform_benchmarks.py` (floating point); checks that the envelope stays within eps_k and that the k = 8 values equal the rank-adjustment rows of Table 3 to six decimals. Needs numpy and matplotlib. About 5 seconds.

## width

The exact cost of covering every threshold (Section 2).

- `width/exact_width.py`: Theorem 2.1 and Lemma 2.2: eps_k and the count k_* of (3) (five and sixteen coordinates for 1% and 0.1%; (3) against a direct search on 65 tolerances), the interpolation error bounds of Section 2.2 (symbolic), the explicit pair of Section 2.3 and Figure 1 for k = 1 to 8 and the curvature of the independent reconstruction, exactly in Q(sqrt 2); random tests of Lemma 2.2, formula (4) and the upper-bound construction in floating point. Needs numpy and sympy. About 4 minutes.

## two_thresholds

Two thresholds and the arithmetic of the retention rate (Sections 3 and 4).

- `two_thresholds/history_dimension.py`: Theorem 3.1: history counts, d_10 = 1,024 at rho = 1/2, d_4 = 14 at the inverse golden ratio, the formula for D_p, (6), (7), the spacing, storage and grouping counts and the constant 12^alpha (exact); simulations of the exact list, the shift identity, the bump perturbation and the recursive decoder of Section 3.3 against its bound (floating point). Needs numpy and sympy. About 30 seconds.
- `two_thresholds/effective_histories.py`: Theorem 3.2 and Section 3.5: optimality of greedy packing, the packing comparisons, the history weights, the bump geometry and the constants 32768 and 256 of the lower bound, the decoder inequality, the menu rank, f(1) = 1/2 + R(2) and the constant 576 of adjustable retention (exact); the interpolation bookkeeping of the upper bound (floating point). Needs sympy. About 20 seconds.
- `two_thresholds/digit_spacings.py`: Theorems 4.1 to 4.3 and Section 4.2: the covering S_m + [0, 1] = [0, beta^m], the test at any exponent, the golden-ratio and 1/sqrt 2 families (integer arithmetic in Z[phi] and Z[sqrt 2], 60-digit spacings) and the constants in the proofs of Theorems 4.2 and 4.3 (exact); a floating grid for the strip-crossing measure. Needs numpy, sympy and mpmath. About 2 minutes.
- `two_thresholds/golden_count.py`: the numbers after Proposition 4.4 (Section 4.5): d_20 = 1,048,576 without coincidences, d_20 = 35,420 at the inverse golden ratio (two independent counts), the distance below 1.21e-20 of the 19-digit decimal, and 35,420 <= 52,428. Exact integer and rational arithmetic; standard library only. About 5 seconds.

## rank_tests

Rank tests with market clearing and the sharp dimensions (Section 5).

- `rank_tests/clearing_examples.py`: the worked examples of Section 5: unique clearing, the paragraph "Stopping and scope" (exact), and the economy with infinite free rank and finite actual rank of Section 5.1 (the printed bounds 5/16, 1/16 and 1/11 hold; exact values 1/4 and 1/27 on a dense grid; simulation of the d-coordinate code in floating point). Standard library only. About 5 seconds.
- `rank_tests/three_branches.py`: the example "Three branches" after Theorem 5.6: the image, the error 1/2 of the constant prediction, the collision for linear codes, and the decoder constant exactly 4. Exact; standard library only. About 5 seconds.
- `rank_tests/reversing_direction.py`: Theorem 5.7: price range and slope, the six-coordinate code on all 1,024 types (floating point), the ranks 4 and 5 of W_2, the bounds on P, the eigenvalue 1/8 along the path, w(1) = -w(0), the exact inequality 1/(8 sqrt 2) - 6 tau > 1/32 and tau/64 = 1/8192, and antipodal gaps >= tau/32 at 40,000 sampled points. Needs numpy. About a minute.
- `rank_tests/sparse_reports.py`: Theorem 5.8 for d = 1, 2, 3: the image, the upper scheme and its error 1/(2(floor(k/2) + 1)), attained, the stability constants, and the variant with decoder constant four. Exact; standard library only. About 5 seconds.
- `rank_tests/recursive_dimension.py`: the finite parts of Theorem 5.9 for d = 2, 3: affine independence on the moment curve, the identified pairs (7 and 9) and beta = 1/130 and 1/770, the retraction q, the covering by the second policy list, the first list, and the algebra of "An explicit cost of approximate recursion". Exact; standard library only. About 5 seconds.
- `rank_tests/sharpness_counts.py`: the integer facts in the proof of Theorem 5.10: (r + 1)(d - 1) > 2d, (d + 1)! even, the degree count, and the moment-curve separation for small N. Exact; standard library only. About 5 seconds.

## certificates

Finite certificates (Section 6).

- `certificates/finite_certificates.py`: Theorem 6.1 on a small instance solved exactly by z3 (the finite test fails for k = 1 and succeeds for k = 2), the rounding recursion of the path-tree bound against brute force, and the tent function and the rank of Proposition 6.2. Exact. Needs z3-solver. About 5 seconds.

## feedback

Price feedback (Section 7).

- `feedback/price_feedback.py`: Theorem 7.1: the facts about V and g, the lower-bound recursion and its limit (L - 1)/(2L), the reciprocal bound (exact); the decoder of Theorem 2.1 and the upper-bound scheme (floating point). Needs numpy, sympy and mpmath. About 10 seconds.
- `feedback/preannounced_reforms.py`: Theorem 7.2: the one-parameter family of paths, its monotonicity, the bump curvature, the closed forms of the enclosures, the example rho = 0.6, L = 2 (j = 5, m = 6, k >= 14, error 1/8) exactly; the lower construction and the two enclosures run forward in floating point. Needs numpy, sympy and scipy. About 10 seconds.
- `feedback/all_budgets.py`: Theorem 7.3: inequality (14), (15) for k = 1 (exact) and k = 1 to 200 (grid), the formula for k_floor against a direct search, the bias update and the full scheme on random laws (floating point). Needs numpy and sympy. About 20 seconds.

## supply

A clearing price and supply slopes (Section 8).

- `supply/supply_slopes.py`: Theorem 8.1 and Proposition 8.2: the clearing root, the exact error at k = 0, the separating family, the grid construction (exact); inequality (17), the transformed-law decoder, the constants and the asymptotic ratios of Proposition 8.2 (floating point). Needs numpy. About a minute.

## saving

Saving and inheritance (Section 9 and part of Section 10.3).

- `saving/saving_dimensions.py`: the saving model (18) and Theorem 9.1: household optimum, the dimension table for h = 1 to 7 and rho = 0 (exact ranks), the exact codes on random laws and words, the lower-bound identities and laws, the quantile-proxy approximation and the truncation errors. Exact; standard library only. About a minute.
- `saving/entry_and_corrections.py`: Proposition 9.2 (price-dependent entry: decomposition, exact updates, the error recursion b_t <= 4E) and the compression of corrections of Section 10.3. Exact; standard library only. About 5 seconds.

## deposits

Price-sensitive deposits (Section 10).

- `deposits/movable_atoms.py`: the model (19), the clearing map, the family with independently movable atoms of Section 10.1 ((21), (22), the ranks equal to the dimensions of Theorem 10.1 for h <= 3), and (24), (25) of Section 10.3 on random atomic laws. Exact; standard library only. About 2 minutes.
- `deposits/deposit_constants.py`: the arithmetic of the constants, budgets and slot counts of Sections 10.1 to 10.3 (including the Lipschitz bounds below 512 of the decoder of Section 10.2). Exact; standard library only. About 10 seconds.

## evidence

Equal budgets and out-of-sample reforms (Sections 11.1 to 11.3).

- `evidence/grid_ranks.py`: the first grid calculation of Section 1.2 and the rank table of Section 11.2 (Table 1; ranks 1, ..., 8 under the downward shift). Exact. Needs sympy. About 5 seconds.
- `evidence/exact_evidence.py`: Proposition 11.1, the grid table (Table 1), the exact held-out failures (rho^4/20, rho^4/800, rho^4/640, 11 rho^4/51200), the identification radii p/20, p^2/40 and $2,093.25, formula (26), Proposition 11.2 and the numbers 3286 and 28 for the 2022 base. Exact. Needs sympy. About 20 seconds.
- `evidence/reform_benchmarks.py`: own implementation of the experiments of Sections 11.2 and 11.3: Table 3 (static, rank adjustment, independent replacement), the points of Figure 3, the quadrature sensitivity (530 queries), Table 4 (synthetic laws and income calibration), the values at rho = 0.95 and at k = 32 with and without rounding, the radius rho^t/20 along the calibrated path and the rounding bound of the envelope code. Floating point; compares with the printed values to six decimals. Its inputs (the entry path of Table 2 and the nine income percentiles of Section 11.3) are listed in its header. Needs numpy. About 30 seconds.

## social_security

The Social Security taxable maximum (Section 11.4).

- `social_security/cap_tables.py`: Table 6 (the five adjustments 2019 to 2023), the gaps, the rounding allowances, the 2023 range and the sensitivity to D, and 3286 eps_k with 28 coordinates. Exact rational arithmetic. The grouped earnings counts of Table 5 (SSA, Annual Statistical Supplement 2025, Table 4.B7) are listed in the program. Standard library only. About 5 seconds.
- `social_security/cap_compression.py`: formula (26) against direct integration (exact) and the compression table of Section 11.4 (Table 7): five methods with eight coordinates, forecasts for 2023 and the largest deviations (floating point). Needs numpy. About 20 seconds.

## appendices

Appendices A to E.

- `appendices/ramp_eligibility.py`: Appendix A: hard cutoffs and Proposition A.1 (upper bound on random atomic laws, both lower-bound gaps exactly). Exact; standard library only. About 5 seconds.
- `appendices/welfare_powers.py`: Appendix B: Theorems B.1 and B.2 (lower-bound gaps exactly, the decoder of B.1 on random laws, the budget arithmetic, the identities and cell errors of B.2). Exact except one half-integer power; standard library only. About 10 seconds.
- `appendices/digit_bookkeeping.py`: the exponent and counting inequalities of Theorem C.1, Proposition C.2 and Theorem D.1 (not the cited projection estimate (27)), the stability example of Section E.1 (16/31, 480/31, s = 14/93), and an illustration of Q_m(rho) for m <= 18. Exact except the illustration; standard library only. About a minute.
- `appendices/projection_conventions.py`: Appendix C: the finite conventions of the specialization (27) of the restricted projection theorem of Gan, Guo and Wang (their net convention for our grid, the moment curve and its tangent, an explicit admissible choice of alpha, b with C_K = 10^(10K)) and the pigeonhole step of Proposition C.2. The cited theorem itself is not checked. Exact; standard library only. About 2 minutes.
- `appendices/metric_estimate_exponents.py`: Appendix D: every exponent inequality of the proof of Theorem D.1, computed from the block structure itself (1,056,000 exact cases on rational grids), the closing step, the round gain 6^(-D)(1 - p) and the measure bookkeeping. Exact; standard library only. About 4 minutes.
- `appendices/pair_counts.py`: Appendix D: F_m(lambda) exactly at 12 rational parameters for m up to 18 or 20 (2^m F_m stays between 1.15 and 3.16), the geometric growth at the inverse golden ratio, the translated-box bound (486 exact cases), the triangular block identity, and an averaged illustration on the range of Benjamini and Solomyak. Consistent with Theorem D.1; not a proof of an almost-everywhere statement. Exact; standard library only. About 5 minutes.
