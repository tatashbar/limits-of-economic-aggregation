# The Limits of Economic Aggregation: Heterogeneous Agents, Policy Switching, and Sharp Approximation Bounds

**Work in progress.** This text is still being revised. The latest version is always in this repository: check here for updates.

The Limits of Economic Policy — Research Series, Paper IV. The series has eleven papers, all work in progress; for the most recent version of each, check its GitHub repository:

- Paper I: [The Limits of Economic Reform: Political Implementability, Private Information, and Credible Compensation](https://github.com/tatashbar/limits-of-economic-reform), DOI 10.5281/zenodo.25374272
- Paper II: [The Limits of Rational Expectations: Belief Misspecification, Equilibrium Robustness, Learning, and Welfare](https://github.com/tatashbar/limits-of-rational-expectations), DOI 10.5281/zenodo.25374124
- Paper III: [The Limits of Policy Counterfactuals: Partial Identification, Strategic Interaction, and Optimal Experimentation](https://github.com/tatashbar/limits-of-policy-counterfactuals), DOI 10.5281/zenodo.25372833
- Paper IV (this repository): [The Limits of Economic Aggregation: Heterogeneous Agents, Policy Switching, and Sharp Approximation Bounds](https://github.com/tatashbar/limits-of-economic-aggregation), DOI 10.5281/zenodo.25400047
- Paper V: [The Predictive Limits of Nash Equilibrium: Learning, Information, and Equilibrium Selection](https://github.com/tatashbar/predictive-limits-of-nash-equilibrium), DOI 10.5281/zenodo.25400049
- Paper VI: [The Limits of Market Stability: General Equilibrium and Optimal Price Adjustment under Information Delays](https://github.com/tatashbar/limits-of-market-stability), DOI 10.5281/zenodo.25400051
- Paper VII: [The Limits of Mechanism Design: Communication Constraints, Payment Caps, and Welfare in Multi-Item Auctions](https://github.com/tatashbar/limits-of-mechanism-design), DOI 10.5281/zenodo.25400054
- Paper VIII: [The Limits of AI and the Value of Human Judgment in Economic Policy](https://github.com/tatashbar/limits-of-ai-and-the-value-of-human-judgment), DOI 10.5281/zenodo.25435012
- Paper IX: [The Unobservable Foundations and Limits of Macroeconomic Policy: Joint Identification of Natural Interest Rates, Potential Output, Fiscal Capacity, and Optimal Stabilization](https://github.com/tatashbar/unobservable-foundations-and-limits-of-macroeconomic-policy), DOI 10.5281/zenodo.25574584
- Paper X: [The Distributional Foundations and Limits of Macroeconomic Policy: Household Heterogeneity, Wealth–Earnings Dependence, and Optimal Monetary and Fiscal Policy](https://github.com/tatashbar/distributional-foundations-and-limits-of-macroeconomic-policy), DOI 10.5281/zenodo.25574816
- Paper XI: [The Limits of Monetary Diagnosis: When the Gaps Are Unknown but the Policy Is Clear. Natural Interest Rates, Potential Output, and Fiscal Capacity under Debt-Service Feedback](https://github.com/tatashbar/limits-of-monetary-diagnosis), DOI 10.5281/zenodo.25577768

Tohid Atashbar. Version 1.2, 23 December 2026. Not yet peer reviewed.
DOI: https://doi.org/10.5281/zenodo.25400047 (all versions). Version 1.2: https://doi.org/10.5281/zenodo.25580601

## What this is

A paper (`paper/limits_of_economic_aggregation.pdf`, with its LaTeX source `paper/limits_of_economic_aggregation.tex`, one file with the reference list inside, and the three figures `paper/collision_pair.pdf`, `paper/reversing_direction_path.pdf` and `paper/reform_path_errors.pdf` that it includes), thirty-four programs that recompute the numbers of the paper and test its theorems on examples (thirty-one checking programs and three figure scripts, in `code/`), and their saved outputs (`code/outputs/`).

## Changes in version 1.2

The series footnote and the series paragraph list Papers IX, X and XI.

Version 1.1 remains available under the DOI https://doi.org/10.5281/zenodo.25435443.

## Changes in version 1.1

Paper VIII of the series is named in the first-page footnote and in the paragraph on the series, and the abstract now counts eight papers; the paragraph on the series also gives the DOIs of Papers IV to VIII. No result changed.

Version 1.0 remains available under the DOI https://doi.org/10.5281/zenodo.25400048.

## The question

A policymaker stores k real statistics of a population before learning which reforms will follow. How many statistics are needed so that aggregate reports, such as demand and household surplus under a transfer, can be forecast after any later sequence of reforms, and how large is the worst-case error with a given number? Errors are measured in the worst case over all initial distributions and policy paths, with the encoder, the update and the decoder held to stated Lipschitz budgets. The paper answers this exactly in a transfer economy whose reforms mix pooled quantiles, gives tests for general economies, and studies price feedback, a clearing price, saving and inheritance, and five changes to the Social Security taxable maximum.

## Results and their status

Statement numbers are those of the paper; statements are numbered within sections.

1. **Theorem 2.1 (continuum of reforms) and Lemma 2.2.** With k stored coordinates, unit stability budgets and the pooled-quantile transition, all thresholds give the same joint error 1/[2(1 + sqrt(2) k)^2] for demand and surplus at every horizon; the lower bound holds for every continuous encoder, with any decoder and update. *Proved; constants, the coordinate counts and the explicit pair of Figure 1 checked exactly in Q(sqrt 2); the upper bound tested on random laws in floating point.*
2. **Theorems 3.1 and 3.2 (two thresholds).** Exact demand forecasts need twice as many coordinates as there are distinct policy histories, and no finite exact recursive summary exists; a packing count of the histories gives the budget for each tolerance up to constant factors, at every horizon. *Proved; counts and constants checked exactly, decoders simulated in floating point.*
3. **Theorems 4.1 to 4.3 and Proposition 4.4 (retention above one half).** A pure power law holds for explicit arithmetic families of retention rates (Pisot and Garsia rates). For almost every retention rate in (1/2, 1) the long-run error has the logarithmic exponent 2 + 3 log2(1/rho), with possible subpolynomial factors (Theorem 4.2); on a dense G-delta set of rates no power law holds (Theorem 4.3); Proposition 4.4 is a statement of Baire category. *Proved. The lower half of Theorem 4.2, and above 0.668 the density part of Theorem 4.3, use Theorem C.1, which applies Theorem 2.1 of Gan, Guo and Wang (2024), cited and not proved here; on (1/2, 0.668) the limit also follows from Benjamini and Solomyak (2009). The worked numbers are checked exactly or to 60 digits.*
4. **Theorems 5.1 to 5.10 (general economies).** With price control, independent outcome and transition columns determine the minimum number of coordinates (Theorem 5.1); Theorems 5.3 and 5.4 give tests when the price cannot be set; under joint real analyticity a finite vector of experiments controls the reports and their updates with a finite constant (Theorem 5.5); a compact one-dimensional image of the experiments needs two coordinates for exact recursion, and one if the experiments are real analytic (Theorem 5.6); for each d >= 2 a d-dimensional set of reports can require 2d + 1 coordinates, for exact recursion (Theorem 5.9) and already for one-date forecasts (Theorem 5.10). *Proved; Theorem 5.5 uses cited results of analytic and o-minimal geometry and is an existence result; Theorem 5.10 uses the homological van Kampen-Flores theorem of Goaoc et al. (2015), cited; the examples and constants are checked exactly, the code of Theorem 5.7 partly in floating point; the general constructions are not tested by a program.*
5. **Theorem 6.1 and Proposition 6.2 (certificates).** A failure on a finite sample certifies impossibility; no algorithm decides exactness for all computable Lipschitz primitives. *Proved; one small certificate solved exactly.*
6. **Theorems 7.1 to 7.3 (price feedback).** With supercritical price feedback (gain L > 1) the finite-horizon error grows geometrically with the horizon, and at the infinite horizon every finite budget has error at least (L - 1)/(4L) (Theorem 7.1); Theorem 7.3 gives the exact long-run error at every budget. *Proved; identities and example numbers checked exactly, the schemes simulated in floating point. The floor (L - 1)/(4L) of Theorem 7.1 rests on the argument in the last paragraph of its proof.*
7. **Theorem 8.1 and Proposition 8.2 (a clearing price).** A uniform bound across supply slopes, and the leading constant when the slope varies moderately (asymptotic, without a rate). *Proved; exact parts checked exactly, inequality (17) and the asymptotic ratios in floating point.*
8. **Theorems 9.1 and 10.1, Proposition 9.2 (saving).** With saving, inheritance and a giving motive, the price alone needs h coordinates under a permanent policy and 2^h under switching (Theorem 9.1); with price-sensitive private deposits it needs h and 2^(h+1) - 2 (Theorem 10.1). Proposition 9.2 extends Theorem 9.1 to price-dependent entry. *Proved for the stated primitives; dimensions checked exactly for h <= 7 (Theorem 9.1) and h <= 3 (Theorem 10.1); constants of the rates not computed.*
9. **Section 11 (comparisons and data).** Proposition 11.1 (linear statistics) and Proposition 11.2 (information for cap increases) are proved; the tables compare particular methods on synthetic reform paths, an income calibration and the Social Security grouped earnings data. In four of the five adjustments of the taxable maximum (2019-22) the forecast from the full imputed prior distribution misses the later grouped-data interval even when every censored worker pays the maximum charge. *Propositions proved; Tables 1, 6 and the Social Security numbers computed in exact rational arithmetic; Tables 3, 4, 7 and Figure 3 in floating point; the grouped counts, caps and tax rate were compared with the Social Security Administration's published table and pages on 18 December 2026.*
10. **Appendices A to D.** Ramp eligibility (Proposition A.1), welfare and higher powers of the transfer (Theorems B.1, B.2), the packing estimate at almost every retention (Theorem C.1, Proposition C.2, resting on the cited theorem of Gan, Guo and Wang) and a finite-scale pair estimate (Theorem D.1, not used elsewhere). *Proved; finite facts and exponent bookkeeping checked exactly, except one half-integer power and the random-quantile tests of Appendix B, which are in floating point.*

## What is known and is used as such

Exact aggregation by a few indices (Gorman 1953; Lau 1982; Lewbel 1991); the observability calculation and Krylov reductions (Reiter 2010; Poupart and Boutilier 2002; Ahn et al. 2018); finite distinguishing experiments for polynomial and analytic systems (Sontag and Rouchaleau 1976; Wyrwas 2006; Sontag 2002); the Borsuk-Ulam theorem and the antipodal lower bound for nonlinear widths (Borsuk 1933; Tikhomirov 1960; DeVore, Howard and Micchelli 1989); the proximal average and integrated quantiles (Bauschke et al. 2008; Gushchin and Borzykh 2017); Garsia's separation of sums (1962); the spacing bound of Benjamini and Solomyak (2009); the restricted projection theorem of Gan, Guo and Wang (2024); the Menger-Noebeling and van Kampen-Flores theorems, the topological Radon theorem and the homological van Kampen-Flores theorem of Goaoc et al. (2015); the McShane extension (1934). Appendix E of the paper gives all comparisons.

## Limits

Every exact value and rate of Sections 2 to 4 is for the stated model: types in [0, 1], the pooled-quantile transition (a modeling assumption, not independent replacement) and the stated Lipschitz budgets with reports clipped to [0, 1]. The lower bounds hold for continuous encoders; a discontinuous encoder is not covered. Sections 3 and 4 concern consumption alone, two interior thresholds and a fixed retention rate, and their constants can be very small. The almost-everywhere exponent rests on a cited theorem. The examples that attain 2d + 1 are built with piecewise formulas and are not clearing economies. Sections 7 to 10 rest on specific primitives. The Social Security exercise assumes uniform imputation within bands, truncation at 200,000 dollars, an unchanged earnings law and the employee rate only; its intervals exclude sampling error, revisions and behavioral responses.

## How to check

From the repository root, with Python 3 and the packages of `requirements.txt` (sympy, mpmath, numpy, scipy, z3-solver, matplotlib):

    python3 -I -B code/two_thresholds/golden_count.py

Each program prints what it checks and ends with `RESULT: PASS`; `bash replay.sh` runs all thirty-four (about 29 minutes in all) and `code/README.md` describes each one and its run time. The saved outputs are in `code/outputs/`. `bash build.sh` typesets the paper in a new folder. `MANIFEST.sha256` lists the SHA-256 of every file (text files read with LF line ends).

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.3 (OpenAI) and Claude Fable 5.2 (Anthropic), along with his own AI modeling tool, Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance. The author chose the problem, directed the work at each stage, decided which results to pursue and set the standards of verification. Under that direction the results, their proofs and the first version of the text were obtained with Astra; separate checks, made with Claude Fable 5.2, went through the proofs, recomputed the printed numbers, in exact arithmetic where possible, and compared the cited results with their sources and the data with the published tables, and led to corrections (a step in the proof of Theorem 5.4 and an argument in Section 11.1 were corrected, a missing step in the proof of Theorem 5.5 was supplied, the floor of Theorem 7.1 was strengthened with a written-out argument, the dependence of Theorems 4.2, 4.3 and C.1 and Proposition C.2 on a cited theorem of Gan, Guo and Wang was stated where they are, the entry rule of Section 11.2 and the clipping of Section 11.4 were stated, the inputs of Section 11 were printed, several statements were made more exact and several proofs were written out in full, numbers that no program recomputes were dropped, and credits to earlier work were added). The author has read the statements of the results and followed the overall structure of the proofs, but has not checked every argument line by line. The line-by-line verification was delegated to a second AI system, Claude Fable 5.2, which checked the arguments in separate readings and corrected them where needed. The author is responsible for the content and for any errors. The results have not yet been peer reviewed.

See the section of that name in the paper.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive Board, or IMF management.

## Licence

Text, data and saved outputs: CC BY 4.0. Programs: MIT. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *The Limits of Economic Aggregation: Heterogeneous Agents, Policy Switching, and Sharp Approximation Bounds.* Version 1.2, 23 December 2026. https://doi.org/10.5281/zenodo.25400047 (all versions); https://github.com/tatashbar/limits-of-economic-aggregation. See `CITATION.cff`.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
