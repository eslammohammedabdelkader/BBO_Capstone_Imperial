# Model Card: Adaptive GP-Based Bayesian Optimisation for the BBO Capstone

- **Format:** Format follows the model card framework of Mitchell et al., (2019). 
- **Reference (APA):** Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., & Gebru, T. (2019). Model cards for model reporting. *Proceedings of the Conference on Fairness, Accountability, and Transparency (FAT\*)*, 220–229.

---

## 1. Overview

- **Name:** Multi-Optimiser Gaussian Process Bayesian Optimisation with Scheduled UCB/EI/PI Consensus (MO-GPBO)
- **Type:** Sequential, model-based black-box optimisation. A Gaussian process (GP) surrogate guides acquisition-based query selection.
- **Version:** v10 (Week 10 submission).
- **Main components:**
  - Data preparation: inputs in `[0, 1]^d`; outputs standardised before fitting (F1 uses a `log10|y|` transformation first);
  - GP surrogate: Matérn 3/2 or 5/2 kernel, with a shared or per-input (ARD) length scale, chosen automatically by leave-one-out (LOO) RMSE;
  - Multi-optimiser hyperparameter tournament: 14 optimisers (DE, PSO, GWO, TLBO, MFO, MVO, SCA, I-GWO, LSHADE-SPACMA, PSO-GWO, random search, Hyperband, grid search, AdamW) fit the GP hyperparameters, and the lowest LOO RMSE wins;
  - Candidate generation: Sobol sampling, refined with L-BFGS-B on the acquisition function, keeping several distinct peaks (multi-peak check);
  - Scheduled UCB/EI/PI consensus: a UCB tournament (four seeds × four minimum-distance settings) followed by a weighted UCB, EI and PI consensus around the best peak;
  - Week factor `k`: `κ = max(1.0, 3.2 − 0.2k)` and a UCB weight of `max(0.40, 0.70 − 0.05(k − 1))` move the search from exploration to exploitation;
  - Safeguards and output: a minimum-distance guard from existing points, coordinates clipped to `[0, 1]`, and six-decimal submission;
  - Documentation: weekly notebooks, `.npy` data files, [DATASHEET.md](DATASHEET.md) and this model card.
- **Task:** Maximise eight unknown functions (2D to 8D inputs in `[0, 1]^d`) with one query per function per week.
- **Developer:** Eslam Mohammed Abdelkader
- **Code and documentation:** https://github.com/eslammohammedabdelkader/BBO_Capstone_Imperial
- **Licence:** Educational and non-commercial use; the course's functions and initial data belong to the course provider.

---

## 2. Intended Use

- **Suitable tasks:**
  - Optimising expensive black-box functions where each evaluation is costly and only a few are possible, such as hyperparameter tuning (F7, F8), process yield optimisation (F5), recipe or formulation design (F3, F6) and source detection (F1);
  - Low- to moderate-dimensional continuous problems (about 2–8 inputs) with bounded inputs;
  - Problems where a documented, reproducible decision trail is required.
- **Use cases to avoid:**
  - High-dimensional problems (well above 10 inputs), where GP surrogates become unreliable with small data;
  - Problems with categorical or discrete inputs that cannot be meaningfully encoded on a continuous scale;
  - Cheap-to-evaluate functions, where simpler methods such as random search or evolutionary algorithms run directly on the function are more efficient;
  - Safety-critical decisions made on the model's prediction alone, without real evaluation of the proposed point;
  - Treating the best observed value as a proven global optimum.

---

## 3. Details: Strategy Across the Ten Rounds

- **Core pipeline (all functions):**
  1. **Surrogate fitting:** A GP with a Matérn kernel (3/2 or 5/2), with or without ARD, is fitted to the standardised outputs. The kernel and ARD setting are selected automatically.
  2. **Hyperparameter optimisation:** The GP hyperparameters are fitted with several optimisers and compared on leave-one-out (LOO) RMSE. In Week 10 there were 14: DE, PSO, GWO, TLBO, MFO, MVO, SCA, I-GWO, LSHADE-SPACMA, PSO-GWO, Random Search, Hyperband, Grid Search and AdamW. The best fit drives the acquisition step.
  3. **Candidate search:** Sobol sampling generates candidates across the space; the number scales with dimension, up to 2^19. The best candidates are refined with L-BFGS-B.
  4. **UCB tournament:** UCB is maximised over four seeds (0, 42, 2026, 1337) × four minimum-distance settings, and a multi-peak check identifies distinct promising regions.
  5. **Consensus:** The UCB winner is refined with a weighted UCB/EI/PI consensus to give the final query.
- **Exploration-to-exploitation schedule (by week):**
  - `κ = max(1.0, 3.2 − 0.2 × week)`, giving 2.6 in Week 3 and 1.2 in Week 10;
  - UCB weight = `max(0.40, 0.70 − 0.05 × (week − 1))`, with the remainder split 60/40 between EI and PI. It has been at 0.40 since Week 7, so the Week 10 weights were 0.40/0.36/0.24;
  - The minimum distance from existing data shrinks each week, allowing finer local refinement.
- **Evolution across rounds:**

| Week | Modifications made | Why |
| :--- | :--- | :--- |
| 1 | Baseline: Matérn 5/2 GP with a separate length scale per input (ARD), fitted by differential evolution (DE) on LOO log-probability. 16,384 Sobol candidates refined with L-BFGS-B on UCB (κ = 3.0). The final query was a UCB + EI consensus. | To get a first working surrogate and a broad, exploratory query in 8D. Several length scales hit their bound, which flagged a fit problem. |
| 2 | Locked the well-behaved length scales and re-optimised only the capped ones (bound raised from 3 to 15). UCB search became a 16-run tournament (4 seeds × 4 distance thresholds). The consensus became a weighted UCB/EI/PI combination (0.65/0.21/0.14), kept within ±0.08 of the UCB winner. | To fix the bound problem without disturbing the good parameters (LOO RMSE 0.147 → 0.110). The tournament and local bound make the pick less dependent on one seed. |
| 3 | Multi-peak check on the acquisition surface; ARD and kernel (Matérn 5/2 or 3/2) became decision variables; log-magnitude transform (needed for F1); SVR with a bootstrap ensemble tried as an alternative; κ = 2.6 and weights 0.60/0.24/0.16. | The consensus only looked at one UCB peak. The code claimed ARD but did not use it. F1's outputs spanned about 120 orders of magnitude. A little more exploitation was wanted as data built up. |
| 4 | Widened the GP hyperparameter ranges. Compared the GP with SVR, an MLP regressor, linear regression and an MLP classifier by LOO RMSE. κ = 2.4 and weights 0.55/0.27/0.18. | To check whether the ranges were too restrictive and whether a simpler or different model predicted better. The GP stayed best (LOO RMSE 0.094 with ARD), and every model pointed to x₃ as the most influential input. |
| 5 | Denser Sobol grid (2¹⁶–2¹⁹), 30 refinement starts and maxiter 200 on the local optimisers. MLP rebuilt: L-BFGS solver, 5 seeds against a mean-predictor baseline, one-factor-at-a-time scenarios, and gradients on a grid. κ = 2.2 and weights 0.50/0.30/0.20. | To cover 8D more densely and stop the optimisers stopping early. Adam did not converge on so few points, and one seed made differences between MLP settings look larger than they were. |
| 6 | Widened bounds (length scale up to 8, signal variance up to 1000). auto_select = True, so the best kernel and ARD choice is carried into the query search. DE maxiter 150 and popsize 25, 50 refinement starts, maxiter 500 on all local optimisers, and a lighter distance calculation. Week number fixed (κ = 2.0, weights 0.45/0.33/0.22). | The previous fits sat at the old cap of 100, and the notebook printed the best setting (ARD on, LOO RMSE 0.080 vs 0.139) but did not apply it. More DE effort gives more certainty that the optimum is global. |
| 7 | Optimiser tournament: added PSO, grid search, random search and Hyperband alongside DE, all on the same LOO objective. Each fits all four kernel × ARD combinations, and a selector ranks them by LOO RMSE (tie flag at 0.01). Added near-bound warnings, z-score checks, a condition-number check, and a data fingerprint that rejects stale fits. κ = 1.8; the UCB weight reached its floor (0.40/0.36/0.24). | The fit depended on one optimiser, and its hyperparameters were often at bounds. Comparing several optimisers on one objective shows whether the choice matters. The safeguards stop a fit on old data being reused by mistake. |
| 8 | Added AdamW (gradient-based, in log-space), GWO and TLBO, giving 8 optimisers. κ = 1.6. | To add a gradient-based method and population-based metaheuristics that need no gradients, and test whether a different search finds better hyperparameters than DE and PSO. |
| 9 | Added MFO (Moth-Flame), MVO (Multi-Verse) and SCA (Sine Cosine), giving 11 optimisers. κ = 1.4. | Earlier metaheuristics matched or beat the classical methods, so the tournament was widened with algorithms that balance exploration and exploitation differently. |
| 10 | Added I-GWO and LSHADE-SPACMA (improved metaheuristics) and PSO-GWO (a hybrid), giving 14 optimisers. κ = 1.2 and weights 0.40/0.36/0.24 (the most exploitative setting so far). | Previous weeks showed promising results for metaheuristics, and the literature reports that improved and hybrid variants overcome shortcomings of classical ones and give a better exploration–exploitation trade-off. |

---

## 4. Performance

- **Metrics used:**
  - Best observed output for each function, and its improvement over the best initial value (the primary measure for a maximisation task);
  - LOO RMSE of the selected surrogate on standardised outputs (model quality);
  - Distance to the nearest existing point for each query (exploration level);
  - Acquisition components (`μ`, `σ`, UCB value) for each query (decision confidence);
  - Alternative models (Function 8, Weeks 4–5): LOO RMSE of SVR, an MLP and linear regression, compared with the GP.
- **Results:** The table compares the best of the course-supplied initial points with the best of my nine weekly queries (Weeks 1–9, the latest data available).

| Function | Initial best | Best of queries (query no.) | Week 10 LOO RMSE | Summary |
| :--- | :---: | :---: | :---: | :--- |
| F1 | ≈ 0 (7.7e-16) | 1.981 (5) | 0.551 | Sharp peak found at about (0.63, 0.63). The Week 9 query returned 0.008, confirming the peak is narrow. |
| F2 | 0.611 | 0.743 (8) | 0.719 | Small gain along the `x2 = 0` edge. Noisy function. |
| F3 | −0.035 | −0.020 (4) | 0.437 | Small gain. All outputs are negative by design, and the best is closest to 0. |
| F4 | −4.03 | 0.653 (8) | 0.103 | Large gain. All nine queries beat the initial best. |
| F5 | 1,089 | 8,662 (4) | 0.119 | About eight-fold gain, with the best at the corner (1, 1, 1, 1). |
| F6 | −0.714 | −0.227 (2) | 0.311 | Gain found in the second query, then no improvement for seven weeks. |
| F7 | 1.365 | 2.241 (9) | 0.242 | Still improving: seven of nine queries beat the initial best, and the latest query is the best so far. |
| F8 | 9.598 | 9.996 (8) | 0.101 | Close to a plateau, so gains are now very small. |

---

## 5. Assumptions and Limitations

- **Assumptions:**
  - Stationary smoothness: each function can be modelled by a stationary Matérn GP;
  - Model selection: LOO RMSE on small data reliably identifies the best surrogate;
  - Shared schedule: one week-based exploration schedule suits all functions;
  - Low noise: outputs are observed with little noise (the fitted noise variance is very small for most functions; F2 is the exception and is noisy by design).
- **Constraints:**
  - Only 19–49 points per function and one query per week;
  - High computational cost per week (14 optimisers, a 16-run tournament, Sobol sets of up to 2^19 candidates);
  - Inputs are restricted to `[0, 1]^d`.
- **Failure modes:**
  - Sharp peaks: a stationary kernel may smooth narrow peaks (F1) or fail to detect them;
  - Hyperparameters at bounds: for F5 and F8 the length scale reached its upper limit of 8, and for F7 and F8 the noise variance reached its lower limit of 1e-8. This can make the uncertainty estimates overconfident;
  - Near-tied fits: many optimisers reach almost the same LOO RMSE (F4, F7, F8), so the selected model is one of several equally plausible fits;
  - Sampling concentration: queries cluster near the current best regions and on boundaries, leaving distant regions unexplored, especially for F6–F8;
  - Fixed schedule: reduced exploration in later weeks may stop the search before it finds an unexplored better region.

---

## 6. Ethical Considerations

- **Transparency and reproducibility:** Every decision is logged in the notebook outputs, including the optimiser comparison, selected hyperparameters, bound warnings, tournament results and consensus picks. With the fixed seeds, the weekly data files, my weekly change documentation and the public GitHub repository, another researcher can reproduce each query and follow how the strategy evolved.
- **Real-world adaptation:** Several functions represent sensitive real-world settings: drug side effects (F3), chemical yield (F5) and ML model tuning (F7, F8). The documentation makes clear when the method is appropriate and when it is not, so practitioners can adapt it responsibly. They can see which assumptions need checking, for example noise levels in laboratory data, and which settings need recalibration.
- **Responsible use:** In applications such as drug discovery, the approach should only suggest which experiments to run, with domain experts and safety checks making the final decisions. Model predictions must never replace real evaluation.
- **Honest reporting:** Limitations, bound warnings and near-ties are reported alongside the results, so the performance is not overstated.

---

## 7. Reflection

- **How the approach makes decisions:** For each function, the approach selects the surrogate with the lowest LOO RMSE from 14 hyperparameter optimisers. It then chooses the point that best balances the predicted value (`μ`) and uncertainty (`σ`) through the UCB tournament, and refines it with the UCB/EI/PI consensus. The week-based schedule moves the balance gradually from exploration to exploitation.
- **Strengths:**
  - Data-efficient: every function improved within nine queries;
  - Robust to poor hyperparameter fits, because 14 optimisers are compared;
  - Stable across random seeds; most tournament runs converge on the same point;
  - Fully documented and reproducible.
- **Limitations:**
  - Sensitivity to the stationarity assumption;
  - Small data relative to model complexity in higher dimensions;
  - High computational cost;
  - A shared schedule that does not adapt to each function's uncertainty.
- **Would more detail improve the card?** The current structure is sufficient for the card's purpose. It covers the required sections and lets a reader judge the method's suitability, performance and risks in a few minutes. Lower-level details, such as each metaheuristic's population size and iterations, the Sobol sample sizes by dimension and the full weekly change log, would make the card long without helping most readers decide whether to use the approach. These details are already in the notebooks, the datasheet and my weekly documentation, and they will be available on GitHub, so the card points to them rather than repeating them. One addition would be worthwhile once the challenge ends: the final Week 10 outputs and a short plot of best value against week for each function. These would show convergence at a glance.
