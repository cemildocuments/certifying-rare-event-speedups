# Certifying simulation gains

Version 1.1.0 reproduces finite-population experiments for deciding when a surrogate-assisted sampling design has a certifiable variance advantage over direct sampling at the full computational budget. The sequential method audits uniformly sampled unseen records, retains their observed totals, and estimates the remaining stratum totals with independent production samples. Every screened method pays for screening, auditing and production.

Author: Cemil Emre Yavas, School of Computing, Georgia Southern University. Correspondence: cemil@fairesresearch.org. ORCID: https://orcid.org/0009-0006-9552-1731.

## Run the research

Use Python 3.12 and the pinned numerical dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/reproduce.py --workers 8
```

The command checks the mathematical implementations, freshly recomputes all 48 three-model configurations and 24 large-diffusion configurations, runs the TS-Neyman comparison on all 48 three-model configurations, repeats the optional-stopping enumeration and the declared zero-error/misspecification cases, and compares the results with preserved reference CSV files. Each stochastic configuration uses 1,000 independent audit paths. Sequential residual estimators also have 10 independently simulated production outcomes per audit for an empirical check. The main replay command uses `--fresh`, so existing result archives do not substitute for recomputation. Verification results are saved in `revision/checks/reproduction_validation.json` and `revision/checks/sampling_audit.json`.

To check the bundled calculations and mathematical tests (saving `revision/checks/bundled_validation.json`):

```sh
python code/reproduce.py --check-only --workers 8
```

To regenerate all four scientific input/output ensembles before repeating the sampling experiments:

```sh
python code/reproduce.py --workers 8 --regenerate-data
```

To repeat the original fixed-audit study as an additional comparison:

```sh
python code/reproduce.py --workers 8 --fixed-audit-study
```

Eight independent CPU workers are used by default. Numerical solvers use one BLAS thread per process; TS-Neyman parallelizes independent replicates with compiled CPU threads. GPU computation is not required. The generated data and reference results are included, so downloading datasets is unnecessary. Full fresh replay and optional data regeneration are sustained computations; runtime depends on the processor and worker count.

## Research contents

- `revision/code/sequential_certificate.py`: finite-population confidence sequences, exact integer confidence-set endpoints, conditional-variance ratios with retained audit totals, integer production-allocation search, and exact rational verification.
- `revision/code/audit_policy.py`: adaptive sensitivity scheduling, a prespecified 90/10 schedule, fixed-audit controls, checkpoint stopping, and production designs on both certified and uncertified paths.
- `revision/code/run_sequential.py`: all 72 scientific configurations, paired audit permutations, full-budget accounting, estimator outcomes, and per-path records.
- `revision/code/ts_neyman.py`: the published posterior-sampling allocation rule, independent seed streams, small-population exact comparisons, and finite-budget bias/MSE evaluation.
- `revision/code/optional_stopping_stress.py`: dynamic programming over all feasible binary count paths, comparing anytime confidence sequences with repeatedly evaluated fixed-time hypergeometric intervals.
- `revision/code/sequential_stress_cases.py`: 126 zero-error evidence-scaling cases and 6,000 fixed-prior misspecification audits spanning aligned, uninformative, inverted and small-positive-stratum scenarios.
- `revision/code/test_sequential_certificate.py` and `check_adaptive_paths.py`: exact small-population coverage and adaptive-path checks, variance identities, numerical bound checks, allocation comparisons, and census cases.
- `revision/code/audit_sequential_results.py`: independent reconstruction of variance ratios and statistical summaries from the populations and stored per-path observations.
- `revision/code/generate_large_pde.py`: an independent 131,072-case diffusion ensemble, a separate 32,768-case threshold-design ensemble, and grid-refinement checks.
- `revision/code/online_benchmark.py`: an on-demand diffusion solver experiment with separate query caches, full-pipeline timing, randomized method order, and subsequent full-reference validation.
- `revision/code/audit_online.py`: independent reconstruction of input seeds, audit and production indices, exact queries, estimates, variances, budgets and the reported variance-times-mean-runtime ratios.
- `revision/code/analyze_online.py`: 5,000 paired repetition-block bootstrap resamples for uncertainty in the online efficiency comparison.
- `revision/data/`: the large diffusion ensemble and numerical-generation metadata.
- `revision/results/sequential/` and `sequential_large/`: 912 and 456 method-summary rows, respectively, plus compressed per-path arrays and configuration metadata.
- `revision/results/ts_neyman/`: 48 configuration summaries, estimates, allocations, acquired event counts, seeds, and Monte Carlo uncertainty.
- `revision/results/online/`: complete solver query ledgers, validated estimates and variances, actual timing observations, summary tables and provenance metadata.
- `revision/results/reference_*_summary.csv`: preserved numerical reference summaries used by the reproduction checks.
- `revision/checks/`: mathematical and sampling verification records, complete optional-stopping tables, and source/data/reference checksums in `package_integrity.json`.
- `code/`, `data/`, `results/` and `checks/`: the original fixed-audit benchmark and its numerical models. `README_fixed_audit.md` describes that complete comparison; `code/reproduce_fixed_audit.py` runs it directly.
- `DATA_DICTIONARY.md`: archive arrays, summary columns, and units.
- `LICENSE`, `CITATION.cff` and `requirements.txt`: reuse terms, versioned citation metadata, and numerical dependencies.

## Scientific ensembles

| Ensemble | Evaluation cases | Independent design cases | Model |
|---|---:|---:|---|
| Diffusion | 32,768 | 2,048 | Elliptic diffusion with random conductivity; 64-by-64 reference and 8-by-8/4-by-4 surrogate interior grids |
| Oscillator | 65,536 | 8,192 | Forced nonlinear oscillator with fine and lower-fidelity integration |
| Epidemic | 65,536 | 8,192 | Seasonal susceptible-infectious dynamics with fine and coarse integration |
| Large diffusion | 131,072 | 32,768 | Independent diffusion inputs and refined extreme-response checks |

Each fixed threshold is obtained from a separate design ensemble. The three-model experiment uses nominal tail probabilities 0.1, 0.03, 0.01 and 0.003; large diffusion adds 0.001 and 0.0003. The actual event counts are stored and can differ from those design targets. Both work budgets, 25% and 50% of a reference census, are evaluated with accurate and coarse surrogates. The fixed ledger `data/cost_model.json` preserves the computational work scenario when data are regenerated. Grid refinement assesses discretization in the declared numerical models.

## Statistical target and result fields

The target is the event frequency of a fixed generated ensemble. Audited observations contribute their exact sum. Independent production samples estimate the unaudited stratum totals, so the residual estimator remains conditionally unbiased after adaptive auditing. The certificate concerns that conditional production variance, divided by direct-SRS variance at the full budget. Simultaneous 95% coverage applies to audit times and the two strata within one prespecified deployment.

The confidence sequence uses a frozen half-spike, half-uniform prior over the integer stratum event count. The spike represents perfect surrogate classification; the full-support component preserves coverage after classification errors. A uniform-only mixture is included as an ablation. Fixed-time hypergeometric intervals are used at a fixed audit count in their valid control; repeated evaluation is studied separately in the optional-stopping experiment.

`mean_ratio` averages exact conditional variance ratios over every audit path, including uncertified paths, and therefore estimates unconditional MSE relative to direct SRS for the conditionally unbiased residual estimator. `ratio_se` is its Monte Carlo standard error across independent audits. `empirical_mse_ratio` checks this quantity using production draws. These draws share the audit history, so squared-error uncertainty is clustered by audit. `approval_rate`, `false_approval`, `harmful`, `coverage_failures` and `bound_failures` describe distinct events. In the replay summaries, `coverage_failures` counts failures at the terminal audit; the optional-stopping tables separately report `anytime_noncoverage` across all looks. Certification does not imply that every uncertified path has lower variance. The sensitivity schedule is a heuristic, and exact rational arithmetic verifies its selected bound rather than global stopping optimality.

TS-Neyman uses every acquired outcome in its adaptive stratum means. Its table reports unconditional empirical bias and MSE, with one estimate per independent replicate and frozen parameters `m0=2`, `nu0=2`, `s0sq=0.25`. It is not assigned the residual estimator's conditional-variance certificate. For trials with no observed errors, the normal MSE upper endpoint is undefined; a separate conservative zero-occurrence bound is supplied.

CSV comparisons use relative tolerance 2e-10 and absolute tolerance 2e-12. TS runtime and thread-count columns are recorded but are not equality targets. Statistical decisions use the fixed cost ledger. Numerical libraries are pinned to support deterministic reconstruction of random streams and arrays.

## On-demand timing

To repeat the complete solver experiment after the statistical replay:

```sh
python code/reproduce.py --workers 8 --online
```

A timing session can also be run directly into a fresh directory:

```sh
python revision/code/online_benchmark.py --workers 8 --reps 20 --size 8192 --budget 2048 --cost-model data/cost_model.json --design-metadata data/pde2d_metadata.json --output revision/results/online_new_session
```

The experiment computes surrogate outputs afresh and obtains high-resolution outputs only through requested solver calls during each timed run. It uses 8,192 fresh inputs, a 2,048-reference-equivalent work budget, two coarse grids, and two tail thresholds. Methods run in randomized order within paired repetitions. Screening, auditing, confidence calculations, allocation, production and final estimation are timed. The primary worker pool is explicitly warmed, with startup and warmup recorded separately. Cold-pool sensitivity runs include worker startup, solver initialization and teardown in their elapsed time. Query records retain record identifiers, values, batches, unique evaluations and cache checks. Full reference outputs are obtained after timed runs for validation. Elapsed time is a measured outcome at a fixed work budget; it is not a deterministic equal-wall-time guarantee. Run timing sessions without concurrent computational jobs.

Online efficiency is the product of mean conditional variance and mean elapsed time, divided by the corresponding product for direct sampling. `efficiency_bootstrap.csv` gives paired repetition-block percentile intervals from 5,000 resamples with seed 2026120341. The same resampled repetition indices are used for each method and its direct comparator. These intervals describe repeated sampling and timing within the fixed numerical ensemble.

## Methodological sources

The confidence-sequence construction builds on Waudby-Smith and Ramdas, *Confidence sequences for sampling without replacement* (NeurIPS 2020), https://proceedings.neurips.cc/paper/2020/hash/e96c7de8f6390b1e6c71556e4e0a4959-Abstract.html. The sequential allocation control implements Algorithm 1 of Morikawa, Pervin and Kim, *TS-Neyman: Posterior Sampling for Adaptive Stratified Estimation* (2026), https://arxiv.org/abs/2606.08418. Retaining known observations while estimating the remaining total follows established finite-population sampling principles; the work focuses on the full-cost variance approval criterion and its empirical tradeoffs.

## Citation and license

Use `CITATION.cff` for the versioned software citation. Code and generated benchmark files are distributed under the MIT license in `LICENSE`.
