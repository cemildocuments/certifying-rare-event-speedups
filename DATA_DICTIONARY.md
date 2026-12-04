# Research data dictionary

## Scientific populations

The NPZ scientific datasets store `inputs`, `design_inputs`, `high`, `accurate`, `coarse`, and `design_high`. Rows of `inputs` are the fixed evaluation population; `design_inputs` is an independent threshold-design sample. Response arrays are aligned with their corresponding input rows. A threshold is a quantile of `design_high`, using NumPy's linear quantile rule, and an event is a response strictly greater than that threshold. `refined_indices` and `refined_check` pair selected evaluation rows with a finer reference solve. Large diffusion also identifies the outcome-unselected and extreme-response refinement subsets separately. Metadata records model equations, dimensions, seeds, numerical resolutions, and refinement results.

`data/cost_model.json` contains frozen high- and low-fidelity per-case timing coefficients. A complete cheap pass is charged as `ceil(population size * low cost / high cost)` reference-equivalent calls. This accounting defines the work comparison. Measured elapsed times are reported in seconds separately.

## Sequential archives

Each `revision/results/sequential/` or `sequential_large/` NPZ file represents one model, surrogate, nominal tail and work budget. Its `config` field is JSON containing stratum sizes and event totals, the threshold, screen cost and budget. For each method, keys use the prefix `method__`:

| Suffix | Shape | Meaning |
|---|---|---|
| `audit` | replicates by 2 | Unique audit draws from predicted-negative and predicted-positive strata |
| `success` | replicates by 2 | Reference events observed in those audit draws |
| `allocation` | replicates by 2 | Final production draws in each stratum |
| `upper` | replicates | Verified upper bound on conditional variance divided by full-budget direct-SRS variance |
| `ratio` | replicates | True conditional variance ratio calculated from the complete evaluation population |
| `coverage` | replicates | Whether both terminal confidence intervals contain their true stratum event totals |
| `stages` | replicates | Number of audit checkpoints evaluated |
| `error` | replicates by 10 | Final estimate minus the fixed ensemble event frequency, for independent conditional production draws |

The `discard512` ablation independently samples production from the original full strata. Other audited methods sample remaining records and include exact audited event totals in their estimator. Method names ending `_half` use a variance-ratio approval target of 0.5; other methods use 1.0.

The matching CSV contains 19 method rows per configuration. `mean_ratio` and `ratio_se` summarize the true per-audit variance ratios. `empirical_mse_ratio` and `bias` summarize production outcomes. `approval_rate` is the proportion of upper bounds meeting the target. `false_approval` counts approvals whose actual conditional ratio exceeds that target; `harmful` counts ratios above one over every path. `bound_failures` counts ratios above their reported upper bound. `coverage_failures` refers to the terminal rectangle. `mean_audit`, `median_audit` and `mean_stages` describe evidence acquisition.

The unaudited proportional row is an analytic comparator with `reps=0`, zero Monte Carlo standard error and undefined approval rate. Its `harmful` value is a single configuration-level indicator. Audited rows use 1,000 independent replicate paths. The variance of an average over paths is distinct from uncertainty in the underlying finite-population event probability.

## TS-Neyman archives

Each configuration NPZ contains `estimates`, `allocation`, `successes`, `seeds`, `populations`, `events`, `budget`, `screen_cost`, `reference_calls`, `threshold`, `event_probability` and `direct_variance`. `estimates.npy` stacks the 48 estimate vectors in `configuration_order.json` order. `replicates.npz` stores stacked estimates, allocations and seeds.

Summary bias and MSE are calculated from one terminal adaptive estimate per independent replicate. MSE-ratio standard errors use the sample variance of squared errors, divided by direct-SRS variance. Confidence intervals describe Monte Carlo precision of those performance estimates. `all_observed_errors_zero` marks configurations with no observed error in the sampled replicates. `zero_error_mse_ratio_upper95` then gives a conservative upper bound derived from the zero-occurrence probability and the maximum possible squared error. `certificate` is `none` for this comparison.

## Optional-stopping enumeration

`revision/checks/optional_stopping/results.csv` reports every declared hidden-event count, population size, work budget, screen-cost setting and confidence rule. `approval_probability`, `false_approval_probability`, `abstention_probability`, and `mean_negative_audit` are calculated by recursion over feasible binary count paths. `anytime_noncoverage` is the probability that truth is excluded at any audit prefix, whether or not that path would have stopped earlier. The positive stratum is fully audited, so the negative stratum receives the entire error allowance. The enumeration is exhaustive over count paths; transition probabilities are evaluated in floating-point arithmetic.

## Online solver records

An online session stores generated inputs, per-run query archives, run records, validated run records, a method summary, and metadata. Query archives contain the acquired record identifiers and corresponding high-grid values. Each run has its own cache. Timing fields separate screening, auditing, production, policy overhead, and total elapsed seconds. `charged_work` counts the screen charge plus requested high-resolution solves; `high_unique` and `cache_hits` verify distinct queries. The warm-pool regime and cold-pool sensitivity have separate labels. Full-reference labels, computed after timed runs, determine the actual finite-population probability and each estimator's conditional variance.

`efficiency_bootstrap.csv` contains the online efficiency point estimate, its paired-block percentile interval, the corresponding variance-ratio interval, mean runtimes and approval counts. The efficiency statistic is E[V] times E[T] divided by V_direct times E[T_direct], estimated by repetition means. The bootstrap uses common sampled repetition indices across methods and the direct comparator within each condition. `bootstrap_metadata.json` records the seed, resample count, statistic, block sizes, and source checksums.
