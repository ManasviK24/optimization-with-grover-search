# Optimization with Grover Search

**Quantum minimum finding and combinatorial optimization with MaxCut**

A mathematical and computational investigation of Grover adaptive search, from amplitude amplification and quantum minimum finding to reversible oracle construction, numerical experiments and statistical analysis.

**Manasvi Kumar** · MSc Scientific Computing, Technische Universität Berlin  
Project 13 · Quantum Information Theory and Quantum Computing · Winter Semester 2026/27

## Research objective

How does the oracle query cost of Grover adaptive search for MaxCut scale with graph size, and how does it compare with classical exhaustive search and uniform sampling without replacement?

The investigation combines mathematical derivations, a reusable Python implementation, exact analytical reference models and controlled computational experiments. It follows the progression from Grover search to the BBHT algorithm for unknown solution counts and the Dürr and Høyer minimum finding algorithm.

## Mathematical formulation

For an undirected, unweighted graph $G=(V,E)$ with $n=|V|$, the binary MaxCut objective is

$$
C_G(x)=\sum_{\lbrace u,v\rbrace\in E}(x_u\oplus x_v),\qquad C^*=\max_{x\in\lbrace 0,1\rbrace^n}C_G(x).
$$

Fixing the first vertex assignment to zero removes global complement symmetry, leaving $N=2^{n-1}$ candidate assignments. The adaptive algorithm uses the current cut value as a threshold, marks strict improvements, applies randomized amplitude amplification and verifies each measured candidate before updating the incumbent.

| Method | Theoretical oracle query complexity |
|---|---:|
| Classical exhaustive enumeration | $\Theta(N)$ |
| Quantum minimum finding with bounded error | $O(\sqrt{N})$ |

The analysis uses two query models: logical queries $Q_1=1+Q_p+Q_v$ and objective value queries $Q_2=1+2Q_p+Q_v$, where $Q_p$ counts phase applications and $Q_v$ counts candidate verification evaluations. The initial evaluation is included in both models. Objective value accounting charges computation and uncomputation during phase marking and is used for the principal reliability comparison.

## Computational investigation

The main experiment uses 288 Erdős–Rényi graphs, with 24 independent instances in each combination of four graph sizes and three edge probabilities.

| Configuration | Value |
|---|---|
| Vertices | 6, 8, 10, 12 |
| Edge probabilities | 0.25, 0.50, 0.75 |
| Reduced search spaces | 32, 128, 512, 2,048 |
| Main quantum trajectories | 152,640 |
| Main classical trajectories | 28,800 |
| Separate pilot quantum trajectories | 11,040 |

The implementation includes an explicit state vector simulator, a reversible objective register and a probability simulator that samples the exact ideal Grover measurement distribution. The latter enables large ensembles of stochastic trajectories while retaining the represented oracle counts. The adaptive search controller accesses the threshold oracle rather than the optimum or marked count.

The experiments measure first arrival cost, success probability within a prescribed query budget and the budget needed for a common target reliability. Exact expectation, second moment and finite budget probability recurrences provide independent analytical references.

## Results

### Oracle query scaling

Mean first arrival costs, averaged across 72 graphs of each size:

| Vertices | Candidates | Classical exhaustive | Classical first arrival | Quantum logical | Quantum value |
|---:|---:|---:|---:|---:|---:|
| 6 | 32 | 32 | 9.90 | 7.24 | 9.08 |
| 8 | 128 | 128 | 37.87 | 15.68 | 21.44 |
| 10 | 512 | 512 | 159.02 | 34.44 | 51.50 |
| 12 | 2,048 | 2,048 | 620.14 | 68.40 | 109.61 |

![Query scaling across graph sizes](results/figures/nb08_query_scaling.png)

Across the three graph densities, the fitted logical query exponents range from 0.528 to 0.570 and the fitted value query exponents range from 0.586 to 0.632, with the reduced search space $N$ as the scaling variable. These fits describe the investigated finite sizes.

### Matched reliability

At 90% target success, analytical graph specific budget comparisons using objective value accounting favour quantum adaptive search on 283 of 288 graphs. Four graphs tie and one favours classical sampling. Among the twelve vertex graphs, the median classical to quantum query budget ratio is **6.535**, with a 95% stratified graph bootstrap interval of [6.385, 6.693].

![Equal reliability query comparison](results/figures/nb08_equal_reliability.png)

### Common budget experiment

A common value query budget of $\lceil8\sqrt{N}\rceil$ was selected on a calibration subset and evaluated on 144 held out graphs. For the 36 twelve vertex graphs in that subset, observed quantum success was **99.50%**, compared with an exact classical success probability of **43.98%**, averaged across graphs at the same budget.

![Common budget success across graph sizes](results/figures/nb08_common_budget_by_size.png)

### Structural and statistical analysis

Optimal multiplicity is strongly associated with expected search cost, while the distribution of intermediate objective values explains additional variation. At twelve vertices, thresholds with improving fraction at most 5% account for approximately 92.57% of aggregate expected search cost excluding initialization. Notebook 08 develops the second moment analysis, variance decomposition, structural associations and uncertainty estimates.

First arrival is a diagnostic measurement identified using the reference optimum. Operational search instead returns the best verified incumbent within its allocated budget. The results quantify ideal oracle query advantage over the specified classical search baselines, rather than hardware runtime.

## Notebook sequence

All eight notebooks contain their executed results, mathematical development and numerical illustrations.

| Notebook | Content |
|---|---|
| [01 · Grover foundations](notebooks/01_grover_foundations.ipynb) | Phase oracle, diffusion, amplitude evolution and query complexity |
| [02 · Amplitude amplification](notebooks/02_amplitude_amplification.ipynb) | Multiple marked states, conditional uniformity, optimal and randomized iteration counts |
| [03 · BBHT search](notebooks/03_bbht_search.ipynb) | Unknown solution counts, adaptive search windows, expected cost and finite budgets |
| [04 · Quantum minimum finding](notebooks/04_quantum_minimum_finding.ipynb) | Dürr and Høyer algorithm, rank visitation, repeated objectives, cost and success recurrences |
| [05 · MaxCut formulation](notebooks/05_maxcut_formulation.ipynb) | Binary, Laplacian and Ising formulations, symmetry and objective distributions |
| [06 · Grover adaptive MaxCut](notebooks/06_grover_adaptive_maxcut.ipynb) | Reversible oracle, simulation backends, adaptive optimizer and pilot experiments |
| [07 · Computational experiments](notebooks/07_computational_experiments.ipynb) | Full graph ensemble, oracle accounting, reliability budgets, replication and scaling |
| [08 · Numerical results and discussion](notebooks/08_numerical_results_and_discussion.ipynb) | Second moments, statistical analysis, graph structure and scientific conclusions |

## Repository contents

```text
├── notebooks/                     # Eight executed scientific notebooks
├── src/                           # Shared Python implementation
├── tests/                         # Regression and archive verification
├── results/
│   ├── raw/                       # Graph instances, trajectories and manifests
│   ├── processed/                 # Numerical and analytical summaries
│   └── figures/                   # Fourteen scientific figures
├── literature/                    # Primary literature guide
├── references.bib
├── requirements.txt
├── requirements-lock-windows.txt
├── constraints-recorded.txt
├── REPRODUCIBILITY.md
└── CITATION.cff
```

## Installation and verification

Use Python 3.12. To reproduce the verified Windows environment, run from the project root in PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-lock-windows.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
.venv\Scripts\python.exe tests/verify_project.py
.venv\Scripts\python.exe -m jupyterlab
```

On Linux or macOS with Python 3.12:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
.venv/bin/python tests/verify_project.py
.venv/bin/python -m jupyterlab
```

The Windows dependency snapshot was captured from a clean Python 3.12.0 environment in which all five regression tests and the complete archive integrity and semantic verification passed. The four primary package versions are also pinned in `requirements.txt` for portable installation.

The saved notebooks and exported results can be inspected without running new experiments. To regenerate the results, use a separate working copy and execute the notebooks in numerical order, including Notebook 07 before Notebook 08. See the [reproducibility and data guide](REPRODUCIBILITY.md) for the execution protocol, experimental seeds, data definitions and provenance records.

## Primary literature

1. L. K. Grover, *A Fast Quantum Mechanical Algorithm for Database Search*, STOC, 1996. [arXiv:quant-ph/9605043](https://arxiv.org/abs/quant-ph/9605043).
2. M. Boyer, G. Brassard, P. Høyer and A. Tapp, *Tight Bounds on Quantum Searching*, 1996. [arXiv:quant-ph/9605034](https://arxiv.org/abs/quant-ph/9605034), version 1.
3. C. Dürr and P. Høyer, *A Quantum Algorithm for Finding the Minimum*, 1996. [arXiv:quant-ph/9607014](https://arxiv.org/abs/quant-ph/9607014), version 2 (1999).

See the [literature guide](literature/README.md) and [BibTeX references](references.bib) for the source material. Citation metadata for this implementation is provided in [CITATION.cff](CITATION.cff).

**Reuse:** No license has been selected. Public visibility alone does not grant reuse permissions.
