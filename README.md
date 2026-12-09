# Optimization with Grover Search

**Quantum minimum finding, adaptive threshold dynamics and oracle query complexity for MaxCut**

MaxCut seeks a partition of a graph into two sets with as many edges as possible crossing between them. The challenge studied here is finding an optimum with fewer queries than exhaustive enumeration. A query is a call to evaluate a candidate or, in the quantum search model, to mark candidates satisfying a condition.

Grover search can accelerate the search for candidates satisfying a condition. In optimization, that condition changes whenever a better partition is found. The number of possible improvements is unknown and decreases with each strict improvement.

Starting from Grover search, this project develops the mathematical formulation of Dürr and Høyer minimum finding, implements adaptive search for MaxCut and studies its cost and reliability.

**Manasvi Kumar** · MSc Scientific Computing, Technische Universität Berlin

[**Overview**](#research-overview) · [**Mathematics**](#mathematical-framework) · [**Implementation**](#computational-architecture) · [**Results**](#results-and-interpretation) · [**Notebooks**](#notebook-roadmap) · [**Reproduce**](#reproduction-and-verification)

## Research overview

**288 graph instances · 192,480 simulated search trajectories · 3 simulation backends · 8 executed notebooks**

Classical references are exhaustive enumeration and uniform sampling without replacement (sampling each candidate at most once). All reported costs count oracle queries, not physical execution time.

| Principal finding | Interpretation |
|---|---|
| **620.14 vs 109.61** mean queries at twelve vertices | Observed objective value queries for classical sampling versus adaptive quantum search until an optimum is first encountered, not certified. |
| **283 of 288 graphs** | Analytically calculated budgets favour quantum search at a 90% probability of returning an optimum, using objective value queries. |
| **6.535** median budget ratio at twelve vertices | Classical sampling requires about 6.5 times the quantum query budget at 90% target success. |
| **99.50% vs 43.98%** | Observed quantum success versus exact classical probability on 36 held out twelve vertex graphs at the same budget. |
| **92.57%** of expected search cost at twelve vertices | Share attributable to thresholds where at most 5% of candidates improve the current solution, excluding initialization. |

## Research objective

**How does the oracle query complexity of Grover adaptive search for MaxCut scale with problem size, and how does it compare with classical search?**

The numerical study tests finite size behaviour against the established theoretical bound. Reliability comparisons account for probabilistic outcomes; mathematical cost models explain differences between graphs.

## From Grover search to adaptive optimization

For an undirected, unweighted graph $G=(V,E)$ with $n=|V|$, the binary variable $x_u$ indicates the set containing vertex $u$. The cut counts edges joining different sets:

$$
C_G(x)=\sum_{\lbrace u,v\rbrace\in E}(x_u\oplus x_v),\qquad C^*=\max_{x\in\lbrace 0,1\rbrace^n}C_G(x).
$$

Swapping the two sets preserves the cut. Fixing the first vertex to zero therefore leaves $N=2^{n-1}$ representatives without losing any attainable cut value. Minimizing $F(x)=-C_G(x)$ is equivalent to maximizing the cut.

The algorithm starts with a uniform random candidate of cut value $\tau$. A threshold oracle marks candidates with better cuts by changing their quantum phase. If $t$ candidates are marked, the probability of measuring an improvement after $j$ Grover iterations is

$$
P(j)=\sin^2((2j+1)\theta),\qquad \sin^2\theta=\frac{t}{N}.
$$

With $t$ unknown, the Boyer, Brassard, Høyer and Tapp (BBHT) procedure randomizes the iteration count within a growing window. Each verified improvement updates the threshold and resets the window. A suitably chosen global query budget yields bounded error minimum finding, meaning that the returned solution is optimal with at least a specified constant probability.

| Method | Theoretical oracle query complexity |
|---|---:|
| Classical exhaustive enumeration | $\Theta(N)$ |
| Quantum minimum finding with bounded error | $O(\sqrt N)$ |

These are unstructured oracle model costs on the reduced search domain. Since $N=2^{n-1}$, the corresponding bounds in terms of vertex count are

$$
Q_C(n)=\Theta(2^{n-1}),\qquad Q_Q(n)=O(2^{(n-1)/2}).
$$

The quadratic improvement in search space size reduces the exponent in the corresponding vertex count bound by half; it does not yield a polynomial time algorithm for MaxCut.

## Mathematical framework

### Counting the cost of a search

The incumbent is the best solution found so far. Let $Q_p$ count phase markings and $Q_v$ count candidate verifications. Including one initialization query, the two cost models are

$$
Q_a=1+aQ_p+Q_v,\qquad a\in\lbrace 1,2\rbrace.
$$

The logical model ($a=1$) charges one query per phase marking; the objective value model ($a=2$) charges for computing and reversing the objective value. Reliability comparisons use the latter.

### Objective distributions and expected optimization cost

Graphs of the same size can differ in difficulty because their intermediate cut values determine the available improvements.

Order the distinct cut values from best to worst, $c_1>\cdots>c_k$. Let $d_i$ count candidates with value $c_i$, and let $b_i=\sum_{h=1}^i d_h$. At a nonoptimal level $i$, exactly $b_{i-1}$ candidates improve the current cut. Conditional on success, the next candidate is uniform over this improving set.

With uniform initialization and unrestricted improvement searches up to first arrival at an optimum, the probability of visiting level $i$ is $d_i/b_i$. Combining this probability with the expected cost of an improvement search gives

$$
\mathbb E[T_a\mid G]=1+\sum_{i=2}^{k}\frac{d_i}{b_i}e_0^{(a)}(b_{i-1}).
$$

Here $T_a$ counts queries through first arrival at an optimum. The term $e_0^{(a)}(t)$ is the expected cost of finding and verifying an improvement from the initial BBHT window with $t$ marked candidates. Each threshold contributes in proportion to its visitation probability.

By contrast, the expected cost of first encountering an optimum under classical uniform sampling without replacement is

$$
\mathbb E[T_C\mid G]=\frac{N+1}{d_1+1}.
$$

The classical expression depends only on the search dimension and the number of optimal representatives. The adaptive quantum model also depends on the intermediate objective distribution.

### Stochastic models and independent verification

To quantify variability as well as mean cost, the analysis derives first and second moment recurrences and a separate recurrence for finite budget success.

An independent absorbing Markov chain verifies the unrestricted cost moments. Its transient states $(i,s)$ encode the nonoptimal objective level and BBHT round; reaching an optimum is absorption. Conditioning on one attempt gives

$$
(I-P)e=c_1,\qquad (I-P)h=c_2+2Ce.
$$

$P$ is the transient transition matrix, $C$ weights those transitions by immediate query costs, and $c_1,c_2$ are immediate cost moment vectors including absorption. Solutions $e,h$ give the mean and second raw moment of remaining cost. The solutions are checked under both query models against backward recurrences for every ordered positive multiplicity composition of dimensions four and eight.

The law of total variance then separates randomness within individual graph instances from differences in their expected search costs.

See [Notebook 04](notebooks/04_quantum_minimum_finding.ipynb) and [Notebook 08](notebooks/08_numerical_results_and_discussion.ipynb) for the derivations and numerical checks.

## Computational architecture

A shared Python controller manages search windows, verification, thresholds and budgets without access to the optimum or the improving count. Three simulation backends represent the search mechanism:

| Simulation backend | Purpose |
|---|---|
| Explicit state vector | Directly evolves amplitudes under phase marking and diffusion. |
| Reversible objective register | Computes the cut through edge controlled modular additions, marks improvements and reverses the auxiliary computation. |
| Exact probability simulation | Samples the ideal Grover measurement distribution without repeating full state vector evolution for every experimental trial. |

The reversible threshold oracle is implemented on the joint candidate and value registers as

$$
O_\tau=U_C^\dagger(I\otimes P_\tau)U_C.
$$

$U_C$ computes the cut, $P_\tau$ changes the phase of improvements, and $U_C^\dagger$ reverses the auxiliary computation (uncomputation), returning the value register to zero.

The first two backends validate the measurement distribution sampled by the third, which keeps its objective tables and marked sets internal. Probability simulation preserves the ideal measurement probabilities and represented query counts without requiring physical quantum execution. See the [source implementation](src/grover_maxcut.py) and [Notebook 06](notebooks/06_grover_adaptive_maxcut.ipynb).

## Experimental methodology

The ensemble contains 24 independent Erdős Rényi graph realizations for each combination of size and edge probability, including disconnected graphs.

| Parameter | Value |
|---|---|
| Vertices | 6, 8, 10, 12 |
| Edge probabilities | 0.25, 0.50, 0.75 |
| Reduced search spaces | 32, 128, 512, 2,048 |
| Main quantum trajectories | 152,640 |
| Main classical trajectories | 28,800 |
| Separate pilot quantum trajectories | 11,040 |

The comparison distinguishes three measurements:

* **First arrival:** queries until an optimum is first encountered, identified using the reference optimum for analysis only.
* **Bounded success:** the probability of returning an optimum after running with a prescribed query budget.
* **Matched reliability:** the first integer budget at which each method attains a specified success probability.

For algorithm $A$, let $P_A(L\mid G)$ denote the probability of returning an optimum with budget $L$. The matched budget at target probability $p_0$ is

$$
L_A^*(G,p_0)=\min\lbrace L:P_A(L\mid G)\geq p_0\rbrace.
$$

Integer scanning is necessary because clipping the final search window can make quantum success nonmonotonic. First arrival is diagnostic; the operational algorithm instead returns its best verified incumbent within budget. Independent trial streams validate the analytical success models.

## Results and interpretation

### Oracle query scaling

| Vertices | Candidates | Classical exhaustive | Classical first arrival | Quantum logical | Quantum value |
|---:|---:|---:|---:|---:|---:|
| 6 | 32 | 32 | 9.90 | 7.24 | 9.08 |
| 8 | 128 | 128 | 37.87 | 15.68 | 21.44 |
| 10 | 512 | 512 | 159.02 | 34.44 | 51.50 |
| 12 | 2,048 | 2,048 | 620.14 | 68.40 | 109.61 |

*Mean first arrival costs across 72 graphs per size; exhaustive enumeration cost shown separately.*

![First arrival and exhaustive query cost scaling](results/figures/nb08_query_scaling.png)

*Figure 1. Observed query costs, exact quantum value expectations and a normalized square root reference. The vertical axis is logarithmic.*

Quantum first arrival cost grows more slowly than either classical reference across the tested sizes. Fitted exponents in $N$ range from 0.528 to 0.570 for logical queries and 0.586 to 0.632 for objective value queries across densities. These finite size fits complement, rather than establish, the theoretical bound.

### Comparing at equal reliability

At 90% target success, analytical objective value budgets favour quantum search on 283 graphs, tie on four and favour classical sampling on one. For twelve vertex graphs, the median classical to quantum budget ratio is 6.535, with a 95% stratified graph bootstrap interval of [6.385, 6.693].

![Query budget ratio at equal reliability across graph sizes](results/figures/nb08_equal_reliability.png)

*Figure 2. Median classical to quantum budget ratios at 50%, 90% and 95% target success. Error bars show 95% stratified graph bootstrap intervals; ratios above one favour quantum search.*

### Reliability under a common budget

The exact graph specific budgets calculated here use the objective distribution. To obtain a rule depending only on $N$, half the graphs in each size and density stratum calibrate the budget $L=\lceil c\sqrt N\rceil$. The smallest $c$ in $\lbrace 2,4,8\rbrace$ reaching 90% mean calculated success is selected, then evaluated on the other 144 graphs.

The calibration mean for $c=4$ was 89.9927%, just below the 90% target. Thus $c=8$ was the smallest tested multiplier meeting the criterion, not necessarily the smallest possible multiplier. It gives 363 objective value queries at twelve vertices. Across the 36 held out graphs of that size, observed and calculated quantum success are 99.50% and 99.55%; exact classical success is 43.98%.

![Held out common budget success probabilities](results/figures/nb08_common_budget_by_size.png)

*Figure 3. Observed quantum success (points) and exact quantum and classical probabilities (lines), averaged over the held out graphs at each size.*

At six vertices, the common budget is 46 queries for only 32 candidates, so classical sampling exhausts the search space and achieves 100% success.

A targeted replication at budget $L=\lceil2\sqrt N\rceil$ uses 100 new trials per graph on the full ensemble. Its mean observed success is 62.44%, compared with 62.57% calculated. This checks the largest aggregate residual found in the initial budget experiments.

### Where optimization cost accumulates

Grouping the analytical cost contributions by the improving fraction $t/N$ reveals where queries accumulate:

| Vertices | Aggregate expected search cost share from improving fractions of at most 5% |
|---:|---:|
| 6 | 30.68% |
| 8 | 68.80% |
| 10 | 85.19% |
| 12 | 92.57% |

![Expected search cost by fraction of improving candidates](results/figures/nb08_improving_fraction_contributions.png)

*Figure 4. Aggregate expected cost shares (left) and mean graph specific shares (right), excluding initialization. Blue represents improving fractions at most 5%, orange above 5% through 25%, and green above 25%.*

As graph size increases, rare improvements dominate expected cost. Counting successful updates alone misses this concentration of queries.

### Equal optimal multiplicity, different optimization dynamics

Two selected graphs illustrate this effect: both have six vertices, ten edges, maximum cut eight and one optimal representative.

| Quantity | Graph 17 | Graph 13 |
|---|---:|---:|
| Distinct objective levels | 5 | 7 |
| Expected classical first arrival | 16.50 | 16.50 |
| Expected quantum value first arrival | 13.47 | 15.35 |

![Objective histograms for matched graph instances](results/figures/nb08_matched_graph_histograms.png)

*Figure 5. Cut value distributions of ER_n06_p75_17 and ER_n06_p75_13. The histogram shows why identical optimal multiplicities need not imply identical adaptive search costs.*

Identical search dimensions and optimal multiplicities imply equal classical expected costs, but different improving sets yield different expected quantum costs. Notebook 08 extends this analysis to graph features, variance, covariance and solution quality.

## Conclusion

Across the tested graph sizes, Grover adaptive search shows slower growth in first arrival query cost than classical exhaustive enumeration and uniform sampling without replacement. The finite size scaling is consistent with the direction of the theoretical quadratic query improvement, though the fitted exponents do not establish an asymptotic bound. The matched reliability and common budget comparisons show that the observed query advantage generally persists when accounting for the probability of returning an optimum.

The analytical models explain why the cost varies between graphs: both the number of optimal candidates and the distribution of intermediate objective values matter. At larger tested sizes, most expected search cost arises from thresholds where improvements are rare.

These findings establish a query advantage within the investigated ideal oracle model and against the specified classical search strategies. They do not establish a runtime advantage on quantum hardware or superiority over specialized classical MaxCut algorithms.

## Notebook roadmap

Eight notebooks trace the development from Grover rotation to statistical models of adaptive optimization, with executed results.

| Notebook | Investigation |
|---|---|
| [01 · Grover foundations](notebooks/01_grover_foundations.ipynb) | Derive the phase oracle, diffusion and amplitude evolution. |
| [02 · Amplitude amplification](notebooks/02_amplitude_amplification.ipynb) | Analyze multiple marked states, conditional uniformity and iteration schedules. |
| [03 · BBHT search](notebooks/03_bbht_search.ipynb) | Search efficiently without knowing the number of marked candidates; derive expected costs and finite budgets. |
| [04 · Quantum minimum finding](notebooks/04_quantum_minimum_finding.ipynb) | Connect randomized search to threshold optimization, rank visitation, repeated objectives and exact reference recurrences. |
| [05 · MaxCut formulation](notebooks/05_maxcut_formulation.ipynb) | Develop binary, Laplacian and Ising formulations, symmetry reduction and objective distributions. |
| [06 · Grover adaptive MaxCut](notebooks/06_grover_adaptive_maxcut.ipynb) | Construct and validate the reversible oracle, simulation backends and budgeted optimizer. |
| [07 · Computational experiments](notebooks/07_computational_experiments.ipynb) | Evaluate query scaling and operational reliability across the full graph ensemble. |
| [08 · Numerical results and discussion](notebooks/08_numerical_results_and_discussion.ipynb) | Explain query costs using exact moments, objective distributions and statistical analysis. |

For theory, see Notebook 04; for implementation and results, see Notebooks 06 and 08.

## Reproduction and verification

Graph edge lists, seeds, raw trajectories, analytical references, statistical summaries and fourteen figures are preserved. All five regression tests and archive verification passed on Windows and Linux with Python 3.12.

Use `requirements.txt` for portable installation or `requirements-lock-windows.txt` for the verified Windows package versions.

<details>
<summary><strong>Windows installation</strong></summary>

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-lock-windows.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
.venv\Scripts\python.exe tests/verify_project.py
.venv\Scripts\python.exe -m jupyterlab
```

</details>

<details>
<summary><strong>Linux and macOS installation</strong></summary>

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
.venv/bin/python tests/verify_project.py
.venv/bin/python -m jupyterlab
```

</details>

View saved results directly or regenerate them in a separate working copy by running the notebooks in order. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the execution protocol, seeds, data definitions and provenance.

## Repository contents

| Location | Contents |
|---|---|
| [notebooks/](notebooks/) | Mathematical derivations and executed numerical studies |
| [src/](src/) | Shared algorithm and analytical reference implementation |
| [tests/](tests/) | Regression tests and archive verification |
| [results/raw/](results/raw/) | Graph instances, trial trajectories and manifests |
| [results/processed/](results/processed/) | Analytical and statistical results |
| [results/figures/](results/figures/) | Exported research figures |
| [literature/](literature/) | Primary literature guide |

## Academic context and references

Project 13 · Quantum Information Theory and Quantum Computing · Winter Semester 2026/27

This repository documents my individual mathematical and computational contribution to an ongoing paired academic project at Technische Universität Berlin. The final project presentation is pending.

1. L. K. Grover, *A Fast Quantum Mechanical Algorithm for Database Search*, STOC, 1996. [arXiv:quant-ph/9605043](https://arxiv.org/abs/quant-ph/9605043).
2. M. Boyer, G. Brassard, P. Høyer and A. Tapp, *Tight Bounds on Quantum Searching*, 1996. [arXiv:quant-ph/9605034](https://arxiv.org/abs/quant-ph/9605034), version 1.
3. C. Dürr and P. Høyer, *A Quantum Algorithm for Finding the Minimum*, 1996. [arXiv:quant-ph/9607014](https://arxiv.org/abs/quant-ph/9607014), version 2 (1999).

See the [literature guide](literature/README.md) and [BibTeX references](references.bib) for the source material. Citation metadata is provided in [CITATION.cff](CITATION.cff).

**Reuse:** No license has been selected. Public visibility alone does not grant reuse permissions.
