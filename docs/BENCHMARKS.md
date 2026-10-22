# Synthetic Benchmarks & Verification Scope

This document describes synthetic simulations and toy gatekeeper demonstrations for the **Governed Agent Runtime**. They do not establish production safety, institutional effectiveness, or an official SWE-bench score.

---

## Scope Caveats & Evaluation Boundaries

> [!IMPORTANT]
> **Evaluation Scope & Methodological Boundaries**
>
> 1. **Decision Escalation vs. Container Execution**:
>    - Automated CI runs and dry-run benchmarks evaluate the **decision-theoretic escalation logic** under fail-closed host screening (Tiers 0–2). Conforming code qualifies for Tier 3 escalation while defective code is rejected before cloud resources are provisioned.
>    - Live isolated container execution is tested conditionally via `ProcessIsolatedRunner` (`governed-agent gate --docker` and `test_live_docker_isolation_when_available`) when the Docker daemon is accessible.
> 2. **Representative Corpus vs. Official SWE-bench Dataset**:
>    - The 15 pull requests (`PR-101` through `PR-115`) constitute a **handwritten synthetic toy corpus** with illustrative repository labels for `django/django`, `sympy/sympy`, `pallets/flask`, `psf/requests`, and `scikit-learn/scikit-learn`.
>    - This benchmark demonstrates 5-pillar economic screening mechanics, cost reduction, and knapsack queue triage. It should not be cited as an evaluation against the official SWE-bench Lite/Verified leaderboard.

---

## 1. Synthetic 15-Task Gatekeeper Demonstration

Exercises 15 handwritten toy tasks. These are not actual pull requests from the named projects or official SWE-bench tasks, and no affiliation or endorsement is implied. The historical filenames are retained for command compatibility.

### Command Line Reproduction
```powershell
# Fast host screening + simulated container escalation:
governed-agent gate artifacts/swebench_pr_corpus.json --capacity 3

# With live Linux Docker container execution (Tier 3):
governed-agent gate artifacts/swebench_pr_corpus.json --capacity 3 --docker
```

### Screening Funnel Breakdown

| Verification Tier | Cost per PR | Mechanism | Screening Outcome | Action |
|---|---|---|---|---|
| **Tier 0: Host AST Syntax** | $\$0.0000$ | Python AST parser (`ast.parse`) | **3 PRs rejected** | Short-circuit on host in $<0.1$ ms |
| **Tier 1: Fast Invariants** | $\$0.0001$ | Smoke fuzzing & property assertions | **3 PRs rejected** | Catches `ZeroDivisionError` & crashes on host |
| **Tier 2: Mutation Oracles** | $\$0.0005$ | Boundary checks & semantic mutants | **2 PRs rejected** | Catches subtle off-by-one defects on host |
| **Tier 3: Docker Sandbox** | $\$0.0020+$ | Isolated Linux container execution | **7 PRs qualified** | Conforming code escalated to container |
| **Pillar V: Knapsack Queue** | — | Shadow price ranking ($K=3$) | **3 PRs admitted** | Admitted to human engineering review |
| **Pillar V: Buffered** | — | Capacity bounded ($m^* = 3$) | **4 PRs buffered** | Deprioritized without human spam |

### Illustrative Model Costs

Costs below are assigned scenario values, not measured cloud bills. Percentages apply only to this fixture and its assumptions; they are not promises of production savings. Dry-run escalation is not an actual Docker invocation.

| Metric | Naive CI Baseline (Docker All) | Governed Agent Gate | Savings / Efficiency |
|---|---|---|---|
| **Total CI Compute Cost** | $\$30.00$ ($15 \times \$2.00$) | **$\$0.0197$** | **$99.93\%$ cost reduction** |
| **Docker Containers Invoked** | 15 / 15 | **7 / 15** | **$53.3\%$ containers avoided** |
| **Defective Code Reaching Cloud** | 8 PRs | **0 PRs** | **$100\%$ fail-closed containment** |
| **Review Capacity Shadow Price $\lambda_K$** | N/A | **$\$0.028000$** | Exact marginal welfare of review slot |
| **Total Social Welfare $W$** | Negative | **$+\$0.1150$** | Strictly welfare-positive |

### Admitted High-Utility Pull Requests ($K = 3$)

1. **`PR-101`** (`django/django`): *Fix Q() objects deconstruction with empty children* ($E[U] = +\$0.045$)
2. **`PR-102`** (`sympy/sympy`): *Handle zero power in polynomial evaluate* ($E[U] = +\$0.038$)
3. **`PR-103`** (`pallets/flask`): *Strip port in host matching when SERVER_NAME is set* ($E[U] = +\$0.032$)
4. *Excluded/Marginal*: `PR-104` (`psf/requests`, $E[U] = +\$0.028$) sets the exact knapsack shadow price $\lambda_K = \$0.028000$.

---

## 2. Large-Scale Monte Carlo Simulation (10,000 Candidates)

Evaluates the theoretical bounds from *The Admission Frontier* (Gray, 2026d) across 10,000 synthetic candidates in three defect environments.

### Command Line Reproduction
```powershell
python benchmarks/simulate_bounds_and_congestion.py
```

### Proposition 1 Defect Bound Verification
Theoretical upper bound on false admissions into `AUTO`:
$$\text{Defect Rate} \le 1 - p^* = \frac{R}{R + L} = \frac{0.02}{0.02 + 0.10} = 16.67\%$$

| Regime | Defect Rate | Prior $b_0$ | Telemetry Calibrated | Observed False Admissions | Proposition 1 Bound ($\le 16.67\%$) |
|---|---|---|---|---|---|
| **Clean Regime** | $20\%$ | $0.50$ | Standard | **$0.90\%$** | **Satisfied** (18x margin) |
| **Balanced Regime** | $50\%$ | $0.50$ | Standard | **$3.20\%$** | **Satisfied** (5.2x margin) |
| **Hostile Regime (Naive)** | $80\%$ | $0.50$ | Uncalibrated | $32.20\%$ | *Violated (Prior misspecified)* |
| **Hostile Regime (Calibrated)** | $80\%$ | $0.20$ | Pillar III Active | **$16.40\%$** | **Satisfied** ($\le 16.67\%$) |

### Queue Congestion & Shadow Price Dynamic Shielding

Under heavy arrival traffic ($\rho = \lambda / \mu \ge 3.0$), human review queues face collapse without economic regulation:

- **Slack Capacity** ($\rho = 0.50$): Shadow price $\lambda_K = \$0.0000$. Marginal candidates ($b = 70\%$) receive human review ($\mathbb{E}[U(\text{review})] = +\$0.0016$).
- **Overload Congestion** ($\rho = 3.00$): Capacity shadow price spikes to $\lambda_K = \$0.0070$.
- **Dynamic Shielding**: The review boundary equation automatically flips the decision for marginal candidates from `REVIEW` to `ABSTAIN`:
  $$\mathbb{E}[U(\text{review})] = 0.90 \times (0.70 \times 0.02 - 0.30 \times 0.10) - 0.0020 - 0.0070 = -\$0.0054 < 0 \implies \text{ABSTAIN}$$
  Human engineers are protected from queue exhaustion without arbitrary manual rate limits.

### Computational Performance (Rust Core)
- **10,000 candidates processed**: **7.40 milliseconds**
- **Throughput**: **$1,351,351$ decisions / second**
- Bit-for-bit parity confirmed against Python reference implementation.

---

## 3. Adversarial Blind-Spot Stress Suite

Exercises selected known failure modes in constructed examples. Passing these cases does not establish that other defects or unsafe behavior will be caught:

| Adversarial Failure Vector | Defense Mechanism | Test Verification |
|---|---|---|
| **Syntax Poisoning** (corrupted AST tokens) | Road A Tier 0 AST pre-check | Short-circuited in 0.05 ms at $\$0$ cost |
| **Subtle Boundary Off-By-One** (`<` vs `<=`) | Tier 2 Mutation Oracle Probing | Caught on host before Docker escalation |
| **Vacuous / Tautological Tests** (self-referential) | Pillar IV Mutation Engine ($MS < 0.80$) | Rejected; surviving mutants expose weak test suite |
| **In-Place Argument Mutation** (hidden side-effects) | Pillar III Runtime Telemetry | Belief penalized; automatic commit blocked |
| **State Representation Volatility** (entropy spikes) | Pillar III Telemetry Volatility Penalty | $30\%$ belief deduction forces conservative triage |
| **Review Spamming Floods** (bursts of marginal code) | Pillar V Knapsack $\lambda_K$ Shadow Price | Reviews flipped to `ABSTAIN`, preventing queue collapse |

---

## 4. Test Suite Summary

The repository maintains an automated regression suite:
- **57 Python Unit Tests**: Covering pure-code gate execution, Bellman stopping policies, Knapsack admission, institutional datasets (`openreview`, `nih`, `uspto`), and live Docker isolation.
- **9 Rust Unit Tests**: Bit-identical mathematical parity, validation errors, and sub-microsecond throughput.
- **Execution**: `python -m unittest discover -s tests` & `cargo test`.
