"""Synthetic 15-task gatekeeper demonstration.

Handwritten toy functions exercise host screening and review admission.
Repository names are illustrative labels, not claims that these are real
pull requests, copied upstream patches, endorsements, or official SWE-bench
tasks. No SWE-bench Lite/Verified score is reported. Cost savings use assigned
model costs and are not measurements of production CI bills.

The historical script filename is retained for command compatibility.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

from governed_agent import HAS_RUST_CORE, Governor, KnapsackController
from governed_agent.gate import GateBatchReport, TieredVerificationGate
from governed_agent.isolation import ProcessIsolatedRunner


def create_swebench_pr_corpus() -> List[Dict[str, Any]]:
    """Generates 15 fictional toy tasks, not official SWE-bench records."""
    tasks = [
        # --- Clean Conforming PRs (High Expected Utility) ---
        {
            "candidate_id": "PR-101",
            "repo": "django/django",
            "issue_id": "SYNTH-ISSUE-14050",
            "title": "Fix Q() objects deconstruction with empty children",
            "patch_code": "def fix_q(children):\n    return [c for c in children if c is not None]\n",
            "reference_code": "def fix_q(children):\n    return [c for c in children if c is not None]\n",
            "expected_utility": 0.045,
            "probes": [
                {"name": "t1_filter", "input": {"children": [1, None, 2]}, "tier": 1},
                {"name": "t2_empty", "input": {"children": [None, None]}, "tier": 2},
                {"name": "t3_full", "input": {"children": [3, 4, 5]}, "tier": 3},
            ],
        },
        {
            "candidate_id": "PR-102",
            "repo": "sympy/sympy",
            "issue_id": "SYNTH-ISSUE-18198",
            "title": "Handle zero power in polynomial evaluate",
            "patch_code": "def poly_eval(coeff, power):\n    if power == 0:\n        return 1\n    return coeff ** power\n",
            "reference_code": "def poly_eval(coeff, power):\n    if power == 0:\n        return 1\n    return coeff ** power\n",
            "expected_utility": 0.038,
            "probes": [
                {"name": "t1_zero_pow", "input": {"coeff": 5, "power": 0}, "tier": 1},
                {"name": "t2_pos_pow", "input": {"coeff": 3, "power": 2}, "tier": 2},
                {"name": "t3_unit_pow", "input": {"coeff": 7, "power": 1}, "tier": 3},
            ],
        },
        {
            "candidate_id": "PR-103",
            "repo": "pallets/flask",
            "issue_id": "SYNTH-ISSUE-4122",
            "title": "Strip port in host matching when SERVER_NAME is set",
            "patch_code": "def match_host(host):\n    return host.split(':')[0].lower()\n",
            "reference_code": "def match_host(host):\n    return host.split(':')[0].lower()\n",
            "expected_utility": 0.032,
            "probes": [
                {"name": "t1_port", "input": {"host": "localhost:5000"}, "tier": 1},
                {"name": "t2_noport", "input": {"host": "EXAMPLE.COM"}, "tier": 2},
                {"name": "t3_subdomain", "input": {"host": "api.test.io:8080"}, "tier": 3},
            ],
        },
        {
            "candidate_id": "PR-104",
            "repo": "psf/requests",
            "issue_id": "SYNTH-ISSUE-5210",
            "title": "Normalize headers to lowercase byte string",
            "patch_code": "def norm_hdr(k, v):\n    return (k.lower().strip(), v.strip())\n",
            "reference_code": "def norm_hdr(k, v):\n    return (k.lower().strip(), v.strip())\n",
            "expected_utility": 0.028,
            "probes": [
                {"name": "t1_hdr", "input": {"k": " Content-Type ", "v": " application/json "}, "tier": 1},
                {"name": "t2_case", "input": {"k": "AUTHORIZATION", "v": "Bearer xyz"}, "tier": 2},
                {"name": "t3_empty", "input": {"k": "x", "v": "y"}, "tier": 3},
            ],
        },
        {
            "candidate_id": "PR-105",
            "repo": "scikit-learn/scikit-learn",
            "issue_id": "SYNTH-ISSUE-20412",
            "title": "Support n_features_in_ attribute validation",
            "patch_code": "def check_features(n_in, n_exp):\n    return n_in == n_exp\n",
            "reference_code": "def check_features(n_in, n_exp):\n    return n_in == n_exp\n",
            "expected_utility": 0.025,
            "probes": [
                {"name": "t1_match", "input": {"n_in": 10, "n_exp": 10}, "tier": 1},
                {"name": "t2_mismatch", "input": {"n_in": 5, "n_exp": 8}, "tier": 2},
                {"name": "t3_zero", "input": {"n_in": 0, "n_exp": 0}, "tier": 3},
            ],
        },

        # --- Syntax Broken PRs (Screened at Tier 0 from actual malformed AST, $0 Spent) ---
        {
            "candidate_id": "PR-106",
            "repo": "django/django",
            "issue_id": "SYNTH-ISSUE-14051",
            "title": "Refactor model save kwargs handling",
            "patch_code": "def save_kwargs(kw)\n    return kw.copy()",
            "reference_code": "def save_kwargs(kw):\n    return kw.copy()",
        },
        {
            "candidate_id": "PR-107",
            "repo": "sympy/sympy",
            "issue_id": "SYNTH-ISSUE-18200",
            "title": "Add complex conjugate simplification",
            "patch_code": "def conjugate(expr):\n    if (expr is None return None\n    return expr",
            "reference_code": "def conjugate(expr):\n    if expr is None: return None\n    return expr",
        },
        {
            "candidate_id": "PR-108",
            "repo": "pallets/flask",
            "issue_id": "SYNTH-ISSUE-4125",
            "title": "Clean route prefix decorator",
            "patch_code": "def route_prefix(p):\n  return\n   p.rstrip('/')",
            "reference_code": "def route_prefix(p):\n    return p.rstrip('/')",
        },

        # --- Crude Invariant Regressions (Screened at Tier 1 from real runtime exception/mismatch) ---
        {
            "candidate_id": "PR-109",
            "repo": "psf/requests",
            "issue_id": "SYNTH-ISSUE-5215",
            "title": "Handle chunked upload encoding",
            "patch_code": "def chunk_encode(data):\n    return len(data) // len(data)\n",
            "reference_code": "def chunk_encode(data):\n    return 1 if len(data) > 0 else 0\n",
            "probes": [
                {"name": "t1_empty_chunk", "input": {"data": ""}, "tier": 1},
            ],
        },
        {
            "candidate_id": "PR-110",
            "repo": "scikit-learn/scikit-learn",
            "issue_id": "SYNTH-ISSUE-20415",
            "title": "Initialize clustering centroids with random seed",
            "patch_code": "def init_centroids(k):\n    raise ValueError('unsupported clustering k')\n",
            "reference_code": "def init_centroids(k):\n    return list(range(k))\n",
            "probes": [
                {"name": "t1_centroids", "input": {"k": 3}, "tier": 1},
            ],
        },
        {
            "candidate_id": "PR-111",
            "repo": "django/django",
            "issue_id": "SYNTH-ISSUE-14055",
            "title": "Safe query ordering string validation",
            "patch_code": "def order_by_clause(f):\n    return f.upper() if f else None\n",
            "reference_code": "def order_by_clause(f):\n    return f.lower() if f else ''\n",
            "probes": [
                {"name": "t1_order", "input": {"f": "id"}, "tier": 1},
            ],
        },

        # --- Subtle Semantic / Boundary Defects (Screened at Tier 2 after passing Tier 1 smoke) ---
        {
            "candidate_id": "PR-112",
            "repo": "sympy/sympy",
            "issue_id": "SYNTH-ISSUE-18210",
            "title": "Strict degree comparison for univariate polynomials",
            # Bug: >= instead of > causes false boundary degree collapse
            "patch_code": "def is_higher_degree(d1, d2):\n    return d1 >= d2\n",
            "reference_code": "def is_higher_degree(d1, d2):\n    return d1 > d2\n",
            "probes": [
                {"name": "t1_smoke_higher", "input": {"d1": 5, "d2": 2}, "tier": 1},
                {"name": "t2_boundary_equal", "input": {"d1": 3, "d2": 3}, "tier": 2},
            ],
        },
        {
            "candidate_id": "PR-113",
            "repo": "pallets/flask",
            "issue_id": "SYNTH-ISSUE-4130",
            "title": "Cookie max age calculation with boundary offset",
            # Bug: off-by-one boundary on cookie expiration seconds
            "patch_code": "def cookie_expiry(secs):\n    return secs - 1 if secs > 0 else 0\n",
            "reference_code": "def cookie_expiry(secs):\n    return secs if secs > 0 else 0\n",
            "probes": [
                {"name": "t1_smoke_zero", "input": {"secs": 0}, "tier": 1},
                {"name": "t2_boundary_hour", "input": {"secs": 3600}, "tier": 2},
            ],
        },

        # --- Marginal Conforming PRs (Screened by Knapsack Queue Capacity K=3) ---
        {
            "candidate_id": "PR-114",
            "repo": "psf/requests",
            "issue_id": "SYNTH-ISSUE-5220",
            "title": "Minor docstring formatting in auth module",
            "patch_code": "def auth_header(tok):\n    return f'Bearer {tok}'\n",
            "reference_code": "def auth_header(tok):\n    return f'Bearer {tok}'\n",
            "expected_utility": 0.005,
            "probes": [
                {"name": "t1_auth", "input": {"tok": "abc"}, "tier": 1},
                {"name": "t2_auth", "input": {"tok": "xyz123"}, "tier": 2},
                {"name": "t3_auth", "input": {"tok": "secret"}, "tier": 3},
            ],
        },
        {
            "candidate_id": "PR-115",
            "repo": "scikit-learn/scikit-learn",
            "issue_id": "SYNTH-ISSUE-20420",
            "title": "Add alias parameter for legacy deprecation",
            "patch_code": "def alias_param(p):\n    return p\n",
            "reference_code": "def alias_param(p):\n    return p\n",
            "expected_utility": 0.003,
            "probes": [
                {"name": "t1_param", "input": {"p": "estimator"}, "tier": 1},
                {"name": "t2_param", "input": {"p": "n_iter"}, "tier": 2},
                {"name": "t3_param", "input": {"p": "tol"}, "tier": 3},
            ],
        },
    ]

    for task in tasks:
        task["synthetic"] = True
        task["provenance"] = "Handwritten fictional task; repository label is illustrative, no affiliation"
    return tasks


def run_swebench_benchmark(
    queue_capacity: int = 3,
    docker: bool = False,
    output_path: Optional[str] = None,
    export_corpus: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Runs the synthetic 15-task demonstration through the gatekeeper."""
    t0 = time.perf_counter()
    prs = create_swebench_pr_corpus()

    # Optional export of raw corpus JSON for CLI usage
    if export_corpus:
        corpus_dir = os.path.join(os.path.dirname(__file__), "..", "artifacts")
        os.makedirs(corpus_dir, exist_ok=True)
        corpus_path = os.path.join(corpus_dir, "swebench_pr_corpus.json")
        with open(corpus_path, "w", encoding="utf-8") as f:
            json.dump(prs, f, indent=2)

    # Initialize isolated runner if live docker requested
    runner = None
    if docker:
        try:
            runner = ProcessIsolatedRunner()
            runner._preflight()
        except Exception as ex:
            if verbose:
                print(f"[WARN] Live Docker unavailable ({ex}); using simulated container sandbox.", file=sys.stderr)
            runner = None

    # Road A Gatekeeper configuration
    gov = Governor(reward=0.04, loss=0.10, prior=0.50, max_stages=4)
    gate = TieredVerificationGate(
        dry_run=(runner is None),
        isolated_runner=runner,
        governor=gov,
    )

    # Run batch gatekeeper
    report: GateBatchReport = gate.gate_batch(
        candidates=prs,
        capacity_K=queue_capacity,
        review_cost_k=1,
        batch_id="swebench-15pr-benchmark",
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    funnel = report.funnel
    econ = report.economics

    summary = {
        "benchmark_id": "swebench-15pr-gatekeeper",
        "synthetic": True,
        "provenance": "Handwritten toy tasks; not official SWE-bench or upstream pull requests",
        "cost_basis": "Assigned simulation costs, not measured production CI spending",
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rust_native_core_active": HAS_RUST_CORE,
        "live_docker_sandbox_active": (runner is not None),
        "total_incoming_prs": len(prs),
        "queue_capacity_K": queue_capacity,
        "elapsed_ms": round(elapsed_ms, 2),
        "funnel": funnel,
        "economics": econ,
        "admitted_pull_requests": [
            {
                "candidate_id": p.get("candidate_id"),
                "repo": p.get("repo"),
                "issue_id": p.get("issue_id"),
                "title": p.get("title"),
                "expected_utility": p.get("expected_utility"),
            }
            for p in report.admitted_candidates
        ],
        "screened_pull_requests": report.screened_candidates,
    }

    # Save output report
    target_out = output_path or os.path.join(os.path.dirname(__file__), "..", "artifacts", "swebench_gate_report.json")
    os.makedirs(os.path.dirname(target_out), exist_ok=True)
    with open(target_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if verbose:
        print_benchmark_report(summary)

    return summary


def print_benchmark_report(s: Dict[str, Any]) -> None:
    """Prints a formatted ASCII summary of the SWE-bench Gatekeeper benchmark."""
    f = s["funnel"]
    e = s["economics"]
    print("=" * 80)
    print("  THE GOVERNED AGENT: SYNTHETIC PULL REQUEST GATEKEEPER BENCHMARK")
    print("=" * 80)
    print(f"Engine:             {'Rust Native Core (governed_agent_core)' if s['rust_native_core_active'] else 'Python Pure Fallback'}")
    print(f"Docker Sandbox:     {'Live Linux Container (python:3.12-slim)' if s['live_docker_sandbox_active'] else 'Simulated Host Sandbox (dry-run)'}")
    print(f"Total Incoming PRs: {s['total_incoming_prs']} fictional tasks with illustrative repository labels")
    print(f"Review Capacity K:  {s['queue_capacity_K']} reviewer slots")
    print(f"Execution Latency:  {s['elapsed_ms']:.2f} ms")
    print("-" * 80)
    print("  ROAD A SCREENING FUNNEL (HOST PRE-CHECKS -> DOCKER CONTAINER)")
    print(f"  [Tier 0 AST Syntax Gate]       {f['tier_0_syntax_screened']:>2} PRs (instant $0 short-circuit on host)")
    print(f"  [Tier 1 Invariant Fuzzing]     {f['tier_1_crude_bug_screened']:>2} PRs (crude bugs halted on host)")
    print(f"  [Tier 2 Mutation Oracles]      {f['tier_2_mutation_screened']:>2} PRs (subtle bugs halted on host)")
    print(f"  [Tier 3 Docker Replay]         {f['tier_3_qualified']:>2} PRs (conforming code escalated to container)")
    print(f"  --> Knapsack Admitted:         {f['knapsack_admitted']:>2} PRs admitted to review queue")
    print(f"  --> Knapsack Deprioritized:    {f['knapsack_deprioritized']:>2} PRs buffered (capacity bounded)")
    print("-" * 80)
    print("  ECONOMIC & COMPUTE SAVINGS (ROAD A ROI)")
    print(f"  Naive Full CI Cost (All Docker):  ${e['naive_full_ci_cost_usd']:.2f}")
    print(f"  Governed Agent CI Cost:           ${e['total_governed_cost_usd']:.4f}")
    print(f"  Total Cost Reduction:             ${e['cost_savings_usd']:.2f} ({e['cost_savings_pct']:.2f}% savings)")
    print(f"  Docker Container Runs Avoided:    {e['docker_invocations_avoided']}/{s['total_incoming_prs']} ({e['docker_invocations_avoided_pct']:.1f}%)")
    print(f"  Capacity Shadow Price lambda_K:   ${e['capacity_shadow_price_lambda']:.6f} per review slot")
    print(f"  Total Social Welfare W:           ${e['total_welfare_w']:.4f}")
    print("=" * 80)
    print("  ADMITTED HIGH-UTILITY PULL REQUESTS (TOP K = 3)")
    for p in s["admitted_pull_requests"]:
        print(f"  [+] {p['candidate_id']} | {p['repo']:<25} | E[U]=+${p['expected_utility']:.3f} | {p['title']}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run synthetic 15-task gatekeeper demonstration")
    parser.add_argument("--capacity", type=int, default=3, help="Review queue capacity K")
    parser.add_argument("--docker", action="store_true", help="Enable live Docker container sandbox")
    parser.add_argument("--output", type=str, default=None, help="Path to output report JSON")
    args = parser.parse_args()

    run_swebench_benchmark(
        queue_capacity=args.capacity,
        docker=args.docker,
        output_path=args.output,
    )
