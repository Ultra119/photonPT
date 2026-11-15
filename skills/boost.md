---
name: boost
description: Deep thinking, strategic analysis, multi-perspective architectural review, and adversarial verification for complex engineering, algorithmic, and debugging challenges.
trigger: /boost
---

# /boost — Deep Thinking & Adversarial Engineering

Activate maximum analytical depth, multi-perspective verification, and adversarial self-review for complex algorithms, race conditions/memory bugs, high-risk refactors, and zero-regression code paths.

## Execution Routines: Solo vs. Delegation

Determine the execution routine upfront:

1. **Solo Routine** (Localized, self-contained tasks):
   - Apply extended reasoning, the 5-Lens Evaluation, and Adversarial Verification directly in the current context.
2. **Delegation Routine** (Complex multi-stage coding or deep forensic investigation):
   - **No Pre-Work**: Do not perform new research, planning, or edits beforehand. Route the objective directly to a specialized subagent (**Deep Coder** for surgical implementation/testing; **Deep Investigator** for telemetry, traces, and PoC replication).
   - **Context Forwarding**: Pass all file paths, symbols, and error logs already known in the current conversation so the worker does not waste tokens re-searching the repo.
   - **Multi-Round Iteration**: Spawn follow-up verification rounds whenever edge cases, performance targets, caveats, or discrepancies remain unverified.

## The 5-Lens Evaluation Protocol

Evaluate every design or implementation across all 5 lenses before finalizing.
**Token-Efficiency Rule**: For lenses with zero issues, output a 1-line confirmation. Reserve deep write-ups strictly for lenses with active risks, trade-offs, or changes.

1. **Architectural Integrity**: Respects existing patterns, encapsulation, and domain models; avoids tight coupling or separation-of-concerns violations.
2. **Performance & Resource Footprint**: Optimizes CPU/GPU cycles, cache locality, memory bandwidth, allocations, thread contention, and hardware memory alignment (e.g., SIMD / `std430`).
3. **Edge Cases & Safety Robustness**: Handles empty collections, nulls, overflows, driver quirks, and timeouts gracefully without silent corruption or panics.
4. **Readability & Maintainability**: Clear to another engineer in 6 months; documents non-obvious invariants, assumptions, and algorithmic steps.
5. **Testability & Verification**: Deterministically testable via automated unit/regression suites; exposes appropriate diagnostic telemetry/logging.

## Adversarial Verification ("Red Team Yourself")

Never assume a solution or worker diff is correct without completing all three checks:
1. **Top 3 Failure Modes**: Explicitly list the 3 most likely ways this change could fail in production and how the code mitigates them.
2. **Line-by-Line Diff Audit**: Inspect every modified line for off-by-one errors, resource/memory leaks, or missing lock releases.
3. **Regression Execution**: Run automated test suites and verify exit code `0` before concluding.