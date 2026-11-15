---
name: plan
description: Structured implementation planning and execution guardrails for complex engineering tasks. Establishes shared understanding, codebase research, phased blueprints, explicit user approval gates, and post-implementation walkthroughs.
trigger: /plan
---

# /plan — Structured Implementation Planning & Verification

Enforce a strict "research, plan, and approve before acting" protocol for multi-file changes, refactors, breaking API updates, or ambiguous tasks.

**Flow**: `1. Research & Align (0 Edits) ➔ 2. Draft Plan ➔ 3. User Approval Gate ➔ 4. Execute & Verify`

## Phase 1: Research & Alignment (Zero Code Changes)
1. **Explore First**: Inspect existing modules, configs, and dependencies to ground decisions in the actual codebase. Never guess file paths or APIs.
2. **Surface Assumptions**: Clarify unresolved requirements, performance budgets, or platform constraints before drafting the plan.

## Phase 2: Drafting the Implementation Plan
Generate `implementation_plan.md` (or present inline if small) using this schema.
**Token Guardrail**: In section 4, provide **function/type signatures, struct layouts, and concise logic bullets (max 15 lines per snippet)**—do NOT write full implementation code in the plan.

```markdown
# Implementation Plan: [Feature / Task Name]

## 1. Goal & Background
- Concise summary of the problem and what this change accomplishes.

## 2. User Review Required (Breaking Changes & Trade-offs)
- ⚠️ Highlight critical design choices, breaking changes, or cache/state invalidations.

## 3. Open Questions (If Any)
- Unresolved questions affecting execution.

## 4. Proposed Changes (Ordered by Dependency)
- `[NEW]` `path/to/new_file.ext`: Purpose and key type/function signatures.
- `[MODIFY]` `path/to/existing_file.ext`: Exact functions/structs to alter and bulleted logic changes.
- `[DELETE]` `path/to/obsolete_file.ext`: Rationale for removal.

## 5. Verification & Testing Plan
- **Automated Tests**: Exact commands to run (`npm test`, `pytest`, `cargo test`, etc.).
- **Manual Verification**: Concrete steps for visual, UI, log, or profiling checks.

Phase 3: The Explicit Approval Gate

  - Strict Rule: Do not run modifying commands or edit production files until
    the user explicitly approves the plan. Update the plan if adjustments are
    requested.

Phase 4: Phased Execution & Walkthrough

1.  Methodical Execution: Implement changes sequentially per the approved plan.
2.  Continuous Verification: Run the planned build/test/linter commands. Never
    declare completion until automated checks pass with exit code 0.
3.  Completion Walkthrough: Provide a concise completion report inline in the
    final response (only create a separate walkthrough.md file if requested)
    detailing exact changes made, test commands executed, and validation
    results.
