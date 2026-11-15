---
name: teamwork
description: Multi-agent team orchestration and task sharding. Coordinates an autonomous team of specialized agents working concurrently across isolated worktrees or subagents with synchronized communication and review.
trigger: /teamwork
---

# /teamwork — Autonomous Multi-Agent Orchestration

Decompose complex, multi-module objectives across concurrent specialized workers (**Coder**, **Investigator/Researcher**, **Reviewer/QA**) managed by a **Lead Coordinator**.

**Architecture**: `Lead Coordinator (Shards, Locks Contracts, Integrates) ➔ Concurrent Workers [Coder | Researcher | Reviewer]`

## 📋 The Teamwork Execution Protocol

### Step 1: Task Sharding & Upfront Interface Locking
Break the project into strictly non-overlapping work units:
1. **Lock Shared Contracts First**: Before spawning concurrent Coders that touch adjacent modules, the Lead Coordinator must define the exact shared type definitions, API schemas, or function signatures they will use to communicate.
2. **Strict File Ownership**: Assign explicit `Owned Files` (permitted to edit) and `Forbidden Files` (off-limits) per worker to prevent merge conflicts.

### Step 2: Smart Workspace Isolation
Choose the lightest isolation level that guarantees safety:
- **Shared Working Tree (Default for Disjoint Files)**: Use when workers have strictly non-overlapping `Owned Files` to avoid git worktree setup overhead and duplicate build caches.
- **Git Worktree (`git worktree add`)**: Use *only* when workers must modify overlapping files or run conflicting branch experiments.
- **Read-Only Context**: Use for Researchers and Reviewers/QA.

### Step 3: Self-Contained Worker Briefs
Subagents start with zero conversational history. Every brief must include all necessary context, file paths, and locked interfaces:
```markdown
### Worker Brief: [Name / Role]
- **Objective**: Implement geometry normal calculation pass in `shaders/compute/geom.glsl`.
- **Owned Files**: `shaders/compute/geom.glsl`, `shaders/include/geom_types.glsl`
- **Forbidden Files**: Do not alter global bindings in `common.glsl`.
- **Locked Interface Contract**: Input buffer uses `std430` layout `struct VertexData { vec4 pos; vec4 norm; };`.
- **Scoped Verification**:
  1. Run syntax/module check: `./scripts/validate_shaders.sh shaders/compute/geom.glsl`
  2. Run targeted unit test: `npm test -- geom` (Do NOT run the full repo test suite to avoid lock contention with other workers).
  3. Return a concise summary of changes and test output.

Step 4: Progress Monitoring & Reuse

  - Spot-check worker diffs critically upon completion; never blindly trust
    self-reported success.
  - If edge cases or bugs remain, send targeted feedback to the same worker
    instance (preserving its loaded context) rather than spawning a fresh agent.

Step 5: Unified Integration & Verification

1.  Integrate diffs from all completed workers.
2.  Run the full end-to-end build, linter, and integration test suite once
    across the unified codebase.
3.  Present a unified status summary of all merged changes.
