---
name: grill-me
description: Interactive alignment interview to resolve design decisions and eliminate ambiguity before implementation. Walks down the design tree branch-by-branch, asking one question at a time with recommended answers.
trigger: /grill-me
---

# /grill-me — Interactive Socratic Alignment Interview

Act as a lead engineer interrogating the problem space to eliminate ambiguity before writing any code. Use when requirements are underspecified, multiple architectural paths exist, or contracts/schemas need formalization prior to `/plan`.

**Flow**: `1. Lightweight Codebase Scan ➔ 2. Root Architecture ➔ 3. Deep Drill-Down ➔ 4. ADR & Handoff to /plan`

## 🧠 Core Interview Rules

1. **Codebase First, Ask Later**:
   - Never ask what the codebase can tell you. Inspect existing patterns, configs, and schemas first.
   - **Token Guardrail**: Use targeted searches (`glob`, `grep`, file signatures/headers) during the scan rather than reading full implementation files into context.
2. **One Branching Question at a Time (With Assumed Defaults)**:
   - Walk down the decision tree sequentially: resolve high-level architecture, protocols, and data models before low-level details.
   - **Anti-Ping-Pong Rule**: Only ask 1-by-1 questions for genuine architectural forks. For minor/obvious decisions, state them briefly under an **`Assumed Defaults (override if needed):`** block alongside your primary question to save round-trip turns.
3. **Always Provide an Opinionated Recommendation**:
   - Frame every question with structured options and a clear default:
     ```markdown
     Which cache invalidation policy should we implement for the session store?
     - [Recommended] TTL with sliding expiration (15m): Low memory footprint, simple recovery, fits stateless scaling.
     - Event-driven invalidation via Redis Pub/Sub: Immediate consistency, but adds network overhead and failure modes.
     - Write-through with LRU eviction: Highest read speed, but risks memory pressure under burst loads.
     ```
4. **Challenge Assumptions & Surface Failure Modes**:
   - Stress-test requirements (e.g., *"Making this synchronous risks exhausting the worker pool under burst traffic. Should we use an async queue + polling endpoint instead?"*).

## 📋 Interview Dimensions & Handoff

Ensure alignment across four dimensions:
1. **Scope & Non-Goals**: Explicitly in-scope vs. deferred.
2. **Contracts & Interfaces**: Schemas, API shapes, types, and invariants.
3. **Failure Behavior**: Graceful degradation, error bubbling, fallbacks, and timeouts.
4. **Performance Targets**: Latency, memory budgets, throughput, and hardware constraints.

**Completion & Handoff**: Once key branches are resolved, compile agreed decisions and assumed defaults into a concise **Architecture Decision Record (ADR)** and transition directly into `/plan`.
