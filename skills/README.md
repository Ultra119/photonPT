# Core Agent Skills Catalog

This directory contains the universal operational definitions, execution protocols, and behavioral runbooks for the 4 core AI engineering skills: **`/plan`**, **`/grill-me`**, **`/teamwork`**, and **`/boost`**.

These specifications are platform-agnostic and designed to work with **any AI model, coding assistant, or agentic framework** (e.g., Claude Code, Cursor, Windsurf, Cline, OpenAI Swarms, LangGraph, AutoGen, CrewAI, or custom LLM orchestration harnesses).

---

## 📚 Skills Index

| Skill File | Command / Trigger | Core Purpose |
| :--- | :--- | :--- |
| [plan.md](plan.md) | `/plan` | **Structured Planning & Verification**: Researches the codebase first, drafts an implementation plan with component-by-component diffs, requires explicit user sign-off before code edits, and delivers a post-completion walkthrough. |
| [grill-me.md](grill-me.md) | `/grill-me` | **Socratic Requirements Interview**: Interrogates the problem space before coding. Explores the codebase first, walks down the design tree one question at a time, and always provides recommended answers. |
| [teamwork.md](teamwork.md) | `/teamwork` | **Multi-Agent Orchestration**: Decomposes large objectives into non-overlapping task slices across specialized workers (Coder, Investigator, Reviewer) using isolated worktrees or subagents. |
| [boost.md](boost.md) | `/boost` | **Deep Thinking & Adversarial Verification**: Extended analytical rigor featuring Solo vs. Delegation routines, 5-perspective evaluation (Architecture, Performance, Safety, Maintainability, Testability), and adversarial self-review. |

---

## 🚀 How to Apply These Skills

### 1. In Interactive Chat (Slash Commands)
Type the command at the beginning of your prompt:
- `/grill-me` to interview and test your technical plan before writing code.
- `/plan` to generate a structured implementation plan and approval gate before changes begin.
- `/teamwork` to coordinate a team of specialized subagents on large initiatives.
- `/boost` to activate deep multi-perspective engineering and adversarial verification on difficult problems.

### 2. As Reusable Agent Runbooks / Prompts
You can mount, include, or reference these markdown files directly in your agent system prompt or agent configuration directory (e.g. `.agents/skills/`, `.cursorrules`, `CLAUDE.md`, or custom system instructions) to enforce these protocols across all your AI development workflows.
