---
name: photon-pt-release-sync
description: >-
  Port, squash, and sanitize end-user shader commits from a development branch
  (e.g. copy-arena) into the production `pt` branch without touching the current
  branch. Use when the user asks to pick/merge/sync new commits into `pt`,
  update `pt` since a `merged` tag, or clean shader comments for release.
---

# Photon PT Release Sync

Port end-user changes into the production `pt` branch cleanly using a detached
`git worktree`, leaving the current branch, index, and working tree untouched.

## 1. Inspect State & Find the Exact Baseline

1. Run a single inspection check:
   - `git status -s && git branch -vv && git worktree list`
   - `git tag -l -n1` (check `merged`, `merged1`, and any newer merge tags)
   - `git log -n 15 --oneline pt`
2. **Never trust a tag blindly:** confirm whether `pt` already contains commits
   after `merged` (e.g. `merged1`). Base the source range on the latest commit
   actually present in `pt`.
3. **Protect the current branch:** build all new commits in a detached worktree:
   `git worktree add --detach /tmp/photon-pt-wt pt`
   - Do **not** run `git checkout` or modify files in the main workspace.
   - Note: `git branch -f pt <sha>` fails if `pt` is currently checked out in
     the main worktree — report/ask before moving a checked-out branch.

## 2. Filter End-User Files Only (Don't Forget `README.md`)

1. List **all** changed paths in `<source_base>..<source_head>`:
   - **Include:** `shaders/` and user-facing root files (e.g. `README.md`).
   - **Skip:** `docs/`, `tools/`, `tests/`, `.agents/`, `.github/`, benchmarks,
     offline evals, and pure doc/tool commits.
   - **Strip debug-only blocks** in `shaders/` (e.g. `#ifdef CLOUDS_DEBUG_DAY_ANCHORS`).
2. Explicitly check for root/other files outside those prefixes so `README.md`
   or assets are never silently dropped:
   ```bash
   python3 -c '
   import subprocess, sys
   out = subprocess.check_output(["git", "diff", "--name-status", sys.argv[1]], text=True).splitlines()
   other = [l for l in out if not l.split("\t")[-1].startswith(("shaders/", "docs/", "tools/", "tests/", ".agents/", ".github/"))]
   print(other or "NONE")
   ' "<source_base>..<source_head>"
   ```
3. Verify non-comment code token parity between `<source_base>` and `pt` on
   overlapping shader files before applying diffs.

## 3. Plan Clean Squashed Commits (Match `pt` Style)

- Do **not** mirror source commit counts 1:1.
- Squash commits that implement one cohesive feature or get heavily rewritten
  by subsequent commits (e.g. multiple post-processing, cloud, or fog passes).
- Commit message rules:
  - Match existing `pt` style (`git log -n 15 --format="%h %s" pt`): imperative,
    concise title + optional brief user-facing body.
  - **No prefixes** (`clouds:`, `docs:`, `T1:`, `fix:`).
  - **No nonexistent `pt` references** (phases, stages, experiments, `E0..E9`,
    `Q1b..Q3`, `T1b/T2/T3`, `U1/U2/U5`, `P2.x`, `Day 10..30`, `Option A`, dev
    commit hashes, `tools/offline/*`, `HANDOFF.md`).

## 4. Apply Diffs & Sanitize Comments From Commit Origin

Critical rule: **comments must look clean from the commit that introduces them.**
Never create a trailing cleanup commit, and never defer manual comment compression
to only the final commit touching a file.

1. Apply each squashed group onto `/tmp/photon-pt-wt` with `git apply --3way`
   (do **not** overwrite files via `git checkout <sha> -- <file>`, which
   reverts previously sanitized `pt` comments).
2. If a file has a comment-context 3-way conflict:
   - Take the exact code from the source commit and re-apply **both prior `pt`
     sanitizations and new sanitizations** to that file so clean `pt` comments
     never regress back to raw dev comments.
3. Sanitization rules (comments only — **zero code changes**):
   - Replace `/* ---- ... ---- */` banners in new shader files with concise
     1–3 line `// ...` headers matching existing `pt` files (e.g.
     `froxel_inject.csh`, `pt_refl_*.csh`, `cloud_scatter.csh`).
   - Remove `// ----` section divider bars.
   - Remove agent-speak, thinking monologues, long rants, marketing adjectives
     (`ultra-lean`, `monumental`, `colossal`, `dramatic`, `100% identical`),
     stale notes, `TODO` stubs, internal refs, and exclamation marks (preserve
     genuine author credits and code tokens like `!=`, `!defined`, `!TAA`).
   - Compress verbose comments into short, factual invariants (buffer layouts,
     bit masks, units, non-obvious edge cases). Preserve alignment of table
     comments (`buffers.glsl`, SSBO layouts).

## 5. Mandatory Verification Gates (Before Updating `pt`)

Run [scripts/audit_pt.py](./scripts/audit_pt.py) against `/tmp/photon-pt-wt`:

```bash
python3 .agents/skills/photon-pt-release-sync/scripts/audit_pt.py \
  --repo /tmp/photon-pt-wt --base pt --head HEAD --source copy-arena
```

It enforces gates 1–3 automatically:
1. **Per-commit `//` diff audit:** prints `+`/`-` `//` line counts per commit
   and scans **every commit's added lines** for dirty markers, `!`, `TODO`,
   internal refs, and `----`. Target: **`0` hits**.
2. **New-file banner check:** checks all newly added shader files for `----`
   or `/* ----` header banners. Target: **`0` hits**.
3. **Zero code-token diff check:** strips comments from every changed file and
   compares token lists against `--source` (supporting `--allow-diff` for files
   with intentionally stripped debug blocks). Target: **`0` mismatches**.

Then run static shader checks (with `export SHADER_ROOT=/tmp/photon-pt-wt/shaders`):
4. `python3 tools/shadercheck/properties_lint.py`
5. Run `python3 tools/shadercheck/check.py` **sequentially** (OpenGL and
   `--vulkan` where applicable) on all new/touched wrappers. Pass required
   feature defines (e.g. `DOF=1`, `MOTION_BLUR=1`, `POSTFX_MODE=1 CAMERA_HUD=2`).
   Confirm `rc: 0` on every wrapper.
6. Confirm `git -C /tmp/photon-pt-wt diff --name-only pt..HEAD` contains only
   intended end-user files (`shaders/` and user-facing root files like `README.md`).

## 6. Finalize & Clean Up

1. Move `pt` only after all gates pass:
   `NEW_PT=$(git -C /tmp/photon-pt-wt rev-parse HEAD) && git branch -f pt "$NEW_PT"`
2. Remove the temporary worktree:
   `git worktree remove /tmp/photon-pt-wt`
3. Confirm the original branch/index/working tree are untouched (`git status -s`,
   `git branch -vv`).
4. Summarize: exact source range, skipped items (and whether `README.md` was
   checked/updated), squashed commit list, `//` diff stats, token-parity result,
   and which static checks ran vs were skipped (e.g. full `run_checks.sh`, live
   Viewfinder).
