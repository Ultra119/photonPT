#!/usr/bin/env python3
"""Audit `pt` release-sync commits for comment cleanliness, banners, and code parity."""

import argparse
import re
import subprocess
import sys

DIRTY_RE = re.compile(
    r"(?i)(----+|option a|b22b8fe|handoff|clouds_pt\.comp|clouds_debug|"
    r"\bt1b?\b|\bt2\b|\bt3\b|\bu[125]\b|\bp2\.[0-9]|day 1[0-9]|day 2[0-9]|"
    r"phase [0-9]|stage[- ][0-9]|\btodo\b|ultra-lean|monumental|colossal|"
    r"dramatic|exact 1:1|0 extra vram|100% identical|guaranteed|"
    r"zero white-noise|maxwaves|bench\.py|eval\.py)"
)

BENIGN_BANG_RE = re.compile(
    r"(!=|!defined|!TAA|!FXAA|Thanks to Emin for letting me use his idea!|for finding this!)"
)

SHADER_EXTS = (".glsl", ".csh", ".fsh", ".vsh", ".gsh", ".tcs", ".tes")
BINARY_EXTS = (".png", ".jpg", ".jpeg", ".dat", ".bin", ".webp")


def git(repo, *args, text=True):
    return subprocess.check_output(["git", *args], cwd=repo, text=text, errors="replace" if text else None)


def strip_glsl_comments(src):
    out = []
    i = 0
    n = len(src)
    while i < n:
        if i + 1 < n and src[i] == "/" and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
        elif i + 1 < n and src[i] == "/" and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(src[i])
            i += 1
    return "".join(out)


def code_tokens(src, is_props=False):
    if is_props:
        return [
            line.strip()
            for line in src.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    return re.findall(r"\S+", strip_glsl_comments(src))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=".", help="Path to git worktree to audit")
    ap.add_argument("--base", required=True, help="Base commit/ref before new commits")
    ap.add_argument("--head", default="HEAD", help="Target head commit/ref")
    ap.add_argument("--source", default=None, help="Source dev commit/ref for code-token parity check")
    ap.add_argument(
        "--allow-diff",
        action="append",
        default=[],
        help="File path allowed to differ in tokens from --source (e.g. stripped debug blocks)",
    )
    args = ap.parse_args()

    commits = git(args.repo, "log", "--reverse", "--format=%H %s", f"{args.base}..{args.head}").splitlines()
    if not commits:
        print(f"No commits in {args.base}..{args.head}")
        return 1

    print(f"=== PER-COMMIT // AUDIT ({len(commits)} commits) ===")
    dirty_hits = []
    for line in commits:
        sha, subj = line.split(" ", 1)
        diff = git(args.repo, "show", "-U0", "--format=", sha, "--", "shaders/")
        cur = None
        add_c = del_c = 0
        for dl in diff.splitlines():
            if dl.startswith("diff --git "):
                cur = dl.split(" b/")[-1]
            elif dl.startswith("+") and not dl.startswith("+++"):
                s = dl[1:]
                if "//" in s and "http://" not in s and "https://" not in s:
                    add_c += 1
                    cmt = s[s.find("//"):]
                    cc = BENIGN_BANG_RE.sub("", cmt)
                    m = DIRTY_RE.search(cc)
                    if m or "!" in cc:
                        tag = m.group(0) if m else "!"
                        dirty_hits.append(f"{sha[:7]} {cur}: [{tag}] {cmt.strip()[:110]}")
                elif cur and cur.endswith((".properties", ".lang")) and s.lstrip().startswith("#"):
                    st = s.lstrip()
                    if not re.match(r"^#(if|ifdef|ifndef|elif|else|endif)\b", st):
                        cc = BENIGN_BANG_RE.sub("", st)
                        m = DIRTY_RE.search(cc)
                        if m or "!" in cc:
                            tag = m.group(0) if m else "!"
                            dirty_hits.append(f"{sha[:7]} {cur}: [{tag}] {st.strip()[:110]}")
                elif "----" in s and (s.strip().startswith("----") or "/*" in s):
                    dirty_hits.append(f"{sha[:7]} {cur}: [banner] {s.strip()[:110]}")
            elif dl.startswith("-") and not dl.startswith("---"):
                s = dl[1:]
                if "//" in s and "http://" not in s and "https://" not in s:
                    del_c += 1
        print(f"  {sha[:7]} | +{add_c:3d} -{del_c:3d} | {subj}")

    print(f"\nDirty comment hits: {len(dirty_hits)}")
    for h in dirty_hits[:40]:
        print(" ", h)

    # Check newly added shader files for ---- or /* ---- banners
    added_shaders = [
        f
        for f in git(args.repo, "diff", "--diff-filter=A", "--name-only", f"{args.base}..{args.head}", "--", "shaders/").splitlines()
        if f.endswith(SHADER_EXTS)
    ]
    banner_hits = []
    for rel in added_shaders:
        src = git(args.repo, "show", f"{args.head}:{rel}")
        for idx, l in enumerate(src.splitlines(), 1):
            if "----" in l:
                banner_hits.append(f"{rel}:{idx}: {l.strip()[:100]}")
    print(f"\nNew-file ---- banner hits ({len(added_shaders)} added shader files): {len(banner_hits)}")
    for b in banner_hits[:20]:
        print(" ", b)

    # Check non-shader files touched
    changed_all = git(args.repo, "diff", "--name-only", f"{args.base}..{args.head}").splitlines()
    non_shader = [f for f in changed_all if not f.startswith("shaders/")]
    print(f"\nNon-shader files in range: {non_shader or 'NONE'}")

    # Optional code-token parity check against --source
    token_mismatches = []
    if args.source:
        allow = set(args.allow_diff)
        shader_files = [f for f in changed_all if f.startswith("shaders/")]
        for rel in shader_files:
            if rel in allow:
                continue
            in_src = subprocess.run(
                ["git", "cat-file", "-e", f"{args.source}:{rel}"],
                cwd=args.repo,
                stderr=subprocess.DEVNULL,
            ).returncode == 0
            in_hd = subprocess.run(
                ["git", "cat-file", "-e", f"{args.head}:{rel}"],
                cwd=args.repo,
                stderr=subprocess.DEVNULL,
            ).returncode == 0
            if in_src != in_hd:
                token_mismatches.append(f"{rel}: existence mismatch (source={in_src}, head={in_hd})")
                continue
            if not in_src:
                continue
            if rel.endswith(BINARY_EXTS):
                ba = subprocess.check_output(["git", "show", f"{args.source}:{rel}"], cwd=args.repo)
                bb = subprocess.check_output(["git", "show", f"{args.head}:{rel}"], cwd=args.repo)
                if ba != bb:
                    token_mismatches.append(f"{rel}: binary mismatch")
                continue
            sa = git(args.repo, "show", f"{args.source}:{rel}")
            sb = git(args.repo, "show", f"{args.head}:{rel}")
            if rel.endswith(".mcmeta"):
                if sa != sb:
                    token_mismatches.append(f"{rel}: mcmeta mismatch")
                continue
            is_p = rel.endswith((".properties", ".lang"))
            ta = code_tokens(sa, is_p)
            tb = code_tokens(sb, is_p)
            if ta != tb:
                token_mismatches.append(f"{rel}: token diff (source={len(ta)}, head={len(tb)})")
        print(f"\nCode-token parity vs {args.source} ({len(shader_files)} shader files): {len(token_mismatches)} mismatch(es)")
        for m in token_mismatches[:20]:
            print(" ", m)

    failed = bool(dirty_hits or banner_hits or token_mismatches)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
