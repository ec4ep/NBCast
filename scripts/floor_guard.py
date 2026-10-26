"""Floor guard (CONSTRAINTS.md "Floor"): flags the moves that lower the bar in the diff since a base commit.

Port of agent-skills constraint-driven-development/references/floor-guard.md to the Python stdlib, so it runs on
the laptop (git) without the project venv. Contract kept: the diff is base..working tree plus untracked files;
it reports rule and location only; exit 0 clean, 1 violation, 2 could not run (never read 2 as 0).

Python patterns, following the floor as written: a suppression (# noqa, # type: ignore, pragma: no cover) or a
skip (pytest.mark.skip/xfail, pytest.skip, importorskip) passes only with a reason on the same line (text after
a second "#", or reason=); stubs are raise NotImplementedError, a bare except/pass on one line, TODO/FIXME.
Removed assertions in test files that still exist, deleted test files, and changed or removed rules in
CONSTRAINTS.md are reported too (the guard cannot tell tightening from loosening there, so it asks a human).

    python3 scripts/floor_guard.py [--base REF]      (default HEAD; bash scripts/floor_guard.sh wraps it)
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys

SUPPRESSION = re.compile(r"#\s*noqa|#\s*type:\s*ignore|pragma:\s*no cover")
SKIP = re.compile(r"pytest\.mark\.(skip|skipif|xfail)\b|pytest\.skip\(|importorskip\(")
STUB = re.compile(r"raise NotImplementedError|^\s*except\s*(\w+(\.\w+)*)?\s*(as \w+)?:\s*pass\s*$|\bTODO\b|\bFIXME\b")
ASSERTION = re.compile(r"\bassert\b|pytest\.raises|assert_\w+\(|\.assert\w*\(")
SELF = "scripts/floor_guard.py"  # its own pattern strings would match


def git(*args: str, ok_codes: tuple[int, ...] = (0,)) -> str:
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    if r.returncode not in ok_codes:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


NOQA_CODES = re.compile(r"^(:\s*[A-Z]+\d+(\s*,\s*[A-Z]+\d+)*)?")


def has_reason(text: str) -> bool:
    """A reason beside the marker: 'reason=', or words after the suppression (and its codes), or a comment
    after a skip call."""
    if "reason=" in text:
        return True
    m = SUPPRESSION.search(text)
    if m:
        rest = text[m.end():]
        rest = rest[NOQA_CODES.match(rest).end():]
        return bool(re.search(r"[A-Za-z]{3,}", rest))
    m = SKIP.search(text)
    return bool(m and re.search(r"#\s*\S{3,}", text[m.end():]))


def parse_diff(diff: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[str]]:
    added, removed, deleted = [], [], []
    file = old = ""
    header = False
    for line in diff.split("\n"):
        if line.startswith("diff "):
            header = True
        elif line.startswith("@@"):
            header = False
        elif header:
            if line.startswith("--- "):
                old = re.sub(r"^[ab]/", "", line[4:])
            elif line.startswith("+++ "):
                new = re.sub(r"^[ab]/", "", line[4:])
                file = old if new == "/dev/null" else new
                if new == "/dev/null":
                    deleted.append(file)
        elif line.startswith("+"):
            added.append((file, line[1:]))
        elif line.startswith("-"):
            removed.append((file, line[1:]))
    return added, removed, deleted


def is_test(path: str) -> bool:
    return bool(re.search(r"(^|/)test_[^/]*\.py$|(^|/)conftest\.py$", path))


def rule_key(text: str) -> str | None:
    s = text.strip()
    if s.startswith("|") and not re.fullmatch(r"\|[-| ]*\|?", s):
        cells = [c.strip() for c in s.split("|") if c.strip()]
        return cells[0] if cells else None
    if re.match(r"[-*] ", s):
        return s[2:].split(":")[0].strip()
    return None


def findings_for(added, removed, deleted) -> list[tuple[str, str, str]]:
    out = []
    for f, text in added:
        if f == SELF:
            continue
        if f.endswith(".py"):
            if SUPPRESSION.search(text) and not has_reason(text):
                out.append(("silenced-checker", f, text))
            if SKIP.search(text) and not has_reason(text):
                out.append(("test-made-easier", f, text))
            if STUB.search(text):
                out.append(("unfinished-work", f, text))
    out += [("test-deleted", f, "file deleted") for f in deleted if is_test(f)]
    out += [("assertion-removed", f, text) for f, text in removed
            if is_test(f) and f not in deleted and ASSERTION.search(text)
            and not any(a == (f, text) for a in added)]  # a moved line is not a removed assertion
    old_rules = {rule_key(t): t for f, t in removed if f.endswith("CONSTRAINTS.md") and rule_key(t)}
    new_rules = {rule_key(t): t for f, t in added if f.endswith("CONSTRAINTS.md") and rule_key(t)}
    for key, text in old_rules.items():
        if key not in new_rules:
            out.append(("rule-removed", "CONSTRAINTS.md", text))
        elif re.findall(r"\d+(?:[.,]\d+)?", text) != re.findall(r"\d+(?:[.,]\d+)?", new_rules[key]):
            out.append(("threshold-changed", "CONSTRAINTS.md", f"{text.strip()}  ->  {new_rules[key].strip()}"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="HEAD")
    args = ap.parse_args()
    try:
        top = git("rev-parse", "--show-toplevel").strip()
        import os
        os.chdir(top)
        base = git("merge-base", args.base, "HEAD").strip()
        diff = git("diff", "--unified=0", base, "--")
        for f in filter(None, git("ls-files", "--others", "--exclude-standard").split("\n")):
            diff += "\n" + git("diff", "--no-index", "--unified=0", "/dev/null", f, ok_codes=(0, 1))
    except RuntimeError as e:
        print(f"floor-guard: {e}", file=sys.stderr)
        return 2
    found = findings_for(*parse_diff(diff))
    if not found:
        print(f"floor-guard: clean (since {base[:12]})")
        return 0
    print(f"floor-guard: {len(found)} floor violation(s) since {base[:12]}:", file=sys.stderr)
    for rule, f, text in found:
        print(f"  [{rule}] {f}: {text.strip()[:120]}", file=sys.stderr)
    print("\nEach is a move that lowers the bar: fix the code, add the reason beside it, or record a D-xx.",
          file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
