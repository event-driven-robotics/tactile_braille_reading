"""Conservative CI routing based on the complete checked-out Git tree delta."""
import json
import os
from pathlib import Path
import re
import subprocess

SHA = re.compile(r"[0-9a-f]{40}")
DOC = re.compile(rb"docs/[A-Za-z0-9][A-Za-z0-9_-]*\.md")


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], stderr=subprocess.PIPE)


def commit(value):
    if not isinstance(value, str) or not SHA.fullmatch(value) or value == "0" * 40:
        raise ValueError("missing or invalid commit identity")
    if git("cat-file", "-t", value).strip() != b"commit":
        raise ValueError("not a commit")
    return value


def comparison(event, payload, expected_head):
    head = commit(expected_head)
    if git("rev-parse", "HEAD").decode().strip() != head:
        raise ValueError("checkout identity mismatch")
    if event == "pull_request":
        pr = payload["pull_request"]
        if payload["action"] not in ("opened", "reopened", "synchronize") or pr["base"]["ref"] != "main":
            raise ValueError("unqualified PR event")
        base = commit(pr["base"]["sha"])
        tip = commit(pr["head"]["sha"])
        # Inspect actual commit headers (not shallow-history traversal).
        parents = [line[7:].decode() for line in git("cat-file", "-p", head).split(b"\n\n", 1)[0].splitlines()
                   if line.startswith(b"parent ")]
        if parents != [base, tip]:
            raise ValueError("checkout is not the expected PR merge commit")
    elif event == "push":
        if payload["ref"] != "refs/heads/main" or any(payload[k] is not False for k in ("created", "deleted", "forced")):
            raise ValueError("unqualified push event")
        base = commit(payload["before"])
        if commit(payload["after"]) != head:
            raise ValueError("push checkout mismatch")
        git("merge-base", "--is-ancestor", base, head)
    else:
        raise ValueError("manual or unknown event")
    return base, head


def docs_only(raw):
    if not raw or not raw.endswith(b"\0"):
        return False
    entries = raw[:-1].split(b"\0")
    if len(entries) % 2:
        return False
    for header, path in zip(entries[::2], entries[1::2]):
        fields = header.split(b" ")
        if len(fields) != 5 or not DOC.fullmatch(path):
            return False
        old, new, old_sha, new_sha, status = fields
        if path.lower() == b"docs/agents.md":
            return False
        if not SHA.fullmatch(old_sha.decode("ascii")) or not SHA.fullmatch(new_sha.decode("ascii")):
            return False
        if new != b"100644" or new_sha == b"0" * 40:
            return False
        if status == b"A":
            if old != b":000000" or old_sha != b"0" * 40:
                return False
        elif status == b"M":
            if old != b":100644" or old_sha == b"0" * 40:
                return False
        else:
            return False
        # Do not treat binary content masquerading as Markdown as docs-only.
        for blob in (old_sha, new_sha):
            if blob == b"0" * 40:
                continue
            data = git("cat-file", "blob", blob.decode("ascii"))
            if b"\0" in data:
                return False
            data.decode("utf-8")
    return True


def classify(event, payload, expected_head):
    """Return (run_full, reason, base); uncertain comparisons always run full."""
    try:
        base, head = comparison(event, payload, expected_head)
        raw = git("diff", "--raw", "-z", "--no-renames", "--no-ext-diff", "--no-textconv",
                  "--ignore-submodules=none", "--no-relative", "--abbrev=40", base, head, "--")
        if docs_only(raw):
            return False, "only added/modified regular Markdown under docs/", base
        return True, "empty delta or changes outside the documentation allowlist", ""
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        return True, f"unverified comparison ({type(exc).__name__})", ""


def main():
    try:
        payload = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
        full, reason, base = classify(os.environ["GITHUB_EVENT_NAME"], payload, os.environ["GITHUB_SHA"])
    except (OSError, ValueError, KeyError, TypeError):
        full, reason, base = True, "event metadata unavailable", ""
    print(f"CI scope: {'full' if full else 'documentation-only'} ({reason})")
    # Only the literal false written by a successful classifier can skip full CI.
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        output.write(f"run_full={str(full).lower()}\nbase={base}\n")


if __name__ == "__main__":
    main()
