"""No-dependency routing tests using actual temporary Git histories."""
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import ci_scope


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        old = Path.cwd()
        self.addCleanup(os.chdir, old)
        os.chdir(self.tmp.name)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "CI fixture")
        self.git("config", "user.email", "ci@example.invalid")
        self.git("config", "core.filemode", "true")
        self.write("docs/a.md", "original\n")
        self.write("utils/code.py", "x = 1\n")
        self.base = self.save()

    def git(self, *args):
        return subprocess.check_output(["git", *args], stderr=subprocess.PIPE).decode().strip()

    def write(self, name, text="changed\n"):
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def save(self):
        self.git("add", "-A")
        self.git("commit", "-qm", "fixture")
        return self.git("rev-parse", "HEAD")

    def push(self, head, **overrides):
        return dict(ref="refs/heads/main", before=self.base, after=head,
                    created=False, deleted=False, forced=False) | overrides

    def route(self, head, full, payload=None, event="push"):
        actual, _, base = ci_scope.classify(event, self.push(head) if payload is None else payload, head)
        self.assertIs(actual, full)
        self.assertEqual(base, "" if full else self.base)

    def test_docs_add_modify(self):
        self.write("docs/a.md")
        self.write("docs/new-report.md")
        self.route(self.save(), False)

    def test_nonallowlisted_paths(self):
        for path in ("README.md", "AGENTS.md", "docs/AGENTS.md", "docs/agents.md", "docs/nested/a.md", "docs/a.pdf",
                     "docs/script.py", "docs/.hidden.md", "docs/odd\nname.md", "requirements.txt",
                     "pytest.ini", "scripts/tests/test_a.py", ".github/workflows/health-check.yml",
                     ".github/scripts/ci_scope.py", ".gitattributes", "utils/code.py"):
            with self.subTest(path=path):
                self.git("reset", "--hard", self.base)
                self.write("docs/a.md")
                self.write(path)
                self.route(self.save(), True)

    def test_delete_rename_mode_symlink(self):
        for kind in ("delete", "rename", "executable", "symlink"):
            with self.subTest(kind=kind):
                self.git("reset", "--hard", self.base)
                path = Path("docs/a.md")
                if kind == "delete":
                    path.unlink()
                elif kind == "rename":
                    path.rename("docs/b.md")
                elif kind == "executable":
                    path.chmod(0o755)
                else:
                    path.unlink()
                    path.symlink_to("../utils/code.py")
                self.route(self.save(), True)

    def test_empty_and_bad_metadata(self):
        self.route(self.base, True)
        self.write("docs/a.md")
        head = self.save()
        for changes in (dict(before="0" * 40), dict(before="1" * 40), dict(after=self.base),
                        dict(forced=True), dict(created=True), dict(deleted=True), dict(ref="refs/heads/other")):
            with self.subTest(changes=changes):
                self.route(head, True, self.push(head, **changes))
        self.route(head, True, {}, "workflow_dispatch")
        self.route(head, True, {}, "unknown")
        self.route(head, True, {})
        self.route(self.base, True)
        with patch.object(ci_scope, "git", side_effect=OSError("unavailable")):
            self.route(head, True)

    def test_pr_merge_and_mismatch(self):
        self.git("switch", "-qc", "topic")
        self.write("docs/a.md")
        tip = self.save()
        self.git("switch", "-q", "main")
        self.git("merge", "--no-ff", "-qm", "merge", "topic")
        head = self.git("rev-parse", "HEAD")
        event = dict(action="opened", pull_request=dict(base=dict(ref="main", sha=self.base), head=dict(sha=tip)))
        self.route(head, False, event, "pull_request")
        self.route(head, False)
        bad = copy.deepcopy(event)
        bad["pull_request"]["head"]["sha"] = self.base
        self.route(head, True, bad, "pull_request")
        self.route(head, True, event | {"action": "closed"}, "pull_request")
        self.git("switch", "-q", "topic")
        self.route(tip, True, event, "pull_request")

    def test_shallow_history(self):
        self.write("docs/a.md")
        first = self.save()
        self.write("docs/b.md")
        head = self.save()
        with tempfile.TemporaryDirectory() as clone:
            self.git("clone", "-q", "--depth=2", "file://" + self.tmp.name, clone)
            old = Path.cwd()
            try:
                os.chdir(clone)
                self.route(head, True)  # original before object absent
                actual, _, base = ci_scope.classify("push", self.push(head, before=first), head)
                self.assertIs(actual, False)
                self.assertEqual(base, first)
            finally:
                os.chdir(old)

    def test_binary_markdown(self):
        for data in (b"abc\0def", b"\xff\xfe"):
            with self.subTest(data=data):
                self.git("reset", "--hard", self.base)
                Path("docs/a.md").write_bytes(data)
                self.route(self.save(), True)

    def test_mixed_pr_and_push(self):
        self.git("switch", "-qc", "topic")
        self.write("utils/code.py", "x = 2\n")
        self.save()
        self.write("docs/a.md")
        tip = self.save()
        self.git("switch", "-q", "main")
        self.git("merge", "--no-ff", "-qm", "merge", "topic")
        head = self.git("rev-parse", "HEAD")
        event = dict(action="synchronize", pull_request=dict(base=dict(ref="main", sha=self.base), head=dict(sha=tip)))
        self.route(head, True, event, "pull_request")
        self.route(head, True)

    def test_shallow_pr_merge(self):
        self.git("switch", "-qc", "topic")
        self.write("docs/a.md")
        tip = self.save()
        self.git("switch", "-q", "main")
        self.git("merge", "--no-ff", "-qm", "merge", "topic")
        head = self.git("rev-parse", "HEAD")
        event = dict(action="reopened", pull_request=dict(base=dict(ref="main", sha=self.base), head=dict(sha=tip)))
        with tempfile.TemporaryDirectory() as clone:
            self.git("clone", "-q", "--depth=2", "file://" + self.tmp.name, clone)
            old = Path.cwd()
            try:
                os.chdir(clone)
                self.route(head, False, event, "pull_request")
                self.route(head, False)
            finally:
                os.chdir(old)

    def test_event_output(self):
        self.write("docs/a.md")
        head = self.save()
        Path("event.json").write_text(json.dumps(self.push(head)))
        with patch.dict(os.environ, GITHUB_EVENT_PATH="event.json", GITHUB_EVENT_NAME="push",
                        GITHUB_SHA=head, GITHUB_OUTPUT="output.txt"):
            ci_scope.main()
            self.assertEqual(Path("output.txt").read_text(), f"run_full=false\nbase={self.base}\n")
            Path("event.json").write_text("invalid JSON")
            ci_scope.main()
            self.assertTrue(Path("output.txt").read_text().endswith("run_full=true\nbase=\n"))


if __name__ == "__main__":
    unittest.main()
