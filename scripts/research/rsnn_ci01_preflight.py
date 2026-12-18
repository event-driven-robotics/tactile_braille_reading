#!/usr/bin/env python3
"""Read-only GitHub CI01 evidence collector; no checkout, push or training."""
import argparse
import datetime as dt
import json
from pathlib import Path
import re
import subprocess
import sys

REPO = "event-driven-robotics/tactile_braille_reading"
MAIN = "bb3f1d4dc67944a10761acd9b858e237a98a2367"
OLD = "80acfc536fa244bc55b7c9d8ea479c14c7073577"
RESEARCH = "19981c385272f195758cd03a7fcde4805242720d"
MAIN_RUN = "50094152598"
DRAFT_RUN = "50094428143"
DRAFT = "6c30b58efc0a68785370adf04345c6cc7c394df1"


def run(*args):
    p = subprocess.run(args, text=True, capture_output=True, check=False)
    if p.returncode:
        raise RuntimeError(f"{args[0]} {args[1]} exited {p.returncode}: {p.stderr.strip()}")
    return p.stdout


def gh_json(*args):
    return json.loads(run("gh", *args))


def workflow(run_id):
    return gh_json("run", "view", run_id, "--repo", REPO, "--json",
                   "databaseId,headSha,event,status,conclusion,workflowName,url,jobs")


def compare(base, head):
    data = gh_json("api", f"repos/{REPO}/compare/{base}...{head}")
    return {"ahead_by": data["ahead_by"], "behind_by": data["behind_by"],
            "merge_base": data["merge_base_commit"]["sha"],
            "files": [dict(path=f["filename"], status=f["status"]) for f in data["files"]]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("rsnn_ci01_preflight.json"))
    args = p.parse_args()
    if args.output.exists():
        p.error("Output already exists; choose a fresh filename.")
    evidence = {"collected_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "repository": REPO, "checks": {}, "errors": []}
    checks = evidence["checks"]

    def collect(key, fn):
        try:
            evidence[key] = fn()
            return evidence[key]
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            evidence["errors"].append(f"{key}: {exc}")
            return None

    pr = collect("pr15", lambda: gh_json("pr", "view", "15", "--repo", REPO,
                 "--json", "number,state,mergedAt,mergeCommit,body,comments,url"))
    if pr:
        checks["pr15_merged_at_expected_commit"] = (pr.get("state") == "MERGED" and
            (pr.get("mergeCommit") or {}).get("oid") == MAIN)
    for key, branch, expected in (("main", "main", MAIN),
                                  ("research", "feature/rsnn-research-followup", RESEARCH),
                                  ("integration", "integration/rsnn-research-followup", DRAFT)):
        ref = collect(key + "_ref", lambda b=branch: gh_json("api", f"repos/{REPO}/git/ref/heads/{b}"))
        if ref:
            actual = ref.get("object", {}).get("sha")
            matches = actual == expected
            if key == "integration" and actual and not matches:
                # Permit only the commit that installs this read-only collector.
                install = collect("integration_preflight_install_delta", lambda: compare(DRAFT, actual))
                matches = bool(install and install["ahead_by"] == 1 and
                               install["behind_by"] == 0 and install["merge_base"] == DRAFT and
                               install["files"] == [{"path": "scripts/research/rsnn_ci01_preflight.py",
                                                     "status": "added"}])
            checks[key + "_at_expected_revision"] = matches

    delta = collect("main_ci_only_delta", lambda: compare(OLD, MAIN))
    if delta:
        expected = {".github/scripts/check_clamp_boundary.py", ".github/workflows/health-check.yml",
                    ".github/workflows/pytorch-clamp-diagnostic.yml", "docs/rsnn_ci_pytorch_compatibility.md"}
        checks["main_ci_only_delta"] = (delta["ahead_by"] == 2 and delta["behind_by"] == 0 and
            delta["merge_base"] == OLD and {f["path"] for f in delta["files"]} == expected)
    for key, path in (("ci01_document", "docs/rsnn_ci_pytorch_compatibility.md"),
                      ("health_workflow", ".github/workflows/health-check.yml"),
                      ("clamp_probe", ".github/scripts/check_clamp_boundary.py")):
        collect(key, lambda path=path: run("gh", "api", "-H", "Accept: application/vnd.github.raw+json",
                f"repos/{REPO}/contents/{path}?ref={MAIN}"))
    if "health_workflow" in evidence:
        checks["ci_pin_and_required_probe"] = ("torch==2.13.0" in evidence["health_workflow"] and
              "check_clamp_boundary.py --version 2.13.0 --require-accepted" in evidence["health_workflow"])
    if "clamp_probe" in evidence:
        checks["probe_expected_boundary"] = "accepted = [0.0, 1.0, 1.0]" in evidence["clamp_probe"]

    for label, run_id, sha, event in (("post_merge_ci", MAIN_RUN, MAIN, "push"),
                                     ("batch_a_ci", DRAFT_RUN, DRAFT, "pull_request")):
        info = collect(label, lambda rid=run_id: workflow(rid))
        if not info:
            continue
        checks[label + "_identity"] = (info.get("headSha") == sha and info.get("event") == event and
                                         info.get("workflowName") == "Health Check")
        checks[label + "_success"] = info.get("status") == "completed" and info.get("conclusion") == "success"
        jobs = [j for j in info.get("jobs", []) if j.get("name", "").startswith("full")]
        if len(jobs) == 1 and jobs[0].get("status") == "completed":
            job = jobs[0]
            log = collect(label + "_log", lambda job_id=job["databaseId"], rid=run_id:
                          run("gh", "run", "view", rid, "--repo", REPO, "--job", str(job_id), "--log"))
            if log is not None:
                # Preserve focused evidence, not the entire dependency-install log.
                lines = [line for line in log.splitlines() if re.search(
                    r"BOUNDARY RESULT:|gradient=|PyTorch:|\b(?:passed|failed|skipped|errors?)\b|FAILED |ERROR ", line, re.I)]
                evidence[label + "_log"] = lines[-200:]
                checks[label + "_accepted_clamp"] = "BOUNDARY RESULT: ACCEPTED_GE" in log
                checks[label + "_full_job_success"] = job.get("conclusion") == "success"

    required = ("pr15_merged_at_expected_commit", "main_at_expected_revision", "research_at_expected_revision",
                "integration_at_expected_revision", "main_ci_only_delta", "ci_pin_and_required_probe",
                "probe_expected_boundary", "post_merge_ci_identity", "post_merge_ci_success",
                "post_merge_ci_accepted_clamp", "post_merge_ci_full_job_success")
    evidence["ci01_preflight_pass"] = all(checks.get(key) is True for key in required)
    evidence["batch_a_runtime_pass"] = all(checks.get("batch_a_ci_" + key) is True for key in
                                         ("identity", "success", "accepted_clamp", "full_job_success"))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(evidence, f, indent=2)
        f.write("\n")
    print(f"Evidence: {args.output}")
    print("CI01 preflight:", "PASS" if evidence["ci01_preflight_pass"] else "NOT VERIFIED")
    print("Batch A runtime:", "PASS" if evidence["batch_a_runtime_pass"] else "NOT VERIFIED")
    for name in required:
        if checks.get(name) is not True:
            print("Unverified:", name)
    for error in evidence["errors"]:
        print("Evidence retrieval error:", error, file=sys.stderr)
    return 0 if evidence["ci01_preflight_pass"] and evidence["batch_a_runtime_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
