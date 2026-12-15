"""E04/E05: local companion-boundary audit and persistent report reproduction.

Keep the full replay and supplementary report locally. Export only a compact
checksum/count audit and never sample records, scores, paths, or raw archives.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

import analyze_rsnn_campaign as campaign
import analyze_rsnn_campaign_stopping as es
import analyze_validation_samples as samples
from audit_rsnn_snapshot_overlap import load_reader
from audit_rsnn_consumer import READER_BLOB

ROOT = Path(__file__).resolve().parents[1]
TABLES = {
    "conditions.csv", "repetitions.csv", "per_class.csv", "curves.csv",
    "gradient_samples.csv", "weight_telemetry.csv", "paired_contrasts.csv",
    "hardware_bridges.csv", "sample_selected_final.csv", "sample_spike_summary.csv",
    "expected_confusion.csv", "sample_persistence.csv", "summary.json",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_manifest(root, exhaustive=False):
    """Verify relative paths and hashes; never expose local filenames in report."""
    root = Path(root).resolve()
    entries = {}
    for line in (root/"SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        require(re.fullmatch(r"[a-f0-9]{64}", sha) is not None, "Invalid manifest digest")
        p = (root/name).resolve()
        require(not Path(name).is_absolute() and root in p.parents and p.is_file()
                and name not in entries and p not in entries.values(), "Invalid manifest entry")
        require(es.digest(p) == sha, "Manifest checksum mismatch: "+name)
        entries[name] = p
    require(bool(entries), "Empty manifest")
    if exhaustive:
        actual = {p.relative_to(root).as_posix() for p in root.rglob("*")
                  if p.is_file() and p != root/"SHA256SUMS"}
        require(set(entries) == actual, "Unlisted or missing output files")
    return len(entries)


def compare_tables(original, replay):
    require({p.name for p in original.glob("*.csv")} == TABLES-{"summary.json"},
            "Original campaign CSV inventory mismatch")
    require({p.name for p in replay.glob("*.csv")} == TABLES-{"summary.json"},
            "Replay campaign CSV inventory mismatch")
    results = {}
    for name in sorted(TABLES):
        a,b = es.digest(original/name), es.digest(replay/name)
        results[name] = {"original_sha256":a, "replay_sha256":b, "byte_identical":a==b}
    return results


def expected_rejection(fn, message):
    try:
        fn()
    except ValueError as exc:
        # Keep original error details local; report expected category only.
        return message in str(exc)
    return False


def run_command(script, *args):
    subprocess.run([sys.executable,str(ROOT/"scripts"/script),*map(str,args)],
                   cwd=ROOT,check=True)


def run(root, checkout, output):
    root,checkout,output = (Path(x).resolve() for x in (root,checkout,output))
    require(output.parent == root and not output.exists(),
            "Use a new direct child of the preserved campaign")
    original = root/"analysis"
    replay = root/(output.name+"_local_replay")
    extended = root/(output.name+"_local_extended")
    require(not replay.exists() and not extended.exists(),"Local output already exists")
    reader = load_reader(checkout)
    initial_manifest_count = verify_manifest(root)
    source = json.loads((original/"summary.json").read_text())
    require(source["training_revision"] == campaign.PIN and
            source["recorded_dataset_sha256"] == campaign.DATA_SHA and
            source["complete_primary_grid"] is True and source["sample_analysis"] is True,
            "Unexpected original campaign")
    paths = campaign.stage_paths(json.loads((root/"inventory.json").read_text()),root)
    stages = {}
    for name,(aggregate,companion) in paths.items():
        ag,co = es.digest(aggregate),es.digest(companion)
        require(ag==source["stages"][name]["aggregate_sha256"] and
                co==source["stages"][name]["companion_sha256"],"Source archive mismatch: "+name)
        stages[name] = dict(aggregate_sha256=ag,companion_sha256=co,
                           aggregate_consumer_rejects_companion=expected_rejection(
                               lambda: reader.read_archive(companion),
                               "missing or duplicate archive members"))
    wrong_pair_rejected = expected_rejection(
        lambda: samples.read_samples(paths["missing_l2"][0],paths["initial"][1]),
        "Companion archive checksum or identity mismatch")
    # Full strict campaign replay includes all companion payload validation,
    # exact allowlists, sample/aggregate identity and metrics, and cross-stage membership.
    # No plots are needed for numerical byte comparison; the separate supplement
    # below regenerates its full report and figures.
    run_command("analyze_rsnn_campaign.py","--inventory",root/"inventory.json",
                "--campaign-dir",root,"--output",replay,"--no-plots")
    table_results = compare_tables(original,replay)
    reproduced = all(v["byte_identical"] for v in table_results.values())
    replay_summary = json.loads((replay/"summary.json").read_text())
    for name, result in stages.items():
        s = replay_summary["stages"][name]
        result.update(epochs=s["epochs"],repetitions=s["repetitions"],
                      sample_observations=s["sample_observations"],
                      strict_companion_replay_passed=True)
    ext = {"executed":False}
    if reproduced:
        run_command("analyze_rsnn_campaign_extended.py","--analysis",replay,"--output",extended)
        n = verify_manifest(extended,exhaustive=True)
        prov = json.loads((extended/"provenance.json").read_text())
        require(bool(prov["source_sha256"]) and
                all(name in TABLES and es.digest(replay/name)==sha
                    for name,sha in prov["source_sha256"].items()),"Extended source hash mismatch")
        csvs = list((extended/"tables").glob("*.csv"))
        pngs = {p.stem for p in (extended/"figures").glob("*.png")}
        pdfs = {p.stem for p in (extended/"figures").glob("*.pdf")}
        require(len(csvs)==15 and len(pngs)==4 and pngs==pdfs,
                "Unexpected extended report inventory")
        report = (extended/"report.md").read_text()
        links = re.findall(r"\]\(([^)]+)\)",report)
        require(bool(links) and all((extended/l).is_file() and
                extended in (extended/l).resolve().parents for l in links),
                "Extended report link mismatch")
        ext = dict(executed=True,manifest_entries=n,csv_count=len(csvs),
                   png_count=len(pngs),pdf_count=len(pdfs),
                   relative_links=len(links),source_hashes=prov["source_sha256"],
                   report_sha256=es.digest(extended/"report.md"),
                   manifest_sha256=es.digest(extended/"SHA256SUMS"))
    passed = bool(reproduced and ext["executed"] and wrong_pair_rejected and
                  all(s["aggregate_consumer_rejects_companion"] for s in stages.values()))
    evidence = dict(consumer_commit=es.ENGINE_REV,reader_blob=READER_BLOB,
                    audit_script_sha256=es.digest(Path(__file__)),
                    original_preservation_manifest_entries=initial_manifest_count,
                    original_preservation_manifest_sha256=es.digest(root/"SHA256SUMS"),
                    stages=stages,wrong_pair_rejected=wrong_pair_rejected,
                    numerical_replay=table_results,extended_report=ext,
                    all_scoped_checks_passed=passed)
    output.mkdir()
    (output/"audit.json").write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n")
    lines = ["# E04/E05 — companion boundary and persistent reproduction audit","",
             "Historical incomplete input-channel representation; class identity operator-confirmed.","",
             f"Original preservation manifest: {initial_manifest_count} entries verified.",
             "", "| Stage | Epochs | Repetitions | Sample observations | Aggregate-only consumer rejects companion |",
             "|---|---:|---:|---:|---|"]
    for name,s in stages.items():
        lines.append(f"| {name} | {s['epochs']} | {s['repetitions']} | {s['sample_observations']} | {s['aggregate_consumer_rejects_companion']} |")
    lines += ["",f"Wrong aggregate/companion pairing rejected: {wrong_pair_rejected}.",
              f"Numerical replay byte-identical: {sum(v['byte_identical'] for v in table_results.values())}/{len(table_results)} files.",
              f"A01–A04 workstation report executed: {ext['executed']}.",
              f"All scoped checks passed: {passed}.","",
              "The complete replay and supplementary report remain in separate local sibling directories. "
              "Only aggregate counts, hashes, and acceptance results are included here.","",
              "Full companion validation is performed by the existing campaign reader; "
              "the negative tests verify archive separation, not support for a sample-aware ES consumer. "
              "Consumer agreement still requires explicit cross-workstream review. "
              "The numerical replay excludes plots; the supplement regenerates and checks its own PNG/PDF files "
              "and links, without asserting byte equality of timestamped PDF files.","",
              "No new training, test data, runtime changes or corrected-input transfer claim."]
    (output/"report.md").write_text("\n".join(lines)+"\n")
    (output/"SHA256SUMS").write_text("".join(f"{es.digest(p)}  {p.name}\n"
                                           for p in sorted(output.iterdir()) if p.is_file()))
    print("Compact evidence:",output)
    print("Full local replay:",replay)
    if ext["executed"]:
        print("Full local supplementary report:",extended)
    print("All scoped checks passed:",passed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign-dir",type=Path,required=True)
    p.add_argument("--es-checkout",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    run(args.campaign_dir,args.es_checkout,args.output)
