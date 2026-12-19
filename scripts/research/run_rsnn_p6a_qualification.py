"""P6a.0 static preparation; separately gated P6a.1 primitive-only controller."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile

from scripts.research import rsnn_p6a_core as c

PY = Path.home()/".local/share/rsnn-envs/integration-ri-qualified/.venv/bin/python"
PREFIX = "scripts/research/"
FILES = {PREFIX+p for p in ("rsnn_p6a_core.py", "rsnn_p6a_primitive.py", "run_rsnn_p6a_qualification.py")}
FILES.add("docs/rsnn_p6a_executable_protocol.md")
HISTORICAL = {
    "e49821cb75b5a862a5d229a7efc80fb40e5a36eb": None,
    "bf71ca9397a97c00e30552bf85658324b04344da": None,
    "290e69e2764e4dc60462ae753cf43026c596924b": "a965619b7c8e4be75f20512b91f37e2182e8fca9",
    "94e877b084d718d20e260ba64fafbb6ea40ff60e": "ce5311a2148839971838f997eb3c0dc50a4996ad",
    "36792c98dc979e16a9c9da4bd7ac59d73eeb0838": "557fba3cafb2d13c6a0ae5e590330aecb06c2bde",
    "97c26ff3f312a7c47a946839cf5d4942077f1a8e": "d3ba9bc907f7f1f890e4f97e49018f030e5e735e",
    "3f1f25dfa910e43cdb3bd95df58611a4ff362239": "9f303c2e489a2e3a5ef95616fb75379b6e3064e7",
}
BLOBS = {"utils/train_snn.py": c.SOURCE, "utils/neuron_models.py": "be5c748572667f05556f48416232e8c7a7354b9c",
         "utils/snn.py": "e1440d40243cff8b8679a67ff3ee573203cebd68",
         "utils/rsnn_integrity.py": "600aed2f03fa5a0aad5cd772268a26ac7b6d837d",
         "utils/rsnn_rng.py": "ddfcb76a5925e57be34cd24bdb29ac882e2b4d9e",
         "scripts/tests/test_rsnn_memory_m2a.py": "8be124ba0c4c9e32d00a2f6e7d11b13a6ab66924"}
GIB = 1024**3
MIB = 1024**2
PROCESS_SECONDS = 900
PROGRESS_SECONDS = 180
MAX_GROUP_RSS = 8*GIB
MIN_AVAILABLE = 2*GIB
MIN_DISK_FREE = 4*GIB
MAX_CACHE = GIB
MAX_LOG = 64*MIB
MAX_SOURCE_EXPORT = 16*MIB
CACHE_VARS = ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH",
              "TMPDIR", "TORCH_EXTENSIONS_DIR", "TORCH_HOME")


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], text=True).rstrip("\n")


def entries(ref):
    return {v.split("\t", 1)[1]: v.split("\t", 1)[0] for v in git("ls-tree", "-r", ref).splitlines()}


def scope(out, pin):
    c.require(len(pin) == 40 and git("rev-parse", "HEAD") == pin, "approval pin mismatch")
    c.require(git("status", "--porcelain", "--untracked-files=all") == "", "dirty checkout")
    c.require(git("rev-parse", c.BASE+"^{tree}") == c.TREE and
              git("show", "-s", "--format=%P", pin) == c.BASE, "baseline/parent mismatch")
    before, after = entries(c.BASE), entries(pin)
    c.require(len(before) == 421 and len(after) == 425 and
              all(after.get(p) == v for p,v in before.items()) and set(after)-set(before) == FILES,
              "unexpected repository scope")
    for ref, tree in HISTORICAL.items():
        actual = git("rev-parse", ref+"^{tree}")
        c.require(tree is None or actual == tree, "historical tree mismatch")
    (out/"identities.txt").write_text("\n".join(git("show", "-s", "--format=%H %T %P", r)
        for r in (pin, c.BASE, *HISTORICAL))+"\n")
    (out/"research_blobs.txt").write_text(git("ls-tree", "-r", pin, "--", *sorted(FILES))+"\n")
    for p,h in BLOBS.items():
        c.require(git("rev-parse", c.BASE+":"+p) == h and git("hash-object", p) == h,
                  "source identity mismatch: "+p)
        (out/Path(p).name).write_bytes(Path(p).read_bytes())
    for p in sorted(FILES):
        if p.endswith(".py"):
            compile(Path(p).read_bytes(), p, "exec")  # only Python syntax
            (out/Path(p).name).write_bytes(Path(p).read_bytes())
    keys = c.static(out, (out/"train_snn.py").read_bytes())
    (out/"inventory.json").write_text(json.dumps(keys, indent=1)+"\n")
    print("PASS immutable scope, source extraction, Python syntax and inventory", flush=True)


def host_check(out):
    available = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable:")))*1024
    c.require(available >= MIN_AVAILABLE, "host memory floor")
    c.require(shutil.disk_usage(out).free >= MIN_DISK_FREE, "disk floor")
    return available


def rss_group(pgid):
    total = 0
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            fields = (p/"stat").read_text().rsplit(")", 1)[1].split()
            if int(fields[2]) == pgid:
                total += int(fields[21])*os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            continue
    return total


def tree_bytes(path):
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
        except FileNotFoundError:
            continue  # atomic cache publication during sampling
    return total


def kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    # Kill surviving group members, even if the group leader has exited.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=5)


def export_cache(out):
    """Hash all retained cache files, export bounded generated source text; no binary cache in ZIP."""
    manifest = []
    used = 0
    with (out/"generated_sources.jsonl").open("w") as f:
        for p in sorted((out/"cache").rglob("*")):
            if not p.is_file() or p.is_symlink():
                continue
            size = p.stat().st_size
            c.require(size <= MAX_CACHE, "single cache artifact above cap")
            with p.open("rb") as binary:
                digest = hashlib.file_digest(binary, "sha256").hexdigest()
            path = str(p.relative_to(out))
            manifest.append(dict(path=path, size=size, sha256=digest))
            if p.suffix in (".py", ".cpp", ".cu", ".h", ".ptx", ".ttir", ".ttgir", ".mlir", ".json"):
                c.require(size <= MAX_SOURCE_EXPORT-used, "generated source file above export cap")
                try:
                    text = p.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                row = json.dumps(dict(path=path, sha256=digest, text=text))+"\n"
                used += len(row.encode("utf-8"))
                c.require(used <= MAX_SOURCE_EXPORT, "generated source export cap exceeded")
                f.write(row)
    (out/"cache_manifest.json").write_text(json.dumps(manifest, indent=1)+"\n")
    return manifest


def validate(out, device):
    keys = c.inventory()
    rows = [json.loads(line) for line in (out/"cases.jsonl").read_text().splitlines()]
    c.require([r["key"] for r in rows] == keys, "case inventory incomplete/reordered")
    references = {}
    initial_rng = json.loads((out/"initial_rng.json").read_text())
    rng_digest = c.sha(json.dumps(initial_rng).encode())
    calls = 0
    for row in rows:
        k = row["key"]
        ident = tuple(k[:3]+k[4:])
        arm, science = k[3], row["science"]
        c.require(science["source_unchanged"] is True and science["rng_unchanged"] is True
                  and science["inputs"] == science["inputs_after"]
                  and science["scalars"] == science["scalars_after"]
                  and science["rng_before_sha256"] == science["rng_after_sha256"] == rng_digest,
                  "source or RNG change in evidence")
        c.require((k[4] == "fault") == (science["error"] is not None), "unexpected result type")
        if science["error"] is None:
            c.require(science["output"] is not None and not any(science["aliases"]), "ownership evidence")
        if arm == "R":
            references[ident] = science
        else:
            c.require(science == references[ident], "saved scientific mismatch")
        expected = int(arm in ("D","I") and not (k[4]=="fault" and k[-1].startswith("nominal_")))
        c.require(row["graph_calls"] == expected, "saved graph execution mismatch")
        calls += expected
    graphs = [json.loads(line) for line in (out/"graphs.jsonl").read_text().splitlines()]
    expected_graphs = [(a, list(g), ev) for g in c.groups() for a in ("D","I")
                       for ev in ("backend_enter","backend_return")]
    actual = [(r["arm"],r["group"],r["event"]) for r in graphs]
    # JSON changes the inner geometry tuple into a list.
    c.require(json.dumps(actual) == json.dumps(expected_graphs), "graph event inventory")
    c.require(json.loads((out/"initial_rng.json").read_text()) ==
              json.loads((out/"final_rng.json").read_text()), "saved RNG states differ")
    done = json.loads((out/"worker_complete.json").read_text())
    c.require(done["graphs"] == 24 and done["graph_calls"] == calls and
              done["graph_breaks"] == 0 and done["rng_unchanged"] is True, "worker completion evidence")
    cache = json.loads((out/"cache_manifest.json").read_text())
    names = [v["path"] for v in cache]
    c.require(any(p.endswith(".py") or p.endswith(".cpp") for p in names), "no generated source")
    c.require(any(p.endswith(".so") for p in names) if device == "cpu" else
              any(p.endswith(".cubin") or p.endswith(".ptx") for p in names),
              "no generated backend artifact evidence")
    return dict(records=len(rows), graphs=24, graph_calls=calls, pass_gate=True)


def worker(root, device, dtype):
    out = root/(device+"_"+dtype)
    out.mkdir()
    host_check(out)
    (out/"gpu_before.txt").write_text(subprocess.check_output(["nvidia-smi"], text=True, timeout=15))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", LC_ALL="C", MPLBACKEND="Agg",
               TORCH_LOGS="graph_breaks,recompiles,guards,output_code")
    for k in CACHE_VARS:
        p = out/"cache"/k.lower()
        p.mkdir(parents=True)
        env[k] = str(p)
    started = time.monotonic()
    log = out/"worker.log"
    proc = None
    high_rss = 0
    try:
        with log.open("wb") as stream:
            proc = subprocess.Popen([str(PY), "-B", "-m", "scripts.research.rsnn_p6a_primitive",
                "--out", str(out), "--reference", str(root/"train_snn.py"),
                "--device", device, "--dtype", dtype, "--execute-approved"],
                env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            while proc.poll() is None:
                now = time.monotonic()
                progress = out/"progress.json"
                heartbeat = json.loads(progress.read_text())["monotonic"] if progress.exists() else started
                c.require(now-started <= PROCESS_SECONDS, "qualification process timeout")
                c.require(now-heartbeat <= PROGRESS_SECONDS, "specialization/call progress timeout")
                host_check(out)
                high_rss = max(high_rss, rss_group(proc.pid))
                c.require(high_rss <= MAX_GROUP_RSS, "process-group RSS cap")
                c.require(tree_bytes(out/"cache") <= MAX_CACHE, "private cache cap")
                c.require(sum(p.stat().st_size for p in out.iterdir() if p.is_file()) <= MAX_LOG,
                          "worker evidence/log cap")
                time.sleep(0.25)
            c.require(proc.returncode == 0, "primitive child failed: "+str(proc.returncode))
            c.require(rss_group(proc.pid) == 0, "compiler descendants still present")
            c.require(time.monotonic()-started <= PROCESS_SECONDS and tree_bytes(out/"cache") <= MAX_CACHE,
                      "final process/cache cap")
            c.require(sum(p.stat().st_size for p in out.iterdir() if p.is_file()) <= MAX_LOG,
                      "final worker evidence/log cap")
    finally:
        if proc is not None and (proc.poll() is None or rss_group(proc.pid)):
            kill_group(proc)
        (out/"resource.json").write_text(json.dumps(dict(seconds=time.monotonic()-started,
            sampled_group_rss_bytes=high_rss, cache_bytes=tree_bytes(out/"cache"))))
        export_cache(out)
    return validate(out, device)


def package(out, rc):
    (out/"exit_status.txt").write_text(str(rc)+"\n")
    files = sorted(p for p in out.rglob("*") if p.is_file() and not p.is_symlink()
                   and "cache" not in p.relative_to(out).parts)
    manifest = out/"SHA256SUMS"
    def digest(p):
        with p.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    manifest.write_text("".join(f"{digest(p)}  {p.relative_to(out)}\n" for p in files))
    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for p in files+[manifest]:
            z.write(p, p.relative_to(out))
    with zipfile.ZipFile(archive) as z:
        c.require(z.testzip() is None, "archive CRC")
    archive.with_suffix(".zip.sha256").write_text(f"{digest(archive)}  {archive}\n")
    print("Evidence archive:", archive, flush=True)


def main():
    if sys.flags.optimize:
        raise RuntimeError("no optimized Python")
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--execute-primitive-approved", action="store_true")
    p.add_argument("--approved-commit", required=True)
    args = p.parse_args()
    os.chdir(git("rev-parse", "--show-toplevel"))
    os.umask(0o077)
    root = Path.cwd()/"results/rsnn_p6a"
    subprocess.run(["git","check-ignore","-q",str(root/"probe")], check=True)
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="primitive_" if args.execute_primitive_approved else "static_", dir=root))
    rc = 1
    try:
        scope(out, args.approved_commit)
        if args.execute_primitive_approved:
            c.require(Path(sys.executable) == PY and sys.version_info[:3] == (3,11,15),
                      "qualified interpreter mismatch")
            forbidden = [k for k in os.environ if k.startswith(("TORCHINDUCTOR_", "TORCHDYNAMO_", "TRITON_"))
                         or k in ("TORCH_LOGS","TORCH_COMPILE_DEBUG","TORCH_COMPILE_DISABLE",
                                  "PYTHONOPTIMIZE","TORCH_CUDA_ARCH_LIST")]
            c.require(not forbidden, "inherited compiler overrides: "+repr(forbidden))
            reports = {}
            for device,dtype in c.PROCESSES:
                reports[device+"_"+dtype] = worker(out,device,dtype)
            c.require(git("status","--porcelain","--untracked-files=all") == "", "checkout mutated")
            (out/"summary.json").write_text(json.dumps(reports, indent=2)+"\n")
            disposition = "Primitive qualification complete; review required. No native replay or timing."
        else:
            disposition = "Static preparation only; zero torch compiler invocations or numerical cases."
        (out/"disposition.txt").write_text(disposition+"\n")
        rc = 0
    except BaseException:
        (out/"failure.log").write_text(traceback.format_exc())
        raise
    finally:
        package(out,rc)


if __name__ == "__main__":
    main()
