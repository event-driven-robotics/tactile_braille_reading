"""Collection and per-test evidence only; no scientific test or fixture changes."""
import json
from pathlib import Path

import pytest

PROPERTY="m5c2_nodeid"
REPORT_PATH=None

def pytest_addoption(parser):
    group=parser.getgroup("M5c.2 regression evidence")
    group.addoption("--m5c2-collected",required=True)
    group.addoption("--m5c2-expected")
    group.addoption("--m5c2-reports")

def pytest_configure(config):
    global REPORT_PATH
    path=config.getoption("--m5c2-reports")
    REPORT_PATH=Path(path) if path else None
    if REPORT_PATH is not None:
        REPORT_PATH.touch(exist_ok=False)

def pytest_collection_finish(session):
    config=session.config
    ids=[item.nodeid for item in session.items]
    path=Path(config.getoption("--m5c2-collected"))
    with path.open("x") as f:
        json.dump(ids,f,indent=2)
        f.write("\n")
    expected=config.getoption("--m5c2-expected")
    if expected is not None:
        wanted=json.loads(Path(expected).read_text())
        if ids!=wanted or len(ids)!=len(set(ids)):
            pytest.exit("M5c.2 shard collection differs from pinned ordered inventory",returncode=3)
        for item in session.items:
            if any(k==PROPERTY for k,_ in item.user_properties):
                pytest.exit("M5c.2 reserved evidence property already present",returncode=3)
            item.user_properties.append((PROPERTY,item.nodeid))

def pytest_runtest_logreport(report):
    if REPORT_PATH is not None:
        row=dict(nodeid=report.nodeid,when=report.when,outcome=report.outcome,
                 wasxfail=getattr(report,"wasxfail",None))
        with REPORT_PATH.open("a") as f:
            f.write(json.dumps(row,ensure_ascii=True)+"\n")
