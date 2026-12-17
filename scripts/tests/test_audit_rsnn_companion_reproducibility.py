import hashlib
import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit_rsnn_companion_reproducibility import verify_manifest, expected_rejection


def test_manifest_valid_and_unlisted(tmp_path):
    p=tmp_path/"a.txt"
    p.write_text("test")
    (tmp_path/"SHA256SUMS").write_text(hashlib.sha256(p.read_bytes()).hexdigest()+"  a.txt\n")
    assert verify_manifest(tmp_path,exhaustive=True)==1
    (tmp_path/"unlisted").touch()
    with pytest.raises(ValueError,match="Unlisted"):
        verify_manifest(tmp_path,exhaustive=True)


def test_manifest_rejects_modified_file(tmp_path):
    p=tmp_path/"a.txt"
    p.write_text("test")
    (tmp_path/"SHA256SUMS").write_text("0"*64+"  a.txt\n")
    with pytest.raises(ValueError,match="checksum mismatch"):
        verify_manifest(tmp_path)


def test_expected_rejection_is_specific():
    def failure():
        raise ValueError("wrong identity")
    assert expected_rejection(failure,"wrong identity")
    assert not expected_rejection(failure,"unrelated")
    assert not expected_rejection(lambda: None,"wrong identity")
