"""Mirror-only transport and content verification; never contact a remote host."""

import hashlib
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("tokenizer_mirror", ROOT / "scripts/download_pi05_tokenizer.py")
mirror = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mirror)


@pytest.mark.parametrize(
    "url",
    [
        "https://huggingface.co/google/model/file",
        "https://hf.co/file",
        "https://cas-bridge.xethub.hf.co/file",
        "https://modelscope.cn.evil.test/file",
        "http://modelscope.cn/file",
    ],
)
def test_official_or_untrusted_redirects_are_rejected(url):
    with pytest.raises(ValueError, match="non-mirror"):
        mirror.require_mirror_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://modelscope.cn/api/v1/models/file",
        "https://cdn-lfs-cn-1.modelscope.cn/file",
        "https://bucket.oss-cn-beijing.aliyuncs.com/file",
    ],
)
def test_mirror_and_its_download_hosts_are_allowed(url):
    mirror.require_mirror_url(url)


def test_download_ignores_hf_credentials_and_reuses_verified_files(tmp_path, monkeypatch):
    content = b"only verified tokenizer data"
    monkeypatch.setattr(
        mirror, "FILES", {"tokenizer.json": (len(content), hashlib.sha256(content).hexdigest())}
    )
    monkeypatch.setenv("HF_TOKEN", "must-not-leak")
    requests = []

    def open_request(request, timeout):
        requests.append(request)
        assert request.get_header("Authorization") is None
        assert "must-not-leak" not in request.full_url
        return io.BytesIO(content)

    monkeypatch.setattr(mirror.urllib.request, "build_opener", lambda *a: SimpleNamespace(open=open_request))
    mirror.download_file(tmp_path, "tokenizer.json")
    mirror.download_file(tmp_path, "tokenizer.json")
    assert (tmp_path / "tokenizer.json").read_bytes() == content
    assert len(requests) == 1
    assert not list(tmp_path.glob(".tokenizer*"))


def test_checksum_failure_preserves_existing_file(tmp_path, monkeypatch):
    expected = b"expected"
    monkeypatch.setattr(
        mirror, "FILES", {"tokenizer.json": (len(expected), hashlib.sha256(expected).hexdigest())}
    )
    monkeypatch.setattr(
        mirror.urllib.request,
        "build_opener",
        lambda *a: SimpleNamespace(open=lambda *a, **kw: io.BytesIO(b"corrupt!")),
    )
    (tmp_path / "tokenizer.json").write_bytes(b"prior content")
    with pytest.raises(ValueError, match="verification"):
        mirror.download_file(tmp_path, "tokenizer.json")
    assert (tmp_path / "tokenizer.json").read_bytes() == b"prior content"
    assert not list(tmp_path.glob(".tokenizer*"))
