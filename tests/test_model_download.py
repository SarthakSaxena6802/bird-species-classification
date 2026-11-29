import functools
import http.server
import threading

import pytest

from src.model_download import FILES, ensure_model


@pytest.fixture
def release_server(tmp_path):
    """A local web server holding the two model files, like a GitHub release's download folder."""
    root = tmp_path / "release"
    root.mkdir()
    (root / "model.onnx").write_bytes(b"onnx-bytes")
    (root / "meta.json").write_text("{}")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    handler.log_message = lambda *a, **k: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", root
    server.shutdown()


def test_downloads_missing_files_once(tmp_path, release_server):
    url, root = release_server
    target = tmp_path / "model"
    assert ensure_model(target, url) == target
    assert (target / "model.onnx").read_bytes() == b"onnx-bytes"
    (root / "model.onnx").write_bytes(b"changed")           # a second call must not download again
    ensure_model(target, url + "/")
    assert (target / "model.onnx").read_bytes() == b"onnx-bytes"


def test_missing_files_without_an_address_explain_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="MODEL_URL_BASE"):
        ensure_model(tmp_path / "nope", None)


def test_failed_download_leaves_no_half_file(tmp_path, release_server):
    url, _ = release_server
    with pytest.raises(Exception):
        ensure_model(tmp_path / "model", url + "/does-not-exist")
    assert not [p for p in (tmp_path / "model").glob("*") if p.name in FILES or p.suffix == ".part"]
