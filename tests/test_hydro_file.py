r"""
Author: Wenyu Ouyang
Date: 2025-02-01 21:58:43
LastEditTime: 2025-02-02 06:31:18
LastEditors: Wenyu Ouyang
Description:
FilePath: \hydroutils\tests\test_hydro_file.py
Copyright (c) 2023-2024 Wenyu Ouyang. All rights reserved.
"""

import json

import numpy as np
import pytest

from hydroutils.hydro_file import (
    NumpyArrayEncoder,
    download_zip_files,
    serialize_json,
    serialize_json_np,
)


def test_default_with_ndarray():
    encoder = NumpyArrayEncoder()
    array = np.array([1, 2, 3])
    result = encoder.default(array)
    assert result == [1, 2, 3]


def test_default_with_integer():
    encoder = NumpyArrayEncoder()
    integer = np.int32(42)
    result = encoder.default(integer)
    assert result == 42


def test_default_with_floating():
    encoder = NumpyArrayEncoder()
    floating = np.float64(3.14)
    result = encoder.default(floating)
    assert result == 3.14


def test_default_with_all_numpy():
    encoder = NumpyArrayEncoder()
    array = np.array([np.int64(1), 2, 3])
    result = encoder.default(array)
    assert result == [1, 2, 3]


def test_serialize_json_np(tmp_path):
    test_dict = {
        "array": np.array([1, 2, 3]),
        "integer": np.int32(42),
        "floating": np.float64(3.14),
    }
    test_file = tmp_path / "test.json"
    serialize_json_np(test_dict, test_file)

    with open(test_file) as f:
        data = json.load(f)

    assert data["array"] == [1, 2, 3]
    assert data["integer"] == 42
    assert data["floating"] == 3.14


def test_serialize_json(tmp_path):
    test_dict = {"name": "John", "age": 30, "city": "New York"}
    test_file = tmp_path / "test_serialize.json"
    serialize_json(test_dict, test_file)

    with open(test_file, encoding="utf-8") as f:
        data = json.load(f)

    assert data["name"] == "John"
    assert data["age"] == 30
    assert data["city"] == "New York"


def test_serialize_json_with_non_ascii(tmp_path):
    test_dict = {"name": "张三", "age": 30, "city": "大连"}
    test_file = tmp_path / "test_serialize_non_ascii.json"
    serialize_json(test_dict, test_file, ensure_ascii=False)

    with open(test_file, encoding="utf-8") as f:
        data = json.load(f)

    assert data["name"] == "张三"
    assert data["age"] == 30
    assert data["city"] == "大连"


def test_download_zip_files_writes_each_response(tmp_path, monkeypatch):
    """The temporary SQLite cache must be usable during the download."""
    from pathlib import Path

    import async_retriever

    def retrieve(urls, read_method, *, cache_name, **kwargs):
        assert read_method == "binary"
        Path(cache_name).touch()
        return [b"first", b"second"]

    monkeypatch.setattr(async_retriever, "retrieve", retrieve)
    download_zip_files(
        ["https://example.org/a.zip", "https://example.org/b.zip"], tmp_path
    )
    assert (tmp_path / "a.zip").read_bytes() == b"first"
    assert (tmp_path / "b.zip").read_bytes() == b"second"


def test_missing_zip_response_does_not_publish_partial_batch(tmp_path, monkeypatch):
    import async_retriever

    monkeypatch.setattr(
        async_retriever, "retrieve", lambda *args, **kwargs: [b"ok", None]
    )
    with pytest.raises(ValueError, match="binary"):
        download_zip_files(
            ["https://example.org/a.zip", "https://example.org/b.zip"], tmp_path
        )
    assert list(tmp_path.iterdir()) == []


def test_small_downloads_only_accept_http(tmp_path):
    from hydroutils.hydro_file import download_excel, download_small_zip

    source = tmp_path / "sample.zip"
    source.write_bytes(b"not a remote file")
    with pytest.raises(ValueError, match="HTTP"):
        download_excel(source.as_uri(), tmp_path / "table.xls")
    with pytest.raises(ValueError, match="HTTP"):
        download_small_zip(source.as_uri(), tmp_path / "archives")
    assert not (tmp_path / "table.xls").exists()


def test_spreadsheet_download_preserves_binary_and_uses_cache(tmp_path, monkeypatch):
    from hydroutils.hydro_file import download_excel

    class Response:
        content = b"abc\xff"

        def raise_for_status(self):
            pass

    calls = []

    def get(url, *, timeout):
        calls.append((url, timeout))
        return Response()

    monkeypatch.setattr("requests.get", get)
    target = tmp_path / "table.xls"
    url = "https://example.org/data.xls"
    download_excel(url, target)
    download_excel(url, target)
    assert target.read_bytes() == Response.content
    assert calls == [(url, 30)]


def test_pickle_plain_data_and_explicit_trust_for_custom_objects(tmp_path):
    from datetime import date

    from hydroutils.hydro_file import serialize_pickle, unserialize_pickle

    path = tmp_path / "daily.pkl"
    rows = {"q": [3.2, None, 1.1]}
    serialize_pickle(rows, path)
    assert unserialize_pickle(path) == rows
    value = date(2020, 1, 1)
    serialize_pickle(value, path)
    with pytest.raises(ValueError, match="trusted"):
        unserialize_pickle(path)
    assert unserialize_pickle(path, trusted=True) == value
