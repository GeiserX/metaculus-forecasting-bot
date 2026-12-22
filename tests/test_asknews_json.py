import importlib.util
import json
import sys

import pytest
from asknews_sdk import AskNewsSDK, utils

import asknews_json


def test_orjson_is_not_installed_and_the_stand_in_does_not_leak():
    assert importlib.util.find_spec("orjson") is None
    assert "orjson" not in sys.modules
    assert utils.orjson.dumps is asknews_json.dumps


def test_forecasting_tools_searcher_imports():
    from forecasting_tools.helpers.asknews_searcher import AskNewsSearcher

    assert AskNewsSearcher


def test_sdk_request_body_is_compact_utf8():
    body = {"query": "elección €", "n": 1, "ok": True, "none": None}
    with AskNewsSDK(api_key="unused") as sdk:
        request = sdk.client.build_api_request("POST", "/v1/test", body=body)
    assert request.content == '{"query":"elección €","n":1,"ok":true,"none":null}'.encode()


def test_deserialize_reads_utf8_bytes():
    assert utils.deserialize('{"título":[1,2.5,null]}'.encode()) == {"título": [1, 2.5, None]}
    with pytest.raises(json.JSONDecodeError):
        utils.deserialize(b"<html>")


def test_non_finite_numbers_are_refused():
    with pytest.raises(ValueError):
        utils.serialize({"x": float("nan")})
