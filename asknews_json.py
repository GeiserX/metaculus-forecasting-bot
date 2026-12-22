"""
Loads the AskNews SDK without orjson.

forecasting_tools imports asknews_sdk, and asknews_sdk/utils.py imports orjson for two calls:
dumps and loads. Every orjson release has unpatched memory bugs, so pyproject.toml excludes it and
this module supplies those two calls from the standard library.

Import this module before forecasting_tools. The stand-in is in sys.modules only while
asknews_sdk.utils loads, so no other package can pick up a partial orjson.
"""
import json
import sys
import types
from typing import Any


def dumps(data: Any) -> bytes:
    """
    Compact UTF-8 bytes, like orjson.dumps. One difference: orjson writes NaN and infinity as
    null, and this raises ValueError.
    """
    return json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def loads(data: bytes) -> Any:
    return json.loads(data)


def _load_asknews() -> None:
    stand_in = types.ModuleType("orjson")
    stand_in.dumps = dumps
    stand_in.loads = loads
    missing = object()
    previous = sys.modules.get("orjson", missing)
    sys.modules["orjson"] = stand_in
    try:
        import asknews_sdk.utils  # noqa: F401
    finally:
        if previous is missing:
            del sys.modules["orjson"]
        else:
            sys.modules["orjson"] = previous


_load_asknews()
