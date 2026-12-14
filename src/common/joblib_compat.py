"""Cross-platform joblib loader that handles XGBoost Booster pickles across Linux/Windows."""
from __future__ import annotations

import json
import struct
import threading
from pathlib import Path

import joblib
import xgboost as xgb

_PATCH_LOCK = threading.Lock()


def _parse_ubjson(buf: bytes | bytearray) -> dict:
    """Minimal UBJSON parser for extracting Model/Config from serialized XGBoost buffers."""
    i = 0
    fmts = {ord("i"): ">b", ord("U"): ">B", ord("I"): ">h", ord("l"): ">i",
            ord("L"): ">q", ord("d"): ">f", ord("D"): ">d", ord("C"): "c"}

    def read_int() -> int:
        nonlocal i
        tag = buf[i]
        i += 1
        fmt = fmts.get(tag)
        if fmt is None or tag in (ord("d"), ord("D"), ord("C")):
            raise ValueError(f"Unsupported UBJSON int tag: {tag}")
        size = struct.calcsize(fmt)
        val = struct.unpack(fmt, buf[i:i + size])[0]
        i += size
        return int(val)

    def read_val(tag: int | None = None):
        nonlocal i
        if tag is None:
            tag = buf[i]
            i += 1
        if tag == ord("Z"):
            return None
        if tag == ord("T"):
            return True
        if tag == ord("F"):
            return False
        if tag in fmts:
            fmt = fmts[tag]
            size = struct.calcsize(fmt)
            val = struct.unpack(fmt, buf[i:i + size])[0]
            i += size
            return val
        if tag == ord("S"):
            n = read_int()
            val = buf[i:i + n].decode("utf-8", "replace")
            i += n
            return val
        if tag == ord("{"):
            out = {}
            while buf[i] != ord("}"):
                n = read_int()
                k = buf[i:i + n].decode("utf-8", "replace")
                i += n
                out[k] = read_val()
            i += 1
            return out
        if tag == ord("["):
            if buf[i] == ord("$"):
                i += 1
                elem_tag = buf[i]
                i += 1
                if buf[i] != ord("#"):
                    raise ValueError("Expected '#' in typed UBJSON array")
                i += 1
                count = read_int()
                return [read_val(elem_tag) for _ in range(count)]
            if buf[i] == ord("#"):
                i += 1
                count = read_int()
                return [read_val() for _ in range(count)]
            out = []
            while buf[i] != ord("]"):
                out.append(read_val())
            i += 1
            return out
        raise ValueError(f"Unsupported UBJSON tag: {tag}")

    return read_val()


def load_joblib_compat(path: Path | str):
    """
    Load a joblib artifact. If an XGBoost Booster fails to unpickle due to
    cross-OS std::mt19937 rng_state format differences (Linux libstdc++ vs Windows MSVC),
    reconstruct the Booster from its embedded UBJSON Model and Config with native rng_state.
    """
    try:
        return joblib.load(path)
    except xgb.core.XGBoostError:
        with _PATCH_LOCK:
            orig_setstate = xgb.Booster.__setstate__

            def _compat_setstate(self, state: dict) -> None:
                try:
                    orig_setstate(self, state)
                except xgb.core.XGBoostError:
                    buf = state.get("handle")
                    if buf is None:
                        raise
                    parsed = _parse_ubjson(buf)
                    booster = xgb.Booster()
                    booster.load_model(bytearray(json.dumps(parsed["Model"]).encode("utf-8")))
                    native_cfg = json.loads(booster.save_config())
                    cfg = parsed["Config"]
                    gp = cfg.get("learner", {}).get("generic_param", {})
                    if "rng_state" in gp:
                        gp["rng_state"] = native_cfg["learner"]["generic_param"]["rng_state"]
                    booster.load_config(json.dumps(cfg))
                    state = dict(state)
                    state["handle"] = booster.handle
                    booster.handle = None
                    self.__dict__.update(state)

            xgb.Booster.__setstate__ = _compat_setstate
            try:
                return joblib.load(path)
            finally:
                xgb.Booster.__setstate__ = orig_setstate
