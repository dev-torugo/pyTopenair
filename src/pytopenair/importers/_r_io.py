"""Pure-Python reader for R ``.rds`` and ``.RData`` (XDR v2/v3) files, plus CSV/Parquet helpers."""

from __future__ import annotations

import bz2
from dataclasses import dataclass
import gzip
import io
import lzma
import struct
from typing import Any

import numpy as np
import pandas as pd

# R SEXPTYPE constants from R's serialize.c
_NILSXP = 0
_SYMSXP = 1
_LISTSXP = 2
_CLOSXP = 3
_ENVSXP = 4
_PROMSXP = 5
_LANGSXP = 6
_SPECIALSXP = 7
_BUILTINSXP = 8
_CHARSXP = 9
_LGLSXP = 10
_INTSXP = 13
_REALSXP = 14
_CPLXSXP = 15
_STRSXP = 16
_DOTSXP = 17
_ANYSXP = 18
_VECSXP = 19
_EXPRSXP = 20
_BCODESXP = 21
_EXTPTRSXP = 22
_WEAKREFSXP = 23
_RAWSXP = 24
_S4SXP = 25

_ALTREP_SXP = 238
_ATTRLISTSXP = 239
_ATTRLANGSXP = 240
_BASEENV_SXP = 241
_EMPTYENV_SXP = 242
_BCREPREF = 243
_BCREPDEF = 244
_GENERICREFSXP = 245
_CLASSREFSXP = 246
_PERSISTSXP = 247
_PACKAGESXP = 248
_NAMESPACESXP = 249
_BASENAMESPACE_SXP = 250
_MISSINGARG_SXP = 251
_UNBOUNDVALUE_SXP = 252
_GLOBALENV_SXP = 253
_NILVALUE_SXP = 254
_REFSXP = 255

_INT_NA = -2147483648


def _decompress(data: bytes) -> bytes:
    if data[:2] == b"\x1f\x8b":
        return gzip.decompress(data)
    if data[:3] == b"BZh":
        return bz2.decompress(data)
    if data[:6] == b"\xfd7zXZ\x00":
        return lzma.decompress(data)
    return data


@dataclass
class _RObject:
    value: Any
    attrs: dict[str, Any]


class _XDRReader:
    def __init__(self, buf: bytes) -> None:
        self._buf = buf
        self._pos = 0
        self._refs: list[Any] = []
        self._version = 2
        self._encoding = "utf-8"

    def _read(self, n: int) -> bytes:
        end = self._pos + n
        if end > len(self._buf):
            raise EOFError("Unexpected end of R serialized stream.")
        chunk = self._buf[self._pos : end]
        self._pos = end
        return chunk

    def _i32(self) -> int:
        return struct.unpack(">i", self._read(4))[0]

    def _u32(self) -> int:
        return struct.unpack(">I", self._read(4))[0]

    def _read_len(self) -> int:
        n = self._i32()
        if n == -1:
            hi = self._u32()
            lo = self._u32()
            return (hi << 32) | lo
        return n

    def read_header(self, expect_rdata_magic: bool = False) -> bool:
        if expect_rdata_magic:
            magic = self._buf[self._pos : self._pos + 5]
            if magic in (b"RDX2\n", b"RDX3\n"):
                self._pos += 5
            elif magic[:4] in (b"RDA2", b"RDA3", b"RDB2", b"RDB3"):
                raise ValueError(f"Unsupported RData format magic: {magic!r}")
            else:
                return False

        fmt = self._read(2)
        if fmt != b"X\n":
            raise ValueError(f"Unsupported R serialization format: {fmt!r} (only XDR supported)")
        self._version = self._i32()
        _writer_ver = self._i32()
        _min_reader_ver = self._i32()
        if self._version >= 3:
            enc_len = self._i32()
            self._encoding = self._read(enc_len).decode("ascii", errors="replace") or "utf-8"
        return True

    def _add_ref(self, val: Any) -> int:
        self._refs.append(val)
        return len(self._refs) - 1

    def _pairlist_to_dict(self, pl: Any) -> dict[str, Any]:
        out: dict[str, Any] = {}
        cur = pl
        idx = 0
        while isinstance(cur, list) and len(cur) == 3:
            tag, car, cdr = cur
            key = tag if isinstance(tag, str) else f"attr_{idx}"
            out[key] = car
            cur = cdr
            idx += 1
        return out

    def _unwrap(self, obj: Any) -> Any:
        return obj.value if isinstance(obj, _RObject) else obj

    def _resolve_altrep(self, info: Any, state: Any) -> Any:
        cls_name = None
        if isinstance(info, list) and len(info) == 3:
            cls_name = self._unwrap(info[1])
        if cls_name == "compact_intseq":
            s = self._unwrap(state)
            if isinstance(s, np.ndarray) and len(s) >= 3:
                n = int(s[0])
                start = int(s[1])
                step = int(s[2])
                return np.arange(start, start + n * step, step, dtype=np.int64)
        if cls_name == "deferred_string":
            s = self._unwrap(state)
            if isinstance(s, list) and len(s) >= 1:
                arr = self._unwrap(s[0])
                if isinstance(arr, np.ndarray):
                    return [None if v == _INT_NA else str(v) for v in arr]
        if isinstance(cls_name, str) and cls_name.startswith("wrap_"):
            s = self._unwrap(state)
            if isinstance(s, list) and len(s) >= 1:
                return self._unwrap(s[0])
        return self._unwrap(state)

    def read_item(self) -> Any:
        flags = self._u32()
        sexp = flags & 0xFF
        has_attr = bool((flags >> 9) & 1)
        has_tag = bool((flags >> 10) & 1)
        levels = (flags >> 12) & 0xFFFF

        if sexp in (_NILVALUE_SXP, _NILSXP, _MISSINGARG_SXP, _UNBOUNDVALUE_SXP):
            return None
        if sexp in (_GLOBALENV_SXP, _BASEENV_SXP, _EMPTYENV_SXP, _BASENAMESPACE_SXP):
            return None
        if sexp == _REFSXP:
            idx = flags >> 8
            if idx == 0:
                idx = self._i32()
            return self._refs[idx - 1]
        if sexp == _SYMSXP:
            ref_idx = self._add_ref(None)
            pname = self.read_item()
            self._refs[ref_idx] = pname
            return pname
        if sexp == _CHARSXP:
            length = self._i32()
            if length == -1:
                return None
            raw = self._read(length)
            if levels & 0x04:
                return raw.decode("latin-1", errors="replace")
            return raw.decode("utf-8", errors="replace")
        if sexp in (_LISTSXP, _LANGSXP, _DOTSXP, _ATTRLISTSXP, _ATTRLANGSXP):
            _attr = self.read_item() if has_attr else None
            tag = self.read_item() if has_tag else None
            car = self.read_item()
            cdr = self.read_item()
            return [tag, car, cdr]
        if sexp == _ENVSXP:
            ref_idx = self._add_ref({})
            _locked = self._i32()
            _enclos = self.read_item()
            frame = self.read_item()
            hashtab = self.read_item()
            _attr = self.read_item()
            env_dict: dict[str, Any] = {}
            if isinstance(frame, list):
                for k, v in self._pairlist_to_dict(frame).items():
                    env_dict[k] = v
            if isinstance(hashtab, list):
                for bucket in hashtab:
                    if isinstance(bucket, list):
                        for k, v in self._pairlist_to_dict(bucket).items():
                            env_dict[k] = v
            self._refs[ref_idx] = env_dict
            return env_dict
        if sexp == _ALTREP_SXP:
            info = self.read_item()
            state = self.read_item()
            attr_pl = self.read_item()
            val = self._resolve_altrep(info, state)
            if attr_pl is not None:
                return _RObject(val, self._pairlist_to_dict(attr_pl))
            return val
        if sexp in (_LGLSXP, _INTSXP):
            n = self._read_len()
            raw = self._read(4 * n)
            arr = np.frombuffer(raw, dtype=">i4").astype(np.int64)
            if sexp == _LGLSXP:
                val: Any = np.where(arr == _INT_NA, None, arr != 0)
            else:
                val = arr
            attrs = self._pairlist_to_dict(self.read_item()) if has_attr else {}
            return _RObject(val, attrs) if attrs else val
        if sexp == _REALSXP:
            n = self._read_len()
            raw = self._read(8 * n)
            val = np.frombuffer(raw, dtype=">f8").astype(np.float64)
            attrs = self._pairlist_to_dict(self.read_item()) if has_attr else {}
            return _RObject(val, attrs) if attrs else val
        if sexp == _STRSXP:
            n = self._read_len()
            val = [self.read_item() for _ in range(n)]
            attrs = self._pairlist_to_dict(self.read_item()) if has_attr else {}
            return _RObject(val, attrs) if attrs else val
        if sexp in (_VECSXP, _EXPRSXP):
            n = self._read_len()
            val = [self.read_item() for _ in range(n)]
            attrs = self._pairlist_to_dict(self.read_item()) if has_attr else {}
            return _RObject(val, attrs) if attrs else val
        if sexp == _RAWSXP:
            n = self._read_len()
            val = self._read(n)
            attrs = self._pairlist_to_dict(self.read_item()) if has_attr else {}
            return _RObject(val, attrs) if attrs else val
        if sexp in (_EXTPTRSXP, _WEAKREFSXP, _S4SXP, _CLOSXP, _PROMSXP, _SPECIALSXP, _BUILTINSXP):
            ref_idx = self._add_ref(None)
            if sexp == _S4SXP:
                attrs = self._pairlist_to_dict(self.read_item()) if has_attr else {}
                return _RObject(None, attrs)
            if sexp in (_SPECIALSXP, _BUILTINSXP):
                n = self._i32()
                return self._read(n).decode("ascii", errors="replace")
            if sexp == _EXTPTRSXP:
                prot = self.read_item()
                tag = self.read_item()
                attrs = self._pairlist_to_dict(self.read_item()) if has_attr else {}
                res = _RObject((prot, tag), attrs)
                self._refs[ref_idx] = res
                return res
            if sexp in (_CLOSXP, _PROMSXP):
                _attr = self.read_item() if has_attr else None
                _tag = self.read_item() if has_tag else None
                car = self.read_item()
                cdr = self.read_item()
                res = (car, cdr)
                self._refs[ref_idx] = res
                return res
        raise ValueError(f"Unsupported R SEXPTYPE: {sexp}")


def _to_python(obj: Any) -> Any:
    if not isinstance(obj, _RObject):
        if isinstance(obj, list) and len(obj) == 3 and not isinstance(obj[0], _RObject):
            return obj
        return obj

    attrs = obj.attrs
    val = obj.value
    cls = attrs.get("class")
    if isinstance(cls, _RObject):
        cls = cls.value
    cls_list = list(cls) if isinstance(cls, (list, tuple, np.ndarray)) else ([cls] if cls else [])

    # data.frame / tibble
    if "data.frame" in cls_list and isinstance(val, list):
        names = attrs.get("names")
        if isinstance(names, _RObject):
            names = names.value
        col_names = list(names) if names is not None else [f"V{i+1}" for i in range(len(val))]
        data = {}
        for cname, cval in zip(col_names, val):
            data[cname] = _column_to_series(cval)
        return pd.DataFrame(data)

    # POSIXct
    if "POSIXct" in cls_list:
        tzone = attrs.get("tzone")
        if isinstance(tzone, _RObject):
            tzone = tzone.value
        tz = tzone[0] if isinstance(tzone, (list, tuple)) and tzone else (tzone or "UTC")
        if not tz:
            tz = "UTC"
        arr = np.asarray(val)
        if np.issubdtype(arr.dtype, np.integer):
            arr = np.where(arr == _INT_NA, np.nan, arr.astype(np.float64))
        else:
            arr = arr.astype(np.float64)
        return pd.to_datetime(arr, unit="s", utc=True).tz_convert(tz)

    # Date
    if "Date" in cls_list:
        arr = np.asarray(val)
        if np.issubdtype(arr.dtype, np.integer):
            arr = np.where(arr == _INT_NA, np.nan, arr.astype(np.float64))
        else:
            arr = arr.astype(np.float64)
        return pd.to_datetime(arr, unit="D")

    # factor
    if "factor" in cls_list:
        levels = attrs.get("levels")
        if isinstance(levels, _RObject):
            levels = levels.value
        arr = np.asarray(val, dtype=np.int64)
        codes = np.where(arr == _INT_NA, -1, arr - 1)
        ordered = "ordered" in cls_list
        return pd.Categorical.from_codes(codes, categories=list(levels or []), ordered=ordered)

    return _to_python(val)


def _column_to_series(cval: Any) -> Any:
    if isinstance(cval, _RObject):
        py = _to_python(cval)
        return py
    if isinstance(cval, np.ndarray) and cval.dtype == np.int64:
        if np.any(cval == _INT_NA):
            return pd.array(np.where(cval == _INT_NA, pd.NA, cval), dtype="Int64")
        return cval
    if isinstance(cval, np.ndarray) and cval.dtype == object:
        return pd.array(cval, dtype="boolean")
    if isinstance(cval, list):
        return pd.Series(cval, dtype="object")
    return cval


def read_rds_bytes(raw: bytes) -> Any:
    """Parse an R ``.rds`` payload into Python / pandas objects."""
    buf = _decompress(raw)
    reader = _XDRReader(buf)
    reader.read_header(expect_rdata_magic=False)
    return _to_python(reader.read_item())


def read_rdata_bytes(raw: bytes) -> dict[str, Any]:
    """Parse an R ``.RData`` payload into a ``{name: value}`` dictionary."""
    buf = _decompress(raw)
    reader = _XDRReader(buf)
    if not reader.read_header(expect_rdata_magic=True):
        raise ValueError("Not a valid RData XDR stream.")
    top = reader.read_item()
    out: dict[str, Any] = {}
    cur = top
    while isinstance(cur, list) and len(cur) == 3:
        tag, car, cdr = cur
        if isinstance(tag, str):
            out[tag] = _to_python(car)
        cur = cdr
    return out


def parse_r_bytes(raw: bytes, url_or_path: str) -> Any:
    """Read ``.rds``, ``.RData``, ``.parquet``, or ``.csv``/``.csv.gz`` bytes."""
    lower = url_or_path.lower()
    if lower.endswith(".rds"):
        return read_rds_bytes(raw)
    if lower.endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(raw))
    if lower.endswith(".csv.gz") or lower.endswith(".gz") or lower.endswith(".csv"):
        buf = _decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
        return pd.read_csv(io.BytesIO(buf))
    # Default: RData
    return read_rdata_bytes(raw)
