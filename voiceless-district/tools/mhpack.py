"""读取 MHP1 容器（ara3d-data 包中的 MakeHuman CC0 数据）。仅资产构建时使用，运行时不需要。"""

import gzip, json, struct
import numpy as np

_DT = {
    "f32": "<f4",
    "i32": "<i4",
    "u32": "<u4",
    "u16": "<u2",
    "i16": "<i2",
    "u8": "u1",
    "i8": "i1",
    "Float32Array": "<f4",
    "Int32Array": "<i4",
    "Uint32Array": "<u4",
    "Uint16Array": "<u2",
    "Int16Array": "<i2",
    "Uint8Array": "u1",
    "Int8Array": "i1",
}


def load_pack(path):
    raw = open(path, "rb").read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    assert raw[:4] == b"MHP1"
    hlen = struct.unpack("<I", raw[4:8])[0]
    head = json.loads(raw[8 : 8 + hlen].decode("utf8"))
    return head, raw, 8 + hlen
