"""MIT. Stream December Zarr v3 volumes from S3.

Only adjacent requested pieces share an HTTP response. Absent index entries
supply zero fill. The complete input volume is never held in RAM.
"""
from collections import OrderedDict
import re
import _runner  # load the companion runner before importing sources
from sources import sparse_object
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import requests

CHUNK, PIECE, FILE = 128, 64, 1024
PREFIX, HOST = "s3://vesuvius-challenge-open-data/", "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
SIDE = FILE // PIECE  # pieces along a file
INDEX = SIDE**3 * 16
AIR = 2**64 - 1


def crc32c(data):
    """Checksum the shard index eight bytes at a time with CRC32C."""
    global TABLES
    if TABLES is None:
        t = np.arange(256, dtype=np.uint32)
        for _ in range(8):
            t = np.where(t & 1, (t >> 1) ^ 0x82F63B78, t >> 1)
        TABLES = [t]
        for _ in range(7):
            TABLES.append(t[TABLES[-1] & 255] ^ (TABLES[-1] >> 8))
        TABLES = [x.tolist() for x in TABLES]
    a, b, c, d, e, f, g, h = TABLES
    crc = 0xFFFFFFFF
    whole = len(data) // 8 * 8
    for low, high in np.frombuffer(data[:whole], "<u4").reshape(-1, 2).tolist():
        low ^= crc
        crc = h[low & 255] ^ g[low >> 8 & 255] ^ f[low >> 16 & 255] ^ e[low >> 24] ^ d[high & 255] ^ c[high >> 8 & 255] ^ b[high >> 16 & 255] ^ a[high >> 24]
    for byte in data[whole:]:
        crc = a[(crc ^ byte) & 255] ^ crc >> 8
    return crc ^ 0xFFFFFFFF


TABLES = None

crc32c(b"")  # Build immutable lookup tables before starting the thread pool.
MAX_READ = 2**21


def validate_range(headers, span):
    start, count = span
    m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", headers.get("Content-Range", ""))
    if not m:
        raise IOError("missing content range")
    lo, hi, n = map(int, m.groups())
    if start is None:
        start = n - count
    if lo != start or count <= 0 or hi + 1 != lo + count or hi >= n:
        raise IOError("wrong byte range")
    return n


def unpack_index(buf, total):
    if (len(buf) != INDEX + 4 or total < len(buf)
            or crc32c(buf[:INDEX]) != int.from_bytes(buf[INDEX:], "little")):
        raise IOError("invalid shard index checksum or length")
    tab = np.frombuffer(buf[:INDEX], "<u8").reshape(SIDE, SIDE, SIDE, 2)
    start, size = tab[..., 0], tab[..., 1]
    if np.any((start == AIR) != (size == AIR)):
        raise IOError("partial empty index entry")
    a, n = start[start != AIR], size[start != AIR]
    limit = total - len(buf)
    if np.any(n > MAX_READ) or np.any(n == 0) or np.any(a > limit):
        raise IOError("invalid piece size or offset")
    if np.any(a + n > limit):
        raise IOError("piece points beyond shard data")
    return tab


def batches(items):
    """Combine consecutive byte ranges, up to two MiB per response."""
    group = []
    start = stop = 0
    for pos, length, key in sorted(items):
        if group and (pos != stop or pos + length - start > MAX_READ):
            yield start, stop-start, group
            group = []
        if not group:
            start = pos
        group.append((pos-start, length, key))
        stop = pos + length
    if group:
        yield start, stop-start, group


def layout(info):
    little = {"name": "bytes", "configuration": {"endian": "little"}}
    data = {"name": "vc-delta3d", "configuration": {"predictor": "fast", "quant": 1}}
    parts = {"chunk_shape": [PIECE]*3, "codecs": [little, data],
             "index_codecs": [little, {"name": "crc32c"}], "index_location": "end"}
    expected = {
        "data_type": "uint8", "fill_value": 0, "zarr_format": 3, "node_type": "array",
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [FILE]*3}},
        "codecs": [{"name": "sharding_indexed", "configuration": parts}],
    }
    if any(info.get(k) != v for k, v in expected.items()):
        raise ValueError("unsupported public v3 layout")
    shape = tuple(info["shape"])
    if len(shape) != 3 or not all(isinstance(k, int) and 0 < k < 100000 for k in shape):
        raise ValueError("unsupported shape")
    return shape


class Packed:
    def __init__(self, row, workers=6):
        if not row or not 1 <= workers <= 16:
            raise ValueError("need a listed scan and 1 to 16 download threads")
        place = row["volume"]
        if (not place.startswith(PREFIX + row["scroll"] + "/volumes/")
                or not place.endswith(".vcd3d.zarr/0") or ".." in place):
            raise ValueError("unexpected public source")
        self.root = HOST + place[len(PREFIX):] + "/"
        self.local = threading.local()
        self.sessions = []
        self.lock = threading.Lock()
        self.indices = OrderedDict()
        self.pool = ThreadPoolExecutor(workers)
        self.requests = self.transferred = self.pieces = 0
        try:
            header, _, _ = self.fetch("zarr.json")
            self.shape = layout(json.loads(header))
            if self.shape != tuple(int(row["size_"+d]) for d in "zyx"):
                raise ValueError("unexpected public scan shape")
            self.dtype = np.dtype("u1")
            self.source = dict(kind="s3-v3", root=place, header=hashlib.sha256(header).hexdigest(),
                               sparse="s3-named-zero-v1", codec="vc-delta3d")
        except BaseException:
            self.close()
            raise

    def fetch(self, key, span=None, version=None):
        url = self.root + key
        if not hasattr(self.local, "client"):
            self.local.client = requests.Session()
            with self.lock:
                self.sessions.append(self.local.client)
        headers = {"Accept-Encoding": "identity"}
        limit = 65536
        if span is not None:
            a, limit = span
            headers["Range"] = f"bytes=-{limit}" if a is None else f"bytes={a}-{a+limit-1}"
        if version:
            headers["If-Match"] = version
        for attempt in range(5):
            try:
                with self.local.client.get(url, headers=headers, stream=True, timeout=(8, 45)) as r:
                    if r.status_code == 404 and span is not None and span[0] is None:
                        if sparse_object(r, url):
                            return None
                    r.raise_for_status()
                    expected = 200 if span is None else 206
                    if r.status_code != expected or int(r.headers["Content-Length"]) > limit:
                        raise IOError("unexpected response length or status")
                    size = validate_range(r.headers, span) if span else int(r.headers["Content-Length"])
                    tag = r.headers.get("ETag")
                    if not tag or (version is not None and tag != version):
                        raise IOError("public object changed during read")
                    data = r.content
                    if len(data) != (size if span is None else limit):
                        raise IOError("incorrect byte count")
                    if span is None and hashlib.md5(data, usedforsecurity=False).hexdigest() != tag.strip('"'):
                        raise IOError("scan metadata checksum mismatch")
                    with self.lock:
                        self.transferred += len(data)
                        self.requests += 1
                    return data, size, tag
            except (OSError, requests.RequestException):
                if attempt == 4:
                    raise
                time.sleep(1.7**attempt)

    def index(self, key):
        with self.lock:
            if key in self.indices:
                self.indices.move_to_end(key)
                return self.indices[key]
        response = self.fetch(key, (None, INDEX + 4))
        if response is None:
            item = None
        else:
            buf, length, etag = response
            item = unpack_index(buf, length), etag
        with self.lock:
            self.indices[key] = item
            if len(self.indices) > 48:
                self.indices.popitem(last=False)
        return item

    def __getitem__(self, sel):
        if not isinstance(sel, tuple) or len(sel) != 3 or not all(
                isinstance(v, slice) and v.step in (None, 1)
                and all(isinstance(n, (int, np.integer)) and not isinstance(n, bool)
                        for n in (v.start, v.stop)) for v in sel):
            raise ValueError("use three contiguous slices")
        low, high = (np.array([getattr(s, k) for s in sel], dtype=np.int64) for k in ("start", "stop"))
        if np.any(low < 0) or np.any(low >= high) or np.any(high > self.shape):
            raise ValueError("input selection outside scan")
        output = np.zeros(high - low, self.dtype)
        groups = {}
        for k in product(*(range(a, b) for a, b in zip(low//PIECE, (high+PIECE-1)//PIECE))):
            name = "c/" + "/".join(str(v//SIDE) for v in k)
            groups.setdefault(name, []).append(k)

        def runs():
            for name, info in zip(groups, self.pool.map(self.index, groups)):
                if info is None:
                    continue
                tab, tag = info
                parts = []
                for k in groups[name]:
                    pos, length = map(int, tab[tuple(v % SIDE for v in k)])
                    if pos != AIR:
                        parts.append((pos, length, k))
                for offset, count, entries in batches(parts):
                    yield name, tag, offset, count, entries

        def fill(job):
            name, tag, offset, count, entries = job
            if not hasattr(self.local, "codec"):
                try:
                    from vc_delta3d import Delta3D
                except ImportError as e:
                    raise ImportError("Install vc-delta3d==0.3.2 in Python 3.12 for the packed volumes") from e
                self.local.codec = Delta3D()
            raw, _, _ = self.fetch(name, (offset, count), tag)
            for pos, length, k in entries:
                data = self.local.codec.decode(raw[pos:pos+length])
                part = np.frombuffer(data, self.dtype)
                if part.size != PIECE**3:
                    raise IOError("invalid decoded piece size")
                origin = np.asarray(k) * PIECE
                first = np.maximum(low, origin)
                last = np.minimum(high, origin + PIECE)

                def box(zero):
                    return tuple(slice(int(a), int(b)) for a, b in zip(first-zero, last-zero))

                output[box(low)] = part.reshape((PIECE,)*3)[box(origin)]
            with self.lock:
                self.pieces += len(entries)

        # Resolve the index futures before submitting payloads to the same pool.
        jobs = list(runs())
        for _ in self.pool.map(fill, jobs):
            pass
        return output

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        for session in self.sessions:
            session.close()
