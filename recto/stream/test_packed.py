"""MIT. Offline packed CT and scan correspondence tests. --online reads headers only."""
from unittest.mock import patch
import argparse
import json
import numpy as np
from reconstructions import ROOT, december
from sources import catalogue, geometry, Public
from packed import Packed, crc32c, batches, validate_range, unpack_index, AIR, MAX_READ, SIDE


def rejects(function, *args):
    try:
        function(*args)
    except (OSError, ValueError):
        return
    raise AssertionError("invalid input accepted")


def index_bytes(t):
    buf = np.asarray(t, dtype="<u8").tobytes()
    return buf + crc32c(buf).to_bytes(4, "little")


def test_integrity():
    assert crc32c(b"123456789") == 0xE3069283
    assert crc32c(bytes(32)) == 0x8A9136AA
    assert validate_range({"Content-Range": "bytes 10-17/18"}, (None, 8)) == 18
    assert validate_range({"Content-Range": "bytes 0-7/18"}, (0, 8)) == 18
    for bad in ("", "bytes 9-16/18", "bytes 10-18/18", "bytes 10-17/19"):
        rejects(validate_range, {"Content-Range": bad}, (None, 8))
    parts = [(10, 5, 1), (0, 10, 2), (17, MAX_READ, 3), (17+MAX_READ, 7, 4)]
    groups = list(batches(parts))
    assert [q[1] for q in groups] == [15, MAX_READ, 7]
    arr = np.full((SIDE, SIDE, SIDE, 2), AIR, "<u8")
    far = (2, 7, 12)
    arr[far] = [18, 4]
    it = index_bytes(arr)
    total = len(it) + 22
    assert np.array_equal(unpack_index(it, total), arr)
    rejects(unpack_index, it[1:], total)
    rejects(unpack_index, it[:10] + b"q" + it[11:], total)
    for off in ([AIR, 4], [3, AIR], [3, 0], [1, MAX_READ+1], [18, 5], [20, 4]):
        arr[far] = off
        rejects(unpack_index, index_bytes(arr), total)


def test_scan_set(online=False):
    with december() as root:
        check_catalogue(root, online)


def check_catalogue(root, online):
    book, orig = catalogue(root), catalogue(ROOT)
    assert set(book) == set(orig)
    count = 0
    for name, row in book.items():
        ctrl, geo = geometry(root, name, None, None)
        assert geo["voxel_um"] * 256 <= 2500
        assert geo["original"] == row and row["original"] == orig[name]["volume"]
        assert np.isfinite(ctrl).all() and len(ctrl) > 1
        assert 0 < int(row["reserved_z_start"]) <= int(row["reserved_z_highest"]) < geo["shape"][0]
        newer = row["volume"].endswith(".vcd3d.zarr/0")
        count += int(newer)
        if not newer:
            assert row["volume"] == orig[name]["volume"]
            assert np.array_equal(ctrl, geometry(ROOT, name, None, None)[0])
        if online:
            s = (Packed if newer else Public)(row, 2)
            try:
                assert tuple(s.shape) == geo["shape"]
            finally:
                s.close()
    assert count == 10


def test_pieces():
    from vc_delta3d import Delta3D
    codec = Delta3D()
    little = {"name": "bytes", "configuration": {"endian": "little"}}
    inner = {"name": "vc-delta3d", "configuration": {"predictor": "fast", "quant": 1}}
    plan = {"index_codecs": [little, {"name": "crc32c"}], "index_location": "end",
            "chunk_shape": [64]*3, "codecs": [little, inner]}
    meta = dict(zarr_format=3, data_type="uint8", node_type="array", shape=[2048]*3, fill_value=0,
                chunk_key_encoding=dict(name="default", configuration=dict(separator="/")),
                chunk_grid=dict(name="regular", configuration=dict(chunk_shape=[1024]*3)),
                codecs=[dict(name="sharding_indexed", configuration=plan)])
    with december() as root:
        row = dict(catalogue(root)["PHerc1447"], size_x=2048, size_y=2048, size_z=2048)
    raw = np.random.default_rng(473).integers(0, 256, size=(64, 64, 192), dtype=np.uint8)
    shards = {}
    for i, indices in enumerate(((14, 15), (0,))):
        idx = np.full((SIDE, SIDE, SIDE, 2), AIR, "<u8")
        payload = b""
        for j in indices:
            x = 64*(i*16 + j - 14)
            block = np.ascontiguousarray(raw[..., x:x+64])
            enc = bytes(codec.encode(block))
            idx[0, 0, j] = [len(payload), len(enc)]
            payload += enc
        shards[f"c/0/0/{i}"] = payload + index_bytes(idx)
    called = []

    def get(self, key, span=None, version=None):
        if key == "zarr.json":
            return json.dumps(meta).encode(), 0, None
        if key not in shards:
            return None
        content = shards[key]
        pos, n = span
        if pos is None:
            return content[-n:], len(content), "version"
        assert version == "version"
        called.append((key, pos, n))
        return content[pos:pos+n], len(content), version

    with patch.object(Packed, "fetch", get):
        s = Packed(row, 1)
        try:
            x = s[5:58, 7:70, 901:1110]
            assert np.array_equal(x[:, :57, :187], raw[5:58, 7:64, 5:])
            assert not x[:, 57:].any() and not x[..., 187:].any()
            assert s.pieces == 3 and len(called) == 2
            assert not s[1024:1075, 1012:1051, 27:181].any()
            rejects(s.__getitem__, np.s_[0:1, -4:7, 12:16])
            rejects(s.__getitem__, np.s_[0:1, 4:7, 12.5:16])
            rejects(s.__getitem__, np.s_[0:1, 4:7, :16])
            rejects(s.__getitem__, np.s_[0:1, 4:7, 12:16:2])
            rejects(s.__getitem__, np.s_[0:1, 0:4096, 12:16])
        finally:
            s.close()
        plan["index_location"] = "start"
        rejects(Packed, row, 1)


def check_public_sample():
    """Two published CT windows with independently checked decoded values."""
    import hashlib

    cases = [
        (np.s_[13312:13440, 2816:3072, 3712:4096],
         "05f3aaedc3c574b32e711f9e5839ecc4969e9a8698c9d62e73c2153cc19b216d"),
        (np.s_[13280:13350, 2851:2918, 4075:4167],
         "d1f4508e2dd11720671dc2678f297ecc448d695cffcac31169daae6098d9d7ab"),
    ]
    with december() as root:
        src = Packed(catalogue(root)["PHerc1447"], 4)
    try:
        for bounds, expected in cases:
            values = src[bounds]
            assert values.shape == tuple(s.stop - s.start for s in bounds)
            assert hashlib.sha256(values).hexdigest() == expected
        print("13,014,392 verified CT values,", src.requests, "requests,", src.transferred, "bytes")
    finally:
        src.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--online", action="store_true", help="read all thirteen public scan headers")
    p.add_argument("--sample", action="store_true", help="also read about 10 MB of public PHerc. 1447 CT")
    args = p.parse_args()
    test_integrity()
    test_scan_set(args.online)
    test_pieces()
    if args.sample:
        check_public_sample()
    print("All 13 scan entries, 10 transformed axes, partial chunks and index checks passed.")
