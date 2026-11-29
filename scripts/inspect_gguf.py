#!/usr/bin/env python3
"""Inspect GGUF metadata, tokenizer settings, and tensor layout."""
import struct
import sys
from collections import Counter

TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 39: "MXFP4",
}

SCALAR_FMTS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def read_val(f, vtype):
    if vtype == 8:
        return read_str(f)
    if vtype == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if cnt <= 128:
            return [read_val(f, et) for _ in range(cnt)]
        # Skip large arrays quickly (tokens/merges/scores)
        if et == 8:
            sample = []
            for i in range(cnt):
                n = struct.unpack("<Q", f.read(8))[0]
                if i < 10 or i >= cnt - 10:
                    sample.append(f.read(n).decode("utf-8", errors="replace"))
                else:
                    f.seek(n, 1)
            return f"<StrArray len={cnt} head={sample[:5]} tail={sample[-5:]}>"
        else:
            sz = struct.calcsize(SCALAR_FMTS[et])
            f.seek(sz * cnt, 1)
            return f"<Array type={et} len={cnt}>"
    fmt = SCALAR_FMTS[vtype]
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def main():
    path = sys.argv[1]
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"bad magic {magic}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        print(f"GGUF v{ver}: {n_tensors} tensors, {n_kv} KV pairs")
        for _ in range(n_kv):
            k = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            v = read_val(f, vt)
            if k == "tokenizer.chat_template":
                print(f"  {k} = {v!r}")
            else:
                print(f"  {k} = {v}")
        type_counts = Counter()
        sample_tensors = []
        blk0 = []
        blk6 = []
        blk20 = []
        non_blk = []
        for _ in range(n_tensors):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            tn = TYPE_NAMES.get(tt, str(tt))
            type_counts[tn] += 1
            entry = f"{name}: dims={list(dims)} type={tn}"
            if not name.startswith("blk."):
                non_blk.append(entry)
            elif name.startswith("blk.0."):
                blk0.append(entry)
            elif name.startswith("blk.6."):
                blk6.append(entry)
            elif name.startswith("blk.20."):
                blk20.append(entry)
        print("\nTensor type histogram:", dict(type_counts))
        print("\nNon-block tensors:")
        for e in non_blk:
            print(" ", e)
        print("\nblk.0 tensors:")
        for e in blk0:
            print(" ", e)
        print("\nblk.6 tensors:")
        for e in blk6:
            print(" ", e)
        print("\nblk.20 tensors:")
        for e in blk20:
            print(" ", e)


if __name__ == "__main__":
    main()
