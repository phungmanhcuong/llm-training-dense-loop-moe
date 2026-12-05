import math


def contiguous_Lstar(acc, min_L=2, *, levels):
    # 🔴 An optional ladder silently treated missing evaluations as nonexistent rungs.
    #    Require the planned ladder, not sorted(acc), at every call site.
    ladder = [int(value) for value in levels]
    if not ladder or ladder != sorted(set(ladder)):
        raise ValueError("levels must be a nonempty, strictly increasing ladder")
    got = {}
    for key, value in acc.items():
        level = int(key)
        if level in got:
            raise ValueError(f"duplicate accuracy key after normalization: {key!r}")
        value = float(value)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"invalid accuracy at L={level}: {value}")
        got[level] = value
    best = 0
    for level in ladder:
        if level < min_L:
            continue
        if level not in got or got[level] < 0.95:
            break
        best = level
    # 🟢 This is a prefix over evaluated ladder positions, not consecutive integers.
    #    Passing 6 and 8 does not require a nonexistent L=7 evaluation.
    return best


def final_Lstar(hist):
    # 🟢 Control events are not evaluations and must not hide the last measured endpoint.
    #    This helper does not certify that the last evaluation is at the planned endpoint;
    #    the trainer records completion separately.
    for row in reversed(hist):
        if "L_star" in row:
            return row["L_star"]
    return None


def pack_bits(bits):
    # 🟢 Bit zero is the most significant bit of the first hex nibble. Right-padding
    #    belongs only to storage, not to the item count or the McNemar denominator.
    bits = [bool(value) for value in bits]
    return "".join(
        format(sum(int(value) << (3 - offset)
                   for offset, value in enumerate(bits[start:start + 4])), "x")
        for start in range(0, len(bits), 4)
    )


def unpack_bits(packed, count):
    if count < 0 or len(packed) != (count + 3) // 4:
        raise ValueError("bitmask length does not match item count")
    values = [bool(int(char, 16) & (1 << shift))
              for char in packed for shift in (3, 2, 1, 0)]
    if any(values[count:]):
        raise ValueError("nonzero padding bits")
    return values[:count]
