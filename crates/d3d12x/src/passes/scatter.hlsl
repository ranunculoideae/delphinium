// The fed heap's uploads from one upload buffer (`crate::heapfeed::record_scatter`). A group is
// 1 KiB of the upload buffer (t0) from `base`, a lane one dword of it, put in the heap's card
// buffer (u0) where the pieces holding its bytes say: the work is the bytes, however many pieces
// there are. Piece i's 12 bytes at i * 12 of t1: upload offset, heap offset, bytes; the pieces
// are in upload order and no two write one heap byte. Group g's pieces start at the dword g of
// t2, the first piece ending past the start of its KiB; dword `groups` there is `count`.
ByteAddressBuffer source : register(t0);
ByteAddressBuffer pieces : register(t1);
ByteAddressBuffer windows : register(t2);
RWByteAddressBuffer heap : register(u0);
cbuffer Shape : register(b0) {
    uint base;  // upload offset of group 0, on 4
    uint end;   // upload offset past the last piece
    uint count; // pieces
};

// Bytes `o` to `o + n` of the heap's dword at `d`, from `value`; the rest kept.
void put(uint d, uint o, uint n, uint value) {
    uint mask = (0xFFFFFFFFu >> (32 - 8 * n)) << (8 * o);
    if (mask == 0xFFFFFFFFu) {
        heap.Store(d, value);
    } else {
        heap.InterlockedAnd(d, ~mask);
        heap.InterlockedOr(d, value & mask);
    }
}

[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint g = group.x;
    uint s = base + g * 1024 + lane * 4;
    if (s >= end) {
        return;
    }
    // The first piece ending past `s`: one of the group's, at worst the next group's first.
    uint lo = windows.Load(g * 4), hi = windows.Load(g * 4 + 4);
    while (lo < hi) {
        uint mid = (lo + hi) / 2;
        uint3 p = pieces.Load3(mid * 12);
        if (p.x + p.z <= s) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    uint w = source.Load(s);
    for (uint i = lo; i < count; i++) {
        uint3 p = pieces.Load3(i * 12);
        if (p.x >= s + 4) {
            break;
        }
        uint a = max(p.x, s);
        uint n = min(p.x + p.z, s + 4) - a;
        uint at = p.y + a - p.x;
        uint o = at & 3;
        uint low = min(n, 4 - o);
        uint v = w >> (8 * (a - s));
        put(at - o, o, low, v << (8 * o));
        if (n > low) {
            put(at - o + 4, 0, n - low, v >> (8 * low));
        }
    }
}
