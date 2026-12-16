// bfad8c6743ac5977, compute (hair_resolve:CS_HairTileClassify), written by hand.
//
// One group per 8 x 8 tile, one thread per pixel inside the size (x, y of the constants). A pixel whose
// 64-bit id is not 0 has a material (bits 27 to 39 of the id); its class is three bits from the material's
// record and the record of its extra index: 4 if byte 1 of dword 35 is not 0, 2 if dword 1 of the extra
// record is not 0, 1 if the low half of dword 78 is not 0. Each half tile (x 0 to 3, x 4 to 7) takes the OR
// of its pixels' (class << 1 | 1); a half with any pixel is appended to the list of its OR's class: the
// count at dword (OR >> 1) of the output is incremented, and the tile's word (group y << 19 | group x << 3,
// | 4 for the right half) goes to dword 8 + z * (OR >> 1) + the old count (z of the constants).
//
// Bindings (README "Bindings"), as the translation's interface: user data dwords 8 to 16 the host slots of the
// table entries read (`Other(267)`) and the bytes of the raw and constant ones in the heap view (`Other(268)`);
// raw views shifted by t253.
// user data: 8:1/Other(267)/16 9:1/Other(268)/16 10:1/Other(267)/0 11:0/Other(267)/168 12:0/Other(268)/168 13:0/Other(267)/144 14:0/Other(268)/144 15:1/Other(267)/8 16:1/Other(268)/8
// Where it departs from the console code, and why the result is the same:
// - The console takes the class bit 4 from (byte 1) * (1 / 255) != 0, a legacy product; the byte is a
//   finite 0 to 255 and 1 / 255 a finite nonzero constant, so it is 0 exactly when the byte is 0.
// - The half tiles' ORs are the waves' (one OR of both, packed; on a host of fewer than 64 lanes the OR
//   of the waves'), and the appends are made by the group's first lane (the console's first lane left; the appends
//   do not depend on the lane).
// - Indices read from memory are clamped as the translation clamps them, so a product does not wrap into
//   a view.
ByteAddressBuffer shifts : register(t253, space1);
cbuffer UserData : register(b0, space0) { uint4 ud[5]; }

// A raw view's first byte: its byte in the heap view (0 for a view of its own) and its view's shift.
uint raw_base(uint slot, uint at) { return at + shifts.Load(slot << 2); }

groupshared uint ors[16];   // per wave, for hosts of fewer than 64 lanes (4 at the least)

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint flat : SV_GroupIndex)
{
    // Table 1: byte 64 the constants, 0 the ids, 32 the lists (raw); table 0: bytes 672 and 576 (raw).
    ByteAddressBuffer cb = ResourceDescriptorHeap[ud[2].x];
    uint4 c = cb.Load4(ud[2].y);
    uint2 p = gid.xy * 8 + uint2(flat & 7, flat >> 3);
    uint bits = 0;
    if (p.x < c.x && p.y < c.y) {
        Texture2D<uint4> ids = ResourceDescriptorHeap[ud[2].z];
        uint2 id = ids.Load(int3(p, 0)).xy;
        if ((id.x | id.y) != 0) {
            uint m = ((id.x >> 27) | (id.y << 5)) & 0x1fff;
            ByteAddressBuffer mat = ResourceDescriptorHeap[ud[2].w];
            uint at = raw_base(ud[2].w, ud[3].x) + m * 336;
            uint extra = mat.Load(at + 88), flags = mat.Load(at + 140), mask = mat.Load(at + 312);
            ByteAddressBuffer ext = ResourceDescriptorHeap[ud[3].y];
            uint e = ext.Load(raw_base(ud[3].y, ud[3].z) + min(extra, 12201611u) * 176 + 4);
            uint k = select((flags & 0xff00) != 0, 4u, 0u) | select(e != 0, 2u, 0u) | select((mask & 0xffff) != 0, 1u, 0u);
            bits = (k << 1) | 1;
        }
    }
    // Both halves' ORs in one: the left half's in bits 0 to 3, the right half's in bits 8 to 11.
    uint lanes = WaveGetLaneCount();
    uint lr = WaveActiveBitOr(bits << ((flat & 4) << 1));
    if (lanes < 64) {
        if (WaveIsFirstLane())
            ors[flat / lanes] = lr;
        GroupMemoryBarrierWithGroupSync();
        lr = 0;
        for (uint i = 0; i < 64 / lanes; i++)
            lr |= ors[i];
    }
    uint l = lr & 0xff, r = lr >> 8;
    if (flat == 0 && (l | r) != 0) {
        RWByteAddressBuffer dst = ResourceDescriptorHeap[ud[3].w];
        // The lane's index, 0 in the one lane here, in the addresses: an address the driver's compiler takes
        // for the wave's own is not wrapped in its wave-wide atomic combining, needless for one lane.
        uint base = raw_base(ud[3].w, ud[4].x) + WaveGetLaneIndex() * 4;
        uint tag = (gid.y << 19) | (gid.x << 3);
        // Both nonempty halves can reserve adjacent records in one class.
        if (l == r) {
            uint n;
            dst.InterlockedAdd(base + (l >> 1) * 4, 2, n);
            uint i = c.z * (l >> 1) + n + 8;
            dst.Store(base + min(i, 0x1fffffffu) * 4, tag);
            dst.Store(base + min(i + 1, 0x1fffffffu) * 4, tag | 4);
            return;
        }
        if (l != 0) {
            uint n;
            dst.InterlockedAdd(base + (l >> 1) * 4, 1, n);
            dst.Store(base + min(c.z * (l >> 1) + n + 8, 0x1fffffffu) * 4, tag);
        }
        if (r != 0) {
            uint n;
            dst.InterlockedAdd(base + (r >> 1) * 4, 1, n);
            dst.Store(base + min(c.z * (r >> 1) + n + 8, 0x1fffffffu) * 4, tag | 4);
        }
    }
}
