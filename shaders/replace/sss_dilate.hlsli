#include "view_heap_layout.hlsli"
cbuffer UserData : register(b0) { uint4 ud[5]; }
ByteAddressBuffer lists : register(t252, space1);
ByteAddressBuffer shifts : register(t253, space1);

bool occupied(Buffer<float4> bits, uint index)
{
    return (asuint(bits[index >> 5].x) & (1u << (index & 31u))) != 0;
}

void dilate(uint2 tile, uint2 local, uint side, uint2 size, uint bitsSlot, uint imageSlot)
{
    [branch] if (any(local >= side)) return;
    uint2 p = tile * side + local;
    Buffer<float4> bits = ResourceDescriptorHeap[bitsSlot];
    [branch] if (occupied(bits, p.y * size.x + p.x)) return;
    RWTexture2D<float4> pixels = ResourceDescriptorHeap[imageSlot];
    precise float4 sum = 0;
    uint count = 0;
    // The mask stays fixed. Only missing pixels are written and only
    // occupied pixels contribute. Preserve the inclusive upper clamp
    // and the row-major order of additions, including repeated edges.
    uint3 xs = uint3(clamp(int(p.x) + int3(-1,0,1), 0, int(size.x)));
    [unroll] for (int y = -1; y <= 1; ++y) {
        uint qy = uint(clamp(int(p.y) + y, 0, int(size.y)));
        uint3 indices = qy * size.x + xs;
        uint word = asuint(bits[indices.x >> 5].x);
        uint next = asuint(bits[indices.z >> 5].x);
        uint mid = (indices.x >> 5) == (indices.y >> 5) ? word : next;
        uint3 flags = uint3(word, mid, next) & (1u << (indices & 31u));
        [unroll] for (uint x = 0; x < 3; ++x) {
            // An out-of-bounds D3D texture load returns zero. Never fetch a
            // missing neighbor that another thread may be writing.
            uint qx = flags[x] ? xs[x] : 65536u;
            sum += pixels[uint2(qx, qy)];
            count += uint(flags[x] != 0);
        }
    }
    // Correctly rounded reciprocals for all possible neighborhood sizes.
    // Approximate division systematically darkens the three- and six-tap cases.
    static const float inv[10] = {0, 1, 0.5f, 1.0f/3, 0.25f, 0.2f, 1.0f/6, 1.0f/7, 0.125f, 1.0f/9};
    precise float4 result = sum * inv[count];
    if (result.w != 0) pixels[p] = result;
}

[numthreads(SIDE * SIDE, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
    ByteAddressBuffer records = ResourceDescriptorHeap[ud[2].x];
    uint offset = ud[2].y + shifts.Load(ud[2].x * 4);
    uint2 tile = records.Load2(offset + min((group.x + ud[1].z) * 8u, 2147483584u));
    uint entry = lists.Load(((ud[1].y + 0x120) >> 5) * 4);
    bool inHeap = (entry >> 31) != 0;
    ByteAddressBuffer constants = ResourceDescriptorHeap[inHeap ? HEAP_VIEW_SLOT : min(entry, NULL_SLOT)];
    uint base = inHeap ? entry << 4 : 0;
    uint4 sizes = constants.Load4(min(base + 64, 2147483584u));
    uint2 local = uint2(lane % SIDE, lane / SIDE);
    if (any(tile * SIDE + local >= sizes.xy)) return;
    dilate(tile, local, SIDE, sizes.xy, ud[2].z, ud[2].w);
    dilate(tile, local, SIDE / 2, sizes.zw, ud[3].x, ud[3].y);
    sizes = constants.Load4(min(base + 80, 2147483584u));
    dilate(tile, local, SIDE / 4, sizes.xy, ud[3].z, ud[3].w);
    dilate(tile, local, SIDE / 8, sizes.zw, ud[4].x, ud[4].y);
}
