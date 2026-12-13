// WindNew:CS_ProjectionIteration a25ed0e3d4d521ba, compute, 64 threads (a 4 x 4 x 4 block of cells).
//
// One Jacobi step of the wind's pressure solve. A group stages its block's pressure (x of the source
// volume) with a one-cell halo, 6 x 6 x 6, in LDS, offset by one cell from the group's corner. A cell whose
// pressure is a number gets (sum of its six neighbours - (k * k) * divergence) / 6, a neighbour that is NaN
// counted as the cell itself, and writes it to x, z and w of the target with the target's y kept.
//
// Interface (the translation's): user data b0 space0, 12 dwords: the host slots of the table's entries in
// dwords 8-10 and the constant view's byte in the heap view in 11 (`user data:`); t253 space1. Table: +0
// constant view (raw, shifted; k at byte 0xa8), +0x20 target, +0x40 source.
// user data: 8:1/Other(267)/16 9:1/Other(267)/8 10:1/Other(267)/0 11:1/Other(268)/0
// The console's group is one wave of 64, which needs no barrier for LDS; here a barrier, for hosts of 32 lanes.
// The console's v_mul_legacy_f32 by 1/6 is a plain product, as in the translation (it differs only in
// the sign of a zero result).

cbuffer UserData : register(b0, space0) { uint4 ud[3]; };
ByteAddressBuffer shifts : register(t253, space1);


groupshared float tile[6 * 6 * 6];
uint cell(uint i, uint j, uint k) { return k + 6 * j + 36 * i; }

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex)
{
    RWTexture3D<float4> source = ResourceDescriptorHeap[ud[2].x]; // table byte 0x40
    uint x = t & 3, y = (t >> 2) & 3, z = t >> 4;
    uint3 corner = group * 4 + 1;
    uint3 p = corner + uint3(x, y, z);

    float2 c = source[p].xy;
    tile[cell(x + 1, y + 1, z + 1)] = c.x;
    // Threads of rows y 0 and 1 load the halo's y faces, of rows 2 and 3 its x faces; z 0 and 1 its z faces.
    int hx = y < 2 ? x : y < 3 ? -1 : 4;
    int hy = y < 2 ? (y == 0 ? -1 : 4) : x;
    tile[cell(hx + 1, hy + 1, z + 1)] = source[int3(corner) + int3(hx, hy, z)].x;
    if (z < 2)
    {
        int hz = z == 0 ? -1 : 4;
        tile[cell(x + 1, y + 1, hz + 1)] = source[int3(corner) + int3(x, y, hz)].x;
    }
    GroupMemoryBarrierWithGroupSync();

    if (!isnan(c.x))
    {
        RWTexture3D<float4> target = ResourceDescriptorHeap[ud[2].y]; // 0x20
        ByteAddressBuffer constants = ResourceDescriptorHeap[ud[2].z]; // 0, raw
        float k = asfloat(constants.Load(ud[2].w + shifts.Load(ud[2].z << 2) + 0xa8));
        float kept = target[p].y;

        // The six neighbours at fixed distances from the cell's own place (paired LDS loads).
        uint at = cell(x + 1, y + 1, z + 1);
        float n[6] = { tile[at + 36], tile[at - 36], tile[at + 6], tile[at - 6], tile[at + 1], tile[at - 1] };
        [unroll] for (uint i = 0; i < 6; i++)
            n[i] = isnan(n[i]) ? c.x : n[i];
        // precise (Update 4): in the console's order, each sum rounded; mad() at the console's one FMA site.
        precise float sum = n[0] + n[1] + n[2] + n[3] + n[4] + n[5];
        precise float kk = k * k;
        precise float r = mad(-kk, c.y, sum) * asfloat(0x3e2aaaabu);
        target[p] = float4(r, kept, r, r);
    }
}
