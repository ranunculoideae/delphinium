// 4e9b58cc637d9272, CS_WriteRTClassificationResults_71bbdf9d_Wrapped.
// Table 0 entry 60 is a float4 view carrying packed tile IDs. Table 1
// entries 0..3 give the viewport, class bases, group bases and options.
// A tile can contribute to one primary list and one quality list.
// The console scans 16 waves of 64. Scanning 32 waves of 32 gives the
// same stable order because each rank counts all preceding tiles.
//
// As on the raster path, the viewport and row stride must agree so
// thread zero is live in every nonempty group. The input at 2*count
// must be disjoint from both sets of output lists.
#include "view_heap_layout.hlsli"

#ifndef HOST_WAVE
#define HOST_WAVE 64
#endif
static const uint WAVE_COUNT = 1024 / HOST_WAVE;

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };   // ud[1].x table 0 (dword 4), .y table 1 (dword 5), .z Other(260)

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint MAX_BYTE = 2147483584u;
static const uint MAX_ELEMENT = 134217727u;

groupshared uint nextWave;
groupshared uint offsets[WAVE_COUNT * 25];

// The heap slot of the list entry for byte b of a table (its user-data dword's value).
uint list_word(uint table, uint b) { return table_lists.Load(((table + b) >> 5u) << 2u); }
// The bytes the raw view at slot e begins before the title's view.
uint view_shift(uint e) { return view_shifts.Load(min(e, 2097151u) << 2u); }

// n / d and n % d as the console divides (0x50-0xc4): the reciprocal of d scaled (0x50-0x64), one step
// (0x6c-0x74), the quotient (0x78) and two corrections (0x98-0xc4).
void divide(uint n, uint d, out uint q, out uint r)
{
    precise float rd = 1.0f / float(d);
    precise float rds = 4294966784.0f * rd;
    uint e = uint(rds);
    q = uint((uint64_t(n) * uint64_t(e + uint((uint64_t(e) * uint64_t((0u - d) * e)) >> 32ull))) >> 32ull);
    r = n - q * d;
    if (d <= r) { r -= d; q += 1u; }
    if (d <= r) { r -= d; q += 1u; }
}

[numthreads(1024, 1, 1)]
[WaveSize(HOST_WAVE)]
void main(uint3 group_id : SV_GroupID, uint flat : SV_GroupIndex)
{
    uint4 u = ud[1u];
    uint table0 = u.x;
    uint table1 = u.y;
    uint group = group_id.x + u.z;              // s6

    // Assign each wave a consecutive tile range without assuming a
    // mapping from SV_GroupIndex to wave lanes. One atomic per wave.
    if (flat == 0) nextWave = 0;
    GroupMemoryBarrierWithGroupSync();
    uint wave = 0;
    if (WaveIsFirstLane()) InterlockedAdd(nextWave, 1, wave);
    wave = WaveReadLaneFirst(wave);
    uint t = wave * HOST_WAVE + WaveGetLaneIndex();
    uint gid = (group << 10u) + t;              // 0x24

    // 0x2c-0x44: table 1 +0x60, constants: s8 = .x, s9 = .y (the count), s10 = .z (tiles in a row).
    uint ce = list_word(table1, 96u);
    bool ce_heap = (ce >> 31u) != 0u;
    ByteAddressBuffer cv = ResourceDescriptorHeap[min(ce_heap ? HEAP_VIEW_SLOT : ce, NULL_SLOT)];
    uint4 k = cv.Load4(min(ce_heap ? (ce << 4u) : 0u, MAX_BYTE));
    uint count = k.y;
    uint width = k.z;
    // 0x38: table 0 +0x780, the typed buffer read at 0x124 and written at 0x10f4.
    RWBuffer<float4> words = ResourceDescriptorHeap[min(list_word(table0, 1920u), NULL_SLOT)];

    uint x, y;
    divide(gid, width, y, x);                   // v1 = x, v2 = y

    // 0x80, 0xa4, 0xdc-0xf8: table 1 +0x0, the floats at bytes 68 and 72.
    uint se = list_word(table1, 0u);
    uint ss = view_shift(se);
    ByteAddressBuffer sv = ResourceDescriptorHeap[min(se, NULL_SLOT)];
    float edge_x = asfloat(sv.Load(68u + ss));
    float edge_y = asfloat(sv.Load(72u + ss));
    bool in_x = edge_x > float(x << 4u);
    bool in_y = edge_y > float(y << 4u);

    // 0xfc-0x130: a thread inside both and below the count reads its word, element 2 * count + gid of table 0
    // +0x780's typed buffer; it alone is live after 0x130 (the others are never in EXEC again).
    bool live = false;
    uint word = 0u;
    if (in_x && in_y && gid < count)
    {
        word = asuint(words[min((count << 1u) + gid, MAX_ELEMENT)].x);
        live = true;
    }

    // Native offsets 0x138..0x270. Bits 10 and 11 choose the
    // primary class within each family. Bit 15 changes the family
    // only when bit 1 is clear.
    uint primary = 25, quality = 25;
    if (live && (word & 1) != 0)
    {
        uint b10 = (word >> 10) & 1;
        uint b11 = (word >> 11) & 1;
        if (word & 2)
            primary = 4 * b10 + 9 * b11;
        else if (word & 0x8000)
            primary = 7 + b10 + 9 * b11;
        else
            primary = 1 + 5 * b10 + 9 * b11;

        uint level = (k.x >> 22) & 3;
        if ((k.x & (1 << 18)) && (word & 64))
            level = max(1u, level) - 1;
        if (k.x & 128)
            level = min(2u, level + countbits(word & 48));
        quality = 22 + level;
    }

    // Only retain ranks for the two lists the lane will write.
    uint rank0 = 0, rank1 = 0;
    [unroll]
    for (uint c = 0; c < 25; ++c)
    {
        bool member = c == primary || c == quality;
        uint rank = WavePrefixCountBits(member);
        uint countInWave = WaveActiveCountBits(member);
        if (c == primary) rank0 = rank;
        if (c == quality) rank1 = rank;
        if (WaveIsFirstLane()) offsets[wave * 25 + c] = countInWave;
    }
    GroupMemoryBarrierWithGroupSync();

    // Scan the 25 classes in parallel. Fold the group and class bases
    // into the scan so the scatter only needs one shared load per list.
    if (t < 25)
    {
        uint fe = list_word(table1, 32);
        uint be = list_word(table1, 64);
        RWByteAddressBuffer fv = ResourceDescriptorHeap[min(fe, NULL_SLOT)];
        RWByteAddressBuffer bv = ResourceDescriptorHeap[min(be, NULL_SLOT)];
        uint off = group * 100 + t * 4;
        uint bs = view_shift(be);
        uint base = fv.Load(t * 8 + view_shift(fe))
            + bv.Load(min(off + bs < bs ? off : off + bs, MAX_BYTE));
        [unroll]
        for (uint w = 0; w < WAVE_COUNT; ++w)
        {
            uint at = w * 25 + t;
            uint n = offsets[at];
            offsets[at] = base;
            base += n;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint value = (y << 8) | x | (word << 16);
    if (primary < 25)
        words[min(offsets[wave * 25 + primary] + rank0, MAX_ELEMENT)] = asfloat(value).xxxx;
    if (quality < 25)
        words[min(offsets[wave * 25 + quality] + rank1, MAX_ELEMENT)] = asfloat(value).xxxx;
}
