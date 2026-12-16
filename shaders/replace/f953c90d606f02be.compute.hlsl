// user data: 5:1/Constants/0 6:1/Constants/1 7:1/Constants/2 8:1/Constants/3 9:0/Other(260)/0 12:0/Other(267)/0 13:0/Other(267)/16 14:0/Other(268)/16 15:0/Other(267)/8 16:0/Other(268)/8
#include "view_heap_layout.hlsli"
cbuffer UserData : register(b0) {
    uint count : packoffset(c1.y);
    uint batch : packoffset(c1.z);
    uint stride : packoffset(c2.x);
    uint groupBase : packoffset(c2.y);
    uint flagsSlot : packoffset(c3.x);
    uint recordsSlot : packoffset(c3.y);
    uint recordsBase : packoffset(c3.z);
    uint totalsSlot : packoffset(c3.w);
    uint totalsBase : packoffset(c4.x);
};
ByteAddressBuffer shifts : register(t253, space1);

// The flags are stored in R32_FLOAT, but the batch test uses their sign
// bit. The other path contributes zero and never uses the atomic result.
[numthreads(64,1,1)]
void main(uint3 thread : SV_DispatchThreadID) {
    uint i = thread.x + 64 * groupBase;
    if (i >= count) return;
    Buffer<float> flags = ResourceDescriptorHeap[flagsSlot];
    if (asint(flags[i]) >= 0) return;

    RWByteAddressBuffer records = ResourceDescriptorHeap[recordsSlot];
    uint a = recordsBase + shifts.Load(min(recordsSlot, NULL_SLOT) * 4) + min(i * stride, 0x7fffffc0u);
    // A record may begin between two aligned dwords.
    uint2 pair = records.Load2(a & ~3u);
    uint bits = (a & 3u) * 8;
    uint n = (pair.x >> bits) | ((pair.y << 1) << (31 - bits));

    // A direct update avoids cross-lane work for small batches.
    [branch] if (count >= 1024) {
        n = WaveActiveSum(n);
        if (!WaveIsFirstLane()) return;
    }

    RWByteAddressBuffer totals = ResourceDescriptorHeap[totalsSlot];
    uint b = totalsBase + shifts.Load(min(totalsSlot, NULL_SLOT) * 4);
    totals.InterlockedAdd(b + 4 * min(batch, 0x1ffffff0u), n);
}
