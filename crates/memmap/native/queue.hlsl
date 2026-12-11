RWByteAddressBuffer gpu : register(u0);
RWByteAddressBuffer host : register(u1);
RWByteAddressBuffer records : register(u2);
RWByteAddressBuffer pageCount : register(u3);
cbuffer Params : register(b0) {
    uint pageMask, stride, width, seed, firstPage, uploadCount, fromHost, unused;
};

uint4 denseKey(uint at) {
    uint4 key=seed*17+at*3+uint4(0,3,6,9);
#if STRESS_WRITES
    if ((seed&0x08000000u) && (!(seed&0x10000000u) || (at&1024u))) {
        key^=key>>16; key*=0x7feb352du; key^=key>>15; key*=0x846ca68bu; key^=key>>16;
    }
#endif
#if STRESS_WRITES
    if ((seed & 0x80000000u) && (!(seed & 0x10000000u) || !(at & 1024u))) return 0;
#endif
    return key|1u;
}

// CPU publishes final dword values after its write epoch. Packets are sorted
// and unique so every destination has a single writer.
[numthreads(256,1,1)]
void uploadPackets(uint3 id : SV_DispatchThreadID) {
    if (id.x < uploadCount) {
        uint2 edit=records.Load2(65536 + id.x*8);
        gpu.Store(edit.x,edit.y);
    }
}


// One group owns a physical 4 KiB page. Each lane retains four final words
// until the group knows whether any store actually changed that page.
groupshared uint changed;

uint4 writeValues(uint page, uint word, uint4 old) {
    uint4 key = denseKey(page*16384 + word);
    if (width == 16384) return old ^ key;
    uint first = (seed*67) & 16383;
#if STRESS_WRITES
    if (seed & 0x60000000u) {
        bool cacheLines = (seed & 0x20000000u) != 0;
        uint shift = cacheLines ? 4 : 10;
        uint mask = (1u << shift)-1;
        uint i = ((word >> shift) - (first >> shift)) & (16383 >> shift);
        uint hash = (page*0x9e3779b9u) ^ (i*0x85ebca6bu) ^ seed;
        uint slot = i ? ((hash ^ (hash>>16)) & mask) : (first & mask);
        if (i < width)
            old ^= key * uint4((word & mask) + uint4(0,1,2,3) == slot);
        return old;
    }
#endif
    uint4 index = (word + uint4(0,1,2,3) - first) & 16383;
    return old ^ (key * uint4(index < width));
}

[numthreads(256,1,1)]
void writeMirror(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint page = (firstPage + (group.x / 16)*stride) & pageMask;
    uint word = (group.x & 15)*1024 + lane*4;
    uint offset = (page*16384 + word)*4;
    // A ternary emitted both loads, including a PCIe read on GPU-only writes.
    uint4 old;
    [branch] if (fromHost) old = host.Load4(offset);
    else old = gpu.Load4(offset);
    uint4 value = writeValues(page, word, old);
    if (lane == 0) changed = 0;
    GroupMemoryBarrierWithGroupSync();
    if (any(value != old)) InterlockedOr(changed,1);
    GroupMemoryBarrierWithGroupSync();
    if (changed || fromHost) gpu.Store4(offset,value);
    if (changed) {
        host.Store4(offset,value);
        if (lane == 0) pageCount.InterlockedAdd(0,1);
    }
}
