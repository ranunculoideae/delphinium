// Every group writes a configurable stripe within a distinct 64 KiB page.
// A page permutation lets the same shader produce clustered or scattered writes.
cbuffer Params : register(b0) {
    uint seed, pageMask, stride, wordsPerPage;
    uint logicalIslandPages, residentIslandPages, leafWords, unused;
};
RWBuffer<uint> data : register(u0);
RWByteAddressBuffer marks : register(u1);
StructuredBuffer<uint> before : register(t0);
RWStructuredBuffer<uint2> fingerprints : register(u2);
groupshared uint changed[64];
groupshared uint2 hashes[64];

[numthreads(64, 1, 1)]
void writer(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint page = (seed + group.x * stride) & pageMask;
    uint offset = (seed * 67u) & 16383u;
    uint island = page / residentIslandPages;
    uint local = page % residentIslandPages;
    uint logicalPage = island * logicalIslandPages + local;
    for (uint i = lane; i < wordsPerPage; i += 64) {
        uint word = (offset+i)&16383u;
#if STRESS_WRITES
        if(seed&0x20000000u) {
            uint hash=(page*0x9e3779b9u)^(i*0x85ebca6bu)^seed;
            word=((((offset>>4)+i)&1023)<<4) | (i ? (hash^(hash>>16))&15 : offset&15);
        }
        if ((seed & 0x40000000u) && i) {
            uint hash=(page*0x9e3779b9u)^(i*0x85ebca6bu)^seed;
            word = ((((offset>>10)+i)&15)<<10) | ((hash^(hash>>16))&1023);
        }
#endif
        uint at = page * 16384u + word;
        uint key=seed*17u+at*3u;
#if STRESS_WRITES
        if ((seed&0x08000000u) && (!(seed&0x10000000u) || (at&1024u))) {
            key^=key>>16; key*=0x7feb352du; key^=key>>15; key*=0x846ca68bu; key^=key>>16;
        }
#endif
        uint delta=key|1u;
#if STRESS_WRITES
        if ((seed & 0x80000000u) && (!(seed & 0x10000000u) || !(at & 1024u))) delta=0;
#endif
        data[at] ^= delta;
#if PER_STORE
        marks.InterlockedOr((page >> 5) * 4, 1u << (page & 31));
#endif
    }
#if PER_GROUP
    if (lane == 0) marks.InterlockedOr((page >> 5) * 4, 1u << (page & 31));
#endif
#if FLAT || HIER
    if (lane == 0) {
        marks.InterlockedOr((logicalPage >> 5)*4, 1u << (logicalPage & 31));
#if HIER
        uint region = logicalPage >> 5;
        marks.InterlockedOr((leafWords + (region >> 5))*4, 1u << (region & 31));
#endif
    }
#endif
#if FINE
    // Each group writes a contiguous stripe, wrapping within its 64 KiB page.
    // Cover all intersected 4 KiB blocks, including a wrap at the page end.
    if (lane == 0) {
        uint blocks = min(16u, ((offset & 1023u) + wordsPerPage + 1023u) >> 10);
#if STRESS_WRITES
        if (seed & 0x40000000u) blocks=min(16u,wordsPerPage);
        if (seed & 0x20000000u) blocks=16;
#endif
        uint bits = ((1u << blocks) - 1u) << (offset >> 10);
        bits = (bits | (bits >> 16)) & 65535u;
        marks.InterlockedOr((page >> 1)*4, bits << (16u * (page & 1u)));
    }
#endif
}

// A fingerprint control modeled on before/after page hashing. Mix each word
// with its position so swapping words within a page changes the fingerprint.
[numthreads(64, 1, 1)]
void hashPage(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint2 h = 0;
    for (uint i = lane; i < 16384; i += 64) {
        uint v = data[group.x * 16384u + i] ^ (i * 0x9e3779b9u);
        v ^= v >> 16;
        v *= 0x85ebca6bu;
        v ^= v >> 13;
        h.x += v;
        h.y ^= v * (2*i+1);
    }
    hashes[lane] = h;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0) {
        h = hashes[0];
        for (uint j = 1; j < 64; ++j) {
            h.x += hashes[j].x;
            h.y ^= hashes[j].y;
        }
#if COMPARE_HASH
        if (any(h != fingerprints[group.x]))
            marks.InterlockedOr((group.x >> 5) * 4, 1u << (group.x & 31));
#else
        fingerprints[group.x] = h;
#endif
    }
}

// Exact comparison control. Each group checks one entire page.
[numthreads(64, 1, 1)]
void diff(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint anyDifference = 0;
    uint base = group.x * 16384u;
    for (uint i = lane; i < 16384; i += 64)
        anyDifference |= data[base + i] ^ before[base + i];
    changed[lane] = anyDifference;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0) {
        uint combined = 0;
        for (uint j = 0; j < 64; ++j) combined |= changed[j];
        if (combined) marks.InterlockedOr((group.x >> 5) * 4, 1u << (group.x & 31));
    }
}
