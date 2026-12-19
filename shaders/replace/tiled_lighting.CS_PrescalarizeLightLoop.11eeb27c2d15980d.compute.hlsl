// user data: 8:1/Other(267)/16 9:1/Other(267)/32 10:1/Other(267)/0 11:1/Other(267)/8 12:1/Other(267)/24 13:0/Other(267)/192 14:0/Other(268)/192 15:0/Other(267)/1424 16:0/Other(268)/1424 17:0/Other(267)/280 18:0/Other(267)/216 19:0/Other(268)/216
// CS_PrescalarizeLightLoop. Each output slice holds a mask of 32 lights.
// Accumulate one slice at a time so no lane needs to index another register.
cbuffer UserData : register(b0) {
    uint tileSlot : packoffset(c2.x);
    uint outputSlot : packoffset(c2.y);
    uint firstSlot : packoffset(c2.z);
    uint lastSlot : packoffset(c2.w);
    uint flagSlot : packoffset(c3.x);
    uint gridSlot : packoffset(c3.y);
    uint gridBase : packoffset(c3.z);
    uint optionSlot : packoffset(c3.w);
    uint optionBase : packoffset(c4.x);
    uint maskSlot : packoffset(c4.y);
    uint lightSlot : packoffset(c4.z);
    uint lightBase : packoffset(c4.w);
};
ByteAddressBuffer shifts : register(t253, space1);

[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint2 pixel = group.xy * 8 + uint2(lane & 7, lane >> 3);
    Texture2D<float4> tiles = ResourceDescriptorHeap[tileSlot];
    uint w, h;
    tiles.GetDimensions(w, h);
    if (any(pixel >= uint2(w, h))) return;
    uint selected = asuint(tiles[pixel].x);
    RWTexture3D<float4> result = ResourceDescriptorHeap[outputSlot];
    if (!selected) {
        result[uint3(pixel, 0)] = asfloat(0xffffffffu);
        return;
    }
    Texture2D<float4> firstMap = ResourceDescriptorHeap[firstSlot];
    Texture2D<uint4> lastMap = ResourceDescriptorHeap[lastSlot];
    Texture2D<uint4> flags = ResourceDescriptorHeap[flagSlot];
    uint first = asuint(firstMap[pixel].x);
    uint last = lastMap[pixel].x;
    uint lo = min(first >> 5, 11u);
    uint hi = min(last >> 5, 11u);
    uint category = flags[pixel >> 1].x;
    ByteAddressBuffer grid = ResourceDescriptorHeap[gridSlot];
    uint2 stride = grid.Load2(gridBase + shifts.Load(gridSlot * 4) + 0x510);
    uint base = stride.y * ((pixel.x >> 2) * stride.x + (pixel.y >> 2));
    ByteAddressBuffer options = ResourceDescriptorHeap[optionSlot];
    uint filter = 0;
    if ((options.Load(optionBase + 60) & 1) && (category & 21) != 16) {
        if (category & 4) filter |= 1u << 21;
        if (!(category & 16)) filter |= 1u << 17;
        if (category & 1) filter |= 1u << 26;
    }
    Buffer<float4> masks = ResourceDescriptorHeap[maskSlot];
    ByteAddressBuffer lights = ResourceDescriptorHeap[lightSlot];
    uint records = lightBase + shifts.Load(lightSlot * 4);
    uint bins[12];
    uint anyLight = 0;
    [unroll] for (uint bin = 0; bin < 12; ++bin) {
        uint bits = 0;
        if (bin >= lo && bin <= hi) {
            for (uint t = selected; t; t &= t - 1)
                bits |= asuint(masks[(base + firstbitlow(t)) * 13 + bin + 1].x);
            // Match the signed offset clamp and the five-bit BFM width.
            uint shift = clamp(int(first - bin * 32), 0, 31);
            uint width = min(int(last - first + 1), 32 - int(shift));
            if (width != 32) bits &= ((1u << (width & 31)) - 1) << shift;
            // All selected records use the same category. The three tests
            // toggle a bit independently, so only their parity matters.
            if (filter) {
                for (uint b = bits; b; b &= b - 1) {
                    uint index = bin * 32 + firstbitlow(b);
                    uint attr = lights.Load(records + index * 512 + 24);
                    if (countbits(attr & filter) & 1) bits ^= b & -b;
                }
            }
        }
        bins[bin] = bits;
        anyLight |= bits;
    }
    result[uint3(pixel, 0)] = asfloat(anyLight ? (lo | (hi << 16)) : 0xffffffffu);
    if (anyLight) {
        [unroll] for (uint i = 0; i < 12; ++i)
            result[uint3(pixel, i + 1)] = asfloat(bins[i]);
    }
}
