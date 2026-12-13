// 5c6224a6bc3a4066, compute (alphaResolve:CS_AlphaTransmissionDepthTileGenerationMip1), written by hand.
//
// One group per 16 x 16 tile, one thread per pixel in Morton order (x the even bits of the thread's index,
// y the odd bits), so that each wave of 64 holds one 8 x 8 quarter of the tile. Each wave takes the
// largest x of the source image over its quarter; the group's largest, as max(max(q0, q1), max(q2, q3))
// over the quarters, goes to the tile's texel of the destination image (all four channels).
//
// Bindings (README "Bindings"), as the translation's interface: user data dwords 8 and 9 the host slots of
// table 1's source (byte 0) and destination (byte 32).
// user data: 8:1/Other(267)/0 9:1/Other(267)/8
// Where it departs from the console code, and why the result is the same: the console's last step is a
// quad reduction over lanes 0 to 3 of the first wave, each holding one quarter's maximum; thread 0 makes
// the same two-level maximum alone, in the same operand order. On a host of 64 lanes, lanes and waves are as
// the console's (flat index = 64 x wave + lane); on others the waves' maxima are taken in turn. A maximum's
// operand order decides only the sign of a zero (a NaN loses to a number either way).

cbuffer UserData : register(b0, space0) { uint4 ud[3]; }

groupshared float part[64];   // per wave (4 lanes at the least)

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint flat : SV_GroupIndex)
{
    uint2 t = ud[2].xy;   // table 1: bytes 0 and 32
    // x in the low half and y in the high half, each compacted from every other bit.
    uint v = (flat & 0x55) | ((flat << 15) & 0x550000);
    v = (v | (v >> 1)) & 0x330033;
    v = (v | (v >> 2)) & 0x0f000f;
    v += ((gid.y * 16) << 16) | (gid.x * 16);
    Texture2D<float4> src = ResourceDescriptorHeap[t.x];
    // A NaN loses, as to the console's v_max_f32, unless every texel is one (a host's wave maximum may give the NaN: on
    // vkd3d-proton it is SPIR-V's FMax, undefined for one).
    float x = src.Load(int3(v & 0xffff, v >> 16, 0)).x;
    precise float m = WaveActiveAllTrue(isnan(x)) ? x : WaveActiveMax(isnan(x) ? asfloat(0xff800000u) : x);
    uint lanes = WaveGetLaneCount();
    if (WaveIsFirstLane())
        part[flat / lanes] = m;
    GroupMemoryBarrierWithGroupSync();
    if (flat == 0) {
        precise float g = max(max(part[0], part[1]), max(part[2], part[3]));
        if (lanes != 64) {
            g = part[0];
            for (uint i = 1; i < 256 / lanes; i++)
                g = max(g, part[i]);
        }
        RWTexture2D<float4> dst = ResourceDescriptorHeap[t.y];
        dst[gid.xy] = g.xxxx;
    }
}
