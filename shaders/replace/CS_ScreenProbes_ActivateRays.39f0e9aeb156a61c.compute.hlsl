// 39f0e9aeb156a61c, compute (indirect_diffuse_lighting:CS_ScreenProbes_ActivateRays), by hand.
//
// Each group of 32 threads ([WaveSize(32)], [numthreads(32, 1, 1)]) processes one screen probe
// `gid = group.x + ud[1].z`:
// 1. Clears `s89` (`cb1_200[0x1f4]`) ray-history batches of 128 entries in table 1 +0x1A0, then
//    returns early if `probeDepth` is negative or NaN.
// 2. Reprojects the 2x2 previous probe cells (table 1 +0x0A0 / +0x0E0 / +0x040 / +0x060) across
//    32 hemisphere directions to accumulate weighted radiance, luminance CDF in LDS, and variance,
//    then computes the adaptive ray budget (`numRays`, `extraRays`).
// 3. Emits the base 32 rays (batch 0) to table 1 +0x180.
// 4. For each extra batch `k = 1 .. s89 - 1`, activates a jittered candidate pixel (retrying while
//    `remaining >= 2` if normal/depth fail and radiance-cache clipmap occupancy at table 0 +0x640
//    triggers), emits its batch, or clears inactive batches to `0x81ffefff`.
// 5. Emits the remaining `96` rays (`32..127`) of the base probe (`gid`) using CDF importance
//    sampling (and lower-hemisphere rays for `120..127` when bit 26 of `probe.x` is set), then
//    bins the probe in table 1 +0x160 and atomically increments table 1 +0x1C0.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };
ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer shifts : register(t253, space1);
SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);

uint list_word(uint table, uint b) { return table_lists.Load(((table + b) >> 5u) << 2u); }
uint list_slot(uint e) { return (e >> 31u) != 0u ? HEAP_VIEW_SLOT : min(e, NULL_SLOT); }
uint list_at(uint e) { return (e >> 31u) != 0u ? e << 4u : 0u; }
uint view(uint e) { return min(e, NULL_SLOT); }
uint raw_slot(uint e) { return (e >> 31u) != 0u ? HEAP_VIEW_SLOT : view(e); }
uint raw_base(uint e) { return select((e >> 31u) != 0u, e << 4u, shifts.Load(min(view(e), 2097151u) * 4u)); }

// v_mul_legacy_f32: 0 times anything (infinity or NaN included) is +0.
float lmul(float a, float b) { return min(abs(a), abs(b)) == 0.0f ? 0.0f : a * b; }

// v_fract_f32: strictly below 1.0.
float frc1(float v) { precise float f = frac(v); return select(f >= 1.0f, asfloat(0x3f7fffffu), f); }

int med3i(int v, int hi) { return max(min(v, 0), min(max(v, 0), hi)); }

uint mad24(uint a, uint b, uint c) { return (a & 0xffffffu) * (b & 0xffffffu) + c; }

// v_sin_f32 / v_cos_f32 of turns.
float sin_t(float r)
{
    precise float a = select(r == 0.0f, r, r - round(r));
    precise float s = sin(a * asfloat(0x40c90fdbu));
    return select(abs(a) == 0.5f, 0.0f, s);
}
float cos_t(float r)
{
    precise float a = select(r == 0.0f, r, r - round(r));
    precise float s = cos(a * asfloat(0x40c90fdbu));
    return select(abs(a) == 0.25f, 0.0f, s);
}

// v_cvt_pk_u8_f32: round to nearest even, clamp [0, 255], convert to byte.
uint pk_u8(float f)
{
    precise float r = min(max(round(f), 0.0f), 255.0f);
    return uint(r) & 0xffu;
}

uint pack_u8x3(float3 v)
{
    return pk_u8(v.x) | (pk_u8(v.y) << 8u) | (pk_u8(v.z) << 16u);
}

void build_basis(float3 N, out float3 T, out float3 B)
{
    precise float sgn = 0.0f <= N.z ? 1.0f : -1.0f;
    precise float inv = rcp(N.z + sgn);
    precise float a = lmul(sgn, N.x);
    precise float bx = lmul(N.y, inv);
    precise float ax = lmul(inv, N.x);
    precise float xy = lmul(bx, N.x);
    T = float3(mad(ax, a, -1.0f), lmul(sgn, xy), a);
    B = float3(xy, mad(bx, N.y, -sgn), N.y);
}

void dir_to_oct(float3 d, out float u, out float v)
{
    precise float mx = max(abs(d.x), abs(d.y)) + asfloat(0x1f800000u);
    precise float mn = min(abs(d.x), abs(d.y));
    bool lt = abs(d.x) < abs(d.y);
    precise float q = lmul(mn, rcp(mx));
    precise float p = mad(q, asfloat(0xbccdf082u), asfloat(0x3d2ba368u));
    p = mad(p, q, asfloat(0x3db4962eu));
    p = mad(p, q, asfloat(0xbe7d450eu));
    p = mad(p, q, asfloat(0x3bc9c25au));
    p = mad(p, q, asfloat(0x3f22dfbeu));
    precise float p1 = mad(-p, q, asfloat(0x3f7fffbcu));
    precise float p0 = mad(p, q, asfloat(0x36887c4bu));
    precise float ang = lt ? p1 : p0;
    precise float sz = sqrt(1.0f - abs(d.z));
    precise float t0 = mad(sz, -ang, sz);
    precise float t1 = mad(-ang, sz, 1.0f);
    precise float t2 = lmul(ang, sz);
    precise float t3 = 1.0f - t0;
    bool negz = 0.0f > d.z;
    precise float ox = negz ? t1 : t0;
    precise float oy = negz ? t3 : t2;
    u = asfloat(asuint(ox) ^ (asuint(d.x) & 0x80000000u));
    v = asfloat(asuint(oy) ^ (asuint(d.y) & 0x80000000u));
}

uint pack_oct_ray(float3 d, bool dead)
{
    precise float u, v;
    dir_to_oct(d, u, v);
    precise float hu = mad(u, 0.5f, 0.5f);
    precise float hv = mad(v, 0.5f, 0.5f);
    bool ugt = 0.5f < hu;
    bool ult = 0.5f > hu;
    bool vgt = 0.5f < hv;
    bool vlt = 0.5f > hv;
    uint quad = (ugt && vgt) ? 1u : 0u;
    if (ult && vgt) quad = 2u;
    if (ugt && vlt) quad = 3u;
    precise float d0 = abs(v) - 0.5f;
    precise float d1 = abs(u) - 0.5f;
    precise float diag = mad(0.5f, d1, d0 * 0.5f);
    if (0.0f < diag) quad |= 4u;
    precise float k = asfloat(0x457ff800u);
    precise float pu = mad(k, u, k);
    precise float pv = mad(k, v, k);
    uint iu = uint(pu);
    uint iv = uint(pv);
    uint packed = (iv << 13u) | iu | (quad << 26u);
    return dead ? (packed | 0x80000000u) : packed;
}

// Candidate normals are normalised with an unfused sum of squares.
float3 norm_uf(float3 v)
{
    precise float inv = rsqrt(v.z * v.z + (v.x * v.x + v.y * v.y));
    precise float3 n = v * inv;
    return n;
}

float3 oct24(uint r, uint g, uint b)
{
    uint c = r | (g << 8u) | (b << 16u);
    precise float x = mad(float(c & 4095u) * asfloat(0x39800801u), 2.0f, -1.0f);
    precise float y = mad(float((c >> 12u) & 4095u) * asfloat(0x39800801u), 2.0f, -1.0f);
    precise float z = (1.0f - abs(x)) - abs(y);
    precise float f = saturate(-z);
    x += (0.0f <= x) ? -f : f;
    y += (0.0f <= y) ? -f : f;
    return norm_uf(float3(x, y, z));
}

float3 oct16_norm(float ox, float oy)
{
    precise float x = mad(ox, 2.0f, -1.0f);
    precise float y = mad(oy, 2.0f, -1.0f);
    precise float z = (1.0f - abs(x)) - abs(y);
    precise float f = saturate(-z);
    x += (0.0f <= x) ? -f : f;
    y += (0.0f <= y) ? -f : f;
    return norm_uf(float3(x, y, z));
}

uint mat_flags(uint m)
{
    static const uint kTable[32] = {
        0x00000000u, 0x00000001u, 0x00000004u, 0x00000002u,
        0x00000040u, 0x00000010u, 0x00000080u, 0x00000008u,
        0x00001000u, 0x00000200u, 0x00004000u, 0x00008000u,
        0x00018000u, 0x00000005u, 0x00008001u, 0x00018001u,
        0x00000003u, 0x00001001u, 0x0000000cu, 0x0000002cu,
        0x0000000au, 0x00000422u, 0x00000622u, 0x00000240u,
        0x00008040u, 0x00008200u, 0x00021000u, 0x00021010u,
        0x00040000u, 0x00002020u, 0x00000000u, 0x00000000u
    };
    return kTable[m & 31u];
}

// Unsigned division matching the console's v_rcp_iflag_f32 + 2-correction integer division.
uint fast_udiv(uint n, uint d)
{
    precise float fd = float(d);
    precise float r = lmul(asfloat(0x4f7ffffeu), rcp(fd));
    uint q0 = uint(r);
    uint negd = 0u - d;
    uint e = q0 * negd;
    uint q1 = q0 + uint((uint64_t(q0) * uint64_t(e)) >> 32u);
    uint hi = uint((uint64_t(n) * uint64_t(q1)) >> 32u);
    uint rem = n - hi * d;
    uint q = (d <= rem) ? (hi + 1u) : hi;
    uint rem2 = (d <= rem) ? (rem - d) : rem;
    return (d <= rem2) ? (q + 1u) : q;
}

void hash2d(uint x, uint y, out uint hx, out uint hy)
{
    uint a = y * 0x915f77f5u + 0x3c6ef35fu;
    uint b = x * 0x915f77f5u + a * 0x915f77f5u + 0x3c6ef35fu;
    uint c = b * 0x915f77f5u + a;
    uint d = (c ^ (c >> 16u)) * 0x915f77f5u + (b ^ (b >> 16u));
    uint e = d * 0x915f77f5u + (c ^ (c >> 16u));
    hx = d ^ (d >> 16u);
    hy = e ^ (e >> 16u);
}

// Checks whether all in-bounds corners of the 2x2x2 stencil in the radiance-cache clipmap
// have bit 29 set in table 0 byte 0x640. Returns true on miss (sets bit 3 of ray flags).
bool check_clipmap_miss(ByteAddressBuffer r380, uint b380, Buffer<float4> t640, float3 worldPos)
{
    uint clipCount = r380.Load(min(0x72cu, 2147483584u) + b380);
    uint level = 0u;
    precise float3 p = float3(0.0f, 0.0f, 0.0f);
    [loop] for (uint iter = 0u; iter < 65536u; ++iter) {
        uint off = min(level, 134217727u) * 16u;
        float4 c0 = asfloat(r380.Load4(min(0x4b0u + off, 2147483584u) + b380));
        float cz = asfloat(r380.Load(min(0x50cu + off, 2147483584u) + b380));
        p.x = mad(c0.w, worldPos.x, c0.x);
        p.y = mad(c0.w, worldPos.y, c0.y);
        p.z = mad(cz, worldPos.z, c0.z);
        if ((abs(p.x) <= 1.0f && abs(p.y) <= 1.0f && abs(p.z) <= 1.0f) || !(level < (clipCount - 1u)))
            break;
        level += 1u;
    }
    if (abs(p.x) >= 1.0f && abs(p.y) >= 1.0f && abs(p.z) >= 1.0f)
        return false;

    uint2 dims = r380.Load2(min(0x408u, 2147483584u) + b380);
    precise float fxy = float(dims.x);
    precise float fz = float(dims.y);
    int ix = int(mad(fxy, mad(p.x, 0.5f, 0.5f), -0.5f));
    int iy = int(mad(fxy, mad(p.y, 0.5f, 0.5f), -0.5f));
    int iz = int(mad(fz, mad(p.z, 0.5f, 0.5f), -0.5f));
    uint lvlBase = (dims.x * dims.x) * dims.y * level;

    for (int dx = 0; dx < 2; ++dx) {
        int cx = ix + dx;
        if (uint(cx) >= dims.x) continue;
        for (int dy = 0; dy < 2; ++dy) {
            int cy = iy + dy;
            if (uint(cy) >= dims.x) continue;
            for (int dz = 0; dz < 2; ++dz) {
                int cz2 = iz + dz;
                if (uint(cz2) >= dims.y) continue;
                // The console also skips a corner with a negative coordinate (it matters when a dimension is >= 2^31).
                if ((cx | cy | cz2) < 0) continue;
                uint idx = lvlBase + uint(cx) * dims.x * dims.y + uint(cy) * dims.y + uint(cz2);
                uint word = asuint(t640[idx].x);
                if ((word & 0x20000000u) == 0u)
                    return true;
            }
        }
    }
    return false;
}

struct Candidate
{
    uint cx;
    uint cy;
    uint outFlags;
    float3 normal;
    float depth;
    uint matFlagWord;
    uint h0;
    uint h1;
    float cosN;
    float relDepth;
};

Candidate eval_candidate(
    uint kBatch, uint trial,
    uint probeH67, uint probeH69, uint probeH70, uint probeH95,
    float fxMax, float fyMax, float2 cellCenter, float2 cellHalf, float jitterRad,
    float vpW, float2 vpInv, float probeDepth, float3 probeN,
    float v1Const, float cb930, bool cb930Valid, bool cbB14Valid, bool tileMaskOff,
    uint cellSpacing, float cellSpacingF, float eyeZ,
    ByteAddressBuffer r1_080, uint b1_080, ByteAddressBuffer r0_380, uint b0_380,
    ByteAddressBuffer r0_3e0, uint b0_3e0, ByteAddressBuffer r0_100, uint b0_100,
    ByteAddressBuffer r0_620, uint b0_620, ByteAddressBuffer r0_500, uint b0_500,
    ByteAddressBuffer cb0_f40, uint c0_f40,
    Buffer<float4> t0_180, Buffer<float4> t0_640,
    Texture2D<float4> t0_ac0, Texture2D<uint4> t0_7a0, Texture2D<uint4> t0_740,
    Texture2D<float4> t0_8c0, Texture2D<float4> t0_d80, Texture2D<float4> t0_9c0,
    Texture2D<float4> t0_be0, Texture2D<float4> t0_e20, Texture2D<float4> t0_e80,
    Texture2D<float4> t0_920, Texture2D<float4> t0_6a0, Texture2D<uint4> t0_700)
{
    Candidate o;
    uint s7 = (trial << 2u) + kBatch;
    uint s8 = s7 * 0x915f77f5u + 0x3c6ef35fu;
    uint s14 = probeH70 * s8 + probeH69;
    uint s12 = probeH70 * s14 + s8;
    uint s8b = s14 * s12 + probeH67;
    uint seed = (s14 ^ (s14 >> 16u)) * (s8b ^ (s8b >> 16u)) + probeH95;
    precise float fSeed = float(seed & 63u);
    precise float ax = asfloat(0x3f413fa9u) * fSeed + 0.5f;
    precise float ay = asfloat(0x3f11e10du) * fSeed + 0.5f;
    precise float r2x = frc1(ax);
    precise float r2y = frc1(ay);
    precise float jx = jitterRad * mad(r2x, 2.0f, -1.0f);
    precise float jy = jitterRad * mad(r2y, 2.0f, -1.0f);
    precise float sx = cellHalf.x * jx + cellCenter.x;
    precise float sy = cellHalf.y * jy + cellCenter.y;
    uint cx = uint(min(sx, fxMax));
    uint cy = uint(min(sy, fyMax));
    o.cx = cx;
    o.cy = cy;

    float4 m0 = asfloat(r1_080.Load4(min(0x08u, 2147483584u) + b1_080));
    float4 m1 = asfloat(r1_080.Load4(min(0x18u, 2147483584u) + b1_080));
    float4 m2 = asfloat(r1_080.Load4(min(0x28u, 2147483584u) + b1_080));
    precise float ndcx = mad((float(cx) + 0.5f) * 2.0f, vpInv.x, -1.0f);
    precise float ndcy = mad(-((float(cy) + 0.5f) * 2.0f), vpInv.y, 1.0f);
    precise float3 ray = float3(
        mad(m0.z, ndcx, mad(m0.w, ndcy, m1.x)),
        mad(m1.y, ndcx, mad(m1.z, ndcy, m1.w)),
        mad(m2.x, ndcx, mad(m2.y, ndcy, m2.z)));

    float dRaw = t0_ac0.Load(int3(cx, cy, 0)).x;
    uint2 d7a0 = r0_3e0.Load2(min(0x384u, 2147483584u) + b0_3e0);
    uint tx = min(d7a0.x - 1u, cx);
    uint ty = min(d7a0.y - 1u, cy >> 4u);
    uint tword = t0_7a0.Load(int3(tx, ty, 0)).x;
    bool bitTile = (tword & (1u << (cy & 15u))) != 0u;

    uint g740 = t0_740.Load(int3(cx, cy, 0)).y;
    uint matWord = uint(255.0f * t0_8c0.Load(int3(cx, cy, 0)).w);
    uint matId = matWord & 31u;
    float3 gbD80 = t0_d80.Load(int3(cx, cy, 0)).yzw;
    float3 gb9c0 = t0_9c0.Load(int3(cx, cy, 0)).yzw;
    float4 gbBe0 = t0_be0.Load(int3(cx, cy, 0));
    float4 gbE20 = t0_e20.Load(int3(cx, cy, 0));

    float3 surfN = oct24(uint(255.0f * gbD80.x), uint(255.0f * gbD80.y), uint(255.0f * gbD80.z));
    uint objHi = (uint(255.0f * gbBe0.w) << 8u) | uint(255.0f * gbBe0.z);
    uint flags = mat_flags(matId);

    float v24 = 0.0f;
    bool r70cZero = (r0_3e0.Load(min(0x70cu, 2147483584u) + b0_3e0) & 0x00200000u) == 0u;
    if (!r70cZero) {
        if ((g740 & 7u) == 2u) {
            v24 = float((matWord >> 7u) & 1u);
        } else if ((g740 & 7u) == 0u || (g740 & 3u) == 1u) {
            uint idx620 = min(objHi, 44739242u) * 48u + 12u;
            uint s16 = r0_620.Load(min(idx620, 2147483584u) + b0_620) >> 16u;
            uint idx100 = min(s16, 67108863u) * 32u + 24u;
            uint s12 = r0_100.Load(min(idx100, 2147483584u) + b0_100);
            v24 = float(s12 & 0xffu) * asfloat(0x3b808081u);
        }
    }

    float2 proj0 = asfloat(r1_080.Load2(min(0x08u, 2147483584u) + b1_080));
    precise float projZ1 = proj0.y + 1.0f;
    precise float linDepth = proj0.x * rcp(projZ1 - dRaw);
    precise float3 wpos = float3(lmul(linDepth, ray.x), lmul(linDepth, ray.y), lmul(linDepth, ray.z));

    precise float thick = 0.0f;
    if (bitTile) {
        float tBase = cb930Valid ? cb930 : v1Const;
        float dE80 = t0_e80.Load(int3(cx, cy, 0)).x;
        float d920 = t0_920.Load(int3(cx, cy, 0)).x;
        float dMax = -1000.0f;
        if (0.0f < dE80 || 0.0f < d920) {
            if (d920 > dE80) {
                dMax = asfloat(r0_3e0.Load(min(0x370u, 2147483584u) + b0_3e0));
            } else {
                precise float ld2 = lmul(proj0.x, rcp(projZ1 - dE80));
                dMax = mad(ld2, ray.z, -eyeZ);
            }
        }
        bool hasDMax = (dMax < -1000.0f) || (dMax > -1000.0f);
        precise float tSel = hasDMax ? dMax : tBase;
        precise float tSum = (eyeZ - wpos.z) + tSel;
        thick = max(max(tSum, 0.0f), asfloat(0x38d1b717u));
    }

    precise float invGloss = 1.0f - gbBe0.y;
    float3 N_out = surfN;
    float v17_val = 0.0f;
    float3 nBe = float3(0.0f, 0.0f, 0.0f);

    if ((flags & 0x80u) != 0u) {
        nBe = oct16_norm(gbE20.z, gbE20.w);
        v17_val = gb9c0.z;
    } else if ((flags & 0x2400u) != 0u) {
        // The shading normal stays the surface normal; at most it is normalised again, after adding
        // 0 * (x1 - surfN). x1 is the perturbed normal, so a NaN in it still reaches the result.
        bool renorm = false;
        float3 x1 = surfN;
        bool bit6 = ((uint(255.0f * gbBe0.x) >> 6u) & 1u) != 0u;
        if ((flags & 0x2000u) != 0u) {
            uint maskIdx = uint(mad(vpW, float(cy), float(cx)));
            uint mword = asuint(t0_180[maskIdx >> 5u].x);
            bool mset = (mword & (1u << (maskIdx & 31u))) != 0u;
            bool b7 = (uint(255.0f * gbE20.x) & 0x80u) != 0u;
            renorm = bit6 && (mset || (b7 && (flags & 0x400u) != 0u));
            v17_val = gbE20.w;
            flags |= 16u;
        } else if ((flags & 0x400u) != 0u) {
            uint idx12 = uint(255.0f * gbE20.x);
            uint idx13 = uint(255.0f * gbE20.y);
            uint anisoKey = idx12 | ((idx13 << 8u) & 0x700u);
            if (1.0f > gbE20.z && anisoKey != 0x7ffu) {
                float2 f40 = asfloat(cb0_f40.Load2(c0_f40 + 0x38u));
                float2 smp = t0_6a0.SampleLevel(s0, float2(f40.y * gb9c0.x, f40.y * gb9c0.y), 0.0f).xy;
                uint bOff = min(anisoKey, 67108863u) * 32u;
                float3 bV = asfloat(r0_500.Load4(min(bOff + 12u, 2147483584u) + b0_500)).xyz;
                float3 aV = asfloat(r0_500.Load4(min(bOff, 2147483584u) + b0_500)).xyz;
                precise float dAB = aV.z * bV.z + (aV.x * bV.x + aV.y * bV.y);
                precise float3 cr = float3(
                    aV.y * bV.z - aV.z * bV.y,
                    aV.z * bV.x - aV.x * bV.z,
                    aV.x * bV.y - aV.y * bV.x);
                precise float3 ort = -bV * dAB + aV;
                precise float2 tang = (smp * 2.0f - 1.0f) * f40.x;
                precise float3 pert = (1.0f - gbE20.z) * (norm_uf(cr) * tang.y + norm_uf(ort) * tang.x) + surfN;
                x1 = norm_uf(pert);
            }
            renorm = bit6;
            flags |= 1u;
        }
        if ((flags & 0x2400u) != 0u)
            invGloss = 1.0f - gb9c0.z;
        if (renorm) {
            precise float3 n0 = 0.0f * (x1 - surfN) + surfN;
            N_out = norm_uf(n0);
        }
    } else {
        if ((flags & 5u) == 5u || (flags & 0x8001u) == 0x8001u || (flags & 3u) == 3u || (flags & 0x1001u) == 0x1001u) {
            v17_val = 0.0f;
        } else if ((flags & 12u) == 12u || (flags & 10u) == 10u) {
            if (0.0f < gb9c0.z) flags |= 16u;
            v17_val = gb9c0.z;
        } else if ((flags & 0x8040u) == 0x8040u) {
            v17_val = 0.0f;
        } else if ((flags & 0x1000u) != 0u) {
            if ((flags & 0x20000u) != 0u && (flags & 16u) != 0u) {
                uint q4 = (uint(255.0f * gb9c0.z) >> 4u) & 255u;
                v17_val = float(q4) * asfloat(0x3d888889u);
            } else {
                v17_val = 0.0f;
            }
        } else if ((flags & 16u) != 0u) {
            if (matId == 27u) {
                uint q4 = (uint(255.0f * gb9c0.z) >> 4u) & 255u;
                v17_val = float(q4) * asfloat(0x3d888889u);
            } else {
                v17_val = gb9c0.z;
            }
        } else if ((flags & 0x4200u) != 0u || (flags & 1u) != 0u) {
            v17_val = 0.0f;
        } else {
            if (flags != 0u && 0.0f < gb9c0.z) {
                flags |= 16u;
                v17_val = gb9c0.z;
            } else {
                v17_val = 0.0f;
            }
        }
    }
    float v28_val = saturate(invGloss * v17_val);

    bool f7 = (flags & 0x80u) != 0u;
    uint mat3 = g740 & 7u;
    uint s21f = (invGloss < 1.0f && ((flags >> 10u) & 1u) != 0u) ? (flags & 0xfffff7ffu) : flags;
    float3 selN = f7 ? nBe : N_out;
    if (f7 && mat3 == 5u) {
        precise float3 bN = 0.99f * surfN + nBe;
        selN = norm_uf(bN);
    }
    o.normal = selN;
    float v25_w = ((flags & 0xa0u) == 0u) ? (((flags & 0x10u) != 0u) ? v28_val : 0.0f) : v17_val;

    hash2d(cx, cy, o.h0, o.h1);

    uint s7_df = g740;
    if (mat3 != 2u && objHi != 0xffffu) {
        uint idx620 = min(objHi, 44739242u) * 48u + 12u;
        uint s16 = r0_620.Load(min(idx620, 2147483584u) + b0_620) >> 16u;
        uint idx100 = min(s16, 67108863u) * 32u + 24u;
        uint df18 = r0_100.Load(min(idx100, 2147483584u) + b0_100) & 0x40000u;
        if (df18 != 0u)
            s7_df = (g740 & ~7u) | 2u;
    }
    uint v29_df = (0.0f < v24) ? ((s7_df & ~7u) | 2u) : s7_df;
    uint bit2Flag = (g740 >> 1u) & 4u;

    uint v8_ok = 0u;
    if ((s21f & 0x40000u) != 0u) {
        v8_ok = 1u;
    } else if ((s21f & 16u) != 0u) {
        if ((g740 & 3u) != 1u && mat3 != 4u && mat3 != 2u) {
            float wThresh = asfloat(r0_380.Load(min(0x7dcu, 2147483584u) + b0_380));
            if (wThresh < v25_w || (((g740 & 23u) == 3u) && (0.0f < v25_w)))
                v8_ok = 1u;
        }
    }
    uint v24_bit = (0.0f < v24) ? 16u : 0u;
    uint s7_f = v24_bit;
    if (v8_ok != 0u) {
        uint df = 0u;
        if (objHi != 0xffffu) {
            uint idx620 = min(objHi, 44739242u) * 48u + 12u;
            uint s16 = r0_620.Load(min(idx620, 2147483584u) + b0_620) >> 16u;
            uint idx100 = min(s16, 67108863u) * 32u + 24u;
            df = (r0_100.Load(min(idx100, 2147483584u) + b0_100) >> 20u) & 1u;
        }
        s7_f = (df | v24_bit) ^ 1u;
    }
    uint v23_f = ((0.0f < thick) && cbB14Valid) ? (s7_f | 2u) : s7_f;
    uint outFlags = v23_f | bit2Flag;

    float v12_d = (dRaw != 0.0f) ? linDepth : -1.0f;
    bool missBit = false;
    if (!(0.0f <= v12_d)) {
        missBit = check_clipmap_miss(r0_380, b0_380, t0_640, wpos);
    } else {
        uint v23_tm = 0u;
        if (!tileMaskOff) {
            if (cellSpacing > 16u) {
                precise float invCell = rcp(cellSpacingF);
                precise float2 guv = float2(
                    vpInv.x * ((floor(float(cx) * invCell) + 0.5f) * cellSpacingF),
                    vpInv.y * ((floor(float(cy) * invCell) + 0.5f) * cellSpacingF));
                uint4 g = t0_700.GatherRed(s1, guv);
                v23_tm = (g.x == 1u && g.y == 1u && g.z == 1u && g.w == 1u) ? 1u : 0u;
            } else {
                v23_tm = t0_700.Load(int3(cx >> 4u, cy >> 4u, 0)).x != 0u ? 1u : 0u;
            }
        }
        if (v23_tm != 0u)
            v12_d = -1.0f;
        missBit = check_clipmap_miss(r0_380, b0_380, t0_640, wpos);
    }

    o.outFlags = missBit ? (outFlags | 8u) : outFlags;
    o.matFlagWord = v29_df;
    o.depth = v12_d;
    precise float dN = probeN.z * selN.z + (probeN.x * selN.x + probeN.y * selN.y);
    o.cosN = dN;
    precise float relD = saturate(abs(probeDepth - v12_d) * rcp(max(asfloat(0x38d1b717u), v12_d)));
    o.relDepth = relD;
    return o;
}

groupshared uint g_lds[68];

[WaveSize(32)]
[numthreads(32, 1, 1)]
void main(uint3 group : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint gid = group.x + ud[1].z;
    uint t0 = ud[1].x;
    uint t1 = ud[1].y;

    uint e1_140 = list_word(t1, 0x140u);
    RWByteAddressBuffer u1_140 = ResourceDescriptorHeap[raw_slot(e1_140)];
    uint b1_140 = raw_base(e1_140);
    uint3 probe = u1_140.Load3(min(min(gid, 178956970u) * 12u, 2147483584u) + b1_140);

    uint e1_200 = list_word(t1, 0x200u);
    ByteAddressBuffer cb1_200 = ResourceDescriptorHeap[list_slot(e1_200)];
    uint c1_200 = list_at(e1_200);
    uint s89 = cb1_200.Load(c1_200 + 0x1f4u);

    uint e0_380 = list_word(t0, 0x380u);
    ByteAddressBuffer r0_380 = ResourceDescriptorHeap[raw_slot(e0_380)];
    uint b0_380 = raw_base(e0_380);

    uint e1_080 = list_word(t1, 0x080u);
    ByteAddressBuffer r1_080 = ResourceDescriptorHeap[raw_slot(e1_080)];
    uint b1_080 = raw_base(e1_080);

    float2 invVP = asfloat(r1_080.Load2(min(0x4cu, 2147483584u) + b1_080));
    uint px = probe.x & 0x1fffu;
    uint py = (probe.x >> 13u) & 0x1fffu;
    float probeDepth = asfloat(probe.y);

    precise float pnx = mad(float(probe.z & 0xffu) * asfloat(0x3b808081u), 2.0f, -1.0f);
    precise float pny = mad(float((probe.z >> 8u) & 0xffu) * asfloat(0x3b808081u), 2.0f, -1.0f);
    precise float pnz = mad(float((probe.z >> 16u) & 0xffu) * asfloat(0x3b808081u), 2.0f, -1.0f);
    precise float prsq = rsqrt(mad(pnz, pnz, mad(pnx, pnx, pny * pny)));
    float3 probeN = float3(pnx * prsq, pny * prsq, pnz * prsq);
    float3 probeT, probeB;
    build_basis(probeN, probeT, probeB);

    uint ha = py * 0x915f77f5u + 0x3c6ef35fu;
    uint hb = ha * 0x915f77f5u + px * 0x915f77f5u + 0x3c6ef35fu;
    uint hc = hb * 0x915f77f5u + ha;
    uint s41 = (hc ^ (hc >> 16u)) * 0x915f77f5u + (hb ^ (hb >> 16u));
    uint hd = s41 * 0x915f77f5u + (hc ^ (hc >> 16u));
    uint s52 = hd ^ (hd >> 16u);
    uint probeH2 = (s41 >> 16u) ^ (s41 & 0xffffu);

    precise float probeU = invVP.x * (0.5f + float(px));
    precise float probeV = invVP.y * (0.5f + float(py));

    uint4 pgrid = r0_380.Load4(min(0x704u, 2147483584u) + b0_380);
    RWBuffer<float4> u1_180 = ResourceDescriptorHeap[list_slot(list_word(t1, 0x180u))];
    if (s89 != 0u) {
        RWBuffer<float4> u1_1a0 = ResourceDescriptorHeap[list_slot(list_word(t1, 0x1a0u))];
        uint wh = pgrid.x * pgrid.y;
        for (uint k = 0u; k < s89; ++k) {
            uint base = ((k * wh + gid) << 7u) + tid;
            float4 ffff = asfloat(uint4(0xffffu, 0xffffu, 0xffffu, 0xffffu));
            u1_1a0[base] = ffff;
            u1_1a0[base + 32u] = ffff;
            u1_1a0[base + 64u] = ffff;
            u1_1a0[base + 96u] = ffff;
        }
    }

    if (!(probeDepth >= 0.0f))
        return;

    if (tid == 0u) {
        g_lds[0] = 0u;
        g_lds[1] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint s60_flags = probe.z >> 24u;
    uint s61_flags = probe.x >> 26u;
    bool probeMatFlag = ((s60_flags & 3u) == 1u) || ((s60_flags & 7u) == 2u);

    // 32 stratified cosine-weighted hemisphere directions per lane.
    uint revTid = reversebits(tid);
    uint phiInt = s52 ^ revTid;
    precise float phiTurn = mad(float(phiInt), asfloat(0x2f800000u), -trunc(lmul(asfloat(0x2f800000u), float(phiInt))));
    precise float laneR = lmul(asfloat(0x3d000000u), float(tid) + 0.5f);
    precise float probeR = float(probeH2) * asfloat(0x37800000u);
    precise float r2Base = mad(float(probeH2), asfloat(0x37800000u), laneR);
    precise float r2 = frc1(r2Base);
    precise float sr = sqrt(r2);
    precise float nDotD = sqrt(1.0f - r2);
    precise float cx_phi = lmul(cos_t(phiTurn), sr);
    precise float sx_phi = lmul(sin_t(phiTurn), sr);
    precise float3 rayDir = float3(
        mad(probeN.x, nDotD, mad(probeB.x, sx_phi, lmul(cx_phi, probeT.x))),
        mad(probeN.y, nDotD, mad(probeB.y, sx_phi, lmul(cx_phi, probeT.y))),
        mad(probeN.z, nDotD, mad(probeB.z, sx_phi, lmul(cx_phi, probeT.z))));

    // Reproject to previous frame's 2x2 probe grid.
    Texture2D<float4> t0_820 = ResourceDescriptorHeap[list_slot(list_word(t0, 0x820u))];
    float2 mv = t0_820.Load(int3(px, py, 0)).xy;
    float2 invPrev = asfloat(r1_080.Load2(min(0x4cu, 2147483584u) + b1_080));
    uint2 prevGrid = pgrid.xy;
    int prevCol0 = int(mad(mad(invPrev.x, mv.x, probeU), float(prevGrid.x), -0.5f));
    int prevRow0 = int(mad(mad(invPrev.y, mv.y, probeV), float(prevGrid.y), -0.5f));

    uint e1_0a0 = list_word(t1, 0x0a0u);
    ByteAddressBuffer r1_0a0 = ResourceDescriptorHeap[raw_slot(e1_0a0)];
    uint b1_0a0 = raw_base(e1_0a0);
    Texture2D<float4> t1_0e0 = ResourceDescriptorHeap[list_slot(list_word(t1, 0x0e0u))];
    Buffer<float4> t1_040 = ResourceDescriptorHeap[list_slot(list_word(t1, 0x040u))];
    Buffer<float4> t1_060 = ResourceDescriptorHeap[list_slot(list_word(t1, 0x060u))];
    float prevDepthBias = asfloat(cb1_200.Load(c1_200 + 0x10cu));

    precise float3 accRad = float3(0.0f, 0.0f, 0.0f);
    precise float accW = 0.0f;
    precise float accCellW = 0.0f;
    precise float accConf = 0.0f;
    precise float accSamples = 0.0f;
    precise float v7_miss = 0.0f;

    for (int dx = 0; dx < 2; ++dx) {
        int col = prevCol0 + dx;
        if (uint(col) >= prevGrid.x) continue;
        for (int dy = 0; dy < 2; ++dy) {
            int row = prevRow0 + dy;
            if (uint(row) >= prevGrid.y) continue;
            uint cellIdx = uint(row) * prevGrid.x + uint(col);
            uint3 rec = r1_0a0.Load3(min(min(cellIdx, 178956970u) * 12u, 2147483584u) + b1_0a0);
            float recDepth = asfloat(rec.y);
            if (!(recDepth >= 0.0f)) continue;

            precise float rnx = mad(float(rec.z & 0xffu) * asfloat(0x3b808081u), 2.0f, -1.0f);
            precise float rny = mad(float((rec.z >> 8u) & 0xffu) * asfloat(0x3b808081u), 2.0f, -1.0f);
            precise float rnz = mad(float((rec.z >> 16u) & 0xffu) * asfloat(0x3b808081u), 2.0f, -1.0f);
            precise float rinv = rsqrt(mad(rnz, rnz, mad(rnx, rnx, rny * rny)));
            float3 recN = float3(rnx * rinv, rny * rinv, rnz * rinv);
            uint recFlags = rec.z >> 24u;
            bool recMatFlag = ((recFlags & 3u) == 1u) || ((recFlags & 7u) == 2u);
            if (probeMatFlag == recMatFlag)
                v7_miss = 1.0f;

            precise float invPD = rcp(max(asfloat(0x3727c5acu), probeDepth));
            precise float dz0 = abs(recDepth - probeDepth) * invPD;
            precise float dz1 = abs((recDepth + prevDepthBias) - probeDepth) * invPD;
            precise float wPlane = 1.0f - saturate(min(dz0, dz1) * 4.0f);
            precise float cosP = max(0.0f, mad(recN.z, probeN.z, mad(recN.x, probeN.x, recN.y * probeN.y)));
            precise float wNorm = wPlane * cosP;

            uint rpx = rec.x & 0x1fffu;
            uint rpy = (rec.x >> 13u) & 0x1fffu;
            precise float dpx = mad(invPrev.x, -(float(rpx) + 0.5f), probeU) * float(prevGrid.x);
            precise float dpy = mad(invPrev.y, -(float(rpy) + 0.5f), probeV) * float(prevGrid.y);
            precise float wDist = rcp(mad(asfloat(0x3e800000u), mad(dpy, dpy, dpx * dpx), 1.0f));
            precise float wCell = lmul(wDist, wPlane);

            float3 rT, rB;
            build_basis(recN, rT, rB);
            precise float3 localD = float3(
                mad(rT.z, rayDir.z, mad(rT.x, rayDir.x, lmul(rT.y, rayDir.y))),
                mad(rB.z, rayDir.z, mad(rB.x, rayDir.x, lmul(rB.y, rayDir.y))),
                mad(recN.z, rayDir.z, mad(recN.x, rayDir.x, lmul(recN.y, rayDir.y))));
            float octU, octV;
            dir_to_oct(localD, octU, octV);
            uint ax = ((cellIdx << 3u) & 0x7f8u) | min(7u, uint(mad(octU + octV, 4.0f, 4.0f)));
            uint ay = ((cellIdx >> 5u) & 0x07fffff8u) | min(7u, uint(mad(octU - octV, 4.0f, 4.0f)));
            float3 rad = t1_0e0.Load(int3(ax, ay, 0)).xyz;
            uint s040 = asuint(t1_040[cellIdx].x);
            uint2 s060 = asuint(t1_060[cellIdx].xy);

            precise float wDir = 0.0f < localD.z ? 1.0f : 0.0f;
            precise float wFinal = lmul(wCell, wDir);
            accCellW = accCellW + wPlane;
            accW = mad(wCell, wDir, accW);
            accConf = mad(wPlane, float(s060.y), accConf);
            accSamples = mad(float(s040), wNorm, accSamples);
            accRad.x = mad(wFinal, rad.x, accRad.x);
            accRad.y = mad(wFinal, rad.y, accRad.y);
            accRad.z = mad(wFinal, rad.z, accRad.z);
        }
    }

    uint e0_4c0 = list_word(t0, 0x4c0u);
    ByteAddressBuffer r0_4c0 = ResourceDescriptorHeap[raw_slot(e0_4c0)];
    uint b0_4c0 = raw_base(e0_4c0);
    if (0.0f < accW) {
        float ex = asfloat(r0_4c0.Load(b0_4c0));
        precise float iw = rcp(accW);
        accRad.x = lmul(ex, lmul(accRad.x, iw));
        accRad.y = lmul(ex, lmul(accRad.y, iw));
        accRad.z = lmul(ex, lmul(accRad.z, iw));
    }

    uint s20_cnt = WaveReadLaneFirst(uint(mad(asfloat(0x3e800000u), accSamples, 0.5f)));
    precise float avgConf = (0.0f < accCellW)
        ? (asfloat(0x3b808081u) * (accConf * rcp(accCellW * rcp(accCellW))))
        : accConf;
    precise float lumSample = nDotD;
    precise float laneConf = 0.0f;
    if (0.0f < accW) {
        precise float lum = mad(asfloat(0x3d93a92au), accRad.z,
            mad(asfloat(0x3e59999au), accRad.x, lmul(asfloat(0x3f372474u), accRad.y)));
        lumSample = lmul(lum, nDotD);
        laneConf = saturate(lmul(asfloat(0x3e000000u), float(s20_cnt)));
    }

    bool hasLum = (0.0f < lumSample);
    uint slot = WavePrefixCountBits(hasLum);
    uint totalLumSlots = WaveActiveCountBits(hasLum);
    if (tid == 0u)
        g_lds[1] = totalLumSlots;
    if (hasLum) {
        precise float ou, ov;
        dir_to_oct(float3(cx_phi, sx_phi, nDotD), ou, ov);
        uint pkOct = (f32tof16(mad(ou - ov, 0.5f, 0.5f)) << 16u) | (f32tof16(mad(ou + ov, 0.5f, 0.5f)) & 0xffffu);
        g_lds[2u + slot * 2u] = asuint(lumSample);
        g_lds[3u + slot * 2u] = pkOct;
    }
    if (0.0f < laneConf) {
        uint qConf = uint(lmul(asfloat(0x437f0000u), laneConf));
        InterlockedAdd(g_lds[0], qConf);
    }
    GroupMemoryBarrierWithGroupSync();

    uint ldsConf = g_lds[0];
    uint ldsCnt = g_lds[1];
    precise float fConf = lmul(asfloat(0x39008081u), float(ldsConf));

    if (tid == 0u) {
        precise float sum1 = asfloat(g_lds[2]);
        precise float sum2 = lmul(sum1, sum1);
        if (ldsCnt >= 2u) {
            precise float csum = 0.0f;
            for (uint i = 1u; i < ldsCnt; ++i) {
                precise float val = asfloat(g_lds[2u + i * 2u]);
                csum = val + csum;
                sum2 = mad(val, val, sum2);
                sum1 = val + sum1;
                g_lds[2u + i * 2u] = asuint(csum);
            }
        }
        precise float invC = rcp(float(ldsCnt));
        precise float mean = lmul(sum1, invC);
        precise float var = mad(-mean, mean, lmul(sum2, invC));
        g_lds[66] = asuint(sqrt(abs(var)));
    }
    GroupMemoryBarrierWithGroupSync();

    precise float missFactor = max(0.0f, 1.0f - fConf);
    if (0.0f < fConf) {
        Texture2D<float4> t0_a00 = ResourceDescriptorHeap[list_slot(list_word(t0, 0x0a00u))];
        float tA00 = t0_a00.Load(int3(0, 0, 0)).x;
        float ex = asfloat(r0_4c0.Load(b0_4c0));
        float k1c4 = asfloat(cb1_200.Load(c1_200 + 0x1c4u));
        precise float stdDev = asfloat(g_lds[66]);
        precise float eVal = lmul(k1c4, lmul(tA00, lmul(ex, lmul(asfloat(0xbfb8aa3bu), stdDev))));
        missFactor = lmul(1.0f - exp2(eVal), missFactor);
    }

    float4 vpDims = asfloat(r1_080.Load4(min(0x44u, 2147483584u) + b1_080));
    precise float ndcU = mad(probeU, 2.0f, -1.0f);
    precise float ndcV = mad(probeV, 2.0f, -1.0f);
    // Both scales carry 1 / vpDims.y, and an infinite one is made positive.
    precise float invH = rcp(vpDims.y);
    precise float kx = asfloat(0x40d55558u) * invH;
    precise float ky = asfloat(0x40d55555u) * invH;
    if ((asuint(kx) & 0x7fffffffu) == 0x7f800000u) kx = abs(kx);
    if ((asuint(ky) & 0x7fffffffu) == 0x7f800000u) ky = abs(ky);
    precise float bdrX = saturate(kx * lmul(vpDims.y, abs(ndcV) + asfloat(0xbf59999au)));
    precise float bdrY = saturate(ky * mad(vpDims.x, abs(ndcU), -mad(asfloat(0xbe19999au), vpDims.y, vpDims.x)));
    precise float borderW = max(bdrX * 0.5f, bdrY * 0.5f);

    uint2 cb1b8 = cb1_200.Load2(c1_200 + 0x1b8u);
    precise float minBudget = lmul(asfloat(0x3c2aaaabu), float(cb1b8.x));
    precise float baseBudget = max(missFactor, max(minBudget, borderW));

    uint cellSpacing = pgrid.z;
    float cellSpacingF = float(cellSpacing);
    uint cellX = fast_udiv(px, cellSpacing);
    uint cellY = fast_udiv(py, cellSpacing);

    precise float adapt = saturate((avgConf - 0.5f) * 2.0f);
    adapt = max(adapt, saturate((float(s20_cnt) - 4.0f) * -0.5f) * 0.5f);
    if (s20_cnt > 1u)
        adapt = max(adapt, 1.0f - v7_miss);

    bool skipGrad = (0.01f > adapt);
    int numRays = 0;
    if ((s61_flags & 2u) == 0u) {
        Texture2D<float4> t1_0c0 = ResourceDescriptorHeap[list_slot(list_word(t1, 0x0c0u))];
        Texture2D<float4> t1_100 = ResourceDescriptorHeap[list_slot(list_word(t1, 0x100u))];
        float g0 = t1_0c0.Load(int3(cellX, cellY, 0)).x;
        float g1 = t1_100.Load(int3(cellX, cellY, 0)).x;
        precise float grad = saturate(asfloat(0x40d55555u) * saturate((g0 - g1) * rcp(max(asfloat(0x38d1b717u), g0))));
        if (((s60_flags & 7u) == 3u) || ((s60_flags & 23u) == 3u))
            grad *= 0.5f;
        adapt = max(grad, adapt);
        numRays = int(adapt * float(s89));
    }

    uint extraRays = uint(lmul(saturate(asfloat(cb1b8.y) + baseBudget), float(((s61_flags & 1u) != 0u) ? 88u : 96u)));

    // Store base 32 rays (batch 0).
    u1_180[(gid << 7u) + tid] = asfloat(pack_oct_ray(rayDir, false)).xxxx;

    uint e0_620 = list_word(t0, 0x620u);
    ByteAddressBuffer r0_620 = ResourceDescriptorHeap[raw_slot(e0_620)];
    uint b0_620 = raw_base(e0_620);
    uint e0_100 = list_word(t0, 0x100u);
    ByteAddressBuffer r0_100 = ResourceDescriptorHeap[raw_slot(e0_100)];
    uint b0_100 = raw_base(e0_100);
    uint e0_500 = list_word(t0, 0x500u);
    ByteAddressBuffer r0_500 = ResourceDescriptorHeap[raw_slot(e0_500)];
    uint b0_500 = raw_base(e0_500);
    uint e0_3e0 = list_word(t0, 0x3e0u);
    ByteAddressBuffer r0_3e0 = ResourceDescriptorHeap[raw_slot(e0_3e0)];
    uint b0_3e0 = raw_base(e0_3e0);
    uint e0_f40 = list_word(t0, 0xf40u);
    ByteAddressBuffer cb0_f40 = ResourceDescriptorHeap[list_slot(e0_f40)];
    uint c0_f40 = list_at(e0_f40);
    uint e0_f60 = list_word(t0, 0xf60u);
    ByteAddressBuffer cb0_f60 = ResourceDescriptorHeap[list_slot(e0_f60)];
    uint c0_f60 = list_at(e0_f60);
    uint e1_1e0 = list_word(t1, 0x1e0u);
    ByteAddressBuffer cb1_1e0 = ResourceDescriptorHeap[list_slot(e1_1e0)];
    uint c1_1e0 = list_at(e1_1e0);

    Buffer<float4> t0_180 = ResourceDescriptorHeap[list_slot(list_word(t0, 0x180u))];
    Buffer<float4> t0_640 = ResourceDescriptorHeap[list_slot(list_word(t0, 0x640u))];
    Texture2D<float4> t0_ac0 = ResourceDescriptorHeap[list_slot(list_word(t0, 0xac0u))];
    Texture2D<uint4> t0_7a0 = ResourceDescriptorHeap[list_slot(list_word(t0, 0x7a0u))];
    Texture2D<uint4> t0_740 = ResourceDescriptorHeap[list_slot(list_word(t0, 0x740u))];
    Texture2D<float4> t0_8c0 = ResourceDescriptorHeap[list_slot(list_word(t0, 0x8c0u))];
    Texture2D<float4> t0_d80 = ResourceDescriptorHeap[list_slot(list_word(t0, 0xd80u))];
    Texture2D<float4> t0_9c0 = ResourceDescriptorHeap[list_slot(list_word(t0, 0x9c0u))];
    Texture2D<float4> t0_be0 = ResourceDescriptorHeap[list_slot(list_word(t0, 0xbe0u))];
    Texture2D<float4> t0_e20 = ResourceDescriptorHeap[list_slot(list_word(t0, 0xe20u))];
    Texture2D<float4> t0_e80 = ResourceDescriptorHeap[list_slot(list_word(t0, 0xe80u))];
    Texture2D<float4> t0_920 = ResourceDescriptorHeap[list_slot(list_word(t0, 0x920u))];
    Texture2D<float4> t0_6a0 = ResourceDescriptorHeap[list_slot(list_word(t0, 0x6a0u))];
    Texture2D<uint4> t0_700 = ResourceDescriptorHeap[list_slot(list_word(t0, 0x700u))];

    float jitterRad = asfloat(cb1_200.Load(c1_200 + 0x60u));
    uint frameIdx = cb1_200.Load(c1_200 + 0x28u);
    float eyeZ = asfloat(cb1_1e0.Load(c1_1e0 + 0xc8u));
    float v1Const = asfloat(cb0_f60.Load(c0_f60 + 0x74cu));
    uint2 k9d8 = cb0_f60.Load2(c0_f60 + 0x9d8u);
    bool tileMaskOff = (k9d8.x == 0u) || (k9d8.y == 0u);
    float cb930 = asfloat(cb0_f60.Load(c0_f60 + 0x930u));
    bool cb930Valid = (cb930 != -1.0f);
    bool cbB14Valid = (asfloat(cb0_f60.Load(c0_f60 + 0xb14u)) != -1.0f);
    float4 c40 = asfloat(cb1_200.Load4(c1_200 + 0x40u));
    uint2 gridDims = uint2(asuint(c40.x), asuint(c40.y));
    uint cellDiv = asuint(c40.z);

    float fxMax = vpDims.x - 1.0f;
    float fyMax = vpDims.y - 1.0f;
    uint cMinX = cellSpacing * cellX;
    uint cMinY = cellSpacing * cellY;
    uint halfW = uint(0.5f * (min(float(cellSpacing * (cellX + 1u)), fxMax) - float(cMinX)));
    uint halfH = uint(0.5f * (min(float(cellSpacing * (cellY + 1u)), fyMax) - float(cMinY)));
    float2 cellCenter = float2(float(halfW + cMinX), float(halfH + cMinY));
    float2 cellHalf = float2(float(halfW), float(halfH));

    uint probeH67 = frameIdx * 0x915f77f5u + 0x3c6ef35fu;
    uint probeH69 = cellY * 0x915f77f5u + 0x3c6ef35fu;
    uint probeH70 = (probeH69 * probeH67 + cellX * 0x915f77f5u) + 0x3c6ef35fu;
    uint probeH95 = (probeH70 >> 16u) ^ probeH70;

    if (s89 >= 2u) {
        uint wh = gridDims.x * gridDims.y;
        [loop] for (uint kBatch = 1u; kBatch < s89; ++kBatch) {
            uint batchIdx = wh * kBatch + gid;
            if (int(kBatch) < numRays) {
                Candidate cand = eval_candidate(
                    kBatch, 0u, probeH67, probeH69, probeH70, probeH95,
                    fxMax, fyMax, cellCenter, cellHalf, jitterRad,
                    vpDims.x, invVP, probeDepth, probeN,
                    v1Const, cb930, cb930Valid, cbB14Valid, tileMaskOff,
                    cellSpacing, cellSpacingF, eyeZ,
                    r1_080, b1_080, r0_380, b0_380, r0_3e0, b0_3e0,
                    r0_100, b0_100, r0_620, b0_620, r0_500, b0_500,
                    cb0_f40, c0_f40, t0_180, t0_640, t0_ac0, t0_7a0, t0_740,
                    t0_8c0, t0_d80, t0_9c0, t0_be0, t0_e20, t0_e80, t0_920, t0_6a0, t0_700);

                bool accept0 = !skipGrad || (numRays < 1) || !(0.7f < cand.cosN) || !(0.15f > cand.relDepth);
                if (!accept0) {
                    uint trial = 1u;
                    [loop] for (uint r = 0u; r < 4096u; ++r) {
                        cand = eval_candidate(
                            kBatch, trial, probeH67, probeH69, probeH70, probeH95,
                            fxMax, fyMax, cellCenter, cellHalf, jitterRad,
                            vpDims.x, invVP, probeDepth, probeN,
                            v1Const, cb930, cb930Valid, cbB14Valid, tileMaskOff,
                            cellSpacing, cellSpacingF, eyeZ,
                            r1_080, b1_080, r0_380, b0_380, r0_3e0, b0_3e0,
                            r0_100, b0_100, r0_620, b0_620, r0_500, b0_500,
                            cb0_f40, c0_f40, t0_180, t0_640, t0_ac0, t0_7a0, t0_740,
                            t0_8c0, t0_d80, t0_9c0, t0_be0, t0_e20, t0_e80, t0_920, t0_6a0, t0_700);
                        bool exitLoop = (numRays < 2) || !(0.7f < cand.cosN) || !(0.15f > cand.relDepth);
                        numRays -= 1;
                        if (exitLoop)
                            break;
                        trial += 1u;
                    }
                }

                // Emit batch candidate rays (050918..050cd4).
                float3 cT, cB;
                build_basis(cand.normal, cT, cB);
                // The console associates the candidate's T.x as (sgn*N.x*N.x)*inv.
                precise float cSgn = 0.0f <= cand.normal.z ? 1.0f : -1.0f;
                precise float cInv = rcp(cand.normal.z + cSgn);
                cT.x = mad(lmul(lmul(cSgn, cand.normal.x), cand.normal.x), cInv, -1.0f);
                uint cPhiInt = cand.h1 ^ revTid;
                uint cR2Int = cand.h0 & 0xffffu;
                precise float cPhiTurn = mad(float(cPhiInt), asfloat(0x2f800000u), -trunc(lmul(asfloat(0x2f800000u), float(cPhiInt))));
                precise float cR2 = frc1(mad(float(cR2Int), asfloat(0x37800000u), laneR));
                precise float cSr = sqrt(cR2);
                precise float cNd = sqrt(1.0f - cR2);
                precise float cc = lmul(cos_t(cPhiTurn), cSr);
                precise float cs = lmul(sin_t(cPhiTurn), cSr);
                rayDir = float3(
                    mad(cand.normal.x, cNd, mad(cB.x, cs, lmul(cc, cT.x))),
                    mad(cand.normal.y, cNd, mad(cB.y, cs, lmul(cc, cT.y))),
                    mad(cand.normal.z, cNd, mad(cB.z, cs, lmul(cc, cT.z))));
                u1_180[(batchIdx << 7u) + tid] = asfloat(pack_oct_ray(rayDir, numRays == 0)).xxxx;

                bool cZero = ((cand.matFlagWord & 7u) == 3u) || ((cand.matFlagWord & 23u) == 3u);
                if (tid == 0u) {
                    uint er = (numRays > 0) ? (cand.outFlags | 32u) : cand.outFlags;
                    uint w0 = (cand.cx & 0x1fffu) | ((cand.cy & 0x1fffu) << 13u) | (er << 26u);
                    uint w1 = asuint((numRays == 0) ? -1.0f : cand.depth);
                    uint w2 = pack_u8x3(mad(cand.normal, 0.5f, 0.5f) * 255.0f) | (cand.matFlagWord << 24u);
                    u1_140.Store3(min(min(batchIdx, 178956970u) * 12u, 2147483584u) + b1_140, uint3(w0, w1, w2));
                }
                numRays = cZero ? 0 : numRays;
            }
            float4 dead4 = asfloat(0x81ffefffu).xxxx;
            uint baseOff = (batchIdx << 7u) + tid;
            u1_180[baseOff + 32u] = dead4;
            u1_180[baseOff + 64u] = dead4;
            u1_180[baseOff + 96u] = dead4;
        }
    }

    // Write base probe record if numRays >= 1 (050dbc..050e54).
    uint baseFlags = s61_flags;
    if (!(numRays < 1)) {
        baseFlags = s61_flags | 32u;
        if (tid == 0u) {
            uint w0 = (px & 0x1fffu) | ((py & 0x1fffu) << 13u) | (baseFlags << 26u);
            uint w1 = probe.y;
            uint w2 = pack_u8x3(mad(probeN, 0.5f, 0.5f) * 255.0f) | (s60_flags << 24u);
            u1_140.Store3(min(min(gid, 178956970u) * 12u, 2147483584u) + b1_140, uint3(w0, w1, w2));
        }
    }

    // Generate remaining 96 rays (slots 32..127) for base probe (050e68..0514d0).
    bool twoSided = ((baseFlags & 1u) == 1u);
    float fExtra = float(extraRays);
    uint s15_fr = mad24(frameIdx, 0x00c083c5u, 0x3c6ef35fu);
    uint s7_gid = mad24(gid, 0x00c083c5u, 0x3c6ef35fu);
    uint s7_px = mad24(px, 0x00c083c5u, 0x3c6ef35fu);
    uint s7_py = mad24(py, 0x00c083c5u, 0x3c6ef35fu);
    uint s7_p = mad24(s7_py & 0xffffffu, s15_fr, s7_px);

    for (uint s10 = 1u; s10 < 4u; ++s10) {
        uint raySlot = (s10 << 5u) + tid;
        bool gt119 = (raySlot > 0x77u);
        bool backHem = twoSided && gt119;
        bool ltExtra = (float(raySlot - 32u) < fExtra);
        bool doImp = !backHem && ltExtra;
        bool activeRay = ltExtra || backHem;

        if (doImp) {
            uint v5s = mad24(raySlot, 0x00c083c5u, 0x3c6ef35fu);
            uint octWord = 0u;
            if (ldsCnt != 0u) {
                uint h7 = mad24(v5s, s15_fr, s7_gid);
                uint h8 = mad24(h7, s15_fr, v5s);
                uint h9 = mad24(h7, h8, s15_fr);
                h7 ^= (h7 >> 12u);
                h8 ^= (h8 >> 12u);
                h9 ^= (h9 >> 12u);
                uint hFin = mad24(h8, h9, h7) & 0xffffffu;
                precise float totalCdf = asfloat(g_lds[ldsCnt * 2u]);
                precise float target = lmul(totalCdf, lmul(float(hFin), asfloat(0x33800000u)));
                uint found = 0u;
                [loop] for (uint ci = 0u; ci < ldsCnt; ++ci) {
                    if (asfloat(g_lds[2u + ci * 2u]) > target) {
                        octWord = g_lds[3u + ci * 2u];
                        found = 1u;
                        break;
                    }
                }
                if (found == 0u)
                    octWord = 0u;
            }
            uint j7 = mad24(s7_p, v5s, s7_py);
            uint j5 = mad24(s7_p, j7, v5s);
            uint j8 = mad24(j7, j5, s15_fr);
            uint j9 = s7_p ^ (s7_p >> 12u);
            j7 ^= (j7 >> 12u);
            j5 ^= (j5 >> 12u);
            j8 ^= (j8 >> 12u);
            uint rA = mad24(j7, j8, j9);
            uint rB = mad24(rA, j5, j7);
            precise float fA = float(rA & 0xffffffu);
            precise float fB = float(rB & 0xffffffu);
            precise float u0 = mad(f16tof32(octWord), 1.0f, -0.125f);
            precise float v0 = mad(f16tof32(octWord >> 16u), 1.0f, -0.125f);
            u0 = mad(fA, asfloat(0x32800000u), u0);
            v0 = mad(fB, asfloat(0x32800000u), v0);
            u0 = clamp(u0, asfloat(0x3d800000u), asfloat(0x3f700000u));
            v0 = clamp(v0, asfloat(0x3d800000u), asfloat(0x3f700000u));
            u0 = mad(u0, 2.0f, -1.0f);
            v0 = mad(v0, 2.0f, -1.0f);
            precise float ox = (v0 + u0) * 0.5f;
            precise float oy = (u0 - v0) * 0.5f;
            precise float oz = (1.0f - abs(ox)) - abs(oy);
            precise float r1 = 1.0f - abs(oz);
            precise float ang = (r1 != 0.0f)
                ? lmul(asfloat(0x3f490fdbu), mad(abs(oy) - abs(ox), rcp(r1), 1.0f))
                : 0.0f;
            precise float t_ang = mad(ang, asfloat(0x3e22f983u), -trunc(lmul(asfloat(0x3e22f983u), ang)));
            precise float ca = asfloat(asuint(cos_t(t_ang)) & 0x7fffffffu);
            precise float sa = asfloat(asuint(sin_t(t_ang)) & 0x7fffffffu);
            if (0.0f > ox) ca = -ca;
            if (0.0f > oy) sa = -sa;
            precise float rad = lmul(sqrt(mad(-r1, r1, 2.0f)), r1);
            precise float lx = lmul(ca, rad);
            precise float ly = lmul(sa, rad);
            precise float zz = mad(-r1, r1, 1.0f);
            precise float lz = asfloat(asuint(zz) & 0x7fffffffu);
            if (0.0f > oz) lz = -lz;
            rayDir = float3(
                mad(probeN.x, lz, mad(probeB.x, ly, lmul(lx, probeT.x))),
                mad(probeN.y, lz, mad(probeB.y, ly, lmul(lx, probeT.y))),
                mad(probeN.z, lz, mad(probeB.z, ly, lmul(lx, probeT.z))));
        } else if (backHem) {
            uint slotOff = raySlot - 24u;
            precise float hr2 = frc1(mad(asfloat(0x3e000000u), float(slotOff) + 0.5f, probeR));
            uint bp = s52 ^ reversebits(slotOff);
            precise float bPhi = mad(float(bp), asfloat(0x30000000u), -1.0f);
            precise float bU = mad(hr2, 2.0f, -1.0f);
            precise float bRad, bAng;
            if (abs(bU) > abs(bPhi)) {
                bRad = bU;
                bAng = lmul(asfloat(0x3f490fdbu), lmul(bPhi, rcp(bU)));
            } else {
                bRad = bPhi;
                bAng = mad(lmul(bU, rcp(bPhi)), asfloat(0xbf490fdbu), asfloat(0x3fc90fdbu));
            }
            precise float bSc = lmul(asfloat(0x3f36d211u), bRad);
            precise float bt = mad(bAng, asfloat(0x3e22f983u), -trunc(lmul(asfloat(0x3e22f983u), bAng)));
            precise float blx = lmul(bSc, cos_t(bt));
            precise float bly = lmul(bSc, sin_t(bt));
            precise float blz = sqrt(mad(-blx, blx, mad(-bly, bly, 1.0f)));
            rayDir = float3(
                mad(-blz, probeN.x, -mad(bly, probeB.x, lmul(blx, probeT.x))),
                mad(-blz, probeN.y, -mad(bly, probeB.y, lmul(blx, probeT.y))),
                mad(-blz, probeN.z, -mad(bly, probeB.z, lmul(blx, probeT.z))));
        }

        u1_180[(gid << 7u) + raySlot] = asfloat(pack_oct_ray(rayDir, !activeRay)).xxxx;
    }

    if (tid == 0u) {
        uint binX0 = fast_udiv(px, cellDiv);
        uint binY0 = fast_udiv(py, cellDiv);
        uint hB0 = mad24(px, 0x00c083c5u, 0x3c6ef35fu);
        uint hB1 = mad24(py, 0x00c083c5u, 0x3c6ef35fu);
        uint hB2 = mad24(frameIdx, 0x00c083c5u, 0x3c6ef35fu);
        uint hB3 = mad24(hB1 & 0xffffffu, hB2 & 0xffffffu, hB0);
        uint hB4 = mad24(hB3, hB2 & 0xffffffu, hB1);
        uint hB5 = mad24(hB3, hB4, hB2);
        uint v0_h = (mad24(hB4 ^ (hB4 >> 12u), hB5 ^ (hB5 >> 12u), hB3 ^ (hB3 >> 12u))) & 0xffffffu;
        uint v1_h = (mad24(v0_h, hB5 ^ (hB5 >> 12u), hB4 ^ (hB4 >> 12u))) & 0xffffffu;
        precise float j0 = lmul(asfloat(0x33800000u), float(v0_h));
        precise float j1 = lmul(asfloat(0x33800000u), float(v1_h));
        precise float fx = max(0.0f, mad(asfloat(0x3d800000u), float(binX0), -0.5f));
        precise float fy = max(0.0f, mad(asfloat(0x3d800000u), float(binY0), -0.5f));
        int bx = int(fx) + (frac(fx) > j0 ? 1 : 0);
        int by = int(fy) + (frac(fy) > j1 ? 1 : 0);
        uint2 binDims = cb1_200.Load2(c1_200 + 0x90u);
        int cx = med3i(bx, int(binDims.x) - 1);
        int cy = med3i(by, int(binDims.y) - 1);
        uint binIdx = uint(cy) * binDims.x + uint(cx);

        RWBuffer<float4> u1_160 = ResourceDescriptorHeap[list_slot(list_word(t1, 0x160u))];
        u1_160[gid] = asfloat(extraRays | (binIdx << 8u)).xxxx;

        uint e1_1c0 = list_word(t1, 0x1c0u);
        RWByteAddressBuffer u1_1c0 = ResourceDescriptorHeap[raw_slot(e1_1c0)];
        uint b1_1c0 = raw_base(e1_1c0);
        u1_1c0.InterlockedAdd(min(min(binIdx, 536870911u) * 4u, 2147483584u) + b1_1c0, extraRays);
    }
}
