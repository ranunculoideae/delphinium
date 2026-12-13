// 2dc364df5d3278b8, compute (indirect_diffuse_lighting:CS_FinalGather_0_1_1_0), by hand.
//
// Each thread is one pixel of a listed 16x16 tile (all of it, or one checkerboard half when 0x1F8 pairs). A pixel
// with depth whose tile is not masked walks the screen-probe chains of the 2x2 probe cells around its jittered
// probe-grid point (then the nearest cell across x, then across y, while nothing has weight): each probe is
// weighted by normal, plane and depth agreement, a weighted reservoir keeps four and picks one, and the highest
// score is the fallback.
// The kept probes' SH (27 halves) in the pixel's bent normal give the irradiance; it is lit, tinted and written
// as float or R9G9B9E5, followed by a flags word, two octahedral-atlas fetches and a half-resolution 6:5:5 word.
//
// Bindings (README "Bindings"), as the translation's interface: the table entries it reads are user-data words
// (`user data:` below), dword 6 the dispatch part's first group; immediate samplers s0 and s1 (table 0 byte 0xB80).
// Table byte offsets are named where each view is read.
// (`i:t/Other(267)/<b / 4>`: user-data dword i holds the host slot of table t byte b's entry, `Other(268)` the
// byte at which a raw or constant view's bytes begin in the heap view, else 0; `Other(266)` the list word, for
// the raw and constant views the translation has no room for both; the loader checks them.)
//
// Where it departs from the console code, and why the result is the same:
// - The 2x2 cells and the two fallback cells are one loop of six passes over one copy of the chain walk; a chain
//   record's index steps by w * h, which is the console's (w * k) * h + cell modulo 2^32. The four kept probes'
//   SH and the fallback probe's are one loop over one copy of the SH evaluation.
// - The chain walk keeps the translation's cap: at most 4096 records per cell, then the next pass.
// - Floats: each console v_mad/v_mac is a product then a sum, each v_fma/v_fmac a mad(), every value precise;
//   every v_mul_legacy (and v_fma_legacy) is exact, lmul: 0 times anything, an infinity or a NaN included, is +0;
//   a product is plain only where the legacy one cannot differ but for a zero's sign: a square, a factor that
//   is a finite non-zero constant or is finite and never 0 for every input (8 >> mip, 0.5 + a 13-bit
//   field, max(0.5, finite), rcp(1 + 0.8 * a facing count), the sign +-1), or two factors finite for every
//   input (a decoded octahedral normal and its rsqrt; a record's normal (byte / 127.5 - 1, never 0) and its
//   rsqrt). The console's v_mul_f32 (u, v, the probe-grid point, the noise bytes, the jitter, e1 and the
//   tanh ratio) and v_mad_f32 (the jittered point) are plain.
// - Byte offsets keep the translation's clamps: chain and probe indices come from memory and are not small.
// - The console's readfirstlane of 2 * pixel scale and of 1 / depth range is dropped: both are uniform loads.
// - The cleared output's view and the depth view (0xAC0 or 0xBC0, its sign bit kept or cleared) are selected
//   before their list dword is read (one read, the same view); the two clearing exits are one.
// - fma(1.33333337, -x, 1) is written fma(-1.33333337, x, 1): the same value.
// - The picked probe's dword 8 and its decoded normal frame are computed once for both atlas fetches.
#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; }
ByteAddressBuffer table_lists : register(t252, space1);
// A table's list word for the entry at byte b (the user data's table dword), and, as the host makes slot words,
// its view's slot and first byte: the heap view's where bit 31 says its bytes lie there.
uint list_word(uint table, uint b) { return table_lists.Load(((table + b) >> 5u) << 2u); }
uint list_slot(uint e) { return (e >> 31u) != 0u ? HEAP_VIEW_SLOT : e; }
uint list_at(uint e) { return (e >> 31u) != 0u ? e << 4u : 0u; }
ByteAddressBuffer shifts : register(t253, space1);
SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);

uint view(uint e) { return min(e, NULL_SLOT); }
uint raw_slot(uint e) { return (e >> 31) != 0 ? HEAP_VIEW_SLOT : view(e); }
uint raw_base(uint e) { return select((e >> 31) != 0, e << 4, shifts.Load(view(e) * 4)); }
uint cbv_base(uint e) { return (e >> 31) != 0 ? e << 4 : 0; }
// Of a view whose host slot and heap-view byte are user data: a raw view's first byte, with its view's shift.
uint raw_at(uint slot, uint at) { return at + shifts.Load(slot << 2); }
uint mad24(uint a, uint b, uint c) { return (a & 0xffffff) * (b & 0xffffff) + c; }
// v_mul_legacy_f32: 0 times anything, an infinity or a NaN included, is +0 (min of |a| and |b|: a NaN's is the other's).
float lmul(float a, float b) { return min(abs(a), abs(b)) == 0.0f ? 0.0f : a * b; }

// A record's normal byte as a signed value; a colour channel as a byte.
float snorm8(uint b) { precise float r = mad(0.00784313772f, float(b & 255), -1.0f); return r; }
uint unorm8(float c) { precise float r = 255.0f * c; return uint(r); }
float vlen(float3 v) { precise float r = sqrt(mad(v.z, v.z, mad(v.x, v.x, v.y * v.y))); return r; }
// The console's med3(v, 0, hi) on integers (hi may be -1).
int med3i(int v, int hi) { return max(min(v, 0), min(max(v, 0), hi)); }
// The flat 24-bit unit normal at 12 bits per axis (bytes 0..2 of a colour), folded below the equator.
float octa24(float4 c, out float3 o)
{
    uint lo = (unorm8(c.y) << 8) | unorm8(c.x);
    precise float a = mad(0.000488400517f, float(lo & 4095), -1.0f);
    precise float b = mad(0.000488400517f, float((((unorm8(c.z) << 16) | lo) >> 12) & 4095), -1.0f);
    precise float z = (1.0f - abs(a)) - abs(b);
    precise float f = saturate(-z);
    precise float x = ((0.0f <= a) ? -f : f) + a;
    precise float y = ((0.0f <= b) ? -f : f) + b;
    o = float3(x, y, z);
    precise float r = rsqrt(mad(z, z, mad(x, x, y * y)));
    return r;
}

// No depth or a masked tile: zeros to the float (table 1 byte 0x1C0) or packed (0x1E0) output, as 0x2C selects.
void clear(ByteAddressBuffer cb3, uint c3, uint2 p)
{
    uint sel = cb3.Load(c3 + 0x2c);
    RWTexture2D<float4> o = ResourceDescriptorHeap[sel == 0 ? list_slot(list_word(ud[1].y, 0x1c0u)) : list_slot(list_word(ud[1].y, 0x1e0u))];
    o[p] = (float4)0;
}

float lo16(uint d) { return f16tof32(d); }
float hi16(uint d) { return f16tof32(d >> 16); }
// Probe i's SH (table 0 byte 0x420, raw, 56 bytes: 27 halves) against the basis ka (1, y, z, xz), kb (x, xy,
// x2 - y2, yz), k8 (3z2 - 1), in the console's order per channel, each clamped at 0.
float3 sh_eval(ByteAddressBuffer b, uint base, uint i, float4 ka, float4 kb, float k8)
{
    uint o = min(i, 38347922u) * 56;
    uint4 d0 = b.Load4(min(o, 2147483584u) + base);
    uint4 d1 = b.Load4(min(o + 16, 2147483584u) + base);
    uint4 d2 = b.Load4(min(o + 32, 2147483584u) + base);
    uint2 d3 = b.Load2(min(o + 48, 2147483584u) + base);
    precise float r = mad(lo16(d0.x), ka.x, 0.0f);
    r = mad(hi16(d0.y), kb.x, r);
    r = mad(lo16(d0.z), ka.y, r);
    r = mad(lo16(d1.x), ka.z, r);
    r = mad(lo16(d1.z), ka.w, r);
    r = mad(hi16(d1.w), kb.z, r);
    r = mad(lo16(d2.x), kb.w, r);
    r = mad(lo16(d2.z), kb.y, r);
    r = mad(lo16(d3.x), k8, r);
    precise float g = mad(hi16(d0.x), ka.x, 0.0f);
    g = mad(hi16(d0.z), ka.y, g);
    g = mad(hi16(d0.w), kb.x, g);
    g = mad(hi16(d1.x), ka.z, g);
    g = mad(hi16(d1.z), ka.w, g);
    g = mad(hi16(d2.x), kb.w, g);
    g = mad(hi16(d2.y), kb.z, g);
    g = mad(hi16(d2.z), kb.y, g);
    g = mad(hi16(d3.x), k8, g);
    precise float u = mad(lo16(d0.y), ka.x, 0.0f);
    u = mad(lo16(d0.w), ka.y, u);
    u = mad(lo16(d1.y), ka.z, u);
    u = mad(hi16(d1.y), kb.x, u);
    u = mad(lo16(d1.w), ka.w, u);
    u = mad(lo16(d2.y), kb.w, u);
    u = mad(lo16(d2.w), kb.y, u);
    u = mad(hi16(d2.w), kb.z, u);
    u = mad(lo16(d3.y), k8, u);
    precise float3 c = float3(max(0.0f, r), max(0.0f, g), max(0.0f, u));
    return c;
}

// The octahedral point of a direction with components (p, q, c) in a probe's frame: (U, W), signed as p and q.
float2 oct_uw(float p, float q, float c)
{
    precise float ap = abs(p), aq = abs(q);
    precise float t = lmul(min(ap, aq), rcp(5.42101086e-20f + max(ap, aq)));
    precise float a = mad(mad(mad(t, -0.0251390971f, 0.0419038832f), t, 0.08817707f), t, -0.247333735f);
    precise float b = mad(mad(a, t, 0.00615720171f), t, 0.636226535f);
    precise float g = select(ap < aq, mad(-b, t, 0.999995947f), mad(b, t, 4.06758545e-06f));
    precise float s = sqrt(1.0f - abs(c));
    precise float h = mad(s, -g, s);
    precise float u = select(0.0f > c, mad(-g, s, 1.0f), h);
    precise float w = select(0.0f > c, 1.0f - h, lmul(g, s));
    return asfloat(uint2(asuint(u) ^ (asuint(p) & 0x80000000u), asuint(w) ^ (asuint(q) & 0x80000000u)));
}

// Two mips of the octahedral atlas (table 0 byte 0x9E0) at (U, W) in the cell at (lo, hi), blended by the mip
// fraction of m.
float3 oct_fetch(Texture2D<float4> t, float2 scl, float lo, float hi, float2 uw, float m)
{
    precise float s = mad(uw.y + uw.x, 0.5f, 0.5f), d = mad(uw.x - uw.y, 0.5f, 0.5f);
    precise float l0 = min(3.0f, floor(m));
    precise float l1 = min(3.0f, 1.0f + l0);
    precise float n0 = float(8u >> (uint(l0) & 31)), n1 = float(8u >> (uint(l1) & 31));
    precise float h0 = -0.5f + n0, h1 = -0.5f + n1;
    precise float ax = mad(8.0f * clamp(s * n0, 0.5f, h0), rcp(n0), lo);
    precise float ay = mad(8.0f * clamp(d * n0, 0.5f, h0), rcp(n0), hi);
    precise float bx = mad(8.0f * clamp(s * n1, 0.5f, h1), rcp(n1), lo);
    precise float by = mad(8.0f * clamp(d * n1, 0.5f, h1), rcp(n1), hi);
    precise float au = lmul(scl.x, ax), av = lmul(scl.y, ay);
    precise float bu = lmul(scl.x, bx), bv = lmul(scl.y, by);
    float3 A = t.SampleLevel(s0, float2(au, av), l0).xyz;
    float3 B = t.SampleLevel(s0, float2(bu, bv), l1).xyz;
    precise float f = frac(m);
    f = f >= 1.0f ? 0.99999994f : f;
    precise float3 r = mad(B - A, float3(f, f, f), A);
    return r;
}

[numthreads(8, 4, 1)]
void main(uint3 group : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint gid = group.x + ud[1].z;

    // The pass constants (table 1 byte 0x240, CBV): 0x1F4 the chain length, 0x1F8 the checkerboard pairing.
    ByteAddressBuffer cb3 = ResourceDescriptorHeap[list_slot(list_word(ud[1].y, 0x240u))];
    uint c3 = list_at(list_word(ud[1].y, 0x240u));
    uint4 k1f0 = cb3.Load4(c3 + 0x1f0);
    bool pair = k1f0.z != 0;
    // The tile's corner (table 1 byte 0x20, typed): x in the low half, y in the high half.
    Buffer<float4> tiles = ResourceDescriptorHeap[list_slot(list_word(ud[1].y, 0x20u))];
    uint tile = WaveReadLaneFirst(asuint(tiles[gid >> (pair ? 2u : 3u)].x));
    uint lx = ((gid << 3) & 8) + tid.x, ly = (((pair ? 2u : 6u) & gid) << 1) + tid.y;
    uint x = (tile & 0xffff) + lx;
    uint y = pair ? ((x & 1) + (tile >> 16)) + (ly << 1) : (tile >> 16) + ly;
    float4 k10 = asfloat(cb3.Load4(c3 + 0x10));
    precise float fx = float(x), fy = float(y);
    precise float xl = k10.x + -1.0f, yl = k10.y + -1.0f;
    if (or(yl < fy, xl < fx))
        return;
    Texture2D<float4> depth = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0xac0u))];
    bool dead = 0.0f == depth.Load(int3(x, y, 0)).x;
    precise float u = saturate((0.5f + fx) * k10.z), v = saturate((0.5f + fy) * k10.w);
    // The tile mask (table 0 byte 0x700, 16x16 pixels), when table 0's constants (byte 0xF60, CBV) enable it.
    ByteAddressBuffer cb11 = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0xf60u))];
    uint c11 = list_at(list_word(ud[1].x, 0xf60u));
    uint2 k9d8 = cb11.Load2(c11 + 0x9d8);
    if (and(k9d8.y != 0, k9d8.x != 0)) {
        Texture2D<uint4> tmask = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x700u))];
        dead = or(dead, tmask.Load(int3(x >> 4, y >> 4, 0)).x != 0);
    }
    if (dead) {
        clear(cb3, c3, uint2(x, y));
        return;
    }

    // The depth at a pixel: table 0 byte 0xAC0, or with 0x144 bit 0 set the absolute of byte 0xBC0.
    bool first = (cb3.Load(c3 + 0x144) & 1) == 0;
    Texture2D<float4> dsel = ResourceDescriptorHeap[first ? list_slot(list_word(ud[1].x, 0xac0u)) : list_slot(list_word(ud[1].x, 0xbc0u))];
    uint dmask = first ? ~0u : 0x7fffffffu;
    // The view constants (table 1 byte 0x60, raw): probe-grid scales (0x44), the pixel-to-view rows, depth.
    ByteAddressBuffer vcs = ResourceDescriptorHeap[list_slot(list_word(ud[1].y, 0x60u))];
    uint vb = raw_at(list_slot(list_word(ud[1].y, 0x60u)), list_at(list_word(ud[1].y, 0x60u)));
    float4 v44 = asfloat(vcs.Load4(vb + 0x44));
    float4 v08 = asfloat(vcs.Load4(vb + 0x08));
    float4 v18 = asfloat(vcs.Load4(vb + 0x18));
    float3 v28 = asfloat(vcs.Load3(vb + 0x28));
    precise float sy = v44.y * v, sx = v44.x * u;
    uint iy = uint(sy), ix = uint(sx);
    precise float sx2 = v44.z + v44.z, nsy2 = -(v44.w + v44.w);
    precise float ndy = mad(nsy2, 0.5f + float(iy), 1.0f), ndx = mad(sx2, 0.5f + float(ix), -1.0f);
    precise float3 ray = float3(mad(v08.z, ndx, mad(v08.w, ndy, v18.x)), mad(v18.y, ndx, mad(v18.z, ndy, v18.w)),
                                mad(v28.x, ndx, mad(ndy, v28.y, v28.z)));
    precise float d0 = asfloat(asuint(dsel.Load(int3(ix, iy, 0)).x) & dmask);
    uint4 k20 = cb3.Load4(c3 + 0x20);
    precise float vy1 = v08.y + 1.0f;
    float jit = asfloat(cb3.Load(c3 + 0x68));
    Texture2D<float4> tgb = ResourceDescriptorHeap[list_slot(list_word(ud[1].y, 0xa0u))];   // byte 0xA0
    float4 gb = tgb.Load(int3(x, y, 0));
    uint e = list_word(ud[1].y, 0x220u);                                                  // byte 0x220, CBV (a list word)
    ByteAddressBuffer cb0 = ResourceDescriptorHeap[raw_slot(e)];
    uint c0 = cbv_base(e);
    float3 eye = asfloat(cb0.Load3(c0 + 0xc0));
    e = list_word(ud[1].x, 0x3e0u);                                                       // byte 0x3E0, raw
    ByteAddressBuffer r3 = ResourceDescriptorHeap[raw_slot(e)];
    uint b3 = raw_base(e);
    float2 r6ec = asfloat(r3.Load2(b3 + 0x6ec));
    float4 r6dc = asfloat(r3.Load4(b3 + 0x6dc));
    float r6d0 = asfloat(r3.Load(b3 + 0x6d0));
    Texture2D<uint4> t740 = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x740u))];
    bool flagA = ((t740.Load(int3(ix, iy, 0)).y >> 3) & 1) == 1;
    e = list_word(ud[1].x, 0x380u);                                                       // byte 0x380, raw
    ByteAddressBuffer r8 = ResourceDescriptorHeap[raw_slot(e)];
    uint b8 = raw_base(e);
    float r7c4 = asfloat(r8.Load(b8 + 0x7c4));
    uint3 grid = r8.Load3(b8 + 0x704);
    float4 r798 = asfloat(r8.Load4(b8 + 0x798));
    float3 r7a8 = asfloat(r8.Load3(b8 + 0x7a8)), r7b4 = asfloat(r8.Load3(b8 + 0x7b4));
    // Blue noise (table 0 byte 0x600, typed): 128x128 per frame, 8 frames.
    Buffer<float4> noiseb = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x600u))];
    uint noise = asuint(noiseb[((y << 7) & 0x3f80) | (x & 127) | ((k20.z << 14) & 0x1c000)].x);

    precise float lin = lmul(v08.x, rcp(vy1 - d0));
    precise float dvy = mad(lin, ray.y, -eye.y), dvx = mad(lin, ray.x, -eye.x);
    precise float Py = lmul(lin, ray.y), Px = lmul(lin, ray.x), Pz = lmul(lin, ray.z);
    precise float linz = mad(lin, ray.z, -eye.z);
    precise float su = mad(r6dc.y, dvx, r6ec.x), sv = mad(r6dc.z, dvy, r6ec.y);
    Texture2D<float4> t680 = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x680u))];
    Texture2D<float4> td60 = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0xd60u))];
    float s680 = t680.SampleLevel(s0, float2(su, sv), 0).x;
    float sd60 = td60.SampleLevel(s0, float2(su, sv), 0).x;

    // The pixel's normal N (table 1 byte 0xA0) and roughness.
    float3 o;
    precise float on = octa24(gb, o);
    precise float3 N = float3(o.x * on, o.y * on, on * o.z);
    precise float a467 = 0.00787401572f * float(127 & unorm8(gb.w));
    precise float rough = max(0.001f, a467 * a467);
    // The jittered probe-grid point.
    precise float nr1 = jit * (((0.00390625f * (0.5f + float((noise >> 8) & 255))) * 2.0f) + -1.0f);
    precise float nr0 = jit * (((0.00390625f * (0.5f + float(noise & 255))) * 2.0f) + -1.0f);
    precise float nzf = 0.00390625f * (0.5f + float((noise >> 16) & 255));
    uint nz = asuint(nzf);
    precise float fz = float(grid.z);
    precise float pyf = (fz * nr1) + sy, pxf = (fz * nr0) + sx;
    uint pyi = uint(pyf), pxi = uint(pxf);
    // The tint.
    precise float flagF = flagA ? 1.0f : 0.0f;
    precise float tw = max(0.0f, (1.0f - flagF) - saturate(mad(lin, r798.x, r798.y)));
    precise float3 tint0 = mad(r7b4 - r7a8, float3(tw, tw, tw), r7a8);
    precise float rw = rcp(r798.z);
    precise float rwp = (asuint(rw) & 0x7fffffffu) == 0x7f800000u ? asfloat(0x7f800000u) : rw;
    precise float a531 = mad(-r798.z, sd60, mad(-(r6dc.x - r6d0), s680, linz - r6d0) - r7c4);
    precise float a539 = saturate(lmul(rwp, a531)), k548 = saturate(lmul(sd60, r798.w));
    precise float3 tint = mad(mad(1.0f - tint0, float3(a539, a539, a539), -1.0f + tint0), float3(k548, k548, k548),
                              float3(1.0f, 1.0f, 1.0f));
    // The view direction V.
    precise float rv = rsqrt(mad(ray.z, ray.z, mad(ray.x, ray.x, ray.y * ray.y)));
    precise float3 V = float3(lmul(rv, ray.x), lmul(rv, ray.y), lmul(rv, ray.z));
    // The plane distance at the jittered pixel sets how far the jitter reaches.
    precise float ndy2 = mad(nsy2, 0.5f + float(pyi), 1.0f), ndx2 = mad(sx2, 0.5f + float(pxi), -1.0f);
    precise float3 ray2 = float3(mad(v08.z, ndx2, mad(v08.w, ndy2, v18.x)), mad(v18.y, ndx2, mad(v18.z, ndy2, v18.w)),
                                 mad(v28.x, ndx2, mad(ndy2, v28.y, v28.z)));
    precise float d1 = asfloat(asuint(dsel.Load(int3(pxi, pyi, 0)).x) & dmask);
    precise float a620 = mad(-Pz, N.z, -mad(Px, N.x, lmul(Py, N.y)));
    precise float lin2 = lmul(v08.x, rcp(vy1 - d1));
    precise float rfz = rcp(fz);
    precise float a632 = mad(lmul(lin2, ray2.x), N.x, mad(lmul(lin2, ray2.y), N.y, mad(lmul(lin2, ray2.z), N.z, a620)));
    precise float ilin = rcp(lin);
    precise float a648 = lmul(abs(a632), ilin);
    precise float a652 = mad(exp2(-10000.0f * (a648 * a648)), 0.75f, 0.25f);
    precise float cy = mad(a652, nr1, lmul(sy, rfz)), cx = mad(a652, nr0, lmul(sx, rfz));

    // The probe chains (table 0 byte 0x460, raw, 12 bytes): pixel (2 x 13 bits, bit 31 set while the chain goes
    // on), depth (negative: none), normal (3 bytes). Cell (row, col)'s k-th record is (w * k) * h + w * row + col.
    e = list_word(ud[1].x, 0x460u);
    ByteAddressBuffer recs = ResourceDescriptorHeap[raw_slot(e)];
    uint rb = raw_base(e);
    int gw = int(grid.x), gh = int(grid.y);
    precise float fw = float(grid.x), fh = float(grid.y);
    precise float cy0 = -0.5f + cy, cx0 = -0.5f + cx;
    precise float dy = (0.5f - cy) + floor(cy), dx = (0.5f - cx) + floor(cx);
    int rowA = int(cy0), colA = int(cx0), row0 = int(cy), col0 = int(cx);
    int rowB = ((dy < 0.0f ? -1 : 0) + row0) + (dy > 0.0f ? 1 : 0);
    int colB = ((dx < 0.0f ? -1 : 0) + col0) + (dx > 0.0f ? 1 : 0);
    precise float ilin5 = rcp(max(9.99999975e-06f, lin));
    int kmax = min(int(k1f0.y), 4096);
    uint wh = grid.x * grid.y;
    precise float W0 = 0.0f, W1 = 0.0f, W2 = 0.0f, W3 = 0.0f, maxw = 0.0f, sum = 0.0f;
    uint I0 = ~0u, I1 = ~0u, I2 = ~0u, I3 = ~0u, best = ~0u, single = ~0u;
    [loop] for (uint p = 0; p < 6; p++) {
        if (and(p >= 4, sum != 0.0f))
            break;
        int row = p < 4 ? rowA + int(p & 1) : p == 4 ? row0 : rowB;
        int col = p < 4 ? colA + int(p >> 1) : p == 4 ? colB : col0;
        uint idx = uint(gw * med3i(row, gh - 1) + med3i(col, gw - 1));
        [loop] for (int k = 0; k < kmax; k++, idx += wh) {
            uint3 rec = recs.Load3(min(min(idx, 178956970u) * 12, 2147483584u) + rb);
            precise float rd = asfloat(rec.y);
            if (0.0f > rd)
                break;
            precise float rny = snorm8(rec.z >> 8), rnx = snorm8(rec.z), rnz = snorm8(rec.z >> 16);
            precise float qy = v44.w * (0.5f + float((rec.x >> 13) & 8191));
            precise float qx = v44.z * (0.5f + float(rec.x & 8191));
            precise float ndyr = mad(qy, -2.0f, 1.0f), ndxr = mad(qx, 2.0f, -1.0f);
            precise float rinv = rsqrt(mad(rnz, rnz, mad(rnx, rnx, rny * rny)));
            precise float ady = abs(mad(fh, qy, -cy)), adx = abs(mad(fw, qx, -cx));
            precise float a811 = mad(lmul(mad(v18.y, ndxr, mad(v18.z, ndyr, v18.w)), rd), N.y,
                                     mad(lmul(mad(v28.x, ndxr, mad(ndyr, v28.y, v28.z)), rd), N.z, a620));
            precise float a816 = exp2(-2.88539004f * mad(adx, adx, ady * ady));
            precise float a817 = mad(rnz * rinv, N.z, mad(rinv * rnx, N.x, (rinv * rny) * N.y));
            precise float a818 = abs(mad(lmul(mad(v08.z, ndxr, mad(v08.w, ndyr, v18.x)), rd), N.x, a811));
            precise float a822 = lmul(a818, ilin);
            precise float a823 = max(0.0f, a817);
            precise float a826 = abs(rd - lin);
            precise float a830 = rcp(a826 + 1.0f);
            precise float a835 = lmul(a823 * a823, a816);
            precise float a841 = exp2(-500000.0f * (a822 * a822));
            precise float score = max(0.5f, a823) * a830;
            precise float w = lmul(lmul(a835, a841), saturate(mad(-1.33333337f, lmul(a826, ilin5), 1.0f)));
            if (score > maxw)
                best = idx;
            maxw = max(score, maxw);
            if (0.0f < w) {
                // The reservoir: the key r^(1/w) replaces the lightest of the four kept; r < w / sum picks one.
                bool c1 = W1 < W0;
                precise float m01 = c1 ? W1 : W0;
                bool c2 = W2 < m01;
                precise float m012 = c2 ? W2 : m01;
                bool c3 = W3 < m012;
                precise float mn = c3 ? W3 : m012;
                precise float sum2 = w + sum;
                uint h = mad24(idx + nz, 0xc083c5u, 0x3c6ef35fu);
                h = mad24((h >> 12) ^ h, 0xc083c5u, 0x4cdf5a75u);
                h = mad24((h >> 12) ^ h, 0xc083c5u, 0x61c88639u);
                precise float r = 5.96046448e-08f * float((h & 0xffffff) ^ (h >> 12));
                precise float key = exp2(lmul(log2(r), rcp(w)));
                bool rep = key > mn;
                bool p3 = and(rep, c3), p2 = and(rep, and(!c3, c2));
                bool p1 = and(rep, and(!or(c3, c2), c1)), p0 = and(rep, !or(or(c3, c2), c1));
                W3 = select(p3, w, W3); I3 = select(p3, idx, I3);
                W2 = select(p2, w, W2); I2 = select(p2, idx, I2);
                W1 = select(p1, w, W1); I1 = select(p1, idx, I1);
                W0 = select(p0, w, W0); I0 = select(p0, idx, I0);
                precise float share = lmul(w, rcp(sum2));
                if (r < share)
                    single = idx;
                sum = sum2;
            }
            if ((int)rec.x >= 0)
                break;
        }
    }
    uint pick = single != ~0u ? single : best;

    // The bent normal: the pixel's and its four neighbours' normals (table 0 byte 0xC80) that face N, at 0.8.
    Texture2D<float4> tn = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0xc80u))];
    float3 two = float3(2.0f, 2.0f, 2.0f), m1 = float3(-1.0f, -1.0f, -1.0f);
    precise float3 nE = mad(tn.Load(int3(x + 1, y, 0)).xyz, two, m1);
    precise float3 nW = mad(tn.Load(int3(x - 1, y, 0)).xyz, two, m1);
    precise float3 nS = mad(tn.Load(int3(x, y + 1, 0)).xyz, two, m1);
    precise float3 nN = mad(tn.Load(int3(x, y - 1, 0)).xyz, two, m1);
    precise float3 nC = mad(tn.Load(int3(x, y, 0)).xyz, two, m1);
    precise float fE = 0.0f < mad(N.z, nE.z, mad(N.x, nE.x, lmul(N.y, nE.y))) ? 1.0f : 0.0f;
    precise float fW = 0.0f < mad(N.z, nW.z, mad(N.x, nW.x, lmul(N.y, nW.y))) ? 1.0f : 0.0f;
    precise float fS = 0.0f < mad(N.z, nS.z, mad(N.x, nS.x, lmul(N.y, nS.y))) ? 1.0f : 0.0f;
    precise float fN = 0.0f < mad(N.z, nN.z, mad(N.x, nN.x, lmul(N.y, nN.y))) ? 1.0f : 0.0f;
    precise float wE = 0.8f * fE, wW = 0.8f * fW, wS = 0.8f * fS, wN = 0.8f * fN;
    precise float inv = rcp(mad(0.8f, fN, mad(0.8f, fS, mad(0.8f, fW, mad(0.8f, fE, 1.0f)))));
    precise float3 Bs = mad(float3(wN, wN, wN), nN, mad(float3(wS, wS, wS), nS,
                            mad(float3(wW, wW, wW), nW, mad(float3(wE, wE, wE), nE, nC))));
    precise float Ls = mad(wN, vlen(nN), mad(wS, vlen(nS), mad(wW, vlen(nW), mad(wE, vlen(nE), vlen(nC)))));
    precise float ax = Bs.x * inv, ay = Bs.y * inv, az = Bs.z * inv, aL = Ls * inv;
    precise float rB = rsqrt(mad(az, az, mad(ax, ax, ay * ay)));
    precise float By = lmul(lmul(aL, ay), rB), Bx = lmul(lmul(aL, ax), rB), Bz = lmul(lmul(aL, az), rB);
    precise float lenB = sqrt(mad(Bz, Bz, mad(Bx, Bx, By * By)));
    // A short bent normal bends the SH direction from N towards it and narrows the lobe (cosine cosc).
    precise float3 dir = N;
    precise float cosc = -1.0f, pw = lenB;
    if (1.0f > lenB) {
        precise float vy = asfloat(cb0.Load(c0 + 0x54));
        precise float a1771 = saturate(lmul(lmul(v44.y, 0.05f * vy), ilin));
        precise float kexp = asfloat(select(flagA, cb3.Load(c3 + 0xe4), k1f0.w));
        precise float ke0 = asfloat(cb3.Load(c3 + 0xe0));
        pw = exp2(lmul(mad(kexp - ke0, a1771, ke0), log2(lenB)));
        precise float bend = mad(asfloat(cb3.Load(c3 + 0xdc)), -1.0f + pw, 1.0f);
        if (0.0f < bend) {
            precise float ipw = rcp(pw);
            precise float tx = mad(mad(ipw, -Bx, N.x), bend, lmul(Bx, ipw));
            precise float ty = mad(mad(ipw, -By, N.y), bend, lmul(By, ipw));
            precise float tz = mad(mad(ipw, -Bz, N.z), bend, lmul(Bz, ipw));
            precise float rt = rsqrt(mad(tz, tz, mad(tx, tx, ty * ty)));
            dir = float3(lmul(rt, tx), lmul(ty, rt), lmul(tz, rt));
        }
        cosc = saturate(1.0f - bend);
    }
    precise float X = dir.x, Y = dir.y, Z = dir.z;
    precise float cc = cosc * cosc, omc = mad(-cosc, cosc, 1.0f);
    precise float k1871 = 0.488602519f * mad(-cc, cosc, 1.0f);
    precise float k1875 = mad(3.0f, mad(-cc, cc, 1.0f), -(omc + omc));
    precise float k1876 = 0.858085513f * X;
    precise float z2 = Z == 0.0f ? 0.0f : 2.09439516f * Z;
    precise float4 ka = float4(0.886227012f * omc, lmul(2.09439516f * Y, k1871), lmul(z2, k1871), lmul(lmul(k1876, Z), k1875));
    precise float4 kb = float4(lmul(2.09439516f * X, k1871), lmul(lmul(k1876, Y), k1875),
                               lmul(0.429042757f * mad(X, X, -(Y * Y)), k1875), lmul(lmul(0.858085513f * Y, Z), k1875));
    precise float k8 = lmul(mad(Z * Z, 0.743123889f, -0.247707963f), k1875);

    // The kept probes' SH, weighted, with a square root above 1; with no weight, the picked probe's alone.
    e = list_word(ud[1].x, 0x420u);
    ByteAddressBuffer shs = ResourceDescriptorHeap[raw_slot(e)];
    uint shb = raw_base(e);
    precise float wsum = 0.0f;
    precise float3 acc = float3(0.0f, 0.0f, 0.0f), fb = float3(0.0f, 0.0f, 0.0f);
    [loop] for (uint s = 0; s < 5; s++) {
        // Slot s, the slots rotated down one each pass (the picked probe after the four).
        uint i = I0;
        precise float ws = W0;
        I0 = I1; I1 = I2; I2 = I3; I3 = pick;
        W0 = W1; W1 = W2; W2 = W3;
        if (s == 4) {
            if (0.0f < wsum)
                break;
        } else if (or(!(0.0f < ws), i == ~0u))
            continue;
        precise float3 c = sh_eval(shs, shb, i, ka, kb, k8);
        if (s == 4) {
            fb = c;
            break;
        }
        wsum = ws + wsum;
        acc = mad(select(1.0f < c, sqrt(c), c), float3(ws, ws, ws), acc);
    }
    // The exposure (table 0 byte 0x2E0, raw): dword 0 for the SH, dword 1 for the result.
    e = list_word(ud[1].x, 0x2e0u);
    ByteAddressBuffer exb = ResourceDescriptorHeap[raw_slot(e)];
    uint eb = raw_base(e);
    precise float ex0 = asfloat(exb.Load(eb)), ex1 = asfloat(exb.Load(eb + 4));
    precise float3 shv = fb;
    if (0.0f < wsum) {
        precise float iw = rcp(wsum);
        precise float3 a = float3(lmul(acc.x, iw), lmul(acc.y, iw), lmul(acc.z, iw));
        shv = select(1.0f < a, a * a, a);
    }
    precise float3 R0 = 0.318309873f * shv;
    precise float3 R = float3(lmul(ex0, R0.x), lmul(ex0, R0.y), lmul(ex0, R0.z));

    // Sky and the lighting at the pixel (table 0 byte 0xB80 through s1), faded at the light's edge.
    precise float r744 = asfloat(r8.Load(b8 + 0x744));
    float4 k1a0 = asfloat(cb3.Load4(c3 + 0x1a0));
    float k1d8 = asfloat(cb3.Load(c3 + 0x1d8));
    float3 r7e0 = asfloat(r8.Load3(b8 + 0x7e0));
    precise float a2428 = saturate(mad(lin, k1a0.x, k1a0.y));
    precise float a2435 = mad(k1d8, saturate(mad(lin, k1a0.z, k1a0.w)) - a2428, a2428);
    precise float a2441 = lmul(a2435, flagF);
    precise float3 L = float3(mad(r7e0.x, a2441, R.x), mad(r7e0.y, a2441, R.y), mad(r7e0.z, a2441, R.z));
    if (!(r744 <= 0.0f)) {
        float2 k1b0 = asfloat(cb3.Load2(c3 + 0x1b0));
        precise float r74c = asfloat(r8.Load(b8 + 0x74c));
        float k8ac = asfloat(cb11.Load(c11 + 0x8ac));
        float4 k8b0 = asfloat(cb11.Load4(c11 + 0x8b0));
        float4 k8d0 = asfloat(cb11.Load4(c11 + 0x8d0));
        float3 kb44 = asfloat(cb11.Load3(c11 + 0xb44));
        float3 r4fc = asfloat(r3.Load3(b3 + 0x4fc));
        precise float a2483 = exp2(lmul(r74c, log2(saturate(mad(linz, k1b0.x, k1b0.y)))));
        precise float a2492 = 0.1f - N.z;
        precise float lu = mad(k8b0.z, dvx, k8b0.x), lv = mad(k8b0.w, dvy, k8b0.y);
        precise float ll = lmul(k8ac, saturate(1.0f - a2483));
        Texture2D<float4> tb80 = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0xb80u))];
        float3 sb = tb80.SampleLevel(s1, float2(lu, lv), ll).xyz;
        precise float a2518 = lmul(r744, lmul(a2435, pw));
        precise float a2523 = mad(saturate(1.0f - a2492), a2483, saturate(a2492));
        precise float lz = lmul(lmul(r4fc.z, mad(sb.z, a2518, kb44.z)), a2523);
        precise float ly2 = lmul(lmul(r4fc.y, mad(sb.y, a2518, kb44.y)), a2523);
        precise float lx2 = lmul(lmul(r4fc.x, mad(sb.x, a2518, kb44.x)), a2523);
        precise float fall = 1.0f;
        if (k8d0.z != -1.0f) {
            precise float ey = dvy - k8d0.y, ex = dvx - k8d0.x;
            precise float a2547 = mad(k8d0.z, sqrt(mad(ex, ex, ey * ey)), -k8d0.w);
            precise float a2553 = saturate(lmul(a2547, rcp(1.0f - k8d0.w)));
            fall = mad(a2553 * a2553, (-2.0f * a2553) + 3.0f, 9.99999975e-05f);
        }
        L = float3(mad(lx2, fall, L.x), mad(ly2, fall, L.y), mad(lz, fall, L.z));
    }
    precise float3 res = float3(lmul(ex1, lmul(L.x, tint.x)), lmul(ex1, lmul(L.y, tint.y)), lmul(ex1, lmul(L.z, tint.z)));
    if (k20.w == 0) {
        RWTexture2D<float4> outF = ResourceDescriptorHeap[list_slot(list_word(ud[1].y, 0x1c0u))];
        outF[uint2(x, y)] = float4(res, 0.0f);
    } else {
        precise float3 cl = clamp(res, 0.0f, 65408.0f);
        precise float mx = max(max(max(1.52587891e-05f, cl.x), cl.y), cl.z);
        uint eb2 = (asuint(mx) + 0x07804000u) & 0x7f800000u;
        precise float ef = asfloat(eb2);
        precise float er = ef + cl.x, eg = ef + cl.y, el = ef + cl.z;
        uint pk = (((asuint(el) << 18) | ((eb2 << 4) + 0x10000000u)) | (asuint(eg) << 9)) | (asuint(er) & 511);
        RWTexture2D<float4> outE = ResourceDescriptorHeap[list_slot(list_word(ud[1].y, 0x1e0u))];
        outE[uint2(x, y)] = asfloat(pk).xxxx;
    }

    // The flags word (table 1 byte 0x160): 4 bits of the picked probe's occlusion (table 0 byte 0x5C0) to the
    // power at 0x80, 3 bits of the bent normal's agreement with N, bit 7 when nothing had weight.
    Texture2D<uint4> t100 = ResourceDescriptorHeap[list_slot(list_word(ud[1].y, 0x100u))];
    uint f100 = t100.Load(int3(x, y, 0)).y;
    Buffer<float4> t5c0 = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x5c0u))];
    precise float a2671 = log2(mad(-0.00392156886f, float(asuint(t5c0[pick].y)), 1.0f));
    precise float a2673 = mad(lmul(Z, lenB), N.z, mad(lmul(X, lenB), N.x, lmul(lmul(Y, lenB), N.y)));
    precise float a2684 = saturate(1.17647052f * a2673);
    precise float f15 = 15.0f * exp2(lmul(asfloat(cb3.Load(c3 + 0x80)), a2671)), f7 = 7.0f * a2684;
    uint flags = (uint(f15) | (sum == 0.0f ? 128u : 0u)) | (uint(f7) << 4);
    RWTexture2D<float4> o160 = ResourceDescriptorHeap[list_slot(list_word(ud[1].y, 0x160u))];
    o160[uint2(x, y)] = float4(asfloat(flags), 0.0f, 0.0f, 0.0f);

    // The picked probe's normal frame (its record's dword 8) and atlas cell, for both atlas fetches.
    uint pn = recs.Load(min(min(pick, 178956970u) * 12 + 8, 2147483584u) + rb);
    precise float pny = snorm8(pn >> 8), pnx = snorm8(pn), pnz = snorm8(pn >> 16);
    precise float pr = rsqrt(mad(pnz, pnz, mad(pnx, pnx, pny * pny)));
    precise float Nz = lmul(pnz, pr), Ny = lmul(pr, pny), Nx = lmul(pr, pnx);
    precise float sg = 0.0f <= Nz ? 1.0f : -1.0f;
    precise float kk = rcp(mad(pnz, pr, sg));
    precise float aa = lmul(Ny, kk);
    precise float lo = float(2040 & (pick << 3)), hi = float(134217720 & (pick >> 5));
    float2 scl = asfloat(r8.Load2(b8 + 0x714));
    float k104 = asfloat(cb3.Load(c3 + 0x104));
    Texture2D<float4> t9e0 = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x9e0u))];
    RWTexture2D<float4> o180 = ResourceDescriptorHeap[list_slot(list_word(ud[1].y, 0x180u))];
    if ((f100 & 4) == 0)
        o180[uint2(x, y)] = (float4)0;
    else {
        // Specular (table 1 byte 0x180): V reflected about the surface normal (table 1 byte 0x140).
        Texture2D<float4> t140 = ResourceDescriptorHeap[list_slot(list_word(ud[1].y, 0x140u))];
        float4 sp = t140.Load(int3(x, y, 0));
        float3 to;
        precise float tr = octa24(sp, to);
        precise float Ty = lmul(to.y, tr), Tx = lmul(to.x, tr), Tz = lmul(tr, to.z);
        precise float bb = lmul(sg, Nx), dd = lmul(aa, Nx);
        precise float dn = -(mad(V.z, Tz, mad(V.x, Tx, lmul(V.y, Ty))) * 2.0f);
        precise float rx = mad(Tx, dn, V.x), ry = mad(Ty, dn, V.y), rz = mad(Tz, dn, V.z);
        precise float pp = mad(bb, rz, mad(sg * dd, ry, lmul(mad(lmul(kk, Nx), bb, -1.0f), rx)));
        precise float qq = mad(Ny, rz, mad(mad(aa, Ny, -sg), ry, lmul(dd, rx)));
        precise float cz = mad(Nz, rz, mad(Ny, ry, lmul(Nx, rx)));
        precise float m = min(2.0f, log2(mad(8.0f, max(0.0f, mad(k104, max(0.001f, sp.w * sp.w), -0.125f)), 1.0f)));
        precise float3 lum = oct_fetch(t9e0, scl, lo, hi, oct_uw(pp, qq, cz), m);
        precise float a2732 = min(10.0f, 0.0199999996f * lin);
        precise float e1 = exp2(1.44269502f * a2732), e2 = exp2(mad(-1.44269502f, a2732, 0.0f));
        precise float a3030 = saturate((e1 - e2) * rcp(e1 + e2));
        float2 ke8 = asfloat(cb3.Load2(c3 + 0xe8));
        precise float a3042 = exp2(lmul(log2(saturate(a2684)), max(ke8.x, lmul(ke8.y, a3030 * a3030))));
        o180[uint2(x, y)] = float4(lmul(lum.x, a3042), lmul(lum.y, a3042), lmul(lum.z, a3042), 0.0f);
    }
    if (((f100 >> 3) & 1) == 1) {
        // Reflection (table 1 byte 0x1A0): V reflected about N.
        precise float dn = -(mad(V.z, N.z, mad(V.x, N.x, lmul(V.y, N.y))) * 2.0f);
        precise float rx = mad(dn, N.x, V.x), ry = mad(dn, N.y, V.y), rz = mad(dn, N.z, V.z);
        precise float bb = sg * Nx, dd = lmul(aa, Nx);
        precise float pp = mad(bb, rz, mad(sg * dd, ry, lmul(mad(lmul(kk, Nx), bb, -1.0f), rx)));
        precise float qq = mad(Ny, rz, mad(mad(aa, Ny, -sg), ry, lmul(dd, rx)));
        precise float cz = mad(Nz, rz, mad(Ny, ry, lmul(Nx, rx)));
        precise float m = min(2.0f, log2(mad(8.0f, max(0.0f, mad(k104, rough, -0.125f)), 1.0f)));
        precise float3 lum = oct_fetch(t9e0, scl, lo, hi, oct_uw(pp, qq, cz), m);
        RWTexture2D<float4> o1a0 = ResourceDescriptorHeap[list_slot(list_word(ud[1].y, 0x1a0u))];
        o1a0[uint2(x, y)] = float4(lum, 0.0f);
    }
    if (((x | y) & 1) == 0) {
        // Half resolution (table 1 byte 0x200): the picked probe's plane offset over 0xACC (6 bits) and two
        // 5-bit fields of its material word (table 1 byte 0x00, typed).
        uint2 rc = recs.Load2(min(min(pick, 178956970u) * 12, 2147483584u) + rb);
        precise float kacc = asfloat(cb11.Load(c11 + 0xacc));
        Buffer<float4> t000 = ResourceDescriptorHeap[list_slot(list_word(ud[1].y, 0x0u))];
        uint mat = asuint(t000[pick].x);
        precise float ik = rcp(kacc);
        precise float a3328 = mad(mad(nsy2, 0.5f + float((rc.x >> 13) & 8191), 1.0f), v28.y, v28.z);
        precise float a3336 = -mad(v28.x, mad(sx2, 0.5f + float(rc.x & 8191), -1.0f), a3328);
        precise float a3343 = mad(kacc, saturate(0.0158730168f * float(mat & 63)), mad(a3336, asfloat(rc.y), Pz));
        precise float g6 = 31.0f * saturate(0.0322580636f * float((mat >> 6) & 31));
        precise float g11 = 31.0f * saturate(0.0322580636f * float((mat >> 11) & 31));
        precise float g0 = 63.0f * saturate(lmul(a3343, ik));
        uint hp = ((uint(g6) << 6) | uint(g0)) | (uint(g11) << 11);
        RWTexture2D<float4> o200 = ResourceDescriptorHeap[list_slot(list_word(ud[1].y, 0x200u))];
        o200[uint2((x + 1) >> 1, (y + 1) >> 1)] = asfloat(hp).xxxx;
    }
}
