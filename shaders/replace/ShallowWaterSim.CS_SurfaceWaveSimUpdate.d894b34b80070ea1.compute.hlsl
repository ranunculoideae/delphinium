// ShallowWaterSim:CS_SurfaceWaveSimUpdate d894b34b80070ea1, compute, 16 x 16 (run as 256 x 1 x 1, x fastest).
//
// One step of a height field: the field, shifted by the cells the simulated area moved, is tiled in LDS with a
// 1-texel border; the new height is c10 (h + c12 (h - previous) + c11 lap) with the Laplacian clamped to +-c13
// (unless c13 < 0). Pixels whose cell texel has bit 2 then run the list of wave sources of their cell (the
// cell's own record first, then the list's): each enabled source, by its kind, replaces or blends the height
// from its distance to a point or segment (a sampled ring wave for kind 10, a bump for 7, value noise for 9/3,
// 4/8 and 5, slope pushes for 0, 11 and 1). The result goes to all four channels of the output.
//
// Interface (the translation's): user data b0 space0 holds the host slots of the table at root slot 0's entries
// and the bytes of its raw and constant views in the heap view (dwords 8-22, `user data:` below); t253 space1
// (raw views' shifts); s0 space0. Table:
// +0x20 list (4-byte), +0x40 cell records (16-byte), +0x60 sources (112-byte), raw views; +0x80 previous field,
// +0xa0 field, +0xc0 cells (uint), +0xe0 ring-wave array, +0x100 output; +0x120, +0x140 CBV-kind constants.
//
// Float rules (as the translation): every value precise; mad() exactly where the console fuses (v_fma/v_fmac);
// every legacy product guarded (mul_g, mul_g0: 0 times anything is +0) but a square, a product with a nonzero
// constant, one of two factors finite for every input (a smoothstep's (f f)(3 - 2f), 3 - 2 saturate(.) in [1, 3])
// and those that only feed the sign test of kinds 0 and 1; sine and cosine take turns (sin_t, cos_t). Loads the console makes under conditions are made unconditionally and selected.
// List and source indices keep the translation's clamps (2^29 - 1, 19173961); its second clamp of each byte
// offset to 2^31 - 64 is left out: an index that reaches it reads past any view either way (0).
// The sources' noise of kind 5 is computed once, for the last of its three corners in range (each replaces the
// height, so the last decides); kinds 0 and 1 reduce to their sign (the console's sign test is always true).

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };
ByteAddressBuffer table_lists : register(t252, space1);
// A table's list word for the entry at byte b (the user data's table dword), and, as the host makes slot words,
// its view's slot and first byte: the heap view's where bit 31 says its bytes lie there.
uint list_word(uint table, uint b) { return table_lists.Load(((table + b) >> 5u) << 2u); }
uint list_slot(uint e) { return (e >> 31u) != 0u ? HEAP_VIEW_SLOT : e; }
uint list_at(uint e) { return (e >> 31u) != 0u ? e << 4u : 0u; }
ByteAddressBuffer shifts : register(t253, space1);
SamplerState wave_sampler : register(s0, space0);

// A raw view's first byte: its byte in the heap view (0 for a view of its own) and its view's shift.
uint raw_base(uint slot, uint at) { return at + shifts.Load(slot << 2); }

#define INV2PI asfloat(0x3e22f983u)
#define TWO_PI asfloat(0x40c90fdbu)
#define PI asfloat(0x40490fdbu)
#define HASHK asfloat(0x472aee8cu)

// The console's v_mul_legacy_f32 where the translation guards it (a zero factor gives +0).
float mul_g(float a, float b) { precise float p = a * b; return select(or(a == 0.0f, b == 0.0f), 0.0f, p); }
float mul_g0(float c, float x) { precise float p = c * x; return select(x == 0.0f, 0.0f, p); }
// v_fract_f32: below 1.
float frc1(float v) { precise float f = frac(v); return select(f >= 1.0f, asfloat(0x3f7fffffu), f); }
// v_med3_f32(x, -c, c) as the translation writes it.
float med3s(float x, float c) { precise float n = -c; return min(min(max(x, n), max(x, c)), max(n, c)); }
float len2(float2 v) { return sqrt(mad(v.y, v.y, v.x * v.x)); }
// The console's turn reduction before v_sin/v_cos: x / 2pi less its integer part.
float red(float x) { precise float k = INV2PI * x; return mad(x, INV2PI, -trunc(k)); }
float red_g(float x) { return mad(x, INV2PI, -trunc(mul_g0(INV2PI, x))); }
// v_sin_f32 / v_cos_f32 of a turn.
float sin_t(float r)
{
    precise float a = select(r == 0.0f, r, r - round(r));
    precise float s = sin(a * TWO_PI);
    return select(abs(a) == 0.5f, 0.0f, s);
}
float cos_t(float r)
{
    precise float a = select(r == 0.0f, r, r - round(r));
    precise float s = cos(a * TWO_PI);
    return select(abs(a) == 0.25f, 0.0f, s);
}
float hash(float n) { return frc1(HASHK * sin_t(red(n))); }
float hash_g(float n) { return frc1(HASHK * sin_t(red_g(n))); }
float smooth(float f) { return (f * f) * mad(f, -2.0f, 3.0f); }
// Value noise on the lattice n + {0, 1} + 57 {0, 1} + 113 {0, 1}: (z = 1, z = 0), each blended in x then y.
float2 cube(float n, float sx, float sy)
{
    precise float a = hash(171.0f + n), b = hash(170.0f + n);
    precise float xa = mad(a - b, sx, b);
    precise float c = hash(114.0f + n), d = hash(113.0f + n);
    precise float xb = mad(c - d, sx, d);
    precise float top = mad(xa - xb, sy, xb);
    precise float e = hash(58.0f + n), f = hash(57.0f + n);
    precise float xc = mad(e - f, sx, f);
    precise float g = hash(1.0f + n), h = hash(n);
    precise float xd = mad(g - h, sx, h);
    precise float bottom = mad(xc - xd, sy, xd);
    return float2(top, bottom);
}

static const uint SIDE = 18;
groupshared float tile[SIDE * SIDE];

bool inside(int2 q, int2 size) { return and((q.x | q.y) >= 0, and(q.x < size.x, q.y < size.y)); }

[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex)
{
    // Host slots of table bytes 0x20 (list), 0x40 (records), 0x60 (sources), 0x80 (previous), 0xa0 (field),
    // 0xc0 (cells), 0xe0 (rings), 0x100 (output), 0x120 (k9), 0x140 (k7); the bytes of the raw and constant ones.
    ByteAddressBuffer k7 = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x140u))];
    uint b7 = list_at(list_word(ud[1].x, 0x140u));
    float4 ca = asfloat(k7.Load4(b7));
    float4 cb = asfloat(k7.Load4(b7 + 16));
    uint4 cc = k7.Load4(b7 + 32);
    float2 cd = asfloat(k7.Load2(b7 + 48));
    int2 size = int2(cc.xy);

    uint x = t & 15, y = t >> 4;
    int2 pixel = int2(group.xy * 16 + uint2(x, y));
    precise float fx = float(pixel.x), fy = float(pixel.y);
    precise float r6 = rcp(cb.z), r7 = rcp(cb.w);
    precise float dx0 = ca.z - ca.x, dy0 = ca.w - ca.y, dx1 = cb.x - ca.z, dy1 = cb.y - ca.w;
    precise float sx = mul_g(dx0, r6), sy = mul_g(dy0, r7);
    precise float wx = mad(cb.z, fx, ca.x), wy = mad(cb.w, fy, ca.y);
    precise float px0 = mad(r6, -dx0, fx), py0 = mad(r7, -dy0, fy);
    precise float px1 = mad(-dx1, r6, float(int(px0))), py1 = mad(-dy1, r7, float(int(py0)));
    int2 prior = int2(int(px1), int(py1));

    // The field around the group, shifted by (sx, sy), 0 outside its size: entry i is (i % 18, i / 18) less 1.
    {
        Texture2D<float4> field = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0xa0u))];
        uint i = t, row = i / SIDE;
        precise float qx = float(int(group.x * 16 + (i - row * SIDE)) - 1), qy = float(int(group.y * 16 + row) - 1);
        int2 q = int2(int(qx - sx), int(qy - sy));
        tile[i] = select(inside(q, size), field.Load(int3(q, 0)).x, 0.0f);
        if (t < SIDE * SIDE - 256)
        {
            i = t + 256;
            row = i / SIDE;
            precise float rx = float(int(group.x * 16 + (i - row * SIDE)) - 1), ry = float(int(group.y * 16 + row) - 1);
            q = int2(int(rx - sx), int(ry - sy));
            tile[i] = select(inside(q, size), field.Load(int3(q, 0)).x, 0.0f);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint c = (y + 1) * SIDE + x + 1;
    precise float center = tile[c];
    precise float sum = ((tile[c - 1] + tile[c + 1]) + tile[c + SIDE]) + tile[c - SIDE];
    Texture2D<float4> previous = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x80u))];
    precise float prev = select(inside(prior, size), previous.Load(int3(prior, 0)).x, 0.0f);
    Texture2D<uint4> cells = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0xc0u))];
    uint cell = cells.Load(int3(pixel, 0)).x;
    precise float lap = mad(-4.0f, center, sum);
    precise float hn = mad(cd.x, center - prev, center);
    precise float lc = select(cd.y < 0.0f, lap, med3s(lap, cd.y));
    precise float acc = mul_g(asfloat(cc.z), asfloat(cc.w) * lc + hn);

    if ((cell & 4) != 0)
    {
        uint idx = cell >> 16;
        ByteAddressBuffer records = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x40u))];
        uint3 rec = records.Load3(raw_base(list_slot(list_word(ud[1].x, 0x40u)), list_at(list_word(ud[1].x, 0x40u))) + idx * 16);
        uint count = select(rec.x != 0, rec.z, 0u);
        if (int(count) >= 0)
        {
            ByteAddressBuffer k9 = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x120u))];
            uint b9 = list_at(list_word(ud[1].x, 0x120u));
            precise float T = asfloat(k9.Load(b9 + 0x24)), lim = asfloat(k9.Load(b9 + 0x44));
            precise float2 P = float2(wx, wy);
            precise float x4 = 4.0f * wx, y4 = 4.0f * wy;
            // Phases of the time (the console's, once per pixel).
            precise float v22a = asfloat(0x40c90fdbu) * T, v23a = asfloat(0x412ae714u) * T, v29a = asfloat(0x459c4000u) + T;
            precise float t28 = trunc(asfloat(0x3a03126fu) * T), t27 = trunc(asfloat(0x38d1b717u) * T);
            precise float t30 = trunc(asfloat(0x3b03126fu) * v22a), t31 = trunc(asfloat(0x3abb3ee7u) * v23a);
            precise float t34 = trunc(asfloat(0x38d1b717u) * v29a);
            precise float m28 = asfloat(0xc4fa0000u) * t28 + T;
            precise float v27 = asfloat(0x461c4000u) * -t27 + T;
            precise float v28b = mad(asfloat(0x3a03126fu), m28, -0.5f);
            precise float v22 = asfloat(0xc3fa0000u) * t30 + v22a;
            precise float v24 = asfloat(0x3c2b92a6u) * T, v25 = asfloat(0x37afb0cbu) * T, v26 = asfloat(0x38afb0cbu) * T;
            precise float v23 = asfloat(0xc42f0000u) * t31 + v23a;
            precise float v28 = mad(asfloat(0x38d1b717u), v27, -0.5f);
            precise float v29 = asfloat(0x461c4000u) * -t34 + v29a;
            precise float g30 = 20.0f * (v28b + wx), g31 = 20.0f * (v28b + wy);
            precise float sn0 = sin_t(red(-v24)) - v24;

            ByteAddressBuffer list = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x20u))];
            ByteAddressBuffer sources = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x60u))];
            Texture2DArray<float4> rings = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0xe0u))];
            uint lb = raw_base(list_slot(list_word(ud[1].x, 0x20u)), list_at(list_word(ud[1].x, 0x20u))), eb = raw_base(list_slot(list_word(ud[1].x, 0x60u)), list_at(list_word(ud[1].x, 0x60u))), first = rec.y - 1;
            for (uint i = 0;; ++i)
            {
                uint e = select(i == 0, idx, list.Load(lb + min(first + i, 536870911u) * 4));
                uint o = eb + min(e, 19173961u) * 112;
                uint4 m = sources.Load4(o + 64);   // amplitude, amplitude 2, flags, size
                if ((m.z & 1) != 0)
                {
                    float3 dv = asfloat(sources.Load3(o));
                    float4 pq = asfloat(sources.Load4(o + 16));   // p0, p1
                    uint kind = sources.Load(o + 40);
                    float r = asfloat(sources.Load(o + 56));
                    float amp = asfloat(m.x), amp2 = asfloat(m.y), f19 = asfloat(m.w);

                    // Distance to p0 (da), and to the source (dist): to the segment p1-p0 where the source's
                    // direction is long enough (its interior; p0 past it, p1 before it), else to p0.
                    precise float q = mad(dv.x, dv.x, dv.y * dv.y);
                    precise float2 a = P - pq.xy;
                    precise float da = len2(a);
                    precise float2 ed = pq.xy - pq.zw, w = P - pq.zw;
                    precise float l2 = mad(ed.y, ed.y, ed.x * ed.x);
                    precise float len = sqrt(l2);
                    precise float dw = len2(w);
                    precise float rs = rsqrt(l2);
                    precise float ny = mul_g(rs, ed.y), nx = mul_g(rs, ed.x);
                    precise float ts = mul_g(mad(w.x, nx, mul_g(w.y, ny)), rcp(len));
                    precise float perp = abs(mad(w.x, ny, -mul_g(w.y, nx)));
                    precise float seg = select(0.0f < ts, select(1.0f > ts, perp, da), dw);
                    precise float dist = select(asfloat(0x3c23d70au) < q, select(asfloat(0x358637bdu) > len, dw, seg), da);
                    float ar = abs(r);

                    if (kind == 10)
                    {
                        if (dist <= ar)
                        {
                            // A ring wave: the angle of P about p0 and the distance index a 2-D array slice.
                            precise float d2 = dist * dist;
                            precise float s = mul_g(a.y, rcp(a.x));
                            precise float as = abs(s);
                            bool big = !(as <= 1.0f);
                            precise float xv = select(big, rcp(as), as);
                            precise float x2 = xv * xv;
                            precise float pp = mad(x2, asfloat(0x3caaae5fu), asfloat(0xbdae5a36u));
                            pp = mad(pp, x2, asfloat(0x3e3876e2u));
                            pp = mad(pp, x2, asfloat(0xbea91d04u));
                            pp = mad(pp, x2, asfloat(0x3f7ff738u));
                            precise float at = select(big, mad(-xv, pp, asfloat(0x3fc90fdbu)), xv * pp);
                            at = select(!(0.0f <= s), -at, at);
                            bool xneg = 0.0f > a.x;
                            precise float at1 = select(and(xneg, 0.0f <= a.y), at + PI, at);
                            at = select(and(xneg, 0.0f > a.y), at + -PI, at1);
                            precise float u2 = mad(asfloat(0x3e19999au), dist, -v26);
                            precise float ang = mad(at, INV2PI, 0.5f);
                            precise float u1 = mad(asfloat(0x3ca3d70au), dist, -v25);
                            ang = select(and(0.0f == a.x, 0.0f > a.y), 0.25f, ang);
                            ang = select(and(0.0f == a.x, 0.0f <= a.y), 0.75f, ang);
                            precise float s1 = rings.SampleLevel(wave_sampler, float3(u1, ang, 0.0f), 0.0f).x;
                            precise float vv = mad(0.25f, s1, ang);
                            precise float hh = mad(s1, 0.5f, -0.25f);
                            precise float s2 = rings.SampleLevel(wave_sampler, float3(u2, vv, 0.0f), 0.0f).x;
                            precise float sm = saturate(asfloat(0x3fb6db6eu) * (s2 + asfloat(0xbe99999au)));
                            precise float st = mad(sm, -2.0f, 3.0f);
                            precise float hd = mad(asfloat(0x3dcccccdu) * (sm * sm), st, hh) + dist;
                            precise float kd = asfloat(0x41060a92u);
                            precise float xk = mad(kd, hd, sn0);
                            xk = mad(kd, hd, sin_t(red(xk)) - v24);
                            xk = mad(kd, hd, sin_t(red(xk)) - v24);
                            xk = mad(kd, hd, sin_t(red(xk)) - v24);
                            precise float cs = cos_t(red(xk));
                            precise float sa = saturate(mul_g(dist + -1.5f, rcp(r + -0.75f)));
                            precise float t3 = -2.0f * sa + 3.0f;
                            precise float om = mad(-(sa * sa), t3, 1.0f);
                            precise float sb = saturate(mul_g(dist + -3.0f, rcp(mad(0.75f, r, -3.0f))));
                            precise float smb = sm * sb;
                            precise float amf = mul_g(mul_g(mul_g(om, amp), cs) * st, mul_g(d2, rcp(r * r))) * mad(sb, -2.0f, 3.0f);
                            precise float dn = saturate(mul_g(dist, rcp(r)));
                            precise float wgt = mad(asfloat(0xbd4cc251u), dn, asfloat(0x3d4ccccdu));
                            precise float dd = mad(amf, smb * smb, -acc);
                            acc = mad(dd, wgt, acc);
                        }
                    }
                    else if (kind == 7)
                    {
                        if (dist <= ar)
                        {
                            precise float k = saturate(mul_g(r - dist, rcp(r + asfloat(0x2edbe6ffu))));
                            precise float val = mul_g(k * k, amp) * (-2.0f * k + 3.0f);
                            acc = select(abs(val) > abs(acc), val, acc);
                        }
                    }
                    else if (kind == 9 || kind == 3)
                    {
                        if (and(da <= abs(r + asfloat(0x3dcccccdu)), da >= abs(r + asfloat(0xbdcccccdu))))
                        {
                            precise float nb = mad(57.0f, floor(g31), floor(g30));
                            precise float h0 = hash_g(nb), h58 = hash_g(58.0f + nb), h57 = hash_g(57.0f + nb), h1 = hash_g(1.0f + nb);
                            precise float fa = frc1(g30), fb = frc1(g31);
                            precise float sxa = (fa * fa) * (-2.0f * fa + 3.0f);
                            precise float top = mad(h58 - h57, sxa, h57), bottom = mad(h1 - h0, sxa, h0);
                            acc = mul_g(mad(smooth(fb), top - bottom, -0.5f + bottom), amp2);
                        }
                    }
                    else if (kind == 4 || kind == 8)
                    {
                        if (da <= ar)
                        {
                            // Two noises along the segment's direction at two phases of the time, blended.
                            precise float ey = pq.w - pq.y, ex = pq.z - pq.x;
                            precise float rk = rcp(max(asfloat(0x3dcccccdu), f19)) * 2.0f;
                            precise float zz = mad(abs(v28), -20.0f, 10.0f);
                            precise float il = rsqrt(mad(ex, ex, ey * ey)) * 2.0f;
                            precise float sz = smooth(frc1(zz));
                            precise float nx2 = mul_g(ex, il), ny2 = mul_g(ey, il);
                            precise float sc = mul_g0(asfloat(0x3a83126fu), asfloat(sources.Load(o + 92)));
                            precise float o1 = mul_g(sc, v27), o2 = mul_g(sc, v29);
                            precise float x1 = mul_g(mad(nx2, -o1, wx), rk), y1 = mul_g(mad(ny2, -o1, wy), rk);
                            precise float x2 = mul_g(mad(nx2, -o2, wx), rk), y2 = mul_g(mad(ny2, -o2, wy), rk);
                            precise float zf = floor(zz);
                            precise float n1 = mad(113.0f, zf, mad(57.0f, floor(y1), floor(x1)));
                            precise float n2 = mad(113.0f, zf, mad(57.0f, floor(y2), floor(x2)));
                            precise float2 c1 = cube(n1, smooth(frc1(x1)), smooth(frc1(y1)));
                            precise float sn1 = sin_t(red(mad(sz, c1.x - c1.y, -0.5f + c1.y)));
                            precise float2 c2 = cube(n2, smooth(frc1(x2)), smooth(frc1(y2)));
                            precise float nz2 = mad(sz, c2.x - c2.y, (-0.5f - sn1) + c2.y);
                            acc = mul_g(mad(abs(v28) + abs(v28), nz2, sn1), amp2);
                        }
                    }
                    else if (kind == 5)
                    {
                        if (dist <= ar)
                        {
                            // Three corners about p0 (moved by f20) against a wobbling P; the last within f19
                            // sets the noise of its period.
                            float f20 = asfloat(sources.Load(o + 80));
                            precise float qx = mad(asfloat(0xbe4ccccdu), sin_t(red_g(v22)), wx);
                            precise float qy = mad(asfloat(0xbe4ccccdu), sin_t(red(v23)), wy);
                            precise float rad = abs(f19);
                            bool c0 = len2(float2(qx - (pq.x - f20), qy - (pq.y + f20))) < rad;
                            bool c1 = len2(float2(qx - (pq.x + f20), qy - (pq.y + f20))) < rad;
                            bool c2 = len2(float2(qx - pq.x, qy - (pq.y - f20))) < rad;
                            if (or(c0, or(c1, c2)))
                            {
                                // The period's reciprocal correctly rounded (the reference's exact v_rcp_iflag,
                                // and the constants the driver folds the translation's to).
                                precise float per = float(int(select(c2, 430u, select(c1, 440u, 450u))));
                                precise float rp = asfloat(select(c2, 0x3b1868c8u, select(c1, 0x3b14f209u, 0x3b11a2b4u)));
                                precise float mt = trunc(T * rp);
                                precise float zz = mad(-mt * per + T, rp, -0.5f) * 2.0f;
                                precise float n = mad(113.0f, floor(zz), mad(57.0f, floor(y4), floor(x4)));
                                precise float2 cz = cube(n, smooth(frc1(x4)), smooth(frc1(y4)));
                                acc = mul_g(mad(smooth(frc1(zz)), cz.x - cz.y, -0.5f + cz.y), amp2);
                            }
                        }
                    }
                    else if (kind == 0)
                    {
                        if (dist <= ar)
                        {
                            precise float2 ep = pq.zw - pq.xy;
                            precise float mm = med3s(mul_g0(30.0f, len2(ep)), lim);
                            precise float sgn = select(da >= ar, 1.0f, -1.0f);
                            acc = min(max(mad(0.05f * mm, sgn, -acc), asfloat(0xbdcccccdu)), asfloat(0x3dcccccdu)) + acc;
                        }
                    }
                    else if (kind == 11)
                    {
                        if (dist <= ar)
                        {
                            precise float xr = mul_g(dist, rcp(r));
                            precise float k = asfloat(0x3e5c28f6u);
                            precise float cs = cos_t(mad(k, xr, -trunc(mul_g0(k, xr))));
                            precise float v = (xr * xr) * cs;
                            precise float vv = mad(v, v, asfloat(0xbd4ccccdu));
                            acc = min(max(mad(vv, abs(dv.z), acc), asfloat(0xbe99999au)), asfloat(0x3e99999au));
                        }
                    }
                    else if (kind == 1)
                    {
                        if (dist <= ar)
                        {
                            precise float mm = mul_g0(asfloat(0x3d4ccccdu), med3s(sqrt(mad(dv.z, dv.z, q)), lim));
                            precise float sgn = select(da >= ar, 1.0f, -1.0f);
                            acc = min(max(mad(mm, sgn, -acc), asfloat(0xbdcccccdu)), asfloat(0x3dcccccdu)) + acc;
                        }
                    }
                }
                if (i == count)
                    break;
            }
        }
    }

    RWTexture2D<float4> output = ResourceDescriptorHeap[list_slot(list_word(ud[1].x, 0x100u))];
    output[pixel] = acc.xxxx;
}
