// WaterSimMgr:CS_UpdateDynamicFoam be54fcb6ed84d9d6, compute, 16 x 16 (run as 256 x 1 x 1, x fastest).
//
// A marked pixel (bit 2 of its mark) walks the wake shapes of its cell: first the record at the cell's own
// index (the mark's top 16 bits), then `count` more from the cell's run of the index list. Each enabled
// record (flags bit 0) of type 5 (a segment, pulled towards its middle), 9 (a ring) or 8 (a tapered capsule)
// near the pixel adds a smooth falloff to the foam and the weight, and a direction to the flow. The pixel
// writes its foam, and its flow times its weight.
//
// Interface (the translation's): user data b0 space0, 20 dwords: the host slots of the table entries below and
// the bytes of the raw and constant ones in the heap view in dwords 8-18 (`user data:`); t253 space1.
// user data: 8:1/Other(267)/24 9:1/Other(267)/8 10:1/Other(268)/8 11:1/Other(267)/16 12:1/Other(268)/16 13:1/Other(267)/48 14:1/Other(268)/48 15:1/Other(267)/0 16:1/Other(268)/0 17:1/Other(267)/32 18:1/Other(267)/40
// Table: +0 index list, +0x20 cells (16 bytes: x != 0 enables, y first, z count), +0x40 records (112
// bytes), all three raw views (shifted); +0x60 marks; +0x80 foam; +0xa0 flow; +0xc0 CBV constants (the
// pixel's world place = xy + zw * pixel).
// Structured indices are clamped as the translation clamps them (to 2^31 / stride); past that the
// translation also clamps the byte offset to 2^31 - 64: both are outside any view and read 0.
// v_mul_legacy_f32: guarded (0 times anything is +0) but for a square, and a product of two factors that are
// finite for every input (x * x times 3 - 2x, x in [0, 1]). One loop body, not two.
// precise (Update 4) on every value; mad() at exactly the console's v_fma/v_fmac sites, which the build
// compiles fused (41; the console's two equal type-8 distances from the start are one here).

cbuffer UserData : register(b0, space0) { uint4 ud[5]; };
ByteAddressBuffer shifts : register(t253, space1);

// A raw view's first byte: its byte in the heap view (0 for a view of its own) and its view's shift.
uint raw_base(uint slot, uint at) { return at + shifts.Load(slot << 2); }
uint element(uint index, uint stride, uint base) { return min(index, 0x7fffffffu / stride) * stride + base; }
float mul_legacy(float a, float b) { return select(a == 0 || b == 0, 0.0f, a * b); }

struct Record
{
    float2 a, b;
    uint type, flags;
    float r0, r1, w, e, weight;
};

Record load_record(ByteAddressBuffer records, uint at)
{
    Record r;
    float4 ab = asfloat(records.Load4(at + 16));
    r.a = ab.xy;
    r.b = ab.zw;
    r.type = records.Load(at + 40);
    float2 radii = asfloat(records.Load2(at + 56));
    r.r0 = radii.x;
    r.r1 = radii.y;
    r.flags = records.Load(at + 72);
    float3 wew = asfloat(records.Load3(at + 84));
    r.w = wew.x;
    r.e = wew.y;
    r.weight = wew.z;
    return r;
}

// 1 - x^2 (3 - 2x), the smooth falloff (the console's 3 - 2x is a v_madak, unfused: exact anyway).
float falloff(float x)
{
    precise float f = mad(-(x * x), -2.0f * x + 3.0f, 1.0f);
    return f;
}

struct Sum
{
    float2 flow;
    float foam, weight;

    void add(Record r, float2 p)
    {
        if ((r.flags & 1) == 0)
            return;
        precise float e = r.e, r0 = r.r0, r1 = r.r1;
        if (r.type == 5)
        {
            precise float2 d = p - r.a;
            precise float dist = sqrt(mad(d.y, d.y, d.x * d.x));
            precise float bb = mad(r.b.x, r.b.x, r.b.y * r.b.y);
            if (bb > 0)
            {
                precise float2 ab = r.b - r.a, eb = p - r.b;
                precise float ll = mad(ab.y, ab.y, ab.x * ab.x), len = sqrt(ll);
                precise float rs = rsqrt(ll);
                precise float ny = mul_legacy(rs, ab.y), nx = mul_legacy(rs, ab.x);
                precise float t = mul_legacy(mad(d.x, nx, mul_legacy(d.y, ny)), rcp(len));
                bool long_enough = len >= 1e-6f;
                precise float side = select(1 > t, abs(mad(d.x, ny, -mul_legacy(d.y, nx))), sqrt(mad(eb.y, eb.y, eb.x * eb.x)));
                dist = select(long_enough && t > 0, side, dist);
                precise float s = clamp(select(long_enough, t, 0.0f), 0.4f, 0.6f);
                d = mad(-s, ab, d);
            }
            if (dist <= abs(r0 + e))
            {
                precise float f = falloff(saturate(mul_legacy(dist - r0, rcp(e))));
                precise float rq = rsqrt(mad(d.x, d.x, d.y * d.y));
                flow = mad(rq, d, flow);
                foam = mad(f, r.w, foam);
                weight = mad(f, r.weight, weight);
            }
        }
        else if (r.type == 9)
        {
            precise float2 d = p - r.a;
            precise float dd = mad(d.y, d.y, d.x * d.x), dist = sqrt(dd);
            if (dist <= abs(r0 + e) && dist >= abs(r0 - e))
            {
                precise float f = falloff(saturate(mul_legacy(abs(dist - r0), rcp(e))));
                flow = mad(-float2(mul_legacy(d.x, r0), mul_legacy(d.y, r0)), rsqrt(dd), d + flow);
                weight = r.weight + weight;
                foam = mad(f, r.w, foam);
            }
        }
        else if (r.type == 8)
        {
            precise float2 ab = r.b - r.a, d = p - r.a, eb = p - r.b;
            precise float rs = rsqrt(mad(ab.y, ab.y, ab.x * ab.x));
            precise float ny = mul_legacy(ab.y, rs), nx = mul_legacy(ab.x, rs);
            precise float dn = mad(d.x, nx, mul_legacy(d.y, ny));
            precise float t = mul_legacy(dn, rs);
            precise float dd = mad(d.x, d.x, d.y * d.y);
            // Before the start, past the end, or beside the axis (NaN t: beside).
            precise float q2 = select(t < 0, dd, select(1 < t, mad(eb.x, eb.x, eb.y * eb.y), mad(-dn, dn, dd)));
            precise float rad = select(t < 0, r0, select(1 < t, r1, mad(t, r1 - r0, r0)));
            precise float ee = e * e, lim = mad(rad, rad, ee);
            if (q2 <= lim)
            {
                precise float x = saturate(mul_legacy(lim - q2, rcp(ee)));
                precise float s = (x * x) * (-2.0f * x + 3.0f);
                precise float g = select(0.5f < t, mul_legacy(s, 1.75f - t), s);
                precise float rp = rsqrt(mad(ny, ny, nx * nx));
                precise float mx = mul_legacy(rp, -nx), my = mul_legacy(rp, ny);
                precise float wy = mad(-mx, r0, mad(mx, r1, ab.y));
                precise float wx = mad(-my, r0, mad(my, r1, ab.x));
                precise float k = mul_legacy(mad(d.x, my, mul_legacy(d.y, mx)), 2.0f * rcp(rad));
                precise float rw = rsqrt(mad(wx, wx, wy * wy));
                flow.x = mad(mad(wx, rw, -nx), k, nx + flow.x);
                flow.y = mad(mad(wy, rw, -ny), k, ny + flow.y);
                weight = r.weight + weight;
                foam = mad(g, r.w, foam);
            }
        }
    }
};

[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex)
{
    // Host slots of table bytes 0 (list), 0x20 (cells), 0x40 (records), 0x60 (marks), 0x80 (foam), 0xa0 (flow),
    // 0xc0 (constants), and the bytes of the raw and constant ones.
    uint2 pixel = group.xy * 16 + uint2(t & 15, t >> 4);
    Texture2D<uint4> marks = ResourceDescriptorHeap[ud[2].x];
    uint mark = marks.Load(int3(pixel, 0)).x;

    Sum sum = { float2(0, 0), 0.0f, 0.0f };
    if ((mark & 4) != 0)
    {
        uint cell = mark >> 16;
        ByteAddressBuffer cells = ResourceDescriptorHeap[ud[2].y];
        uint3 run = cells.Load3(element(cell, 16, raw_base(ud[2].y, ud[2].z)));
        int count = select(run.x != 0, int(run.z), 0);
        if (count >= 0)
        {
            ByteAddressBuffer constants = ResourceDescriptorHeap[ud[3].y];
            precise float4 place = asfloat(constants.Load4(ud[3].z));
            precise float2 p = mad(place.zw, float2(pixel), place.xy);
            ByteAddressBuffer records = ResourceDescriptorHeap[ud[2].w];
            ByteAddressBuffer list = ResourceDescriptorHeap[ud[3].w];
            uint records_base = raw_base(ud[2].w, ud[3].x), list_base = raw_base(ud[3].w, ud[4].x);
            uint record = cell;
            for (uint k = 0;; k++)
            {
                sum.add(load_record(records, element(record, 112, records_base)), p);
                if (k == uint(count))
                    break;
                record = list.Load(element(run.y + k, 4, list_base));
            }
        }
    }
    RWTexture2D<float4> foam = ResourceDescriptorHeap[ud[4].y];
    RWTexture2D<float4> flow = ResourceDescriptorHeap[ud[4].z];
    precise float foamed = sum.foam;
    precise float2 f = float2(mul_legacy(sum.weight, sum.flow.x), mul_legacy(sum.weight, sum.flow.y));
    foam[pixel] = foamed;
    flow[pixel] = float4(f, f.x, f.x);
}
