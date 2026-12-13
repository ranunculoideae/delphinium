// PS_SingleDrawBlurLowMaskUpscale2x 3c0e984537499224, pixel: a masked 5x5 Gaussian blur of the full-res colour.
// The pixel's colour (table +0xa0) passes unchanged unless the low mask (+0x40, one texel per 16x16 of the
// half-size grid) is at least 1/2 and one of the 3x3 half-size texels around it (+0x80, .y & 7 == 5) is marked;
// the nearest such (centre, then edges, then corners, first found) gives the depth (+0x60) that, with the lens
// constants of raw view +0x20 and user data dwords 9/10, sets the Gaussian's width. The blend factor
// exp2(k * max(0, best - 2)) is 1 for every best in {0, 1, 2}, so the blur is applied in full.
// Products keep the console's rounding order; the four first-lane reads of values made of user data only
// (the scale factors) are the values themselves.
//
// Interface (the translation's): user data b0 space0, 24 dwords: 9/10 floats, 11/12 packed sizes, the host slots
// of the table's entries in dwords 16 to 21 and the raw view's byte in the heap view in 20; t253 space1.
// Signature: SV_Position (xy); SV_Target0 (xyz).
// user data: 9:1/Constants/0 10:1/Constants/1 11:1/Constants/2 12:1/Constants/3 16:0/Other(267)/40 17:0/Other(267)/16 18:0/Other(267)/32 19:0/Other(267)/8 20:0/Other(268)/8 21:0/Other(267)/24

cbuffer UserData : register(b0, space0) { uint4 ud[6]; };
ByteAddressBuffer shifts : register(t253, space1);   // per slot, the byte offset of a raw view

static const float L = 1.44269502f;    // log2(e)
static const float L4 = 5.77078009f;   // 4 log2(e)

float3 main(float4 pos : SV_Position) : SV_Target0
{
    int wa = int(ud[2].w & 0xffffu), ha = int(ud[2].w >> 16), wb = int(ud[3].x & 0xffffu), hb = int(ud[3].x >> 16);
    precise float sx = float(wb) * (1.0f / float(wa)), sy = float(hb) * (1.0f / float(ha));
    int px = int(pos.x), py = int(pos.y);
    int qy = int(float(py) * sy + 0.5f), qx = int(float(px) * sx + 0.5f);

    Texture2D<float4> colour = ResourceDescriptorHeap[ud[4].x];
    precise float3 centre = colour.Load(int3(px, py, 0)).rgb;
    Texture2D<float4> low = ResourceDescriptorHeap[ud[4].y];
    precise float mask = low.Load(int3(qx / 16, qy / 16, 0)).x;
    if (mask < 0.5f)
        return centre;

    // The nearest marked half-size texel: 0 the centre, 1 an edge, 2 a corner; 65535 none.
    Texture2D<uint4> marks = ResourceDescriptorHeap[ud[4].z];
    int x0 = max(0, min(wb - 1, qx - 1)), x1 = max(0, min(wb - 1, qx)), x2 = max(0, min(wb - 1, qx + 1));
    int y0 = max(0, min(hb - 1, qy - 1)), y1 = max(0, min(hb - 1, qy)), y2 = max(0, min(hb - 1, qy + 1));
    bool a0 = (marks.Load(int3(x0, y0, 0)).y & 7u) == 5u;
    bool a1 = (marks.Load(int3(x1, y0, 0)).y & 7u) == 5u;
    int best = a1 ? 1 : (a0 ? 2 : 65535);
    int bx = a1 ? x1 : (a0 ? x0 : 0), by = (a1 || a0) ? y0 : 0;
    if (best > 2 && (marks.Load(int3(x2, y0, 0)).y & 7u) == 5u) { best = 2; bx = x2; by = y0; }
    if (best > 1 && (marks.Load(int3(x0, y1, 0)).y & 7u) == 5u) { best = 1; bx = x0; by = y1; }
    if ((marks.Load(int3(x1, y1, 0)).y & 7u) == 5u) { best = 0; bx = x1; by = y1; }
    if (best > 1 && (marks.Load(int3(x2, y1, 0)).y & 7u) == 5u) { best = 1; bx = x2; by = y1; }
    if (best > 2 && (marks.Load(int3(x0, y2, 0)).y & 7u) == 5u) { best = 2; bx = x0; by = y2; }
    if (best > 1 && (marks.Load(int3(x1, y2, 0)).y & 7u) == 5u) { best = 1; bx = x1; by = y2; }
    if (best > 2 && (marks.Load(int3(x2, y2, 0)).y & 7u) == 5u) { best = 2; bx = x2; by = y2; }
    if (best == 65535)
        return centre;

    // The Gaussian's width from the marked texel's depth. Of the console's legacy products here, the first
    // feeds max(1e-6, .) (0 and NaN give 1e-6 alike), the second a saturate, the last two only exp2 of a
    // product with 0 (+0 and -0 alike): plain.
    ByteAddressBuffer lens = ResourceDescriptorHeap[ud[4].w];
    uint o20 = ud[5].x + shifts.Load(ud[4].w << 2);
    precise float3 pz = asfloat(lens.Load3(o20 + 4u));
    Texture2D<float4> depth = ResourceDescriptorHeap[ud[5].y];
    precise float r1 = 1.0f / ((pz.z + 1.0f) - depth.Load(int3(bx, by, 0)).x);
    precise float spread = max(1e-6f, abs(pz.x) * (abs(pz.y) * abs(r1)));
    precise float t = saturate((0.0002f * float(hb)) * (1.0f / spread));
    precise float lo = asfloat(ud[2].y);
    precise float b = mad(t, asfloat(ud[2].z) - lo, lo);
    precise float k = -0.5f * (1.0f / max(1e-6f, b * b));

    // 5x5 taps, clamped to the full-size grid; weights exp2(log2e * d^2 * k), each made as the console makes it.
    int cx0 = max(0, min(wa - 1, px - 2)), cx1 = max(0, min(wa - 1, px - 1)), cx2 = max(0, min(wa - 1, px));
    int cx3 = max(0, min(wa - 1, px + 1)), cx4 = max(0, min(wa - 1, px + 2));
    int cy0 = max(0, min(ha - 1, py - 2)), cy1 = max(0, min(ha - 1, py - 1)), cy2 = max(0, min(ha - 1, py));
    int cy3 = max(0, min(ha - 1, py + 1)), cy4 = max(0, min(ha - 1, py + 2));
    // Each weight's exponent is a legacy product with k: where k is 0 (b * b infinite) it is 0 whatever the
    // distance (infinite or NaN where a size is 0), so the distances are made 0 there; elsewhere k is finite and
    // not 0, and the plain product is the legacy one but for a zero's sign.
    precise float gx = select(k == 0.0f, 0.0f, sx), gy = select(k == 0.0f, 0.0f, sy);
    precise float A = -2.0f * gy, B = -2.0f * gx, C = gx + gx, D = gy + gy;
    precise float sx2 = gx * gx, sy2 = gy * gy, BB = B * B, CC = C * C;
    precise float wA = exp2((L * mad(A, A, BB)) * k), wB = exp2((L * mad(A, A, sx2)) * k), wC = exp2((L4 * sy2) * k);
    precise float wD = exp2((L * mad(C, C, A * A)) * k), wE = exp2((L * mad(B, B, sy2)) * k);
    precise float wF = exp2((L * mad(gy, gy, sx2)) * k), wG = exp2((L * sy2) * k), wH = exp2((L * mad(C, C, sy2)) * k);
    precise float wI = exp2((L4 * sx2) * k), wJ = exp2((L * sx2) * k);
    precise float wK = exp2((L * mad(D, D, BB)) * k), wM = exp2((L * mad(D, D, sx2)) * k), wN = exp2((L * mad(D, D, CC)) * k);

    precise float3 acc = centre;
    precise float wsum = 1.0f;
#define TAP(X, Y, W) acc = mad(colour.Load(int3(X, Y, 0)).rgb, W, acc); wsum += W;
    TAP(cx0, cy0, wA) TAP(cx1, cy0, wB) TAP(cx2, cy0, wC) TAP(cx3, cy0, wB) TAP(cx4, cy0, wD)
    TAP(cx0, cy1, wE) TAP(cx1, cy1, wF) TAP(cx2, cy1, wG) TAP(cx3, cy1, wF) TAP(cx4, cy1, wH)
    TAP(cx0, cy2, wI) TAP(cx1, cy2, wJ)                   TAP(cx3, cy2, wJ) TAP(cx4, cy2, wI)
    TAP(cx0, cy3, wE) TAP(cx1, cy3, wF) TAP(cx2, cy3, wG) TAP(cx3, cy3, wF) TAP(cx4, cy3, wH)
    TAP(cx0, cy4, wK) TAP(cx1, cy4, wM) TAP(cx2, cy4, wC) TAP(cx3, cy4, wM) TAP(cx4, cy4, wN)
#undef TAP
    // The console's blend with factor 1: (acc / wsum - centre) * 1 + centre.
    precise float3 blurred = mad(acc, 1.0f / wsum, -centre) + centre;
    return blurred;
}
