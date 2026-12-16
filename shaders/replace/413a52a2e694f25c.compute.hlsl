// CS_SetDirectionalVisibleBuffer. The original group has a single output.
// Evaluate RGB in one wave and preserve the original green, red, blue sum.
// Native log2 and exp2 together biased that sum downward on RADV.
// user data: 8:1/Other(267)/16 9:1/Other(268)/16 10:0/Other(267)/432 11:0/Other(267)/280 12:1/Other(267)/0 13:1/Other(268)/0 14:0/Other(267)/96 15:0/Other(268)/96 16:1/Other(267)/8

cbuffer UserData : register(b0, space0) { uint4 ud[5]; };
ByteAddressBuffer shifts : register(t253, space1);
SamplerState colorSampler : register(s0, space0);

// v_mul_legacy returns zero if either argument is zero, even for 0 * inf.
float legacy(float a, float b) {
    return a == 0 || b == 0 ? 0 : a * b;
}

float middle(float a, float b, float c) {
    return min(min(max(a, b), max(a, c)), max(b, c));
}

// Preserve native exceptional results when the reciprocal residual is NaN.
float inverse(float x) {
    float y = rcp(x);
    float z = mad(y, mad(-x, y, 1.0), y);
    return isnan(z) ? y : z;
}

// Reduce to a mantissa near one and a fraction within 0.5 of
// the nearest integer exponent. Keep exceptional inputs on the native path.
float logarithm(float a) {
    uint power = (asuint(a) - 0x3f3504f3u) & 0xff800000u;
    float x = asfloat(asuint(a) - power) - 1.0;
    float p = 0.07780640492766791;
    p = mad(x, p, -0.14097219618184637);
    p = mad(x, p, 0.1431713146354548);
    p = mad(x, p, -0.14334822170465625);
    p = mad(x, p, 0.15910622911671907);
    p = mad(x, p, -0.18031147154377578);
    p = mad(x, p, 0.2061490718604866);
    p = mad(x, p, -0.24045144082450523);
    p = mad(x, p, 0.2885381588778663);
    float y = mad(x, p, -0.3606737269392153);
    y = mad(x, y, 0.48089835109370777);
    y = mad(x, y, -0.7213475205087729);
    y = mad(x, y, 1.4426950408889634);
    float value = mad(x, y, (float)(asint(power) >> 23));
    return a >= asfloat(0x00800000u) && a < asfloat(0x7f800000u) ? value : log2(a);
}

float exponential(float a) {
    float n = round(a);
    float x = a - n;
    float p = 1.3246388123531818e-6;
    p = mad(x, p, 1.529732378559499e-5);
    p = mad(x, p, 0.0001540349175134078);
    p = mad(x, p, 0.0013333502386072558);
    float y = mad(x, p, 0.00961812911970721);
    y = mad(x, y, 0.05550410883909695);
    y = mad(x, y, 0.24022650695910067);
    y = mad(x, y, 0.6931471805599453);
    float value = mad(x, y, 1.0) * exp2(n);
    return a >= -126 && a < 127.5 ? value : exp2(a);
}


[WaveSize(32)]
[numthreads(8, 1, 1)]
void main() {
    ByteAddressBuffer params = ResourceDescriptorHeap[ud[2].x];
    Texture1D<float4> colors = ResourceDescriptorHeap[ud[2].z];
    Texture2D<float4> brightness = ResourceDescriptorHeap[ud[2].w];
    ByteAddressBuffer light = ResourceDescriptorHeap[ud[3].x];
    ByteAddressBuffer environment = ResourceDescriptorHeap[ud[3].z];
    float time = asfloat(params.Load(ud[2].y + 0xb8));
    uint baseLight = shifts.Load(ud[3].x * 4) + ud[3].y;
    uint baseEnvironment = shifts.Load(ud[3].z * 4) + ud[3].w;
    float scale = asfloat(environment.Load(baseEnvironment + 0x54));
    float3 tint = asfloat(light.Load3(baseLight + 0x12c));
    float3 bias = asfloat(environment.Load3(baseEnvironment + 0xcc));
    float u = exp2(log2(legacy(asfloat(0x3903126f), time))*0.25);
    float3 rgb = colors.SampleLevel(colorSampler, u, 0).xyz;
    float gain = brightness.Load(int3(0, 0, 0)).x;
    uint lane = WaveGetLaneIndex();
    uint c = min(lane & 3u, 2u);
    precise float v = legacy(gain, mad(legacy(scale, tint[c]), rgb[c], bias[c]));
    float x = logarithm(v);
    // Compute both powers together. Lanes 0..2 form the denominators,
    // lanes 4..6 supply the corresponding numerators.
    float power = exponential(x * asfloat(lane < 4 ? 0x3fc65409u : 0x3fcc03f2u));
    precise float denom = mad(asfloat(0x3f8f5e77), power, asfloat(0x3efe43cd));
    precise float mapped = legacy(WaveReadLaneAt(power, lane | 4u), inverse(denom));
    float y = exponential(logarithm(max(0, middle(mapped, 0, 1))) * asfloat(0x3ee8ba2eu));
    float r = WaveReadLaneAt(y, 0);
    float g = WaveReadLaneAt(y, 1);
    float b = WaveReadLaneAt(y, 2);
    if (lane == 0) {
        RWBuffer<float4> outValue = ResourceDescriptorHeap[ud[4].x];
        precise float lum = legacy(asfloat(0x3f372474), g);
        lum = mad(asfloat(0x3e59999a), r, lum);
        lum = mad(asfloat(0x3d93a92a), b, lum);
        outValue[0] = lum.xxxx;
    }
}
