// ComputeAverageLuminanceFromHistogramCS and its depth-weighted variant.
// Table 1 is s5. Bin t starts after the sum of counts [0, t). Split its
// population at the two percentile boundaries, then reduce each region
// in increasing bin order, with the same rounding after each addition.
#include "view_heap_layout.hlsli"
cbuffer UserData : register(b0, space0) { uint4 ud[2]; };
ByteAddressBuffer tables : register(t252, space1);

uint descriptor(uint index) {
    return tables.Load(((ud[1].y + index * 32u) >> 5u) * 4u);
}

float parameter(uint index) {
    uint view = descriptor(5);
    bool placed = (view >> 31) != 0;
    ByteAddressBuffer args = ResourceDescriptorHeap[min(placed ? HEAP_VIEW_SLOT : view, NULL_SLOT)];
    return asfloat(args.Load(min((placed ? view << 4 : 0) + index * 4, 2147483584u)));
}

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

// Same centered polynomials and separate float results as the histogram
// translation. Evaluate the final five terms at double precision.
float logarithm(float a) {
    if (!(a >= asfloat(0x00800000u) && a < asfloat(0x7f800000u))) return log2(a);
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
    double t = (double)x;
    double y = t * (double)p - 0.3606737269392153L;
    y = t * y + 0.48089835109370777L;
    y = t * y - 0.7213475205087729L;
    y = t * y + 1.4426950408889634L;
    return (float)(t * y + (double)(asint(power) >> 23));
}

float exponential(float a) {
    if (!(a >= -126 && a < 127.5)) return exp2(a);
    float n = round(a);
    float x = a - n;
    float p = 1.3246388123531818e-6;
    p = mad(x, p, 1.529732378559499e-5);
    p = mad(x, p, 0.0001540349175134078);
    p = mad(x, p, 0.0013333502386072558);
    double t = (double)x;
    double y = t * (double)p + 0.00961812911970721L;
    y = t * y + 0.05550410883909695L;
    y = t * y + 0.24022650695910067L;
    y = t * y + 0.6931471805599453L;
    return (float)(t * y + 1.0L) * exp2(n);
}

uint to_count(float x) {
    return x >= 4294967296.0 ? 0xffffffffu : (uint)max(x, 0.0);
}

groupshared uint counts[256];
groupshared uint rows[16];
groupshared float terms[6][256];
groupshared float sums[6];

[numthreads(256, 1, 1)]
void main(uint bin : SV_GroupIndex, uint3 group : SV_GroupID) {
    RWBuffer<float4> histogram = ResourceDescriptorHeap[min(descriptor(3), NULL_SLOT)];
    Texture2D<float4> rangeTex = ResourceDescriptorHeap[min(descriptor(0), NULL_SLOT)];
    uint count = asuint(histogram[bin].x);
    counts[bin] = count;
    GroupMemoryBarrierWithGroupSync();

    // Two levels of integer prefix sums, independent of wave width.
    uint row = bin >> 4;
    uint col = bin & 15;
    uint start = 0;
    [unroll] for (uint i = 0; i < 16; ++i)
        start += i < col ? counts[row * 16 + i] : 0;
    if (col == 15) rows[row] = start + count;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint j = 0; j < 16; ++j)
        start += j < row ? rows[j] : 0;

    precise float2 bounds = rangeTex.Load(int3(0, 0, 0)).yz;
    precise float ratio = bounds.x >= 1e-8 ? legacy(bounds.y, inverse(bounds.x)) : 0;
    precise float center = exponential(legacy(bin * asfloat(0x3b808081), logarithm(ratio)));
    center = middle(legacy(center, bounds.x), bounds.x, bounds.y);
    precise float area = legacy(parameter(14), parameter(10) - parameter(8));
    area = legacy(parameter(15), area);
    area = legacy(area, parameter(11) - parameter(9));
    uint low = to_count(round(legacy(parameter(17), area)));
    uint high = to_count(round(legacy(parameter(16), area)));
    uint end = low + to_count(round(area - (float)(low + high)));
    float weight = 1;
#if DEPTH_WEIGHTED
    RWBuffer<float4> depth = ResourceDescriptorHeap[min(descriptor(1), NULL_SLOT)];
    uint total = asuint(depth[bin].x);
    weight = count != 0 ? legacy((float)total * (1.0 / 16384.0), inverse((float)count)) : 1;
#endif
    precise float weighted = legacy(center, weight);
    // Counts are unsigned, but the original subtracts each region in
    // float before truncating the remainder back to a count.
    [unroll] for (uint region = 0; region < 3; ++region) {
        uint limit = region == 0 ? low : end;
        uint take = region == 2 ? count : min(count, limit > start ? limit - start : 0);
        terms[region][bin] = legacy(weighted, (float)take);
        terms[region + 3][bin] = legacy(weight, (float)take);
        if (start < limit && count != 0) {
            count = to_count((float)count - (float)take);
            start = limit;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // One lane per numerator and denominator. Unroll the ordered sum
    // so independent LDS reads can overlap. A tree sum changes rounding.
    if (bin < 6) {
        precise float sum = 0;
        [unroll] for (uint i = 0; i < 256; ++i) sum += terms[bin][i];
        sums[bin] = sum;
    }
    GroupMemoryBarrierWithGroupSync();

    // The image receives the low, middle and high means. The buffer
    // receives two exposure scales, the log range and its normalized value.
    if (bin == 0) {
        float means[3];
        [unroll] for (uint j = 0; j < 3; ++j)
            means[j] = legacy(sums[j + 3] > 0 ? inverse(sums[j + 3]) : 0, sums[j]);
        RWTexture2D<float4> result = ResourceDescriptorHeap[min(descriptor(4), NULL_SLOT)];
        result[group.xy] = float4(means[0], means[1], means[2], 0);
        precise float stops = logarithm(legacy(means[2], inverse(max(1e-5, means[0]))));
        float a = parameter(21), b = parameter(22);
        precise float f = legacy(middle(stops, a, b) - a, inverse(b - a));
        precise float s = saturate(exponential(legacy(logarithm(f), inverse(parameter(23)))));
        float2 lo = float2(parameter(24), parameter(27));
        float2 hi = float2(parameter(25), parameter(28));
        float2 gain = float2(parameter(26), parameter(29));
        precise float2 adjusted;
        [unroll] for (uint i = 0; i < 2; ++i) {
            float v = middle(middle(s, lo[i], hi[i]), lo[i], hi[i]);
            adjusted[i] = legacy(gain[i], legacy(v - lo[i], inverse(hi[i] - lo[i])));
        }
        RWBuffer<float4> exposure = ResourceDescriptorHeap[min(descriptor(2), NULL_SLOT)];
        exposure[0] = float4(adjusted, stops, f);
    }
}
