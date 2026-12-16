// user data: 8:0/Other(267)/0
// One 32-lane wave collapses a column of 64 histogram slices. The console
// stores each partial sum and loads it again after waiting on the UAV.
// Keep the same reduction tree in registers and store each row just once.
// Rows 1..31 retain their last partial sum. Row 0 holds the column total.
cbuffer UserData : register(b0)
{
    uint groupBase : packoffset(c1.y);
    uint histogramSlot : packoffset(c2.x);
};

[WaveSize(32)]
[numthreads(32, 1, 1)]
void main(uint3 group : SV_GroupID)
{
    RWTexture2D<uint4> histogram = ResourceDescriptorHeap[histogramSlot];
    uint row = WaveGetLaneIndex();
    uint column = group.x + groupBase;
    uint sum = histogram[uint2(column, row)].x + histogram[uint2(column, row + 32)].x;
    [unroll]
    for (uint stride = 16; stride != 0; stride >>= 1)
    {
        uint other = WaveReadLaneAt(sum, row | stride);
        if (row < stride) sum += other;
    }
    histogram[uint2(column, row)] = sum.xxxx;
}
