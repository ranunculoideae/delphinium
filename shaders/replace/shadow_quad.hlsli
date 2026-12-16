// FI quad permutations read the last register value even from inactive
// lanes. Capture it before divergence, while the source is still live.
uint3 quad_sources(uint value)
{
    uint lane = WaveGetLaneIndex();
    uint mask = WaveActiveBallot(true).x;
    uint3 result;
    [unroll] for (uint i = 0; i < 3; ++i)
    {
        uint src = lane ^ (i + 1u);
        bool live = (mask & (1u << src)) != 0;
        uint prior = WaveReadLaneAt(value, live ? src : lane);
        result[i] = live ? prior : 0u;
    }
    return result;
}

uint quad_read(uint value, uint lane, uint saved)
{
    bool live = (WaveActiveBallot(true).x & (1u << lane)) != 0;
    uint current = WaveReadLaneAt(value, live ? lane : WaveGetLaneIndex());
    return live ? current : saved;
}
