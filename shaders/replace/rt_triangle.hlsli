#define RT_NONE 4294967295u
// The pool address of triangle `primitive` of geometry `geometry` in the copy at `copy`, or
// RT_NONE (no copy, or no such triangle in it).
uint rt_triangle(uint copy, uint geometry, uint primitive)
{
    if (copy == RT_NONE)
        return RT_NONE;
    uint geometries = rt_pool.Load(copy);
    if (geometry >= geometries)
        return RT_NONE;
    uint2 first = rt_pool.Load2(copy + 4u + 4u * geometry);
    if (primitive >= first.y - first.x)
        return RT_NONE;
    return copy + 4u * (geometries + 2u) + 36u * (first.x + primitive);
}
#ifdef RT_PROFILE
#define RT_COUNTS_AT 34000u
RWByteAddressBuffer rt_counts : register(u252, space1);
// Adds the active lanes where `lanes` holds to counter `i`, once a wave.
void rt_count(uint i, bool lanes)
{
    uint n = WaveActiveCountBits(lanes);
    if (WaveIsFirstLane() && n != 0u)
    {
        uint was;
        rt_counts.InterlockedAdd(RT_COUNTS_AT + 4u * i, n, was);
    }
}
#else
#define rt_count(i, lanes)
#endif
