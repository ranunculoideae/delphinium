// One lane adds the number of matching hits. The return value is unused,
// so separate waves can contribute to the same counter independently.
void count_ray_hits(uint tableBase, uint entry, uint bin)
{
    uint peers = WaveMatch(bin).x;
    if (bin != 65535u && WaveGetLaneIndex() == firstbitlow(peers))
    {
        uint slot = table_lists.Load(((tableBase + entry * 32u) >> 5u) * 4u);
        uint shift = view_shifts.Load(min(slot, 2097151u) * 4u);
        uint offset = bin * 4u;
        uint address = shift + offset;
        if (address < shift) address = offset;
        heap_RWByteAddressBuffer(min(slot, NULL_SLOT)).InterlockedAdd(
            min(address, 2147483584u) & ~3u, countbits(peers));
    }
}

// Screen probes use table 1, entry 6.
void count_probe_hits(uint tableBase, uint bin)
{
    count_ray_hits(tableBase, 6u, bin);
}
