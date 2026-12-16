// The console groups matching hit IDs across 64 lanes. Its atomic add
// returns no value, so each 32-lane wave can contribute independently.
// The bin counters are in table 1, entry 6. Misses use ID 65535.
void count_probe_hits(uint tableBase, uint bin)
{
    uint peers = WaveMatch(bin).x;
    if (bin != 65535u && WaveGetLaneIndex() == firstbitlow(peers))
    {
        uint slot = table_lists.Load(((tableBase + 192u) >> 5u) * 4u);
        uint shift = view_shifts.Load(min(slot, 2097151u) * 4u);
        uint offset = bin * 4u;
        uint address = shift + offset;
        if (address < shift) address = offset;
        heap_RWByteAddressBuffer(min(slot, NULL_SLOT)).InterlockedAdd(
            min(address, 2147483584u) & ~3u, countbits(peers));
    }
}
