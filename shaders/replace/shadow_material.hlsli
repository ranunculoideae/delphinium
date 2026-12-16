// Shadow flags for each five-bit G-buffer material tag. The trace
// passes use the same mapping, including zero flags for tags 30 and 31.
uint shadow_material_flags(uint tag)
{
    static const uint materialFlags[32] = {
        0u, 1u, 4u, 2u, 64u, 16u, 128u, 8u,
        4096u, 512u, 16384u, 32768u, 98304u, 5u, 32769u, 98305u,
        3u, 4097u, 12u, 44u, 10u, 1058u, 1570u, 576u,
        32832u, 33280u, 135168u, 135184u, 262144u, 8224u, 0u, 0u,
    };
    return materialFlags[tag];
}
