// Shared by ShallowWaterSim:CS_SurfaceWaveSimFilterX and CS_SurfaceWaveSimFilterY (16 x 16 groups, run here
// as 256 x 1 x 1 numbered the same way, x fastest: no driver thread-ID swizzle).
//
// Both fill a 20 x 20 tile of a 2-D field (the group's pixels and 2 on each side) in LDS, 0 outside the
// field's size, and then smooth along one axis: away from the field's 2-texel border, where either side of
// a pixel is not monotonic (the signs of its two steps sum to 0) the pixel becomes (2c + l + r) / 4.
// The console's sign sums are integers converted to float and compared with 1e-6: the same as == 0.

// The including file includes ../replace/view_heap_layout.hlsli first (the build looks for that line in it).

uint slot(uint word) { return min(word, NULL_SLOT); }
// A CBV-kind constant view: placed in the heap view when its top bit is set, at w << 4, else slot w at 0.
uint cbv_slot(uint w) { return min(select((w >> 31) != 0, HEAP_VIEW_SLOT, w), NULL_SLOT); }
uint cbv_base(uint w) { return select((w >> 31) != 0, w << 4, 0u); }

static const uint SIDE = 20;
groupshared float tile[SIDE * SIDE];

// Tile entry i as its pixel: the group's corner, less 2, plus (i % 20, i / 20).
int2 entry_pixel(uint2 group, uint i)
{
    uint row = i / SIDE;
    return int2(group * 16 - 2) + int2(i - row * SIDE, row);
}

bool inside(int2 q, int2 size) { return (q.x | q.y) >= 0 && q.x < size.x && q.y < size.y; }

// The pixel at tile place c, smoothed along `axis` where the field allows.
float smoothed(int2 c, int2 axis, int2 pixel, int2 size)
{
    float m = tile[c.y * SIDE + c.x];
    if (!(all(pixel > 1) && all(pixel < size - 2)))
        return m;
    int2 l = c - axis, r = c + axis;
    float l1 = tile[l.y * SIDE + l.x], l2 = tile[(l.y - axis.y) * SIDE + l.x - axis.x];
    float r1 = tile[r.y * SIDE + r.x], r2 = tile[(r.y + axis.y) * SIDE + r.x + axis.x];
    // precise (Update 4; it reaches back through the tile into the fill too): mad() at the console's FMA site.
    precise float ml = m - l1, ll = l1 - l2, rr = r2 - r1, rm = r1 - m;
    bool bend = sign(ml) + sign(ll) == 0 || sign(rr) + sign(rm) == 0;
    precise float smooth = (mad(2.0f, m, l1) + r1) * 0.25f;
    return select(bend, smooth, m);
}
