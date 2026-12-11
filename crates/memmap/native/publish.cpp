// Standalone AMDGPU kernel compiled by the optional Windows HIP SDK profiler.
// The producer keeps its local result and publishes the same vector to the
// registered host alias. The consumer waits for stream completion before use.
using Vector = unsigned __attribute__((ext_vector_type(4)));
using Global = Vector __attribute__((address_space(1)));
using GlobalBytes = unsigned char __attribute__((address_space(1)));
using GlobalWord = unsigned __attribute__((address_space(1)));

// Execute the benchmark writer on the transfer stream. Full pages can start
// at vector zero because the permutation visits every word exactly once.
extern "C" __attribute__((amdgpu_kernel)) void
mirror_writer(GlobalWord *local, GlobalWord *host, GlobalWord *records,
              unsigned pageMask, unsigned stride, unsigned width, unsigned seed) {
  unsigned chunks = (width + 1023u) >> 10;
  unsigned group = __builtin_amdgcn_workgroup_id_x();
  unsigned page = (seed + group / chunks * stride) & pageMask;
  unsigned chunk = group % chunks, lane = __builtin_amdgcn_workitem_id_x();
  unsigned first = (seed * 67u) & 16383u, base = page * 16384u;
  if (lane == 0 && chunk == 0) {
    unsigned n = ((first & 1023u) + width + 1023u) >> 10;
    unsigned bits = n >= 16 ? 65535u : (1u << n) - 1;
    unsigned rotated = bits << (first >> 10);
    unsigned subpages = (rotated | (rotated >> 16)) & 65535u;
    records[group / chunks] = (page << 16) | subpages;
  }
  if (width == 16384) {
    unsigned at = base + chunk * 1024 + lane * 4;
    Vector key = (Vector)(seed * 17u + at * 3u) + Vector{0, 3, 6, 9};
    Vector value = reinterpret_cast<Global *>(local)[at/4] ^ (key | 1u);
    reinterpret_cast<Global *>(local)[at/4] = value;
    if (host) reinterpret_cast<Global *>(host)[at/4] = value;
  } else {
    for (unsigned i = chunk * 1024 + lane; i < width && i < (chunk+1)*1024; i += 256) {
      unsigned word = (first+i)&16383u;
      unsigned at = base + word;
      unsigned value = local[at] ^ ((seed * 17u + at * 3u) | 1u);
      local[at] = value;
      host[at] = value;
    }
  }
}

// One group owns a 4 KiB block. Each metadata word has one publisher,
// including zero words, so the host sees the complete current dirty set.
extern "C" __attribute__((amdgpu_kernel)) void copy_dirty_bitmap(
    Global *dst, const Global *src, const GlobalWord *mask, GlobalWord *returned) {
  unsigned block = __builtin_amdgcn_workgroup_id_x();
  unsigned lane = __builtin_amdgcn_workitem_id_x();
  unsigned index = block >> 5;
  unsigned word = mask[index];
  bool publish = (block & 31u) == 0;
  bool dirty = (word >> (block & 31u)) & 1u;
  if (publish && lane == 0) returned[index] = word;
  if (dirty) {
    unsigned i = block * 256u + lane;
    Vector a = src[i], b = src[i + 64], c = src[i + 128], d = src[i + 192];
    dst[i] = a; dst[i + 64] = b; dst[i + 128] = c; dst[i + 192] = d;
  }
}

// Each 64-thread group issues up to four independent vector loads per lane.
// Powers of two let us map rows with shifts. The indexed mode preserves guest
// offsets on both sides. The pitched mode starts from a packed source.
extern "C" __attribute__((amdgpu_kernel)) void
copy_tiles(Global *dst, const Global *src, const GlobalWord *pages,
           unsigned rowShift, unsigned pitchShift, unsigned vectorCount) {
  unsigned begin = __builtin_amdgcn_workgroup_id_x() * 256u;
  unsigned lane = __builtin_amdgcn_workitem_id_x();
  Vector registers[4];
  unsigned offsets[4];
#pragma unroll
  for (unsigned part = 0; part < 4; ++part) {
    unsigned i = begin + part * 64u + lane;
    if (i < vectorCount) {
      unsigned row = i >> rowShift, x = i & ((1u << rowShift) - 1);
      unsigned offset =
          pages ? (pages[row] << rowShift) + x : (row << pitchShift) + x;
      offsets[part] = offset;
      registers[part] = src[pages ? offset : i];
    }
  }
#pragma unroll
  for (unsigned part = 0; part < 4; ++part)
    if (begin + part * 64u + lane < vectorCount)
      dst[offsets[part]] = registers[part];
}

// Sixteen lanes share a row up to 64 bytes. Align the destination dwords,
// including when the pitch is odd. Prefix and tail lanes touch payload only.
extern "C" __attribute__((amdgpu_kernel)) void
copy_short_rows(GlobalBytes *dst, const GlobalBytes *src, unsigned width,
                unsigned pitch, unsigned rows) {
  unsigned row = __builtin_amdgcn_workgroup_id_x() * 16u +
                 (__builtin_amdgcn_workitem_id_x() >> 4);
  unsigned lane = __builtin_amdgcn_workitem_id_x() & 15u;
  if (row >= rows)
    return;
  auto out = dst + static_cast<__SIZE_TYPE__>(row) * pitch;
  auto in = src + static_cast<__SIZE_TYPE__>(row) * width;
  unsigned prefix =
      (-static_cast<unsigned>(reinterpret_cast<__UINTPTR_TYPE__>(out))) & 3u;
  prefix = prefix < width ? prefix : width;
  if (lane < prefix)
    out[lane] = in[lane];
  unsigned words = (width - prefix) >> 2;
  if (lane < words) {
    unsigned value;
    __builtin_memcpy(&value, in + prefix + 4 * lane, 4);
    *reinterpret_cast<GlobalWord *>(out + prefix + 4 * lane) = value;
  }
  unsigned tail = prefix + 4 * words;
  if (tail + lane < width)
    out[tail + lane] = in[tail + lane];
}

// Both mirrors retain their original offsets. One launch consumes the sorted
// dirty-page list and copies only those pages, directly across the link.
extern "C" __attribute__((amdgpu_kernel)) void
copy_indexed(Global *destination, const Global *source,
             const unsigned __attribute__((address_space(1))) * pages,
             unsigned pageVectors, unsigned count) {
  unsigned i = __builtin_amdgcn_workgroup_id_x() * 256u +
               __builtin_amdgcn_workitem_id_x();
  if (i < count) {
    unsigned offset = pages[i / pageVectors] * pageVectors + i % pageVectors;
    destination[offset] = source[offset];
  }
}

extern "C" __attribute__((amdgpu_kernel)) void
publish(const Global *source, Global *local, Global *host, unsigned rowVectors,
        unsigned pitchVectors, unsigned vectorCount) {
  unsigned i = __builtin_amdgcn_workgroup_id_x() * 256u +
               __builtin_amdgcn_workitem_id_x();
  if (i < vectorCount) {
    unsigned at = (i / rowVectors) * pitchVectors + (i % rowVectors);
    auto value = source[i];
    local[at] = value;
    host[at] = value;
  }
}
