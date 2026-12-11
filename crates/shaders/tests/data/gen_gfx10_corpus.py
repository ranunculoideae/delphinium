#!/usr/bin/env python3
"""Regenerates gfx10_corpus.txt, the decoder's reference (`gfx10::tests`).

Random GFX10 instruction words, decoded by LLVM's AMDGPU disassembler for
gfx1030 (GFX10.3, RDNA2: the console GPU's generation), sampled down to a
few of every (mnemonic, length) LLVM gives, plus up to 40 of each of the
opcodes the decoder once got wrong. The length is the dwords LLVM consumed (from
llvm-objdump's offsets), not its printed re-encoding.

Output, one line per case: the instruction's dwords (hex), LLVM's length in
dwords, LLVM's mnemonic.

    python3 gen_gfx10_corpus.py [--llvm /usr/lib/llvm-21/bin] [--cpu gfx1030]
"""
import argparse, os, random, re, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor

# (fixed top bits, their count) of each encoding, evenly drawn.
PREFIXES = [(0b0, 1), (0b0111111, 7), (0b0111110, 7), (0b10, 2), (0b1011, 4), (0b101111101, 9),
            (0b101111110, 9), (0b101111111, 9), (0b110010, 6), (0b110011, 6), (0b110101, 6),
            (0b110110, 6), (0b110111, 6), (0b111000, 6), (0b111010, 6), (0b111100, 6),
            (0b111101, 6), (0b111110, 6)]
# Opcodes the decoder lacked or misnamed against gfx1030: keep up to KEEP_PER_KEY
# cases of each of their (mnemonic, length) pairs.
KEEP = re.compile(r'^(image_sample_c?_?cd.*_g16|image_gather4h|v_dot8_i32_i4|v_fmac?_legacy_f32'
                  r'|image_bvh(64)?_intersect_ray)$')
PER_KEY = 2
KEEP_PER_KEY = 40


def norm(mnemonic):
    return re.sub(r'_(e32|e64|sdwa|dpp)$', '', mnemonic)


def cases(rng, n):
    out = []
    for i in range(n):
        v, bits = PREFIXES[i % len(PREFIXES)]
        ws = [(v << (32 - bits)) | rng.getrandbits(32 - bits)] + [rng.getrandbits(32) for _ in range(4)]
        if rng.random() < 0.5:
            ws[1] &= 0x00FF_FFFF
        out.append(ws)
    # image_bvh(64)_intersect_ray: LLVM takes them only with dmask 0xf, r128,
    # no d16/tfe/lwe; vary the opcode, NSA dwords, a16 and registers.
    for _ in range(n // 1000):
        # Opcode 0xe6 or 0xe7: bits 24:18 its low 7 bits, bit 0 its top bit.
        w0 = 0xF000_0000 | (0x66 | rng.getrandbits(1)) << 18 | 1 | rng.getrandbits(2) << 1
        w0 |= 0xF << 8 | 1 << 15 | 1 << 12
        w1 = rng.getrandbits(8) | rng.getrandbits(8) << 8 | rng.getrandbits(5) << 16 | rng.getrandbits(1) << 30
        out.append([w0, w1] + [rng.getrandbits(32) for _ in range(3)])
    return out


def decode(llvm, cpu, chunk):
    pad = 8
    stride = (5 + pad) * 4
    with tempfile.TemporaryDirectory() as d:
        with open(f'{d}/t.s', 'w') as f:
            f.write('.text\n')
            for ws in chunk:
                f.write('.long ' + ','.join(f'0x{w:08x}' for w in ws + [0xBF800000] * pad) + '\n')
        subprocess.run([f'{llvm}/llvm-mc', '-arch=amdgcn', f'-mcpu={cpu}', '-filetype=obj', f'{d}/t.s',
                        '-o', f'{d}/t.o'], check=True)
        r = subprocess.run([f'{llvm}/llvm-objdump', '-d', f'--mcpu={cpu}', f'{d}/t.o'],
                           capture_output=True, text=True)
    if r.returncode != 0:
        if len(chunk) == 1:
            return [('-', 0)]
        h = len(chunk) // 2
        return decode(llvm, cpu, chunk[:h]) + decode(llvm, cpu, chunk[h:])
    at = {}
    for line in r.stdout.splitlines():
        m = re.match(r'\s*(\S+).*//\s*([0-9A-F]{12}):((?: [0-9A-F]{8})+)\s*$', line)
        if m:
            at[int(m.group(2), 16)] = (m.group(1), len(m.group(3).split()))
    return [at.get(i * stride, ('-', 0)) for i in range(len(chunk))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--llvm', default='/usr/lib/llvm-21/bin')
    ap.add_argument('--cpu', default='gfx1030')
    ap.add_argument('--n', type=int, default=400_000)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gfx10_corpus.txt'))
    a = ap.parse_args()
    rng = random.Random(a.seed)
    all_cases = cases(rng, a.n)
    chunks = [all_cases[i:i + 2000] for i in range(0, len(all_cases), 2000)]
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        res = [x for part in pool.map(lambda c: decode(a.llvm, a.cpu, c), chunks) for x in part]
    taken = {}
    lines = []
    for ws, (name, n) in zip(all_cases, res):
        if n == 0 or name in ('-', '?', '.long'):
            continue
        key = (name, n)
        # MUBUF/MTBUF soffset 255: LLVM takes a literal there; see `gfx10::tests`.
        soffset_literal = ws[0] >> 26 in (0x38, 0x3A) and ws[1] >> 24 == 0xFF
        if soffset_literal or taken.get(key, 0) < (KEEP_PER_KEY if KEEP.match(norm(name)) else PER_KEY):
            taken[key] = taken.get(key, 0) + 1
            lines.append(' '.join(f'{w:08x}' for w in ws[:n]) + f' {n} {name}\n')
    with open(a.out, 'w', newline='\n') as f:
        f.writelines(lines)
    print(f'{len(lines)} cases, {len(taken)} (mnemonic, length) pairs -> {a.out}')


if __name__ == '__main__':
    main()
