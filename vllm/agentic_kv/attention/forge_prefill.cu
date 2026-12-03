// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Ported from serving/source_stack/kernels/forge_suffix_kernel.py.
// Preserve fused MFMA/online-softmax and hi/lo reconstruction; replace exact
// tail loads with native paged loads. No host preparation or statistics
// kernels.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <stdint.h>
#include <queue>
#include <vector>
#include <algorithm>
#include <array>

using BF16 = __hip_bfloat16;
typedef float f2 __attribute__((ext_vector_type(2)));  // -> v_pk_*_f32
// Native 4-wide vector: a row load stays ONE <4 x float> load through ISel
// (HIP's float4 is a struct that SROA splits into scalars, which the pre-RA
// scheduler then places / re-merges by use proximity).
typedef float f4 __attribute__((ext_vector_type(4)));
typedef uint32_t u2 __attribute__((ext_vector_type(2)));
typedef uint32_t u16 __attribute__((ext_vector_type(16)));
struct alignas(16) Record {
  uint16_t pk, pv;
  __half gk, gv;
  int32_t ks, vs;
};
static_assert(sizeof(Record) == 16);
// Scores are kept in log2 units: scale (1/16) * log2(e) folded into the score
// so all softmax exponentials are a single native v_exp_f32.
constexpr float SCORE_SCALE = 0.0625f * 1.4426950408889634f;
__device__ __forceinline__ float fexp2(float x) {
  return __builtin_amdgcn_exp2f(x);
}
// Split partials: *normalised* y rows (y / l, a convex combination of v rows,
// so FP16 is range-safe) stored as FP16 [row][6][256] (512-B pitch) and a
// separate contiguous FP32 (m, l) stream [row][6][2] that the combine's pass 1
// reads coalesced; the combine weights each row by exp2(m_i - M) * l_i.
constexpr int STRIDE = 256;
constexpr int META_STRIDE = 10;
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
  h2 r = {(_Float16)a, (_Float16)b};
  return __builtin_bit_cast(uint32_t, r);
}
__device__ __forceinline__ f2 unpack_h2(uint32_t u) {
  h2 r = __builtin_bit_cast(h2, u);
  return f2{(float)r.x, (float)r.y};
}

__device__ __forceinline__ float wave_sum(float x) {
#pragma unroll
  for (int d = 1; d < 64; d *= 2) x += __shfl_xor(x, d, 64);
  return x;
}
__device__ __forceinline__ float readlane(float v, int l) {
  return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), l));
}
// Cross-lane exchanges on the VALU (no LDS round trip): xor 1/2 = quad_perm,
// xor 8 = row_ror:8, xor 4 = row_shl:4 (banks 0,2) + row_shr:4 (banks 1,3); xor
// 16/32 use the gfx950 permlane swaps on a register pair (each lane ends up
// with both halves of one register).
template <int CTRL, int BANK>
__device__ __forceinline__ float dppv(float v) {
  return __int_as_float(
      __builtin_amdgcn_update_dpp(0, __float_as_int(v), CTRL, 0xf, BANK, true));
}
template <int CTRL, int BANK>
__device__ __forceinline__ float dppi(float old, float v) {
  return __int_as_float(__builtin_amdgcn_update_dpp(
      __float_as_int(old), __float_as_int(v), CTRL, 0xf, BANK, false));
}
__device__ __forceinline__ float xor1(float v) { return dppv<0xB1, 0xf>(v); }
__device__ __forceinline__ float xor2(float v) { return dppv<0x4E, 0xf>(v); }
__device__ __forceinline__ float xor8(float v) { return dppv<0x128, 0xf>(v); }
// v + xor4(v) as two arithmetic DPP adds (banks 0,2 read lane+4 via row_shl,
// banks 1,3 read lane-4 via row_shr); the second op fills the banks the first
// left untouched, so no zero-init. The leading s_nop covers the VALU-write ->
// DPP-read hazard the compiler cannot see inside the asm.
__device__ __forceinline__ float add_xor4(float v) {
  float d;
  asm("s_nop 1\n\t"
      "v_add_f32_dpp %0, %1, %1 row_shl:4 row_mask:0xf bank_mask:0x5 "
      "bound_ctrl:1\n\t"
      "v_add_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xa "
      "bound_ctrl:1"
      : "=&v"(d)
      : "v"(v));
  return d;
}
__device__ __forceinline__ void swap32(float& a, float& b) {
  auto r = __builtin_amdgcn_permlane32_swap(__float_as_int(a),
                                            __float_as_int(b), false, false);
  a = __int_as_float(r[0]);
  b = __int_as_float(r[1]);
}
__device__ __forceinline__ void swap16(float& a, float& b) {
  auto r = __builtin_amdgcn_permlane16_swap(__float_as_int(a),
                                            __float_as_int(b), false, false);
  a = __int_as_float(r[0]);
  b = __int_as_float(r[1]);
}
// Hadamard butterfly stage over lane bit 5 / bit 4 for a register pair: after
// the swap each lane holds (own, partner) of one register and computes the sum
// (lower lane's result) and the difference (upper lane's result). The results
// are NOT swapped back: the lower lanes keep both results of register a and the
// upper lanes both results of register b, i.e. the stage exchanges the lane bit
// with slot bit 0. The K side of the whole kernel works in that permuted dim
// order (see KPERM in prepare), so nothing has to be undone.
__device__ __forceinline__ void bfly32(float& a, float& b) {
  swap32(a, b);
  float s = a + b, d = a - b;
  a = s;
  b = d;
}
__device__ __forceinline__ void bfly16(float& a, float& b) {
  swap16(a, b);
  float s = a + b, d = a - b;
  a = s;
  b = d;
}

// Six simultaneous 64-lane sums with one transposed tree: each stage halves the
// live values where possible; the six totals land in lanes 0/8/16/32/40/48 of
// the returned register (head g <-> lane HEAD_LANE[g]; lanes 24/56 hold
// duplicates of heads 2/5 and are never read). Stage order is lane bit 5
// (permlane32 swaps), bit 3 (bank-masked DPP adds: DPP banks are lane bits 2-3,
// so bank_mask 0x3 / 0xc address the bit-3-clear / bit-3-set lanes and the two
// adds merge a0 and a1 into one register with no select), bit 4 (one permlane16
// swap), then bits 2, 1, 0.
__device__ __forceinline__ float reduce6(const float (&x)[6], int lane) {
  float a0 = x[0], s0 = x[3], a1 = x[1], s1 = x[4], a2 = x[2], s2 = x[5];
  swap32(a0, s0);
  a0 += s0;
  swap32(a1, s1);
  a1 += s1;
  swap32(a2, s2);
  a2 += s2;  // lo: x0,x1,x2  hi: x3,x4,x5
  float b0, b1;
  asm("s_nop 1\n\t"
      "v_add_f32_dpp %0, %2, %2 row_ror:8 row_mask:0xf bank_mask:0x3 "
      "bound_ctrl:1\n\t"  // bit3=0: x0 | x3
      "v_add_f32_dpp %0, %3, %3 row_ror:8 row_mask:0xf bank_mask:0xc "
      "bound_ctrl:1\n\t"  // bit3=1: x1 | x4
      "v_add_f32_dpp %1, %4, %4 row_ror:8 row_mask:0xf bank_mask:0xf "
      "bound_ctrl:1"  // x2 | x5
      : "=&v"(b0), "=&v"(b1)
      : "v"(a0), "v"(a1), "v"(a2));
  swap16(b0, b1);
  float c0 = b0 + b1;  // rows: (x0|x1) x2 (x3|x4) x5
  c0 = add_xor4(c0);
  c0 += xor2(c0);
  c0 += xor1(c0);
  return c0;
}
__device__ __forceinline__ constexpr int head_lane(int g) {
  return g < 3 ? g * 8 : (g + 1) * 8;
}
// Lazy online-softmax reference: the per-head reference m_ref only moves when a
// score exceeds it by more than TAU (log2 units), so the 24-accumulator rescale
// is skipped on almost every token. Weights stay <= 2^TAU per token;
// combine/moments normalise against the published (m_ref, denom), so p is
// unchanged. Non-head lanes carry a large finite reference so exp2(s - m_ref) =
// 0 and alpha = 1 there.
constexpr float LAZY_TAU = 16.f;
constexpr float NONHEAD_REF = 3.0e38f;
// K residual: byte of four 2-bit codes -> LDS table (codebook values with the
// two in-lane Hadamard stages pre-applied) -> 4 DPP stages + 2 permlane-swap
// stages complete the unnormalised 256-point Walsh-Hadamard; the caller applies
// the per-row kscale = norm / ||c|| * 1/16. Stages over lane bits 0, 1, 3 are
// fused DPP FMAs (partner * sg + self): on lanes with the bit set this yields
// self - partner = -(partner - self), i.e. the exact butterfly up to a per-lane
// sign
// (-1)^popcount(lane & 0b1011) that every later stage carries through unchanged
// (both inputs of each later butterfly agree on bits 0, 1, 3); that lane sign
// is folded into the stored K-side operands (banks_k, tail_k) and the query by
// prepare / the prologue, so no per-token sign multiply is needed. The four
// in-register stages are one asm block (the compiler cannot fuse DPP into
// v_fmac because the FMA is still VOP3 when its DPP combiner runs): stage-major
// / register-minor order puts >= 3 VALU between every write of a register and
// its next DPP read, so only the leading s_nop is needed. Stage over lane bit 2
// has a DPP-bank-granular sign pattern, so it is two arithmetic DPP ops (banks
// 0,2: partner + v; banks 1,3: partner - v), same pairing as add_xor4 above,
// into fresh registers. Only two fresh registers are needed: once a0 / a1 have
// been consumed by their own xor-4 pair they take the results of a2 / a3 (every
// DPP read stays >= 3 VALU behind the last write of its source), which keeps
// the loop's register peak (this stage) two VGPRs lower.
#define FWHT_FMAC(R, SG, CTRL)                \
  "v_fmac_f32_dpp " R ", " R ", " SG " " CTRL \
  " row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
#define FWHT_X4(D, R)                                      \
  "v_add_f32_dpp " D ", " R ", " R                         \
  " row_shl:4 row_mask:0xf bank_mask:0x5 bound_ctrl:1\n\t" \
  "v_sub_f32_dpp " D ", " R ", " R                         \
  " row_shr:4 row_mask:0xf bank_mask:0xa bound_ctrl:1\n\t"
__device__ __forceinline__ void residual_k(const f4 t, const float (&sg)[4],
                                           float (&v)[4]) {
  float a0 = t.x, a1 = t.y, a2 = t.z, a3 = t.w, d0, d1;
  asm("s_nop 1\n\t" FWHT_FMAC("%0", "%6", "quad_perm:[1,0,3,2]")
          FWHT_FMAC("%1", "%6", "quad_perm:[1,0,3,2]")
              FWHT_FMAC("%2", "%6", "quad_perm:[1,0,3,2]") FWHT_FMAC(
                  "%3", "%6", "quad_perm:[1,0,3,2]")
                  FWHT_FMAC("%0", "%7", "quad_perm:[2,3,0,1]") FWHT_FMAC(
                      "%1", "%7", "quad_perm:[2,3,0,1]")
                      FWHT_FMAC("%2", "%7", "quad_perm:[2,3,0,1]") FWHT_FMAC(
                          "%3", "%7", "quad_perm:[2,3,0,1]") FWHT_X4("%4", "%0")
                          FWHT_X4("%5", "%1") FWHT_X4("%0", "%2") FWHT_X4(
                              "%1", "%3") FWHT_FMAC("%4", "%8", "row_ror:8")
                              FWHT_FMAC("%5", "%8", "row_ror:8")
                                  FWHT_FMAC("%0", "%8", "row_ror:8")
                                      FWHT_FMAC("%1", "%8", "row_ror:8")
      : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3), "=&v"(d0), "=&v"(d1)
      : "v"(sg[0]), "v"(sg[1]), "v"(sg[3]));
  v[0] = d0;
  v[1] = d1;
  v[2] = a0;
  v[3] = a1;
  bfly16(v[0], v[1]);
  bfly16(v[2], v[3]);
  bfly32(v[0], v[1]);
  bfly32(v[2], v[3]);
}

// K-side physical dim order (KPERM in prepare): lane l reads K-residual byte
// rho(l) (lane bits 3 and 5 swapped) and, after the swap-back-free permlane
// stages, holds the logical dims {D, D+32, D+2, D+34} with D(l) = l4 | (l&7)<<2
// | l5<<6 | l3<<7 in its four slots. The rotary partner (dim bit 5) is thus
// in-lane: slot pairs (0,1) and (2,3) rotate with (cos, sin) of dims D and D+2.
// Rotary table row (prepare-built, ROT_STRIDE floats per prefix position, score
// scale folded in):
//   16 quads (cos[D], cos[D+2], sin[D], sin[D+2]) for the rotary lanes
//   {0..7, 16..23} in rank order rank = (l&7) | l4<<3, then one identity quad
//   (1, 1, 0, 0) at float 64 for all other lanes.
constexpr int ROT_STRIDE = 68;

// Per-token row loads go through buffer resources (SGPR quads built once per
// block): the address is resource base + soffset (the wave-uniform row byte
// offset, 32-bit SALU arithmetic) + voffset (the lane's loop-invariant byte
// offset), so a token costs no VALU address instructions at all. A global load
// would need either a 64-bit VALU add or a per-token zero-extension of the lane
// offset. Raw buffer (stride 0), num_records = 0xFFFFFFFF (no clamping), word 3
// = 0x00020000 (gfx9-family 32-bit data format, the value CK uses for gfx90a /
// gfx94x / gfx950).
constexpr int BUF_WORD3 = 0x00020000;
__device__ __forceinline__ __amdgpu_buffer_rsrc_t make_rsrc(const void* base) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(base), 0, -1,
                                           BUF_WORD3);
}
__device__ __forceinline__ f4 buffer_load16(__amdgpu_buffer_rsrc_t r,
                                            uint32_t voff, uint32_t soff) {
  return __builtin_bit_cast(
      f4, __builtin_amdgcn_raw_buffer_load_b128(r, voff, soff, 0));
}
// Structured (stride 16 / 8) resources for the anchor and tail rows: the lane
// index goes through vindex (idxen), so the row loads share the plain `lane`
// VGPR with the residual byte loads and no per-lane byte offset has to be held.
__device__ __forceinline__ __amdgpu_buffer_rsrc_t
make_rsrc_rows(const void* base, int stride) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(base),
                                           (short)stride, -1, BUF_WORD3);
}
// (clang exposes no __builtin for the structured form; the LLVM intrinsics are
// bound by name, as CK does)
__device__ f4 llvm_struct_buffer_load_f32x4(
    __amdgpu_buffer_rsrc_t rsrc, int vindex, int voffset, int soffset,
    int aux) __asm("llvm.amdgcn.struct.ptr.buffer.load.v4f32");
__device__ u2 llvm_struct_buffer_load_i32x2(
    __amdgpu_buffer_rsrc_t rsrc, int vindex, int voffset, int soffset,
    int aux) __asm("llvm.amdgcn.struct.ptr.buffer.load.v2i32");
__device__ __forceinline__ f4 buffer_load16_lane(__amdgpu_buffer_rsrc_t r,
                                                 int lane, uint32_t soff) {
  return llvm_struct_buffer_load_f32x4(r, lane, 0, (int)soff, 0);
}
__device__ __forceinline__ u2 buffer_load8_lane(__amdgpu_buffer_rsrc_t r,
                                                int lane, uint32_t soff) {
  return llvm_struct_buffer_load_i32x2(r, lane, 0, (int)soff, 0);
}
struct NativePages {
  const BF16 *key, *value;
  const int32_t* blocks;
  int block_size;
  int64_t block_stride, token_stride, head_stride;
};
struct Owner {  // wave-uniform per-(owner, head) state hoisted out of the token
                // loop
  const Record* __restrict__ records;
  const uint8_t* __restrict__ vres;
  const float* __restrict__ kscale;
  __amdgpu_buffer_rsrc_t rk, rv, rbk, rbv, rrot, rtk,
      rtv;  // K/V residual streams, this bank's K/V anchors, rotary table,
            // tails
  __amdgpu_buffer_rsrc_t rks;   // kscale stream (fused_y: wave-uniform buffer
                                // load instead of s_load, see issue_pair)
  __amdgpu_buffer_rsrc_t rrec;  // record stream (fused_y: one-tile-ahead
                                // wave-uniform buffer load, see issue_pair)
  uint32_t koff, voff,
      toff;  // 32-bit offsets of this (owner, head) inside the shared streams
  NativePages pages;
  int n;
  const int64_t* compressed;
  int compressed_size;
};
// Opaque-value barrier: forces the operands to be materialised here (keeps the
// residual lookups ahead of the wave-uniform branches so the compiler cannot
// sink the loads back into them). The quad is a native 4-wide vector (one
// ds_read_b128 / global_load_dwordx4), so the whole register quad is pinned at
// once.
__device__ __forceinline__ void pin4(f4& t) { asm volatile("" : "+v"(t)); }

// Every lane in a wave consumes the same16byte token record. Explicitly
// scalarize its four bit-packed words after the ordinary memory load.
__device__ __forceinline__ Record uniform_record(const Record& r) {
  const uint32_t a = (uint32_t)r.pk | ((uint32_t)r.pv << 16);
  const uint32_t b = (uint32_t)__half_as_ushort(r.gk) |
                     ((uint32_t)__half_as_ushort(r.gv) << 16);
  const uint32_t c = (uint32_t)r.ks, d = (uint32_t)r.vs;
  const uint32_t ua = __builtin_amdgcn_readfirstlane(a),
                 ub = __builtin_amdgcn_readfirstlane(b);
  const uint32_t uc = __builtin_amdgcn_readfirstlane(c),
                 ud = __builtin_amdgcn_readfirstlane(d);
#ifdef ANCHOR_UNIFORM_AUDIT
  if (__ballot(a == ua && b == ub && c == uc && d == ud) != ~0ull)
    __builtin_trap();
#endif
  return Record{(uint16_t)ua,
                (uint16_t)(ua >> 16),
                __ushort_as_half((uint16_t)ub),
                __ushort_as_half((uint16_t)(ub >> 16)),
                (int32_t)uc,
                (int32_t)ud};
}

// Owner payload is immutable for the duration of a launch. The descriptor's
// integer-to-pointer cast otherwise loses LLVM's read-only address-space fact.
// Let the compiler schedule its scalar loads and waits, rather than embedding
// asynchronous SMEM instructions in divergent control flow.
typedef uint32_t __attribute__((address_space(4))) ConstantU32;
typedef uint32_t u4 __attribute__((ext_vector_type(4)));
typedef u4 __attribute__((address_space(4))) ConstantU4;
__device__ __forceinline__ const ConstantU32* constant_words(const void* ptr) {
  const uint64_t raw = (uint64_t)ptr;
  const uint64_t uniform =
      ((uint64_t)__builtin_amdgcn_readfirstlane((uint32_t)(raw >> 32)) << 32) |
      (uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)raw);
  return reinterpret_cast<const ConstantU32*>(uniform);
}
__device__ __forceinline__ Record load_record_readonly(const Record* base,
                                                       int pos) {
  const u4 words =
      *reinterpret_cast<const ConstantU4*>(constant_words(base + pos));
  const uint32_t a = words[0], b = words[1], c = words[2], d = words[3];
#ifdef ANCHOR_UNIFORM_AUDIT
  const Record raw = base[pos];
  if (__ballot(a == ((uint32_t)raw.pk | ((uint32_t)raw.pv << 16)) &&
               b == ((uint32_t)__half_as_ushort(raw.gk) |
                     ((uint32_t)__half_as_ushort(raw.gv) << 16)) &&
               c == (uint32_t)raw.ks && d == (uint32_t)raw.vs) != ~0ull)
    __builtin_trap();
#endif
  return Record{(uint16_t)a,
                (uint16_t)(a >> 16),
                __ushort_as_half((uint16_t)b),
                __ushort_as_half((uint16_t)(b >> 16)),
                (int32_t)c,
                (int32_t)d};
}

#include "compressed_pages.cuh"

template <bool COMPRESSED>
__device__ __forceinline__ Owner page_owner(const Owner& owner, int pos) {
  Owner o = owner;
  if constexpr (COMPRESSED) {
    if (pos < o.n) {
      const auto page = compressed_page(
          o.compressed, compressed_index(pos, o.compressed_size));
      o.records = page.records;
      o.rrec = make_rsrc(page.records);
      o.rk = make_rsrc(page.key);
      o.rv = make_rsrc(page.value);
      o.vres = page.value;
      o.kscale = page.scales;
      o.rks = make_rsrc(page.scales);
      o.koff = o.voff = 0;
    }
  }
  return o;
}
template <bool COMPRESSED>
__device__ __forceinline__ int record_position(const Owner& o, int pos) {
  if constexpr (COMPRESSED) {
    return compressed_offset(pos, o.compressed_size);
  }
  return pos;
}

// One memory round trip per token: every per-token load (residual code bytes,
// scalar kscale / V header, rotary quads, anchor rows) is issued before the
// first wait. Residual rows are clamped to row 0 for tokens without a residual
// (always in-bounds: prepare appends a dummy row to each stream); only the
// Hadamard / apply arithmetic stays behind the wave-uniform branches.
using sb8 = __bf16 __attribute__((ext_vector_type(8)));
typedef __bf16 bf2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ uint32_t pack_bf2(__bf16 a, __bf16 b) {
  bf2 r = {a, b};
  return __builtin_bit_cast(uint32_t, r);
}
// K tile [16 tokens][256 dims]: 16-B chunk XOR over all 16 rows so a QK
// B-fragment read (16 columns x 4 kg) touches all 64 banks; the store side (4
// consecutive dims per lane, one b64) stays a permutation.
__device__ __forceinline__ int skaddr(int r, int d) {
  return r * 256 + (d ^ ((r & 15) * 8));
}
// V tile, dim-major [256 dim rows][16 tokens] with the dim rows permuted (vrow)
// and the 8-token half XOR-swizzled (bit 5 XOR bit 0 of the dim), so that (a)
// the paired token store of lane L (dims 4L..4L+3) spreads over 16 banks (4-way
// instead of 16-way) and (b) the PV B-fragment read (16 columns x one 8-token
// half per 16-lane group) is conflict-free: for the 16 columns c of row block
// D, vrow%8 covers every residue exactly twice and the two colliding columns
// differ in bit 0 of c, so keying the half swap on d&1 separates them into 16
// distinct 4-bank slots. The store side (d = 4*lane+j, d&1 = j&1 uniform per
// instruction) only sees a constant half flip per instruction.
__device__ __forceinline__ int vrow(int d) {
  return (d & 0xE0) | ((d & 3) << 3) | (((d >> 2) & 7) ^ ((d & 3) << 1));
}
__device__ __forceinline__ int svaddr(int d, int t) {
  return vrow(d) * 16 + (t ^ ((((d >> 5) & 1) ^ (d & 1)) * 8));
}
// P tile [96 rows][40]: 80-B row pitch (no XOR, conflict-free A-fragment read).
// Columns 0..15 hold the bf16 hi of the probabilities and 16..31 their bf16
// residual (lo), so the K=32 PV MFMA computes hi*V + lo*V in one instruction
// (lanes kg 2,3 read the lo half of P against the same V tokens as kg 0,1).
// Columns 32..39 are never read.
constexpr int PSTRIDE = 40;
__device__ __forceinline__ int spaddr(int r, int t) { return r * PSTRIDE + t; }
// max over the 16-lane row via DPP (same lane pattern as add_xor4: xor 4 is
// row_shl / row_shr on bank halves).
__device__ __forceinline__ float max_xor4(float v) {
  float d;
  asm("s_nop 1\n\t"
      "v_max_f32_dpp %0, %1, %1 row_shl:4 row_mask:0xf bank_mask:0x5 "
      "bound_ctrl:1\n\t"
      "v_max_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xa "
      "bound_ctrl:1"
      : "=&v"(d)
      : "v"(v));
  return d;
}
__device__ __forceinline__ float row16_max(float v) {
  v = fmaxf(v, xor1(v));
  v = fmaxf(v, xor2(v));
  v = max_xor4(v);
  return fmaxf(v, xor8(v));
}
__device__ __forceinline__ float row16_sum(float v) {
  v += xor1(v);
  v += xor2(v);
  v = add_xor4(v);
  return v + xor8(v);
}
// QK of one 16-token tile for the wave's 16 query rows: 8 K chunks (16x16x32
// bf16), hi K fragments always, lo K fragments (the bf16 residual of the
// reconstructed K) only when the tile holds compressed tokens (LOWK). Exact
// tail / suffix rows are bf16 already, so an all-plain tile has kl == 0 and
// runs half the reads and MFMAs. Double-buffered B-fragment reads: the
// ds_read_b128s of group g+1 are issued before the MFMAs of group g. A memory
// clobber cannot enforce that (it orders memory ops only; the register-only
// MFMAs float above it and the reads re-sink next to their uses), so the
// pipeline shape is dictated to the machine scheduler with sched_group_barrier
// after the unrolled block: DS reads of groups 0+1, MFMAs of group 0, reads of
// group 2, MFMAs of group 1, ... (0x100 = DS read, 0x008 = MFMA).
// SIInsertWaitcnts then emits partial lgkmcnt waits, so each MFMA group waits
// only for its own reads. Only LOWK=true is instantiated (see the call site);
// the LOWK=false shape is kept for a plain-tile arm (kl first vs kh first so
// SimplifyCFG would not hoist the common reads out of two arms and break both
// pipelines).
template <bool LOWK>
__device__ __forceinline__ f4 qk_tile(const __bf16* kh, const __bf16* kl,
                                      const sb8 (&cached_q)[8], int column,
                                      int kg) {
  f4 score = {0, 0, 0, 0}, low = {0, 0, 0, 0};
  constexpr int QG =
      2;  // chunks per group: 2*QG reads in flight ahead of the MFMAs
  sb8 kb[2][QG], kbl[2][QG];
#pragma unroll
  for (int i = 0; i < QG; ++i) {
    const int d = i * 32 + kg * 8;
    if constexpr (LOWK)
      kbl[0][i] = *reinterpret_cast<const sb8*>(kl + skaddr(column, d));
    kb[0][i] = *reinterpret_cast<const sb8*>(kh + skaddr(column, d));
  }
#pragma unroll
  for (int grp = 0; grp < 8 / QG; ++grp) {
    if (grp + 1 < 8 / QG) {
#pragma unroll
      for (int i = 0; i < QG; ++i) {
        const int d = ((grp + 1) * QG + i) * 32 + kg * 8;
        if constexpr (LOWK)
          kbl[(grp + 1) & 1][i] =
              *reinterpret_cast<const sb8*>(kl + skaddr(column, d));
        kb[(grp + 1) & 1][i] =
            *reinterpret_cast<const sb8*>(kh + skaddr(column, d));
      }
    }
#pragma unroll
    for (int i = 0; i < QG; ++i) {
      const sb8 a = cached_q[grp * QG + i];
#if defined(__HIP_DEVICE_COMPILE__)
      score = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, kb[grp & 1][i], score,
                                                      0, 0, 0);
      if constexpr (LOWK)
        low = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, kbl[grp & 1][i], low,
                                                      0, 0, 0);
#endif
    }
  }
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr int R = LOWK ? 2 : 1;  // reads / MFMAs per chunk; a group of QG
                                   // chunks is QG*R reads and QG*R MFMAs
  __builtin_amdgcn_sched_group_barrier(0x100, 2 * QG * R,
                                       0);  // DS reads: groups 0+1
  __builtin_amdgcn_sched_group_barrier(0x008, QG * R, 0);  // MFMA group 0
  __builtin_amdgcn_sched_group_barrier(0x100, QG * R, 0);  // DS reads group 2
  __builtin_amdgcn_sched_group_barrier(0x008, QG * R, 0);  // MFMA group 1
  __builtin_amdgcn_sched_group_barrier(0x100, QG * R, 0);  // DS reads group 3
  __builtin_amdgcn_sched_group_barrier(0x008, QG * R, 0);  // MFMA group 2
  __builtin_amdgcn_sched_group_barrier(0x008, QG * R, 0);  // MFMA group 3
#endif
  if constexpr (LOWK) {
#pragma unroll
    for (int j = 0; j < 4; ++j) score[j] += low[j];
  }
  return score;
}
// Paired decode of the wave's two adjacent tokens (2w, 2w+1 of a 16-token
// tile), split in two phases so the loads of tile i+1 are in flight across the
// whole compute of tile i (QK / softmax / PV read only LDS, so no vmcnt wait
// falls inside them):
//   issue_pair : both records (SMEM, the only wait of this phase: the per-type
//   loads need the record fields), then
//                every load of both tokens (residual bytes, kscale / V header,
//                rotary quad, anchor rows; exact tail / suffix rows parked in
//                the anchor slots). Nothing else is waited for. kscale / header
//                travel as wave-uniform buffer loads (vmcnt) rather than
//                s_loads so no SMEM is pending during the QK LDS pipeline (an
//                in-flight s_load forces its partial lgkmcnt waits to
//                lgkmcnt(0)).
//   finish_pair: LUT lookups, Hadamard / rotary / dequant arithmetic, hi-lo
//   split, K/V tile stores.
// Token types are wave-uniform; all per-type loads stay behind their own branch
// (no speculative traffic). The live set between the phases is 2 x (rq, ak, av)
// + 2 x (kby, vby, ksc, hdr) = 32 VGPRs + the two records (SGPRs).
struct Pending {
  Record r[2];
  f4 rq[2], ak[2], av[2];
  uint32_t kby[2], vby[2], hdr[2], ksc[2];
};
// Records travel one tile ahead as wave-uniform buffer loads (vmcnt-tracked,
// like kscale / header): the pair for tile i+2 is fetched at the top of tile i
// into two VGPR quads and scalarised with readfirstlane when tile i+1 is
// issued, so no SMEM round trip sits between the barrier and the token loads
// (the s_load pair waited lgkmcnt(0) there, exposed for every wave at once
// since all of them leave the barrier together) and no s_load is pending during
// the LDS pipelines. The clamp keeps every load in bounds; a clamped record is
// never applied (fields are consumed only under pos<n). Positions at or past n
// leave the quads untouched (defined, stale, never consumed).
__device__ __forceinline__ u4 load_record_quad(const Owner& o, int pos) {
  return __builtin_bit_cast(
      u4, __builtin_amdgcn_raw_buffer_load_b128(
              o.rrec, 0u, (uint32_t)min(pos, o.n - 1) * 16u, 0));
}
__device__ __forceinline__ Record record_from_quad(const u4 w) {
  const uint32_t a = __builtin_amdgcn_readfirstlane(w.x),
                 b = __builtin_amdgcn_readfirstlane(w.y);
  const uint32_t c = __builtin_amdgcn_readfirstlane(w.z),
                 d = __builtin_amdgcn_readfirstlane(w.w);
  return Record{(uint16_t)a,
                (uint16_t)(a >> 16),
                __ushort_as_half((uint16_t)b),
                __ushort_as_half((uint16_t)(b >> 16)),
                (int32_t)c,
                (int32_t)d};
}
// The precise variant keeps the SMEM record pair (its SGPR budget is already at
// the limit: the VGPR form pushed it to ~57 SGPR spills with v_writelane inside
// the tile loop), so the prefetch is a no-op there.
template <bool PRECISE, bool COMPRESSED>
__device__ __forceinline__ void prefetch_records(const Owner& o, int pos0,
                                                 u4 (&recv)[2]) {
  if constexpr (!PRECISE) {
    if (pos0 < o.n) {
      const auto current = page_owner<COMPRESSED>(o, pos0);
      // Pairs are aligned to two tokens and even-sized pages never split one.
      const int local = record_position<COMPRESSED>(o, pos0);
      recv[0] = load_record_quad(current, local);
      recv[1] = load_record_quad(current, local + 1);
    }
  }
}
template <bool PRECISE, bool COMPRESSED>
__device__ __forceinline__ void issue_pair(
    const Owner& o, __amdgpu_buffer_rsrc_t srk, __amdgpu_buffer_rsrc_t srv,
    int pos0, int end, int prior, int h, uint32_t vstride, int lane,
    uint32_t offr, Pending& P, u4 (&recv)[2]) {
  const int n = o.n;
  const auto current = page_owner<COMPRESSED>(o, pos0);
  const int local = record_position<COMPRESSED>(o, pos0);
  // Both records of the pair were prefetched one tile ago (record fields are
  // only consumed inside the pos<n branches, so a clamped record is never
  // applied); the pair of the next tile goes out now. Precise: both records in
  // one SMEM block with clamped positions (one round trip for the pair).
  P.r[0] = Record{0, 0, __half(), __half(), -1, -1};
  P.r[1] = P.r[0];
  if constexpr (PRECISE) {
    if (pos0 < n && pos0 < end) {
      P.r[0] = load_record_readonly(current.records, local);
      P.r[1] =
          load_record_readonly(current.records, local + min(1, n - pos0 - 1));
    }
  } else {
    if (pos0 < n && pos0 < end) {
      P.r[0] = record_from_quad(recv[0]);
      P.r[1] = record_from_quad(recv[1]);
    }
    prefetch_records<PRECISE, COMPRESSED>(o, pos0 + 16, recv);
  }
// Pending fields are left unassigned on the branches that do not load them:
// finish_pair reads each field only under the same type predicate, so
// zero-initialising them here would only cost one v_mov per dword per tile.
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int pos = pos0 + it;
    if (pos < end) {
      if (pos < n) {
        const uint32_t kb = (uint32_t)max(P.r[it].ks, 0),
                       vb = (uint32_t)max(P.r[it].vs, 0);
        const uint32_t krow = current.koff + (kb << 6),
                       vrow = current.voff + vb * 68u;
        P.kby[it] = __builtin_amdgcn_raw_buffer_load_b8(
            current.rk, (uint32_t)lane, krow, 0);
        P.vby[it] = __builtin_amdgcn_raw_buffer_load_b8(
            current.rv, (uint32_t)lane, vrow, 0);
        P.ksc[it] =
            __builtin_amdgcn_raw_buffer_load_b32(current.rks, 0u, kb * 4u, 0);
        P.hdr[it] =
            __builtin_amdgcn_raw_buffer_load_b32(current.rv, 0u, vrow + 64u, 0);
        P.rq[it] = buffer_load16(o.rrot, offr,
                                 (uint32_t)pos * (uint32_t)(ROT_STRIDE * 4));
        P.ak[it] =
            buffer_load16_lane(o.rbk, lane, (uint32_t)P.r[it].pk * 1024u);
        P.av[it] =
            buffer_load16_lane(o.rbv, lane, (uint32_t)P.r[it].pv * 1024u);
      } else {
        const int rel = pos - n;
        const int block = o.pages.blocks[rel / o.pages.block_size];
        const int64_t off = (int64_t)block * o.pages.block_stride +
                            (rel % o.pages.block_size) * o.pages.token_stride +
                            h * o.pages.head_stride;
        const BF16* kr = o.pages.key + off;
        const BF16* vr = o.pages.value + off;
        const int dq = ((lane & 7) << 2) | (((lane >> 5) & 1) << 6) |
                       (((lane >> 3) & 1) << 7);
        const u2* kp = reinterpret_cast<const u2*>(kr + dq);
        const u2 lo = kp[0], hi = kp[8],
                 vv = reinterpret_cast<const u2*>(vr)[lane];
        const unsigned sh = (lane & 16) ? 16u : 0u;
        const unsigned sign =
            (__builtin_popcount(lane & 0xB) & 1) ? 0x8000u : 0u;
        const unsigned k0 = ((lo.x >> sh) & 0xffffu) ^ sign,
                       k1 = ((hi.x >> sh) & 0xffffu) ^ sign;
        const unsigned k2 = ((lo.y >> sh) & 0xffffu) ^ sign,
                       k3 = ((hi.y >> sh) & 0xffffu) ^ sign;
        P.ak[it].x = __uint_as_float(k0 | (k1 << 16));
        P.ak[it].y = __uint_as_float(k2 | (k3 << 16));
        P.av[it].x = __uint_as_float(vv.x);
        P.av[it].y = __uint_as_float(vv.y);
        P.kby[it] = 0u;
        P.vby[it] = 0u;
      }
    } else {
      P.kby[it] = 0u;
      P.vby[it] = 0u;
      P.ak[it].x = 0.f;
      P.ak[it].y = 0.f;
      P.av[it].x = 0.f;
      P.av[it].y = 0.f;
    }  // zero plain row (see finish_pair)
  }
}
// Pairwise bf16 packing: one v_cvt_pk_bf16_f32 (RNE, same rounding as the
// scalar __bf16(float) it replaces) per two values; the hi/lo split takes the
// residual against the packed hi halves (shift / mask back to fp32) and packs
// it the same way: 5 VALU per pair instead of the 8 the scalar form costs.
__device__ __forceinline__ uint32_t cvt_pk_bf16(float x, float y) {
  const f2 v = {x, y};
  return __builtin_bit_cast(uint32_t, __builtin_convertvector(v, bf2));
}
__device__ __forceinline__ void split_pk_bf16(float x, float y, uint32_t& hi,
                                              uint32_t& lo) {
  hi = cvt_pk_bf16(x, y);
  lo = cvt_pk_bf16(x - __uint_as_float(hi << 16),
                   y - __uint_as_float(hi & 0xffff0000u));
}
// K / V of one compressed token from its gathered codebook rows: packed K hi /
// lo row and fp32 V (packed across the pair below).
__device__ __forceinline__ void compressed_token(const Pending& P, int it,
                                                 const f4 tk, const f4 tv,
                                                 const float (&sg)[4], u2& kp,
                                                 u2& klp, float (&vv)[4]) {
  float k[4], v[4];
  const float gamma = __half2float(P.r[it].gk), g = __half2float(P.r[it].gv);
  k[0] = gamma * P.ak[it].x;
  k[1] = gamma * P.ak[it].y;
  k[2] = gamma * P.ak[it].z;
  k[3] = gamma * P.ak[it].w;
  v[0] = g * P.av[it].x;
  v[1] = g * P.av[it].y;
  v[2] = g * P.av[it].z;
  v[3] = g * P.av[it].w;
  if (P.r[it].ks >= 0) {
    const float ksc = __uint_as_float(P.ksc[it]);
    float res[4];
    residual_k(tk, sg, res);
#pragma unroll
    for (int d = 0; d < 4; ++d) k[d] = fmaf(ksc, res[d], k[d]);
  }
  {
    f2 ka = {k[0], k[1]}, kb = {k[2], k[3]}, ta, tb;
    const f2 cp = {P.rq[it].x, P.rq[it].y}, sp = {P.rq[it].z, P.rq[it].w};
    asm("v_pk_mul_f32 %2, %5, %0 op_sel:[0,1] op_sel_hi:[0,0]\n\t"
        "v_pk_mul_f32 %3, %5, %1 op_sel:[1,1] op_sel_hi:[1,0]\n\t"
        "v_pk_fma_f32 %0, %4, %0, %2 op_sel_hi:[0,1,1] neg_lo:[0,0,1]\n\t"
        "v_pk_fma_f32 %1, %4, %1, %3 op_sel:[1,0,0] op_sel_hi:[1,1,1] "
        "neg_lo:[0,0,1]"
        : "+v"(ka), "+v"(kb), "=&v"(ta), "=&v"(tb)
        : "v"(cp), "v"(sp));
    k[0] = ka.x;
    k[1] = ka.y;
    k[2] = kb.x;
    k[3] = kb.y;
  }
  if (P.r[it].vs >= 0) {
    const uint32_t hdr = P.hdr[it];
    const float scale =
        __half2float(__ushort_as_half((unsigned short)(hdr & 0xffffu)));
    const float minimum =
        __half2float(__ushort_as_half((unsigned short)(hdr >> 16)));
    v[0] = fmaf(scale, tv.x, v[0] + minimum);
    v[1] = fmaf(scale, tv.y, v[1] + minimum);
    v[2] = fmaf(scale, tv.z, v[2] + minimum);
    v[3] = fmaf(scale, tv.w, v[3] + minimum);
  }
  uint32_t h0, l0, h1, l1;
  split_pk_bf16(k[0], k[1], h0, l0);
  split_pk_bf16(k[2], k[3], h1, l1);
  kp = u2{h0, h1};
  klp = u2{l0, l1};
  vv[0] = v[0];
  vv[1] = v[1];
  vv[2] = v[2];
  vv[3] = v[3];
}
// Exact (tail / suffix) token: rows stay unscaled bf16 (the softmax applies
// SCORE_SCALE per column), so the loaded bf16 pairs are the K hi row as stored
// and the K lo row is zero; V goes through fp32 so the cross-token pack is one
// form.
__device__ __forceinline__ void plain_token(const Pending& P, int it, u2& kp,
                                            u2& klp, float (&vv)[4]) {
  const uint32_t vx = __float_as_uint(P.av[it].x),
                 vy = __float_as_uint(P.av[it].y);
  kp = u2{__float_as_uint(P.ak[it].x), __float_as_uint(P.ak[it].y)};
  klp = u2{0u, 0u};
  vv[0] = __uint_as_float(vx << 16);
  vv[1] = __uint_as_float(vx & 0xffff0000u);
  vv[2] = __uint_as_float(vy << 16);
  vv[3] = __uint_as_float(vy & 0xffff0000u);
}
// K rows of both tokens, then the V tile: dword j of this lane's V row holds
// dim lane*4+j of token 0 (low half) and token 1 (high half), one v_cvt_pk per
// dword (plus the lo residual pair in the precise variant).
template <bool PRECISE>
__device__ __forceinline__ void store_pair(const u2 (&kp)[2],
                                           const u2 (&klp)[2],
                                           const float (&vv)[2][4], int wave,
                                           int lane, __bf16* kh, __bf16* kl,
                                           __bf16* vh, __bf16* vl) {
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int local = 2 * wave + it;
    *reinterpret_cast<u2*>(kh + skaddr(local, lane * 4)) = kp[it];
    *reinterpret_cast<u2*>(kl + skaddr(local, lane * 4)) = klp[it];
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane * 4 + j;
    if constexpr (PRECISE) {
      uint32_t hi, lo;
      split_pk_bf16(vv[0][j], vv[1][j], hi, lo);
      *reinterpret_cast<uint32_t*>(vh + svaddr(d, 2 * wave)) = hi;
      *reinterpret_cast<uint32_t*>(vl + svaddr(d, 2 * wave)) = lo;
    } else
      *reinterpret_cast<uint32_t*>(vh + svaddr(d, 2 * wave)) =
          cvt_pk_bf16(vv[0][j], vv[1][j]);
  }
}
template <bool PRECISE>
__device__ __forceinline__ void finish_pair(const Pending& P,
                                            const f4* __restrict__ tables,
                                            const float (&sg)[4], int pos0,
                                            int end, int n, int wave, int lane,
                                            __bf16* kh, __bf16* kl, __bf16* vh,
                                            __bf16* vl) {
  // LUT gathers of both tokens before any arithmetic, unconditionally:
  // issue_pair sets kby / vby to 0 for tokens that are not compressed (one
  // broadcast ds_read of row 0 each, never applied), so the quads are defined
  // on every path and pinning them costs nothing (a gather under a per-token
  // branch whose value is consumed under another branch made the compiler
  // materialise the undefined arm: 8 v_mov per tile).
  f4 tk[2], tv[2];
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    tk[it] = tables[P.kby[it]];
    tv[it] = tables[256 + P.vby[it]];
  }
  pin4(tk[0]);
  pin4(tv[0]);
  pin4(tk[1]);
  pin4(tv[1]);
  // Two arms, each writing the packed K row (hi, lo) directly and leaving fp32
  // V for the cross-token pack in store_pair. Rows at pos >= end take the plain
  // arm on zero bf16 pairs (issue_pair) and come out as exact zeros: they are
  // masked in the softmax, but their V rows still enter the PV MFMA at P = 0
  // and must stay finite (the buffer may hold anything on the first tile). A
  // third zero-fill arm cost a three-way register join (hoisted zero constants
  // plus ~6 v_mov per tile on the compressed path).
  u2 kp[2], klp[2];
  float vv[2][4];
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int pos = pos0 + it;
    if (pos < min(end, n))
      compressed_token(P, it, tk[it], tv[it], sg, kp[it], klp[it], vv[it]);
    else
      plain_token(P, it, kp[it], klp[it], vv[it]);
  }
  store_pair<PRECISE>(kp, klp, vv, wave, lane, kh, kl, vh, vl);
}
__device__ __forceinline__ int qphysical(int p) {
  const int l = p >> 2, s = p & 3;
  return ((l >> 4) & 1) | ((l & 7) << 2) | (((l >> 5) & 1) << 6) |
         (((l >> 3) & 1) << 7) | ((s & 1) * 32) + ((s >> 1) * 2);
}
// 8 queries *6 grouped heads, three MFMA row groups. All history stays
// compressed outside this one16-token reconstruction tile (64KiB LDS total).
// Launch region = query rows [row_base, row_base+rows) partitioned over `parts`
// token ranges. With parts>1 the kernel writes a region-private partial
// [parts][rows][24][256] (+ ml) merged by fused_merge; with parts==1 it writes
// Y directly (absolute query row). Blocks are issued longest-causal-range first
// (LPT): blockIdx.x = 0 takes the last query tile of the region.
template <bool PRECISE, bool COMPRESSED = false>
__global__ void __launch_bounds__(512)
    fused_y_kernel(const int64_t* owner_ptrs, const int64_t* meta,
                   const int32_t* jobs, const float* rot, const f4* lut,
                   const BF16* query, const BF16* suffix_k,
                   const BF16* suffix_v, float* output, int prior, int splits,
                   int plain_end, int64_t qstride, int64_t vstride, float* ml,
                   float* norm, int parts, int part_tokens, int qtile_start,
                   int rows, NativePages pages) {
  // wave index through readfirstlane: every token-position branch of the tile
  // loop is then provably wave-uniform (scalar branches, and the paired
  // decode's scalar kscale / header values stay in SGPRs across the type join).
  const int h = blockIdx.y,
            qbegin = (gridDim.x - 1 - blockIdx.x) * 16 + qtile_start,
            t = threadIdx.x, lane = t & 63,
            wave = __builtin_amdgcn_readfirstlane(t >> 6), column = lane & 15,
            kg = lane >> 4;
  if (qbegin >= plain_end) return;
  const int64_t* md = meta + h * 10;
  const int n = md[1], part = blockIdx.z, begin = part * part_tokens,
            end = min(begin + part_tokens, prior + min(qbegin + 16, plain_end));
  const int source_bh = h, boff = md[3];
  const int64_t* ptr = owner_ptrs + source_bh * 8;
  uint64_t p[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    uint64_t v = ptr[c];
    const uint32_t lo = __builtin_amdgcn_readfirstlane((uint32_t)v),
                   hi = __builtin_amdgcn_readfirstlane((uint32_t)(v >> 32));
    p[c] = ((uint64_t)hi << 32) | lo;
  }
  Owner o;
  o.pages = pages;
  o.n = n;
  o.compressed = nullptr;
  o.compressed_size = 0;
  if constexpr (COMPRESSED) {
    o.compressed_size = (int)p[7];
    o.compressed = reinterpret_cast<const int64_t*>(p[6]) +
                   h * (n / o.compressed_size) * 4;
    o.records = nullptr;
    o.vres = nullptr;
    o.kscale = nullptr;
    o.koff = o.voff = 0;
    o.rk = make_rsrc(static_cast<const uint8_t*>(nullptr));
    o.rv = make_rsrc(static_cast<const uint8_t*>(nullptr));
  } else {
    o.records = reinterpret_cast<const Record*>(p[0]) + md[0];
    o.vres = reinterpret_cast<const uint8_t*>(p[2]);
    o.koff = md[4];
    o.voff = md[5];
    o.kscale = reinterpret_cast<const float*>(p[3]) + md[9];
    o.rk = make_rsrc(reinterpret_cast<const uint8_t*>(p[1]));
    o.rv = make_rsrc(reinterpret_cast<const uint8_t*>(p[2]));
  }
  o.toff = md[6];
  o.rbk = make_rsrc_rows(reinterpret_cast<const float*>(p[4]) + boff, 16);
  o.rbv = make_rsrc_rows(reinterpret_cast<const float*>(p[5]) + boff, 16);
  o.rrot = make_rsrc(rot);

  o.rks = make_rsrc(o.kscale);
  o.rrec = make_rsrc(o.records);
  const auto srk = make_rsrc_rows(suffix_k, 8),
             srv = make_rsrc_rows(suffix_v, 8);
  // K/V tiles are double-buffered: decode(i+1) writes buffer (i+1)&1 while
  // compute(i) reads buffer i&1, so one barrier per tile covers both hazards
  // (RAW: decode(i+1) precedes barrier i, compute(i+1) follows it; WAR:
  // compute(i) precedes barrier i, decode(i+2) follows it). Each plane is 8 KiB
  // (256-B periodic), so every skaddr / svaddr bank pattern is byte-identical
  // per buffer. P is wave-private (written and read by the same wave inside one
  // tile).
  constexpr int KPLANE = 2 * 16 * 256, VPLANE = (PRECISE ? 2 : 1) * 16 * 256;
  __shared__ __align__(16) f4 tables[512];
  __shared__ __align__(16) __bf16 keys[2 * KPLANE];
  __shared__ __align__(16) __bf16 values[2 * VPLANE];
  __shared__ __align__(16) __bf16 probs[96 * PSTRIDE];
  __bf16* ph = probs;
  if (t < 256) {
    tables[t] = lut[t];
    tables[t + 256] = lut[t + 256];
  }
  sb8 cached_q[8];
  // Q gather: the row index is clamped so every load is unconditional (a
  // guarded load per element compiles to 64 branch + s_waitcnt vmcnt(0) pairs,
  // i.e. 64 serialised memory round trips per block); rows past plain_end are
  // zeroed after the load, so the fetched values are identical.
  if (wave < 6) {
    const int row = wave * 16 + column, qi = qbegin + row / 6, g = row % 6;
    const bool live = qi < plain_end;
    const BF16* qrowp =
        query + (int64_t)min(qi, plain_end - 1) * qstride + (h * 6 + g) * 256;
#pragma unroll
    for (int chunk = 0; chunk < 8; ++chunk) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int pdim = chunk * 32 + kg * 8 + j, l = pdim >> 2, sl = pdim & 3;
        const int d = ((l >> 4) & 1) | ((l & 7) << 2) | (((l >> 5) & 1) << 6) |
                      (((l >> 3) & 1) << 7);
        const int logical = d + (sl & 1) * 32 + (sl >> 1) * 2;
        const float sign = (__builtin_popcount(l & 0xB) & 1) ? -1.f : 1.f;
        const float qv = float(qrowp[logical]) * sign;
        cached_q[chunk][j] = __bf16(live ? qv : 0.f);
      }
    }
  }
  f4 acc[16];
#pragma unroll
  for (int d = 0; d < 16; ++d) acc[d] = f4{0, 0, 0, 0};
  float maximum[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY},
        denom[4] = {0, 0, 0, 0};
  const uint32_t offr =
      (lane & 0x28) ? 256u
                    : (uint32_t)(16 * ((lane & 7) | ((lane >> 4) & 1) << 3));
  const float sg[4] = {(lane & 1) ? -1.f : 1.f, (lane & 2) ? -1.f : 1.f,
                       (lane & 4) ? -1.f : 1.f, (lane & 8) ? -1.f : 1.f};
  // PV B-fragment addresses: svaddr(D*16+column, (kg&1)*8) == vb4[D&3] +
  // (D>>2)*1024 for every D (the dim-row permutation / half swizzle only depend
  // on D&3 and the lane; verified on the host for all D, column, kg), so the 16
  // reads per plane take four per-lane bases plus a ds_read immediate instead
  // of 16 live per-lane addresses.
  int vb4[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) vb4[i] = svaddr(i * 16 + column, (kg & 1) * 8);
  // Record pipeline seed: the pair of tile `begin` (consumed by the prologue
  // issue_pair, which then prefetches begin+16). (Issuing the first tile's
  // loads ahead of the Q gather was measured: the precise variant went to 95
  // SGPR spills with v_writelane in its tile loop and R3 / general got slower,
  // so the prologue order stays.)
  u4 recv[2] = {u4{0u, 0u, 0u, 0u}, u4{0u, 0u, 0u, 0u}};
  prefetch_records<PRECISE, COMPRESSED>(o, begin + 2 * wave, recv);
  __syncthreads();  // tables visible to every wave
  // Prologue: tile `begin` is decoded into buffer 0 before the loop (its loads
  // are the only exposed ones).
  int buf = 0;
  if (begin < end) {
    Pending P;
    issue_pair<PRECISE, COMPRESSED>(o, srk, srv, begin + 2 * wave, end, prior,
                                    h, (uint32_t)vstride, lane, offr, P, recv);
    finish_pair<PRECISE>(P, tables, sg, begin + 2 * wave, end, n, wave, lane,
                         keys, keys + 16 * 256, values, values + 16 * 256);
  }
  __syncthreads();
  for (int base = begin; base < end; base += 16) {
    const __bf16 *kh = keys + buf * KPLANE, *kl = kh + 16 * 256,
                 *vh = values + buf * VPLANE, *vl = vh + 16 * 256;
    // Phase 1 of tile base+16: every load goes out now, so it is in flight
    // across the whole compute of this tile.
    const int nb = base + 16;
    const bool more = nb < end;  // block-uniform
    Pending P;
    if (more)
      issue_pair<PRECISE, COMPRESSED>(o, srk, srv, nb + 2 * wave, end, prior, h,
                                      (uint32_t)vstride, lane, offr, P, recv);
    asm volatile("" ::
                     : "memory");  // loads above stay above; the LDS traffic of
                                   // the compute stays below
    if (wave < 6) {
      // One arm for every tile. (A block-uniform all-plain arm, qk_tile<false>
      // on base >= n, was measured: R4 unchanged within noise and 2-3 % slower
      // on the other cases from the branch / code growth, so it is not taken.)
      const f4 score = qk_tile<true>(kh, kl, cached_q, column, kg);
      // Score scale: compressed tokens carry (1/16)*log2e in the prepare-built
      // rotary table; exact (plain) rows are kept as unscaled bf16 in the K
      // tile and take the factor here, once per column, after the fp32
      // accumulation.
      const int pos = base + column;
      const float cs = pos < n ? 1.f : SCORE_SCALE;
      // Online softmax on the four score rows of this lane group. P is
      // wave-private (rows wave*16..+15 are written and read by the same wave),
      // so no block barrier separates it from the PV MFMAs below.
      float alpha[4];
      bool rescale = false;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int row = wave * 16 + kg * 4 + j, qi = qbegin + row / 6;
        float s = (qi < plain_end && pos < prior + qi + 1 && pos < end)
                      ? score[j] * cs
                      : -INFINITY;
        float nm = row16_max(s);
        nm = fmaxf(nm, maximum[j]);
        alpha[j] = maximum[j] == -INFINITY ? 0.f : fexp2(maximum[j] - nm);
        const float prob = s == -INFINITY ? 0.f : fexp2(s - nm);
        const float sum = row16_sum(prob);
        denom[j] = denom[j] * alpha[j] + sum;
        maximum[j] = nm;
        rescale |= alpha[j] != 1.f;
        const __bf16 hi = __bf16(prob);
        ph[spaddr(row, column)] = hi;
        ph[spaddr(row, column + 16)] = __bf16(prob - float(hi));
      }
      // alpha==1 exactly when the row maximum did not move (exp2(0)); alpha==0
      // only while acc is still zero.
      if (__builtin_amdgcn_ballot_w64(rescale)) {
#pragma unroll
        for (int d = 0; d < 16; ++d) {
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[d][j] *= alpha[j];
        }
      }
      // A fragment: lanes kg 0,1 hold P hi (tokens 0..15), lanes kg 2,3 hold P
      // lo of the same tokens. The P stores above and this A read both go
      // through ph (may-alias to the compiler), so the stores stay ahead of the
      // read in program order and LDS executes a wave's operations in order: no
      // fence is needed here, and a fence would split the scheduling region the
      // PV pipeline below is dictated over.
      const int qrow = wave * 16 + column;
      const sb8 a = *reinterpret_cast<const sb8*>(ph + spaddr(qrow, kg * 8));
      // PV with the same double-buffered group scheme as qk_tile (PG dim blocks
      // per group; the precise variant carries hi+lo V, so a group is PG*R
      // reads and PG*R MFMAs with R = 2). The reads of group g+1 are written
      // before the MFMAs of group g and the shape is pinned with
      // sched_group_barrier after the unrolled block (a memory clobber per
      // group only orders memory ops: the reads re-sink next to their MFMA and
      // every MFMA waits on its own read). B fragment: all 64 lanes read V
      // (lane group kg reads tokens (kg&1)*8.., so kg 2,3 duplicate kg 0,1 and
      // the per-half-wave bank pattern is unchanged).
      constexpr int PG = PRECISE ? 2 : 4, PR = PRECISE ? 2 : 1, NG = 16 / PG;
      sb8 vb[2][PG], vbl[2][PG];
#define LDV(D, B, BL)                                                         \
  {                                                                           \
    B = *reinterpret_cast<const sb8*>(vh + vb4[(D) & 3] + ((D) >> 2) * 1024); \
    if constexpr (PRECISE)                                                    \
      BL = *reinterpret_cast<const sb8*>(vl + vb4[(D) & 3] +                  \
                                         ((D) >> 2) * 1024);                  \
  }
#pragma unroll
      for (int i = 0; i < PG; ++i) LDV(i, vb[0][i], vbl[0][i])
#pragma unroll
      for (int grp = 0; grp < NG; ++grp) {
        if (grp + 1 < NG) {
#pragma unroll
          for (int i = 0; i < PG; ++i)
            LDV((grp + 1) * PG + i, vb[(grp + 1) & 1][i], vbl[(grp + 1) & 1][i])
        }
// fast: (hi+lo)*Vhi in one MFMA; precise adds (hi+lo)*Vlo (all four cross
// terms, 32 MFMAs per tile). The precise group issues the hi MFMAs of both dim
// blocks before the lo ones so consecutive MFMAs never share an accumulator.
#pragma unroll
        for (int i = 0; i < PG; ++i) {
          const int d = grp * PG + i;
#if defined(__HIP_DEVICE_COMPILE__)
          acc[d] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, vb[grp & 1][i],
                                                           acc[d], 0, 0, 0);
#endif
        }
        if constexpr (PRECISE) {
#pragma unroll
          for (int i = 0; i < PG; ++i) {
            const int d = grp * PG + i;
#if defined(__HIP_DEVICE_COMPILE__)
            acc[d] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, vbl[grp & 1][i],
                                                             acc[d], 0, 0, 0);
#endif
          }
        }
      }
#undef LDV
#if defined(__HIP_DEVICE_COMPILE__)
      {
        constexpr int G =
            PG * PR;  // reads / MFMAs per group (4 in both variants)
        __builtin_amdgcn_sched_group_barrier(
            0x100, 1 + 2 * G, 0);  // A fragment + V reads of groups 0 and 1
  #pragma unroll
        for (int g = 0; g < NG - 2; ++g) {
          __builtin_amdgcn_sched_group_barrier(0x008, G, 0);  // MFMA group g
          __builtin_amdgcn_sched_group_barrier(0x100, G,
                                               0);  // V reads of group g+2
        }
        __builtin_amdgcn_sched_group_barrier(0x008, G, 0);  // MFMA group NG-2
        __builtin_amdgcn_sched_group_barrier(0x008, G, 0);  // MFMA group NG-1
      }
#endif
    }
    asm volatile("" ::: "memory");
    // Phase 2 of tile base+16 into the other buffer (its first use of the loads
    // is the LUT gather: the vmcnt wait lands here).
    if (more)
      finish_pair<PRECISE>(
          P, tables, sg, nb + 2 * wave, end, n, wave, lane,
          keys + (buf ^ 1) * KPLANE, keys + (buf ^ 1) * KPLANE + 16 * 256,
          values + (buf ^ 1) * VPLANE, values + (buf ^ 1) * VPLANE + 16 * 256);
    // One barrier per tile: decode(base+16) is complete before anyone reads it,
    // and every wave has left this tile's buffer before decode(base+32)
    // rewrites it in the next iteration.
    __syncthreads();
    buf ^= 1;
  }
  if (wave < 6) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int row = wave * 16 + kg * 4 + j, qi = qbegin + row / 6,
                g = row % 6;
      if (qi < min(plain_end, qtile_start + rows)) {
        // parts>1: region-private partial row; parts==1: output is Y itself,
        // indexed by the absolute query row
        const int64_t orow =
            parts > 1 ? (int64_t)part * rows + (qi - qtile_start) : (int64_t)qi;
#pragma unroll
        for (int d = 0; d < 16; ++d)
          output[(orow * 24 + h * 6 + g) * 256 + d * 16 + column] =
              denom[j] > 0.f ? acc[d][j] / denom[j] : 0.f;
        if (column == 0) {
          if (parts > 1) {
            float* m = ml + (orow * 24 + h * 6 + g) * 2;
            m[0] = maximum[j];
            m[1] = denom[j];
          }
        }
      }
    }
  }
}

__global__ void fused_merge(const float* partial, const float* ml,
                            float* output, float* norm, int S, int parts,
                            int row_base, int rows) {
  const int qh = blockIdx.x, t = threadIdx.x,
            aq = (row_base + qh / 24) * 24 + qh % 24;
  __shared__ float weights[128];
  __shared__ float total, maximum;
  if (t == 0) {
    float m = -INFINITY;
    for (int p = 0; p < parts; ++p)
      m = fmaxf(m, ml[((int64_t)p * rows * 24 + qh) * 2]);
    maximum = m;
  }
  __syncthreads();
  if (t < parts) {
    const float* m = ml + ((int64_t)t * rows * 24 + qh) * 2;
    weights[t] = m[0] == -INFINITY ? 0.f : fexp2(m[0] - maximum) * m[1];
  }
  __syncthreads();
  if (t == 0) {
    float d = 0.f;
    for (int p = 0; p < parts; ++p) d += weights[p];
    total = d;
  }
  __syncthreads();
  float sum = 0.f;
  for (int p = 0; p < parts; ++p)
    sum =
        fmaf(partial[((int64_t)p * rows * 24 + qh) * 256 + t], weights[p], sum);
  output[(int64_t)aq * 256 + t] = sum / total;
}

// Source Forge's launch-cost model, evaluated once during batch preparation.
// This selects GPU workgroups, not vLLM requests. Storage stays bounded by
// slots.
std::vector<int64_t> select_parts(int64_t start, int64_t count,
                                  int64_t max_parts, int64_t slots) {
  TORCH_CHECK(start >= 0 && count > 0 && max_parts >= 1 && max_parts <= 128 &&
              slots > 0);
  auto choose = [&](int rows, int first) {
    if (rows == 0) return 1;
    const int tiles = (rows + 15) / 16;
    auto cost = [&](int parts) {
      const int range = ((start + count + parts * 16 - 1) / (parts * 16)) * 16;
      std::array<double, 256> finish{};
      double span = 0;
      for (int part = 0; part < parts; ++part)
        for (int head = 0; head < 4; ++head)
          for (int block = 0; block < tiles; ++block) {
            const int query = (tiles - 1 - block) * 16 + first;
            const int begin = part * range;
            const int end = std::min<int64_t>(
                begin + range, start + std::min<int64_t>(query + 16, count));
            const double work =
                5.0 + (end > begin ? (end - begin + 15) / 16 : 0);
            std::pop_heap(finish.begin(), finish.end(), std::greater<double>());
            const double done = finish.back() + work;
            finish.back() = done;
            std::push_heap(finish.begin(), finish.end(),
                           std::greater<double>());
            span = std::max(span, done);
          }
      return span + (parts > 1
                         ? (double)parts * rows * 24 * (256 + 2) * 4 / 3.26e6
                         : 0.0);
    };
    int best = 1;
    double minimum = cost(1);
    const int limit = std::min<int64_t>(max_parts, slots / rows);
    for (int parts = 2; parts <= limit; ++parts) {
      const double candidate = cost(parts);
      if (candidate < minimum) {
        minimum = candidate;
        best = parts;
      }
    }
    return best;
  };
  const int fast = std::max<int64_t>(count - 32, 0);
  return {(int64_t)choose(fast, 0), (int64_t)choose(count - fast, fast)};
}

template <bool COMPRESSED>
void prefill(torch::Tensor ptrs, torch::Tensor meta, torch::Tensor rot,
             torch::Tensor lut, torch::Tensor q, torch::Tensor key,
             torch::Tensor value, torch::Tensor blocks, torch::Tensor output,
             torch::Tensor partial, torch::Tensor ml, int64_t start,
             int64_t fast_parts, int64_t tail_parts, bool precise) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 3 &&
              q.size(1) == 24 && q.size(2) == 256);
  TORCH_CHECK(output.scalar_type() == at::kFloat && fast_parts >= 1 &&
              fast_parts <= 128 && tail_parts >= 1 && tail_parts <= 128);
  const int S = q.size(0);
  const int64_t slots =
      std::min(partial.numel() / (24 * 256), ml.numel() / (24 * 2));
  auto stream = at::cuda::getCurrentCUDAStream();
  NativePages pages{reinterpret_cast<const BF16*>(key.data_ptr()),
                    reinterpret_cast<const BF16*>(value.data_ptr()),
                    blocks.data_ptr<int32_t>(),
                    (int)key.size(1),
                    key.stride(0),
                    key.stride(1),
                    key.stride(2)};
#define FY(P, FIRST, ROWS, NP)                                                \
  hipLaunchKernelGGL(                                                         \
      (fused_y_kernel<P, COMPRESSED>), dim3(((ROWS) + 15) / 16, 4, NP),       \
      dim3(512), 0, stream, ptrs.data_ptr<int64_t>(),                         \
      meta.data_ptr<int64_t>(), nullptr, rot.data_ptr<float>(),               \
      reinterpret_cast<const f4*>(lut.data_ptr()),                            \
      reinterpret_cast<const BF16*>(q.data_ptr()), nullptr, nullptr,          \
      NP == 1 ? output.data_ptr<float>() : partial.data_ptr<float>(),         \
      (int)start, 1, (FIRST) + (ROWS), q.stride(0), 0, ml.data_ptr<float>(),  \
      nullptr, NP, ((start + S + NP * 16 - 1) / (NP * 16)) * 16, FIRST, ROWS, \
      pages)
#define MERGE(FIRST, ROWS, NP)                                             \
  if (NP > 1)                                                              \
  hipLaunchKernelGGL(fused_merge, dim3((ROWS) * 24), dim3(256), 0, stream, \
                     partial.data_ptr<float>(), ml.data_ptr<float>(),      \
                     output.data_ptr<float>(), nullptr, S, NP, FIRST, ROWS)
  // Preserve the source's fast-body / precise-last-32 policy. The two regions
  // reuse one bounded partial buffer, ordered by the model stream.
  const int fast = precise ? 0 : std::max(S - 32, 0);
  if (fast > 0) {
    const int np = fast_parts;
    TORCH_CHECK(np == 1 || np * fast <= slots);
    FY(false, 0, fast, np);
    MERGE(0, fast, np);
  }
  const int tail = S - fast;
  const int np = tail_parts;
  TORCH_CHECK(np == 1 || np * tail <= slots);
  FY(true, fast, tail, np);
  MERGE(fast, tail, np);
#undef MERGE
#undef FY
  TORCH_CHECK(hipGetLastError() == hipSuccess, "tiled prefill launch failed");
}
template <bool COMPRESSED>
torch::Tensor prefill_resources() {
  hipFuncAttributes fast, precise;
  TORCH_CHECK(hipFuncGetAttributes(
                  &fast, reinterpret_cast<const void*>(
                             fused_y_kernel<false, COMPRESSED>)) == hipSuccess);
  TORCH_CHECK(
      hipFuncGetAttributes(&precise, reinterpret_cast<const void*>(
                                         fused_y_kernel<true, COMPRESSED>)) ==
      hipSuccess);
  return torch::tensor({(int64_t)fast.numRegs, (int64_t)fast.localSizeBytes,
                        (int64_t)fast.sharedSizeBytes, (int64_t)precise.numRegs,
                        (int64_t)precise.localSizeBytes,
                        (int64_t)precise.sharedSizeBytes});
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("prefill", &prefill<false>);
  m.def("prefill_pages", &prefill<true>);
  m.def("resources", &prefill_resources<false>);
  m.def("resources_pages", &prefill_resources<true>);
  m.def("select_parts", &select_parts);
}
