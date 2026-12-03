// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Included after the kernel's Record, buffer helpers and read-only load types.
struct CompressedPage {
  const Record* records;
  const uint8_t *key, *value;
  const float* scales;
};
__device__ __forceinline__ CompressedPage compressed_page(const int64_t* table,
                                                          int page) {
  const auto* row =
      reinterpret_cast<const ConstantU4*>(constant_words(table + page * 4));
  const u4 a = row[0], b = row[1];
  return {reinterpret_cast<const Record*>(((uint64_t)a[1] << 32) | a[0]),
          reinterpret_cast<const uint8_t*>(((uint64_t)a[3] << 32) | a[2]),
          reinterpret_cast<const uint8_t*>(((uint64_t)b[1] << 32) | b[0]),
          reinterpret_cast<const float*>(((uint64_t)b[3] << 32) | b[2])};
}

__device__ __forceinline__ int compressed_index(int pos, int size) {
  if (size == 16) return pos >> 4;
  if (size == 32) return pos >> 5;
  return pos / size;
}
__device__ __forceinline__ int compressed_offset(int pos, int size) {
  if (size == 16) return pos & 15;
  if (size == 32) return pos & 31;
  return pos % size;
}
