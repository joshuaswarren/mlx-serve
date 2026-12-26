inline uint tf_key(float v) { uint b = as_type<uint>(v); return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
inline float tf_val(uint k) { uint b = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k; return as_type<float>(b); }
inline ulong tf_mix(ulong x) {
  x ^= x >> 30; x *= 0xBF58476D1CE4E5B9UL; x ^= x >> 27; x *= 0x94D049BB133111EBUL; return x ^ (x >> 31);
}
inline float tf_uniform(ulong seed, uint pos, uint id) {
  ulong x = tf_mix(seed + 0x9E3779B97F4A7C15UL);
  x = tf_mix(x ^ (ulong(pos) * 0xD1B54A32D192ED03UL));
  x = tf_mix(x ^ ulong(id));
  return (float(uint(x >> 41)) + 0.5f) * (1.0f / 8388608.0f);
}
template <typename T>
inline float4 tf_load4(const device T* p, uint v, float inv_t) {
  return float4(((const device metal::vec<T, 4>*)p)[v]) * inv_t;
}
template <typename T>
inline float4 tf_load4(const constant T* p, uint v, float inv_t) {
  return float4(((const constant metal::vec<T, 4>*)p)[v]) * inv_t;
}
inline void tf_hist_add(threadgroup atomic_uint* hist, bool in, uint bin, uint lane) {
  const uint mm = uint(metal::simd_vote::vote_t(metal::simd_ballot(in)));
  if (mm == 0u) return;
  const ushort fl = ushort(metal::ctz(mm));
  const uint b0 = metal::simd_shuffle(bin, fl);
  const uint m0 = uint(metal::simd_vote::vote_t(metal::simd_ballot(in && bin == b0)));
  if (in) {
    if (bin == b0) {
      if (lane == fl) metal::atomic_fetch_add_explicit(&hist[b0], metal::popcount(m0), metal::memory_order_relaxed);
    } else {
      metal::atomic_fetch_add_explicit(&hist[bin], 1u, metal::memory_order_relaxed);
    }
  }
}