template <int Simdgroups>
METAL_FUNC float msv_row_inv_rms(float acc, float eps, int axis, threadgroup float* local_sums, uint simd_gid, uint simd_lid) {
  acc = simd_sum(acc);
  if (Simdgroups > 1) {
    if (simd_lid == 0) local_sums[simd_gid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc = simd_sum(simd_lid < Simdgroups ? local_sums[simd_lid] : 0.0f);
  }
  return metal::precise::rsqrt(acc / axis + eps);
}