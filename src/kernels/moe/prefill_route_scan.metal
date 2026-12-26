// Scan experts within each SIMD group, then add the totals of earlier groups.
threadgroup uint totals[(E + 31) / 32];
const uint lane = thread_index_in_threadgroup;
const uint nb = uint(counts_shape[0]) / E;
uint prefix[(E + 255) / 256];
for (uint base = 0; base < E; base += 256) {
  const uint e = base + lane;
  uint total = 0;
  if (e < E) for (uint b = 0; b < nb; ++b) total += counts[b * E + e];
  prefix[base / 256] = simd_prefix_exclusive_sum(total);
  const uint group_total = simd_sum(total);
  if ((lane & 31) == 0 && e < E) totals[e / 32] = group_total;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint e = lane; e < E; e += 256) {
  uint run = prefix[e / 256];
  for (uint j = 0; j < e / 32; ++j) run += totals[j];
  for (uint b = 0; b < nb; ++b) {
    offsets[b * E + e] = run;
    run += counts[b * E + e];
  }
}