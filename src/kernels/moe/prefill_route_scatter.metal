// One bit per route, as in decode_route: only earlier bits of this expert count.
threadgroup atomic_uint masks[8][E];
const uint lane = thread_index_in_threadgroup;
const uint block = threadgroup_position_in_grid.x;
const uint i = block * 256 + lane;
const uint key = i < uint(ids_shape[0]) ? ids[i] : 0xffffffffu;
const uint group = lane / 32;
const uint bit = 1u << (lane & 31);
for (uint j = lane; j < 8 * E; j += 256) atomic_store_explicit(&masks[j / E][j % E], 0u, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (key < E) atomic_fetch_or_explicit(&masks[group][key], bit, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
if (key >= E) return;
uint rank = popcount(atomic_load_explicit(&masks[group][key], memory_order_relaxed) & (bit - 1u));
for (uint j = 0; j < group; ++j) rank += popcount(atomic_load_explicit(&masks[j][key], memory_order_relaxed));
const uint pos = offsets[block * E + key] + rank;
inverse[i] = pos;
sorted[pos] = key;
lhs[pos] = i / TOPK;