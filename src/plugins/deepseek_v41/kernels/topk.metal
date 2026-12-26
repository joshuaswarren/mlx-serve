constexpr uint NSG = uint(TG) / 32u;
constexpr uint NB_MAX = 2048u;
constexpr uint GT_CAP = (K <= 1024) ? uint(K) : 4u;
constexpr uint EQ_CAP = (K <= 1024) ? ((uint(K) > 512u) ? uint(K) : (uint(K) < 256u ? 256u : 512u)) : 4u;
const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int l = threadgroup_position_in_grid.y, n = x_shape[1];
const auto xr = x + size_t(l) * n;
threadgroup atomic_uint hist[NB_MAX], t_cnt[2];
threadgroup uint tg_gt[GT_CAP], tg_eq_k[EQ_CAP], tg_eq_i[EQ_CAP];
threadgroup uint t_sel[3], part_g[NSG], part_e[NSG];

uint prefix = 0u, hmask = 0u, krem = uint(K), bin_cnt = uint(n);
bool exact_ge = false, tg_collect = false;
int stop_pass = 0;

for (int pass = 0; pass < 3; ++pass) {
  const uint shift = (pass == 0) ? 21u : ((pass == 1) ? 10u : 0u);
  const uint nb = (pass < 2) ? 2048u : 1024u;
  const uint bmask = nb - 1u;
  for (uint b = tid; b < nb; b += uint(TG)) atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (pass == 0) {
    for (int i = int(tid); i < n; i += TG) {
      atomic_fetch_add_explicit(&hist[dsv41_key(xr[i]) >> 21], 1u, metal::memory_order_relaxed);
    }
  } else {
    for (int i = int(tid); i < n; i += TG) {
      const uint k = dsv41_key(xr[i]);
      if ((k & hmask) == prefix) atomic_fetch_add_explicit(&hist[(k >> shift) & bmask], 1u, metal::memory_order_relaxed);
    }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const uint b_per_t = nb / uint(TG);
  const uint hi = (nb - 1u) - tid * b_per_t;
  uint tot = 0u;
  for (uint j = 0u; j < b_per_t; ++j) tot += atomic_load_explicit(&hist[hi - j], metal::memory_order_relaxed);
  const uint sg_bef = metal::simd_prefix_exclusive_sum(tot);
  if (lane == 31u) part_g[sg] = sg_bef + tot;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint v = (lane < NSG) ? part_g[lane] : 0u;
    const uint o = metal::simd_prefix_exclusive_sum(v);
    if (lane < NSG) part_g[lane] = o;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const uint before = part_g[sg] + sg_bef;
  if (before < krem && before + tot >= krem) {
    uint acc = before, j = 0u, c = 0u;
    for (; j < b_per_t; ++j) {
      c = atomic_load_explicit(&hist[hi - j], metal::memory_order_relaxed);
      if (acc + c >= krem) break;
      acc += c;
    }
    t_sel[0] = prefix | ((hi - j) << shift);
    t_sel[1] = krem - acc;
    t_sel[2] = c;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  prefix = t_sel[0];
  krem = t_sel[1];
  bin_cnt = t_sel[2];
  hmask |= (bmask << shift);
  stop_pass = pass;
  if (bin_cnt == krem) { exact_ge = true; break; }
  if constexpr (K <= 1024) {
    if (bin_cnt <= EQ_CAP) { tg_collect = true; break; }
  }
}

if constexpr (K <= 1024) {
  if (exact_ge || tg_collect) {
    if (tid < 2u) atomic_store_explicit(&t_cnt[tid], 0u, metal::memory_order_relaxed);
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (int i = int(tid); i < n; i += TG) {
      const uint key = dsv41_key(xr[i]);
      if (key >= prefix) {
        if (exact_ge || (key & hmask) > prefix) {
          const uint p = atomic_fetch_add_explicit(&t_cnt[0], 1u, metal::memory_order_relaxed);
          tg_gt[p] = uint(i);
        } else {
          const uint p = atomic_fetch_add_explicit(&t_cnt[1], 1u, metal::memory_order_relaxed);
          tg_eq_k[p] = key;
          tg_eq_i[p] = uint(i);
        }
      }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (!exact_ge) {
      const uint cnt_eq = bin_cnt;
      for (int p = stop_pass + 1; p < 3 && bin_cnt > 32u; ++p) {
        const uint shift = (p == 1) ? 10u : 0u;
        const uint nb = (p == 1) ? 2048u : 1024u;
        const uint bmask = nb - 1u;
        for (uint b = tid; b < nb; b += uint(TG)) atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < cnt_eq; idx += uint(TG)) {
          const uint k = tg_eq_k[idx];
          if ((k & hmask) == prefix) atomic_fetch_add_explicit(&hist[(k >> shift) & bmask], 1u, metal::memory_order_relaxed);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        const uint b_per_t = nb / uint(TG);
        const uint hi = (nb - 1u) - tid * b_per_t;
        uint tot = 0u;
        for (uint j = 0u; j < b_per_t; ++j) tot += atomic_load_explicit(&hist[hi - j], metal::memory_order_relaxed);
        const uint sg_bef = metal::simd_prefix_exclusive_sum(tot);
        if (lane == 31u) part_g[sg] = sg_bef + tot;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (sg == 0u) {
          const uint v = (lane < NSG) ? part_g[lane] : 0u;
          const uint o = metal::simd_prefix_exclusive_sum(v);
          if (lane < NSG) part_g[lane] = o;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        const uint before = part_g[sg] + sg_bef;
        if (before < krem && before + tot >= krem) {
          uint acc = before, j = 0u, c = 0u;
          for (; j < b_per_t; ++j) {
            c = atomic_load_explicit(&hist[hi - j], metal::memory_order_relaxed);
            if (acc + c >= krem) break;
            acc += c;
          }
          t_sel[0] = prefix | ((hi - j) << shift);
          t_sel[1] = krem - acc;
          t_sel[2] = c;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        const uint new_prefix = t_sel[0];
        const uint new_krem = t_sel[1];
        const uint new_cnt = t_sel[2];
        const uint new_hmask = hmask | (bmask << shift);
        for (uint idx = tid; idx < cnt_eq; idx += uint(TG)) {
          const uint k = tg_eq_k[idx];
          if ((k & hmask) == prefix && (k & new_hmask) > new_prefix) {
            const uint pos = atomic_fetch_add_explicit(&t_cnt[0], 1u, metal::memory_order_relaxed);
            tg_gt[pos] = tg_eq_i[idx];
          }
        }
        prefix = new_prefix;
        krem = new_krem;
        hmask = new_hmask;
        bin_cnt = new_cnt;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (bin_cnt == krem) {
          for (uint idx = tid; idx < cnt_eq; idx += uint(TG)) {
            const uint k = tg_eq_k[idx];
            if ((k & hmask) == prefix) {
              const uint pos = atomic_fetch_add_explicit(&t_cnt[0], 1u, metal::memory_order_relaxed);
              tg_gt[pos] = tg_eq_i[idx];
            }
          }
          exact_ge = true;
          threadgroup_barrier(metal::mem_flags::mem_threadgroup);
          break;
        }
      }
      if (!exact_ge) {
        const uint m = bin_cnt;
        if (m < cnt_eq) {
          if (tid == 0u) atomic_store_explicit(&t_cnt[1], 0u, metal::memory_order_relaxed);
          threadgroup_barrier(metal::mem_flags::mem_threadgroup);
          for (uint idx = tid; idx < cnt_eq; idx += uint(TG)) {
            const uint k = tg_eq_k[idx];
            if ((k & hmask) == prefix) {
              const uint p = atomic_fetch_add_explicit(&t_cnt[1], 1u, metal::memory_order_relaxed);
              atomic_store_explicit(&hist[p], k, metal::memory_order_relaxed);
              atomic_store_explicit(&hist[m + p], tg_eq_i[idx], metal::memory_order_relaxed);
            }
          }
          threadgroup_barrier(metal::mem_flags::mem_threadgroup);
          for (uint idx = tid; idx < m; idx += uint(TG)) {
            tg_eq_k[idx] = atomic_load_explicit(&hist[idx], metal::memory_order_relaxed);
            tg_eq_i[idx] = atomic_load_explicit(&hist[m + idx], metal::memory_order_relaxed);
          }
          threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
        const uint cnt_gt = atomic_load_explicit(&t_cnt[0], metal::memory_order_relaxed);
        for (uint idx = tid; idx < m; idx += uint(TG)) {
          const uint mk = tg_eq_k[idx], mi = tg_eq_i[idx];
          uint rank = 0u;
          for (uint j = 0u; j < m; ++j) {
            const uint jk = tg_eq_k[j], ji = tg_eq_i[j];
            rank += uint(jk > mk || (jk == mk && ji < mi));
          }
          if (rank < krem) tg_gt[cnt_gt + rank] = mi;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      }
    }
    if constexpr (K <= 64) {
      for (uint idx = tid; idx < uint(K); idx += uint(TG)) {
        const uint v = tg_gt[idx];
        uint r = 0u;
        for (uint j = 0u; j < uint(K); ++j) r += uint(tg_gt[j] < v);
        out[size_t(l) * K + r] = int(v);
      }
    } else {
      const uint shift_idx = (n <= int(NB_MAX)) ? 0u : (21u - clz(uint(n - 1)));
      for (uint b = tid; b < NB_MAX; b += uint(TG)) atomic_store_explicit(&hist[b], 0u, metal::memory_order_relaxed);
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      for (uint idx = tid; idx < uint(K); idx += uint(TG)) {
        atomic_fetch_add_explicit(&hist[tg_gt[idx] >> shift_idx], 1u, metal::memory_order_relaxed);
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      const uint b_per_t = NB_MAX / uint(TG);
      const uint b0 = tid * b_per_t;
      uint tot = 0u;
      for (uint j = 0u; j < b_per_t; ++j) tot += atomic_load_explicit(&hist[b0 + j], metal::memory_order_relaxed);
      const uint sg_bef = metal::simd_prefix_exclusive_sum(tot);
      if (lane == 31u) part_g[sg] = sg_bef + tot;
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      if (sg == 0u) {
        const uint v = (lane < NSG) ? part_g[lane] : 0u;
        const uint o = metal::simd_prefix_exclusive_sum(v);
        if (lane < NSG) part_g[lane] = o;
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      uint acc = part_g[sg] + sg_bef;
      for (uint j = 0u; j < b_per_t; ++j) {
        const uint c = atomic_load_explicit(&hist[b0 + j], metal::memory_order_relaxed);
        atomic_store_explicit(&hist[b0 + j], acc, metal::memory_order_relaxed);
        acc += c;
      }
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      if (shift_idx == 0u) {
        for (uint idx = tid; idx < uint(K); idx += uint(TG)) {
          const uint v = tg_gt[idx];
          out[size_t(l) * K + atomic_load_explicit(&hist[v], metal::memory_order_relaxed)] = int(v);
        }
      } else {
        for (uint idx = tid; idx < uint(K); idx += uint(TG)) {
          const uint v = tg_gt[idx];
          const uint p = atomic_fetch_add_explicit(&hist[v >> shift_idx], 1u, metal::memory_order_relaxed);
          tg_eq_k[p] = v;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < uint(K); idx += uint(TG)) {
          const uint v = tg_eq_k[idx];
          const uint b = v >> shift_idx;
          const uint lo = (b == 0u) ? 0u : atomic_load_explicit(&hist[b - 1u], metal::memory_order_relaxed);
          const uint hi = atomic_load_explicit(&hist[b], metal::memory_order_relaxed);
          uint r = lo;
          for (uint j = lo; j < hi; ++j) r += uint(tg_eq_k[j] < v);
          out[size_t(l) * K + r] = int(v);
        }
      }
    }
    return;
  }
}

const int c_sg = (((n + int(NSG) - 1) / int(NSG)) + 31) & ~31;
const int s0 = int(sg) * c_sg;
const int s1 = metal::min(n, s0 + c_sg);

uint sg_g = 0u, sg_e = 0u;
for (int base = s0; base < s1; base += 32) {
  const int i = base + int(lane);
  const bool in = i < s1;
  const uint k = in ? dsv41_key(xr[i]) : 0u;
  sg_g += uint(in && (exact_ge ? (k >= prefix) : (k > prefix)));
  sg_e += uint(in && !exact_ge && (k == prefix));
}
sg_g = metal::simd_sum(sg_g);
sg_e = metal::simd_sum(sg_e);
if (lane == 0u) { part_g[sg] = sg_g; part_e[sg] = sg_e; }
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (sg == 0u) {
  const uint gv = (lane < NSG) ? part_g[lane] : 0u;
  const uint ev = (lane < NSG) ? part_e[lane] : 0u;
  const uint eb = metal::simd_prefix_exclusive_sum(ev);
  const uint tk = eb >= krem ? 0u : metal::min(ev, krem - eb);
  const uint off = metal::simd_prefix_exclusive_sum(gv + tk);
  if (lane < NSG) { part_g[lane] = off; part_e[lane] = tk; }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
uint pos = part_g[sg];
const uint take = part_e[sg];
if (sg_g == 0u && take == 0u) return;
uint taken = 0u;
const uint lmask = (1u << lane) - 1u;
for (int base = s0; base < s1; base += 32) {
  const int i = base + int(lane);
  const bool in = i < s1;
  const uint k = in ? dsv41_key(xr[i]) : 0u;
  const bool is_g = in && (exact_ge ? (k >= prefix) : (k > prefix));
  const bool is_e = in && !exact_ge && (k == prefix);
  const uint em = uint(metal::simd_vote::vote_t(metal::simd_ballot(is_e)));
  const uint er = taken + popcount(em & lmask);
  const bool keep = is_g || (is_e && er < take);
  const uint km = uint(metal::simd_vote::vote_t(metal::simd_ballot(keep)));
  if (keep) out[size_t(l) * K + pos + popcount(km & lmask)] = i;
  pos += popcount(km);
  taken += popcount(em);
  if (sg_g == 0u && taken >= take) return;
}
