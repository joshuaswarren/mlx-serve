  constexpr uint TG = 1024;
  constexpr uint NSG = TG / 32;
  constexpr float LOG2E = 1.44269504088896340736f;
  constexpr bool VEC4 = (V % 4 == 0);
  const uint t = thread_position_in_threadgroup.x;
  const uint row = threadgroup_position_in_grid.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const size_t base = size_t(row) * V;
  const float inv_t = cfg[0];
  const float top_p = cfg[1];
  const float min_p = cfg[3];
  const uint k_in = kcap[0];
  const uint cap = (k_in == 0u || k_in > C) ? C : k_in;
  const ulong seed = ulong(seeds[2 * row]) | (ulong(seeds[2 * row + 1]) << 32);
  const uint position = positions[row];
  const bool need_p = top_p > 0.0f && top_p < 1.0f;
  const bool need_z = (k_in == 0u) && need_p;
  const bool try_fast = (k_in != 0u) || need_p;

  threadgroup float fsh[NSG];
  threadgroup float fsh2[NSG];
  threadgroup uint ush[NSG];
  threadgroup atomic_uint hist[256];
  threadgroup uint st[4];
  threadgroup uint ck[C];
  threadgroup uint ci[C];
  threadgroup atomic_uint fill_hi;
  threadgroup atomic_uint fill_tie;

  // row max
  float lm = -INFINITY;
  if constexpr (VEC4) {
    constexpr uint NV = V / 4;
    for (uint v = t; v < NV; v += TG) {
      const float4 x = tf_load4(L + base, v, inv_t);
      lm = max(lm, max(max(x.x, x.y), max(x.z, x.w)));
    }
  } else {
    for (uint i = t; i < V; i += TG) lm = max(lm, float(L[base + i]) * inv_t);
  }
  lm = simd_max(lm);
  if (lane == 0) fsh[sg] = lm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const float gm = simd_max(fsh[lane]);
    if (lane == 0) fsh2[0] = gm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float m = fsh2[0];

  // Window check + normalizer (only when needed). Captures w=1 (m - NEAR/2) inline so the common LLM path skips a 3rd vocab scan.
  float z = 0.0f;
  int window = -1;
  bool captured_inline = false;
  uint n_near = 0u;
  uint offset = 0u;
  if (try_fast) {
    if (t == 0) atomic_store_explicit(&fill_hi, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float th0 = m - cfg[2];
    const float th1 = m - cfg[2] * 0.5f;
    const float th2 = m - cfg[2] * 0.25f;
    float ls = 0.0f;
    float lnear0 = 0.0f, lnear1 = 0.0f, lnear2 = 0.0f;
    uint nc0 = 0u, nc1 = 0u, nc2 = 0u;
    bool w1_open = true;
    if constexpr (VEC4) {
      constexpr uint NV = V / 4;
      for (uint base_v = 0u; base_v < NV; base_v += TG) {
        const uint v_idx = base_v + t;
        const bool active = v_idx < NV;
        const float4 xv = active ? tf_load4(L + base, v_idx, inv_t) : float4(-INFINITY);
        const uint i0 = v_idx * 4u;
        const bool h1_0 = active && (xv.x >= th1);
        const bool h1_1 = active && (xv.y >= th1);
        const bool h1_2 = active && (xv.z >= th1);
        const bool h1_3 = active && (xv.w >= th1);
        const uint m1 = uint(h1_0) | (uint(h1_1) << 1) | (uint(h1_2) << 2) | (uint(h1_3) << 3);
        const uint pc1 = popcount(m1);
        nc1 += pc1;
        if (w1_open) {
          const uint sg_tot = simd_sum(pc1);
          if (sg_tot != 0u) {
            uint sg_base = 0u;
            if (lane == 0) sg_base = atomic_fetch_add_explicit(&fill_hi, sg_tot, memory_order_relaxed);
            sg_base = simd_broadcast_first(sg_base);
            if (sg_base >= C) {
              w1_open = false;
            } else {
              uint wp = sg_base + simd_prefix_exclusive_sum(pc1);
              if (h1_0) { if (wp < C) { ck[wp] = tf_key(xv.x); ci[wp] = i0; } wp++; }
              if (h1_1) { if (wp < C) { ck[wp] = tf_key(xv.y); ci[wp] = i0 + 1u; } wp++; }
              if (h1_2) { if (wp < C) { ck[wp] = tf_key(xv.z); ci[wp] = i0 + 2u; } wp++; }
              if (h1_3) { if (wp < C) { ck[wp] = tf_key(xv.w); ci[wp] = i0 + 3u; } wp++; }
            }
          }
        }
        if (m1 != 0u) {
          nc2 += uint(xv.x >= th2) + uint(xv.y >= th2) + uint(xv.z >= th2) + uint(xv.w >= th2);
        }
        const bool h0_0 = active && (xv.x >= th0);
        const bool h0_1 = active && (xv.y >= th0);
        const bool h0_2 = active && (xv.z >= th0);
        const bool h0_3 = active && (xv.w >= th0);
        nc0 += uint(h0_0) + uint(h0_1) + uint(h0_2) + uint(h0_3);
        if (need_z && active) {
          const float4 ev = metal::exp2((xv - m) * LOG2E);
          ls += (ev.x + ev.y) + (ev.z + ev.w);
          if (h0_0) { lnear0 += ev.x; if (h1_0) { lnear1 += ev.x; if (xv.x >= th2) lnear2 += ev.x; } }
          if (h0_1) { lnear0 += ev.y; if (h1_1) { lnear1 += ev.y; if (xv.y >= th2) lnear2 += ev.y; } }
          if (h0_2) { lnear0 += ev.z; if (h1_2) { lnear1 += ev.z; if (xv.z >= th2) lnear2 += ev.z; } }
          if (h0_3) { lnear0 += ev.w; if (h1_3) { lnear1 += ev.w; if (xv.w >= th2) lnear2 += ev.w; } }
        }
      }
    } else {
      for (uint base_i = 0u; base_i < V; base_i += TG) {
        const uint i = base_i + t;
        const bool active = i < V;
        const float v = active ? float(L[base + i]) * inv_t : -INFINITY;
        const bool h1 = active && (v >= th1);
        const uint pc1 = uint(h1);
        nc1 += pc1;
        if (w1_open) {
          const uint sg_tot = simd_sum(pc1);
          if (sg_tot != 0u) {
            uint sg_base = 0u;
            if (lane == 0) sg_base = atomic_fetch_add_explicit(&fill_hi, sg_tot, memory_order_relaxed);
            sg_base = simd_broadcast_first(sg_base);
            if (sg_base >= C) {
              w1_open = false;
            } else {
              const uint wp = sg_base + simd_prefix_exclusive_sum(pc1);
              if (h1 && wp < C) { ck[wp] = tf_key(v); ci[wp] = i; }
            }
          }
        }
        const bool h0 = active && (v >= th0);
        if (h0) nc0++;
        if (h1 && v >= th2) nc2++;
        if (need_z && active) {
          const float e = metal::exp2((v - m) * LOG2E);
          ls += e;
          if (h0) { lnear0 += e; if (h1) { lnear1 += e; if (v >= th2) lnear2 += e; } }
        }
      }
    }

    // Reduce z, lnear[0..2], and nc[0..2] using hist[0..255] scratch (idle here) in a single barrier.
    const uint s_nc0 = simd_sum(nc0), s_nc1 = simd_sum(nc1), s_nc2 = simd_sum(nc2);
    const uint pre0 = simd_prefix_exclusive_sum(nc0);
    const uint pre2 = simd_prefix_exclusive_sum(nc2);
    float s_ls = 0.0f, s_ln0 = 0.0f, s_ln1 = 0.0f, s_ln2 = 0.0f;
    if (need_z) {
      s_ls = simd_sum(ls);
      s_ln0 = simd_sum(lnear0);
      s_ln1 = simd_sum(lnear1);
      s_ln2 = simd_sum(lnear2);
    }
    if (lane == 0) {
      atomic_store_explicit(&hist[sg], s_nc0, memory_order_relaxed);
      atomic_store_explicit(&hist[32u + sg], s_nc1, memory_order_relaxed);
      atomic_store_explicit(&hist[64u + sg], s_nc2, memory_order_relaxed);
      if (need_z) {
        fsh[sg] = s_ls;
        fsh2[sg] = s_ln0;
        atomic_store_explicit(&hist[96u + sg], as_type<uint>(s_ln1), memory_order_relaxed);
        atomic_store_explicit(&hist[128u + sg], as_type<uint>(s_ln2), memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
      const uint c0_v = atomic_load_explicit(&hist[lane], memory_order_relaxed);
      const uint c0 = simd_sum(c0_v);
      const uint c1 = simd_sum(atomic_load_explicit(&hist[32u + lane], memory_order_relaxed));
      const uint c2_v = atomic_load_explicit(&hist[64u + lane], memory_order_relaxed);
      const uint c2 = simd_sum(c2_v);
      const uint off0 = simd_prefix_exclusive_sum(c0_v);
      const uint off2 = simd_prefix_exclusive_sum(c2_v);
      atomic_store_explicit(&hist[160u + lane], off0, memory_order_relaxed);
      atomic_store_explicit(&hist[192u + lane], off2, memory_order_relaxed);
      float z_tot = 0.0f, zn0 = 0.0f, zn1 = 0.0f, zn2 = 0.0f;
      if (need_z) {
        z_tot = simd_sum(fsh[lane]);
        zn0 = simd_sum(fsh2[lane]);
        zn1 = simd_sum(as_type<float>(atomic_load_explicit(&hist[96u + lane], memory_order_relaxed)));
        zn2 = simd_sum(as_type<float>(atomic_load_explicit(&hist[128u + lane], memory_order_relaxed)));
      }
      if (lane == 0) {
        const float zcut = (top_p + 1e-4f) * z_tot;
        const uint kreq = min(k_in, uint(C));
        int win = -1;
        uint cnt = 0u;
        if (c1 <= C && (k_in == 0u ? (zn1 >= zcut) : (c1 >= kreq))) { win = 1; cnt = c1; }
        else if (c2 <= C && (k_in == 0u ? (zn2 >= zcut) : (c2 >= kreq))) { win = 2; cnt = c2; }
        else if (c0 <= C && (k_in == 0u ? (zn0 >= zcut) : (c0 >= kreq))) { win = 0; cnt = c0; }
        st[0] = uint(win + 1);
        st[1] = cnt;
        st[2] = as_type<uint>(z_tot);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    window = int(st[0]) - 1;
    n_near = st[1];
    z = as_type<float>(st[2]);
    captured_inline = (window == 1);
    if (window == 0) offset = atomic_load_explicit(&hist[160u + sg], memory_order_relaxed) + pre0;
    else if (window == 2) offset = atomic_load_explicit(&hist[192u + sg], memory_order_relaxed) + pre2;
  }

  uint n_cand = 0u;
  uint sort_n = C;
  if (captured_inline) {
    // Candidates are already in ck[0..n_near-1], ci[0..n_near-1]; zero-pad the sort tail only.
    n_cand = n_near;
    sort_n = 32u;
    while (sort_n < n_near) sort_n <<= 1;
    if (t >= n_near && t < sort_n) { ck[t] = 0u; ci[t] = 0xFFFFFFFFu; }
  } else if (window >= 0) {
    n_cand = n_near;
    sort_n = 32u;
    while (sort_n < n_near) sort_n <<= 1;
    if (t < sort_n) { ck[t] = 0u; ci[t] = 0xFFFFFFFFu; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float floor_v = m - cfg[2] / float(1 << window);
    uint at = offset;
    if constexpr (VEC4) {
      constexpr uint NV = V / 4;
      for (uint v_idx = t; v_idx < NV; v_idx += TG) {
        const float4 xv = tf_load4(L + base, v_idx, inv_t);
        const uint i0 = v_idx * 4u;
        if (xv.x >= floor_v) { ck[at] = tf_key(xv.x); ci[at] = i0; at++; }
        if (xv.y >= floor_v) { ck[at] = tf_key(xv.y); ci[at] = i0 + 1u; at++; }
        if (xv.z >= floor_v) { ck[at] = tf_key(xv.z); ci[at] = i0 + 2u; at++; }
        if (xv.w >= floor_v) { ck[at] = tf_key(xv.w); ci[at] = i0 + 3u; at++; }
      }
    } else {
      for (uint i = t; i < V; i += TG) {
        const float v = float(L[base + i]) * inv_t;
        if (v >= floor_v) { ck[at] = tf_key(v); ci[at] = i; at++; }
      }
    }
  } else {
    ck[t] = 0u;
    ci[t] = 0xFFFFFFFFu;
    // Radix select of the C-th largest value: simdgroup atomic aggregation in every pass + parallel sg==0 256-bin scan + early exact exit.
    uint prefix = 0u, pmask = 0u, need = min(uint(C), uint(V)), above = 0u, ties = 0u;
    bool exact_cut = false;
    for (int pass = 0; pass < 4; ++pass) {
      const int shift = 24 - 8 * pass;
      if (t < 256u) atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if constexpr (VEC4) {
        constexpr uint NV = V / 4;
        for (uint base_v = 0u; base_v < NV; base_v += TG) {
          const uint v_idx = base_v + t;
          const bool active = v_idx < NV;
          const float4 xv = active ? tf_load4(L + base, v_idx, inv_t) : float4(0.0f);
          const uint ks[4] = { tf_key(xv.x), tf_key(xv.y), tf_key(xv.z), tf_key(xv.w) };
          #pragma clang loop unroll(full)
          for (int e = 0; e < 4; ++e) {
            const bool in = active && (pass == 0 || ((ks[e] & pmask) == prefix));
            tf_hist_add(hist, in, in ? ((ks[e] >> shift) & 255u) : 256u, lane);
          }
        }
      } else {
        for (uint base_i = 0u; base_i < V; base_i += TG) {
          const uint i = base_i + t;
          const bool active = i < V;
          const uint k = active ? tf_key(float(L[base + i]) * inv_t) : 0u;
          const bool in = active && (pass == 0 || ((k & pmask) == prefix));
          tf_hist_add(hist, in, in ? ((k >> shift) & 255u) : 256u, lane);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0) {
        uint c[8], tot = 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
          c[j] = atomic_load_explicit(&hist[255u - (lane * 8u + j)], memory_order_relaxed);
          tot += c[j];
        }
        const uint before = simd_prefix_exclusive_sum(tot);
        if (before < need && before + tot >= need) {
          uint acc = before;
          uint j = 0u;
          for (; j < 7u; ++j) {
            if (acc + c[j] >= need) break;
            acc += c[j];
          }
          st[0] = 255u - (lane * 8u + j);
          st[1] = acc;
          st[2] = c[j];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      prefix |= st[0] << shift; pmask |= 255u << shift;
      above += st[1]; need -= st[1]; ties = st[2];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (ties == need) { exact_cut = true; break; }
    }
    uint idcut = 0xFFFFFFFFu;
    if (!exact_cut && ties > need) {
      uint ipre = 0u, imask = 0u, ineed = need;
      for (int shift = 16; shift >= 0; shift -= 8) {
        if (t < 256u) atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (VEC4) {
          constexpr uint NV = V / 4;
          for (uint base_v = 0u; base_v < NV; base_v += TG) {
            const uint v_idx = base_v + t;
            const bool active = v_idx < NV;
            const float4 xv = active ? tf_load4(L + base, v_idx, inv_t) : float4(0.0f);
            const uint i0 = v_idx * 4u;
            const uint ks[4] = { tf_key(xv.x), tf_key(xv.y), tf_key(xv.z), tf_key(xv.w) };
            #pragma clang loop unroll(full)
            for (uint e = 0u; e < 4u; ++e) {
              const uint id = i0 + e;
              const bool in = active && (ks[e] == prefix) && ((id & imask) == ipre);
              tf_hist_add(hist, in, in ? ((id >> shift) & 255u) : 256u, lane);
            }
          }
        } else {
          for (uint base_i = 0u; base_i < V; base_i += TG) {
            const uint i = base_i + t;
            const bool active = i < V;
            const bool in = active && (tf_key(float(L[base + i]) * inv_t) == prefix) && ((i & imask) == ipre);
            tf_hist_add(hist, in, in ? ((i >> shift) & 255u) : 256u, lane);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
          uint c[8], tot = 0u;
          #pragma clang loop unroll(full)
          for (uint j = 0u; j < 8u; ++j) {
            c[j] = atomic_load_explicit(&hist[lane * 8u + j], memory_order_relaxed);
            tot += c[j];
          }
          const uint before = simd_prefix_exclusive_sum(tot);
          if (before < ineed && before + tot >= ineed) {
            uint acc = before;
            uint j = 0u;
            for (; j < 7u; ++j) {
              if (acc + c[j] >= ineed) break;
              acc += c[j];
            }
            st[0] = lane * 8u + j;
            st[1] = acc;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ipre |= st[0] << shift; imask |= 255u << shift; ineed -= st[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      idcut = ipre;
    }
    if (t == 0) {
      atomic_store_explicit(&fill_hi, 0u, memory_order_relaxed);
      atomic_store_explicit(&fill_tie, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (VEC4) {
      constexpr uint NV = V / 4;
      for (uint base_v = 0u; base_v < NV; base_v += TG) {
        const uint v_idx = base_v + t;
        const bool active = v_idx < NV;
        const float4 xv = active ? tf_load4(L + base, v_idx, inv_t) : float4(0.0f);
        const uint i0 = v_idx * 4u;
        const uint ks[4] = { tf_key(xv.x), tf_key(xv.y), tf_key(xv.z), tf_key(xv.w) };
        if (exact_cut) {
          const bool g0 = active && (ks[0] >= prefix);
          const bool g1 = active && (ks[1] >= prefix);
          const bool g2 = active && (ks[2] >= prefix);
          const bool g3 = active && (ks[3] >= prefix);
          const uint pc = uint(g0) + uint(g1) + uint(g2) + uint(g3);
          const uint sg_tot = simd_sum(pc);
          if (sg_tot != 0u) {
            uint sg_base = 0u;
            if (lane == 0) sg_base = atomic_fetch_add_explicit(&fill_hi, sg_tot, memory_order_relaxed);
            sg_base = simd_broadcast_first(sg_base);
            uint wp = sg_base + simd_prefix_exclusive_sum(pc);
            if (g0) { ck[wp] = ks[0]; ci[wp] = i0; wp++; }
            if (g1) { ck[wp] = ks[1]; ci[wp] = i0 + 1u; wp++; }
            if (g2) { ck[wp] = ks[2]; ci[wp] = i0 + 2u; wp++; }
            if (g3) { ck[wp] = ks[3]; ci[wp] = i0 + 3u; wp++; }
          }
        } else {
          const bool g0 = active && (ks[0] > prefix);
          const bool g1 = active && (ks[1] > prefix);
          const bool g2 = active && (ks[2] > prefix);
          const bool g3 = active && (ks[3] > prefix);
          const uint pc_g = uint(g0) + uint(g1) + uint(g2) + uint(g3);
          const uint sg_g = simd_sum(pc_g);
          if (sg_g != 0u) {
            uint sg_base = 0u;
            if (lane == 0) sg_base = atomic_fetch_add_explicit(&fill_hi, sg_g, memory_order_relaxed);
            sg_base = simd_broadcast_first(sg_base);
            uint wp = sg_base + simd_prefix_exclusive_sum(pc_g);
            if (g0) { ck[wp] = ks[0]; ci[wp] = i0; wp++; }
            if (g1) { ck[wp] = ks[1]; ci[wp] = i0 + 1u; wp++; }
            if (g2) { ck[wp] = ks[2]; ci[wp] = i0 + 2u; wp++; }
            if (g3) { ck[wp] = ks[3]; ci[wp] = i0 + 3u; wp++; }
          }
          const bool e0 = active && (ks[0] == prefix) && (i0 <= idcut);
          const bool e1 = active && (ks[1] == prefix) && ((i0 + 1u) <= idcut);
          const bool e2 = active && (ks[2] == prefix) && ((i0 + 2u) <= idcut);
          const bool e3 = active && (ks[3] == prefix) && ((i0 + 3u) <= idcut);
          const uint pc_e = uint(e0) + uint(e1) + uint(e2) + uint(e3);
          const uint sg_e = simd_sum(pc_e);
          if (sg_e != 0u) {
            uint sg_base = 0u;
            if (lane == 0) sg_base = atomic_fetch_add_explicit(&fill_tie, sg_e, memory_order_relaxed);
            sg_base = simd_broadcast_first(sg_base);
            uint wp = above + sg_base + simd_prefix_exclusive_sum(pc_e);
            if (e0) { ck[wp] = ks[0]; ci[wp] = i0; wp++; }
            if (e1) { ck[wp] = ks[1]; ci[wp] = i0 + 1u; wp++; }
            if (e2) { ck[wp] = ks[2]; ci[wp] = i0 + 2u; wp++; }
            if (e3) { ck[wp] = ks[3]; ci[wp] = i0 + 3u; wp++; }
          }
        }
      }
    } else {
      for (uint i = t; i < V; i += TG) {
        const uint k = tf_key(float(L[base + i]) * inv_t);
        if (exact_cut) {
          if (k >= prefix) {
            const uint s = atomic_fetch_add_explicit(&fill_hi, 1u, memory_order_relaxed);
            ck[s] = k; ci[s] = i;
          }
        } else if (k > prefix) {
          const uint s = atomic_fetch_add_explicit(&fill_hi, 1u, memory_order_relaxed);
          ck[s] = k; ci[s] = i;
        } else if (k == prefix && i <= idcut) {
          const uint s = above + atomic_fetch_add_explicit(&fill_tie, 1u, memory_order_relaxed);
          ck[s] = k; ci[s] = i;
        }
      }
    }
    n_cand = above + need;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Bitonic sort by (value desc, id asc): j < 32 stages stay in registers via simd_shuffle_xor.
  {
    const bool active_sort = t < sort_n;
    uint ka = active_sort ? ck[t] : 0u;
    uint ia = active_sort ? ci[t] : 0xFFFFFFFFu;
    for (uint k = 2u; k <= 32u && k <= sort_n; k <<= 1) {
      const bool asc_dir = (t & k) == 0u;
      for (uint j = k >> 1; j > 0u; j >>= 1) {
        const uint kb = simd_shuffle_xor(ka, ushort(j));
        const uint ib = simd_shuffle_xor(ia, ushort(j));
        const bool lo = (t & j) == 0u;
        const bool a_first = ka > kb || (ka == kb && ia < ib);
        if (a_first != (lo == asc_dir)) { ka = kb; ia = ib; }
      }
    }
    if (sort_n > 32u) {
      if (active_sort) { ck[t] = ka; ci[t] = ia; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint k = 64u; k <= sort_n; k <<= 1) {
        const bool asc_dir = (t & k) == 0u;
        for (uint j = k >> 1; j >= 32u; j >>= 1) {
          const uint p = t ^ j;
          if (p > t && p < sort_n) {
            const uint k0 = ck[t], k1 = ck[p], i0_ = ci[t], i1_ = ci[p];
            const bool a_first = k0 > k1 || (k0 == k1 && i0_ < i1_);
            if (a_first != asc_dir) { ck[t] = k1; ck[p] = k0; ci[t] = i1_; ci[p] = i0_; }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        ka = active_sort ? ck[t] : 0u;
        ia = active_sort ? ci[t] : 0xFFFFFFFFu;
        for (uint j = 16u; j > 0u; j >>= 1) {
          const uint kb = simd_shuffle_xor(ka, ushort(j));
          const uint ib = simd_shuffle_xor(ia, ushort(j));
          const bool lo = (t & j) == 0u;
          const bool a_first = ka > kb || (ka == kb && ia < ib);
          if (a_first != (lo == asc_dir)) { ka = kb; ia = ib; }
        }
        if (active_sort) { ck[t] = ka; ci[t] = ia; }
        if (k < sort_n) threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    // Keep ka/ia in registers for the parallel nucleus cut and Gumbel-max below.
    const uint n = min(n_cand, cap);
    uint keep = n;
    if (need_p) {
      const float my_e = (t < n) ? metal::exp2((tf_val(ka) - m) * LOG2E) : 0.0f;
      const float s_inc = simd_prefix_inclusive_sum(my_e);
      if (lane == 31u) fsh[sg] = s_inc;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0) {
        const float sv = fsh[lane];
        fsh2[lane] = simd_prefix_exclusive_sum(sv);
        const float tot_e = simd_sum(sv);
        if (lane == 0) st[1] = as_type<uint>((k_in != 0u) ? tot_e : z);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float norm = as_type<float>(st[1]);
      const float cum = s_inc + fsh2[sg];
      const bool hit = (t < n) && ((cum / norm) >= top_p);
      const uint sg_hit = simd_min(hit ? (t + 1u) : n);
      if (lane == 0) ush[sg] = sg_hit;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0) {
        const uint k_p = simd_min(ush[lane]);
        if (lane == 0) st[0] = k_p;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      keep = st[0];
    }
    if (min_p > 0.0f) {
      const float floor_v = m + metal::log(min_p);
      const bool cut = (t < keep) && (tf_val(ka) < floor_v);
      const uint sg_cut = simd_min(cut ? t : keep);
      if (lane == 0) ush[sg] = sg_cut;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0) {
        const uint k_m = simd_min(ush[lane]);
        if (lane == 0) st[0] = k_m;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      keep = st[0];
    }

    // Gumbel-max over the kept candidates; ties go to the earlier candidate
    float score = -INFINITY;
    uint best = 0xFFFFFFFFu;
    if (t < keep) {
      score = tf_val(ka) - metal::log(-metal::log(tf_uniform(seed, position, ia)));
      best = t;
    }
    const float sm = simd_max(score);
    const uint pick = simd_min(score == sm ? best : 0xFFFFFFFFu);
    const uint pick_id = simd_broadcast(ia, ushort(pick & 31u));
    if (lane == 0) { fsh[sg] = sm; ush[sg] = pick; atomic_store_explicit(&hist[sg], pick_id, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      const float sv = fsh[lane];
      const float gm = simd_max(sv);
      const uint best_rank = simd_min(sv == gm ? ush[lane] : 0xFFFFFFFFu);
      const uint win_sg = simd_min(ush[lane] == best_rank && sv == gm ? lane : NSG);
      if (lane == 0) TOK[row] = atomic_load_explicit(&hist[win_sg < NSG ? win_sg : 0u], memory_order_relaxed);
    }
  }