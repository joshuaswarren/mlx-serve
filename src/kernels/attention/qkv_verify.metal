#define UNR _Pragma("clang loop unroll(full)")
constexpr int VPW = 32 / BITS;
constexpr int NT = 128;
constexpr int NSG = 4;
constexpr int LQ = GQA * TQ;
constexpr bool USE_MMA = (LQ <= 16) && (DV == 64 || DV == 128 || DV == 256) && (DK % 32 == 0) && (DK <= 256) && (GS % 8 == 0);
constexpr int NRT = (LQ + 7) / 8;
constexpr int NDV = DV / 8;
constexpr int QTG = NRT * 8 * DK;
constexpr int MMA_TGF = QTG > (NRT * 8 * DV) ? QTG : (NRT * 8 * DV);
constexpr int SCALAR_TG_FLOATS = LQ * BLOCK + NT + 2 * LQ;

const uint tid = thread_position_in_threadgroup.x;
const ushort lane = ushort(tid % 32);
const uint sg = tid / 32;
const uint hkv = threadgroup_position_in_grid.y;
const uint blk = threadgroup_position_in_grid.z;
const uint nblk = threadgroups_per_grid.z;

const int Tk = tk[0];
const float scale = scl[0];
const uint mask_bits = (1u << BITS) - 1u;

threadgroup float tgm[USE_MMA ? MMA_TGF : SCALAR_TG_FLOATS];

if constexpr (USE_MMA) {
  constexpr int K_SPLITS_TG = (NRT == 2) ? 2 : 4;
  constexpr int K_TILE_U4 = 4 * VPW / 8;
  const int h_sg = (NRT == 2) ? int(sg >> 1) : 0;
  const int k_sg = (NRT == 2) ? int(sg & 1) : int(sg);
  const int per = ((Tk + int(nblk * K_SPLITS_TG) - 1) / int(nblk * K_SPLITS_TG) + 7) / 8 * 8;
  const int s0 = int(blk * K_SPLITS_TG + k_sg) * per;
  const int s1 = min(Tk, s0 + per);

  const ushort qid = lane / 4;
  const ushort fm = (qid & 4) + ((lane / 2) % 4);
  const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;

  for (int i = int(tid); i < QTG; i += NT) {
    const int r = i / DK, e = i % DK;
    if (r < LQ) {
      const int gi = r / TQ, tq = r % TQ;
      tgm[i] = float(q[((long)hkv * GQA + gi) * (long)q_strides[1] + (long)tq * (long)q_strides[2] + e]);
    } else {
      tgm[i] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const threadgroup float* q_row_tg = tgm + 8 * h_sg * DK;
  simdgroup_float8x8 O[NDV];
  float m = -1e30f, mt = -1e30f, l = 0.0f;
  UNR for (int j = 0; j < NDV; ++j) O[j] = simdgroup_float8x8(0.0f);

  const device uint* kqh = kq + (long)hkv * (long)kq_strides[1];
  const device T* ksh = ksc + (long)hkv * (long)ksc_strides[1];
  const device T* kbh = kbi + (long)hkv * (long)kbi_strides[1];
  const device uint* vqh = vq + (long)hkv * (long)vq_strides[1];
  const device T* vsh = vsc + (long)hkv * (long)vsc_strides[1];
  const device T* vbh = vbi + (long)hkv * (long)vbi_strides[1];
  const long kqs = kq_strides[2], kss = ksc_strides[2], kbs = kbi_strides[2];
  const long vqs = vq_strides[2], vss = vsc_strides[2], vbs = vbi_strides[2];

  const int r = fm + 8 * h_sg;
  const int lim = Tk - TQ + 1 + (r % TQ);

  for (int t0 = s0; t0 < s1; t0 += 8) {
    const int ra = t0 + fn, rb = ra + 1;
    const bool a_ok = ra < s1, b_ok = rb < s1;
    const long rka = (long)min(ra, Tk - 1), rkb = (long)min(rb, Tk - 1);
    simdgroup_float8x8 S = simdgroup_float8x8(0.0f);
    {
      const device uint4* ka4 = (const device uint4*)(kqh + rka * kqs);
      const device uint4* kb4 = (const device uint4*)(kqh + rkb * kqs);
      #pragma clang loop unroll(disable)
      for (int w4 = 0; w4 < DK / VPW / 4; ++w4) {
        const uint4 WA = ka4[w4], WB = kb4[w4];
        float ksa = 0.0f, kba = 0.0f, ksb = 0.0f, kbb = 0.0f;
        if constexpr (GS >= 4 * VPW) {
          const int g = (w4 * 4 * VPW) / GS;
          ksa = float(ksh[rka * kss + g]); kba = float(kbh[rka * kbs + g]);
          ksb = float(ksh[rkb * kss + g]); kbb = float(kbh[rkb * kbs + g]);
        }
        UNR for (int u = 0; u < K_TILE_U4; ++u) {
          const int j = w4 * K_TILE_U4 + u;
          if constexpr (GS < 4 * VPW) {
            const int g = (8 * j) / GS;
            ksa = float(ksh[rka * kss + g]); kba = float(kbh[rka * kbs + g]);
            ksb = float(ksh[rkb * kss + g]); kbb = float(kbh[rkb * kbs + g]);
          }
          const int d = 8 * j + fm;
          const int wl = (d / VPW) % 4, sh = (d % VPW) * BITS;
          simdgroup_float8x8 kt;
          kt.thread_elements()[0] = float((WA[wl] >> sh) & mask_bits) * ksa + kba;
          kt.thread_elements()[1] = float((WB[wl] >> sh) & mask_bits) * ksb + kbb;
          simdgroup_float8x8 qa;
          simdgroup_load(qa, q_row_tg + 8 * j, DK);
          simdgroup_multiply_accumulate(S, qa, kt, S);
        }
      }
    }
    simdgroup_float8x8 P;
    {
      const float x0 = (a_ok && ra < lim) ? (S.thread_elements()[0] * scale) : -INFINITY;
      const float x1 = (b_ok && rb < lim) ? (S.thread_elements()[1] * scale) : -INFINITY;
      float mx = max(x0, x1);
      mx = max(mx, simd_shuffle_xor(mx, 1));
      mx = max(mx, simd_shuffle_xor(mx, 8));
      mt = max(mt, mx);
      if (simd_any(mx > m + 8.0f)) {
        const float mn = max(m, mx);
        const float c = metal::exp(m - mn);
        l *= c; m = mn;
        UNR for (int j = 0; j < NDV; ++j) { O[j].thread_elements()[0] *= c; O[j].thread_elements()[1] *= c; }
      }
      const float p0 = metal::exp(x0 - m), p1 = metal::exp(x1 - m);
      float ps = p0 + p1;
      ps += simd_shuffle_xor(ps, 1);
      ps += simd_shuffle_xor(ps, 8);
      l += ps;
      P.thread_elements()[0] = p0; P.thread_elements()[1] = p1;
    }
    {
      const int rv = t0 + fm;
      const long rvc = (long)min(rv, Tk - 1);
      const bool rv_ok = rv < s1;
      const device uint4* v4p = (const device uint4*)(vqh + rvc * vqs);
      UNR for (int w4 = 0; w4 < DV / VPW / 4; ++w4) {
        const uint4 W = v4p[w4];
        float sv = 0.0f, bv = 0.0f;
        if constexpr (GS >= 4 * VPW) {
          const int g = (w4 * 4 * VPW) / GS;
          sv = rv_ok ? float(vsh[rvc * vss + g]) : 0.0f;
          bv = rv_ok ? float(vbh[rvc * vbs + g]) : 0.0f;
        }
        UNR for (int u = 0; u < K_TILE_U4; ++u) {
          const int j = w4 * K_TILE_U4 + u;
          if constexpr (GS < 4 * VPW) {
            const int g = (8 * j) / GS;
            sv = rv_ok ? float(vsh[rvc * vss + g]) : 0.0f;
            bv = rv_ok ? float(vbh[rvc * vbs + g]) : 0.0f;
          }
          const int e = 8 * j + fn;
          const int wl = (e / VPW) % 4, sh = (e % VPW) * BITS;
          simdgroup_float8x8 vt;
          vt.thread_elements()[0] = float((W[wl] >> sh) & mask_bits) * sv + bv;
          vt.thread_elements()[1] = float((W[wl] >> (sh + BITS)) & mask_bits) * sv + bv;
          simdgroup_multiply_accumulate(O[j], P, vt, O[j]);
        }
      }
    }
  }

  // Reuse tgm once all simdgroups finish reading staged Q.
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (fn == 0) tgm[sg * 8 + fm] = mt;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float M = (NRT == 2)
      ? max(tgm[(h_sg * 2 + 0) * 8 + fm], tgm[(h_sg * 2 + 1) * 8 + fm])
      : max(max(tgm[0 * 8 + fm], tgm[1 * 8 + fm]), max(tgm[2 * 8 + fm], tgm[3 * 8 + fm]));
  const float c = metal::exp(m - M);
  l *= c;
  UNR for (int j = 0; j < NDV; ++j) { O[j].thread_elements()[0] *= c; O[j].thread_elements()[1] *= c; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (fn == 0) tgm[sg * 8 + fm] = l;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float L = (NRT == 2)
      ? (tgm[(h_sg * 2 + 0) * 8 + fm] + tgm[(h_sg * 2 + 1) * 8 + fm])
      : ((tgm[0 * 8 + fm] + tgm[1 * 8 + fm]) + (tgm[2 * 8 + fm] + tgm[3 * 8 + fm]));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if constexpr (NRT == 2) {
    if (k_sg == 1) {
      threadgroup float* dst = tgm + h_sg * 8 * DV;
      UNR for (int j = 0; j < NDV; ++j) simdgroup_store(O[j], dst + 8 * j, DV);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_sg == 0 && r < LQ) {
      threadgroup float* src = tgm + h_sg * 8 * DV;
      const long slot = ((long)hkv * LQ + r) * (long)nblk + (long)blk;
      if (fn == 0) { m_out[slot] = M; l_out[slot] = L; }
      UNR for (int j = 0; j < NDV; ++j) {
        simdgroup_float8x8 t;
        simdgroup_load(t, src + 8 * j, DV);
        o_out[slot * DV + 8 * j + fn] = O[j].thread_elements()[0] + t.thread_elements()[0];
        o_out[slot * DV + 8 * j + fn + 1] = O[j].thread_elements()[1] + t.thread_elements()[1];
      }
    }
  } else {
    for (uint k = 1; k < NSG; ++k) {
      if (sg == k) { UNR for (int j = 0; j < NDV; ++j) simdgroup_store(O[j], tgm + 8 * j, DV); }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0) {
        UNR for (int j = 0; j < NDV; ++j) {
          simdgroup_float8x8 t;
          simdgroup_load(t, tgm + 8 * j, DV);
          O[j].thread_elements()[0] += t.thread_elements()[0];
          O[j].thread_elements()[1] += t.thread_elements()[1];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg == 0 && r < LQ) {
      const long slot = ((long)hkv * LQ + r) * (long)nblk + (long)blk;
      if (fn == 0) { m_out[slot] = M; l_out[slot] = L; }
      UNR for (int j = 0; j < NDV; ++j) {
        o_out[slot * DV + 8 * j + fn] = O[j].thread_elements()[0];
        o_out[slot * DV + 8 * j + fn + 1] = O[j].thread_elements()[1];
      }
    }
  }
  return;
}

const int t0 = int(blk) * BLOCK;
const int rows = min(BLOCK, Tk - t0);
threadgroup float* p_tg = tgm;
threadgroup float* red = p_tg + LQ * BLOCK;
threadgroup float* ml_tg = red + NT;

const long kq_base = (long)hkv * (long)kq_strides[1];
const long ks_base = (long)hkv * (long)ksc_strides[1];
const long kb_base = (long)hkv * (long)kbi_strides[1];

for (int t = int(tid); t < rows; t += NT) {
  const long row = kq_base + (long)(t0 + t) * (long)kq_strides[2];
  const long grow = ks_base + (long)(t0 + t) * (long)ksc_strides[2];
  const long brow = kb_base + (long)(t0 + t) * (long)kbi_strides[2];
  float sc[LQ];
  for (int r = 0; r < LQ; ++r) sc[r] = 0.0f;
  for (int wi = 0; wi < DK / VPW; ++wi) {
    const uint w = uint(kq[row + (long)wi]);
    const int g_idx = (wi * VPW) / GS;
    const float sj = float(ksc[grow + (long)g_idx]);
    const float bj = float(kbi[brow + (long)g_idx]);
    for (int u = 0; u < VPW; ++u) {
      const float kv = float((w >> (u * BITS)) & mask_bits) * sj + bj;
      const int e = wi * VPW + u;
      for (int gi = 0; gi < GQA; ++gi) {
        const long qh = ((long)hkv * GQA + gi) * (long)q_strides[1];
        for (int tq = 0; tq < TQ; ++tq)
          sc[gi * TQ + tq] += float(q[qh + (long)tq * (long)q_strides[2] + (long)e]) * kv;
      }
    }
  }
  const int gpos = t0 + t;
  for (int gi = 0; gi < GQA; ++gi)
    for (int tq = 0; tq < TQ; ++tq)
      p_tg[(gi * TQ + tq) * BLOCK + t] =
        (gpos < Tk - TQ + 1 + tq) ? sc[gi * TQ + tq] * scale : -INFINITY;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int r = 0; r < LQ; ++r) {
  float pm = -INFINITY;
  for (int t = int(tid); t < rows; t += NT) pm = max(pm, p_tg[r * BLOCK + t]);
  pm = simd_max(pm);
  if (lane == 0) red[sg] = pm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float M = max(max(max(red[0], red[1]), max(red[2], red[3])), -1e30f);
  float ls = 0.0f;
  for (int t = int(tid); t < rows; t += NT) {
    const float p = metal::exp(p_tg[r * BLOCK + t] - M);
    p_tg[r * BLOCK + t] = p;
    ls += p;
  }
  ls = simd_sum(ls);
  if (lane == 0) red[NSG + sg] = ls;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) { ml_tg[r] = M; ml_tg[LQ + r] = (red[NSG + 0] + red[NSG + 1]) + (red[NSG + 2] + red[NSG + 3]); }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid < uint(LQ)) {
  const long r = (long)hkv * LQ + int(tid);
  m_out[r * (long)nblk + (long)blk] = ml_tg[tid];
  l_out[r * (long)nblk + (long)blk] = ml_tg[LQ + tid];
}

const long vq_base = (long)hkv * (long)vq_strides[1];
const long vs_base = (long)hkv * (long)vsc_strides[1];
const long vb_base = (long)hkv * (long)vbi_strides[1];

for (int e = int(tid); e < DV; e += NT) {
  float accg[LQ];
  for (int r = 0; r < LQ; ++r) accg[r] = 0.0f;
  const int wi = e / VPW;
  const int sh = (e % VPW) * BITS;
  const int g_idx = e / GS;
  for (int t = 0; t < rows; ++t) {
    const long row = vq_base + (long)(t0 + t) * (long)vq_strides[2];
    const uint w = uint(vq[row + (long)wi]);
    const float vv = float((w >> sh) & mask_bits) * float(vsc[vs_base + (long)(t0 + t) * (long)vsc_strides[2] + (long)g_idx]) + float(vbi[vb_base + (long)(t0 + t) * (long)vbi_strides[2] + (long)g_idx]);
    for (int r = 0; r < LQ; ++r) accg[r] += p_tg[r * BLOCK + t] * vv;
  }
  for (int r = 0; r < LQ; ++r) {
    const long orow = (long)hkv * LQ + r;
    o_out[(orow * (long)nblk + (long)blk) * (long)DV + (long)e] = accg[r];
  }
}
