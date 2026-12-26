#define UNR _Pragma("clang loop unroll(full)")
constexpr int NT = 128;
constexpr int NSG = 4;
constexpr int LQ = GQA * TQ;
constexpr int G_WORDS = GS / 4;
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

threadgroup float tgm[USE_MMA ? MMA_TGF : SCALAR_TG_FLOATS];

if constexpr (USE_MMA) {
  constexpr int K_SPLITS_TG = (NRT == 2) ? 2 : 4;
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
      tgm[i] = float(q[((size_t)hkv * (size_t)GQA + (size_t)gi) * (size_t)q_strides[1] + (size_t)tq * (size_t)q_strides[2] + (size_t)e]);
    } else {
      tgm[i] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const threadgroup float* q_row_tg = tgm + 8 * h_sg * DK;
  simdgroup_float8x8 O[NDV];
  float m = -1e30f, mt = -1e30f, l = 0.0f;
  UNR for (int j = 0; j < NDV; ++j) O[j] = simdgroup_float8x8(0.0f);

  const device uint* kqh = kq + (size_t)hkv * (size_t)kq_strides[1];
  const device half* ksh = ksc + (size_t)hkv * (size_t)ksc_strides[1];
  const device uint* vqh = vq + (size_t)hkv * (size_t)vq_strides[1];
  const device half* vsh = vsc + (size_t)hkv * (size_t)vsc_strides[1];
  const size_t kqs = (size_t)kq_strides[2], kss = (size_t)ksc_strides[2];
  const size_t vqs = (size_t)vq_strides[2], vss = (size_t)vsc_strides[2];

  const int r = fm + 8 * h_sg;
  const int lim = Tk - TQ + 1 + (r % TQ);
  const int bi_k = fm & 3;
  const int bi_v = fn & 3;

  for (int t0 = s0; t0 < s1; t0 += 8) {
    const int ra = t0 + fn, rb = ra + 1;
    const bool a_ok = ra < s1, b_ok = rb < s1;
    const size_t rka = (size_t)min(ra, Tk - 1), rkb = (size_t)min(rb, Tk - 1);
    simdgroup_float8x8 S = simdgroup_float8x8(0.0f);
    {
      const device uint4* ka4 = (const device uint4*)(kqh + rka * kqs);
      const device uint4* kb4 = (const device uint4*)(kqh + rkb * kqs);
      #pragma clang loop unroll(disable)
      for (int w4 = 0; w4 < DK / 16; ++w4) {
        const uint4 WA = ka4[w4], WB = kb4[w4];
        float sa = 0.0f, sb = 0.0f;
        if constexpr (GS >= 16) {
          const int g = (w4 * 16) / GS;
          const float sa_raw = float(ksh[rka * kss + (size_t)g]);
          const float sb_raw = float(ksh[rkb * kss + (size_t)g]);
          sa = metal::isfinite(sa_raw) ? sa_raw : 0.0f;
          sb = metal::isfinite(sb_raw) ? sb_raw : 0.0f;
        }
        UNR for (int u = 0; u < 2; ++u) {
          const int j = 2 * w4 + u;
          if constexpr (GS < 16) {
            const int g = (8 * j) / GS;
            const float sa_raw = float(ksh[rka * kss + (size_t)g]);
            const float sb_raw = float(ksh[rkb * kss + (size_t)g]);
            sa = metal::isfinite(sa_raw) ? sa_raw : 0.0f;
            sb = metal::isfinite(sb_raw) ? sb_raw : 0.0f;
          }
          const int wl = 2 * u + (fm >> 2);
          const char4 qa4 = as_type<char4>(WA[wl]);
          const char4 qb4 = as_type<char4>(WB[wl]);
          simdgroup_float8x8 kt;
          kt.thread_elements()[0] = float(qa4[bi_k]) * sa;
          kt.thread_elements()[1] = float(qb4[bi_k]) * sb;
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
      const size_t rvc = (size_t)min(rv, Tk - 1);
      const bool rv_ok = rv < s1;
      const device uint4* v4p = (const device uint4*)(vqh + rvc * vqs);
      UNR for (int w4 = 0; w4 < DV / 16; ++w4) {
        const uint4 W = v4p[w4];
        float sv = 0.0f;
        if constexpr (GS >= 16) {
          const int g = (w4 * 16) / GS;
          const float sv_raw = rv_ok ? float(vsh[rvc * vss + (size_t)g]) : 0.0f;
          sv = metal::isfinite(sv_raw) ? sv_raw : 0.0f;
        }
        UNR for (int u = 0; u < 2; ++u) {
          const int j = 2 * w4 + u;
          if constexpr (GS < 16) {
            const int g = (8 * j) / GS;
            const float sv_raw = rv_ok ? float(vsh[rvc * vss + (size_t)g]) : 0.0f;
            sv = metal::isfinite(sv_raw) ? sv_raw : 0.0f;
          }
          const int wl = 2 * u + (fn >> 2);
          const char4 v4 = as_type<char4>(W[wl]);
          simdgroup_float8x8 vt;
          vt.thread_elements()[0] = float(v4[bi_v]) * sv;
          vt.thread_elements()[1] = float(v4[bi_v + 1]) * sv;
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
      const size_t slot = ((size_t)hkv * (size_t)LQ + (size_t)r) * (size_t)nblk + (size_t)blk;
      if (fn == 0) { m_out[slot] = M; l_out[slot] = L; }
      UNR for (int j = 0; j < NDV; ++j) {
        simdgroup_float8x8 t;
        simdgroup_load(t, src + 8 * j, DV);
        o_out[slot * (size_t)DV + (size_t)(8 * j + fn)] = O[j].thread_elements()[0] + t.thread_elements()[0];
        o_out[slot * (size_t)DV + (size_t)(8 * j + fn + 1)] = O[j].thread_elements()[1] + t.thread_elements()[1];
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
      const size_t slot = ((size_t)hkv * (size_t)LQ + (size_t)r) * (size_t)nblk + (size_t)blk;
      if (fn == 0) { m_out[slot] = M; l_out[slot] = L; }
      UNR for (int j = 0; j < NDV; ++j) {
        o_out[slot * (size_t)DV + (size_t)(8 * j + fn)] = O[j].thread_elements()[0];
        o_out[slot * (size_t)DV + (size_t)(8 * j + fn + 1)] = O[j].thread_elements()[1];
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

const size_t kq_base = (size_t)hkv * (size_t)kq_strides[1];
const size_t ks_base = (size_t)hkv * (size_t)ksc_strides[1];

for (int t = int(tid); t < rows; t += NT) {
  const size_t row = kq_base + (size_t)(t0 + t) * (size_t)kq_strides[2];
  const size_t grow = ks_base + (size_t)(t0 + t) * (size_t)ksc_strides[2];
  float sc[LQ];
  for (int r = 0; r < LQ; ++r) sc[r] = 0.0f;
  for (int g = 0; g < DK / GS; ++g) {
    const float sj_raw = float(ksc[grow + (size_t)g]);
    const float sj = metal::isfinite(sj_raw) ? sj_raw : 0.0f;
    const size_t wbase = row + (size_t)(g * G_WORDS);
    for (int wi = 0; wi < G_WORDS; ++wi) {
      const char4 q4 = as_type<char4>(uint(kq[wbase + (size_t)wi]));
      const int e0 = g * GS + wi * 4;
      const float k0 = float(q4.x) * sj;
      const float k1 = float(q4.y) * sj;
      const float k2 = float(q4.z) * sj;
      const float k3 = float(q4.w) * sj;
      for (int gi = 0; gi < GQA; ++gi) {
        const size_t qh = ((size_t)hkv * (size_t)GQA + (size_t)gi) * (size_t)q_strides[1];
        for (int tq = 0; tq < TQ; ++tq) {
          const size_t qr = qh + (size_t)tq * (size_t)q_strides[2] + (size_t)e0;
          const int r_idx = gi * TQ + tq;
          sc[r_idx] += float(q[qr + 0]) * k0;
          sc[r_idx] += float(q[qr + 1]) * k1;
          sc[r_idx] += float(q[qr + 2]) * k2;
          sc[r_idx] += float(q[qr + 3]) * k3;
        }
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
  const size_t r = (size_t)hkv * (size_t)LQ + (size_t)tid;
  m_out[r * (size_t)nblk + (size_t)blk] = ml_tg[tid];
  l_out[r * (size_t)nblk + (size_t)blk] = ml_tg[LQ + tid];
}

const size_t vq_base = (size_t)hkv * (size_t)vq_strides[1];
const size_t vs_base = (size_t)hkv * (size_t)vsc_strides[1];

for (int e = int(tid); e < DV; e += NT) {
  float accg[LQ];
  for (int r = 0; r < LQ; ++r) accg[r] = 0.0f;
  const int wi = e >> 2;
  const int bi = e & 3;
  const int g_idx = e / GS;
  for (int t = 0; t < rows; ++t) {
    const size_t row = vq_base + (size_t)(t0 + t) * (size_t)vq_strides[2];
    const char4 v4 = as_type<char4>(uint(vq[row + (size_t)wi]));
    const float sv_raw = float(vsc[vs_base + (size_t)(t0 + t) * (size_t)vsc_strides[2] + (size_t)g_idx]);
    const float sv = metal::isfinite(sv_raw) ? sv_raw : 0.0f;
    const float vv = float(v4[bi]) * sv;
    for (int r = 0; r < LQ; ++r) accg[r] += p_tg[r * BLOCK + t] * vv;
  }
  for (int r = 0; r < LQ; ++r) {
    const size_t orow = (size_t)hkv * (size_t)LQ + (size_t)r;
    o_out[(orow * (size_t)nblk + (size_t)blk) * (size_t)DV + (size_t)e] = accg[r];
  }
}
