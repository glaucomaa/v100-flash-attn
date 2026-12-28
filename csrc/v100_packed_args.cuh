#pragma once

#include <type_traits>
#include "v100_flash_attn_api.h"

namespace v100_fa {

// For self-attention all four tensors use the same three strides. The
// kernel can also skip GQA division, lengths lookup and causal offset math.
struct DenseFwdArgs {
    const __half *q, *k, *v;
    __half* out;
    float* lse;
    int h, n, d, sb, sh, sn;
    float scale, scale_log2;

    static bool supports(const FlashAttnFwdParams& p) {
        if (p.cu_seqlens_q || p.cu_seqlens_k || p.cache_seqlens || p.block_table ||
            p.H_q != p.H_kv || p.N_q != p.N_kv) return false;
        if (p.L && (p.l_stride_n != 1 || p.l_stride_h != p.N_q ||
                    p.l_stride_b != int64_t(p.H_q)*p.N_q)) return false;
        auto common = [](int64_t a, int64_t b, int64_t c, int64_t d) {
            return a >= 0 && a <= INT32_MAX && a == b && a == c && a == d;
        };
        return common(p.q_stride_b,p.k_stride_b,p.v_stride_b,p.o_stride_b) &&
               common(p.q_stride_h,p.k_stride_h,p.v_stride_h,p.o_stride_h) &&
               common(p.q_stride_n,p.k_stride_n,p.v_stride_n,p.o_stride_n);
    }

    explicit DenseFwdArgs(const FlashAttnFwdParams& p)
        : q(p.Q), k(p.K), v(p.V), out(p.O), lse(p.L), h(p.H_q), n(p.N_q), d(p.D),
          sb(int(p.q_stride_b)), sh(int(p.q_stride_h)), sn(int(p.q_stride_n)),
          scale(p.softmax_scale), scale_log2(p.softmax_scale_log2) {}

    __device__ __forceinline__ operator FlashAttnFwdParams() const {
        FlashAttnFwdParams p{};
        p.Q = q; p.K = k; p.V = v; p.O = out; p.L = lse;
        p.H_q = p.H_kv = h; p.N_q = p.N_kv = n; p.D = d;
        p.q_stride_b = p.k_stride_b = p.v_stride_b = p.o_stride_b = sb;
        p.q_stride_h = p.k_stride_h = p.v_stride_h = p.o_stride_h = sh;
        p.q_stride_n = p.k_stride_n = p.v_stride_n = p.o_stride_n = sn;
        p.l_stride_b = int64_t(h)*n; p.l_stride_h = n; p.l_stride_n = 1;
        p.window_size_left = p.window_size_right = -1;
        p.softmax_scale = scale; p.softmax_scale_log2 = scale_log2; p.rp_dropout = 1.f;
        return p;
    }
};
static_assert(sizeof(DenseFwdArgs) == 72);

// Private launch payload for regular attention and decode. Avoid passing
// unused feature parameters, 64-bit stride triples and dropout state to
// every CTA. Irregular inputs still use the full public parameter struct.
struct PackedFwdArgs {
    const __half *q, *k, *v;
    __half* out;
    float* lse;
    const int32_t *table, *lengths;
    int hq, hk, nq, nk;
    float scale, scale_log2;
    int page_size, table_stride, d, qb, kb;
    bool causal, right, q_bshd, k_bshd;

    static bool supports(const FlashAttnFwdParams& p) {
        if (p.cu_seqlens_q || p.cu_seqlens_k || p.alibi_slopes || p.softcap ||
            p.dropout_p || p.window_size_left >= 0 || (!p.is_causal && p.window_size_right >= 0) ||
            p.k_scales || p.v_scales || p.s_aux || p.prefix_lens || p.kv_dtype != 0)
            return false;
        if (p.L && (p.l_stride_n != 1 || p.l_stride_h != p.N_q ||
                    p.l_stride_b != int64_t(p.H_q)*p.N_q)) return false;
        if (p.block_table && (p.block_table_stride_b < 0 || p.block_table_stride_b > INT32_MAX))
            return false;
        const int64_t kb = p.block_table ? p.k_stride_block : p.k_stride_b;
        const int64_t vb = p.block_table ? p.v_stride_block : p.v_stride_b;
        if (p.q_stride_b < 0 || p.q_stride_b > INT32_MAX || kb < 0 || kb > INT32_MAX ||
            p.o_stride_b != p.q_stride_b || p.o_stride_n != p.q_stride_n ||
            p.o_stride_h != p.q_stride_h || vb != kb || p.v_stride_n != p.k_stride_n ||
            p.v_stride_h != p.k_stride_h) return false;
        auto regular = [&](int64_t sh, int64_t sn, int h, int n) {
            return sh == p.D ? sn == int64_t(h)*p.D : sn == p.D && sh == int64_t(n)*p.D;
        };
        return regular(p.q_stride_h, p.q_stride_n, p.H_q, p.N_q) &&
               regular(p.k_stride_h, p.k_stride_n, p.H_kv, p.block_table ? p.page_block_size : p.N_kv);
    }

    explicit PackedFwdArgs(const FlashAttnFwdParams& p)
        : q(p.Q), k(p.K), v(p.V), out(p.O), lse(p.L), table(p.block_table),
          lengths(p.cache_seqlens), hq(p.H_q), hk(p.H_kv), nq(p.N_q), nk(p.N_kv),
          scale(p.softmax_scale), scale_log2(p.softmax_scale_log2),
          page_size(p.page_block_size), table_stride(int(p.block_table_stride_b)), d(p.D),
          qb(int(p.q_stride_b)), kb(int(p.block_table ? p.k_stride_block : p.k_stride_b)),
          causal(p.is_causal), right(p.causal_bottom_right),
          q_bshd(p.q_stride_h == p.D), k_bshd(p.k_stride_h == p.D) {}

    __device__ __forceinline__ operator FlashAttnFwdParams() const {
        FlashAttnFwdParams p{};
        p.Q = q; p.K = k; p.V = v; p.O = out; p.L = lse;
        p.block_table = table; p.cache_seqlens = lengths;
        p.page_block_size = page_size; p.block_table_stride_b = table_stride;
        p.H_q = hq; p.H_kv = hk; p.N_q = nq; p.N_kv = nk; p.D = d;
        p.is_causal = causal; p.causal_bottom_right = right;
        p.window_size_left = p.window_size_right = -1;
        p.softmax_scale = scale; p.softmax_scale_log2 = scale_log2; p.rp_dropout = 1.f;
        p.q_stride_b = p.o_stride_b = qb;
        p.q_stride_h = p.o_stride_h = q_bshd ? d : int64_t(nq)*d;
        p.q_stride_n = p.o_stride_n = q_bshd ? int64_t(hq)*d : d;
        p.k_stride_b = p.v_stride_b = p.k_stride_block = p.v_stride_block = kb;
        p.k_stride_h = p.v_stride_h = k_bshd ? d : int64_t(table ? page_size : nk)*d;
        p.k_stride_n = p.v_stride_n = k_bshd ? int64_t(hk)*d : d;
        p.l_stride_b = int64_t(hq)*nq; p.l_stride_h = nq; p.l_stride_n = 1;
        return p;
    }
};
static_assert(sizeof(PackedFwdArgs) == 104);

// Compact launch payload for paged INT8 per-token-head KV decode (CUDA Graph safe).
struct PackedFwdArgsInt8 {
    const __half *q, *k, *v;
    __half* out;
    float* lse;
    const int32_t *table, *lengths;
    const float *k_scales, *v_scales;
    int hq, hk, nq, nk;
    float scale, scale_log2;
    int page_size, table_stride, d, qb, kb;
    int ks_b, ks_n, ks_h, vs_b, vs_n, vs_h;
    bool causal, right, q_bshd, k_bshd;

    static bool supports(const FlashAttnFwdParams& p) {
        if (!p.block_table || !p.k_scales || !p.v_scales) return false;
        if (p.cu_seqlens_q || p.cu_seqlens_k || p.alibi_slopes || p.softcap ||
            p.dropout_p || p.window_size_left >= 0 || (!p.is_causal && p.window_size_right >= 0) ||
            p.s_aux || p.prefix_lens)
            return false;
        if (p.L && (p.l_stride_n != 1 || p.l_stride_h != p.N_q ||
                    p.l_stride_b != int64_t(p.H_q)*p.N_q)) return false;
        if (p.block_table_stride_b < 0 || p.block_table_stride_b > INT32_MAX) return false;
        auto fits32 = [](int64_t x) { return x >= 0 && x <= INT32_MAX; };
        if (!fits32(p.q_stride_b) || !fits32(p.k_stride_block) ||
            !fits32(p.k_scale_stride_block) || !fits32(p.k_scale_stride_n) || !fits32(p.k_scale_stride_h) ||
            !fits32(p.v_scale_stride_block) || !fits32(p.v_scale_stride_n) || !fits32(p.v_scale_stride_h))
            return false;
        if (p.o_stride_b != p.q_stride_b || p.o_stride_n != p.q_stride_n || p.o_stride_h != p.q_stride_h ||
            p.v_stride_block != p.k_stride_block || p.v_stride_n != p.k_stride_n || p.v_stride_h != p.k_stride_h)
            return false;
        auto regular = [&](int64_t sh, int64_t sn, int h, int n) {
            return sh == p.D ? sn == int64_t(h)*p.D : sn == p.D && sh == int64_t(n)*p.D;
        };
        return regular(p.q_stride_h, p.q_stride_n, p.H_q, p.N_q) &&
               regular(p.k_stride_h, p.k_stride_n, p.H_kv, p.page_block_size);
    }

    explicit PackedFwdArgsInt8(const FlashAttnFwdParams& p)
        : q(p.Q), k(p.K), v(p.V), out(p.O), lse(p.L), table(p.block_table), lengths(p.cache_seqlens),
          k_scales(p.k_scales), v_scales(p.v_scales),
          hq(p.H_q), hk(p.H_kv), nq(p.N_q), nk(p.N_kv),
          scale(p.softmax_scale), scale_log2(p.softmax_scale_log2),
          page_size(p.page_block_size), table_stride(int(p.block_table_stride_b)), d(p.D),
          qb(int(p.q_stride_b)), kb(int(p.k_stride_block)),
          ks_b(int(p.k_scale_stride_block)), ks_n(int(p.k_scale_stride_n)), ks_h(int(p.k_scale_stride_h)),
          vs_b(int(p.v_scale_stride_block)), vs_n(int(p.v_scale_stride_n)), vs_h(int(p.v_scale_stride_h)),
          causal(p.is_causal), right(p.causal_bottom_right),
          q_bshd(p.q_stride_h == p.D), k_bshd(p.k_stride_h == p.D) {}

    __device__ __forceinline__ operator FlashAttnFwdParams() const {
        FlashAttnFwdParams p{};
        p.Q = q; p.K = k; p.V = v; p.O = out; p.L = lse;
        p.block_table = table; p.cache_seqlens = lengths;
        p.k_scales = k_scales; p.v_scales = v_scales;
        p.k_scale_stride_block = ks_b; p.k_scale_stride_n = ks_n; p.k_scale_stride_h = ks_h;
        p.v_scale_stride_block = vs_b; p.v_scale_stride_n = vs_n; p.v_scale_stride_h = vs_h;
        p.page_block_size = page_size; p.block_table_stride_b = table_stride;
        p.H_q = hq; p.H_kv = hk; p.N_q = nq; p.N_kv = nk; p.D = d;
        p.is_causal = causal; p.causal_bottom_right = right;
        p.window_size_left = p.window_size_right = -1;
        p.softmax_scale = scale; p.softmax_scale_log2 = scale_log2; p.rp_dropout = 1.f;
        p.q_stride_b = p.o_stride_b = qb;
        p.q_stride_h = p.o_stride_h = q_bshd ? d : int64_t(nq)*d;
        p.q_stride_n = p.o_stride_n = q_bshd ? int64_t(hq)*d : d;
        p.k_stride_b = p.v_stride_b = p.k_stride_block = p.v_stride_block = kb;
        p.k_stride_h = p.v_stride_h = k_bshd ? d : int64_t(page_size)*d;
        p.k_stride_n = p.v_stride_n = k_bshd ? int64_t(hk)*d : d;
        p.l_stride_b = int64_t(hq)*nq; p.l_stride_h = nq; p.l_stride_n = 1;
        return p;
    }
};

// For one token, only two strides of each source and one of each
// destination are needed. Keep arbitrary 64-bit source offsets valid.
struct AppendOneArgs {
    const __half *k, *v;
    __half *kc, *vc;
    int64_t kb, kh, vb, vh, kcb, vcb;
    int pages;

    explicit AppendOneArgs(const CacheAppendParams& a)
        : k(a.k), v(a.v), kc(a.kc), vc(a.vc), kb(a.k_stride[0]), kh(a.k_stride[2]),
          vb(a.v_stride[0]), vh(a.v_stride[2]), kcb(a.kc_stride[0]), vcb(a.vc_stride[0]),
          pages(a.pages) {}
};
static_assert(sizeof(AppendOneArgs) == 88);

} // namespace v100_fa
