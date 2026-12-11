// The ggml compatibility layer's newer entry points, through the ggml API.
//
// test-ops-vs-ggml checks gk's kernels against the reference library, and
// cannot link the compatibility layer at the same time: both define ggml_*.
// So what that harness cannot see is checked here - the lowerings the layer
// does on its own (a scaled matmul is a matmul and a multiply), the calls that
// look through such a lowering, and the backend calls that take a list.
// Expected values are computed by plain loops in this file.
//
// Not part of the gk standalone build, which does not build the layer. Against
// an engine build tree:
//
//   cc -O2 -I compat/include tests/test_compat_ext.c
//      <build>/gk/compat/libggml.a <build>/gk/compat/gk/libgk.a
//      -lstdc++ -lm -lpthread -o test-compat-ext

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fails  = 0;
static int g_checks = 0;

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;

static float frand(void) {
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (float) (uint32_t) (g_rng >> 33) / (float) 0x7fffffffu * 2.0f - 1.0f;
}

static void check(const char * name, bool ok) {
    g_checks++;
    printf("  %-34s %s\n", name, ok ? "ok" : "FAIL");
    g_fails += ok ? 0 : 1;
}

static void check_close(const char * name, const float * got, const float * want, int64_t n) {
    double worst = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double scale = fmax(fmax(fabs(got[i]), fabs(want[i])), 1e-4);
        worst = fmax(worst, fabs((double) got[i] - (double) want[i]) / scale);
    }
    g_checks++;
    const bool ok = worst <= 1e-4;
    printf("  %-34s %s (%lld elems, worst rel %.2g)\n", name, ok ? "ok" : "FAIL", (long long) n, worst);
    g_fails += ok ? 0 : 1;
}

static struct ggml_tensor * rand_f32(struct ggml_context * ctx, int64_t n0, int64_t n1, int64_t n2) {
    struct ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2);
    for (int64_t i = 0; i < ggml_nelements(t); ++i) {
        ((float *) t->data)[i] = frand();
    }
    return t;
}

static void compute(struct ggml_context * ctx, struct ggml_tensor * out) {
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 2);
}

// --------------------------------------------------------------------------

static void test_scaled_matmul(struct ggml_context * ctx) {
    printf("matmul with a weight scale\n");

    const int64_t K = 48, N = 10, T = 4;

    struct ggml_tensor * w  = rand_f32(ctx, K, N, 1);
    struct ggml_tensor * x  = rand_f32(ctx, K, T, 1);
    struct ggml_tensor * sv = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    struct ggml_tensor * ss = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    for (int64_t i = 0; i < N; ++i) {
        ((float *) sv->data)[i] = 0.5f + fabsf(frand());
    }
    ((float *) ss->data)[0] = 1.75f;

    float * want = (float *) malloc((size_t) (N * T) * sizeof(float));
    float * tmp  = (float *) malloc((size_t) (N * T) * sizeof(float));
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                acc += (double) ((float *) w->data)[n * K + k] * ((float *) x->data)[t * K + k];
            }
            want[t * N + n] = (float) acc;
        }
    }

    struct ggml_tensor * plain = ggml_mul_mat_ext(ctx, w, x, NULL, NULL);
    check("no scale is the plain op", plain->op == GGML_OP_MUL_MAT);
    compute(ctx, plain);
    check_close("mul_mat_ext no scale", (float *) plain->data, want, N * T);

    struct ggml_tensor * row = ggml_mul_mat_ext(ctx, w, x, sv, ss); // ss: the hint
    compute(ctx, row);
    for (int64_t i = 0; i < N * T; ++i) {
        tmp[i] = want[i] * ((float *) sv->data)[i % N];
    }
    check("result shape", row->ne[0] == N && row->ne[1] == T);
    check_close("mul_mat_ext per-row scale", (float *) row->data, tmp, N * T);

    struct ggml_tensor * sc = ggml_mul_mat_ext(ctx, w, x, ss, NULL);
    compute(ctx, sc);
    for (int64_t i = 0; i < N * T; ++i) {
        tmp[i] = want[i] * 1.75f;
    }
    check_close("mul_mat_ext scalar scale", (float *) sc->data, tmp, N * T);

    // the calls a runtime makes on what mul_mat_ext returned
    check("prec_set_acc through the scale", ggml_prec_set_acc(row, GGML_PREC_F32));
    check("prec_get_acc through the scale", ggml_prec_get_acc(row) == GGML_PREC_F32);
    check("prec_set_src(1) through the scale", ggml_prec_set_src(row, GGML_PREC_F16, 1));
    check("prec_get_src(1) through the scale", ggml_prec_get_src(row, 1) == GGML_PREC_F16);
    check("prec_set_src(0) is declined", !ggml_prec_set_src(row, GGML_PREC_F16, 0));
    check("prec on a plain matmul", ggml_prec_set_acc(plain, GGML_PREC_F16) &&
                                    ggml_prec_get_acc(plain) == GGML_PREC_F16);
    check("prec on another op is declined", !ggml_prec_set_acc(ggml_add(ctx, x, x), GGML_PREC_F32) &&
                                            ggml_prec_get_acc(ggml_add(ctx, x, x)) == GGML_PREC_DEFAULT);
    ggml_mul_mat_set_prec(row, GGML_PREC_F32); // older spelling: must not abort on the scaled form
    ggml_mul_mat_set_hint(row, GGML_HINT_NONE);
    check("older setters accept the scaled form", ggml_prec_get_acc(row) == GGML_PREC_F32);

    // the setting must not have disturbed the numbers
    compute(ctx, row);
    for (int64_t i = 0; i < N * T; ++i) {
        tmp[i] = want[i] * ((float *) sv->data)[i % N];
    }
    check_close("scaled result after the setters", (float *) row->data, tmp, N * T);

    ggml_backend_t cpu = ggml_backend_cpu_init();
    check("supports_op on the scaled form", ggml_backend_supports_op(cpu, row));
    ggml_backend_free(cpu);

    check("needs_scale", ggml_needs_scale(GGML_TYPE_NVFP4) && ggml_needs_scale(GGML_TYPE_F8_E4M3) &&
                         !ggml_needs_scale(GGML_TYPE_F32) && !ggml_needs_scale(GGML_TYPE_Q4_K));

    free(want);
    free(tmp);
}

static void test_scaled_matmul_id(struct ggml_context * ctx) {
    printf("indirect matmul with a weight scale\n");

    const int64_t K = 24, N = 6, n_as = 4, n_used = 3, T = 5;

    struct ggml_tensor * as  = rand_f32(ctx, K, N, n_as);
    struct ggml_tensor * b   = rand_f32(ctx, K, 1, T);
    struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, T);
    for (int64_t i = 0; i < n_used * T; ++i) {
        ((int32_t *) ids->data)[i] = (int32_t) ((i * 7 + 1) % (n_as + 1)) - 1; // -1 .. n_as-1
    }

    struct ggml_tensor * s1  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    struct ggml_tensor * se  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_as);
    struct ggml_tensor * sce = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, n_as);
    ((float *) s1->data)[0] = -0.625f;
    for (int64_t i = 0; i < n_as; ++i) {
        ((float *) se->data)[i] = 0.5f + fabsf(frand());
    }
    for (int64_t i = 0; i < N * n_as; ++i) {
        ((float *) sce->data)[i] = 0.5f + fabsf(frand());
    }

    // base[t][u][n] = as[id] row n . b[t], zero for an empty slot
    const int64_t n = N * n_used * T;
    float * base = (float *) calloc((size_t) n, sizeof(float));
    float * want = (float *) calloc((size_t) n, sizeof(float));
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t u = 0; u < n_used; ++u) {
            const int32_t id = ((int32_t *) ids->data)[t * n_used + u];
            for (int64_t r = 0; r < N && id >= 0; ++r) {
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    acc += (double) ((float *) as->data)[(id * N + r) * K + k] * ((float *) b->data)[t * K + k];
                }
                base[(t * n_used + u) * N + r] = (float) acc;
            }
        }
    }

    struct ggml_tensor * p = ggml_mul_mat_id_ext(ctx, as, b, ids, NULL, NULL);
    check("no scale is the plain op", p->op == GGML_OP_MUL_MAT_ID);
    compute(ctx, p);
    check_close("mul_mat_id_ext no scale, -1 ids", (float *) p->data, base, n);

    struct ggml_tensor * o1 = ggml_mul_mat_id_ext(ctx, as, b, ids, s1, NULL);
    compute(ctx, o1);
    for (int64_t i = 0; i < n; ++i) {
        want[i] = base[i] * -0.625f;
    }
    check_close("mul_mat_id_ext per-tensor scale", (float *) o1->data, want, n);

    struct ggml_tensor * o2 = ggml_mul_mat_id_ext(ctx, as, b, ids, se, s1); // s1: the hint
    compute(ctx, o2);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t id = ((int32_t *) ids->data)[i / N];
        want[i] = id < 0 ? 0.0f : base[i] * ((float *) se->data)[id];
    }
    check("result shape", o2->ne[0] == N && o2->ne[1] == n_used && o2->ne[2] == T);
    check_close("mul_mat_id_ext per-expert scale", (float *) o2->data, want, n);

    struct ggml_tensor * o3 = ggml_mul_mat_id_ext(ctx, as, b, ids, sce, NULL);
    compute(ctx, o3);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t id = ((int32_t *) ids->data)[i / N];
        want[i] = id < 0 ? 0.0f : base[i] * ((float *) sce->data)[id * N + i % N];
    }
    check_close("mul_mat_id_ext channel+expert scale", (float *) o3->data, want, n);

    check("prec through the scale", ggml_prec_set_acc(o3, GGML_PREC_F32) &&
                                    ggml_prec_get_acc(o3) == GGML_PREC_F32 &&
                                    ggml_prec_set_acc(o1, GGML_PREC_F32) &&
                                    ggml_prec_get_acc(o1) == GGML_PREC_F32);

    ggml_backend_t cpu = ggml_backend_cpu_init();
    check("supports_op on the scaled forms", ggml_backend_supports_op(cpu, o1) &&
                                             ggml_backend_supports_op(cpu, o2) &&
                                             ggml_backend_supports_op(cpu, o3));
    ggml_backend_free(cpu);

    free(base);
    free(want);
}

static void test_attention_spellings(struct ggml_context * ctx) {
    printf("attention setters, both spellings\n");

    const int64_t D = 16, n_b = 3, nh = 2, n_kv = 9, n_bins = 4;

    struct ggml_tensor * q = rand_f32(ctx, D, n_b, nh);
    struct ggml_tensor * k = rand_f32(ctx, D, n_kv, nh);
    struct ggml_tensor * v = rand_f32(ctx, D, n_kv, nh);
    struct ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_b);
    memset(m->data, 0, ggml_nbytes(m));

    struct ggml_tensor * bias = rand_f32(ctx, n_bins, nh, n_b);
    struct ggml_tensor * bidx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, n_b);
    for (int64_t i = 0; i < n_kv * n_b; ++i) {
        ((int32_t *) bidx->data)[i] = (int32_t) (i % n_bins);
    }
    struct ggml_tensor * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nh);
    ((float *) sinks->data)[0] = 0.25f;
    ((float *) sinks->data)[1] = -0.5f;

    struct ggml_tensor * a = ggml_flash_attn_ext(ctx, q, k, v, m, 0.25f, 0.0f, 0.0f);
    struct ggml_tensor * b = ggml_flash_attn_ext(ctx, q, k, v, m, 0.25f, 0.0f, 0.0f);

    check("no bias to begin with", !ggml_flash_attn_ext_has_bias(a) && !ggml_flash_attn_ext_bias_is_indexed(a) &&
                                   !ggml_flash_attn_ext_has_indexed_bias(a));

    ggml_flash_attn_ext_set_bias(a, bias, bidx);
    ggml_flash_attn_ext_add_indexed_bias(b, bias, bidx);
    ggml_flash_attn_ext_set_sinks(a, sinks);
    ggml_flash_attn_ext_add_sinks(b, sinks);
    ggml_flash_attn_ext_set_n_kv_max(a, 7);

    check("bias reported", ggml_flash_attn_ext_has_bias(a) && ggml_flash_attn_ext_bias_is_indexed(a) &&
                           ggml_flash_attn_ext_has_indexed_bias(b));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, a);
    ggml_build_forward_expand(gf, b);
    ggml_graph_compute_with_ctx(ctx, gf, 2);
    check("old and new spellings agree", memcmp(a->data, b->data, ggml_nbytes(a)) == 0);

    struct ggml_tensor * c = ggml_flash_attn_ext(ctx, q, k, v, m, 0.25f, 0.0f, 0.0f);
    compute(ctx, c);
    check("and the bias changed the answer", memcmp(a->data, c->data, ggml_nbytes(a)) != 0);

    ggml_flash_attn_ext_set_bias(a, NULL, NULL);
    ggml_flash_attn_ext_set_sinks(a, NULL);
    check("bias cleared", !ggml_flash_attn_ext_has_bias(a));
    compute(ctx, a);
    check("cleared is the plain op again", memcmp(a->data, c->data, ggml_nbytes(a)) == 0);
}

static void test_forward_order(struct ggml_context * ctx) {
    printf("graph order\n");

    struct ggml_tensor * x = rand_f32(ctx, 8, 1, 1);
    struct ggml_tensor * y = ggml_sqr(ctx, x);
    struct ggml_tensor * z = ggml_add(ctx, y, x);
    struct ggml_tensor * late = ggml_scale(ctx, x, 2.0f);
    struct ggml_tensor * w = ggml_add(ctx, z, late);

    // `late` asked for first: it is placed ahead of what the root would
    // otherwise have put there, and is not placed a second time
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_order(gf, late);
    const int n_first = ggml_graph_n_nodes(gf);
    ggml_build_forward_expand(gf, w);

    check("the ordered node comes first", n_first == 1 && ggml_graph_node(gf, 0) == late);

    int seen = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        seen += ggml_graph_node(gf, i) == late;
    }
    check("and only once", seen == 1 && ggml_graph_n_nodes(gf) == 4);
    check("the root is still last", ggml_graph_node(gf, -1) == w);

    ggml_graph_compute_with_ctx(ctx, gf, 1);
    bool ok = true;
    for (int i = 0; i < 8; ++i) {
        const float xv = ((float *) x->data)[i];
        ok = ok && fabsf(((float *) w->data)[i] - (xv * xv + xv + 2.0f * xv)) < 1e-5f;
    }
    check("and the graph computes", ok);
}

static void test_reset(void) {
    printf("context reset\n");

    struct ggml_init_params ip = { .mem_size = 1u << 20, .mem_buffer = NULL, .no_alloc = false };
    struct ggml_context * ctx = ggml_init(ip);

    struct ggml_tensor * first = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1000);
    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1000);
    const size_t used = ggml_used_mem(ctx);

    ggml_reset(ctx);
    check("nothing in use after a reset", ggml_used_mem(ctx) == 0 && ggml_get_first_tensor(ctx) == NULL);

    struct ggml_tensor * again = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1000);
    check("the arena starts over", again == first && ggml_get_first_tensor(ctx) == again &&
                                   ggml_used_mem(ctx) < used);

    // and it can be filled as many times as it is emptied
    bool ok = true;
    for (int round = 0; round < 50 && ok; ++round) {
        ggml_reset(ctx);
        for (int i = 0; i < 200; ++i) {
            ok = ok && ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1000) != NULL; // 800 KB a round
        }
    }
    check("refilled 50 times over", ok);

    ggml_reset(NULL); // tolerated
    ggml_free(ctx);
}

// --------------------------------------------------------------------------

static int g_realloc_calls   = 0;
static int g_realloc_ids     = 0;
static int g_realloc_size    = 0;
static void * g_realloc_user = NULL;

static void on_realloc(ggml_backend_sched_t sched, struct ggml_cgraph * graph,
                       bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    (void) sched; (void) graph;
    g_realloc_calls++;
    g_realloc_ids  += backend_ids_changed ? 1 : 0;
    g_realloc_size += graph_size_changed ? 1 : 0;
    g_realloc_user  = user_data;
}

static void test_backend_lists(void) {
    printf("backend calls that take a list\n");

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(cpu);

    struct ggml_init_params ip = { .mem_size = ggml_tensor_overhead() * 32, .mem_buffer = NULL, .no_alloc = true };
    struct ggml_context * ctx = ggml_init(ip);

    struct ggml_tensor * t[4];
    t[0] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 100);
    t[1] = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 33, 3);
    t[2] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 7);
    t[3] = ggml_view_1d(ctx, t[0], 10, 40 * sizeof(float)); // a view: no storage of its own

    size_t each = 0;
    for (int i = 0; i < 3; ++i) {
        each += ggml_backend_buft_get_alloc_size(buft, t[i]);
    }
    const size_t total = ggml_backend_buft_get_alloc_size_n(buft, t, 4);
    check("alloc_size_n covers the owners", total >= each);

    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer_n(buft, t, 4);
    check("alloc_buffer_n", buf != NULL && t[0]->data != NULL && t[1]->data != NULL && t[2]->data != NULL);
    check("one buffer for all of them", t[0]->buffer == buf && t[1]->buffer == buf && t[2]->buffer == buf);
    check("buffer no smaller than asked", buf != NULL && ggml_backend_buffer_get_size(buf) >= each);
    check("the view lands in its parent", t[3]->data == (char *) t[0]->data + 40 * sizeof(float));

    // no two owners overlap
    bool disjoint = true;
    for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            const char * a = (const char *) t[i]->data, * b = (const char *) t[j]->data;
            disjoint = disjoint && (a + ggml_nbytes(t[i]) <= b || b + ggml_nbytes(t[j]) <= a);
        }
    }
    check("owners do not overlap", disjoint);

    // set_n / get_n: one staging block, an offset and a size per tensor
    uint8_t stage[1024], back[1024];
    for (int i = 0; i < 1024; ++i) {
        stage[i] = (uint8_t) (i * 31 + 7);
    }
    memset(back, 0, sizeof(back));

    struct ggml_tensor * const lst[3] = { t[0], t[1], t[2] };
    const size_t offs[3]  = { 8, 0, 4 };       // into each tensor
    const size_t sizes[3] = { 200, 198, 24 };
    const size_t doffs[3] = { 0, 300, 600 };   // into the staging block

    ggml_backend_tensor_memset(t[0], 0, 0, ggml_nbytes(t[0]));
    ggml_backend_tensor_memset(t[1], 0, 0, ggml_nbytes(t[1]));
    ggml_backend_tensor_memset(t[2], 0, 0, ggml_nbytes(t[2]));
    ggml_backend_tensor_set_n(lst, stage, offs, sizes, doffs, 3);

    bool set_ok = true;
    for (int i = 0; i < 3; ++i) {
        set_ok = set_ok && memcmp((const char *) lst[i]->data + offs[i], stage + doffs[i], sizes[i]) == 0;
    }
    set_ok = set_ok && ((const uint8_t *) t[0]->data)[7] == 0 && ((const uint8_t *) t[0]->data)[208] == 0;
    check("tensor_set_n", set_ok);

    ggml_backend_tensor_get_n((const struct ggml_tensor * const *) lst, back, offs, sizes, doffs, 3);
    bool get_ok = true;
    for (int i = 0; i < 3; ++i) {
        get_ok = get_ok && memcmp(back + doffs[i], stage + doffs[i], sizes[i]) == 0;
    }
    get_ok = get_ok && back[200] == 0 && back[299] == 0; // the gap was left alone
    check("tensor_get_n", get_ok);

    // copy_n into a second buffer
    struct ggml_tensor * d[3];
    d[0] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 100);
    d[1] = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 33, 3);
    d[2] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 7);
    ggml_backend_buffer_t buf2 = ggml_backend_buft_alloc_buffer_n(buft, d, 3);
    ggml_backend_tensor_copy_n((const struct ggml_tensor * const *) lst, d, 3);
    bool copy_ok = buf2 != NULL;
    for (int i = 0; i < 3 && copy_ok; ++i) {
        copy_ok = memcmp(d[i]->data, lst[i]->data, ggml_nbytes(d[i])) == 0;
    }
    check("tensor_copy_n", copy_ok);

    ggml_backend_dev_t dev = ggml_backend_get_device(cpu);
    struct ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    check("device caps filled", props.caps.mmap_support && !props.caps.fast_async_host_input);

    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(buf2);
    ggml_free(ctx);

    // the scheduler telling its owner that its buffers grew
    {
        struct ggml_init_params gp = { .mem_size = 1u << 20, .mem_buffer = NULL, .no_alloc = true };
        struct ggml_context * gctx = ggml_init(gp);

        ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, NULL, 1, 256, false, true);
        int tag = 0;
        ggml_backend_sched_set_realloc_callback(sched, on_realloc, &tag);

        struct ggml_tensor * in1 = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 64);
        ggml_set_input(in1);
        struct ggml_cgraph * small = ggml_new_graph(gctx);
        ggml_build_forward_expand(small, ggml_sqr(gctx, ggml_sqr(gctx, in1)));

        check("reserve", ggml_backend_sched_reserve(sched, small));
        const int after_reserve = g_realloc_calls;

        ggml_backend_sched_reset(sched);
        check("alloc within the reservation", ggml_backend_sched_alloc_graph(sched, small));
        check("no callback when nothing grew", g_realloc_calls == after_reserve);

        struct ggml_tensor * in2 = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1 << 16);
        ggml_set_input(in2);
        struct ggml_tensor * big = ggml_sqr(gctx, in2);
        for (int i = 0; i < 6; ++i) {
            big = ggml_add(gctx, ggml_sqr(gctx, big), in2);
        }
        struct ggml_cgraph * bigg = ggml_new_graph(gctx);
        ggml_build_forward_expand(bigg, big);

        ggml_backend_sched_reset(sched);
        check("alloc past the reservation", ggml_backend_sched_alloc_graph(sched, bigg));
        check("callback when the buffers grew", g_realloc_calls == after_reserve + 1 && g_realloc_user == &tag);
        check("its flags", g_realloc_ids == 0 && g_realloc_size == 1);

        ggml_backend_sched_reset(sched);
        ggml_backend_sched_alloc_graph(sched, bigg);
        check("and not again at the same size", g_realloc_calls == after_reserve + 1);

        ggml_backend_sched_set_copy_callback(sched, NULL, NULL); // accepted; nothing to copy on one backend

        ggml_backend_sched_free(sched);
        ggml_free(gctx);
    }

    ggml_backend_free(cpu);
}

int main(void) {
    struct ggml_init_params ip = { .mem_size = 64u << 20, .mem_buffer = NULL, .no_alloc = false };
    struct ggml_context * ctx = ggml_init(ip);

    test_scaled_matmul(ctx);
    test_scaled_matmul_id(ctx);
    test_attention_spellings(ctx);
    test_forward_order(ctx);
    test_reset();
    test_backend_lists();

    ggml_free(ctx);

    printf("\n%d checks, %d failures\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
