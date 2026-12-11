// Internal glue for the ggml compatibility layer.
//
// The layer keeps the historical ggml API as its public face and implements
// every function on gk. The two sides share struct layouts by construction -
// ggml_tensor and gk_tensor are field-for-field identical, and the op enums
// carry the same values - so the implementation is casts plus forwarding.
// The static asserts below are what make "by construction" a checked claim
// instead of a hope.

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

// the private header on purpose: this layer is part of the gk family and
// reaches the arena internals, the narrow-float helpers and the buffer structs
#include "gk_impl.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// logging and failure
// ---------------------------------------------------------------------------

void ggml_compat_log(enum ggml_log_level level, const char * fmt, ...);

#define GGML_LOG_ERROR(...) ggml_compat_log(GGML_LOG_LEVEL_ERROR, __VA_ARGS__)
#define GGML_LOG_WARN(...)  ggml_compat_log(GGML_LOG_LEVEL_WARN,  __VA_ARGS__)
#define GGML_LOG_INFO(...)  ggml_compat_log(GGML_LOG_LEVEL_INFO,  __VA_ARGS__)
#define GGML_LOG_DEBUG(...) ggml_compat_log(GGML_LOG_LEVEL_DEBUG, __VA_ARGS__)

// ggml.h defines the public spellings of these in terms of ggml_abort(); inside
// the layer they route to ggml_compat_abort() instead, which carries the
// printf format attribute and the noreturn hint. Undefine first so including
// ggml.h before this header is not a redefinition warning.

#ifdef __GNUC__
__attribute__((format(printf, 3, 4), noreturn))
#endif
void ggml_compat_abort(const char * file, int line, const char * fmt, ...);

#undef GGML_ABORT
#define GGML_ABORT(...) ggml_compat_abort(__FILE__, __LINE__, __VA_ARGS__)

#undef GGML_ASSERT
#define GGML_ASSERT(x) \
    do { \
        if (!(x)) { \
            ggml_compat_abort(__FILE__, __LINE__, "GGML_ASSERT(%s) failed", #x); \
        } \
    } while (0)

#undef GGML_UNUSED
#define GGML_UNUSED(x) (void) (x)

#undef GGML_PAD
#define GGML_PAD(x, n) (((x) + (n) - 1) & ~((n) - 1))

// ---------------------------------------------------------------------------
// the casts
//
// One macro pair per opaque type. Tensor and graph casts are pointer
// reinterpretation of layout-identical structs; the rest are opaque handles
// that only this layer ever dereferences.
// ---------------------------------------------------------------------------

#define GKT(t)  ((struct gk_tensor  *) (t))
#define GGT(t)  ((struct ggml_tensor *) (t))
#define GKC(c)  ((struct gk_ctx     *) (c))
#define GKG(g)  ((struct gk_cgraph  *) (g))
#define GGG(g)  ((struct ggml_cgraph *) (g))

#define GK_CONST_T(t) ((const struct gk_tensor *) (t))

// gk_status and ggml_status differ by design; map, never cast
enum ggml_status ggml_compat_status(enum gk_status st);

// ---------------------------------------------------------------------------
// scaled matmuls
//
// ggml_mul_mat_ext and ggml_mul_mat_id_ext with a weight scale are lowered to
// the plain matmul followed by a multiply, so that the matmul - the part that
// costs anything - stays exactly the node every backend already has a kernel
// for. The caller is handed the multiply, since that is the value it asked
// for, but it goes on to treat what it was handed as "the matmul": it sets a
// precision on it, and it asks a device whether it supports it. The multiply
// carries a mark so those calls can be pointed at the node they mean.
//
// The mark lives in the last op-param slot of the outer node, which neither
// MUL nor MUL_ID uses for anything.
// ---------------------------------------------------------------------------

#define GGML_COMPAT_SCALED_SLOT  15
#define GGML_COMPAT_SCALED_MAGIC 0x6b6d7873 // "sxmk"

// the matmul behind a scaled-matmul result; any other tensor is returned as is
static inline struct ggml_tensor * ggml_compat_matmul_of(const struct ggml_tensor * t) {
    if (t != NULL && (t->op == GGML_OP_MUL || t->op == GGML_OP_MUL_ID) && t->src[0] != NULL &&
        (t->src[0]->op == GGML_OP_MUL_MAT || t->src[0]->op == GGML_OP_MUL_MAT_ID) &&
        gk_get_op_params_i32((const struct gk_tensor *) t, GGML_COMPAT_SCALED_SLOT) == GGML_COMPAT_SCALED_MAGIC) {
        return t->src[0];
    }
    return (struct ggml_tensor *) t;
}

// ---------------------------------------------------------------------------
// the layout contract, checked
// ---------------------------------------------------------------------------

#ifdef __cplusplus
#define GGML_COMPAT_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define GGML_COMPAT_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

GGML_COMPAT_STATIC_ASSERT(sizeof(struct ggml_tensor) == sizeof(struct gk_tensor),
                          "ggml_tensor and gk_tensor must be layout-identical");
GGML_COMPAT_STATIC_ASSERT(offsetof(struct ggml_tensor, op) == offsetof(struct gk_tensor, op),
                          "op field must line up");
GGML_COMPAT_STATIC_ASSERT(offsetof(struct ggml_tensor, src) == offsetof(struct gk_tensor, src),
                          "src array must line up");
GGML_COMPAT_STATIC_ASSERT(offsetof(struct ggml_tensor, name) == offsetof(struct gk_tensor, name),
                          "name field must line up");
GGML_COMPAT_STATIC_ASSERT(GGML_MAX_DIMS == GK_MAX_DIMS && GGML_MAX_SRC == GK_MAX_SRC,
                          "dimension limits must agree");

// the enums travel inside shared structs, so their values are the contract
GGML_COMPAT_STATIC_ASSERT((int) GGML_TYPE_COUNT == (int) GK_TYPE_COUNT &&
                          (int) GGML_TYPE_Q4_K == (int) GK_TYPE_Q4_K &&
                          (int) GGML_TYPE_NVFP4 == (int) GK_TYPE_NVFP4 &&
                          (int) GGML_TYPE_F8_E4M3 == (int) GK_TYPE_F8_E4M3 &&
                          (int) GGML_TYPE_F8_E4M3 == 43 && (int) GGML_TYPE_COUNT == 44,
                          "type enums must agree");
GGML_COMPAT_STATIC_ASSERT((int) GGML_OP_COUNT == (int) GK_OP_COUNT &&
                          (int) GGML_OP_MUL_MAT == (int) GK_OP_MUL_MAT &&
                          (int) GGML_OP_FLASH_ATTN_EXT == (int) GK_OP_FLASH_ATTN_EXT &&
                          (int) GGML_OP_GLU == (int) GK_OP_GLU &&
                          (int) GGML_OP_ROPE_PE == (int) GK_OP_ROPE_PE &&
                          (int) GGML_OP_DSV4_HC_POST == (int) GK_OP_DSV4_HC_POST &&
                          (int) GGML_OP_TOP_K_MASK == (int) GK_OP_TOP_K_MASK &&
                          (int) GGML_OP_MUL_ID == (int) GK_OP_MUL_ID,
                          "op enums must agree");
GGML_COMPAT_STATIC_ASSERT((int) GGML_UNARY_OP_COUNT == (int) GK_UNARY_OP_COUNT &&
                          (int) GGML_UNARY_OP_SILU == (int) GK_UNARY_OP_SILU &&
                          (int) GGML_UNARY_OP_XIELU == (int) GK_UNARY_OP_XIELU,
                          "unary enums must agree");
GGML_COMPAT_STATIC_ASSERT((int) GGML_GLU_OP_COUNT == (int) GK_GLU_OP_COUNT &&
                          (int) GGML_GLU_OP_SWIGLU_OAI == (int) GK_GLU_OP_SWIGLU_OAI &&
                          (int) GGML_GLU_OP_SITU == (int) GK_GLU_OP_SITU &&
                          (int) GGML_GLU_OP_SWIGLU_CLAMP == (int) GK_GLU_OP_SWIGLU_CLAMP,
                          "glu enums must agree");
GGML_COMPAT_STATIC_ASSERT((int) GGML_PREC_F32 == (int) GK_PREC_F32 &&
                          (int) GGML_PREC_BF16 == (int) GK_PREC_BF16 &&
                          (int) GGML_PREC_F16 == (int) GK_PREC_F16 &&
                          (int) GGML_PREC_Q8 == (int) GK_PREC_Q8 &&
                          (int) GGML_PREC_Q4 == (int) GK_PREC_Q4,
                          "prec enums must agree");
GGML_COMPAT_STATIC_ASSERT((int) GGML_STATUS_SUCCESS == (int) GK_STATUS_SUCCESS,
                          "status enums must agree");

#ifdef __cplusplus
}
#endif
