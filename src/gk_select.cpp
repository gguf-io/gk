// Selection of the k largest, for the CPU pass.
//
// The choice among equal values is part of the result - see gk_select_heap.h,
// which holds the algorithm and is shared with the device kernel, so that the
// CPU on every platform and the GPU all make the same one.

#include "gk_select_heap.h"

#include <cstdint>

extern "C" void gk_top_k_select(const float * data, int64_t n, int64_t k, int32_t * idx);

namespace {

struct gk_val_f32 {
    const float * data;
    float operator()(int32_t i) const {
        return data[i];
    }
};

} // namespace

// Leaves the indices of the k largest of data[0..n) in idx[0..k), largest first.
void gk_top_k_select(const float * data, int64_t n, int64_t k, int32_t * idx) {
    gk_select_top_k(n, k, idx, gk_val_f32{data});
}
