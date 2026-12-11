// The top-k selection, written out.
//
// Which k indices are the largest has one answer only when the values are
// distinct, and the picks from a tie are not thrown away: an indexer turns
// them into an attention mask. So the choice among equals is part of the
// result, and every place that computes top_k has to make the same one.
//
// The reference runtime's choice is what std::partial_sort over the index list
// with a plain greater-than does in libstdc++: build a heap of the first k,
// replace its root with every later element that beats it, then sort the heap.
// A standard library is free to order equals differently, so calling
// std::partial_sort gives one answer on Linux and another under MSVC, and a
// device kernel can call neither. This is that algorithm spelled out once,
// with no library underneath, and included by both the CPU pass
// (gk_select.cpp) and the CUDA kernel - they cannot then disagree, on any
// platform. tests/test_select.cpp checks it against std::partial_sort where
// the library is the one it was taken from.
//
// GK_SELECT_FN is the function qualifier: plain inline for the host, the
// device attributes for a kernel. `Val` is anything with float operator()(int32_t).

#pragma once

#include <stdint.h>

#ifndef GK_SELECT_FN
#define GK_SELECT_FN static inline
#endif

// "a sorts before b": descending by value
#define GK_SELECT_CMP(a, b) (val(a) > val(b))

template <typename Val>
GK_SELECT_FN void gk_select_push_heap(int32_t * first, int64_t hole, int64_t top, int32_t value, const Val & val) {
    int64_t parent = (hole - 1) / 2;
    while (hole > top && GK_SELECT_CMP(first[parent], value)) {
        first[hole] = first[parent];
        hole   = parent;
        parent = (hole - 1) / 2;
    }
    first[hole] = value;
}

template <typename Val>
GK_SELECT_FN void gk_select_adjust_heap(int32_t * first, int64_t hole, int64_t len, int32_t value, const Val & val) {
    const int64_t top = hole;
    int64_t child = hole;

    while (child < (len - 1) / 2) {
        child = 2 * (child + 1);
        if (GK_SELECT_CMP(first[child], first[child - 1])) {
            child--;
        }
        first[hole] = first[child];
        hole = child;
    }
    if ((len & 1) == 0 && child == (len - 2) / 2) {
        child = 2 * (child + 1);
        first[hole] = first[child - 1];
        hole = child - 1;
    }

    gk_select_push_heap(first, hole, top, value, val);
}

// Leaves the indices of the k largest of val(0..n) in idx[0..k), largest
// first. idx needs room for k only: the elements past k are never stored, as
// partial_sort's writes to them do not feed back into the first k.
template <typename Val>
GK_SELECT_FN void gk_select_top_k(int64_t n, int64_t k, int32_t * idx, const Val & val) {
    if (k <= 0) {
        return;
    }

    for (int64_t i = 0; i < k; ++i) {
        idx[i] = (int32_t) i;
    }

    // make_heap
    if (k >= 2) {
        for (int64_t parent = (k - 2) / 2; ; --parent) {
            gk_select_adjust_heap(idx, parent, k, idx[parent], val);
            if (parent == 0) {
                break;
            }
        }
    }

    // every later element that beats the root takes its place
    for (int64_t i = k; i < n; ++i) {
        if (GK_SELECT_CMP((int32_t) i, idx[0])) {
            gk_select_adjust_heap(idx, 0, k, (int32_t) i, val);
        }
    }

    // sort_heap
    for (int64_t last = k - 1; last > 0; --last) {
        const int32_t value = idx[last];
        idx[last] = idx[0];
        gk_select_adjust_heap(idx, 0, last, value, val);
    }
}
