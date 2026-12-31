// Merge canonical shard results in global ID space. Inputs are contiguous
// row-major arrays with one width per shard, already sorted by score and ID.
#include <stddef.h>
#include <stdint.h>

int anchork_merge_v1(size_t groups, size_t rows, size_t k, int ip,
                     const size_t *widths, const float *const *scores,
                     const int64_t *const *ids, float *out, int64_t *out_ids) {
    if (!groups || groups > 8) return -1;
    for (size_t row = 0; row < rows; ++row) {
        size_t pos[8] = {0};
        for (size_t rank = 0; rank < k; ++rank) {
            size_t best = groups;
            float value = 0;
            int64_t id = 0;
            for (size_t g = 0; g < groups; ++g) {
                if (pos[g] == widths[g]) continue;
                size_t at = row * widths[g] + pos[g];
                float next = scores[g][at];
                if (best == groups || (ip ? next > value : next < value) ||
                    (next == value && ids[g][at] < id)) {
                    best = g;
                    value = next;
                    id = ids[g][at];
                }
            }
            if (best == groups) return -1;
            ++pos[best];
            out[row * k + rank] = value;
            out_ids[row * k + rank] = id;
        }
    }
    return 0;
}
