#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
namespace siliang_identity_order {
inline uint64_t key_hash(uint64_t key) {
    key += UINT64_C(0x9e3779b97f4a7c15);
    key = (key ^ (key >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    key = (key ^ (key >> 27)) * UINT64_C(0x94d049bb133111eb);
    return key ^ (key >> 31);
}
inline std::vector<size_t> order(const std::vector<int64_t> & keys) {
    std::vector<size_t> result(keys.size());
    for (size_t index = 0; index < keys.size(); ++index) result[index] = index;
    std::sort(result.begin(), result.end(), [&](size_t a, size_t b) {
        const uint64_t ah = key_hash(static_cast<uint64_t>(keys[a]));
        const uint64_t bh = key_hash(static_cast<uint64_t>(keys[b]));
        return ah < bh || (ah == bh && keys[a] < keys[b]);
    });
    return result;
}
}
