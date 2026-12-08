#pragma once

#include "ge_state.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mhp3rd::gpu {

// The vertex of a draw at position `index` of its primitive: through the
// index list when there is one, clamped to the vertices decoded.
inline std::uint16_t primitive_vertex(
    const NoInitVector<std::uint16_t> &indices, std::size_t vertex_count, std::size_t index) {
    const std::size_t last = vertex_count - 1u;
    const std::size_t mapped = indices.empty() ? index : indices[index];
    return static_cast<std::uint16_t>(std::min(mapped, last));
}

// Fills `out` with the triangle list a triangle, strip or fan primitive
// becomes, as indices into its decoded vertices. The order is the one the
// renderer expands vertices in: every triangle in the same place and with the
// same first (provoking) vertex, so an indexed draw of the decoded vertices
// rasterises exactly what a draw of the expanded ones does.
//
// `count` is the number of vertices the primitive consumes (the index count
// when it is indexed), `vertex_count` the number decoded, at most 65536.
// Returns false, leaving `out` empty, for any other primitive.
inline bool triangle_indices(PrimitiveType primitive, std::size_t count, const NoInitVector<std::uint16_t> &indices,
    std::size_t vertex_count, NoInitVector<std::uint16_t> &out) {
    out.clear();
    if (vertex_count == 0u)
        return primitive == PrimitiveType::Triangles || primitive == PrimitiveType::TriangleStrip ||
            primitive == PrimitiveType::TriangleFan;
    const auto last = static_cast<std::uint16_t>(vertex_count - 1u);
    const bool unindexed = indices.empty();
    const std::uint16_t *src = indices.data();

    switch (primitive) {
    case PrimitiveType::Triangles: {
        const std::size_t n = (count / 3u) * 3u;
        if (n == 0u) return true;
        out.resize(n);
        std::uint16_t *dst = out.data();
        if (unindexed) {
            if (n <= vertex_count) {
                for (std::size_t i = 0u; i < n; ++i) dst[i] = static_cast<std::uint16_t>(i);
            } else {
                for (std::size_t i = 0u; i < n; ++i)
                    dst[i] = static_cast<std::uint16_t>(std::min<std::size_t>(i, last));
            }
        } else {
            for (std::size_t i = 0u; i < n; ++i) dst[i] = std::min(src[i], last);
        }
        return true;
    }
    case PrimitiveType::TriangleStrip: {
        if (count < 3u) return true;
        const std::size_t tris = count - 2u;
        out.resize(tris * 3u);
        std::uint16_t *dst = out.data();
        if (unindexed && count <= vertex_count) {
            std::size_t i = 0u;
            for (; i + 1u < tris; i += 2u) {
                const auto v0 = static_cast<std::uint16_t>(i);
                const auto v1 = static_cast<std::uint16_t>(i + 1u);
                const auto v2 = static_cast<std::uint16_t>(i + 2u);
                const auto v3 = static_cast<std::uint16_t>(i + 3u);
                dst[0] = v0;
                dst[1] = v1;
                dst[2] = v2;
                dst[3] = v1;
                dst[4] = v3;
                dst[5] = v2;
                dst += 6u;
            }
            if (i < tris) {
                dst[0] = static_cast<std::uint16_t>(i);
                dst[1] = static_cast<std::uint16_t>(i + 1u);
                dst[2] = static_cast<std::uint16_t>(i + 2u);
            }
        } else if (!unindexed) {
            std::size_t i = 0u;
            for (; i + 1u < tris; i += 2u) {
                const std::uint16_t v0 = std::min(src[i], last);
                const std::uint16_t v1 = std::min(src[i + 1u], last);
                const std::uint16_t v2 = std::min(src[i + 2u], last);
                const std::uint16_t v3 = std::min(src[i + 3u], last);
                dst[0] = v0;
                dst[1] = v1;
                dst[2] = v2;
                dst[3] = v1;
                dst[4] = v3;
                dst[5] = v2;
                dst += 6u;
            }
            if (i < tris) {
                dst[0] = std::min(src[i], last);
                dst[1] = std::min(src[i + 1u], last);
                dst[2] = std::min(src[i + 2u], last);
            }
        } else {
            for (std::size_t i = 0u; i < tris; ++i) {
                const bool odd = (i & 1u) != 0u;
                dst[0] = static_cast<std::uint16_t>(std::min<std::size_t>(i, last));
                dst[1] = static_cast<std::uint16_t>(std::min<std::size_t>(odd ? i + 2u : i + 1u, last));
                dst[2] = static_cast<std::uint16_t>(std::min<std::size_t>(odd ? i + 1u : i + 2u, last));
                dst += 3u;
            }
        }
        return true;
    }
    case PrimitiveType::TriangleFan: {
        if (count < 3u) return true;
        const std::size_t tris = count - 2u;
        out.resize(tris * 3u);
        std::uint16_t *dst = out.data();
        if (unindexed && count <= vertex_count) {
            for (std::size_t i = 1u; i + 1u < count; ++i) {
                dst[0] = 0u;
                dst[1] = static_cast<std::uint16_t>(i);
                dst[2] = static_cast<std::uint16_t>(i + 1u);
                dst += 3u;
            }
        } else if (!unindexed) {
            const std::uint16_t v0 = std::min(src[0], last);
            for (std::size_t i = 1u; i + 1u < count; ++i) {
                dst[0] = v0;
                dst[1] = std::min(src[i], last);
                dst[2] = std::min(src[i + 1u], last);
                dst += 3u;
            }
        } else {
            for (std::size_t i = 1u; i + 1u < count; ++i) {
                dst[0] = 0u;
                dst[1] = static_cast<std::uint16_t>(std::min<std::size_t>(i, last));
                dst[2] = static_cast<std::uint16_t>(std::min<std::size_t>(i + 1u, last));
                dst += 3u;
            }
        }
        return true;
    }
    default:
        return false;
    }
}

} // namespace mhp3rd::gpu
