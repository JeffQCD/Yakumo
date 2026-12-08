#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace mhp3rd::gpu {

// A proof about the complete decoded image, including texels outside this
// draw's UV range. Empty, missing or partially transparent images stay unknown.
inline bool opaque_pixels(const std::uint32_t *data, std::size_t count) {
    if (data == nullptr || count == 0u) return false;
    for (std::size_t i = 0u; i < count; ++i)
        if ((data[i] >> 24u) != 255u) return false;
    return true;
}

// Computes both whole-image opacity and an 8x8 spatial grid of minimum alpha
// per block in a single pass at texture upload time (64 bytes per texture).
// Allows opaque 3D draws sampling opaque sub-regions of a mixed alpha atlas
// (e.g. walls/terrain sharing a sheet with foliage cutouts) to safely drop
// `discard` and recover hardware Early-Z on TBDR GPUs (VideoCore VI V3D 4.2).
inline void compute_alpha_grid_8x8(const std::uint32_t *data, std::uint32_t width, std::uint32_t height,
    std::array<std::uint8_t, 64> &grid, bool &all_opaque) {
    grid.fill(255u);
    all_opaque = false;
    if (data == nullptr || width == 0u || height == 0u) {
        grid.fill(0u);
        return;
    }
    std::uint8_t global_min = 255u;
    for (std::uint32_t y = 0u; y < height; ++y) {
        const std::uint32_t ty = (y * 8u) / height;
        const std::uint32_t row_base = ty * 8u;
        const std::uint32_t *row = data + static_cast<std::size_t>(y) * width;
        for (std::uint32_t x = 0u; x < width; ++x) {
            const auto a = static_cast<std::uint8_t>(row[x] >> 24u);
            if (a < global_min) global_min = a;
            const std::uint32_t tx = (x * 8u) / width;
            std::uint8_t &cell = grid[row_base + tx];
            if (a < cell) cell = a;
        }
    }
    all_opaque = (global_min == 255u);
}

inline std::uint64_t alpha_grid_opaque_mask(const std::array<std::uint8_t, 64> &grid) noexcept {
    std::uint64_t mask = 0u;
    for (std::uint32_t i = 0u; i < 64u; ++i)
        if (grid[i] == 255u) mask |= (std::uint64_t{1u} << i);
    return mask;
}

// Fast O(1) bitmask check: returns true iff every cell in the 8x8 grid touched
// by [u0, u1] x [v0, v1] (expanded by +-1 texel for bilinear safety) has alpha == 255.
inline bool region_is_opaque_8x8(std::uint64_t opaque_mask, std::uint32_t width, std::uint32_t height, float u0,
    float u1, float v0, float v1, bool clamp_s, bool clamp_t) noexcept {
    if (opaque_mask == 0u || width == 0u || height == 0u || !std::isfinite(u0) || !std::isfinite(u1) ||
        !std::isfinite(v0) || !std::isfinite(v1))
        return false;
    const float pad_u = 1.0f / static_cast<float>(width);
    const float pad_v = 1.0f / static_cast<float>(height);
    const float su0 = u0 - pad_u;
    const float su1 = u1 + pad_u;
    const float sv0 = v0 - pad_v;
    const float sv1 = v1 + pad_v;

    auto axis_mask = [](float a, float b, bool clamp) noexcept -> std::uint8_t {
        if (clamp) {
            a = std::clamp(a, 0.0f, 1.0f);
            b = std::clamp(b, 0.0f, 1.0f);
            const int t0 = std::clamp(static_cast<int>(a * 8.0f), 0, 7);
            const int t1 = std::clamp(static_cast<int>(b * 8.0f), 0, 7);
            return static_cast<std::uint8_t>(((1u << (t1 - t0 + 1)) - 1u) << t0);
        }
        if (b - a >= 1.0f) return 0xFFu;
        const float fa_base = std::floor(a);
        const float fa = a - fa_base;
        const float fb = b - fa_base;
        const int t0 = std::clamp(static_cast<int>(fa * 8.0f), 0, 7);
        if (fb < 1.0f) {
            const int t1 = std::clamp(static_cast<int>(fb * 8.0f), 0, 7);
            return static_cast<std::uint8_t>(((1u << (t1 - t0 + 1)) - 1u) << t0);
        }
        const int t1_wrap = std::clamp(static_cast<int>((fb - 1.0f) * 8.0f), 0, 7);
        const std::uint8_t hi = static_cast<std::uint8_t>(0xFFu << t0);
        const std::uint8_t lo = static_cast<std::uint8_t>((1u << (t1_wrap + 1)) - 1u);
        return static_cast<std::uint8_t>(hi | lo);
    };

    const std::uint8_t mx = axis_mask(su0, su1, clamp_s);
    const std::uint8_t my = axis_mask(sv0, sv1, clamp_t);
    // Spread bit i of my into byte i (0xFF per selected row).
    std::uint64_t row_bits = my;
    row_bits = (row_bits | (row_bits << 28u)) & 0x0000000F0000000FULL;
    row_bits = (row_bits | (row_bits << 14u)) & 0x0003000300030003ULL;
    row_bits = (row_bits | (row_bits << 7u)) & 0x0101010101010101ULL;
    const std::uint64_t row_mask = row_bits * 0xFFULL;
    const std::uint64_t col_mask = static_cast<std::uint64_t>(mx) * 0x0101010101010101ULL;
    const std::uint64_t touched = row_mask & col_mask;
    return (opaque_mask & touched) == touched;
}

// Minimum alpha across the 8x8 tiles touched by [u0, u1] x [v0, v1], expanded
// by +-1 texel for bilinear (VK_FILTER_LINEAR) safety. Handles clamp and repeat
// conservatively; returns 0 if coordinates are non-finite.
inline std::uint8_t region_min_alpha(const std::array<std::uint8_t, 64> &grid, std::uint32_t width,
    std::uint32_t height, float u0, float u1, float v0, float v1, bool clamp_s, bool clamp_t) noexcept {
    if (width == 0u || height == 0u || !std::isfinite(u0) || !std::isfinite(u1) || !std::isfinite(v0) ||
        !std::isfinite(v1))
        return 0u;
    const float pad_u = 1.0f / static_cast<float>(width);
    const float pad_v = 1.0f / static_cast<float>(height);
    float su0 = u0 - pad_u;
    float su1 = u1 + pad_u;
    float sv0 = v0 - pad_v;
    float sv1 = v1 + pad_v;

    auto axis_mask = [](float a, float b, bool clamp) -> std::uint8_t {
        if (clamp) {
            a = std::clamp(a, 0.0f, 1.0f);
            b = std::clamp(b, 0.0f, 1.0f);
            const int t0 = std::clamp(static_cast<int>(a * 8.0f), 0, 7);
            const int t1 = std::clamp(static_cast<int>(b * 8.0f), 0, 7);
            std::uint8_t mask = 0u;
            for (int t = t0; t <= t1; ++t) mask |= static_cast<std::uint8_t>(1u << t);
            return mask;
        }
        if (b - a >= 1.0f) return 0xFFu;
        const float fa = a - std::floor(a);
        const float fb = b - std::floor(a);
        const int t0 = std::clamp(static_cast<int>(fa * 8.0f), 0, 7);
        if (fb < 1.0f) {
            const int t1 = std::clamp(static_cast<int>(fb * 8.0f), 0, 7);
            std::uint8_t mask = 0u;
            for (int t = t0; t <= t1; ++t) mask |= static_cast<std::uint8_t>(1u << t);
            return mask;
        }
        // Wraps across integer boundary: [t0..7] U [0..t1_wrap]
        const int t1_wrap = std::clamp(static_cast<int>((fb - 1.0f) * 8.0f), 0, 7);
        std::uint8_t mask = 0u;
        for (int t = t0; t <= 7; ++t) mask |= static_cast<std::uint8_t>(1u << t);
        for (int t = 0; t <= t1_wrap; ++t) mask |= static_cast<std::uint8_t>(1u << t);
        return mask;
    };

    const std::uint8_t mx = axis_mask(su0, su1, clamp_s);
    const std::uint8_t my = axis_mask(sv0, sv1, clamp_t);
    std::uint8_t min_a = 255u;
    for (std::uint32_t ty = 0u; ty < 8u; ++ty) {
        if ((my & (1u << ty)) == 0u) continue;
        const std::uint32_t base = ty * 8u;
        for (std::uint32_t tx = 0u; tx < 8u; ++tx) {
            if ((mx & (1u << tx)) == 0u) continue;
            const std::uint8_t cell = grid[base + tx];
            if (cell < min_a) {
                min_a = cell;
                if (min_a == 0u) return 0u;
            }
        }
    }
    return min_a;
}

// Conservative check for dropping `discard` (alpha_test) on a draw whose
// fragment alpha is proven >= min_alpha / 255. Leaves a 3/255 safety margin
// against perspective interpolation and FP16 (mediump) rounding.
inline bool alpha_test_always_passes_for_min(
    bool enabled, std::uint32_t function, std::uint32_t reference, std::uint32_t mask, std::uint32_t min_alpha) noexcept {
    if (!enabled) return true;
    if (mask != 255u || reference > 255u) return false;
    switch (function) {
    case 0u: // ALWAYS
        return true;
    case 3u: // NOTEQUAL
        return reference == 0u && min_alpha >= 4u;
    case 6u: // GREATER
        return reference <= 250u && min_alpha >= reference + 3u;
    case 7u: // GEQUAL
        return reference <= 250u && min_alpha >= reference + 2u;
    default:
        return false;
    }
}

// ge.vert uses global ambient alpha times the selected ambient material alpha
// when lit, and the converted vertex alpha otherwise. The caller supplies a
// proof for every converted vertex used by the draw.
inline bool opaque_vertex_alpha(bool lit, bool vertices_opaque, bool has_vertex_color, std::uint32_t material_update,
    std::uint32_t ambient_alpha, std::uint32_t material_color) {
    if (!lit) return vertices_opaque;
    if (ambient_alpha != 255u) return false;
    return has_vertex_color && (material_update & 1u) != 0u ? vertices_opaque : (material_color >> 24u) == 255u;
}

// Alpha follows ge.frag: modulate/blend multiply both alphas, decal keeps the
// vertex alpha, and replace/add currently take the sampled alpha. Unknown
// enabled texture functions are deliberately not optimized.
inline bool opaque_fragment_alpha(
    bool texture_enabled, std::uint32_t function, bool vertex_opaque, bool texture_opaque) {
    if (!texture_enabled) return vertex_opaque;
    switch (function) {
    case 0u:
    case 2u:
        return vertex_opaque && texture_opaque;
    case 1u:
        return vertex_opaque;
    case 3u:
    case 4u:
        return texture_opaque;
    default:
        return false;
    }
}

// Opaque inputs alone do not prove an exact fragment alpha: perspective
// interpolation can round a constant vertex alpha below one. Keep its blend
// and comparison path. Through draws avoid that division; replace/add take
// alpha directly from the sampled opaque image instead of the varying color.
inline bool opaque_alpha_is_exact(bool through, bool texture_enabled, std::uint32_t function) {
    return through || (texture_enabled && (function == 3u || function == 4u));
}

// Whether ge.frag's existing predicate passes at alpha exactly one. Preserve
// enabled tests with invalid state or a partial mask, including ALWAYS.
inline bool opaque_alpha_test_passes(
    bool enabled, std::uint32_t function, std::uint32_t reference, std::uint32_t mask) {
    if (!enabled) return true;
    if (function > 7u || reference > 255u || mask != 255u) return false;
    const float normalized_reference = static_cast<float>(reference) / 255.0f;
    const float distance = 1.0f - normalized_reference;
    switch (function) {
    case 0u:
        return true;
    case 1u:
        return false;
    case 2u:
        return distance < 0.002f;
    case 3u:
        return distance >= 0.002f;
    case 4u:
        return 1.0f < normalized_reference;
    case 5u:
        return 1.0f <= normalized_reference;
    case 6u:
        return 1.0f > normalized_reference;
    default: // Validated above: function 7, GEQUAL.
        return 1.0f >= normalized_reference;
    }
}

// With proven source alpha one, this RGB blend is source * 1 + destination * 0.
// Vulkan already uses ONE/ZERO/ADD for alpha. Other factors/equations stay intact.
inline bool redundant_opaque_blend(
    bool enabled, std::uint32_t source, std::uint32_t destination, std::uint32_t equation) {
    return enabled && source == 2u && destination == 3u && equation == 0u;
}

} // namespace mhp3rd::gpu
