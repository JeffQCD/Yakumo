#version 450

layout(location = 0) in highp vec2 frag_texcoord;
layout(location = 1) in mediump vec4 frag_color;
layout(location = 2) in mediump vec3 frag_specular;
layout(location = 3) in mediump float frag_fog;
layout(location = 4) flat in highp vec4 frag_uv_rect;
layout(location = 0) out mediump vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D guest_texture;

// False for pipelines of draws without an alpha test (texture_params.w 0):
// the discard below is then compiled out, so tiled GPUs keep their early
// depth test and hidden surface removal for them.
#ifndef GE_NO_ALPHA_TEST
#ifdef GE_NO_SPECIALIZATION
const bool kAlphaTest = true;
#else
layout(constant_id = 0) const bool kAlphaTest = true;
#endif
#endif

#ifdef GE_NO_SPECIALIZATION
const int kTexMode = -1;
const bool kFogEnabled = true;
const bool kHasSpecular = true;
const bool kClampUvRect = true;
const int kAlphaFunc = -1;
const int kAlphaRef = -1;
#else
// Specialization constants for V3D/TBDR shader slimming (-1 / true = dynamic fallback).
// kTexMode: -1 dynamic, 0 none, 1 modulate, 2 decal, 3 blend, 4 replace, 5 sharp-bilinear dynamic.
layout(constant_id = 1) const int kTexMode = -1;
layout(constant_id = 2) const bool kFogEnabled = true;
layout(constant_id = 3) const bool kHasSpecular = true;
layout(constant_id = 4) const bool kClampUvRect = true;
layout(constant_id = 5) const int kAlphaFunc = -1;
layout(constant_id = 6) const int kAlphaRef = -1;
#endif

layout(push_constant) uniform Push {
    mat4 transform;
    vec4 viewport;       // through: (w, h, 1, 0); 3D: (fog_r, fog_g, -fog_b, flags)
    vec4 texture_params; // x: texture enabled, y: texture function, z: alpha ref, w: alpha func
    vec4 uv_transform;
    vec4 view_z;
} push;

highp vec2 sharp_bilinear(highp vec2 uv) {
    highp vec2 size = vec2(textureSize(guest_texture, 0));
    highp vec2 texel = uv * size - 0.5;
    highp vec2 base = floor(texel);
    highp vec2 pixels_per_texel = max(1.0 / max(fwidth(texel), vec2(1e-6)), vec2(1.0));
    highp vec2 f = clamp((texel - base - 0.5) * pixels_per_texel + 0.5, 0.0, 1.0);
    return (base + f + 0.5) / size;
}

void main() {
    mediump vec4 color = frag_color;
    if (kTexMode == 0) {
        // Untextured draw: no sampler fetch.
    } else if (kTexMode >= 1 && kTexMode <= 4) {
        highp vec2 uv = kClampUvRect ? clamp(frag_texcoord, frag_uv_rect.xy, frag_uv_rect.zw) : frag_texcoord;
        mediump vec4 texel = texture(guest_texture, uv);
        if (kTexMode == 1) {          // modulate
            color *= texel;
        } else if (kTexMode == 2) {   // decal
            color = vec4(mix(color.rgb, texel.rgb, texel.a), color.a);
        } else if (kTexMode == 3) {   // blend
            color = vec4(mix(color.rgb, texel.rgb, texel.rgb), color.a * texel.a);
        } else {                      // replace
            color = texel;
        }
    } else if (push.texture_params.x > 0.5) {
        highp vec2 uv = (kTexMode == 5 || push.texture_params.x > 1.5) ? sharp_bilinear(frag_texcoord) : frag_texcoord;
        if (kClampUvRect) uv = clamp(uv, frag_uv_rect.xy, frag_uv_rect.zw);
        mediump vec4 texel = texture(guest_texture, uv);
        int function = int(push.texture_params.y + 0.5);
        if (function == 0) {          // modulate
            color *= texel;
        } else if (function == 1) {   // decal
            color = vec4(mix(color.rgb, texel.rgb, texel.a), color.a);
        } else if (function == 2) {   // blend
            color = vec4(mix(color.rgb, texel.rgb, texel.rgb), color.a * texel.a);
        } else {                      // replace and everything else
            color = texel;
        }
    }

    // A separate specular term is added after texturing, then fog blends
    // towards its colour; neither touches alpha.
    if (kHasSpecular) color.rgb = min(color.rgb + frag_specular, vec3(1.0));
    if (kFogEnabled) {
        if (kTexMode >= 0 || (int(push.viewport.w + 0.5) & 1) != 0) {
            mediump vec3 fog_rgb = vec3(push.viewport.x, push.viewport.y, -push.viewport.z);
            color.rgb = mix(fog_rgb, color.rgb, clamp(frag_fog, 0.0, 1.0));
        }
    }

    // The alpha-free plain variant has neither specialization constants nor
    // a discard instruction. Select it only when the pipeline needs no test.
#ifndef GE_NO_ALPHA_TEST
    if (!kAlphaTest) {
        out_color = color;
        return;
    }
    mediump float reference = (kAlphaRef >= 0 ? float(kAlphaRef) : push.texture_params.z) * (1.0 / 255.0);
    mediump float alpha = color.a;
    bool passed = true;
    if (kAlphaFunc >= 0) {
        if (kAlphaFunc == 1) passed = false;
        else if (kAlphaFunc == 2) passed = abs(alpha - reference) < 0.002;
        else if (kAlphaFunc == 3) passed = abs(alpha - reference) >= 0.002;
        else if (kAlphaFunc == 4) passed = alpha < reference;
        else if (kAlphaFunc == 5) passed = alpha <= reference;
        else if (kAlphaFunc == 6) passed = alpha > reference;
        else if (kAlphaFunc == 7) passed = alpha >= reference;
    } else {
        int alpha_function = int(push.texture_params.w + 0.5);
        if (alpha_function == 1) passed = false;                     // never
        else if (alpha_function == 2) passed = abs(alpha - reference) < 0.002;
        else if (alpha_function == 3) passed = abs(alpha - reference) >= 0.002;
        else if (alpha_function == 4) passed = alpha < reference;
        else if (alpha_function == 5) passed = alpha <= reference;
        else if (alpha_function == 6) passed = alpha > reference;
        else if (alpha_function == 7) passed = alpha >= reference;
    }
    if (!passed) discard;
#endif

    out_color = color;
}
