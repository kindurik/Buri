//! World-Space 3D Voxel Light Propagation Volume (LPV-GI) + Half-Resolution Screen-Space
//! Reflections (SSR) + Directional SSGI for hosts without DXR Tier 1.1 inline ray tracing
//! (e.g., NVIDIA GTX 16-series).
//!
//! Zero shader-cache invalidation (`Cache: NONE`), ~0.38 MB VRAM for the 3D world clipmap:
//! 1. [`capture_prev_frame`]: called right before FSR upscaling while pre-upscaled HDR scene color
//!    and depth are already in `NON_PIXEL_SHADER_RESOURCE`. Downsamples 2x2 into a persistent
//!    half-res `RGBA16F` texture (`rgb` = pre-filtered HDR color, `a` = closest reversed-Z depth).
//! 2. [`apply`]: called right after `34fb51b8a0312e82` (Temporal GI & Specular accumulation):
//!    - **Voxel LPV-GI (32x32x16 @ 1.5 m = 48x48x24 m toroidal world clipmap, 384 KB VRAM):**
//!      1. `VOXEL_SHIFT_HLSL`: toroidal slice clear when camera crosses 1.5 m cells + gentle decay.
//!      2. `VOXEL_INJECT_HLSL`: sparse jittered world-space injection of exposure-invariant
//!         outdoor daylight/street emitters (`!isInterior`) and direct-only indoor lamps/emissives
//!         (`isInterior`, subtracting current diffuse GI so feedback runaway is impossible).
//!      3. `VOXEL_PROPAGATE_HLSL` (3 ping-pong hops = ~4.5-5.5 m reach): wall-aware 6-neighbor 3D
//!         diffusion so real outdoor daylight spills naturally through storefront glass/doorways
//!         and indoor lamps illuminate rooms even behind the camera while windowless rooms stay dark.
//!    - **Hybrid Resolve (`SSR_SSGI_HLSL`, half-res with bilateral 2x2 writeback):**
//!      - **Phase A (Indoor GI):** 6-ray near-field SSGI + hardware-trilinear 3D Voxel LPV gather
//!        (eliminates pitch-black enterable storefronts from outside and replaces fake flat ambient).
//!      - **Phase A2 (Outdoor GI):** 4-tap near/mid-field sunlit bounce + horizon crevice grounding.
//!      - **Phase B (Reflections):** 10-step + 2-binary SSR with 3D Voxel off-screen fallback for
//!        glass storefronts and angled car windows reflecting behind the camera.
//!
//! Completely inert on inline-RT GPUs (`!crate::no_rt_reflect::on()`).

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use crate::host::{HostList, host};

/// `34fb51b8a0312e82`: Temporal GI & Specular accumulation compute pass.
pub(crate) fn is_temporal_gi(hash: &str) -> bool {
    hash == "34fb51b8a0312e82"
}

/// Table bindings of `34fb51b8a0312e82` (matches `34fb51b8a0312e82.compute.{cbvs,srvs,tsrvs,tuavs}`).
/// Each entry is `(root_table_slot, entry_index)` where table byte offset = `entry_index * 32`.
pub(crate) const GI_DEPTH_SRV: (usize, u32) = (0, 86);
pub(crate) const GI_MAT_SRV: (usize, u32) = (0, 58);
pub(crate) const GI_NORM_SRV: (usize, u32) = (1, 2);
pub(crate) const GI_ROUGH_SRV: (usize, u32) = (1, 6);
pub(crate) const GI_CAM_BUF: (u8, u32, u32) = (1, 0, 96);
pub(crate) const GI_EXP_BUF: (u8, u32, u32) = (0, 23, 16);
pub(crate) const GI_PREV_VP_CBV: (u8, u32) = (1, 27);

pub(crate) const GI_SPEC_ALWAYS_UAV: (usize, u32) = (1, 24);
pub(crate) const GI_SPEC2_PACKED_UAV: (usize, u32) = (1, 19);
pub(crate) const GI_SPEC2_UNPACKED_UAV: (usize, u32) = (1, 25);
pub(crate) const GI_SPECTRANS_PACKED_UAV: (usize, u32) = (1, 20);
pub(crate) const GI_SPECTRANS_UNPACKED_UAV: (usize, u32) = (1, 21);
pub(crate) const GI_DIFF_PACKED_UAV: (usize, u32) = (1, 23);
pub(crate) const GI_DIFF_UNPACKED_UAV: (usize, u32) = (1, 22);

/// Toroidal 3D Voxel LPV grid dimensions (`32 x 32 x 16` @ 1.5 m = `48 x 48 x 24` m).
const VOXEL_W: u32 = 32;
const VOXEL_H: u32 = 32;
const VOXEL_D: u32 = 16;

/// Whether the no-RT screen-space + 3D voxel GI pass should run.
#[inline]
pub(crate) fn on() -> bool {
    crate::no_rt_reflect::on()
}

/// Maps a color resource's DXGI format to a valid float SRV format (handling typeless formats).
pub(crate) fn color_srv_format(fmt: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match fmt.0 {
        2 => Some(DXGI_FORMAT_R32G32B32A32_FLOAT),
        9 | 10 => Some(DXGI_FORMAT_R16G16B16A16_FLOAT),
        26 => Some(DXGI_FORMAT_R11G11B10_FLOAT),
        27 | 28 => Some(DXGI_FORMAT_R8G8B8A8_UNORM),
        29 => Some(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB),
        90 | 91 => Some(DXGI_FORMAT_B8G8R8A8_UNORM),
        _ => None,
    }
}

/// Maps a depth/typeless resource's DXGI format to a valid float depth SRV format.
pub(crate) fn depth_srv_format(fmt: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match fmt.0 {
        39 | 40 | 41 => Some(DXGI_FORMAT_R32_FLOAT),
        19 | 20 | 21 => Some(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS),
        44 | 45 | 46 => Some(DXGI_FORMAT_R24_UNORM_X8_TYPELESS),
        53 | 55 | 56 => Some(DXGI_FORMAT_R16_UNORM),
        _ => None,
    }
}

/// Whether `fmt` is a packed 32-bit RGB9E5 UAV vs unpacked float3/float4 UAV.
pub(crate) fn is_packed_uav_format(fmt: DXGI_FORMAT) -> Option<bool> {
    match fmt.0 {
        39 | 41 | 42 | 67 => Some(true),
        1 | 2 | 9 | 10 | 26 => Some(false),
        _ => None,
    }
}

/// Whether `fmt` is `DXGI_FORMAT_R32_UINT` (42), requiring `RWTexture2D<uint>` in SM 5.0.
pub(crate) fn is_uint32_uav_format(fmt: DXGI_FORMAT) -> bool {
    fmt.0 == DXGI_FORMAT_R32_UINT.0
}

const DOWNSAMPLE_HLSL: &[u8] = br#"
cbuffer Params : register(b0) { uint4 dims; }; // srcW, srcH, dstW, dstH
Texture2D<float4> srcColor : register(t0);
Texture2D<float4> srcDepth : register(t1);
RWTexture2D<float4> dstScene : register(u0);

static const float3 DS_LUMA = float3(0.2126f, 0.7152f, 0.0722f);

float3 sanitize_hdr(float3 c) {
    c = (c == c) ? max(c, 0.0f) : 0.0f;
    float l = dot(c, DS_LUMA);
    if (l > 16.0f) {
        c *= (16.0f + log2(1.0f + l - 16.0f)) / l;
    }
    return min(c, 48.0f);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dims.z || id.y >= dims.w) return;
    uint2 maxP = dims.xy - 1u;
    uint scale = max(dims.x / max(dims.z, 1u), 1u);
    uint2 p0 = id.xy * scale;

    if (scale >= 4u) {
        static const uint2 kOff[8] = {
            uint2(0u, 0u), uint2(2u, 0u), uint2(0u, 2u), uint2(2u, 2u),
            uint2(1u, 1u), uint2(3u, 1u), uint2(1u, 3u), uint2(3u, 3u)
        };
        float dMax = 0.0f;
        float dTap[8];
        float3 cTap[8];
        [unroll]
        for (uint i = 0u; i < 8u; ++i) {
            uint2 p = min(p0 + kOff[i], maxP);
            dTap[i] = srcDepth.Load(int3(p, 0)).x;
            cTap[i] = sanitize_hdr(srcColor.Load(int3(p, 0)).rgb);
            dMax = max(dMax, dTap[i]);
        }
        float tol = max(dMax * 0.10f, 1e-4f);
        float3 sumC = 0.0f;
        float  sumW = 0.0f;
        [unroll]
        for (uint j = 0u; j < 8u; ++j) {
            float w = (abs(dTap[j] - dMax) <= tol) ? 1.0f : 0.30f;
            sumC += cTap[j] * w;
            sumW += w;
        }
        dstScene[id.xy] = float4(sumC / max(sumW, 1e-4f), dMax);
        return;
    }

    uint2 p1 = min(p0 + uint2(1u, 0u), maxP);
    uint2 p2 = min(p0 + uint2(0u, 1u), maxP);
    uint2 p3 = min(p0 + uint2(1u, 1u), maxP);

    float d0 = srcDepth.Load(int3(p0, 0)).x;
    float d1 = srcDepth.Load(int3(p1, 0)).x;
    float d2 = srcDepth.Load(int3(p2, 0)).x;
    float d3 = srcDepth.Load(int3(p3, 0)).x;

    // Reversed-Z: max depth is closest surface (conservative Hi-Z avoids sky halo bleed).
    float dMax = max(max(d0, d1), max(d2, d3));
    float tol = max(dMax * 0.08f, 1e-4f);

    float3 c0 = sanitize_hdr(srcColor.Load(int3(p0, 0)).rgb);
    float3 c1 = sanitize_hdr(srcColor.Load(int3(p1, 0)).rgb);
    float3 c2 = sanitize_hdr(srcColor.Load(int3(p2, 0)).rgb);
    float3 c3 = sanitize_hdr(srcColor.Load(int3(p3, 0)).rgb);

    float w0 = (abs(d0 - dMax) <= tol) ? 1.0f : 0.15f;
    float w1 = (abs(d1 - dMax) <= tol) ? 1.0f : 0.15f;
    float w2 = (abs(d2 - dMax) <= tol) ? 1.0f : 0.15f;
    float w3 = (abs(d3 - dMax) <= tol) ? 1.0f : 0.15f;

    float3 avgC = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3) / (w0 + w1 + w2 + w3);
    dstScene[id.xy] = float4(avgC, dMax);
}
"#;

/// Pass 1 (Voxel LPV): clears newly entered toroidal border slices when the camera crosses
/// 1.5 m world cells (or full-clears on init/teleport) and applies gentle temporal decay.
const VOXEL_SHIFT_HLSL: &[u8] = br#"
cbuffer Params : register(b0) {
    uint4 dims;   // fullW, fullH, prevW, prevH
    uint4 cfg;    // camBias, flags, frameIdx, expBias
};
cbuffer CbPrevVP : register(b1) {
    float4 prevVp[30];
};
RWTexture3D<float4> voxelSurf  : register(u0);
RWTexture2D<int4>   camCellTex : register(u1);

static const float INV_CELL = 1.0f / 1.5f;

int wrap_rel(int coord, int center, int halfSz, int mask) {
    return ((coord - center + halfSz) & mask) - halfSz;
}

bool in_cleared_slice(int coord, int prevC, int curC, int halfSz, int mask) {
    int delta = curC - prevC;
    if (delta == 0) return false;
    int rel = wrap_rel(coord, curC, halfSz, mask);
    if (delta > 0) {
        return rel >= (halfSz - delta);
    } else {
        return rel < (-halfSz - delta);
    }
}

[numthreads(8, 8, 4)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= 32u || id.y >= 32u || id.z >= 16u) return;

    float3 camPos = -prevVp[12].xyz;
    if (any(isnan(camPos)) || any(isinf(camPos))) camPos = 0.0f;
    int3 curCell = int3(floor(camPos * INV_CELL));

    int4 prevStored = camCellTex[uint2(0u, 0u)];
    bool firstFrame = (cfg.z == 0u) || (prevStored.w == 0);
    int3 prevCell = prevStored.xyz;
    int3 delta = abs(curCell - prevCell);
    bool fullClear = firstFrame || (delta.x >= 16) || (delta.y >= 16) || (delta.z >= 8);

    bool clearThis = fullClear
        || in_cleared_slice((int)id.x, prevCell.x, curCell.x, 16, 31)
        || in_cleared_slice((int)id.y, prevCell.y, curCell.y, 16, 31)
        || in_cleared_slice((int)id.z, prevCell.z, curCell.z, 8, 15);

    if (clearThis) {
        voxelSurf[id] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        float4 cur = voxelSurf[id];
        if (any(isnan(cur)) || any(isinf(cur))) {
            cur = 0.0f;
        }
        // Gentle temporal decay keeps time-of-day, headlights, and moving cars live.
        voxelSurf[id] = float4(max(cur.rgb, 0.0f) * 0.990f, cur.a * 0.985f);
    }
}
"#;

/// Pass 2 (Voxel LPV): sparse jittered 64x40 world-space radiance injection.
/// Stores exposure-invariant world radiance (`prevScene * invPreExp`) so crossing doorways
/// between bright sun and dim interiors scales instantaneously with zero exposure lag.
/// Indoors, subtracts current diffuse GI (`max(hit - curDiff * 0.72, 0)`) so only REAL
/// direct lighting & emissives (lamps, sunlit floor patches, neon, TVs) enter the volume —
/// guaranteeing zero feedback runaway and genuine dark windowless rooms.
const VOXEL_INJECT_HLSL: &[u8] = br#"
cbuffer Params : register(b0) {
    uint4 dims;   // fullW, fullH, prevW, prevH
    uint4 cfg;    // camBias, flags, frameIdx, expBias
};
cbuffer CbPrevVP : register(b1) {
    float4 prevVp[30];
};
ByteAddressBuffer camBuf : register(t5);
ByteAddressBuffer expBuf : register(t7);

Texture2D<float4> depthTex     : register(t0);
Texture2D<float4> gbufNormTex  : register(t1);
Texture2D<float4> gbufMatTex   : register(t3);
Texture2D<float4> prevSceneTex : register(t4);

RWTexture3D<float4> voxelSurf  : register(u0);
RWTexture2D<float4> outDiff    : register(u1);
RWTexture2D<uint>   outDiffU32 : register(u2);
RWTexture2D<int4>   camCellTex : register(u3);

SamplerState linClamp   : register(s0);
SamplerState pointClamp : register(s1);

static const float3 LUMA_W = float3(0.2126f, 0.7152f, 0.0722f);
static const float INV_CELL = 1.0f / 1.5f;

float3 decode_oct24(float3 nr) {
    uint3 n8 = uint3(255.0f * nr);
    uint n24 = n8.x | (n8.y << 8u) | (n8.z << 16u);
    float2 e = 0.000488400517f * float2(n24 & 4095u, (n24 >> 12u) & 4095u) - 1.0f;
    float nz = 1.0f - abs(e.x) - abs(e.y);
    float t  = saturate(-nz);
    float2 xy = e + float2((e.x >= 0.0f) ? -t : t, (e.y >= 0.0f) ? -t : t);
    return normalize(float3(xy, nz));
}

float3 unpack_rgb9e5(uint w) {
    int e = (int)(w >> 27u) - 24;
    float sc = exp2((float)e);
    return float3((float)(w & 511u), (float)((w >> 9u) & 511u), (float)((w >> 18u) & 511u)) * sc;
}

float3 soft_clamp_world(float3 c, float knee) {
    c = (c == c) ? max(c, 0.0f) : 0.0f;
    float l = dot(c, LUMA_W);
    if (l > knee) {
        c *= (knee + log2(1.0f + l - knee) * 4.0f) / l;
    }
    return min(c, 160.0f);
}

uint hash_u(uint x) {
    x = (x ^ 61u) ^ (x >> 16u);
    x *= 9u;
    x = x ^ (x >> 4u);
    x *= 0x27d4eb2du;
    x = x ^ (x >> 15u);
    return x;
}

bool project_prev(float3 posRel, out float2 uvOut, out float rawDepthOut) {
    float4 clip = posRel.x * prevVp[26] + posRel.y * prevVp[27] + posRel.z * prevVp[28] + prevVp[29];
    if (clip.w <= 1e-4f) {
        uvOut = 0.0f;
        rawDepthOut = 0.0f;
        return false;
    }
    float invW = 1.0f / clip.w;
    float2 ndc = clip.xy * invW;
    uvOut = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
    rawDepthOut = clip.z * invW;
    return (uvOut.x > 0.01f && uvOut.x < 0.99f && uvOut.y > 0.01f && uvOut.y < 0.99f);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= 64u || id.y >= 40u) return;

    float3 camPos = -prevVp[12].xyz;
    bool camOk = !(any(isnan(camPos)) || any(isinf(camPos)));
    if (!camOk) camPos = 0.0f;
    int3 camCell = int3(floor(camPos * INV_CELL));
    // Update stored camera cell AFTER all 64 shift threadgroups have finished reading it.
    if (id.x == 0u && id.y == 0u) {
        camCellTex[uint2(0u, 0u)] = int4(camCell, 1);
    }
    if (!camOk) return;

    uint seed = hash_u((id.x * 1973u) ^ (id.y * 9277u) ^ (cfg.z * 26699u));
    float2 jit = float2((float)(seed & 255u), (float)((seed >> 8u) & 255u)) * (1.0f / 256.0f);
    float2 uv = (float2(id.xy) + jit) / float2(64.0f, 40.0f);
    uint2 pix = min(uint2(uv * float2(dims.xy)), dims.xy - 1u);

    float depth = depthTex.Load(int3(pix, 0)).x;
    if (depth <= 1e-6f) return;

    uint cb = cfg.x;
    float4 cam8  = asfloat(camBuf.Load4(cb + 8u));
    float4 cam24 = asfloat(camBuf.Load4(cb + 24u));
    float3 cam40 = asfloat(camBuf.Load3(cb + 40u));

    float linearZ = cam8.x / max((cam8.y + 1.0f) - depth, 1e-6f);
    if (linearZ < 0.35f || linearZ > 22.0f) return;

    float2 pixUv = (float2(pix) + 0.5f) / float2(dims.xy);
    float2 ndc = float2(pixUv.x * 2.0f - 1.0f, 1.0f - pixUv.y * 2.0f);
    float3 rayDir = float3(
        cam8.z * ndc.x + cam8.w * ndc.y + cam24.x,
        cam24.y * ndc.x + cam24.z * ndc.y + cam24.w,
        cam40.x * ndc.x + cam40.y * ndc.y + cam40.z);
    float3 posRel = rayDir * linearZ;

    float2 sUV;
    float rayRawD;
    if (!project_prev(posRel, sUV, rayRawD)) return;

    float sceneRawD = prevSceneTex.SampleLevel(pointClamp, sUV, 0.0f).a;
    if (sceneRawD <= 1e-6f) return;
    float rayZ   = cam8.x / max((cam8.y + 1.0f) - rayRawD, 1e-6f);
    float sceneZ = cam8.x / max((cam8.y + 1.0f) - sceneRawD, 1e-6f);
    if (abs(rayZ - sceneZ) > max(0.35f, linearZ * 0.12f)) return;

    float3 N = decode_oct24(gbufNormTex.Load(int3(pix, 0)).xyz);
    uint matFlags = asuint(gbufMatTex.Load(int3(pix, 0)).y);
    bool isInterior = ((matFlags & 8u) != 0u);

    // Offset slightly into the air side of the surface so exterior facade radiance stays
    // on the outside of thin walls and indoor direct emitters sit in the room air.
    float3 worldPos = posRel + camPos + N * (isInterior ? 0.30f : 0.45f);
    int3 cell = int3(floor(worldPos * INV_CELL));
    int3 rel = cell - camCell;
    if (abs(rel.x) > 14 || abs(rel.y) > 14 || abs(rel.z) > 6) return;

    float2 expRaw = asfloat(expBuf.Load2(cfg.w));
    float preExp = (expRaw.y == expRaw.y && expRaw.y > 1e-5f && expRaw.y < 1e5f) ? expRaw.y : 1.0f;
    float invPreExp = (expRaw.x == expRaw.x && expRaw.x > 1e-5f && expRaw.x < 1e5f) ? expRaw.x : (1.0f / preExp);
    if (abs(invPreExp * preExp - 1.0f) > 0.25f) invPreExp = 1.0f / preExp;

    float3 hitPre = max(prevSceneTex.SampleLevel(linClamp, sUV, 0.0f).rgb, 0.0f);
    if (any(isnan(hitPre)) || any(isinf(hitPre))) return;

    float3 injectPre = hitPre;
    if (isInterior && ((cfg.y & 32u) != 0u)) {
        bool packDiff = (cfg.y & 4u) != 0u;
        bool diffIsUint = (cfg.y & 128u) != 0u;
        float3 curDiff = diffIsUint
            ? unpack_rgb9e5(outDiffU32[pix])
            : (packDiff ? unpack_rgb9e5(asuint(outDiff[pix].x)) : outDiff[pix].xyz);
        curDiff = (curDiff == curDiff) ? max(curDiff, 0.0f) : 0.0f;
        // Inject only real direct lighting & emissives indoors (strictly feedback-free).
        injectPre = max(hitPre - curDiff * 0.72f, 0.0f);
    }

    float3 worldRad = soft_clamp_world(injectPre * invPreExp, 64.0f);
    float  occTag   = isInterior ? -1.0f : 1.0f;

    uint3 coord = uint3(cell & int3(31, 31, 15));
    float4 oldV = voxelSurf[coord];
    if (any(isnan(oldV)) || any(isinf(oldV))) oldV = 0.0f;

    float oldWeight = abs(oldV.a);
    float3 nextRgb;
    if (oldWeight < 0.05f) {
        nextRgb = worldRad;
    } else {
        // Keep bright localized emitters (lamps, neon, sunlit floor pools) alive inside a 1.5 m cell
        // instead of letting adjacent dark wall samples wash them out immediately.
        float3 kept = max(worldRad, oldV.rgb * 0.85f);
        nextRgb = lerp(oldV.rgb, kept, 0.24f);
    }
    float nextOcc = (oldWeight < 0.05f) ? occTag : lerp(oldV.a, occTag, 0.22f);
    voxelSurf[coord] = float4(nextRgb, nextOcc);
}
"#;

/// Pass 3 (Voxel LPV): 4-hop wall-aware 3D Light Propagation Volume diffusion (~6 m reach).
/// Uses max-dominant aperture propagation blended with neighbor average so 1-sided doorways,
/// storefront windows, and single ceiling lamps propagate naturally 4-6 m instead of
/// diluting by (1/6)^4, while solid interior walls (0.28 transmittance) still keep windowless
/// back rooms genuinely dark.
const VOXEL_PROPAGATE_HLSL: &[u8] = br#"
cbuffer Params : register(b0) {
    uint4 dims;   // passIdx, unused, unused, unused
    uint4 cfg;    // unused
};
cbuffer CbPrevVP : register(b1) {
    float4 prevVp[30];
};
Texture3D<float4>   srcProp   : register(t0);
Texture3D<float4>   voxelSurf : register(t1);
RWTexture3D<float4> dstProp   : register(u0);

static const float INV_CELL = 1.0f / 1.5f;

int wrap_rel(int coord, int center, int halfSz, int mask) {
    return ((coord - center + halfSz) & mask) - halfSz;
}

float3 gather_nb(int3 id, int3 rel, int3 dir, float selfOcc, out float wOut) {
    int3 nbRel = rel + dir;
    if (abs(nbRel.x) > 15 || abs(nbRel.y) > 15 || abs(nbRel.z) > 7) {
        wOut = 0.0f;
        return 0.0f;
    }
    uint3 nc = uint3((id + dir) & int3(31, 31, 15));
    float4 nb = srcProp.Load(int4(nc, 0));
    float  nbOcc = voxelSurf.Load(int4(nc, 0)).a;
    // Transmittance: air/doorways transmit freely; storefront glass passes ~68%;
    // interior-to-interior solid walls strongly attenuate cross-room leakage (0.28).
    float trans = 0.84f;
    if (selfOcc < -0.25f && nbOcc < -0.25f) {
        trans = 0.28f;
    } else if (selfOcc < -0.25f && nbOcc > 0.25f) {
        trans = 0.68f;
    } else if (selfOcc > 0.25f) {
        trans = 0.78f;
    }
    float3 c = max(nb.rgb, 0.0f) * trans;
    wOut = (dot(c, float3(0.2126f, 0.7152f, 0.0722f)) > 1e-4f) ? trans : 0.0f;
    return c;
}

[numthreads(8, 8, 4)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= 32u || id.y >= 32u || id.z >= 16u) return;

    float3 camPos = -prevVp[12].xyz;
    if (any(isnan(camPos)) || any(isinf(camPos))) camPos = 0.0f;
    int3 camCell = int3(floor(camPos * INV_CELL));

    int3 rel = int3(
        wrap_rel((int)id.x, camCell.x, 16, 31),
        wrap_rel((int)id.y, camCell.y, 16, 31),
        wrap_rel((int)id.z, camCell.z, 8, 15));

    float4 surf = voxelSurf.Load(int4(id, 0));
    float4 self = srcProp.Load(int4(id, 0));
    float  selfOcc = surf.a;

    float w0, w1, w2, w3, w4, w5;
    float3 c0 = gather_nb(int3(id), rel, int3( 1,  0,  0), selfOcc, w0);
    float3 c1 = gather_nb(int3(id), rel, int3(-1,  0,  0), selfOcc, w1);
    float3 c2 = gather_nb(int3(id), rel, int3( 0,  1,  0), selfOcc, w2);
    float3 c3 = gather_nb(int3(id), rel, int3( 0, -1,  0), selfOcc, w3);
    float3 c4 = gather_nb(int3(id), rel, int3( 0,  0,  1), selfOcc, w4);
    float3 c5 = gather_nb(int3(id), rel, int3( 0,  0, -1), selfOcc, w5);

    float  wSum  = w0 + w1 + w2 + w3 + w4 + w5;
    float3 sumNb = c0 + c1 + c2 + c3 + c4 + c5;
    float3 maxNb = max(max(max(c0, c1), max(c2, c3)), max(c4, c5));
    // Active-neighbor average blended with brightest directional aperture face:
    // preserves physical ~0.62x per 1.5 m hop falloff for single doorways/lamps without 1/6 dilution.
    float3 avgNb = (wSum > 1e-4f) ? (sumNb / max(wSum, 1.0f)) : 0.0f;
    float3 prop  = lerp(avgNb, maxNb, 0.72f) * 0.76f;

    float3 selfRad = max(self.rgb, 0.0f);
    float3 surfRad = max(surf.rgb, 0.0f);

    float3 outRad = max(prop, max(selfRad * 0.68f, surfRad * 0.90f));
    float outConf = saturate(max(abs(selfOcc), wSum * (1.0f / 6.0f)));
    dstProp[id] = float4(outRad, outConf);
}
"#;

const SSR_SSGI_HLSL: &[u8] = br#"
cbuffer Params : register(b0) {
    uint4 dims;   // fullW, fullH, prevW, prevH
    uint4 cfg;    // camBiasBytes, flags, frameIdx, expBiasBytes
};
cbuffer CbPrevVP : register(b1) {
    float4 prevVp[30];
};
ByteAddressBuffer camBuf : register(t5);
ByteAddressBuffer expBuf : register(t7);

Texture2D<float4> depthTex     : register(t0);
Texture2D<float4> gbufNormTex  : register(t1);
Texture2D<float4> gbufRoughTex : register(t2);
Texture2D<float4> gbufMatTex   : register(t3);
Texture2D<float4> prevSceneTex : register(t4);
Texture3D<float4> voxelPropTex : register(t6);

RWTexture2D<float4> outSpecAlways   : register(u0);
RWTexture2D<float4> outSpec2        : register(u1);
RWTexture2D<float4> outSpecTrans    : register(u2);
RWTexture2D<float4> outDiff         : register(u3);
RWTexture2D<uint>   outDiffU32      : register(u4);
RWTexture2D<uint>   outSpec2U32     : register(u5);
RWTexture2D<uint>   outSpecTransU32 : register(u6);

SamplerState linClamp   : register(s0);
SamplerState pointClamp : register(s1);
SamplerState linWrap    : register(s2);

static const float3 LUMA_W = float3(0.2126f, 0.7152f, 0.0722f);
static const float3 INV_GRID_METERS = float3(1.0f / 48.0f, 1.0f / 48.0f, 1.0f / 24.0f);

float3 decode_oct24(float3 nr) {
    uint3 n8 = uint3(255.0f * nr);
    uint n24 = n8.x | (n8.y << 8u) | (n8.z << 16u);
    float2 e = 0.000488400517f * float2(n24 & 4095u, (n24 >> 12u) & 4095u) - 1.0f;
    float nz = 1.0f - abs(e.x) - abs(e.y);
    float t  = saturate(-nz);
    float2 xy = e + float2((e.x >= 0.0f) ? -t : t, (e.y >= 0.0f) ? -t : t);
    return normalize(float3(xy, nz));
}

float decode_mat_rough(float normW) {
    return (float)(((uint)(255.0f * saturate(normW) + 0.5f)) & 127u) * 0.00787401572f;
}

uint pack_rgb9e5(float3 rgb) {
    float3 c = min(max(rgb, 0.0f), 65408.0f);
    float maxC = max(1.52587891e-05f, max(c.x, max(c.y, c.z)));
    uint e = (asuint(maxC) + 125845504u) & 2139095040u;
    float bias = asfloat(e);
    uint r = asuint(bias + c.x) & 511u;
    uint g = asuint(bias + c.y);
    uint b = asuint(bias + c.z);
    return ((e << 4u) + 268435456u) | (b << 18u) | (g << 9u) | r;
}

float3 unpack_rgb9e5(uint w) {
    int e = (int)(w >> 27u) - 24;
    float sc = exp2((float)e);
    return float3((float)(w & 511u), (float)((w >> 9u) & 511u), (float)((w >> 18u) & 511u)) * sc;
}

float3 read_uav_rgb(RWTexture2D<float4> tex, uint2 p, bool packed) {
    float4 v = tex[p];
    return packed ? unpack_rgb9e5(asuint(v.x)) : v.xyz;
}

void write_uav_rgb(RWTexture2D<float4> tex, uint2 p, float3 c, bool packed) {
    c = (c == c) ? max(c, 0.0f) : 0.0f;
    if (packed) {
        tex[p] = asfloat(pack_rgb9e5(c)).xxxx;
    } else {
        tex[p] = float4(c, 0.0f);
    }
}

float bayer4x4(uint2 p) {
    static const float b[16] = {
         0.0f/16.0f,  8.0f/16.0f,  2.0f/16.0f, 10.0f/16.0f,
        12.0f/16.0f,  4.0f/16.0f, 14.0f/16.0f,  6.0f/16.0f,
         3.0f/16.0f, 11.0f/16.0f,  1.0f/16.0f,  9.0f/16.0f,
        15.0f/16.0f,  7.0f/16.0f, 13.0f/16.0f,  5.0f/16.0f
    };
    return b[((p.y & 3u) << 2u) | (p.x & 3u)];
}

float hash_u(uint x) {
    x = (x ^ 61u) ^ (x >> 16u);
    x *= 9u;
    x = x ^ (x >> 4u);
    x *= 0x27d4eb2du;
    x = x ^ (x >> 15u);
    return (float)(x & 0x00ffffffu) * (1.0f / 16777216.0f);
}

float3 soft_clamp_hdr(float3 c, float knee) {
    c = (c == c) ? max(c, 0.0f) : 0.0f;
    float l = dot(c, LUMA_W);
    if (l > knee) {
        c *= (knee + log2(1.0f + l - knee)) / l;
    }
    return c;
}

// Hardware toroidal trilinear sample of the 3D World-Space Voxel LPV, converted back into
// current frame pre-exposed linear HDR space via `preExp`.
float3 sample_voxel_lpv(float3 sampleWorldPos, float3 camPos, float preExp, out float fadeOut) {
    float3 d = abs(sampleWorldPos - camPos) / float3(20.5f, 20.5f, 10.0f);
    float m = max(d.x, max(d.y, d.z));
    fadeOut = 1.0f - smoothstep(0.75f, 1.0f, m);
    if (fadeOut <= 0.001f) return 0.0f;
    float3 uvw = sampleWorldPos * INV_GRID_METERS;
    float3 wRad = max(voxelPropTex.SampleLevel(linWrap, uvw, 0.0f).rgb, 0.0f);
    return soft_clamp_hdr(wRad * preExp, 3.5f) * fadeOut;
}

bool project_prev(float3 posRel, out float2 uvOut, out float rawDepthOut) {
    float4 r0 = prevVp[26];
    float4 r1 = prevVp[27];
    float4 r2 = prevVp[28];
    float4 r3 = prevVp[29];
    float4 clip = posRel.x * r0 + posRel.y * r1 + posRel.z * r2 + r3;
    if (clip.w <= 1e-4f) {
        uvOut = 0.0f;
        rawDepthOut = 0.0f;
        return false;
    }
    float invW = 1.0f / clip.w;
    float2 ndc = clip.xy * invW;
    uvOut = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
    rawDepthOut = clip.z * invW;
    return (uvOut.x > 0.002f && uvOut.x < 0.998f && uvOut.y > 0.002f && uvOut.y < 0.998f);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint2 basePix = id.xy * 2u;
    if (basePix.x >= dims.x || basePix.y >= dims.y) return;

    // Rotate the primary 2x2 quad tap in 4-frame Bayer order so diagonal cracks and
    // thin edges never freeze into static 2x2 staircases under temporal upscaling.
    static const uint2 QUAD_OFF[4] = { uint2(0u, 0u), uint2(1u, 1u), uint2(1u, 0u), uint2(0u, 1u) };
    uint2 centerPix = min(basePix + QUAD_OFF[(cfg.z + ((id.x ^ id.y) & 1u) * 2u) & 3u], dims.xy - 1u);
    uint flags = cfg.y;
    bool skipSsr    = (flags & 64u) != 0u;
    bool hasDiff    = (flags & 32u) != 0u;
    bool skipInSsgi = (flags & 1024u) != 0u;

    uint matFlags = asuint(gbufMatTex.Load(int3(centerPix, 0)).y);
    bool isInterior = ((matFlags & 8u) != 0u);

    // Scan the 2x2 quad for the glossiest valid pixel so 1-2 px thin balcony railings,
    // car rooflines, and windshield edges are never skipped by a 2x2 grid phase miss.
    uint2  ssrPix    = centerPix;
    float4 ssrNormNR = gbufNormTex.Load(int3(centerPix, 0));
    float  ssrRough  = decode_mat_rough(ssrNormNR.w);
    float  ssrDepth  = depthTex.Load(int3(centerPix, 0)).x;
    bool   ssrHas    = (!skipSsr) && (ssrDepth > 1e-6f) && (ssrRough < 0.42f);
    if (!skipSsr) {
        [unroll]
        for (uint qy = 0u; qy < 2u; ++qy) {
            [unroll]
            for (uint qx = 0u; qx < 2u; ++qx) {
                uint2 qPix = basePix + uint2(qx, qy);
                if (qPix.x >= dims.x || qPix.y >= dims.y || (qPix.x == centerPix.x && qPix.y == centerPix.y)) continue;
                float qD = depthTex.Load(int3(qPix, 0)).x;
                if (qD <= 1e-6f) continue;
                float4 qNR = gbufNormTex.Load(int3(qPix, 0));
                float  qR  = decode_mat_rough(qNR.w);
                if (qR < 0.42f && (!ssrHas || qR < ssrRough)) {
                    ssrPix    = qPix;
                    ssrNormNR = qNR;
                    ssrRough  = qR;
                    ssrDepth  = qD;
                    ssrHas    = true;
                }
            }
        }
    }

    bool wantSsr     = ssrHas;
    bool wantInSsgi  = isInterior && hasDiff && !skipInSsgi;
    bool wantOutSsgi = (!isInterior) && (!skipSsr) && hasDiff;
    bool wantTrans   = (!skipSsr) && ((flags & 16u) != 0u);
    if (!wantSsr && !wantInSsgi && !wantOutSsgi && !wantTrans) return;

    float4 normNR  = gbufNormTex.Load(int3(centerPix, 0));

    float depth = depthTex.Load(int3(centerPix, 0)).x;
    if (depth <= 1e-6f && !wantSsr) return;

    uint cb = cfg.x;
    float4 cam8  = asfloat(camBuf.Load4(cb + 8u));
    float4 cam24 = asfloat(camBuf.Load4(cb + 24u));
    float3 cam40 = asfloat(camBuf.Load3(cb + 40u));

    float linearZ = (depth > 1e-6f) ? (cam8.x / max((cam8.y + 1.0f) - depth, 1e-6f)) : 1000.0f;
    bool centerValid = (depth > 1e-6f) && (linearZ <= 90.0f) && (linearZ >= 0.08f);
    if (!centerValid && !wantSsr) return;

    float2 invFull = 1.0f / float2((float)dims.x, (float)dims.y);
    float2 uv  = (float2(centerPix) + 0.5f) * invFull;
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float3 rayDirView = float3(
        cam8.z * ndc.x + cam8.w * ndc.y + cam24.x,
        cam24.y * ndc.x + cam24.z * ndc.y + cam24.w,
        cam40.x * ndc.x + cam40.y * ndc.y + cam40.z);
    float3 pos = rayDirView * linearZ;
    float3 N = decode_oct24(normNR.xyz);

    float3 camPos = -prevVp[12].xyz;
    bool camValid = !(any(isnan(camPos)) || any(isinf(camPos)));
    if (!camValid) camPos = 0.0f;
    float3 worldPos = pos + camPos;

    float2 expRaw = asfloat(expBuf.Load2(cfg.w));
    float preExp = (expRaw.y == expRaw.y && expRaw.y > 1e-5f && expRaw.y < 1e5f) ? expRaw.y : 1.0f;

    bool packSpec2   = (flags & 1u) != 0u;
    bool packTrans   = (flags & 2u) != 0u;
    bool packDiff    = (flags & 4u) != 0u;
    bool hasSpec2    = (flags & 8u) != 0u;
    bool hasTrans    = (flags & 16u) != 0u;
    bool diffIsUint  = (flags & 128u) != 0u;
    bool spec2IsUint = (flags & 256u) != 0u;
    bool transIsUint = (flags & 512u) != 0u;

    // ---- Phase A: Real World-Space 3D Voxel LPV + Near-Field SSGI (isInterior) ----
    // Replaces flat roomEma & fixes pitch-black enterable storefronts seen from outside:
    // - Hardware-trilinear 3D Voxel LPV provides true exposure-invariant daylight spill through
    //   windows/doorways and 3D bounce from behind-camera lamps/sunlit floors.
    // - 6-ray cosine-weighted SSGI adds crisp near-field contact bounce and color bleed.
    // - Windowless unlit rooms read ~0 in both -> genuinely dark, zero fake ambient floor.
    if (centerValid && wantInSsgi && linearZ < 45.0f) {
        float sg = (N.z >= 0.0f) ? 1.0f : -1.0f;
        float invD = 1.0f / (N.z + sg);
        float a = N.y * invD;
        float b = N.x * invD;
        float ab = a * N.x;
        float3 T = float3(b * sg * N.x - 1.0f, sg * ab, sg * N.x);
        float3 B = float3(ab, a * N.y - sg, N.y);

        uint frame = cfg.z;
        uint seed = (id.x * 1973u) ^ (id.y * 9277u) ^ ((frame & 31u) * 26699u);
        float ang0 = (bayer4x4(id.xy) + frac((float)(frame & 63u) * 0.61803399f)) * 6.2831853f;
        float3 posStart = pos + N * (0.04f + 0.008f * linearZ);

        // Directional 2-distance 3D Voxel LPV gather along surface normal N, plus a
        // doorway-sightline sample toward `camPos` and camera-position ambient `vCam`.
        // On No-RT, RAGE zeroes sky-ambient on interior pixels (`bit 0x08`) because retail
        // relies on RTGI. When the camera is outdoors (bright `vCam`), daylight exposure
        // crushes unlit shop doorways into a black void unless doorway bounce matches the
        // camera's exposure scale; in closed dark rooms `vCam`/`vDoor` are ~0 so they stay dark.
        float vFade0 = 0.0f, vFade1 = 0.0f, vFade2 = 0.0f, vFadeC = 0.0f;
        float3 vNear = camValid ? sample_voxel_lpv(worldPos + N * 1.10f, camPos, preExp, vFade0) : 0.0f;
        float3 vFar  = camValid ? sample_voxel_lpv(worldPos + N * 2.50f, camPos, preExp, vFade1) : 0.0f;
        float3 toCam = normalize(camPos - worldPos);
        float doorStep = min(linearZ * 0.55f, 4.00f);
        float3 vDoor = camValid ? sample_voxel_lpv(worldPos + toCam * doorStep, camPos, preExp, vFade2) : 0.0f;
        float3 vCam  = camValid ? sample_voxel_lpv(camPos, camPos, preExp, vFadeC) : 0.0f;
        float doorFalloff = 1.0f - smoothstep(6.0f, 26.0f, linearZ);
        float3 doorFill = max(vDoor, vCam * 0.65f) * (1.85f * doorFalloff);
        float3 voxelIrr = max(
            (vNear * 0.62f + vFar * 0.38f) * 2.20f,
            doorFill
        );
        float  voxelLuma = dot(voxelIrr, LUMA_W);

        float3 ssgiSum = 0.0f;
        [loop]
        for (uint ri = 0u; ri < 6u; ++ri) {
            float phi = ang0 + (float)ri * 1.04719755f + 0.35f * (hash_u(seed + ri * 3u) - 0.5f);
            uint elevSlot = (ri * 5u + (frame & 7u)) % 6u;
            float uElev = ((float)elevSlot + 0.25f + 0.50f * hash_u(seed + ri * 7u + 1u)) * (1.0f / 6.0f);
            float sinT = sqrt(saturate(uElev));
            float cosT = sqrt(max(1.0f - sinT * sinT, 0.04f));
            float sp, cp;
            sincos(phi, sp, cp);
            float3 rDir = normalize(T * (cp * sinT) + B * (sp * sinT) + N * cosT);

            float dist = 0.28f * (0.72f + 0.56f * hash_u(seed + ri * 13u + 5u));
            bool hitSurf = false;
            float3 rayRad = 0.0f;
            float2 lastUV = 0.0f;
            bool lastValid = false;

            [loop]
            for (uint st = 0u; st < 6u; ++st) {
                float3 sPos = posStart + rDir * dist;
                float2 sUV;
                float rayRawD;
                if (!project_prev(sPos, sUV, rayRawD)) {
                    // Off-screen / behind camera: sample true 3D World-Space Voxel LPV!
                    rayRad = voxelIrr * ((st == 0u) ? 0.95f : 0.82f);
                    hitSurf = true;
                    break;
                }
                lastUV = sUV;
                lastValid = true;
                float sceneRawD = prevSceneTex.SampleLevel(pointClamp, sUV, 0.0f).a;
                if (sceneRawD > 1e-6f) {
                    float rayZ   = cam8.x / max((cam8.y + 1.0f) - rayRawD, 1e-6f);
                    float sceneZ = cam8.x / max((cam8.y + 1.0f) - sceneRawD, 1e-6f);
                    float dz     = rayZ - sceneZ;
                    float thick  = 0.26f + 0.26f * dist;
                    if (dz > 0.03f && dz < thick) {
                        float3 hitRgb = prevSceneTex.SampleLevel(linClamp, sUV, 0.0f).rgb;
                        float2 edge = min(sUV, 1.0f - sUV);
                        float eFade = smoothstep(0.01f, 0.08f, min(edge.x, edge.y));
                        float dAtten = 1.0f / (1.0f + 0.025f * dist * dist);
                        float3 screenHit = soft_clamp_hdr(hitRgb, 4.5f) * (eFade * dAtten);
                        // If a ray clips a dark foreground storefront frame/wall while real 3D
                        // daylight/lamp radiance occupies this voxel, preserve directional LPV fill.
                        float hitL = dot(screenHit, LUMA_W);
                        rayRad = (hitL < voxelLuma * 0.55f) ? max(screenHit, voxelIrr * 0.62f) : screenHit;
                        hitSurf = true;
                        break;
                    }
                } else {
                    float3 skyRgb = prevSceneTex.SampleLevel(linClamp, sUV, 0.0f).rgb;
                    float2 edge = min(sUV, 1.0f - sUV);
                    float eFade = smoothstep(0.01f, 0.08f, min(edge.x, edge.y));
                    rayRad = soft_clamp_hdr(skyRgb, 5.0f) * (eFade * 1.05f);
                    hitSurf = true;
                    break;
                }
                dist *= 2.02f;
            }

            if (!hitSurf) {
                if (lastValid) {
                    float farD = prevSceneTex.SampleLevel(pointClamp, lastUV, 0.0f).a;
                    float farZ = (farD > 1e-6f) ? (cam8.x / max((cam8.y + 1.0f) - farD, 1e-6f)) : 1000.0f;
                    if (farZ > linearZ + 4.0f) {
                        float3 farRgb = prevSceneTex.SampleLevel(linClamp, lastUV, 0.0f).rgb;
                        float2 edge = min(lastUV, 1.0f - lastUV);
                        float eFade = smoothstep(0.01f, 0.08f, min(edge.x, edge.y));
                        rayRad = max(soft_clamp_hdr(farRgb, 4.5f) * (eFade * 0.88f), voxelIrr * 0.72f);
                    } else {
                        rayRad = voxelIrr * 0.80f;
                    }
                } else {
                    rayRad = voxelIrr * 0.85f;
                }
            }
            ssgiSum += rayRad;
        }

        float3 ssgiBounce = (ssgiSum * (1.0f / 6.0f)) * 0.96f;
        // Preserve full directional world-space voxel daylight/lamp fill when SSGI hits dark walls.
        ssgiBounce = max(ssgiBounce, voxelIrr * 0.95f);

        float bLuma = dot(ssgiBounce, LUMA_W);
        ssgiBounce = lerp(ssgiBounce, bLuma.xxx, 0.16f);
        if (bLuma > 1.85f) {
            ssgiBounce *= (1.85f + log2(1.0f + bLuma - 1.85f) * 0.45f) / bLuma;
        }
        // Near-zero dark-room floor: rooms with zero windows/lights stay genuinely dark.
        float3 targetDiff = max(ssgiBounce, float3(0.00004f, 0.00004f, 0.00004f));

        [unroll]
        for (uint qy = 0u; qy < 2u; ++qy) {
            [unroll]
            for (uint qx = 0u; qx < 2u; ++qx) {
                uint2 px = basePix + uint2(qx, qy);
                if (px.x >= dims.x || px.y >= dims.y) continue;
                uint pxMat = asuint(gbufMatTex.Load(int3(px, 0)).y);
                if ((pxMat & 8u) == 0u) continue;
                float pxD = depthTex.Load(int3(px, 0)).x;
                if (pxD <= 1e-6f) continue;
                float pxZ = cam8.x / max((cam8.y + 1.0f) - pxD, 1e-6f);
                if (abs(pxZ - linearZ) > linearZ * 0.07f + 0.16f) continue;
                float3 pxN = decode_oct24(gbufNormTex.Load(int3(px, 0)).xyz);
                if (dot(pxN, N) < 0.76f) continue;

                float3 curDiff = diffIsUint
                    ? unpack_rgb9e5(outDiffU32[px])
                    : read_uav_rgb(outDiff, px, packDiff);
                float curL = dot(max(curDiff, 0.0f), LUMA_W);
                float tgtL = dot(targetDiff, LUMA_W);
                float w = (tgtL > curL) ? 0.88f : 0.30f;
                float3 nextDiff = lerp(curDiff, targetDiff, w);
                if (diffIsUint) {
                    outDiffU32[px] = pack_rgb9e5(nextDiff);
                } else {
                    write_uav_rgb(outDiff, px, nextDiff, packDiff);
                }
            }
        }
    }

    // ---- Phase A2: Outdoor Sun-Bounce + Horizon Crevice Grounding (< 32 m) ----
    // Same 4 hemisphere taps compute BOTH:
    // 1. Warm sunlit-concrete/wall/neon indirect bounce into shaded facades, overhangs, and characters.
    // 2. Real near-field horizon occlusion for sculptural RTGI-like contact depth under cars,
    //    curbs, awnings, and doorways (without washing out or greying shadows).
    if (centerValid && wantOutSsgi && linearZ < 32.0f) {
        float3 centerDiff = diffIsUint
            ? unpack_rgb9e5(outDiffU32[centerPix])
            : read_uav_rgb(outDiff, centerPix, packDiff);
        float centerLuma = dot(max(centerDiff, 0.0f), LUMA_W);
        if (centerLuma <= 0.75f) {
            float sg = (N.z >= 0.0f) ? 1.0f : -1.0f;
            float invD = 1.0f / (N.z + sg);
            float a = N.y * invD;
            float b = N.x * invD;
            float ab = a * N.x;
            float3 T = float3(b * sg * N.x - 1.0f, sg * ab, sg * N.x);
            float3 B = float3(ab, a * N.y - sg, N.y);

            uint frame = cfg.z;
            uint seed = (id.x * 1973u) ^ (id.y * 9277u) ^ ((frame & 31u) * 26699u);
            float ang0 = (bayer4x4(id.xy) + frac((float)(frame & 63u) * 0.61803399f)) * 6.2831853f;
            float3 posStart = pos + N * (0.06f + 0.01f * linearZ);

            float3 bounceSum = 0.0f;
            float  occSum    = 0.0f;
            static const float kTapDist[4] = { 0.65f, 1.35f, 2.40f, 4.10f };
            [unroll]
            for (uint ti = 0u; ti < 4u; ++ti) {
                float phi = ang0 + (float)ti * 1.5707963f + 0.30f * (hash_u(seed + ti * 3u) - 0.5f);
                float sp, cp;
                sincos(phi, sp, cp);
                float3 rDir = normalize(T * (cp * 0.74f) + B * (sp * 0.74f) + N * 0.67f);
                float tapDist = kTapDist[ti] * (0.75f + 0.50f * hash_u(seed + ti * 7u + 1u));
                float2 sUV;
                float rayRawD;
                if (project_prev(posStart + rDir * tapDist, sUV, rayRawD)) {
                    float sceneRawD = prevSceneTex.SampleLevel(pointClamp, sUV, 0.0f).a;
                    if (sceneRawD > 1e-6f) {
                        float rayZ   = cam8.x / max((cam8.y + 1.0f) - rayRawD, 1e-6f);
                        float sceneZ = cam8.x / max((cam8.y + 1.0f) - sceneRawD, 1e-6f);
                        float dz     = rayZ - sceneZ;
                        float zDiff  = abs(sceneZ - linearZ);
                        float maxZDiff = 1.15f + 1.40f * tapDist;
                        if (dz > 0.04f && zDiff < (0.85f + 0.65f * tapDist)) {
                            occSum += 1.0f;
                        }
                        if (zDiff < maxZDiff) {
                            float3 tapRgb = prevSceneTex.SampleLevel(linClamp, sUV, 0.0f).rgb;
                            float2 edge = min(sUV, 1.0f - sUV);
                            float eFade = smoothstep(0.01f, 0.08f, min(edge.x, edge.y));
                            float proxW = 1.0f - saturate(zDiff / maxZDiff);
                            float dAtten = 1.0f / (1.0f + 0.12f * tapDist * tapDist);
                            bounceSum += soft_clamp_hdr(tapRgb, 4.0f) * (eFade * proxW * dAtten);
                        }
                    }
                }
            }

            float distFade = 1.0f - smoothstep(20.0f, 32.0f, linearZ);
            float occ = occSum * 0.25f;
            float creviceAo = lerp(1.0f, 0.84f, smoothstep(0.25f, 0.95f, occ) * distFade);
            float3 outBounce = (bounceSum * 0.25f) * 0.62f;
            float outLuma = dot(outBounce, LUMA_W);
            bool doCrevice = (creviceAo < 0.985f);
            bool doBounce  = (outLuma > 0.003f && outLuma > centerLuma * 0.72f);

            if ((doCrevice || doBounce) && distFade > 0.01f) {
                float blendW = 0.38f * distFade;
                [unroll]
                for (uint qy = 0u; qy < 2u; ++qy) {
                    [unroll]
                    for (uint qx = 0u; qx < 2u; ++qx) {
                        uint2 px = basePix + uint2(qx, qy);
                        if (px.x >= dims.x || px.y >= dims.y) continue;
                        uint pxMat = asuint(gbufMatTex.Load(int3(px, 0)).y);
                        if ((pxMat & 8u) != 0u) continue;
                        float pxD = depthTex.Load(int3(px, 0)).x;
                        if (pxD <= 1e-6f) continue;
                        float pxZ = cam8.x / max((cam8.y + 1.0f) - pxD, 1e-6f);
                        if (abs(pxZ - linearZ) > linearZ * 0.025f + 0.05f) continue;
                        float3 pxN = decode_oct24(gbufNormTex.Load(int3(px, 0)).xyz);
                        if (dot(pxN, N) < 0.92f) continue;

                        float3 curDiff = diffIsUint
                            ? unpack_rgb9e5(outDiffU32[px])
                            : read_uav_rgb(outDiff, px, packDiff);
                        float curLuma = dot(max(curDiff, 0.0f), LUMA_W);
                        float cap = max(curLuma * 1.65f, 0.22f);
                        float3 cappedBounce = (outLuma > cap) ? (outBounce * (cap / outLuma)) : outBounce;
                        float3 grounded = curDiff * creviceAo;
                        float3 targetDiff = max(grounded, cappedBounce);
                        float3 nextDiff = lerp(curDiff, targetDiff, blendW);
                        if (diffIsUint) {
                            outDiffU32[px] = pack_rgb9e5(nextDiff);
                        } else {
                            write_uav_rgb(outDiff, px, nextDiff, packDiff);
                        }
                    }
                }
            }
        }
    }

    // ---- Phase A3: Ground Unoccluded Sky-Miss Glare on All Transparent Glass/Materials ----
    // On No-RT, `CS_RayMiss` writes 100% unoccluded midday sky into `outSpecTrans` on cars,
    // swung-open shop doors, indoor glass tables, and transparent footwear/accessories (where
    // the opaque G-buffer behind the glass is often matte or marked interior `bit 0x08`).
    // Bound `outSpecTrans` by real local diffuse lighting + 3D world-space voxel surroundings
    // for BOTH outdoor and interior pixels so grazing-angle glass reflects its real environment
    // instead of glowing solid white/grey sky.
    if (centerValid && !skipSsr && hasTrans && linearZ < 65.0f) {
        float vEnvFade = 0.0f;
        float3 vEnv = camValid
            ? sample_voxel_lpv(worldPos + N * 0.50f, camPos, preExp, vEnvFade)
            : 0.0f;
        float vEnvLuma = dot(vEnv, LUMA_W);
        float distFadeTr = 1.0f - smoothstep(48.0f, 65.0f, linearZ);

        [unroll]
        for (uint qy = 0u; qy < 2u; ++qy) {
            [unroll]
            for (uint qx = 0u; qx < 2u; ++qx) {
                uint2 px = basePix + uint2(qx, qy);
                if (px.x >= dims.x || px.y >= dims.y) continue;
                uint pxMat = asuint(gbufMatTex.Load(int3(px, 0)).y);
                bool pxInterior = ((pxMat & 8u) != 0u);

                float3 curTr = transIsUint
                    ? unpack_rgb9e5(outSpecTransU32[px])
                    : read_uav_rgb(outSpecTrans, px, packTrans);
                curTr = (curTr == curTr) ? max(curTr, 0.0f) : 0.0f;
                float trLuma = dot(curTr, LUMA_W);
                float trFloor = pxInterior ? 0.04f : 0.10f;
                if (trLuma <= trFloor) continue;

                float3 curDiff = hasDiff
                    ? (diffIsUint ? unpack_rgb9e5(outDiffU32[px]) : read_uav_rgb(outDiff, px, packDiff))
                    : vEnv;
                float diffLuma = dot(max(curDiff, 0.0f), LUMA_W);
                float envLuma  = max(diffLuma, vEnvLuma * 0.65f);
                float trCap    = max(envLuma * (pxInterior ? 0.75f : 1.10f), trFloor);
                if (trLuma <= trCap) continue;

                float ex   = trLuma - trCap;
                float soft = trCap + (ex * trCap * 0.30f) / (ex + trCap);
                float3 toned = curTr * (soft / trLuma);
                float shadeW = saturate(ex / max(trLuma, 0.20f)) * 0.72f * vEnvFade;
                float3 envTint = max(vEnv * 0.65f, toned * 0.22f);
                float3 nextTr = lerp(curTr, lerp(toned, envTint, shadeW), distFadeTr);
                if (transIsUint) {
                    outSpecTransU32[px] = pack_rgb9e5(nextTr);
                } else {
                    write_uav_rgb(outSpecTrans, px, nextTr, packTrans);
                }
            }
        }
    }

    if (!wantSsr) return;

    // ---- Phase B: Half-res SSR + 3D World-Space Voxel Off-Screen Reflections ----
    // Uses the quad's glossiest valid pixel (`ssrPix`) and tight bilateral writeback
    // so thin balcony railings and car rooflines never get skipped or bleed into 2x2 blocks.
    float ssrLinearZ = cam8.x / max((cam8.y + 1.0f) - ssrDepth, 1e-6f);
    if (ssrLinearZ > 90.0f || ssrLinearZ < 0.08f) return;
    uint  ssrMatFlags  = asuint(gbufMatTex.Load(int3(ssrPix, 0)).y);
    bool  ssrInterior  = ((ssrMatFlags & 8u) != 0u);
    float2 ssrUv  = (float2(ssrPix) + 0.5f) * invFull;
    float2 ssrNdc = float2(ssrUv.x * 2.0f - 1.0f, 1.0f - ssrUv.y * 2.0f);
    float3 ssrRayDir = float3(
        cam8.z * ssrNdc.x + cam8.w * ssrNdc.y + cam24.x,
        cam24.y * ssrNdc.x + cam24.z * ssrNdc.y + cam24.w,
        cam40.x * ssrNdc.x + cam40.y * ssrNdc.y + cam40.z);
    float3 ssrPos      = ssrRayDir * ssrLinearZ;
    float3 ssrViewDir  = normalize(ssrPos);
    float3 ssrN        = decode_oct24(ssrNormNR.xyz);
    float3 ssrWorldPos = ssrPos + camPos;

    float3 R = reflect(ssrViewDir, ssrN);
    float  rDotV = dot(R, ssrViewDir);

    bool hit = false;
    float2 hitUV = 0.0f;
    float  hitDist = 0.0f;
    bool   usedVoxelRefl = false;
    float3 reflColor = 0.0f;
    float  reflConf  = 0.0f;

    if (rDotV > -0.25f) {
        float3 rayOrigin = ssrPos + ssrN * (0.045f + 0.009f * ssrLinearZ);
        float jitter = 0.80f + 0.40f * bayer4x4(id.xy);
        float dist = 0.35f * jitter;
        float prevDist = 0.0f;

        [loop]
        for (uint step = 0u; step < 10u; ++step) {
            float3 samplePos = rayOrigin + R * dist;
            float2 sUV;
            float  rayRawD;
            if (!project_prev(samplePos, sUV, rayRawD)) {
                break;
            }
            float  sceneRawD  = prevSceneTex.SampleLevel(pointClamp, sUV, 0.0f).a;
            if (sceneRawD > 1e-6f) {
                float rayZ   = cam8.x / max((cam8.y + 1.0f) - rayRawD, 1e-6f);
                float sceneZ = cam8.x / max((cam8.y + 1.0f) - sceneRawD, 1e-6f);
                float dz     = rayZ - sceneZ;
                float thick  = 0.20f + 0.11f * dist;
                if (dz > 0.04f && dz < thick) {
                    float lo = prevDist;
                    float hi = dist;
                    float2 bestUV = sUV;
                    [unroll]
                    for (uint bi = 0u; bi < 2u; ++bi) {
                        float mid = 0.5f * (lo + hi);
                        float2 mUV;
                        float  mRawD;
                        if (project_prev(rayOrigin + R * mid, mUV, mRawD)) {
                            float mSceneD = prevSceneTex.SampleLevel(pointClamp, mUV, 0.0f).a;
                            float mRayZ   = cam8.x / max((cam8.y + 1.0f) - mRawD, 1e-6f);
                            float mSceneZ = cam8.x / max((cam8.y + 1.0f) - mSceneD, 1e-6f);
                            if (mSceneD > 1e-6f && (mRayZ - mSceneZ) > 0.02f) {
                                hi = mid;
                                bestUV = mUV;
                            } else {
                                lo = mid;
                            }
                        }
                    }
                    hit = true;
                    hitUV = bestUV;
                    hitDist = hi;
                    break;
                }
            }
            prevDist = dist;
            dist *= 1.70f;
        }
    }

    float ndotv   = saturate(dot(-ssrViewDir, ssrN));
    float fTerm   = 1.0f - ndotv;
    float fresnel = lerp(0.55f, 0.90f, fTerm * fTerm);

    if (hit && prevSceneTex.SampleLevel(pointClamp, hitUV, 0.0f).a > 1e-6f) {
        float4 hitSample = prevSceneTex.SampleLevel(linClamp, hitUV, 0.0f);
        float2 edge = min(hitUV, 1.0f - hitUV);
        float edgeFade = smoothstep(0.01f, 0.10f, min(edge.x, edge.y));
        float dirFade  = smoothstep(-0.25f, 0.15f, rDotV);
        float distFade = 1.0f - smoothstep(18.0f, 40.0f, hitDist);
        reflColor = max(hitSample.rgb, 0.0f);
        reflConf  = edgeFade * dirFade * distFade * fresnel;
    } else if (camValid && ssrRough < 0.30f && ssrLinearZ < 45.0f) {
        // Off-screen / facing-camera reflection fallback (storefront glass, car doors/windows):
        // sample real world-space street/sky/building/neon/parking-garage radiance from the LPV!
        // Include dark voxel cells (parking garages) so unoccluded sky-miss is replaced, not kept.
        float f0 = 0.0f, f1 = 0.0f;
        float3 rNear = sample_voxel_lpv(ssrWorldPos + R * 3.2f, camPos, preExp, f0);
        float3 rFar  = sample_voxel_lpv(ssrWorldPos + R * 8.0f, camPos, preExp, f1);
        float3 vRefl = rNear * 0.45f + rFar * 0.55f;
        float  horiz = 1.0f - smoothstep(0.10f, 0.55f, R.z);
        float  vBoost = lerp(0.55f, 0.82f, horiz);
        float  vConf = max(f0, f1) * fresnel * vBoost * (1.0f - smoothstep(0.04f, 0.30f, ssrRough));
        if (vConf > 0.02f) {
            reflColor = vRefl;
            reflConf  = vConf;
            usedVoxelRefl = true;
        }
    }

    if (reflConf <= 0.01f) return;
    float hitLuma = dot(reflColor, LUMA_W);

    [unroll]
    for (uint qy = 0u; qy < 2u; ++qy) {
        [unroll]
        for (uint qx = 0u; qx < 2u; ++qx) {
            uint2 px = basePix + uint2(qx, qy);
            if (px.x >= dims.x || px.y >= dims.y) continue;
            float4 pxNormNR = gbufNormTex.Load(int3(px, 0));
            float  pxRough  = decode_mat_rough(pxNormNR.w);
            if (pxRough >= (usedVoxelRefl ? 0.30f : 0.42f)) continue;
            if (abs(pxRough - ssrRough) > 0.14f) continue;
            uint pxMat = asuint(gbufMatTex.Load(int3(px, 0)).y);
            if (((pxMat & 8u) != 0u) != ssrInterior) continue;
            float pxD = depthTex.Load(int3(px, 0)).x;
            if (pxD <= 1e-6f) continue;
            float pxZ = cam8.x / max((cam8.y + 1.0f) - pxD, 1e-6f);
            if (abs(pxZ - ssrLinearZ) > ssrLinearZ * 0.025f + 0.06f) continue;
            float3 pxN = decode_oct24(pxNormNR.xyz);
            if (dot(pxN, ssrN) < 0.92f) continue;

            float3 curSpec  = outSpecAlways[px].xyz;
            float  specLuma = dot(max(curSpec, 0.0f), LUMA_W);
            float3 curDiff  = hasDiff
                ? (diffIsUint ? unpack_rgb9e5(outDiffU32[px]) : read_uav_rgb(outDiff, px, packDiff))
                : curSpec;
            float  diffLuma = dot(max(curDiff, 0.0f), LUMA_W);
            float  knee = max(max(specLuma * 2.40f, diffLuma * 2.50f), 0.45f);
            float3 clampedHit = (hitLuma > knee)
                ? (reflColor * ((knee + log2(1.0f + hitLuma - knee) * 0.65f) / max(hitLuma, 1e-5f)))
                : reflColor;
            float  alpha = usedVoxelRefl
                ? reflConf
                : (reflConf * (1.0f - smoothstep(0.06f, 0.42f, pxRough)));
            if (usedVoxelRefl && !ssrInterior) {
                float vertW = 1.0f - smoothstep(0.45f, 0.80f, abs(pxN.z));
                float sCap = max(max(diffLuma * 1.45f, hitLuma * 1.35f), 0.14f);
                if (vertW > 0.01f && specLuma > sCap) {
                    float ex = specLuma - sCap;
                    float soft = sCap + (ex * sCap * 0.40f) / (ex + sCap);
                    curSpec *= lerp(1.0f, soft / specLuma, vertW);
                }
            }
            float3 blendedSpec = lerp(curSpec, clampedHit, alpha);
            outSpecAlways[px] = float4(blendedSpec, 0.0f);
            if (hasSpec2) {
                if (spec2IsUint) {
                    float3 curS2 = unpack_rgb9e5(outSpec2U32[px]);
                    outSpec2U32[px] = pack_rgb9e5(lerp(curS2, clampedHit, alpha));
                } else {
                    float3 curS2 = read_uav_rgb(outSpec2, px, packSpec2);
                    write_uav_rgb(outSpec2, px, lerp(curS2, clampedHit, alpha), packSpec2);
                }
            }
            if (hasTrans) {
                if (transIsUint) {
                    float3 curTr = unpack_rgb9e5(outSpecTransU32[px]);
                    outSpecTransU32[px] = pack_rgb9e5(lerp(curTr, clampedHit, alpha));
                } else {
                    float3 curTr = read_uav_rgb(outSpecTrans, px, packTrans);
                    write_uav_rgb(outSpecTrans, px, lerp(curTr, clampedHit, alpha), packTrans);
                }
            }
        }
    }
}
"#;

struct DownsamplePass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    step: u32,
}

struct ResolvePass {
    // Voxel LPV passes (384 KB total VRAM: 3 x 32x32x16 RGBA16F + 1x1 R32G32B32A32_SINT).
    shift_root: ID3D12RootSignature,
    shift_pso: ID3D12PipelineState,
    inject_root: ID3D12RootSignature,
    inject_pso: ID3D12PipelineState,
    prop_root: ID3D12RootSignature,
    prop_pso: ID3D12PipelineState,
    voxel_surf: ID3D12Resource,
    voxel_prop_a: ID3D12Resource,
    voxel_prop_b: ID3D12Resource,
    cam_cell: ID3D12Resource,
    // Final hybrid resolve pass.
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    dummy_u32: ID3D12Resource,
}

struct PrevScene {
    res: ID3D12Resource,
    size: [u32; 2],
    valid: bool,
}

struct State {
    prev: Option<PrevScene>,
}

fn state() -> &'static Mutex<State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(State { prev: None }))
}

fn compile_shader(src: &[u8], label: &str) -> Option<windows::Win32::Graphics::Direct3D::ID3DBlob> {
    let mut blob = None;
    let mut err = None;
    // SAFETY: valid static HLSL source buffer.
    let hr = unsafe {
        D3DCompile(
            src.as_ptr().cast(),
            src.len(),
            None,
            None,
            None,
            s!("main"),
            s!("cs_5_0"),
            0,
            0,
            &mut blob,
            Some(&mut err),
        )
    };
    if let Err(e) = hr {
        let msg = err
            .map(|b| unsafe {
                std::str::from_utf8(std::slice::from_raw_parts(b.GetBufferPointer().cast(), b.GetBufferSize()))
                    .unwrap_or("")
                    .to_owned()
            })
            .unwrap_or_default();
        tracing::warn!(%e, %msg, "{label}: HLSL compile failed");
        return None;
    }
    blob
}

fn create_root_sig(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    label: &str,
) -> Option<ID3D12RootSignature> {
    let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        NumStaticSamplers: samplers.len() as u32,
        pStaticSamplers: samplers.as_ptr(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    let mut rs_blob = None;
    let mut rs_err = None;
    // SAFETY: valid root signature desc.
    unsafe {
        D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut rs_blob, Some(&mut rs_err))
            .inspect_err(|e| tracing::warn!(%e, "{label}: serialize root signature failed"))
            .ok()?;
    }
    let rs_blob = rs_blob?;
    // SAFETY: serialized root signature blob.
    unsafe {
        device.CreateRootSignature(
            0,
            std::slice::from_raw_parts(rs_blob.GetBufferPointer().cast(), rs_blob.GetBufferSize()),
        )
    }
    .inspect_err(|e| tracing::warn!(%e, "{label}: CreateRootSignature failed"))
    .ok()
}

fn create_compute_pso(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    blob: &windows::Win32::Graphics::Direct3D::ID3DBlob,
    label: &str,
) -> Option<ID3D12PipelineState> {
    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: unsafe { blob.GetBufferPointer() },
            BytecodeLength: unsafe { blob.GetBufferSize() },
        },
        NodeMask: 0,
        CachedPSO: D3D12_CACHED_PIPELINE_STATE::default(),
        Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
    };
    // SAFETY: valid root signature and cs_5_0 bytecode.
    let pso = unsafe { device.CreateComputePipelineState(&pso_desc) }
        .inspect_err(|e| tracing::warn!(%e, "{label}: CreateComputePipelineState failed"))
        .ok();
    let _ = std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);
    pso
}

fn static_sampler(reg: u32, filter: D3D12_FILTER, addr: D3D12_TEXTURE_ADDRESS_MODE) -> D3D12_STATIC_SAMPLER_DESC {
    D3D12_STATIC_SAMPLER_DESC {
        Filter: filter,
        AddressU: addr,
        AddressV: addr,
        AddressW: addr,
        MipLODBias: 0.0,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        BorderColor: D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK,
        MinLOD: 0.0,
        MaxLOD: f32::MAX,
        ShaderRegister: reg,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

fn build_downsample() -> Option<DownsamplePass> {
    let device = &host()?.device;
    let blob = compile_shader(DOWNSAMPLE_HLSL, "no_rt_ssr(downsample)")?;
    let srv_range = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 2,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    };
    let uav_range = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    };
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 4 },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &srv_range },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &uav_range },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let root = create_root_sig(device, &params, &[], "no_rt_ssr(downsample)")?;
    let pso = create_compute_pso(device, &root, &blob, "no_rt_ssr(downsample)")?;

    // 4-frame ring x 4 descriptors = 16 descriptors.
    let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: 16,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        NodeMask: 0,
    };
    // SAFETY: valid descriptor heap desc.
    let heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&heap_desc) }
        .inspect_err(|e| tracing::warn!(%e, "no_rt_ssr(downsample): CreateDescriptorHeap failed"))
        .ok()?;
    // SAFETY: valid heap type query.
    let step = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    Some(DownsamplePass { root, pso, heap, step })
}

fn build_resolve() -> Option<ResolvePass> {
    let device = &host()?.device;

    let mk_range = |ty, reg| D3D12_DESCRIPTOR_RANGE {
        RangeType: ty,
        NumDescriptors: 1,
        BaseShaderRegister: reg,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    };
    let tbl = |r: &D3D12_DESCRIPTOR_RANGE| D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: r },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let root_consts = |n| D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: n },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let root_cbv = |reg| D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: reg, RegisterSpace: 0 },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let root_srv = |reg| D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: reg, RegisterSpace: 0 },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };

    // 1. VOXEL_SHIFT_HLSL root sig & PSO.
    let shift_u0 = mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0);
    let shift_u1 = mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1);
    let shift_params = [root_consts(8), root_cbv(1), tbl(&shift_u0), tbl(&shift_u1)];
    let shift_blob = compile_shader(VOXEL_SHIFT_HLSL, "no_rt_ssr(voxel_shift)")?;
    let shift_root = create_root_sig(device, &shift_params, &[], "no_rt_ssr(voxel_shift)")?;
    let shift_pso = create_compute_pso(device, &shift_root, &shift_blob, "no_rt_ssr(voxel_shift)")?;

    // 2. VOXEL_INJECT_HLSL root sig & PSO.
    let inj_srvs = [
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0),
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1),
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3),
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4),
    ];
    let inj_uavs = [
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0),
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1),
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2),
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 3),
    ];
    let inj_samplers = [
        static_sampler(0, D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP),
        static_sampler(1, D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_TEXTURE_ADDRESS_MODE_CLAMP),
    ];
    let inj_params = [
        root_consts(8),
        root_cbv(1),
        root_srv(5),
        root_srv(7),
        tbl(&inj_srvs[0]),
        tbl(&inj_srvs[1]),
        tbl(&inj_srvs[2]),
        tbl(&inj_srvs[3]),
        tbl(&inj_uavs[0]),
        tbl(&inj_uavs[1]),
        tbl(&inj_uavs[2]),
        tbl(&inj_uavs[3]),
    ];
    let inject_blob = compile_shader(VOXEL_INJECT_HLSL, "no_rt_ssr(voxel_inject)")?;
    let inject_root = create_root_sig(device, &inj_params, &inj_samplers, "no_rt_ssr(voxel_inject)")?;
    let inject_pso = create_compute_pso(device, &inject_root, &inject_blob, "no_rt_ssr(voxel_inject)")?;

    // 3. VOXEL_PROPAGATE_HLSL root sig & PSO.
    let prop_t0 = mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0);
    let prop_t1 = mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1);
    let prop_u0 = mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0);
    let prop_params = [root_consts(8), root_cbv(1), tbl(&prop_t0), tbl(&prop_t1), tbl(&prop_u0)];
    let prop_blob = compile_shader(VOXEL_PROPAGATE_HLSL, "no_rt_ssr(voxel_prop)")?;
    let prop_root = create_root_sig(device, &prop_params, &[], "no_rt_ssr(voxel_prop)")?;
    let prop_pso = create_compute_pso(device, &prop_root, &prop_blob, "no_rt_ssr(voxel_prop)")?;

    // 4. SSR_SSGI_HLSL root sig & PSO.
    let blob = compile_shader(SSR_SSGI_HLSL, "no_rt_ssr(resolve)")?;
    let srvs = [
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0),
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1),
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2),
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3),
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4),
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 6),
    ];
    let uavs = [
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0),
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1),
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2),
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 3),
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 4),
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 5),
        mk_range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 6),
    ];
    let params = [
        root_consts(8),
        root_cbv(1),
        root_srv(5),
        tbl(&srvs[0]),
        tbl(&srvs[1]),
        tbl(&srvs[2]),
        tbl(&srvs[3]),
        tbl(&srvs[4]),
        tbl(&uavs[0]),
        tbl(&uavs[1]),
        tbl(&uavs[2]),
        tbl(&uavs[3]),
        tbl(&uavs[4]),
        tbl(&srvs[5]),
        tbl(&uavs[5]),
        tbl(&uavs[6]),
        root_srv(7),
    ];
    let samplers = [
        static_sampler(0, D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP),
        static_sampler(1, D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_TEXTURE_ADDRESS_MODE_CLAMP),
        static_sampler(2, D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_WRAP),
    ];
    let root = create_root_sig(device, &params, &samplers, "no_rt_ssr(resolve)")?;
    let pso = create_compute_pso(device, &root, &blob, "no_rt_ssr(resolve)")?;

    let heap_props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 0,
        VisibleNodeMask: 0,
    };
    let mk_res = |desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES, tag: &str| -> Option<ID3D12Resource> {
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: valid committed resource desc on live host device.
        unsafe {
            device
                .CreateCommittedResource(&heap_props, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut out)
                .inspect_err(|e| tracing::warn!(%e, "no_rt_ssr({tag}): CreateCommittedResource failed"))
                .ok()?;
        }
        out
    };
    let tex3d_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        Alignment: 0,
        Width: u64::from(VOXEL_W),
        Height: VOXEL_H,
        DepthOrArraySize: VOXEL_D as u16,
        MipLevels: 1,
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let voxel_surf = mk_res(&tex3d_desc, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, "voxel_surf")?;
    let voxel_prop_a = mk_res(&tex3d_desc, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, "voxel_prop_a")?;
    let voxel_prop_b = mk_res(&tex3d_desc, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, "voxel_prop_b")?;

    let cam_cell_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 1,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R32G32B32A32_SINT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let cam_cell = mk_res(&cam_cell_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "cam_cell")?;

    let dummy_desc = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R32_UINT, ..cam_cell_desc };
    let dummy_u32 = mk_res(&dummy_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "dummy_u32")?;

    Some(ResolvePass {
        shift_root,
        shift_pso,
        inject_root,
        inject_pso,
        prop_root,
        prop_pso,
        voxel_surf,
        voxel_prop_a,
        voxel_prop_b,
        cam_cell,
        root,
        pso,
        dummy_u32,
    })
}

/// Returns the 1x1 `R32_UINT` dummy UAV resource used when `outDiff` is bound as float4.
pub(crate) fn dummy_u32_resource() -> Option<ID3D12Resource> {
    resolve_pass().map(|p| p.dummy_u32.clone())
}

/// Returns the 3D Voxel LPV resources (`voxel_surf`, `voxel_prop_a`, `voxel_prop_b`, `cam_cell`)
/// so `draw::apply_no_rt_ssr` can create transient descriptors on the already-bound heap.
pub(crate) fn voxel_resources() -> Option<(ID3D12Resource, ID3D12Resource, ID3D12Resource, ID3D12Resource)> {
    resolve_pass().map(|p| {
        (
            p.voxel_surf.clone(),
            p.voxel_prop_a.clone(),
            p.voxel_prop_b.clone(),
            p.cam_cell.clone(),
        )
    })
}

fn downsample_pass() -> Option<&'static DownsamplePass> {
    static PASS: OnceLock<Option<DownsamplePass>> = OnceLock::new();
    PASS.get_or_init(build_downsample).as_ref()
}

fn resolve_pass() -> Option<&'static ResolvePass> {
    static PASS: OnceLock<Option<ResolvePass>> = OnceLock::new();
    PASS.get_or_init(build_resolve).as_ref()
}

fn ensure_prev_scene(device: &ID3D12Device, w: u32, h: u32) -> Option<ID3D12Resource> {
    let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(p) = &guard.prev
        && p.size == [w, h]
    {
        return Some(p.res.clone());
    }
    let heap_props = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 0,
        VisibleNodeMask: 0,
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: u64::from(w),
        Height: h,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: valid committed texture2D desc on live host device.
    unsafe {
        device
            .CreateCommittedResource(
                &heap_props,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                None,
                &mut res,
            )
            .inspect_err(|e| tracing::warn!(%e, w, h, "no_rt_ssr: CreateCommittedResource failed"))
            .ok()?;
    }
    let res = res?;
    guard.prev = Some(PrevScene { res: res.clone(), size: [w, h], valid: false });
    Some(res)
}

/// Returns the captured previous-frame HDR color+depth texture once at least one frame has been captured.
pub(crate) fn prev_scene_resource() -> Option<(ID3D12Resource, [u32; 2])> {
    let guard = state().lock().unwrap_or_else(|e| e.into_inner());
    let p = guard.prev.as_ref()?;
    if !p.valid {
        return None;
    }
    Some((p.res.clone(), p.size))
}

/// Captures a 2x2 pre-filtered half-res copy of the title's pre-upscaled HDR scene color and
/// reversed-Z depth right before FSR runs (both inputs are already in `NON_PIXEL_SHADER_RESOURCE`).
pub(crate) fn capture_prev_frame(
    list: &HostList,
    color_res: &ID3D12Resource,
    depth_res: &ID3D12Resource,
    render: [u32; 2],
) {
    if !on() || render[0] < 64 || render[1] < 64 {
        return;
    }
    let Some(h) = host() else { return };
    let Some(p) = downsample_pass() else { return };

    // SAFETY: live D3D12 resources passed from fsr::dispatch.
    let (c_desc, d_desc) = unsafe { (color_res.GetDesc(), depth_res.GetDesc()) };
    if c_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || d_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
    {
        return;
    }
    let (Some(c_fmt), Some(d_fmt)) = (color_srv_format(c_desc.Format), depth_srv_format(d_desc.Format)) else {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                c_fmt = c_desc.Format.0,
                d_fmt = d_desc.Format.0,
                "no_rt_ssr: unsupported HDR color or depth format for capture"
            );
        }
        return;
    };
    let src_w = (c_desc.Width as u32).min(d_desc.Width as u32).min(render[0]);
    let src_h = c_desc.Height.min(d_desc.Height).min(render[1]);
    let dst_w = (src_w / 2).max(1);
    let dst_h = (src_h / 2).max(1);

    let Some(prev_res) = ensure_prev_scene(&h.device, dst_w, dst_h) else { return };

    static RING: AtomicU32 = AtomicU32::new(0);
    let slot_base = (RING.fetch_add(1, Ordering::Relaxed) & 3) * 4;
    let cpu0 = unsafe { p.heap.GetCPUDescriptorHandleForHeapStart() };
    let gpu0 = unsafe { p.heap.GetGPUDescriptorHandleForHeapStart() };
    let cpu_at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + (slot_base + i) as usize * p.step as usize };
    let gpu_at = |i: u32| D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + u64::from(slot_base + i) * u64::from(p.step) };

    let mk_srv = |fmt: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: fmt,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
        },
    };

    // SAFETY: live device, resources, and ring-buffered descriptor slots.
    unsafe {
        h.device.CreateShaderResourceView(color_res, Some(&mk_srv(c_fmt)), cpu_at(0));
        h.device.CreateShaderResourceView(depth_res, Some(&mk_srv(d_fmt)), cpu_at(1));
        h.device.CreateUnorderedAccessView(&prev_res, None, Some(&uav_desc), cpu_at(2));

        let to_uav = crate::host::transition(
            &prev_res,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        list.list.ResourceBarrier(&[to_uav]);

        let dims = [src_w, src_h, dst_w, dst_h];
        list.list.SetDescriptorHeaps(&[Some(p.heap.clone())]);
        list.list.SetComputeRootSignature(&p.root);
        list.list.SetPipelineState(&p.pso);
        list.list.SetComputeRoot32BitConstants(0, 4, dims.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(1, gpu_at(0));
        list.list.SetComputeRootDescriptorTable(2, gpu_at(2));
        list.list.Dispatch(dst_w.div_ceil(8), dst_h.div_ceil(8), 1);

        let to_srv = crate::host::transition(
            &prev_res,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        );
        list.list.ResourceBarrier(&[to_srv]);
    }

    list.keep(&prev_res);
    {
        let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ps) = &mut guard.prev {
            ps.valid = true;
        }
    }
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if !LOGGED.swap(true, Ordering::Relaxed) {
        tracing::info!(src = ?[src_w, src_h], dst = ?[dst_w, dst_h], "no_rt_ssr: half-res previous-frame HDR capture active");
    }
}

/// GPU handles and metadata collected from `34fb51b8a0312e82`'s live descriptor tables.
pub(crate) struct ResolveViews {
    pub(crate) full_size: [u32; 2],
    pub(crate) prev_size: [u32; 2],
    pub(crate) cam_buf_gpu: u64,
    pub(crate) cam_bias_bytes: u32,
    pub(crate) exp_buf_gpu: u64,
    pub(crate) exp_bias_bytes: u32,
    pub(crate) prev_vp_cbv_gpu: u64,
    pub(crate) depth_srv: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) norm_srv: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) rough_srv: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) mat_srv: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) prev_scene_srv: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) voxel_surf_srv: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) voxel_surf_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) voxel_prop_a_srv: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) voxel_prop_a_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) voxel_prop_b_srv: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) voxel_prop_b_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) cam_cell_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) spec_always_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) spec2_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) spec2_u32_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) spec_trans_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) spec_trans_u32_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) diff_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) diff_u32_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) flags: u32,
}

/// Runs the 3D World-Space Voxel LPV-GI update + unified half-res SSR/SSGI pass right after
/// `34fb51b8a0312e82` finishes. Returns `true` when compute state on `list` was replaced.
pub(crate) fn apply(list: &HostList, v: &ResolveViews) -> bool {
    if !on()
        || v.full_size[0] < 64
        || v.full_size[1] < 64
        || v.cam_buf_gpu == 0
        || v.exp_buf_gpu == 0
        || v.prev_vp_cbv_gpu == 0
    {
        return false;
    }
    let Some(p) = resolve_pass() else { return false };

    static LOGGED: AtomicBool = AtomicBool::new(false);
    if !LOGGED.swap(true, Ordering::Relaxed) {
        tracing::info!(
            full_size = ?v.full_size,
            prev_size = ?v.prev_size,
            voxel = ?[VOXEL_W, VOXEL_H, VOXEL_D],
            flags = format_args!("{:#x}", v.flags),
            "no_rt_ssr: World-Space 3D Voxel LPV-GI + Hybrid SSGI/SSR active on 34fb51b8"
        );
    }

    static FRAME: AtomicU32 = AtomicU32::new(0);
    let frame_idx = FRAME.fetch_add(1, Ordering::Relaxed);
    let consts = [
        v.full_size[0],
        v.full_size[1],
        v.prev_size[0],
        v.prev_size[1],
        v.cam_bias_bytes,
        v.flags,
        frame_idx,
        v.exp_bias_bytes,
    ];
    let half_w = v.full_size[0].div_ceil(2);
    let half_h = v.full_size[1].div_ceil(2);
    let srv_state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    let uav_state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

    crate::barriers::wait(list, crate::barriers::Wait::ComputeUav);
    // SAFETY: open command list; title's shader-visible descriptor heap is already bound.
    unsafe {
        // 1. Toroidal cell-shift clear + gentle temporal decay on voxel_surf.
        list.list.ResourceBarrier(&[crate::host::transition(&p.voxel_surf, srv_state, uav_state)]);
        list.list.SetComputeRootSignature(&p.shift_root);
        list.list.SetPipelineState(&p.shift_pso);
        list.list.SetComputeRoot32BitConstants(0, 8, consts.as_ptr().cast(), 0);
        list.list.SetComputeRootConstantBufferView(1, v.prev_vp_cbv_gpu);
        list.list.SetComputeRootDescriptorTable(2, v.voxel_surf_uav);
        list.list.SetComputeRootDescriptorTable(3, v.cam_cell_uav);
        list.list.Dispatch(VOXEL_W / 8, VOXEL_H / 8, VOXEL_D / 4);

        let uav_barrier = |res: &ID3D12Resource| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::transmute_copy(res),
                }),
            },
        };
        list.list.ResourceBarrier(&[uav_barrier(&p.voxel_surf)]);

        // 2. Sparse 64x40 jittered world-space radiance injection into voxel_surf.
        list.list.SetComputeRootSignature(&p.inject_root);
        list.list.SetPipelineState(&p.inject_pso);
        list.list.SetComputeRoot32BitConstants(0, 8, consts.as_ptr().cast(), 0);
        list.list.SetComputeRootConstantBufferView(1, v.prev_vp_cbv_gpu);
        list.list.SetComputeRootShaderResourceView(2, v.cam_buf_gpu);
        list.list.SetComputeRootShaderResourceView(3, v.exp_buf_gpu);
        list.list.SetComputeRootDescriptorTable(4, v.depth_srv);
        list.list.SetComputeRootDescriptorTable(5, v.norm_srv);
        list.list.SetComputeRootDescriptorTable(6, v.mat_srv);
        list.list.SetComputeRootDescriptorTable(7, v.prev_scene_srv);
        list.list.SetComputeRootDescriptorTable(8, v.voxel_surf_uav);
        list.list.SetComputeRootDescriptorTable(9, v.diff_uav);
        list.list.SetComputeRootDescriptorTable(10, v.diff_u32_uav);
        list.list.SetComputeRootDescriptorTable(11, v.cam_cell_uav);
        list.list.Dispatch(8, 5, 1);

        // 3. 3-hop wall-aware 3D Light Propagation Volume diffusion (surf -> propA -> propB -> propA).
        list.list.ResourceBarrier(&[
            crate::host::transition(&p.voxel_surf, uav_state, srv_state),
            crate::host::transition(&p.voxel_prop_a, srv_state, uav_state),
        ]);
        list.list.SetComputeRootSignature(&p.prop_root);
        list.list.SetPipelineState(&p.prop_pso);
        list.list.SetComputeRootConstantBufferView(1, v.prev_vp_cbv_gpu);
        list.list.SetComputeRootDescriptorTable(3, v.voxel_surf_srv);

        // Hop 0: voxel_surf -> voxel_prop_a
        let p0 = [0u32, 0, 0, 0, 0, 0, 0, 0];
        list.list.SetComputeRoot32BitConstants(0, 8, p0.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(2, v.voxel_surf_srv);
        list.list.SetComputeRootDescriptorTable(4, v.voxel_prop_a_uav);
        list.list.Dispatch(VOXEL_W / 8, VOXEL_H / 8, VOXEL_D / 4);

        // Hop 1: voxel_prop_a -> voxel_prop_b
        list.list.ResourceBarrier(&[
            crate::host::transition(&p.voxel_prop_a, uav_state, srv_state),
            crate::host::transition(&p.voxel_prop_b, srv_state, uav_state),
        ]);
        let p1 = [1u32, 0, 0, 0, 0, 0, 0, 0];
        list.list.SetComputeRoot32BitConstants(0, 8, p1.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(2, v.voxel_prop_a_srv);
        list.list.SetComputeRootDescriptorTable(4, v.voxel_prop_b_uav);
        list.list.Dispatch(VOXEL_W / 8, VOXEL_H / 8, VOXEL_D / 4);

        // Hop 2: voxel_prop_b -> voxel_prop_a
        list.list.ResourceBarrier(&[
            crate::host::transition(&p.voxel_prop_b, uav_state, srv_state),
            crate::host::transition(&p.voxel_prop_a, srv_state, uav_state),
        ]);
        let p2 = [2u32, 0, 0, 0, 0, 0, 0, 0];
        list.list.SetComputeRoot32BitConstants(0, 8, p2.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(2, v.voxel_prop_b_srv);
        list.list.SetComputeRootDescriptorTable(4, v.voxel_prop_a_uav);
        list.list.Dispatch(VOXEL_W / 8, VOXEL_H / 8, VOXEL_D / 4);

        // Hop 3: voxel_prop_a -> voxel_prop_b (4 hops total = ~6 m aperture/lamp reach)
        list.list.ResourceBarrier(&[
            crate::host::transition(&p.voxel_prop_a, uav_state, srv_state),
            crate::host::transition(&p.voxel_prop_b, srv_state, uav_state),
        ]);
        let p3 = [3u32, 0, 0, 0, 0, 0, 0, 0];
        list.list.SetComputeRoot32BitConstants(0, 8, p3.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(2, v.voxel_prop_a_srv);
        list.list.SetComputeRootDescriptorTable(4, v.voxel_prop_b_uav);
        list.list.Dispatch(VOXEL_W / 8, VOXEL_H / 8, VOXEL_D / 4);

        // Return voxel_prop_b to resting SRV state before final gather.
        list.list.ResourceBarrier(&[crate::host::transition(&p.voxel_prop_b, uav_state, srv_state)]);

        // 4. Unified half-res Hybrid Indoor Voxel+SSGI, Outdoor Sun-Bounce+Crevice, and SSR+Voxel Refl.
        list.list.SetComputeRootSignature(&p.root);
        list.list.SetPipelineState(&p.pso);
        list.list.SetComputeRoot32BitConstants(0, 8, consts.as_ptr().cast(), 0);
        list.list.SetComputeRootConstantBufferView(1, v.prev_vp_cbv_gpu);
        list.list.SetComputeRootShaderResourceView(2, v.cam_buf_gpu);
        list.list.SetComputeRootDescriptorTable(3, v.depth_srv);
        list.list.SetComputeRootDescriptorTable(4, v.norm_srv);
        list.list.SetComputeRootDescriptorTable(5, v.rough_srv);
        list.list.SetComputeRootDescriptorTable(6, v.mat_srv);
        list.list.SetComputeRootDescriptorTable(7, v.prev_scene_srv);
        list.list.SetComputeRootDescriptorTable(8, v.spec_always_uav);
        list.list.SetComputeRootDescriptorTable(9, v.spec2_uav);
        list.list.SetComputeRootDescriptorTable(10, v.spec_trans_uav);
        list.list.SetComputeRootDescriptorTable(11, v.diff_uav);
        list.list.SetComputeRootDescriptorTable(12, v.diff_u32_uav);
        list.list.SetComputeRootDescriptorTable(13, v.voxel_prop_b_srv);
        list.list.SetComputeRootDescriptorTable(14, v.spec2_u32_uav);
        list.list.SetComputeRootDescriptorTable(15, v.spec_trans_u32_uav);
        list.list.SetComputeRootShaderResourceView(16, v.exp_buf_gpu);
        list.list.Dispatch(half_w.div_ceil(8), half_h.div_ceil(8), 1);
    }
    list.keep(&p.voxel_surf);
    list.keep(&p.voxel_prop_a);
    list.keep(&p.voxel_prop_b);
    list.keep(&p.cam_cell);
    crate::barriers::wait(list, crate::barriers::Wait::ComputeUav);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_rgb9e5_cpu(rgb: [f32; 3]) -> u32 {
        let c = rgb.map(|v| v.clamp(0.0, 65408.0));
        let max_c = 1.52587891e-05_f32.max(c[0].max(c[1].max(c[2])));
        let e = max_c.to_bits().wrapping_add(125_845_504) & 2_139_095_040;
        let bias = f32::from_bits(e);
        let r = (bias + c[0]).to_bits() & 511;
        let g = (bias + c[1]).to_bits();
        let b = (bias + c[2]).to_bits();
        ((e << 4).wrapping_add(268_435_456)) | (b << 18) | (g << 9) | r
    }

    fn unpack_rgb9e5_cpu(w: u32) -> [f32; 3] {
        let e = (w >> 27) as i32 - 24;
        let sc = (e as f32).exp2();
        [((w & 511) as f32) * sc, (((w >> 9) & 511) as f32) * sc, (((w >> 18) & 511) as f32) * sc]
    }

    #[test]
    fn rgb9e5_pack_unpack_roundtrip_matches_shader_contract() {
        for rgb in [
            [1.0, 0.5, 0.25],
            [0.015, 0.04, 0.09],
            [12.5, 4.25, 0.75],
            [120.0, 60.0, 30.0],
        ] {
            let packed = pack_rgb9e5_cpu(rgb);
            let out = unpack_rgb9e5_cpu(packed);
            for i in 0..3 {
                let rel = (out[i] - rgb[i]).abs() / rgb[i].max(1e-4);
                assert!(rel < 0.015, "rgb={rgb:?} packed={packed:#x} out={out:?}");
            }
        }
    }

    #[test]
    fn identifies_temporal_gi_hash_and_formats() {
        assert!(is_temporal_gi("34fb51b8a0312e82"));
        assert!(!is_temporal_gi("06bb6e728c7c99bf"));
        assert_eq!(color_srv_format(DXGI_FORMAT_R16G16B16A16_TYPELESS), Some(DXGI_FORMAT_R16G16B16A16_FLOAT));
        assert_eq!(color_srv_format(DXGI_FORMAT_R11G11B10_FLOAT), Some(DXGI_FORMAT_R11G11B10_FLOAT));
        assert_eq!(depth_srv_format(DXGI_FORMAT_D32_FLOAT), Some(DXGI_FORMAT_R32_FLOAT));
        assert_eq!(depth_srv_format(DXGI_FORMAT_R32G8X24_TYPELESS), Some(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS));
        assert_eq!(is_packed_uav_format(DXGI_FORMAT_R32_TYPELESS), Some(true));
        assert_eq!(is_packed_uav_format(DXGI_FORMAT_R32_FLOAT), Some(true));
        assert_eq!(is_packed_uav_format(DXGI_FORMAT_R32_UINT), Some(true));
        assert_eq!(is_packed_uav_format(DXGI_FORMAT_R9G9B9E5_SHAREDEXP), Some(true));
        assert!(is_uint32_uav_format(DXGI_FORMAT_R32_UINT));
        assert!(!is_uint32_uav_format(DXGI_FORMAT_R32_FLOAT));
        assert_eq!(is_packed_uav_format(DXGI_FORMAT_R16G16B16A16_TYPELESS), Some(false));
        assert_eq!(is_packed_uav_format(DXGI_FORMAT_R16G16B16A16_FLOAT), Some(false));
        assert_eq!(is_packed_uav_format(DXGI_FORMAT_R11G11B10_FLOAT), Some(false));
    }

    #[test]
    fn hlsl_compute_shaders_compile_cleanly_with_d3dcompile() {
        let down = compile_shader(DOWNSAMPLE_HLSL, "test(downsample)");
        assert!(down.is_some(), "DOWNSAMPLE_HLSL failed to compile with cs_5_0");
        let shift = compile_shader(VOXEL_SHIFT_HLSL, "test(voxel_shift)");
        assert!(shift.is_some(), "VOXEL_SHIFT_HLSL failed to compile with cs_5_0");
        let inject = compile_shader(VOXEL_INJECT_HLSL, "test(voxel_inject)");
        assert!(inject.is_some(), "VOXEL_INJECT_HLSL failed to compile with cs_5_0");
        let prop = compile_shader(VOXEL_PROPAGATE_HLSL, "test(voxel_prop)");
        assert!(prop.is_some(), "VOXEL_PROPAGATE_HLSL failed to compile with cs_5_0");
        let resolve = compile_shader(SSR_SSGI_HLSL, "test(resolve)");
        assert!(resolve.is_some(), "SSR_SSGI_HLSL failed to compile with cs_5_0");
    }
}
