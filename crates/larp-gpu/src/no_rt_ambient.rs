//! GTX-tuned Screen-Space Spherical Harmonics GI + Indoor Light Records + Mirror Light
//! for hosts without DXR Tier 1.1 inline ray tracing (e.g., NVIDIA GTX 16-series).
//!
//! Adapted from Darner's `ambient.rs`, `light_records.rs`, and `mirror.rs` (GPL-3.0-or-later)
//! and tuned specifically for 4-6 GB Turing/Pascal GPUs in a hybrid setup with Buri's
//! outdoor diffuse shading (`no_rt_lighting.hlsli`) and half-res SSR (`no_rt_ssr.rs`):
//!
//! 1. **7x faster SH radiance field (`32x18` cells -> `120x68` points, ~2.7 MB VRAM):**
//!    - `keep` + `mean` after `Role::Radiance` (`e6d8226a6870f577`): averages the game's
//!      own pre-exposed emitted surface radiance with lamp spike clamping (`3x` room mean,
//!      redistributed evenly via `evenly()`) and a slow temporal room mean (falls 4x slower
//!      than it rises so turning away from a lamp never plunges the room black).
//!    - `place` + `gather` + `gather_more` after any `Role::Resolve` variant: computes
//!      1st-order directional Spherical Harmonics with 4x4 depth-edge layer splitting
//!      (`nearest`, `farthest`, `between`, `center`) so doorframes and railings never bleed
//!      background room light.
//!    - `raise_u32` / `raise_f4`: gated strictly to **interior pixels** (`(stencil & 8) != 0`
//!      from `gbMetaTex`). Outdoor pixels early-out in two instructions, keeping 100% of
//!      Buri's outdoor diffuse + `no_rt_ssr` outdoor bounce & SSR untouched. Indoors & in
//!      doorways, interior pixels get directional SH bounce + 8-tap golden-angle crease AO.
//! 2. **Indoor light records (`b957ea3d24638c72`):** floors the engine's 56-byte SH light
//!    probes to `cells[WHOLE]` so phone screens and indoor UI/character probes stay readable.
//! 3. **Mirror ambient light (`12acf5ee639f2bd7` / `61e9812598bd0254` -> `b40b64d97932f31d`):**
//!    adds the room's SH ambient light into mirror render targets right before the mirror
//!    sky draw so indoor mirrors reflect lit rooms instead of black voids.
//!
//! Completely inert on inline-RT GPUs (`!crate::no_rt_reflect::on()`). `Cache: NONE`.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC,
};
use windows::core::s;

use crate::descriptor::View;
use crate::host::{HostList, host};
use crate::object::This;

/// Multiplier for rolling-hash program-name matching (same as Darner's `program_text.rs`).
const TEXT_BASE: u64 = 0x0000_0100_0000_01B3;

#[derive(Clone, Copy)]
struct ProgramText {
    len: usize,
    hash: u64,
}

impl ProgramText {
    const fn new(len: usize, hash: u64) -> Self {
        Self { len, hash }
    }

    fn is_in(self, bytes: &[u8]) -> bool {
        let n = self.len;
        if n == 0 || bytes.len() < n {
            return false;
        }
        let mut top = 1u64;
        let mut i = 1;
        while i < n {
            top = top.wrapping_mul(TEXT_BASE);
            i += 1;
        }
        let mut h = 0u64;
        for &b in &bytes[..n] {
            h = h.wrapping_mul(TEXT_BASE).wrapping_add(u64::from(b));
        }
        if h == self.hash {
            return true;
        }
        for idx in n..bytes.len() {
            h = h
                .wrapping_sub(u64::from(bytes[idx - n]).wrapping_mul(top))
                .wrapping_mul(TEXT_BASE)
                .wrapping_add(u64::from(bytes[idx]));
            if h == self.hash {
                return true;
            }
        }
        false
    }
}

const TEXT_RESOLVE: ProgramText = ProgramText::new(31, 0xF917_60D0_9E1B_E54D);
const TEXT_RADIANCE: ProgramText = ProgramText::new(27, 0xBA1F_7BE3_9D9E_F11E);
const TEXT_RECORDS: ProgramText = ProgramText::new(32, 0xEC79_1F01_6123_7010);
const TEXT_MIRROR_MASK: ProgramText = ProgramText::new(25, 0xECDC_DF11_CEE4_CFEE);
const TEXT_MIRROR_SKY: ProgramText = ProgramText::new(24, 0x6BDC_5503_FEE5_54B0);

/// Compute role handled by the GTX-tuned SH GI pass.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// Emitted visible-surface radiance (`e6d8226a6870f577`).
    Radiance,
    /// Diffuse screen-probe temporal resolve (`34fb51b8a0312e82` and its 5 sibling variants).
    Resolve,
}

/// Pixel shader part in a mirror view.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MirrorPart {
    /// Builds the mirror view's material mask from its 8-bit albedo colour texture.
    Mask,
    /// Draws the sky into the mirror view's lit render target right after material lighting.
    Sky,
}

/// Per-shader classification cached once in `pipeline::shared_shader`.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Parts {
    pub(crate) role: Option<Role>,
    pub(crate) records: bool,
    pub(crate) mirror: Option<MirrorPart>,
}

impl Parts {
    pub(crate) fn of(stage: &str, hash: &str, container: &[u8]) -> Self {
        if stage == "compute" {
            let role = if hash == "e6d8226a6870f577" || TEXT_RADIANCE.is_in(container) {
                Some(Role::Radiance)
            } else if matches!(
                hash,
                "2fc5d11ece80c884"
                    | "34fb51b8a0312e82"
                    | "5053352ac4370ca1"
                    | "2bed88a03a2f5558"
                    | "cf76630573822d04"
                    | "3b4f6eb5edb79848"
            ) || TEXT_RESOLVE.is_in(container)
            {
                Some(Role::Resolve)
            } else {
                None
            };
            let records = hash == "b957ea3d24638c72" || TEXT_RECORDS.is_in(container);
            Self { role, records, mirror: None }
        } else if stage == "pixel" {
            let mirror = if hash == "b40b64d97932f31d" || TEXT_MIRROR_SKY.is_in(container) {
                Some(MirrorPart::Sky)
            } else if matches!(hash, "12acf5ee639f2bd7" | "61e9812598bd0254")
                || TEXT_MIRROR_MASK.is_in(container)
            {
                Some(MirrorPart::Mask)
            } else {
                None
            };
            Self { role: None, records: false, mirror }
        } else {
            Self::default()
        }
    }
}

/// Root parameter and dword offset of `Role::Radiance` output UAV (`tab1` entry 2 = 64 bytes).
pub(crate) const RADIANCE_UAV: (u8, u32) = (1, 16);
/// Root parameter and dword offsets of `Role::Resolve` diffuse output UAVs
/// (`tab1` entry 23 = 736 bytes packed `R32_UINT`, entry 22 = 704 bytes unpacked/packed).
pub(crate) const RESOLVE_DIFF_PACKED_UAV: (u8, u32) = (1, 184);
pub(crate) const RESOLVE_DIFF_ALT_UAV: (u8, u32) = (1, 176);
/// Usual `Role::Resolve` depth SRV places (`34fb51b8` = entry 86 = dword 688, others = dword 464).
pub(crate) const RESOLVE_DEPTH_SRVS: [(u8, u32); 2] = [(0, 688), (0, 464)];
/// Current-frame `gbufMatTex` stencil SRV on `34fb51b8a0312e82` (`tab0` entry 58 = dword 464,
/// `X32_TYPELESS_G8X24_UINT` where `.g & 8u` is the exact current-frame interior mask).
pub(crate) const RESOLVE_MAT_SRV: (u8, u32) = (0, 464);
/// `spec_flags` bitmask for synchronizing `34fb51b8` interior specular outputs with SH GI `found`.
pub(crate) const SPEC_FLAG_HAS_ALWAYS: u32 = 1 << 0;
pub(crate) const SPEC_FLAG_HAS_SPEC2: u32 = 1 << 1;
pub(crate) const SPEC_FLAG_SPEC2_PACKED: u32 = 1 << 2;
pub(crate) const SPEC_FLAG_SPEC2_U32: u32 = 1 << 3;
pub(crate) const SPEC_FLAG_HAS_TRANS: u32 = 1 << 4;
pub(crate) const SPEC_FLAG_TRANS_PACKED: u32 = 1 << 5;
pub(crate) const SPEC_FLAG_TRANS_U32: u32 = 1 << 6;
/// Root parameter and dword offset of `light_records` UAV (`tab1` entry 3 = 96 bytes).
#[allow(dead_code)]
pub(crate) const RECORDS_UAV: (usize, u64) = (1, 24);
/// Root parameter index carrying `light_records` filled count in constant 0.
#[allow(dead_code)]
pub(crate) const RECORDS_COUNT_ROOT: usize = 2;

/// Whether the GTX-tuned SH GI pass should run (non-inline-RT hosts only).
#[inline]
pub(crate) fn on() -> bool {
    crate::no_rt_reflect::on()
}

/// GTX-tuned SH grid dimensions (`32x18` cells, `120x68` SH points: 7x cheaper than `64x36`->`160x90`).
const CX: u32 = 32;
const CY: u32 = 18;
const CELLS: u64 = (CX as u64) * (CY as u64);
const PX: u32 = 120;
const PY: u32 = 68;
const POINTS: u64 = (PX as u64) * (PY as u64);

/// Exact `cells` buffer size in bytes: `(79 * CELLS + 2) * 16` = 728,096 B (~711 KB).
const CELL_BYTES: u64 = (79 * CELLS + 2) * 16;
/// Exact `points` buffer size in bytes: `(16 * POINTS + 2) * 16` = 2,088,992 B (~1.99 MB).
const POINT_BYTES: u64 = (16 * POINTS + 2) * 16;

/// Default SH estimate share (`0.65`, balanced for grounded indoor shadows without flat wash).
const DEFAULT_LEVEL: f32 = 0.65;
/// Default light-records multiplier (`3.0`, matching Darner's phone-screen tuning).
const DEFAULT_RECORDS_MULT: f32 = 3.0;
/// Default mirror ambient multiplier (`1.0`).
const DEFAULT_MIRROR_MULT: f32 = 1.0;

/// Bytes per engine light record (9 SH RGB half-float coeffs = 54 + 2 pad).
const RECORD_BYTES: u64 = 56;
const MIRROR_SLOTS: u32 = 64;

/// Tracks whether `keep` has executed at least once so `no_rt_ssr` can skip its redundant
/// 6-ray indoor SSGI loop once `no_rt_ambient` is actively lighting interior pixels.
static RADIANCE_READY: AtomicBool = AtomicBool::new(false);

/// Returns true once `Role::Radiance` has populated the SH radiance cells.
#[inline]
pub(crate) fn radiance_ready() -> bool {
    RADIANCE_READY.load(Relaxed)
}

/// Shared HLSL source for all GTX-tuned SH GI passes (`keep`, `mean`, `place`, `gather`,
/// `gather_more`, `raise_u32`, `raise_f4`).
const SH_GI_HLSL: &str = r#"
#define CX 32
#define CY 18
#define CELLS (CX * CY)
#define PX 120
#define PY 68
#define POINTS (PX * PY)

cbuffer Set : register(b0) {
    float level;
    float strength;
    float radius;
    float near_plane;
    float tan_y;
    float follow;
    uint  width;
    uint  height;
    uint  st_width;
    uint  st_height;
    uint  spec_flags;
    uint  pad1;
};

// cells layout (all float4):
//   [0 .. CELLS)                  : cell emitted radiance (rgb, valid)
//   [CELLS]                       : slow temporal room mean (rgb, valid)
//   [CELLS+1 .. 2*CELLS+1)        : cell 3D position + z^2 weight
//   [WHERE .. WHERE+CELLS)        : temporally smoothed light-weighted cell pos sums
//   [DEPTHS .. DEPTHS+75*CELLS)   : 15x15 1/z depths per cell (3 packed per float4)
//   [WHOLE]                       : unclamped slow temporal room mean (rgb, last_frame_mean_luma)
//   [WHOLE+1 .. WHOLE+1+CELLS)    : unclamped cell radiance
#define WHERE  (2 * CELLS + 1)
#define DEPTHS (WHERE + CELLS)
#define WHOLE  (DEPTHS + 75 * CELLS)

// points layout (all float4):
//   [0 .. 3*POINTS)               : primary surface 1st-order SH (R, G, B)
//   [POINTS_READY]                : readiness flag (x > 0 once gather ran)
//   [OTHERS .. OTHERS+9*POINTS)   : up to 3 extra depth layers x 3 channels
//   [OTHER_Z .. OTHER_Z+POINTS)   : (p.z, nearest.z, farthest.z, between.z)
//   [MORE]                        : atomic count of queued extra depth surfaces
//   [MORE+1 .. MORE+1+3*POINTS)   : queued extra depth surfaces (asuint(pos.xyz), dst_slot)
#define POINTS_READY (POINTS * 3)
#define OTHERS       (POINTS_READY + 1)
#define OTHER_Z      (OTHERS + POINTS * 9)
#define MORE         (OTHER_Z + POINTS)

static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
static const float  KEEP_NEW   = 0.5;
static const float  LAMP_MOST  = 2.5;
static const float  MEAN_SHARE = 0.12;

#ifdef PART_KEEP
RWTexture2D<float3> radiance : register(u0);
RWStructuredBuffer<float4> cells : register(u1);

groupshared float3 part_light[25];
groupshared float4 part_place[25];
groupshared float3 part_whole[25];

[numthreads(5, 5, 1)]
void keep(uint3 at : SV_GroupID, uint3 part : SV_GroupThreadID, uint one : SV_GroupIndex) {
    uint w, h;
    radiance.GetDimensions(w, h);
    if (w == 0 || h == 0) return;
    uint cell = at.y * CX + at.x;
    float4 place_sum = 0;
    float2 spots = float2(CX, CY) * 15.0 / float2(w, h);
    uint x = part.x, y = part.y;
    uint2 a = (uint2(at.x * 5 + x, at.y * 5 + y) * uint2(w, h)) / uint2(CX * 5, CY * 5);
    uint2 b = max((uint2(at.x * 5 + x + 1, at.y * 5 + y + 1) * uint2(w, h)) / uint2(CX * 5, CY * 5), a + 1);
    float2 first = float2(at.x * 5 + x, at.y * 5 + y) * 3.0;
    uint from = DEPTHS + cell * 75 + (y * 5 + x) * 3;
    float3x3 away = float3x3(cells[from].xyz, cells[from + 1].xyz, cells[from + 2].xyz);
    float3 place = 0, whole = 0;
    float room = max(dot(cells[CELLS].rgb, LUMA), cells[WHOLE].w);
    float held = cells[CELLS].a > 0.0 ? clamp(LAMP_MOST * room, 1e-3, 6.0) : 6.0;
    // Stride by 2 in very large (>1080p) radiance buffers to keep keep() sub-0.05ms on Turing.
    uint stride = (w > 1920) ? 2u : 1u;
    uint samples = 0u;
    for (uint ty = a.y; ty < b.y; ty += stride) {
        float down = (float(ty) + 0.5) * spots.y - first.y;
        float3 row = down < 1.0 ? away[0] : down < 2.0 ? away[1] : away[2];
        for (uint tx = a.x; tx < b.x; tx += stride) {
            float3 t = max(radiance[uint2(tx, ty)], 0.0);
            t = (any(isnan(t)) || any(isinf(t))) ? 0.0 : t;
            // Soft-cap sunlit window/doorway spikes at 6.0 so glancing outside never floods indoors.
            t /= max(1.0, dot(t, LUMA) / 6.0);
            whole += t;
            t /= max(1.0, dot(t, LUMA) / held);
            place += t;
            float across = (float(tx) + 0.5) * spots.x - first.x;
            float lit = dot(t, LUMA) + 1e-6;
            place_sum += lit * float4(tx, ty, 1.0, across < 1.0 ? row.x : across < 2.0 ? row.y : row.z);
            samples += 1u;
        }
    }
    float own = 1.0 / float(max(samples, 1u));
    part_light[one] = place * own;
    part_whole[one] = whole * own;
    part_place[one] = place_sum;
    GroupMemoryBarrierWithGroupSync();
    if (one != 0) return;
    float3 sum = 0, whole_sum = 0;
    place_sum = 0;
    [unroll]
    for (uint i = 0; i < 25; i++) {
        sum += part_light[i];
        whole_sum += part_whole[i];
        place_sum += part_place[i];
    }
    cells[WHOLE + 1 + cell] = float4(whole_sum / 25.0, 1.0);
    float4 was = cells[cell];
    float3 now = sum / 25.0;
    cells[cell] = float4(was.a > 0.0 && all(isfinite(was.rgb)) ? lerp(was.rgb, now, KEEP_NEW) : now, 1.0);
    float2 ndc = (place_sum.xy + 0.5 * place_sum.z) * 2.0 / float2(w, h) - place_sum.z;
    place_sum.xy = float2(ndc.x * tan_y * float(w) / float(h), -ndc.y * tan_y);
    float4 before = cells[WHERE + cell];
    if (was.a > 0.0 && before.w > 0.0 && all(isfinite(before))) place_sum = lerp(before, place_sum, KEEP_NEW);
    cells[WHERE + cell] = place_sum;
    float3 p = place_sum.xyz / max(place_sum.w, 1e-12);
    cells[CELLS + 1 + cell] = float4(p, p.z * p.z);
}

groupshared float3 column[CX];
groupshared float3 column_whole[CX];

[numthreads(CX, 1, 1)]
void mean(uint one : SV_GroupIndex) {
    float3 sum = 0, whole = 0;
    for (uint i = one; i < CELLS; i += CX) {
        sum += cells[i].rgb;
        whole += cells[WHOLE + 1 + i].rgb;
    }
    column[one] = sum;
    column_whole[one] = whole;
    GroupMemoryBarrierWithGroupSync();
    if (one != 0) return;
    for (uint c = 1; c < CX; c++) {
        sum += column[c];
        whole += column_whole[c];
    }
    float4 was = cells[CELLS];
    float3 now = sum / float(CELLS);
    // Adapt smoothly (~0.3-0.5s) when entering indoors or turning away from sunlit windows,
    // without hanging bright for 5+ seconds.
    float rate = dot(now, LUMA) < dot(was.rgb, LUMA) ? 0.18 : 0.08;
    cells[CELLS] = float4(was.a > 0.0 ? lerp(was.rgb, now, rate) : now, 1.0);
    cells[WHOLE] = float4(was.a > 0.0 ? lerp(cells[WHOLE].rgb, whole / float(CELLS), rate) : whole / float(CELLS), dot(now, LUMA));
}
#endif

#if defined(PART_PLACE) || defined(PART_GATHER) || defined(PART_RAISE_U32) || defined(PART_RAISE_F4)
Texture2D<float> depth : register(t0);
RWStructuredBuffer<float4> cells : register(u1);

float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = min(near_plane / max(d, 1e-7), 1000.0);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);
}
#endif

#ifdef PART_PLACE
RWStructuredBuffer<float4> points : register(u2);

[numthreads(8, 6, 1)]
void place(uint3 at : SV_DispatchThreadID) {
    if (at.x >= CX || at.y >= CY) return;
    if (all(at.xy == 0)) points[MORE] = 0;
    float2 size = float2(width, height);
    uint cell = at.y * CX + at.x;
    for (uint i = 0; i < 75; i++) {
        uint2 first = uint2(i / 3 % 5 * 3, i / 15 * 3 + i % 3);
        float3 d;
        [unroll]
        for (uint j = 0; j < 3; j++) {
            float2 in_cell = (float2(first.x + j, first.y) + 0.5) / 15.0;
            int2 q = int2((float2(at.xy) + in_cell) * size / float2(CX, CY));
            d[j] = depth.Load(int3(clamp(q, int2(0, 0), int2(size) - 1), 0));
        }
        cells[DEPTHS + cell * 75 + i] = float4(max(max(d, 1e-7) / near_plane, 0.001), 0.0);
    }
}
#endif

#ifdef PART_GATHER
RWByteAddressBuffer points : register(u2);
void put(uint at, float4 v) { points.Store4(at * 16, asuint(v)); }

void light_at(float3 p, uint at0) {
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    for (uint i = 0; i < CELLS; i++) {
        float4 c = cells[CELLS + 1 + i];
        float3 L = cells[i].rgb;
        float3 d = c.xyz - p;
        float dd = dot(d, d);
        float w = c.w / (dd + r2);
        float3 dir = d / sqrt(dd + 0.25 * r2);
        whole += w;
        toward += w * dir;
        light += w * L;
        red += w * L.r * dir;
        green += w * L.g * dir;
        blue += w * L.b * dir;
    }
    whole = max(whole, 1e-6);
    light /= whole;
    toward /= whole;
    put(at0,     float4(red   / whole - light.r * toward, light.r));
    put(at0 + 1, float4(green / whole - light.g * toward, light.g));
    put(at0 + 2, float4(blue  / whole - light.b * toward, light.b));
}

[numthreads(32, 1, 1)]
void gather(uint3 at : SV_DispatchThreadID) {
    if (at.x >= PX || at.y >= PY) return;
    if (cells[CELLS].a == 0.0) return;
    float2 size = float2(width, height);
    uint point_at = at.y * PX + at.x;
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(PX, PY)), size);
    light_at(p, point_at * 3);

    // 4x4 tile depth scan (2.25x faster than 6x6 while cleanly splitting doorframes/railings).
    float3 nearest = p, farthest = p;
    float bend = 0.0;
    float before[8];
    float3 tile[16];
    [unroll]
    for (uint i = 0; i < 16; i++) {
        float2 in_tile = (float2(i & 3, i >> 2) + 0.5) * 0.25;
        float3 o = seen(int2((float2(at.xy) + in_tile) * size / float2(PX, PY)), size);
        tile[i] = o;
        if (o.z < nearest.z) nearest = o;
        if (o.z > farthest.z) farthest = o;
        float d = p.z / max(o.z, 1e-4);
        if (i < 8) before[i] = d;
        else bend = max(bend, abs(before[15 - i] + d - 2.0));
    }
    float apart = bend > 0.03 ? 1.02 : 1.1;
    float3 others = float3(
        nearest.z * apart < p.z ? nearest.z : 0.0,
        farthest.z > p.z * apart ? farthest.z : 0.0,
        0.0
    );
    float3 between = p;
    float most_apart = apart;
    [unroll]
    for (uint j = 0; j < 16; j++) {
        float z = tile[j].z;
        float off = min(max(z, p.z) / max(min(z, p.z), 1e-4), min(z / max(nearest.z, 1e-4), farthest.z / max(z, 1e-4)));
        if (off > most_apart) {
            most_apart = off;
            between = tile[j];
            others.z = z;
        }
    }
    uint slot;
    if (others.x > 0.0) {
        points.InterlockedAdd(MORE * 16, 1, slot);
        if (slot < 3 * POINTS) {
            points.Store4((MORE + 1 + slot) * 16, uint4(asuint(nearest), OTHERS + point_at * 3));
        }
    }
    if (others.y > 0.0) {
        points.InterlockedAdd(MORE * 16, 1, slot);
        if (slot < 3 * POINTS) {
            points.Store4((MORE + 1 + slot) * 16, uint4(asuint(farthest), OTHERS + (POINTS + point_at) * 3));
        }
    }
    if (others.z > 0.0) {
        points.InterlockedAdd(MORE * 16, 1, slot);
        if (slot < 3 * POINTS) {
            points.Store4((MORE + 1 + slot) * 16, uint4(asuint(between), OTHERS + (2 * POINTS + point_at) * 3));
        }
    }
    put(OTHER_Z + point_at, float4(p.z, others));
    if (point_at == 0) put(POINTS_READY, float4(1, 0, 0, 0));
}

[numthreads(32, 1, 1)]
void gather_more(uint3 at : SV_DispatchThreadID) {
    uint count = min(points.Load(MORE * 16), 3 * POINTS);
    for (uint i = at.x; i < count; i += POINTS) {
        uint4 one = points.Load4((MORE + 1 + i) * 16);
        light_at(asfloat(one.xyz), one.w);
    }
}
#endif

#if defined(PART_RAISE_U32) || defined(PART_RAISE_F4)
Texture2D<uint2> stencil_tex : register(t1);
#ifdef PART_RAISE_U32
RWTexture2D<uint> light_u32 : register(u0);
#else
RWTexture2D<float4> light_f4 : register(u0);
#endif
RWStructuredBuffer<float4> points : register(u2);
RWTexture2D<float4> spec_always : register(u3);
RWTexture2D<float4> spec2_f4    : register(u4);
RWTexture2D<float4> trans_f4    : register(u5);
RWTexture2D<uint>   spec2_u32   : register(u6);
RWTexture2D<uint>   trans_u32   : register(u7);

float3 evenly() {
    return max(cells[WHOLE].rgb - cells[CELLS].rgb, 0.0) * 0.15;
}

uint pack_rgb9e5(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}

float3 unpack_rgb9e5(uint w) {
    int e = int(w >> 27u) - 24;
    float sc = exp2(float(e));
    return float3(float(w & 511u), float((w >> 9u) & 511u), float((w >> 18u) & 511u)) * sc;
}

float at_depth(float z, float at) {
    float off = abs(z - at) / max(at, 1e-4);
    return 1.0 / ((0.02 + off) * (1.0 + 100.0 * off * off));
}

[numthreads(8, 8, 1)]
void raise(uint3 at : SV_DispatchThreadID) {
    if (at.x >= width || at.y >= height) return;
    // Hybrid gate: outdoor pixels stay 100% untouched (Buri outdoor diffuse + SSR).
    uint2 st = uint2((at.x * st_width) / max(width, 1u), (at.y * st_height) / max(height, 1u));
    uint mask_bits = stencil_tex.Load(int3(st, 0)).g;
    if ((mask_bits & 8u) == 0u) return;

    if (cells[CELLS].a == 0.0 || points[POINTS_READY].x == 0.0) return;

    int2 p = int2(at.xy);
    float raw_d = depth.Load(int3(p, 0));
    if (raw_d <= 1e-6) return;

    float2 size = float2(width, height);
    float3 c = seen(p, size);
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;

    // 8-tap golden-angle screen-space crease AO (33% faster than 12-tap, interior-only).
    float open = 1.0;
    float px = min(radius * size.y / (2.0 * tan_y * c.z), 96.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    if (strength > 0.0 && px >= 1.5 && c.z < 400.0) {
        float sum = 0.0;
        const int N = 8;
        [unroll]
        for (int i = 0; i < N; i++) {
            float a = i * 2.399963 + noise * 6.2831853;
            float2 o = float2(cos(a), sin(a)) * (sqrt((i + 0.5) / N) * px);
            float3 v = seen(p + int2(round(o)), size) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - 0.004 * c.z - 0.005;
            sum += max(over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (radius * radius));
        }
        open = saturate(1.0 - strength * 2.0 * sum / float(N));
    }

    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5 + (noise - 0.5) * 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float wsum = 0;
    [unroll]
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float4 zs = points[OTHER_Z + q.y * PX + q.x];
        float2 b = float2((k & 1) != 0 ? f.x : 1.0 - f.x, (k >> 1) != 0 ? f.y : 1.0 - f.y);
        float w = (b.x * b.y + 1e-3) * at_depth(zs.x, c.z);
        uint at0 = (q.y * PX + q.x) * 3;
        sr += w * points[at0];
        sg += w * points[at0 + 1];
        sb += w * points[at0 + 2];
        wsum += w;
        float3 others = zs.yzw;
        [unroll]
        for (uint j = 0; j < 3; j++) {
            if (others[j] <= 0.0) continue;
            uint at1 = OTHERS + j * POINTS * 3 + at0;
            w = (b.x * b.y + 1e-3) * at_depth(others[j], c.z);
            sr += w * points[at1];
            sg += w * points[at1 + 1];
            sb += w * points[at1 + 2];
            wsum += w;
        }
    }
    wsum = max(wsum, 1e-6);
    float3 all = float3(sr.w, sg.w, sb.w) / wsum;
    float3 found = all + 1.2 * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / wsum;
    found = clamp(found, 0.2 * all, 2.5 * all);
    found = (lerp(found, cells[CELLS].rgb, MEAN_SHARE) + evenly()) * level * open;
    found = (any(isnan(found)) || any(isinf(found))) ? 0.0 : max(found, 0.0);

#ifdef PART_RAISE_U32
    float3 old_diff = unpack_rgb9e5(light_u32[p]);
    light_u32[p] = pack_rgb9e5(found);
#else
    float4 cur = light_f4[p];
    float3 old_diff = max(cur.rgb, 0.0);
    light_f4[p] = float4(found, cur.a);
#endif

    // Synchronize 34fb51b8's interior specular outputs (`outSpecAlways`, `outSpec2`,
    // `outSpecTrans`) with `found`. Before `raise` runs, 34fb51b8 computes `noRtSpec` from its
    // temporal blend of `curDiff` (2dc364df) vs `prevDiff` (last frame's SH GI `found`). On
    // newly-disoccluded pixels (behind moving characters and along moving screen edges),
    // `diffFinal` starts at `curDiff` and decays over 4-5 frames toward `found`, leaving stepped
    // white specular silhouette trails and screen-edge bands unless specular is synced here.
    if ((spec_flags & 1u) != 0u) {
        float3 old_spec = spec_always[p].rgb;
        old_spec = (any(isnan(old_spec)) || any(isinf(old_spec))) ? 0.0 : max(old_spec, 0.0);
        old_diff = (any(isnan(old_diff)) || any(isinf(old_diff))) ? 0.0 : max(old_diff, 0.0);
        float old_dl = dot(old_diff, LUMA);
        float old_sl = dot(old_spec, LUMA);
        // Recover 34fb51b8's temporally-invariant interior `envBand * specGain` factor
        // (~0.19..0.72) where old_diff is well-conditioned; smoothly blend to neutral indoor
        // specular when old_diff is near zero (e.g. deep dark rooms on disocclusion frame 1).
        float  k_luma = clamp(old_sl / max(old_dl, 1e-6), 0.18, 0.78);
        float3 k_fallback = float3(0.52, 0.49, 0.45);
        float3 k_ch = float3(
            old_diff.r > old_dl * 0.15 ? clamp(old_spec.r / max(old_diff.r, 1e-6), 0.18, 0.78) : k_luma * 1.04,
            old_diff.g > old_dl * 0.15 ? clamp(old_spec.g / max(old_diff.g, 1e-6), 0.18, 0.78) : k_luma * 0.99,
            old_diff.b > old_dl * 0.15 ? clamp(old_spec.b / max(old_diff.b, 1e-6), 0.18, 0.78) : k_luma * 0.92
        );
        float  valid_t = smoothstep(1e-5, 2e-4, old_dl);
        float3 spec_k  = lerp(k_fallback, k_ch, valid_t);
        float3 new_spec = found * spec_k;
        float  f_luma  = dot(found, LUMA);
        float  ns_luma = dot(new_spec, LUMA);
        float  ns_max  = max(f_luma * 1.05, 0.002);
        if (ns_luma > ns_max) new_spec *= (ns_max / ns_luma);
        new_spec = (any(isnan(new_spec)) || any(isinf(new_spec))) ? 0.0 : max(new_spec, 0.0);

        spec_always[p] = float4(new_spec, 0.0);
        if ((spec_flags & 2u) != 0u) {
            if ((spec_flags & 8u) != 0u) {
                spec2_u32[p] = pack_rgb9e5(new_spec);
            } else if ((spec_flags & 4u) != 0u) {
                spec2_f4[p] = asfloat(pack_rgb9e5(new_spec)).xxxx;
            } else {
                spec2_f4[p] = float4(new_spec, 0.0);
            }
        }
        if ((spec_flags & 16u) != 0u) {
            if ((spec_flags & 64u) != 0u) {
                trans_u32[p] = pack_rgb9e5(new_spec);
            } else if ((spec_flags & 32u) != 0u) {
                trans_f4[p] = asfloat(pack_rgb9e5(new_spec)).xxxx;
            } else {
                trans_f4[p] = float4(new_spec, 0.0);
            }
        }
    }
}
#endif
"#;

/// Light records compute shader: floors dark indoor 56-byte SH light records to `cells[WHOLE]`
/// so phone screens and indoor UI/character probes remain cleanly lit.
const RECORDS_HLSL: &str = r#"
#define CX 32
#define CY 18
#define CELLS (CX * CY)
#define WHOLE (78 * CELLS + 1)

cbuffer Set : register(b0) {
    float level;
    uint  count;
    uint  pad0;
    uint  pad1;
};

RWByteAddressBuffer records : register(u0);
RWStructuredBuffer<float4> cells : register(u1);

[numthreads(32, 1, 1)]
void raise_records(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    float3 room = cells[WHOLE].rgb;
    if (cells[CELLS].a == 0.0 || any(isnan(room)) || any(isinf(room))) return;
    float3 least = min(max(room, 0.0) * level * 3.5449077, 65000.0);
    uint2 was = records.Load2(id.x * 56);
    float3 mean = float3(f16tof32(was.x), f16tof32(was.x >> 16), f16tof32(was.y));
    mean = float3(isnan(mean.x) ? 0.0 : mean.x, isnan(mean.y) ? 0.0 : mean.y, isnan(mean.z) ? 0.0 : mean.z);
    uint3 now = f32tof16(max(mean, least));
    records.Store2(id.x * 56, uint2(now.x | (now.y << 16), now.z | (was.y & 0xffff0000)));
}
"#;

/// Mirror ambient VS+PS: adds the room's SH ambient light into mirror render targets right
/// before the mirror sky draw so indoor mirrors are never pitch black.
const MIRROR_HLSL: &str = r#"
#define CX 32
#define CY 18
#define CELLS (CX * CY)
#define PX 120
#define PY 68
#define POINTS_READY (PX * PY * 3)

cbuffer Set : register(b0) {
    float level;
    float decode;
    float pad0;
    float pad1;
};

Texture2D<float4> colour : register(t0);
RWStructuredBuffer<float4> cells : register(u1);
RWStructuredBuffer<float4> points : register(u2);

struct Corner {
    float4 at : SV_Position;
    nointerpolation float3 around : AROUND;
};

Corner corner(uint i : SV_VertexID) {
    Corner c;
    c.at = float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
    float4 room = cells[CELLS];
    if (room.a == 0.0) {
        c.around = 0.0;
        return c;
    }
    float3 mean = (any(isnan(room.rgb)) || any(isinf(room.rgb))) ? 0.0 : max(room.rgb, 0.0);
    if (points[POINTS_READY].x == 0.0) {
        c.around = mean * level;
        return c;
    }
    float3 sum = 0.0;
    [loop]
    for (uint y = 0; y < 8; y++) {
        [loop]
        for (uint x = 0; x < 12; x++) {
            uint py = min(y * 8 + 4, PY - 1);
            uint px = min(x * 10 + 5, PX - 1);
            uint at0 = (py * PX + px) * 3;
            float3 l = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
            sum += (any(isnan(l)) || any(isinf(l))) ? 0.0 : max(l, 0.0);
        }
    }
    c.around = lerp(sum / 96.0, mean, 0.25) * level;
    return c;
}

float4 mirror_ps(Corner at) : SV_Target {
    float3 c = max(colour.Load(int3(int2(at.at.xy), 0)).rgb, 0.0);
    if (decode > 0.0) c = pow(c, 2.2);
    return float4(c * at.around, 0.0);
}
"#;

fn compile_hlsl(source: &str, entry: windows::core::PCSTR, target: windows::core::PCSTR, tag: &str) -> Option<Vec<u8>> {
    let mut blob = None;
    let mut err = None;
    // SAFETY: valid UTF-8 ASCII source buffer, valid C-string entry/target.
    let hr = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            None,
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut blob,
            Some(&mut err),
        )
    };
    if let Err(e) = hr {
        let msg = err
            .map(|b| unsafe {
                std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())
            })
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .unwrap_or_default();
        tracing::warn!(%e, msg = %msg.trim(), "no_rt_ambient({tag}): D3DCompile failed");
        return None;
    }
    let blob = blob?;
    // SAFETY: D3DCompile returned a valid ID3DBlob.
    let bytes = unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec()
    };
    Some(bytes)
}

fn make_root_sig(device: &ID3D12Device, params: &[D3D12_ROOT_PARAMETER], tag: &str) -> Option<ID3D12RootSignature> {
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        NumStaticSamplers: 0,
        pStaticSamplers: std::ptr::null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    let mut sig = None;
    let mut err = None;
    // SAFETY: valid root signature descriptor.
    if let Err(e) = unsafe { D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut sig, Some(&mut err)) } {
        tracing::warn!(%e, "no_rt_ambient({tag}): D3D12SerializeRootSignature failed");
        return None;
    }
    let sig = sig?;
    // SAFETY: valid serialized root signature blob.
    unsafe {
        device.CreateRootSignature(
            0,
            std::slice::from_raw_parts(sig.GetBufferPointer().cast::<u8>(), sig.GetBufferSize()),
        )
    }
    .inspect_err(|e| tracing::warn!(%e, "no_rt_ambient({tag}): CreateRootSignature failed"))
    .ok()
}

fn make_compute_pso(device: &ID3D12Device, root: &ID3D12RootSignature, code: &[u8], tag: &str) -> Option<ID3D12PipelineState> {
    // SAFETY: root and bytecode remain alive through CreateComputePipelineState.
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        },
        ..Default::default()
    };
    let res = unsafe { device.CreateComputePipelineState(&desc) };
    // SAFETY: release the ManuallyDrop clone now that CreateComputePipelineState returned.
    unsafe {
        let mut d = desc;
        std::mem::ManuallyDrop::drop(&mut d.pRootSignature);
    }
    res.inspect_err(|e| tracing::warn!(%e, "no_rt_ambient({tag}): CreateComputePipelineState failed"))
        .ok()
}

fn make_uav_buffer(device: &ID3D12Device, bytes: u64, tag: &str) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT(0),
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain committed DEFAULT UAV buffer allocation (zero-initialized by D3D12).
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            None,
            &mut out,
        )
    }
    .inspect_err(|e| tracing::warn!(%e, bytes, "no_rt_ambient({tag}): CreateCommittedResource failed"))
    .ok()?;
    out
}

fn make_dummy_uav_tex2d(device: &ID3D12Device, format: DXGI_FORMAT, tag: &str) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 1,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain committed 1x1 DEFAULT UAV texture allocation.
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            None,
            &mut out,
        )
    }
    .inspect_err(|e| tracing::warn!(%e, "no_rt_ambient({tag}): CreateCommittedResource(dummy) failed"))
    .ok()?;
    out
}

struct Pipelines {
    rs_keep: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    rs_depth: ID3D12RootSignature,
    rs_raise: ID3D12RootSignature,
    place: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    gather_more: ID3D12PipelineState,
    raise_u32: ID3D12PipelineState,
    raise_f4: ID3D12PipelineState,
    rs_records: ID3D12RootSignature,
    records: ID3D12PipelineState,
    rs_mirror: ID3D12RootSignature,
    mirror_vs: Vec<u8>,
    mirror_ps: Vec<u8>,
    mirror_psos: Mutex<Vec<(i32, Option<ID3D12PipelineState>)>>,
    mirror_heap: ID3D12DescriptorHeap,
    mirror_cpu: usize,
    mirror_gpu: u64,
    mirror_step: u32,
    mirror_next: AtomicU32,
    cells: ID3D12Resource,
    points: ID3D12Resource,
    dummy_f4: ID3D12Resource,
    dummy_u32: ID3D12Resource,
}

// SAFETY: D3D12 objects are free-threaded; mutable state is behind Mutex / atomics.
unsafe impl Send for Pipelines {}
unsafe impl Sync for Pipelines {}

fn pipelines() -> Option<&'static Pipelines> {
    static STATE: OnceLock<Option<Pipelines>> = OnceLock::new();
    STATE
        .get_or_init(|| {
            let host = host()?;
            let dev = &host.device;

            let range_t0 = D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            };
            let range_t1 = D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 1,
                BaseShaderRegister: 1,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            };
            let mk_uav_range = |reg| D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 1,
                BaseShaderRegister: reg,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            };
            let range_u0 = mk_uav_range(0);
            let range_u3 = mk_uav_range(3);
            let range_u4 = mk_uav_range(4);
            let range_u5 = mk_uav_range(5);
            let range_u6 = mk_uav_range(6);
            let range_u7 = mk_uav_range(7);
            let consts = |n: u32| D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: n },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            };
            let table = |r: &D3D12_DESCRIPTOR_RANGE| D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: r },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            };
            let root_uav = |reg: u32| D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: reg, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            };

            let rs_keep = make_root_sig(dev, &[consts(12), table(&range_u0), root_uav(1)], "keep")?;
            let rs_depth = make_root_sig(
                dev,
                &[consts(12), table(&range_t0), table(&range_t1), table(&range_u0), root_uav(1), root_uav(2)],
                "depth",
            )?;
            let rs_raise = make_root_sig(
                dev,
                &[
                    consts(12),
                    table(&range_t0),
                    table(&range_t1),
                    table(&range_u0),
                    root_uav(1),
                    root_uav(2),
                    table(&range_u3),
                    table(&range_u4),
                    table(&range_u5),
                    table(&range_u6),
                    table(&range_u7),
                ],
                "raise",
            )?;
            let rs_records = make_root_sig(dev, &[consts(4), root_uav(0), root_uav(1)], "records")?;
            let rs_mirror = make_root_sig(dev, &[consts(4), table(&range_t0), root_uav(1), root_uav(2)], "mirror")?;

            let keep_src = format!("#define PART_KEEP\n{SH_GI_HLSL}");
            let place_src = format!("#define PART_PLACE\n{SH_GI_HLSL}");
            let gather_src = format!("#define PART_GATHER\n{SH_GI_HLSL}");
            let raise_u32_src = format!("#define PART_RAISE_U32\n{SH_GI_HLSL}");
            let raise_f4_src = format!("#define PART_RAISE_F4\n{SH_GI_HLSL}");

            let keep_code = compile_hlsl(&keep_src, s!("keep"), s!("cs_5_1"), "keep")?;
            let mean_code = compile_hlsl(&keep_src, s!("mean"), s!("cs_5_1"), "mean")?;
            let place_code = compile_hlsl(&place_src, s!("place"), s!("cs_5_1"), "place")?;
            let gather_code = compile_hlsl(&gather_src, s!("gather"), s!("cs_5_1"), "gather")?;
            let gather_more_code = compile_hlsl(&gather_src, s!("gather_more"), s!("cs_5_1"), "gather_more")?;
            let raise_u32_code = compile_hlsl(&raise_u32_src, s!("raise"), s!("cs_5_1"), "raise_u32")?;
            let raise_f4_code = compile_hlsl(&raise_f4_src, s!("raise"), s!("cs_5_1"), "raise_f4")?;
            let records_code = compile_hlsl(RECORDS_HLSL, s!("raise_records"), s!("cs_5_1"), "records")?;
            let mirror_vs = compile_hlsl(MIRROR_HLSL, s!("corner"), s!("vs_5_1"), "mirror_vs")?;
            let mirror_ps = compile_hlsl(MIRROR_HLSL, s!("mirror_ps"), s!("ps_5_1"), "mirror_ps")?;

            let keep = make_compute_pso(dev, &rs_keep, &keep_code, "keep")?;
            let mean = make_compute_pso(dev, &rs_keep, &mean_code, "mean")?;
            let place = make_compute_pso(dev, &rs_depth, &place_code, "place")?;
            let gather = make_compute_pso(dev, &rs_depth, &gather_code, "gather")?;
            let gather_more = make_compute_pso(dev, &rs_depth, &gather_more_code, "gather_more")?;
            let raise_u32 = make_compute_pso(dev, &rs_raise, &raise_u32_code, "raise_u32")?;
            let raise_f4 = make_compute_pso(dev, &rs_raise, &raise_f4_code, "raise_f4")?;
            let records = make_compute_pso(dev, &rs_records, &records_code, "records")?;

            let cells = make_uav_buffer(dev, CELL_BYTES, "cells")?;
            let points = make_uav_buffer(dev, POINT_BYTES, "points")?;
            let dummy_f4 = make_dummy_uav_tex2d(dev, DXGI_FORMAT_R16G16B16A16_FLOAT, "dummy_f4")?;
            let dummy_u32 = make_dummy_uav_tex2d(dev, DXGI_FORMAT_R32_UINT, "dummy_u32")?;

            let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            // SAFETY: plain shader-visible descriptor heap creation for mirror SRV slots.
            let mirror_heap: ID3D12DescriptorHeap = unsafe {
                dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: MIRROR_SLOTS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
            }
            .inspect_err(|e| tracing::warn!(%e, "no_rt_ambient: CreateDescriptorHeap(mirror) failed"))
            .ok()?;
            // SAFETY: valid heap and device queries.
            let (mirror_cpu, mirror_gpu, mirror_step) = unsafe {
                (
                    mirror_heap.GetCPUDescriptorHandleForHeapStart().ptr,
                    mirror_heap.GetGPUDescriptorHandleForHeapStart().ptr,
                    dev.GetDescriptorHandleIncrementSize(kind),
                )
            };

            tracing::info!(
                cells_kb = CELL_BYTES >> 10,
                points_kb = POINT_BYTES >> 10,
                grid = format_args!("{CX}x{CY}->{PX}x{PY}"),
                "no_rt_ambient: GTX-tuned SH GI + light records + mirror ambient initialized"
            );

            Some(Pipelines {
                rs_keep,
                keep,
                mean,
                rs_depth,
                rs_raise,
                place,
                gather,
                gather_more,
                raise_u32,
                raise_f4,
                rs_records,
                records,
                rs_mirror,
                mirror_vs,
                mirror_ps,
                mirror_psos: Mutex::new(Vec::new()),
                mirror_heap,
                mirror_cpu,
                mirror_gpu,
                mirror_step,
                mirror_next: AtomicU32::new(0),
                cells,
                points,
                dummy_f4,
                dummy_u32,
            })
        })
        .as_ref()
}

impl Pipelines {
    fn mirror_pso(&self, device: &ID3D12Device, format: DXGI_FORMAT) -> Option<ID3D12PipelineState> {
        let mut cache = self.mirror_psos.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, pso)) = cache.iter().find(|(fmt, _)| *fmt == format.0) {
            return pso.clone();
        }
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: true.into(),
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ONE,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ZERO,
            DestBlendAlpha: D3D12_BLEND_ONE,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            RenderTargetWriteMask: 0xf,
            ..Default::default()
        };
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = format;
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(self.rs_mirror.clone())),
            VS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: self.mirror_vs.as_ptr().cast(),
                BytecodeLength: self.mirror_vs.len(),
            },
            PS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: self.mirror_ps.as_ptr().cast(),
                BytecodeLength: self.mirror_ps.len(),
            },
            BlendState: blend,
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: formats,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // SAFETY: valid PSO desc referencing live root signature & bytecode slices.
        let pso = unsafe { device.CreateGraphicsPipelineState(&desc) }
            .inspect_err(|e| tracing::warn!(%e, format = format.0, "no_rt_ambient: CreateGraphicsPipelineState(mirror) failed"))
            .ok();
        // SAFETY: release ManuallyDrop clone.
        unsafe {
            let mut d = desc;
            std::mem::ManuallyDrop::drop(&mut d.pRootSignature);
        }
        cache.push((format.0, pso.clone()));
        pso
    }
}

fn uav_barrier_resource(list: &ID3D12GraphicsCommandList, res: &ID3D12Resource) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
            }),
        },
    };
    // SAFETY: open command list, live UAV resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

fn uav_barrier_global(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    };
    // SAFETY: open command list.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Returns `(dummy_f4, dummy_u32)` 1x1 UAV resources used to fill unbound specular slots
/// on `rs_raise` so D3D12 never sees a null/mismatched UAV descriptor.
pub(crate) fn dummy_uav_resources() -> Option<(ID3D12Resource, ID3D12Resource)> {
    let p = pipelines()?;
    Some((p.dummy_f4.clone(), p.dummy_u32.clone()))
}

fn set_consts(width: u32, height: u32, st_width: u32, st_height: u32, spec_flags: u32) -> [u32; 12] {
    [
        DEFAULT_LEVEL.to_bits(),
        1.0f32.to_bits(),  // crease AO strength
        0.6f32.to_bits(),  // crease AO radius (metres)
        0.1f32.to_bits(),  // near plane
        0.45f32.to_bits(), // tan_y
        0.04f32.to_bits(), // temporal follow rate
        width,
        height,
        st_width,
        st_height,
        spec_flags,
        0,
    ]
}

/// Runs `keep` + `mean` right after `Role::Radiance` (`e6d8226a6870f577`) on the already-bound
/// shader-visible descriptor heap. Returns true if recorded.
pub(crate) fn apply_radiance(
    list: &HostList,
    radiance_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
    size: [u32; 2],
) -> bool {
    if !on() || size[0] == 0 || size[1] == 0 {
        return false;
    }
    let Some(p) = pipelines() else { return false };
    let words = set_consts(size[0], size[1], size[0], size[1], 0);
    let l = &list.list;
    list.keep(&p.cells);
    // SAFETY: open command list, valid descriptors on active heap, live DEFAULT UAV buffers.
    unsafe {
        let cells_va = p.cells.GetGPUVirtualAddress();
        uav_barrier_global(l);
        l.SetComputeRootSignature(&p.rs_keep);
        l.SetComputeRoot32BitConstants(0, 12, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, radiance_uav);
        l.SetComputeRootUnorderedAccessView(2, cells_va);
        l.SetPipelineState(&p.keep);
        l.Dispatch(CX, CY, 1);
        uav_barrier_resource(l, &p.cells);
        l.SetPipelineState(&p.mean);
        l.Dispatch(1, 1, 1);
        uav_barrier_resource(l, &p.cells);
    }
    if !RADIANCE_READY.swap(true, Relaxed) {
        tracing::info!(
            size = ?size,
            grid = format_args!("{CX}x{CY}"),
            "no_rt_ambient: Radiance SH cell capture active (keep + mean)"
        );
    }
    true
}

/// Views bound on the title's already-active shader-visible descriptor heap for `Role::Resolve`.
pub(crate) struct ResolveViews {
    pub(crate) depth_srv: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) stencil_srv: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) light_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) spec_always_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) spec2_f4_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) trans_f4_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) spec2_u32_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) trans_u32_uav: D3D12_GPU_DESCRIPTOR_HANDLE,
    pub(crate) size: [u32; 2],
    pub(crate) stencil_size: [u32; 2],
    /// `true` when `light_uav` is `DXGI_FORMAT_R32_UINT` (packed RGB9E5); `false` for unpacked float.
    pub(crate) is_u32: bool,
    /// `true` when `stencil_srv` came directly from `34fb51b8`'s own `gbufMatTex` binding.
    pub(crate) direct_stencil: bool,
    /// Bitmask of `SPEC_FLAG_*` describing which `34fb51b8` specular UAVs to sync with `found`.
    pub(crate) spec_flags: u32,
}

/// Runs `place` + `gather` + `gather_more` + interior-gated `raise` right after any
/// `Role::Resolve` dispatch (`34fb51b8a0312e82` and siblings). Returns true if recorded.
pub(crate) fn apply_resolve(list: &HostList, v: &ResolveViews) -> bool {
    if !on() || v.size[0] == 0 || v.size[1] == 0 || v.stencil_size[0] == 0 || v.stencil_size[1] == 0 {
        return false;
    }
    let Some(p) = pipelines() else { return false };
    let words = set_consts(v.size[0], v.size[1], v.stencil_size[0], v.stencil_size[1], v.spec_flags);
    let l = &list.list;
    list.keep(&p.cells);
    list.keep(&p.points);
    list.keep(&p.dummy_f4);
    list.keep(&p.dummy_u32);
    // SAFETY: open command list, valid descriptors on active heap, live DEFAULT UAV buffers.
    unsafe {
        let cells_va = p.cells.GetGPUVirtualAddress();
        let points_va = p.points.GetGPUVirtualAddress();
        uav_barrier_global(l);
        l.SetComputeRootSignature(&p.rs_depth);
        l.SetComputeRoot32BitConstants(0, 12, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, v.depth_srv);
        l.SetComputeRootDescriptorTable(2, v.stencil_srv);
        l.SetComputeRootDescriptorTable(3, v.light_uav);
        l.SetComputeRootUnorderedAccessView(4, cells_va);
        l.SetComputeRootUnorderedAccessView(5, points_va);

        l.SetPipelineState(&p.place);
        l.Dispatch(CX.div_ceil(8), CY.div_ceil(6), 1);
        uav_barrier_resource(l, &p.points);
        uav_barrier_resource(l, &p.cells);

        l.SetPipelineState(&p.gather);
        l.Dispatch(PX.div_ceil(32), PY, 1);
        uav_barrier_resource(l, &p.points);

        l.SetPipelineState(&p.gather_more);
        l.Dispatch((PX * PY).div_ceil(32), 1, 1);
        uav_barrier_resource(l, &p.points);

        l.SetComputeRootSignature(&p.rs_raise);
        l.SetComputeRoot32BitConstants(0, 12, words.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, v.depth_srv);
        l.SetComputeRootDescriptorTable(2, v.stencil_srv);
        l.SetComputeRootDescriptorTable(3, v.light_uav);
        l.SetComputeRootUnorderedAccessView(4, cells_va);
        l.SetComputeRootUnorderedAccessView(5, points_va);
        l.SetComputeRootDescriptorTable(6, v.spec_always_uav);
        l.SetComputeRootDescriptorTable(7, v.spec2_f4_uav);
        l.SetComputeRootDescriptorTable(8, v.trans_f4_uav);
        l.SetComputeRootDescriptorTable(9, v.spec2_u32_uav);
        l.SetComputeRootDescriptorTable(10, v.trans_u32_uav);

        let raise_pso = if v.is_u32 { &p.raise_u32 } else { &p.raise_f4 };
        l.SetPipelineState(raise_pso);
        l.Dispatch(v.size[0].div_ceil(8), v.size[1].div_ceil(8), 1);
        uav_barrier_global(l);
    }
    static LOGGED: AtomicBool = AtomicBool::new(false);
    if !LOGGED.swap(true, Relaxed) {
        tracing::info!(
            size = ?v.size,
            stencil = ?v.stencil_size,
            is_u32 = v.is_u32,
            direct_stencil = v.direct_stencil,
            spec_flags = format_args!("{:#x}", v.spec_flags),
            "no_rt_ambient: GTX-tuned interior SH GI + specular sync active on Role::Resolve"
        );
    }
    true
}

/// Raises dark indoor 56-byte SH light records (`b957ea3d24638c72`) to the room's unclamped
/// temporal mean (`cells[WHOLE]`) so phone screens and indoor UI probes stay readable.
#[allow(dead_code)]
pub(crate) fn apply_light_records(list: &HostList, view: &View, filled: u32) -> bool {
    if !on() || filled == 0 || !radiance_ready() {
        return false;
    }
    let Ok(Some((copy, at, bytes))) = crate::descriptor::host::try_buffer_copy(view) else {
        return false;
    };
    let max_records = u32::try_from(bytes / RECORD_BYTES).unwrap_or(u32::MAX);
    let count = filled.min(max_records);
    if count == 0
        || copy.host_shape().1.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0
        || copy.offset_in(at).is_none()
        || copy.left(at) < u64::from(count) * RECORD_BYTES
    {
        return false;
    }
    let Some(p) = pipelines() else { return false };
    let words = [
        (DEFAULT_LEVEL * DEFAULT_RECORDS_MULT).to_bits(),
        count,
        0,
        0,
    ];
    let l = &list.list;
    list.keep(&p.cells);
    // SAFETY: open command list, live UAV buffer copy and cells buffer.
    unsafe {
        let cells_va = p.cells.GetGPUVirtualAddress();
        uav_barrier_global(l);
        l.SetComputeRootSignature(&p.rs_records);
        l.SetPipelineState(&p.records);
        l.SetComputeRoot32BitConstants(0, 4, words.as_ptr().cast(), 0);
        l.SetComputeRootUnorderedAccessView(1, copy.gpu(at));
        l.SetComputeRootUnorderedAccessView(2, cells_va);
        l.Dispatch(count.div_ceil(32), 1, 1);
        uav_barrier_global(l);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if LOGGED.fetch_add(1, Relaxed) == 0 {
        tracing::info!(count, "no_rt_ambient: indoor SH light-record floor active (phone screens)");
    }
    true
}

/// Colour texture observed on a mirror view's material-mask pixel draw.
#[derive(Clone, Copy)]
pub(crate) struct MirrorColour {
    pub(crate) resource: usize,
    frame: u64,
    pub(crate) list: u64,
}

static MIRROR_COLOUR: Mutex<Option<MirrorColour>> = Mutex::new(None);

pub(crate) fn note_mirror_colour(resource: usize, list_id: u64) {
    let noted = MirrorColour {
        resource,
        frame: crate::frame::current(),
        list: list_id,
    };
    *MIRROR_COLOUR.lock().unwrap_or_else(|e| e.into_inner()) = Some(noted);
}

pub(crate) fn mirror_colour() -> Option<MirrorColour> {
    let noted = (*MIRROR_COLOUR.lock().unwrap_or_else(|e| e.into_inner()))?;
    (noted.resource != 0 && noted.frame == crate::frame::current()).then_some(noted)
}

/// Adds the room's SH ambient light into mirror render target `lit` (times `colour`) within
/// `rect` right before the mirror sky draw. Leaves foreign state on `list` — caller must call
/// `self.after_foreign(list)`.
pub(crate) fn apply_mirror_light(list: &HostList, lit: This, colour: This, rect: RECT) -> bool {
    if !on() || !radiance_ready() {
        return false;
    }
    let (Some(host_dev), Some(p)) = (host(), pipelines()) else { return false };
    let (Some(target), Some(source)) = (
        crate::resource::host_resource(lit),
        crate::resource::host_resource(colour),
    ) else {
        return false;
    };
    // SAFETY: live D3D12 resources.
    let (to, from) = unsafe { (target.GetDesc(), source.GetDesc()) };
    let colour_view = match from.Format.0 {
        27 | 29 => Some((29, 0.0f32)),
        28 => Some((28, 1.0f32)),
        _ => None,
    };
    let Some((view_fmt, decode)) = colour_view.filter(|_| {
        (to.Width, to.Height) == (from.Width, from.Height)
            && to.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
            && from.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
            && to.SampleDesc.Count == 1
            && from.SampleDesc.Count == 1
    }) else {
        return false;
    };
    let Some(pso) = p.mirror_pso(&host_dev.device, to.Format) else { return false };

    let slot = p.mirror_next.fetch_add(1, Relaxed) % MIRROR_SLOTS;
    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT(view_fmt),
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: p.mirror_cpu + (slot * p.mirror_step) as usize,
    };
    let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
        ptr: p.mirror_gpu + u64::from(slot * p.mirror_step),
    };
    let rtv = host_dev.rtv(0, Some(target), None);
    let words = [
        (DEFAULT_LEVEL * DEFAULT_MIRROR_MULT).to_bits(),
        decode.to_bits(),
        0,
        0,
    ];
    list.keep(&p.cells);
    list.keep(&p.points);
    list.keep(&pso);
    let l = &list.list;
    // SAFETY: open command list, valid SRV slot on mirror heap, live RTV/buffers/PSO.
    unsafe {
        host_dev.device.CreateShaderResourceView(source, Some(&srv), cpu);
        l.SetDescriptorHeaps(&[Some(p.mirror_heap.clone())]);
        l.SetGraphicsRootSignature(&p.rs_mirror);
        l.SetPipelineState(&pso);
        l.SetGraphicsRoot32BitConstants(0, 4, words.as_ptr().cast(), 0);
        l.SetGraphicsRootDescriptorTable(1, gpu);
        l.SetGraphicsRootUnorderedAccessView(2, p.cells.GetGPUVirtualAddress());
        l.SetGraphicsRootUnorderedAccessView(3, p.points.GetGPUVirtualAddress());
        l.OMSetRenderTargets(1, Some(&rtv), false, None);
        l.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: to.Width as f32,
            Height: to.Height as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        l.RSSetScissorRects(&[rect]);
        l.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4));
        l.DrawInstanced(3, 1, 0, 0);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if LOGGED.fetch_add(1, Relaxed) == 0 {
        tracing::info!(
            size = ?[to.Width, u64::from(to.Height)],
            format = to.Format.0,
            "no_rt_ambient: indoor mirror SH ambient light active"
        );
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_sh_gi_and_companion_shaders_compile() {
        let keep_src = format!("#define PART_KEEP\n{SH_GI_HLSL}");
        let place_src = format!("#define PART_PLACE\n{SH_GI_HLSL}");
        let gather_src = format!("#define PART_GATHER\n{SH_GI_HLSL}");
        let raise_u32_src = format!("#define PART_RAISE_U32\n{SH_GI_HLSL}");
        let raise_f4_src = format!("#define PART_RAISE_F4\n{SH_GI_HLSL}");

        assert!(compile_hlsl(&keep_src, s!("keep"), s!("cs_5_1"), "test_keep").is_some());
        assert!(compile_hlsl(&keep_src, s!("mean"), s!("cs_5_1"), "test_mean").is_some());
        assert!(compile_hlsl(&place_src, s!("place"), s!("cs_5_1"), "test_place").is_some());
        assert!(compile_hlsl(&gather_src, s!("gather"), s!("cs_5_1"), "test_gather").is_some());
        assert!(compile_hlsl(&gather_src, s!("gather_more"), s!("cs_5_1"), "test_gather_more").is_some());
        assert!(compile_hlsl(&raise_u32_src, s!("raise"), s!("cs_5_1"), "test_raise_u32").is_some());
        assert!(compile_hlsl(&raise_f4_src, s!("raise"), s!("cs_5_1"), "test_raise_f4").is_some());
        assert!(compile_hlsl(RECORDS_HLSL, s!("raise_records"), s!("cs_5_1"), "test_records").is_some());
        assert!(compile_hlsl(MIRROR_HLSL, s!("corner"), s!("vs_5_1"), "test_mirror_vs").is_some());
        assert!(compile_hlsl(MIRROR_HLSL, s!("mirror_ps"), s!("ps_5_1"), "test_mirror_ps").is_some());
    }

    #[test]
    fn spec_sync_flags_and_consts_are_disjoint_and_placed() {
        let all = [
            SPEC_FLAG_HAS_ALWAYS,
            SPEC_FLAG_HAS_SPEC2,
            SPEC_FLAG_SPEC2_PACKED,
            SPEC_FLAG_SPEC2_U32,
            SPEC_FLAG_HAS_TRANS,
            SPEC_FLAG_TRANS_PACKED,
            SPEC_FLAG_TRANS_U32,
        ];
        let mut mask = 0u32;
        for f in all {
            assert_eq!(mask & f, 0, "duplicate spec flag bit {f:#x}");
            mask |= f;
        }
        assert_eq!(mask, 0x7f);
        let words = set_consts(1472, 832, 1472, 832, mask);
        assert_eq!(words[6], 1472);
        assert_eq!(words[7], 832);
        assert_eq!(words[10], 0x7f);
        assert_eq!(words[11], 0);
        // Verify RESOLVE_MAT_SRV matches 34fb51b8 GI_MAT_SRV (tab0 entry 58 = dword 464).
        assert_eq!(RESOLVE_MAT_SRV, (crate::no_rt_ssr::GI_MAT_SRV.0 as u8, crate::no_rt_ssr::GI_MAT_SRV.1 * 8));
    }

    #[test]
    fn buffer_layouts_stay_in_bounds_and_match_records_shader() {
        // Verify cells buffer offsets: WHERE=2*CELLS+1, DEPTHS=3*CELLS+1, WHOLE=78*CELLS+1,
        // last element = WHOLE + CELLS = 79*CELLS + 1 -> total = 79*CELLS + 2 elements.
        let where_off = 2 * CELLS + 1;
        let depths_off = where_off + CELLS;
        let whole_off = depths_off + 75 * CELLS;
        assert_eq!(whole_off, 78 * CELLS + 1);
        assert_eq!((whole_off + 1 + CELLS) * 16, CELL_BYTES);
        assert!(RECORDS_HLSL.contains("#define WHOLE (78 * CELLS + 1)"));

        // Verify points buffer offsets: POINTS_READY=3*POINTS, OTHERS=3*POINTS+1,
        // OTHER_Z=12*POINTS+1, MORE=13*POINTS+1, last queued = MORE+3*POINTS = 16*POINTS+1.
        let ready_off = 3 * POINTS;
        let others_off = ready_off + 1;
        let other_z_off = others_off + 9 * POINTS;
        let more_off = other_z_off + POINTS;
        assert_eq!((more_off + 1 + 3 * POINTS) * 16, POINT_BYTES);
        assert!(CELL_BYTES + POINT_BYTES < (3 << 20), "SH GI buffers must stay under 3 MiB VRAM");
    }

    #[test]
    fn shader_parts_classify_all_known_hashes() {
        assert_eq!(Parts::of("compute", "e6d8226a6870f577", b"").role, Some(Role::Radiance));
        for h in [
            "2fc5d11ece80c884",
            "34fb51b8a0312e82",
            "5053352ac4370ca1",
            "2bed88a03a2f5558",
            "cf76630573822d04",
            "3b4f6eb5edb79848",
        ] {
            assert_eq!(Parts::of("compute", h, b"").role, Some(Role::Resolve), "{h}");
        }
        assert!(Parts::of("compute", "b957ea3d24638c72", b"").records);
        assert_eq!(Parts::of("pixel", "12acf5ee639f2bd7", b"").mirror, Some(MirrorPart::Mask));
        assert_eq!(Parts::of("pixel", "61e9812598bd0254", b"").mirror, Some(MirrorPart::Mask));
        assert_eq!(Parts::of("pixel", "b40b64d97932f31d", b"").mirror, Some(MirrorPart::Sky));
        assert_eq!(Parts::of("compute", "0000000000000000", b"").role, None);
    }
}
