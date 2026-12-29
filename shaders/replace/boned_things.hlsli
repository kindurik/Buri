// Things hung on bones, a group for each piece: 0a2ea81ca59d6510 (one bone a vertex) and 29f7805ffefc2e63 (up to four,
// weighted: FOUR_BONES).
//
// Adapted from a GPL-3.0-or-later port (CREDITS.md). The title's calculation in the translation's order, the same bits. The
// translation waits for one word after the other, fifteen times in a row (twenty with four bones); here all that can be
// asked for at a time is, which leaves seven, and the three sets of places in a texture share one matrix.
//
// With XIAOHU_PACKED_HALVES (`pair-pack/`, README "Pairs that send halves") twenty halves are sent two in a number.
#include "table_words.hlsli"

uint place(uint head, uint vtx) { return ((head >> 3) & 60) * vtx + ((head >> 7) & 33554428u); }
float2 uvOf(uint head, uint2 w, float s) { return (head & 15) == 2 ? asfloat(w) : float2(s * snorm16((int)(w.x << 16) >> 16), s * snorm16((int)w.x >> 16)); }
float unorm10(uint x) { precise const float f = (float)x, g = mad(f, asfloat(0x3a802000u), f * asfloat(0x30802008u)); return x == 1023 ? 1 : g; }
float dot3(float3 a, float3 b) { return mad(a.z, b.z, mad(a.y, b.y, a.x * b.x)); }
float longer(float3 v) { precise const float l = (v.x * v.x + v.y * v.y) + v.z * v.z; return rsqrt(l); }
float3 sized(float3 v) { return v * rsqrt(len2(v)); }      // (No guard for a length of 0, as in the title.)
float3 crossed(float3 t, float3 n, float s) { return mul0(float3(mad(t.y, n.z, -(t.z * n.y)), mad(t.z, n.x, -(t.x * n.z)), mad(t.x, n.y, -(t.y * n.x))), s); }

// The number of a bone in what this thing has loaded: some are left out, and a list says which are there, sixteen to a word.
uint loaded(uint wanted, uint word) {
    const uint bit = 1u << (wanted & 15), group_ = wanted & 4294963200u, there = word & 65535u;
    return (there & bit) != 0 ? ((word >> 16) + countbits(there & (bit - 1)) + 1) | group_ : group_;
}

// The normal and the first direction of the texture, both in one word, in one of two ways.
void directions(uint nw, out float3 N, out float3 T) {
    if ((int)nw < 0) {
        const float2 e = float2(mad(0.000977517106 * (float)(nw & 1023), 2, -1), mad(0.000977517106 * (float)bits(nw, 10, 10), 2, -1));
        const float ang = mad((float)bits(nw, 20, 10), 0.00614192151, -3.14159274), z = (1 - abs(e.x)) - abs(e.y);
        const float2 xy = folded(e, z); const float l = longer(float3(xy, z));
        N = float3(xy, z) * l;
        const float s = 0 <= N.z ? 1 : -1; float a = mad(ang, 0.159154937, -trunc(0.159154937 * ang)); const float a_ = a == 0 ? a : a - round(a); a = a_ * 6.28318548;
        const float sn = abs(a_) == 0.5 ? 0 : sin(a), cs = abs(a_) == 0.25 ? 0 : cos(a), q = 1 / mad(z, l, s), sx = s * N.x, yq = mul0(N.y, q), xyq = yq * N.x;
        T = float3(mad(mad(mul0(N.x, q), sx, -1), cs, -(xyq * sn)), mad(s * xyq, cs, -(mad(yq, N.y, -s) * sn)), mad(sx, cs, -(N.y * sn)));
    } else {
        const float2 e = float2(mad(0.00392156886 * (float)(nw & 255), 2, -1), mad(0.00392156886 * (float)bits(nw, 8, 8), 2, -1)), g = float2(mad(0.0157480314, (float)bits(nw, 16, 7), -1), mad(0.0157480314, (float)bits(nw, 23, 7), -1));
        const float z = (1 - abs(e.x)) - abs(e.y), y = (1 - abs(g.x)) - abs(g.y);
        const float3 n = float3(folded(e, z), z), t = float3(folded(g, y), y);
        N = n * longer(n); T = mul0(t, rsqrt(len2(t)));
    }
}

// How far the second set of directions is turned from the first, in half turns.
float turnOf(float3 tb, float3 nb, float3 ub, float side) {
    const float cs_ = mad(ub.z, tb.z, mad(ub.x, tb.x, ub.y * tb.y));
    const float sn_ = mad(ub.z, mad(tb.x, nb.y, -(tb.y * nb.x)) * side, mad(ub.x, mad(tb.y, nb.z, -(tb.z * nb.y)) * side, ub.y * (mad(tb.z, nb.x, -(tb.x * nb.z)) * side)));
    const float ratio = mul0(sn_, 1 / cs_), size = abs(ratio); const bool steep = !(size <= 1);
    const float m = steep ? 1 / size : size, mm = m * m, poly = mad(mad(mad(mad(mm, 0.0208350997, -0.0851330012), mm, 0.180141002), mm, -0.330299497), mm, 0.999866009);
    float turn = steep ? mad(-m, poly, 1.57079637) : m * poly; turn = !(0 <= ratio) ? -turn : turn;
    turn = (sn_ < 0 && cs_ < 0 ? -3.14159274 + turn : 0 <= sn_ && cs_ < 0 ? 3.14159274 + turn : turn) * 0.318309873;
    turn = cs_ == 0 && 0 <= sn_ ? 0.5 : cs_ == 0 && sn_ < 0 ? -0.5 : turn;
    return turn;
}

// Up to four bones and how much each counts. (Behind the first that counts for nothing none is looked at: those stand for the first again.)
void fourBones(uint head, uint2 boneWord, uint weightWord, out uint4 bone, out float4 much) {
    bone = (head & 15) == 5 ? uint4(boneWord.x & 255, bits(boneWord.x, 8, 8), bits(boneWord.x, 16, 8), boneWord.x >> 24) : uint4(boneWord.x & 65535u, boneWord.x >> 16, boneWord.y & 65535u, boneWord.y >> 16);
    much = float4(unorm8(weightWord & 255), unorm8(bits(weightWord, 8, 8)), unorm8(bits(weightWord, 16, 8)), unorm8(weightWord >> 24));
    much.z = much.y != 0 ? much.z : 0; much.w = much.z != 0 ? much.w : 0; bone.yzw = select(much.yzw != 0, bone.yzw, bone.xxx);
}

// The rows of those bones, now and in the frame before.
void blended(Buf bones, uint4 now_, uint4 then_, float4 much, out float4 b0, out float4 b1, out float4 b2, out float4 d0, out float4 d1, out float4 d2) {
    float4 r[4][6]; uint j;
    [unroll] for (j = 0; j < 4; j++) { r[j][0] = asfloat(bones.L4(now_[j])); r[j][1] = asfloat(bones.L4(now_[j] + 16)); r[j][2] = asfloat(bones.L4(now_[j] + 32)); r[j][3] = asfloat(bones.L4(then_[j])); r[j][4] = asfloat(bones.L4(then_[j] + 16)); r[j][5] = asfloat(bones.L4(then_[j] + 32)); }
    b0 = much.x * r[0][0]; b1 = much.x * r[0][1]; b2 = much.x * r[0][2]; d0 = r[0][3] * much.x; d1 = r[0][4] * much.x; d2 = r[0][5] * much.x;
    [unroll] for (j = 1; j < 4; j++) if (much[j] != 0) { b0 = (much[j] * r[j][0]) + b0; b1 = (much[j] * r[j][1]) + b1; b2 = (much[j] * r[j][2]) + b2; d0 = mad(r[j][3], much[j], d0); d1 = mad(r[j][4], much[j], d1); d2 = mad(r[j][5], much[j], d2); }
}
struct Out {
    precise float4 pos : SV_Position;
    float4 c0 : COLOR0;
    float4 c1 : COLOR1;
    nointerpolation uint c3 : COLOR3;
    nointerpolation uint t20 : TEXCOORD20;
    float4 t0 : TEXCOORD0;
    float2 t1 : TEXCOORD1;
    float2 t2 : TEXCOORD2;
    // (The pads hold the free fourths of three registers, or t22 would not stand where the pixel programs have it.)
    float3 t3 : TEXCOORD3; float pad0 : PAD0;
    float3 t4 : TEXCOORD4; float pad1 : PAD1;
    float3 t13 : TEXCOORD13; float pad2 : PAD2;
    float4 t5 : TEXCOORD5;
    float4 t6 : TEXCOORD6;
    float3 t10 : TEXCOORD10;
    float t22 : TEXCOORD22;
    float4 t19 : TEXCOORD19;
#ifdef XIAOHU_PACKED_HALVES
    nointerpolation uint4 h0 : HALVES0;
    nointerpolation uint4 h1 : HALVES1;
    nointerpolation uint4 h2 : HALVES2;
#endif
};

[numthreads(128, 1, 1)]
[outputtopology("triangle")]
void main(uint tid : SV_GroupIndex, uint3 group : SV_GroupID, out vertices Out verts[128], out indices uint3 tris[128]) {
    // ---- The tables, and the heads of the vertex buffer's streams.
    // (The host's zero on every row that is read: a driver can give an older draw's constants for a row it knows.)
    const uint hostZero = ud[4].y;
    const uint4 ud2 = ud[2u + hostZero];
    const uint a0 = (ud2.x >> 5) << 2, a1 = (ud2.y >> 5) << 2, a2 = (ud2.z >> 5) << 2, cmd = ud[3u + hostZero].y;
    const uint wUvs = table_lists.Load(a0 + 192), wTypes = table_lists.Load(a0 + 320), wFade = table_lists.Load(a0 + 340), wList = table_lists.Load(a0 + 344), wProps = table_lists.Load(a0 + 356);
    const uint4 w0 = table_lists.Load4(a1), w5 = table_lists.Load4(a1 + 20); const uint wCam = table_lists.Load(a1 + 36), wK = table_lists.Load(a2);
    const uint4 h0 = vertices_.Load4(0), h44 = vertices_.Load4(44); const uint hUv1 = vertices_.Load(16), hBone = vertices_.Load(32), hUv3 = vertices_.Load(60);
    const uint4 vbMin = vertices_.Load4(96); const float4 vbScale = asfloat(vertices_.Load4(112));

    // ---- What needs a word.
    const Buf what = buf(w0.x), mesh = buf(w5.x), world = buf(w5.z), shades = buf(w5.w), mats = buf(w0.w), cam = cbv(wCam), types = buf(wTypes), props = buf(wProps), bones = buf(table_lists.Load(a0 + 20));
    const uint gid = group.x & 33554431u; uint piece;
    const uint2 head = mesh.L2(0);
    if ((cmd & 268435456u) != 0) { Buffer<float4> pieces = ResourceDescriptorHeap[cmd & 1023]; piece = WaveReadLaneFirst(asuint(pieces[((cmd >> 6) & 2097136u) + gid].x)) & 65535u; }
    else piece = (head.x & 131071u) > gid ? gid : 0;
    const uint prop = buf(w0.z).L(20) * 48;
    const uint2 boneBase = what.L2(48); const uint listAt = what.L(116), listOf = what.L(84), shadeBase = shades.L(1024);
    const float3 k180 = asfloat(cbv(wK).L3(180));

    // ---- The piece.
    const uint idxHead = ((head.x << 4) & 2097136u) | 12u;
    const uint2 desc = mesh.L2((piece << 4) | 12u);
    const uint nv = (desc.x & 127) + 1, np = bits(desc.x, 7, 7) + 1;
    const uint type = (props.L(prop + 36) >> 16) * 1580, matrix_ = (props.L(prop | 4) >> 16) * 96 + (uint)k180.x * 12;

    const uint vAt = (tid << 1) + (((((desc.x << 2) & 65536u) | (desc.y & 65535u)) << 1) + idxHead) + (head.y << 2);
    const uint vWord = mesh.L(vAt & 2147483644u), vtx = (vAt & 2) != 0 ? vWord >> 16 : vWord & 65535u;
    const uint tri = mesh.L(((((desc.x << 1) & 65536u) | (desc.y >> 16)) + tid) * 4 + idxHead);
    const uint mode = types.L(type + 944); const Buf uvs = buf(wUvs);
    const bool turned = !(k180.x < 0);
    const float3 u0 = turned ? asfloat(uvs.L3(matrix_)) : float3(1, 0, 0), u1 = turned ? asfloat(uvs.L3(matrix_ + 48)) : float3(0, 1, 0);

    SetMeshOutputCounts(nv, min(np, 128));
    if (tid < min(np, 128)) { const uint3 t = uint3(tri & 127, bits(tri, 7, 7), bits(tri, 14, 7)); tris[tid] = all(t < nv) ? t : uint3(0, 0, 0); }
    if (tid >= nv) return;

    // ---- The vertex, all of it.
#ifdef FOUR_BONES
    const uint2 boneWord = vertices_.Load2(place(hBone, vtx)); const uint weightWord = vertices_.Load(place(vertices_.Load(24), vtx));
#else
    const uint boneAt = ((hBone >> 7) & 33554428u) + (vtx << (bits(head.x, 17, 5)));
    const uint boneWord = vertices_.Load(boneAt & 4294967292u);
#endif
    const uint2 pw = vertices_.Load2(place(h0.x, vtx)); const uint4 cw = vertices_.Load4(place(h0.y, vtx)); const uint nw = vertices_.Load(place(h0.z, vtx));
    const uint2 uw0 = vertices_.Load2(place(h0.w, vtx)), uw1 = vertices_.Load2(place(hUv1, vtx)), uw2 = vertices_.Load2(place(h44.w, vtx)), uw3 = vertices_.Load2(place(hUv3, vtx));
    const uint sw = vertices_.Load(place(h44.x, vtx)), c1w = vertices_.Load(place(h44.y, vtx)), c2w = vertices_.Load(place(h44.z, vtx));

    // ---- What hangs on it: which bone, which shade, which material.
#ifdef FOUR_BONES
    uint4 bone; float4 much; fourBones(hBone, boneWord, weightWord, bone, much);
#else
    const uint count = bits(head.x, 17, 12);
    uint bone = (head.x & 1610612736u) == 1610612736u ? count : (count != 0 ? 65535u : 255u) & (boneWord >> (24 & (boneAt << 3)));
#endif
    const float4 col = (h0.y & 15) == 6 ? float4(unorm8(cw.x & 255), unorm8(bits(cw.x, 8, 8)), unorm8(bits(cw.x, 16, 8)), unorm8(cw.x >> 24)) : asfloat(cw);
    const float4 col1 = float4(unorm8(c1w & 255), unorm8(bits(c1w, 8, 8)), unorm8(bits(c1w, 16, 8)), unorm8(c1w >> 24));
    const uint part = (uint)(255 * col.w), mat = (uint)(255 * col1.w); const Buf list = buf(wList);
#ifdef FOUR_BONES
    if (listAt != 0xffffffffu) {
        const uint4 want = listOf + bone, o = listAt + ((want >> 2) & 1020); const uint4 listed = uint4(list.L(o.x), list.L(o.y), list.L(o.z), list.L(o.w));
        bone = uint4(loaded(want.x, listed.x), loaded(want.y, listed.y), loaded(want.z, listed.z), loaded(want.w, listed.w));
    }
#else
    if (listAt != 0xffffffffu) bone = loaded(listOf + bone, list.L(listAt + (((listOf + bone) >> 2) & 1020)));
#endif
    const uint own = types.L(type + 876 + ((part >> 3) & 536870908u)) & (1u << (part & 31)), shadeAt = shades.L(part << 2), matWord = mats.L((mat << 4) + 12);
    bone &= 4095;
    const uint shade = 256 > shadeAt ? shadeAt : 0;

    // ---- The bones, and what only the end needs.
#ifdef FOUR_BONES
    const uint4 now_ = (boneBase.x + bone) * 48, then_ = (boneBase.y + bone) * 48;
    float4 b0, b1, b2, d0, d1, d2; blended(bones, now_, then_, much, b0, b1, b2, d0, d1, d2);
#else
    const uint now_ = (boneBase.x + bone) * 48, then_ = (boneBase.y + bone) * 48;
    const float4 b0 = asfloat(bones.L4(now_)), b1 = asfloat(bones.L4(now_ + 16)), b2 = asfloat(bones.L4(now_ + 32));
    const float4 d0 = asfloat(bones.L4(then_)), d1 = asfloat(bones.L4(then_ + 16)), d2 = asfloat(bones.L4(then_ + 32));
#endif
    const uint fade = buf(wFade).L((shadeBase + (shade & 255)) * 100 + 52);
    const float3 m0 = asfloat(world.L3(0)), m1 = asfloat(world.L3(16)), m2 = asfloat(world.L3(32)), m3 = asfloat(world.L3(48));
    const float4 n0 = asfloat(world.L4(64)), n1 = asfloat(world.L4(80)), n2 = asfloat(world.L4(96)), n3 = asfloat(world.L4(112));
    const float4 p0 = asfloat(cam.L4(352)), p1 = asfloat(cam.L4(368)), p2 = asfloat(cam.L4(384)), p3 = asfloat(cam.L4(400)), q0 = asfloat(cam.L4(416)), q1 = asfloat(cam.L4(432)), q2 = asfloat(cam.L4(448)), q3 = asfloat(cam.L4(464));
    const float2 jitter = asfloat(buf(w5.y).L2(68));

    // ---- Where it is, now and in the frame before.
    const float px = vbScale.x * (float)(pw.x >> 8) + asfloat(vbMin.x), py = vbScale.y * (float)((pw.x & 255) | ((pw.y << 8) & 16776960u)) + asfloat(vbMin.y), pz = vbScale.z * (float)(pw.y >> 16) + asfloat(vbMin.z);
    const float3 local = vbMin.w == 0 ? float3(pz, py, px) : vbMin.w == 1 ? float3(py, pz, px) : float3(px, py, pz);
#define ON_BONE(b) (b.w + ((b.z * local.z) + ((b.y * local.y) + (local.x * b.x))))
    const float3 r = float3(ON_BONE(b0), ON_BONE(b1), ON_BONE(b2)), o = float3(dot3(d0.xyz, local) + d0.w, dot3(d1.xyz, local) + d1.w, dot3(d2.xyz, local) + d2.w);
    const float3 at = m3 + ((m2 * r.z) + ((m1 * r.y) + (m0 * r.x)));
    const float4 was = n3 + mad(n2, o.z, mad(n1, o.y, n0 * o.x)), clip = mad(q3, was.w, mad(q2, was.z, mad(q1, was.y, q0 * was.x)));

    // ---- Its directions.
    float3 N, T; directions(nw, N, T);
    const float3 U = float3(mad(unorm10(sw & 1023), 2, -1), mad(unorm10(bits(sw, 10, 10)), 2, -1), mad(unorm10(bits(sw, 20, 10)), 2, -1));
    const float side = (nw & 1073741824u) != 0 ? -1 : 1;
#define ALONG_BONE(v) float3(dot3(b0.xyz, v), dot3(b1.xyz, v), dot3(b2.xyz, v))
#define IN_WORLD(v) sized(mad(m2, v.z, mad(m1, v.y, m0 * v.x)))
    const float3 nb = ALONG_BONE(N), tb = ALONG_BONE(T), ub = ALONG_BONE(U);
    const float3 nw3 = IN_WORLD(nb), tw = IN_WORLD(tb);
    const float3 bx = crossed(halves(float4(tw, 0)).xyz, halves(float4(nw3, 0)).xyz, side), bt = sized(bx);

    const float turn = turnOf(tb, nb, ub, side);

    const float2 uv0 = uvOf(h0.w, uw0, vbScale.w), uv1 = uvOf(hUv1, uw1, vbScale.w), uv2 = uvOf(h44.w, uw2, vbScale.w);
#define PLACED(uv) float2(mad(k180.y, u0.z, mad(u0.x, uv.x, u0.y * uv.y)), mad(k180.z, u1.z, mad(u1.x, uv.x, u1.y * uv.y)))
    Out v;
    v.pos = p3 + ((p2 * at.z) + ((p1 * at.y) + (p0 * at.x)));
    const float4 c0 = float4(mode == 2 ? float3(unorm8(c2w & 255), unorm8(bits(c2w, 8, 8)), unorm8(bits(c2w, 16, 8))) : mode == 1 ? col1.xyz : col.xyz, mode == 1 ? col1.w : mode == 0 ? col.w : saturate(f16tof32(fade >> 16) + saturate(N.z)));
    v.c3 = (mat << 8) | shade | (own != 0 ? 4278190080u : (matWord << 24) + 4278190080u) | (own != 0 ? 16711680u : 16711680u & (16711680u + (16711680u & (matWord << 8))));
    v.t20 = 0;
    v.t0 = float4(PLACED(uv0), PLACED(uv1));
    v.t1 = PLACED(uv2);
    v.t2 = uvOf(hUv3, uw3, vbScale.w);
    const float4 c1 = float4(col1.xyz, 0), t5 = float4(tw, side), t6 = float4(bt, turn);
    v.t13 = halves(float4(N, 0)).xyz;
#ifdef XIAOHU_PACKED_HALVES
    // Twenty halves by register and column, as the pixel program's own build has them (`packed_halves.hlsli`); the last stays a float.
    const uint4 k0 = half_bits(c0), k1 = half_bits(float4(c1.xyz, at.x)), k2 = half_bits(float4(at.yz, nw3.xy)), k3 = half_bits(float4(nw3.z, t5.xyz)), k4 = half_bits(float4(t5.w, t6.xyz));
    v.h0 = uint4(k0.xz | k0.yw << 16, k1.xz | k1.yw << 16); v.h1 = uint4(k2.xz | k2.yw << 16, k3.xz | k3.yw << 16); v.h2 = uint4(k4.xz | k4.yw << 16, 0, 0);
#else
    v.c0 = halves(c0); v.c1 = halves(c1); v.t3 = halves(float4(at, 0)).xyz; v.t4 = halves(float4(nw3, 0)).xyz; v.t5 = halves(t5); v.t6.xyz = halves(t6).xyz;
#endif
    v.t6.w = halves(t6).w;
    v.t10 = local;
    v.t22 = 0;
    v.t19 = float4(jitter.x * (clip.x * 0.5), jitter.y * (-0.5 * clip.y), clip.z, clip.w);
    verts[tid].pos = v.pos; verts[tid].c3 = v.c3; verts[tid].t20 = v.t20; verts[tid].t0 = v.t0; verts[tid].t1 = v.t1; verts[tid].t2 = v.t2;
    verts[tid].t13 = v.t13; verts[tid].t10 = v.t10; verts[tid].t22 = v.t22; verts[tid].t19 = v.t19; verts[tid].t6.w = v.t6.w;
#ifdef XIAOHU_PACKED_HALVES
    verts[tid].c1.w = 0; verts[tid].h0 = v.h0; verts[tid].h1 = v.h1; verts[tid].h2.xy = v.h2.xy;
#else
    verts[tid].c0 = v.c0; verts[tid].c1 = v.c1; verts[tid].t3 = v.t3; verts[tid].t4 = v.t4; verts[tid].t5 = v.t5; verts[tid].t6.xyz = v.t6.xyz;
#endif
}
