// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "retained_shaders.h"
#include "d3d11_shaders.h"
#include "shader_cache.h"
#include "../core/log.h"

#include <string>
#include <vector>
namespace mc::gfx {
namespace {
#if !defined(MC_HAS_PRECOMPILED_SHADERS)
static const char kRetainedHlslPart1A[] = R"HLSL(
struct RigidVsIn {
	float3 pos      : POSITION0;
	uint   packNorm : NORMAL0;
	uint   dayCol   : COLOR0;
	uint   nightCol : COLOR1;
	float2 uv0      : TEXCOORD0;
	uint   drawIdx  : TEXCOORD2; // slot 1, PER_INSTANCE_DATA indexed by StartInstanceLocation
};

struct GpuDrawItem {
	float4 worldRow0;    // xyz=row0, w=tx
	float4 worldRow1;    // xyz=row1, w=ty
	float4 worldRow2;    // xyz=row2, w=tz
	float4 boundSphere;  // xyz=world center, w=radius
	uint   groupId;      // index into indirectArgs (5 uints per group)
	uint   groupBase;    // base offset into g_visIds for this group
	uint   texSlice;     // slice index in Texture2DArray (0xFFFF = untextured)
	uint   matColor;     // RGBA8 packed RpMaterial::color
	uint   flags;        // bit0=textured, bit1=hasDN, bit2=lighting, bit3=alphaTest, bit4=fog, bit5=hasPrelit, bit6=nonSolidOverlay
	float  alphaRef;     // 0..1 exact GTA ALPHAREF (140/100/20/1/0 / 255)
	uint   sortOrder;    // clump/submesh tiebreaker for Pass 3
	uint   persistSlot;  // temporal visibility slot for 2-Phase Hi-Z
	uint   indexStart;
	uint   indexCount;
	uint   baseVertex;
	uint   motionId;
	uint4  envPack; // x=f16(sx,sy), y=f16(u,v), z=envF8|specCol8<<8|f16(specPow)<<16, w=f16(surfDiff,surfAmb)
};

struct GpuMotionDelta {
	float4 pivot;       // xyz = currRootPos, w = maxDisp
	float4 negDeltaPos; // xyz = prevRootPos - currRootPos
	float4 backQuat;    // xyzw = unit quat (curr -> prev, w >= 0)
};

cbuffer RetainedFrameCB : register(b0) {
	row_major float4x4 mViewProj;
	row_major float4x4 mView;
	float4 frustumPlanes[6];
	float4 camPosDn;     // xyz=camPos, w=dnBalance (0=day..1=night)
	float4 sunDirFlags;  // xyz=sunDir, w=useHiZ
	float4 sunColor;     // rgb=sun diffuse
	float4 ambientColor; // rgb=ambient
	float4 fogColor;     // rgb=fog color, w=fogStart
	float4 fogParams;    // x=fogEnd, y=invFogRange, z=hiZWidth, w=hiZHeight
	uint4  counts;       // x=drawCount, y=phase (0=P1, 1=P2, 2=Direct), z=hiZMips, w=srcH_or_base
	float4 motionParams; // x=subTickBackAlpha (1 - alpha), yzw=ColourFilter rgb mul
	float4 localAimRot;  // xy=local player root pivot, z=sin(aimDYaw), w=cos(aimDYaw)
};

cbuffer RetainedCsCB : register(b1) {
	uint4  csCounts;     // x=drawCount_or_srcW, y=phase_or_mergedBase, z=hiZMips, w=drawBase_or_srcH_or_0xFFFFFFFF
	float4 csParams;     // x=useHiZ_or_scaleX, y=scaleY_or_p0ArgBase_or_p1ArgBase, z=invDstW_or_maxMergedRefs, w=invDstH
	float4 csDims;       // x=hiZW_or_dstW, y=hiZH_or_dstH, z=asfloat(sbArgBase), w=asfloat(mergedPassBase)
};

StructuredBuffer<GpuDrawItem>    g_draws       : register(t0);
StructuredBuffer<float4>         g_bonePalette : register(t1);
Texture2DArray                   g_texArray    : register(t2);
Texture2D                        g_texSingle   : register(t3);
ByteAddressBuffer                g_megaVbRaw   : register(t4);
Texture2D                        g_texEnv      : register(t5);
StructuredBuffer<GpuMotionDelta> g_motions     : register(t7);
SamplerState                     g_smpLinear   : register(s0);

struct VsOut { float4 pos : SV_POSITION; float4 color : COLOR0; float2 uv0 : TEXCOORD0; float fog : TEXCOORD1; nointerpolation uint texSlice : TEXCOORD2; nointerpolation uint flags : TEXCOORD3; nointerpolation float alphaRef : TEXCOORD4; float4 envTc : TEXCOORD5; float3 specCol : TEXCOORD6; };
struct VsOutMsaa { float4 pos : SV_POSITION; float4 color : COLOR0; sample float2 uv0 : TEXCOORD0; float fog : TEXCOORD1; nointerpolation uint texSlice : TEXCOORD2; nointerpolation uint flags : TEXCOORD3; nointerpolation float alphaRef : TEXCOORD4; float4 envTc : TEXCOORD5; float3 specCol : TEXCOORD6; };

float4 UnpackRgba8(uint p)
{
	return float4((p & 0xFFu), ((p >> 8u) & 0xFFu), ((p >> 16u) & 0xFFu), ((p >> 24u) & 0xFFu)) * (1.0f / 255.0f);
}

float3 UnpackSnorm10(uint p)
{
	int ix = (int)(p << 22u) >> 22;
	int iy = (int)(p << 12u) >> 22;
	int iz = (int)(p << 2u)  >> 22;
	return normalize(float3(ix, iy, iz) * (1.0f / 511.0f) + float3(0, 0, 1e-6f));
}

void ApplySubTickMotionRel(uint motionId, inout float3 posRel, inout float3 nW, bool hasNorm)
{
	if (motionId == 0u) return;
	GpuMotionDelta m = g_motions[motionId];
	float u = (m.pivot.w < 0.0f) ? 1.0f : motionParams.x;
	if (abs(u) > 1e-4f) {
		float4 q = normalize(lerp(float4(0.0f, 0.0f, 0.0f, 1.0f), m.backQuat, u));
		float3 pivRel = m.pivot.xyz - camPosDn.xyz, rel = posRel - pivRel, t = 2.0f * cross(q.xyz, rel);
		posRel = pivRel + rel + q.w * t + cross(q.xyz, t) + m.negDeltaPos.xyz * u;
		if (hasNorm) { float3 nt = 2.0f * cross(q.xyz, nW); nW = normalize(nW + q.w * nt + cross(q.xyz, nt) + float3(0, 0, 1e-6f)); }
	}
	if (m.negDeltaPos.w > 0.5f && abs(localAimRot.z) > 1e-5f) {
		float2 pivRelXY = localAimRot.xy - camPosDn.xy, r = posRel.xy - pivRelXY;
		posRel.x = pivRelXY.x + r.x * localAimRot.w - r.y * localAimRot.z;
		posRel.y = pivRelXY.y + r.x * localAimRot.z + r.y * localAimRot.w;
		if (hasNorm) { float2 rn = nW.xy; nW.x = rn.x * localAimRot.w - rn.y * localAimRot.z; nW.y = rn.x * localAimRot.z + rn.y * localAimRot.w; }
	}
}

float ApplyRevZTieBreaker(GpuDrawItem d, float4 clip)
{
	float revZ = clip.z;
	if (d.motionId == 0u && revZ > 0.0f && revZ < clip.w) {
		if ((d.flags & 64u) == 0u) {
			uint h;
			if (d.flags & 32768u) {
				h = (d.flags >> 10u) & 31u;
			} else {
				h = d.baseVertex ^ d.indexStart ^ asuint(d.worldRow0.w) ^ asuint(d.worldRow1.w) ^ asuint(d.worldRow2.w) ^
				    asuint(d.worldRow0.x) ^ asuint(d.worldRow1.y);
				h = (h ^ (h >> 16u)) * 0x45d9f3bu;
				h = (h ^ (h >> 16u)) & 31u;
			}
			revZ = revZ * (1.0f - (float)h * 3.0e-7f);
		} else {
			revZ = min(clip.w, revZ * (1.0f + 3.0e-5f));
		}
	}
	return revZ;
}

VsOut VsRetainedRigid(RigidVsIn inp)
{
	GpuDrawItem d = g_draws[inp.drawIdx];

	float3 nW = float3(0.0f, 0.0f, 1.0f);
	bool isLit = (d.flags & 4u) != 0u;
	bool needNorm = isLit || ((d.flags & (128u | 131072u)) != 0u);
	if (needNorm) {
		float3 nL = UnpackSnorm10(inp.packNorm);
		float3 nT = float3(dot(nL, d.worldRow0.xyz), dot(nL, d.worldRow1.xyz), dot(nL, d.worldRow2.xyz));
		float n2 = dot(nT, nT);
		nW = (n2 > 1e-8f) ? (nT * rsqrt(n2)) : float3(0.0f, 0.0f, 0.0f);
	}
	// Camera-relative position BEFORE matrix dot products: avoids float32 catastrophic cancellation
	// at large GTA world coordinates (|posW| ~ 2500-4000m) -> ~0.002mm depth precision @ 10m!
	float3 objRel = float3(d.worldRow0.w, d.worldRow1.w, d.worldRow2.w) - camPosDn.xyz;
	float3 posRel = float3(
		dot(inp.pos, d.worldRow0.xyz) + objRel.x,
		dot(inp.pos, d.worldRow1.xyz) + objRel.y,
		dot(inp.pos, d.worldRow2.xyz) + objRel.z);
	if (d.motionId != 0u) ApplySubTickMotionRel(d.motionId, posRel, nW, needNorm);

	VsOut o;
	// mViewProj is double-precision camera-relative Reversed-Z ViewProj (near=1.0, far=0.0):
	// clip.z is ALREADY exact Reversed-Z (zero clip.w - clip.z subtraction loss!).
	float4 clip = mul(float4(posRel, 1.0f), mViewProj);
	clip.z = ApplyRevZTieBreaker(d, clip);
	o.pos  = clip;

	float4 vCol = (d.flags & 32u) ? UnpackRgba8(inp.dayCol) : float4(1.0f, 1.0f, 1.0f, 1.0f);
	if (d.flags & 2u) {
		float4 nCol = UnpackRgba8(inp.nightCol);
		// Match GTA:SA CCustomBuildingDNPipeline: blend RGB only; keep dayCol.a intact.
		vCol.rgb = lerp(vCol.rgb, nCol.rgb, camPosDn.w);
	}
	float4 mCol = UnpackRgba8(d.matColor);

	float3 specCol = float3(0.0f, 0.0f, 0.0f);
	float4 envTc   = float4(0.0f, 0.0f, 1.0f, 0.0f);
	if (isLit) {
		float3 lDir = -sunDirFlags.xyz;
		float ndotl = max(dot(nW, lDir), 0.0f);
		float3 prelitAdd = (d.flags & 32u) ? vCol.rgb : float3(0.0f, 0.0f, 0.0f);
		float dProp = (d.flags & 512u) ? f16tof32(d.envPack.w & 0xFFFFu) : 1.0f, aProp = (d.flags & 512u) ? f16tof32(d.envPack.w >> 16u) : 1.0f;
		float3 aCol = ambientColor.rgb, sCol = sunColor.rgb;
		if (d.flags & 262144u) { float4 pl = UnpackRgba8(d.sortOrder) * 2.0f; aCol = pl.rgb; sCol *= pl.a; }
		float3 lit = aCol * aProp + sCol * (dProp * ndotl) + prelitAdd, extraPrelit = float3(0.0f, 0.0f, 0.0f);
		if (d.flags & 256u) {
			float3 l1Dir = normalize(lDir + float3(0, 0, 1e-6f));
			float ndotl1 = max(dot(nW, l1Dir), 0.0f);
			lit += dProp * (0.25f * ndotl1);
			if (d.flags & 32u) extraPrelit = 0.75f * vCol.rgb;
			else               lit += aCol * (0.75f * aProp);
			float specInt = (float)((d.envPack.z >> 8u) & 0xFFu) * (1.0f / 255.0f);
			float specPow = f16tof32(d.envPack.z >> 16u);
			if (ndotl1 > 0.0f && specPow > 0.0f && specInt > 0.0f) {
				float3 viewDir = -normalize(float3(mView[0][2], mView[1][2], mView[2][2]) + float3(0, 0, 1e-6f));
				float3 hSum    = l1Dir + viewDir;
				float  hLenSq  = dot(hSum, hSum);
				if (hLenSq > 1e-8f) {
					float s = saturate(specInt * 0.65f * pow(max(dot(nW, hSum * rsqrt(hLenSq)), 0.0f), specPow));
					specCol = float3(s, s, s);
				}
			}
		}
		o.color = float4(saturate(mCol.rgb * lit + extraPrelit), mCol.a);
	} else {
		o.color = float4(saturate(vCol.rgb * mCol.rgb), vCol.a * mCol.a);
	}
	if (d.flags & (128u | 65536u | 131072u)) {
		float sx = f16tof32(d.envPack.x & 0xFFFFu), sy = f16tof32(d.envPack.x >> 16u);
		float eu = f16tof32(d.envPack.y & 0xFFFFu), ev = f16tof32(d.envPack.y >> 16u);
		float ef = (float)(d.envPack.z & 0xFFu) * (1.0f / 255.0f);
		if (d.flags & (128u | 131072u)) {
			float3 nV = normalize(mul(nW, (float3x3)mView) + float3(0, 0, 1e-6f));
			envTc = (d.flags & 128u) ? float4(nV.x * sx + nV.z * eu, nV.y * sy + nV.z * ev, nV.z, ef)
			                         : float4(nV.x * sx + eu, nV.y * sy + ev, 1.0f, ef);
		} else {
			float2 uv1 = float2(f16tof32(inp.nightCol & 0xFFFFu), f16tof32(inp.nightCol >> 16u));
			envTc = float4(uv1.x * sx + eu, uv1.y * sy + ev, 1.0f, ef);
		}
	}
	o.envTc   = envTc;
	o.specCol = specCol;

	o.uv0 = inp.uv0;

	float fogF = 1.0f;
	if ((d.flags & 16u) && fogParams.y != 0.0f) {
		float viewZ = abs(dot(posRel, float3(mView[0][2], mView[1][2], mView[2][2])));
		fogF = (fogParams.y > 0.0f) ? saturate((fogParams.x - viewZ) * fogParams.y) : ((viewZ < fogParams.x) ? 1.0f : 0.0f);
	}
	o.fog      = fogF;
	o.texSlice = d.texSlice;
	o.flags    = d.flags;
	o.alphaRef = d.alphaRef;
	return o;
}

struct MergedVsIn {
	uint2 vertDraw : TEXCOORD0; // x=absVertIdx in m_megaVb, y=drawIdx in g_draws
};

VsOut VsRetainedMerged(MergedVsIn inp)
{
	uint  vOff = inp.vertDraw.x * 32u;
	uint4 v0   = g_megaVbRaw.Load4(vOff);
	uint4 v1   = g_megaVbRaw.Load4(vOff + 16u);
	RigidVsIn r;
	r.pos      = asfloat(v0.xyz);
	r.packNorm = v0.w;
	r.dayCol   = v1.x;
	r.nightCol = v1.y;
	r.uv0      = asfloat(v1.zw);
	r.drawIdx  = inp.vertDraw.y;
	return VsRetainedRigid(r);
}

struct VsOutOpaque {
	float4 pos                   : SV_POSITION;
	float4 color                 : COLOR0;
	float3 uvFog                 : TEXCOORD0;
	nointerpolation uint texSlice : TEXCOORD2;
};

struct VsOutCutout { float4 pos : SV_POSITION; float4 color : COLOR0; float3 uvFog : TEXCOORD0; nointerpolation uint texSlice : TEXCOORD2; nointerpolation float alphaRef : TEXCOORD3; };
struct VsOutCutoutMsaa { float4 pos : SV_POSITION; float4 color : COLOR0; sample float3 uvFog : TEXCOORD0; nointerpolation uint texSlice : TEXCOORD2; nointerpolation float alphaRef : TEXCOORD3; };

VsOutOpaque VsRetainedMergedOpaque(MergedVsIn inp)
{
	uint  vOff = inp.vertDraw.x * 32u;
	uint4 v0   = g_megaVbRaw.Load4(vOff);
	uint4 v1   = g_megaVbRaw.Load4(vOff + 16u);
	GpuDrawItem d = g_draws[inp.vertDraw.y];
	float3 nW = float3(0.0f, 0.0f, 1.0f);
	bool isLit = (d.flags & 4u) != 0u;
	if (isLit) {
		float3 nL = UnpackSnorm10(v0.w);
		float3 nT = float3(dot(nL, d.worldRow0.xyz), dot(nL, d.worldRow1.xyz), dot(nL, d.worldRow2.xyz));
		float n2 = dot(nT, nT); nW = (n2 > 1e-8f) ? (nT * rsqrt(n2)) : float3(0.0f, 0.0f, 0.0f);
	}
	float3 posL   = asfloat(v0.xyz);
	float3 objRel = float3(d.worldRow0.w, d.worldRow1.w, d.worldRow2.w) - camPosDn.xyz;
	float3 posRel = float3(dot(posL, d.worldRow0.xyz) + objRel.x, dot(posL, d.worldRow1.xyz) + objRel.y, dot(posL, d.worldRow2.xyz) + objRel.z);
	if (d.motionId != 0u) ApplySubTickMotionRel(d.motionId, posRel, nW, isLit);
	float4 clip = mul(float4(posRel, 1.0f), mViewProj);
	clip.z = ApplyRevZTieBreaker(d, clip);
	float4 vCol = (d.flags & 32u) ? UnpackRgba8(v1.x) : float4(1.0f, 1.0f, 1.0f, 1.0f);
	if (d.flags & 2u) vCol.rgb = lerp(vCol.rgb, UnpackRgba8(v1.y).rgb, camPosDn.w);
	float4 mCol = UnpackRgba8(d.matColor);
	VsOutOpaque o;
	o.pos = clip;
	if (isLit) {
		float ndotl = max(dot(nW, -sunDirFlags.xyz), 0.0f);
		float3 prelitAdd = (d.flags & 32u) ? vCol.rgb : float3(0.0f, 0.0f, 0.0f);
		float dProp = (d.flags & 512u) ? f16tof32(d.envPack.w & 0xFFFFu) : 1.0f, aProp = (d.flags & 512u) ? f16tof32(d.envPack.w >> 16u) : 1.0f;
		float3 aCol = ambientColor.rgb, sCol = sunColor.rgb; if (d.flags & 262144u) { float4 pl = UnpackRgba8(d.sortOrder) * 2.0f; aCol = pl.rgb; sCol *= pl.a; }
		o.color = float4(saturate(mCol.rgb * (aCol * aProp + sCol * (dProp * ndotl) + prelitAdd)), mCol.a);
	} else {
		o.color = float4(saturate(vCol.rgb * mCol.rgb), vCol.a * mCol.a);
	}
	float fogF = 1.0f;
	if ((d.flags & 16u) && fogParams.y != 0.0f) {
		float viewZ = abs(dot(posRel, float3(mView[0][2], mView[1][2], mView[2][2])));
		fogF = (fogParams.y > 0.0f) ? saturate((fogParams.x - viewZ) * fogParams.y) : ((viewZ < fogParams.x) ? 1.0f : 0.0f);
	}
	o.uvFog = float3(asfloat(v1.zw), fogF);
	o.texSlice = d.texSlice;
	return o;
}

VsOutCutout VsRetainedMergedCutout(MergedVsIn inp)
{
	VsOutOpaque b = VsRetainedMergedOpaque(inp);
	GpuDrawItem d = g_draws[inp.vertDraw.y];
	VsOutCutout o;
	o.pos = b.pos; o.color = b.color; o.uvFog = b.uvFog; o.texSlice = b.texSlice;
	o.alphaRef = (d.flags & 8u) ? d.alphaRef : -1.0f;
	return o;
}

float4 FinishPs(VsOut inp, float4 tex)
{
	float4 col = (inp.flags & 1u) ? (tex * inp.color) : inp.color;
	float fw = fwidth(col.a);
	if (inp.flags & 8u) { if (col.a <= inp.alphaRef) discard; if (inp.alphaRef > 0.05f && inp.alphaRef < 0.45f && fw > 1e-4f) col.a *= saturate((col.a - inp.alphaRef) / fw); }
	if (inp.flags & 16u) col.rgb = lerp(fogColor.rgb, col.rgb, saturate(inp.fog));
	col.rgb = saturate(col.rgb) * motionParams.yzw;
	return col;
}

float4 FinishPsOpaque(VsOut inp, float4 tex)
{
	float4 col = (inp.flags & 1u) ? (tex * inp.color) : inp.color;
	if (inp.flags & 16u) col.rgb = lerp(fogColor.rgb, col.rgb, saturate(inp.fog));
	col.rgb = saturate(col.rgb) * motionParams.yzw;
	return col;
}

float4 PsRetainedArray(VsOut inp) : SV_TARGET { return FinishPs(inp, (inp.flags & 1u) ? g_texArray.Sample(g_smpLinear, float3(inp.uv0, (float)inp.texSlice)) : float4(1, 1, 1, 1)); }
float4 PsRetainedSingle(VsOut inp) : SV_TARGET { return FinishPs(inp, (inp.flags & 1u) ? g_texSingle.Sample(g_smpLinear, inp.uv0) : float4(1, 1, 1, 1)); }
float4 FinishPsMsaa(VsOutMsaa inp, float4 tex) { float4 col = (inp.flags & 1u) ? (tex * inp.color) : inp.color; if ((inp.flags & 8u) && col.a <= inp.alphaRef) discard; if (inp.flags & 16u) col.rgb = lerp(fogColor.rgb, col.rgb, saturate(inp.fog)); col.rgb = saturate(col.rgb) * motionParams.yzw; return col; }
float4 PsRetainedArrayMsaa(VsOutMsaa inp) : SV_TARGET { return FinishPsMsaa(inp, (inp.flags & 1u) ? g_texArray.Sample(g_smpLinear, float3(inp.uv0, (float)inp.texSlice)) : float4(1, 1, 1, 1)); }
float4 PsRetainedSingleMsaa(VsOutMsaa inp) : SV_TARGET { return FinishPsMsaa(inp, (inp.flags & 1u) ? g_texSingle.Sample(g_smpLinear, inp.uv0) : float4(1, 1, 1, 1)); }

[earlydepthstencil]
float4 PsRetainedArrayOpaque(VsOut inp) : SV_TARGET
{
	float4 tex = (inp.flags & 1u) ? g_texArray.Sample(g_smpLinear, float3(inp.uv0, (float)inp.texSlice)) : float4(1, 1, 1, 1);
	return FinishPsOpaque(inp, tex);
}

[earlydepthstencil]
float4 PsRetainedArrayMergedOpaque(VsOutOpaque inp) : SV_TARGET
{
	float4 col = g_texArray.Sample(g_smpLinear, float3(inp.uvFog.xy, (float)inp.texSlice)) * inp.color;
	col.rgb = saturate(lerp(fogColor.rgb, col.rgb, inp.uvFog.z)) * motionParams.yzw;
	return col;
}

float4 PsRetainedArrayMergedCutout(VsOutCutout inp) : SV_TARGET
{
	float4 col = g_texArray.Sample(g_smpLinear, float3(inp.uvFog.xy, (float)inp.texSlice)) * inp.color;
	float fw = fwidth(col.a);
	if (inp.alphaRef >= 0.0f) { if (col.a <= inp.alphaRef) discard; if (inp.alphaRef > 0.05f && inp.alphaRef < 0.45f && fw > 1e-4f) col.a *= saturate((col.a - inp.alphaRef) / fw); }
	col.rgb = saturate(lerp(fogColor.rgb, col.rgb, inp.uvFog.z)) * motionParams.yzw;
	return col;
}
float4 PsRetainedArrayMergedCutoutMsaa(VsOutCutoutMsaa inp) : SV_TARGET
{
	float4 col = g_texArray.Sample(g_smpLinear, float3(inp.uvFog.xy, (float)inp.texSlice)) * inp.color;
	if (inp.alphaRef >= 0.0f && col.a <= inp.alphaRef) discard;
	col.rgb = saturate(lerp(fogColor.rgb, col.rgb, inp.uvFog.z)) * motionParams.yzw;
	return col;
}

[earlydepthstencil]
float4 PsRetainedSingleOpaque(VsOut inp) : SV_TARGET
{
	float4 tex = (inp.flags & 1u) ? g_texSingle.Sample(g_smpLinear, inp.uv0) : float4(1, 1, 1, 1);
	return FinishPsOpaque(inp, tex);
}

float4 FinishPsCar(VsOut inp, float4 tex)
{
	float4 col = (inp.flags & 1u) ? (tex * inp.color) : inp.color;
	if (inp.flags & 8u) { if (col.a <= inp.alphaRef) discard; }
	if (inp.flags & (128u | 65536u | 131072u)) {
		float q = (inp.envTc.z >= 0.0f) ? max(inp.envTc.z, 1e-6f) : min(inp.envTc.z, -1e-6f);
		float3 envRgb = g_texEnv.Sample(g_smpLinear, inp.envTc.xy / q).rgb;
		col.rgb = (inp.flags & 65536u) ? lerp(col.rgb, envRgb, inp.envTc.w) : saturate(col.rgb + envRgb * inp.envTc.w);
	}
	col.rgb = saturate(col.rgb + inp.specCol);
	if (inp.flags & 16u) col.rgb = lerp(fogColor.rgb, col.rgb, saturate(inp.fog));
	col.rgb = saturate(col.rgb) * motionParams.yzw;
	return col;
}

float4 PsRetainedArrayCar(VsOut inp) : SV_TARGET
{
	float4 tex = (inp.flags & 1u) ? g_texArray.Sample(g_smpLinear, float3(inp.uv0, (float)inp.texSlice)) : float4(1, 1, 1, 1);
	return FinishPsCar(inp, tex);
}

float4 PsRetainedSingleCar(VsOut inp) : SV_TARGET
{
	float4 tex = (inp.flags & 1u) ? g_texSingle.Sample(g_smpLinear, inp.uv0) : float4(1, 1, 1, 1);
	return FinishPsCar(inp, tex);
}
)HLSL";
static const char kRetainedHlslPart1B[] = R"HLSL(
// -----------------------------------------------------------------------------
// 40B CanonicalSkinnedVertex -> Variable-Length (1..256) World-Space Bone Palette
// -----------------------------------------------------------------------------
struct SkinnedVsIn {
	float3 pos         : POSITION0;
	uint   packNorm    : NORMAL0;
	uint   dayCol      : COLOR0;
	uint   nightCol    : COLOR1;
	float2 uv0         : TEXCOORD0;
	uint   weightsPack : BLENDWEIGHT0;  // unorm8x4
	uint   bonesPack   : BLENDINDICES0; // uint8x4
	uint   drawIdx     : TEXCOORD2;     // slot 1 PER_INSTANCE_DATA (StartInstanceLocation)
};

void EvalSkinnedBone(uint boneBase, uint prevBoneBase, uint b, float4 posL, float3 nL, bool isLit, float u, bool doInterp,
                     out float3 outP, out float3 outN)
{
	uint o = (boneBase + b) * 3u;
	float4 r0 = g_bonePalette[o + 0u];
	float4 r1 = g_bonePalette[o + 1u];
	float4 r2 = g_bonePalette[o + 2u];
	float3 p = float3(dot(posL, r0), dot(posL, r1), dot(posL, r2));
	float3 n = isLit ? float3(dot(nL, r0.xyz), dot(nL, r1.xyz), dot(nL, r2.xyz)) : float3(0.0f, 0.0f, 1.0f);
	// Exact per-bone rigid quaternion+pivot interpolation (identical to ApplySubTickMotion / ApplyMotionToWorld):
	// zero limb shrinking on fast 150-deg turns and bit-for-bit welded lock between BONETAG_R_HAND and held weapons!
	if (doInterp) {
		uint po = (prevBoneBase + b) * 3u;
		float3 pivot = g_bonePalette[po + 0u].xyz;
		float3 negDp = g_bonePalette[po + 1u].xyz;
		float4 backQ = g_bonePalette[po + 2u];
		float4 q = normalize(lerp(float4(0.0f, 0.0f, 0.0f, 1.0f), backQ, u));
		float3 rel = p - pivot;
		float3 t = 2.0f * cross(q.xyz, rel);
		p = pivot + rel + q.w * t + cross(q.xyz, t) + negDp * u;
		if (isLit) {
			float3 nt = 2.0f * cross(q.xyz, n);
			n = n + q.w * nt + cross(q.xyz, nt);
		}
	}
	outP = p;
	outN = n;
}

VsOut VsRetainedSkinned(SkinnedVsIn inp)
{
	GpuDrawItem d = g_draws[inp.drawIdx];
	uint boneBase     = d.persistSlot; // current Sim tick bone palette start (in bones, x3 float4s)
	uint prevBoneBase = d.motionId;    // per-bone rigid motion delta start (== boneBase when stationary/snapped)

	float4 w = UnpackRgba8(inp.weightsPack);
	float wSum = w.x + w.y + w.z + w.w;
	if (wSum > 1e-4f) w /= wSum;
	else w = float4(1, 0, 0, 0);

	uint b0 = (inp.bonesPack >>  0u) & 0xFFu;
	uint b1 = (inp.bonesPack >>  8u) & 0xFFu;
	uint b2 = (inp.bonesPack >> 16u) & 0xFFu;
	uint b3 = (inp.bonesPack >> 24u) & 0xFFu;

	float4 posL = float4(inp.pos, 1.0f);
	bool isLit = (d.flags & 4u) != 0u;
	float3 nL = isLit ? UnpackSnorm10(inp.packNorm) : float3(0.0f, 0.0f, 1.0f);
	float u = motionParams.x;
	bool liveVehLock = (d.groupId != 0u && g_motions[d.groupId].pivot.w < 0.0f);
	bool doInterp = (!liveVehLock && abs(u) > 1e-4f && prevBoneBase != boneBase);
	float3 bp, bn;
	EvalSkinnedBone(boneBase, prevBoneBase, b0, posL, nL, isLit, u, doInterp, bp, bn);
	float3 posW = bp * w.x;
	float3 nW   = isLit ? (bn * w.x) : float3(0.0f, 0.0f, 1.0f);
	if (w.y > 0.0f) { EvalSkinnedBone(boneBase, prevBoneBase, b1, posL, nL, isLit, u, doInterp, bp, bn); posW += bp * w.y; if (isLit) nW += bn * w.y; }
	if (w.z > 0.0f) { EvalSkinnedBone(boneBase, prevBoneBase, b2, posL, nL, isLit, u, doInterp, bp, bn); posW += bp * w.z; if (isLit) nW += bn * w.z; }
	if (w.w > 0.0f) { EvalSkinnedBone(boneBase, prevBoneBase, b3, posL, nL, isLit, u, doInterp, bp, bn); posW += bp * w.w; if (isLit) nW += bn * w.w; }
	if (isLit) nW = normalize(nW + float3(0, 0, 1e-6f));
	if ((d.flags & 65536u) != 0u && abs(localAimRot.z) > 1e-5f) {
		float2 r = posW.xy - localAimRot.xy;
		posW.x = localAimRot.x + r.x * localAimRot.w - r.y * localAimRot.z;
		posW.y = localAimRot.y + r.x * localAimRot.z + r.y * localAimRot.w;
		if (isLit) { float2 rn = nW.xy; nW.x = rn.x * localAimRot.w - rn.y * localAimRot.z; nW.y = rn.x * localAimRot.z + rn.y * localAimRot.w; }
	}
	VsOut o; float3 posRel = posW - camPosDn.xyz;
	if (liveVehLock) ApplySubTickMotionRel(d.groupId, posRel, nW, isLit);
	o.pos = mul(float4(posRel, 1.0f), mViewProj);

	float4 vCol = (d.flags & 32u) ? UnpackRgba8(inp.dayCol) : float4(1.0f, 1.0f, 1.0f, 1.0f);
	float4 mCol = UnpackRgba8(d.matColor);

	if (isLit) {
		float ndotl = max(dot(nW, -d.worldRow2.xyz), 0.0f);
		// RenderWare skin vertex shader (d3d9vertexshader.c:741): add r11, prelit, ambient; mad oD0, sun, ndotl, r11.
		float3 prelitAdd = (d.flags & 32u) ? vCol.rgb : float3(0.0f, 0.0f, 0.0f);
		float3 lit = d.worldRow0.rgb + d.worldRow1.rgb * ndotl + prelitAdd;
		o.color = float4(saturate(mCol.rgb * lit), vCol.a * mCol.a);
	} else {
		o.color = float4(saturate(vCol.rgb * mCol.rgb), vCol.a * mCol.a);
	}

	o.uv0 = inp.uv0;
	float fogF = 1.0f;
	if ((d.flags & 16u) && fogParams.y != 0.0f) {
		float viewZ = abs(dot(posRel, float3(mView[0][2], mView[1][2], mView[2][2])));
		fogF = (fogParams.y > 0.0f) ? saturate((fogParams.x - viewZ) * fogParams.y) : ((viewZ < fogParams.x) ? 1.0f : 0.0f);
	}
	o.fog      = fogF;
	o.texSlice = d.texSlice;
	o.flags    = d.flags;
	o.alphaRef = d.alphaRef;
	o.envTc    = float4(0.0f, 0.0f, 1.0f, 0.0f);
	o.specCol  = float3(0.0f, 0.0f, 0.0f);
	return o;
}

// -----------------------------------------------------------------------------
// World-Space RwIm3D (Water, Shadows, Coronas, Sky, FX) Reprojected by Live ViewProj
// -----------------------------------------------------------------------------
struct Im3DVsIn {
	float3 posW      : POSITION0;
	float4 color     : COLOR0;
	float2 uv        : TEXCOORD0;
	uint   zBiasBits : TEXCOORD1;
	uint   motionId  : TEXCOORD3;
	uint   drawIdx   : TEXCOORD2; // slot 1 PER_INSTANCE_DATA (StartInstanceLocation)
};

struct Im3DVsOut {
	float4 pos                  : SV_POSITION;
	float4 color                : COLOR0;
	float2 uv                   : TEXCOORD0;
	float  fog                  : TEXCOORD1;
	nointerpolation uint  flags    : TEXCOORD2;
	nointerpolation float alphaRef : TEXCOORD3;
};

Im3DVsOut VsRetainedIm3D(Im3DVsIn inp)
{
	GpuDrawItem d = g_draws[inp.drawIdx];
	Im3DVsOut o;
	float3 posRel = inp.posW - camPosDn.xyz;
	float3 dummyN = float3(0.0f, 0.0f, 1.0f);
	if (inp.motionId != 0u) {
		if (d.flags & 128u) {
			GpuMotionDelta m = g_motions[inp.motionId]; float u = (m.pivot.w < 0.0f) ? 1.0f : motionParams.x;
			if (abs(u) > 1e-4f) {
				float4 q = normalize(lerp(float4(0, 0, 0, 1), normalize(float4(0, 0, m.backQuat.z, m.backQuat.w + 1e-6f)), u));
				float3 pivRel = m.pivot.xyz - camPosDn.xyz, rel = posRel - pivRel, t = 2.0f * cross(q.xyz, rel);
				posRel = pivRel + rel + q.w * t + cross(q.xyz, t) + float3(m.negDeltaPos.xy * u, max(0.0f, m.negDeltaPos.z * u));
			}
		} else ApplySubTickMotionRel(inp.motionId, posRel, dummyN, false);
	}
	float3 corCtr = posRel;
	if (d.flags & 64u) {
		float2 corner = float2(f16tof32(inp.zBiasBits & 0xFFFFu), f16tof32(inp.zBiasBits >> 16u));
		float3 camRight = float3(mView[0][0], mView[1][0], mView[2][0]), camUp = float3(mView[0][1], mView[1][1], mView[2][1]);
		posRel += camRight * corner.x - camUp * corner.y;
	}
	float4 clip = mul(float4(posRel, 1.0f), mViewProj);
	if ((d.flags & 320u) == 320u && clip.w > 0.0f) { float nc = (float)((d.flags >> 16u) & 0xFFu) * 0.02f, cd = length(corCtr); if (nc > 0.0f && cd > 0.1f) { float4 cp = mul(float4(corCtr * (max(0.05f, cd - nc) / cd), 1.0f), mViewProj); if (cp.w > 0.0f) clip.z = (cp.z / cp.w) * clip.w; } }
	if ((d.flags & 64u) == 0u) { float zb = asfloat(inp.zBiasBits); if (zb > 0.0f) { clip.z += zb * clip.w; if (clip.w > 0.0f) clip.z = min(clip.w, clip.z); } }
	if ((d.flags & 128u) != 0u && clip.w > 0.0f) clip.z = min(clip.w, clip.z * ((inp.motionId != 0u) ? 1.012f : 1.006f));
	o.pos   = clip;
	o.color = inp.color;
	o.uv    = inp.uv;
	float fogF = 1.0f;
	if ((d.flags & 16u) && fogParams.y != 0.0f) {
		float viewZ = abs(dot(posRel, float3(mView[0][2], mView[1][2], mView[2][2])));
		fogF = (fogParams.y > 0.0f) ? saturate((fogParams.x - viewZ) * fogParams.y) : ((viewZ < fogParams.x) ? 1.0f : 0.0f);
	}
	o.fog      = fogF;
	o.flags    = d.flags;
	o.alphaRef = d.alphaRef;
	return o;
}

float4 PsRetainedIm3D(Im3DVsOut inp) : SV_TARGET
{
	float4 col = (inp.flags & 1u) ? (g_texSingle.Sample(g_smpLinear, inp.uv) * inp.color) : inp.color;
	if (inp.flags & 8u) { if (col.a <= inp.alphaRef) discard; }
	if (inp.flags & 16u) col.rgb = (inp.flags & 512u) ? (col.rgb * saturate(inp.fog)) : lerp(fogColor.rgb, col.rgb, saturate(inp.fog));
	col.rgb = saturate(col.rgb) * ((inp.flags & 1024u) ? float3(1.0f, 1.0f, 1.0f) : motionParams.yzw);
	return col;
}

[earlydepthstencil]
float4 PsRetainedIm3DOpaque(Im3DVsOut inp) : SV_TARGET
{
	float4 col = (inp.flags & 1u) ? (g_texSingle.Sample(g_smpLinear, inp.uv) * inp.color) : inp.color;
	if (inp.flags & 16u) col.rgb = (inp.flags & 512u) ? (col.rgb * saturate(inp.fog)) : lerp(fogColor.rgb, col.rgb, saturate(inp.fog));
	col.rgb = saturate(col.rgb) * motionParams.yzw;
	return col;
}
)HLSL";

static const char kRetainedHlslPart2[] = R"HLSL(
// -----------------------------------------------------------------------------
// 7-level Conservative MAX Hi-Z Pyramid in 2 LDS Passes (CS 5.0: Mips 0..3 + Mips 4..6)
// Never early-return before GroupMemoryBarrierWithGroupSync() so all 64 lanes reach barriers.
// -----------------------------------------------------------------------------
Texture2D<float>   g_depthSrc  : register(t0);
RWTexture2D<float> g_hiZDst0   : register(u0);
RWTexture2D<float> g_hiZDst1   : register(u1);
RWTexture2D<float> g_hiZDst2   : register(u2);
RWTexture2D<float> g_hiZDst3   : register(u3);

groupshared float gs_hiz0[8][8];
groupshared float gs_hiz1[4][4];
groupshared float gs_hiz2[2][2];

[numthreads(8, 8, 1)]
void CsHiZInit4Mips(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
	uint dstW = (uint)csDims.x;
	uint dstH = (uint)csDims.y;
	float d = 0.0f;
	if (tid.x < dstW && tid.y < dstH) {
		uint srcW = csCounts.x;
		uint srcH = csCounts.w;
		uint x0 = (uint)floor((float)tid.x * csParams.x);
		uint y0 = (uint)floor((float)tid.y * csParams.y);
		uint x1 = min(max(x0 + 1u, (uint)ceil((float)(tid.x + 1u) * csParams.x)), srcW);
		uint y1 = min(max(y0 + 1u, (uint)ceil((float)(tid.y + 1u) * csParams.y)), srcH);
		d = 1.0f;
		for (uint y = y0; y < y1; ++y) {
			for (uint x = x0; x < x1; ++x) {
				d = min(d, g_depthSrc.Load(int3(x, y, 0)));
			}
		}
		g_hiZDst0[tid.xy] = d;
	}
	gs_hiz0[gtid.y][gtid.x] = d;
	GroupMemoryBarrierWithGroupSync();

	if (gtid.x < 4u && gtid.y < 4u) {
		uint bx = gtid.x * 2u;
		uint by = gtid.y * 2u;
		float m1 = min(min(gs_hiz0[by][bx], gs_hiz0[by][bx + 1u]),
		               min(gs_hiz0[by + 1u][bx], gs_hiz0[by + 1u][bx + 1u]));
		gs_hiz1[gtid.y][gtid.x] = m1;
		uint2 p1 = gid.xy * 4u + gtid.xy;
		if (p1.x < max(1u, dstW >> 1u) && p1.y < max(1u, dstH >> 1u))
			g_hiZDst1[p1] = m1;
	}
	GroupMemoryBarrierWithGroupSync();

	if (gtid.x < 2u && gtid.y < 2u) {
		uint bx = gtid.x * 2u;
		uint by = gtid.y * 2u;
		float m2 = min(min(gs_hiz1[by][bx], gs_hiz1[by][bx + 1u]),
		               min(gs_hiz1[by + 1u][bx], gs_hiz1[by + 1u][bx + 1u]));
		gs_hiz2[gtid.y][gtid.x] = m2;
		uint2 p2 = gid.xy * 2u + gtid.xy;
		if (p2.x < max(1u, dstW >> 2u) && p2.y < max(1u, dstH >> 2u))
			g_hiZDst2[p2] = m2;
	}
	GroupMemoryBarrierWithGroupSync();

	if (gtid.x == 0u && gtid.y == 0u) {
		float m3 = min(min(gs_hiz2[0][0], gs_hiz2[0][1]),
		               min(gs_hiz2[1][0], gs_hiz2[1][1]));
		if (gid.x < max(1u, dstW >> 3u) && gid.y < max(1u, dstH >> 3u))
			g_hiZDst3[gid.xy] = m3;
	}
}

[numthreads(8, 8, 1)]
void CsHiZDown3Mips(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
	uint srcW = csCounts.x;
	uint srcH = csCounts.w;
	float d = 0.0f;
	if (tid.x < srcW && tid.y < srcH)
		d = g_depthSrc.Load(int3(tid.xy, 0));
	gs_hiz0[gtid.y][gtid.x] = d;
	GroupMemoryBarrierWithGroupSync();

	uint w4 = max(1u, srcW >> 1u);
	uint h4 = max(1u, srcH >> 1u);
	if (gtid.x < 4u && gtid.y < 4u) {
		uint bx = gtid.x * 2u;
		uint by = gtid.y * 2u;
		float m4 = min(min(gs_hiz0[by][bx], gs_hiz0[by][bx + 1u]),
		               min(gs_hiz0[by + 1u][bx], gs_hiz0[by + 1u][bx + 1u]));
		gs_hiz1[gtid.y][gtid.x] = m4;
		uint2 p4 = gid.xy * 4u + gtid.xy;
		if (p4.x < w4 && p4.y < h4)
			g_hiZDst0[p4] = m4;
	}
	GroupMemoryBarrierWithGroupSync();

	uint w5 = max(1u, w4 >> 1u);
	uint h5 = max(1u, h4 >> 1u);
	if (gtid.x < 2u && gtid.y < 2u) {
		uint bx = gtid.x * 2u;
		uint by = gtid.y * 2u;
		float m5 = min(min(gs_hiz1[by][bx], gs_hiz1[by][bx + 1u]),
		               min(gs_hiz1[by + 1u][bx], gs_hiz1[by + 1u][bx + 1u]));
		gs_hiz2[gtid.y][gtid.x] = m5;
		uint2 p5 = gid.xy * 2u + gtid.xy;
		if (p5.x < w5 && p5.y < h5)
			g_hiZDst1[p5] = m5;
	}
	GroupMemoryBarrierWithGroupSync();

	uint w6 = max(1u, w5 >> 1u);
	uint h6 = max(1u, h5 >> 1u);
	if (gtid.x == 0u && gtid.y == 0u) {
		float m6 = min(min(gs_hiz2[0][0], gs_hiz2[0][1]),
		               min(gs_hiz2[1][0], gs_hiz2[1][1]));
		if (gid.x < w6 && gid.y < h6)
			g_hiZDst2[gid.xy] = m6;
	}
}

// -----------------------------------------------------------------------------
// 2-Phase Frustum + Hi-Z Culling with Per-Group Compaction -> DrawIndexedInstancedIndirect
// -----------------------------------------------------------------------------
Texture2D<float>    g_hiZPyramid : register(t1);
RWBuffer<uint>      g_visPrev    : register(u0); // persistent per-slot temporal visibility (typed R32_UINT)
RWByteAddressBuffer g_visIds     : register(u1); // raw VB slot 1 (uint drawIdx)
RWBuffer<uint>      g_indirect   : register(u2); // 5 uints per mesh group (typed R32_UINT for Wine/vkd3d-shader)
RWBuffer<uint>      g_drawnP0    : register(u3); // per-drawIdx Phase-0 emitted flag (typed R32_UINT)

bool SphereInFrustum(float3 c, float r)
{
	[unroll]
	for (uint i = 0u; i < 6u; ++i) {
		if (dot(frustumPlanes[i].xyz, c) + frustumPlanes[i].w < -r)
			return false;
	}
	return true;
}

bool SphereOccludedHiZ(float3 c, float r)
{
	if (csParams.x < 0.5f || r >= 16.0f) return false;
	float3 relC = c - camPosDn.xyz;
	float4 clipC = mul(float4(relC, 1.0f), mViewProj);
	if (clipC.w <= r + 1.5f) return false;

	// Exact conservative nearest-plane depth along view forward axis (never too deep for off-center wide meshes).
	float3 viewFwd = normalize(float3(mView[0][2], mView[1][2], mView[2][2]) + float3(0, 0, 1e-6f));
	float4 nearClip = mul(float4(relC - viewFwd * r, 1.0f), mViewProj);
	if (nearClip.w <= 0.01f) return false;
	float maxRevDepth = saturate(nearClip.z / nearClip.w);

	float2 ndc = clipC.xy / clipC.w;
	float2 uv  = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
	float scaleX = max(length(float3(mViewProj[0][0], mViewProj[1][0], mViewProj[2][0])), 0.1f);
	float scaleY = max(length(float3(mViewProj[0][1], mViewProj[1][1], mViewProj[2][1])), 0.1f);
	float stretchX = sqrt(1.0f + (ndc.x * ndc.x) / (scaleX * scaleX));
	float stretchY = sqrt(1.0f + (ndc.y * ndc.y) / (scaleY * scaleY));
	float2 radUv = float2(r * scaleX * stretchX * 0.55f, r * scaleY * stretchY * 0.55f) / max(clipC.w - r, 0.1f);

	// Never Hi-Z cull spheres overlapping viewport edges (avoids partial-frustum edge pop-in).
	if (uv.x - radUv.x <= 0.02f || uv.x + radUv.x >= 0.98f ||
	    uv.y - radUv.y <= 0.02f || uv.y + radUv.y >= 0.98f) {
		return false;
	}

	float2 uvMin = saturate(uv - radUv);
	float2 uvMax = saturate(uv + radUv);
	float2 pxSz  = (uvMax - uvMin) * csDims.xy;
	if (max(pxSz.x, pxSz.y) > 96.0f) return false;
	uint   mip   = (uint)clamp(ceil(log2(max(max(pxSz.x, pxSz.y), 1.0f))), 0.0f, (float)(csCounts.z - 1u));

	uint mipW = max(1u, (uint)csDims.x >> mip);
	uint mipH = max(1u, (uint)csDims.y >> mip);
	uint2 t0 = min(uint2(uvMin * float2(mipW, mipH)), uint2(mipW - 1u, mipH - 1u));
	uint2 t1 = min(uint2(uvMax * float2(mipW, mipH)), uint2(mipW - 1u, mipH - 1u));
	float hiZ = 1.0f;
	for (uint ty = t0.y; ty <= t1.y; ++ty) {
		for (uint tx = t0.x; tx <= t1.x; ++tx) {
			hiZ = min(hiZ, g_hiZPyramid.Load(int3(tx, ty, mip)));
		}
	}
	return (maxRevDepth + 0.003f < hiZ);
}

bool EvalDrawVisibility(GpuDrawItem d, uint localIdx)
{
	uint phase = csCounts.y;
	uint pSlot = d.persistSlot & 65535u;
	uint prevV = g_visPrev[pSlot];
	bool visible = SphereInFrustum(d.boundSphere.xyz, d.boundSphere.w);
	bool canHiZ  = (d.motionId == 0u);
	bool res = false;
	if (phase == 0u) {
		res = visible && (prevV != 0u || !canHiZ);
		g_drawnP0[localIdx] = res ? 1u : 0u;
	} else if (phase == 1u) {
		uint wasDrawn = g_drawnP0[localIdx];
		if (!visible) { g_visPrev[pSlot] = 0u; }
		else if (wasDrawn == 0u) {
			bool occ = canHiZ && SphereOccludedHiZ(d.boundSphere.xyz, d.boundSphere.w);
			if (!occ) g_visPrev[pSlot] = 1u;
			res = !occ;
		} else if (canHiZ && SphereOccludedHiZ(d.boundSphere.xyz, d.boundSphere.w)) {
			g_visPrev[pSlot] = 0u;
		}
	} else {
		res = visible && !(canHiZ && SphereOccludedHiZ(d.boundSphere.xyz, d.boundSphere.w));
	}
	return res;
}

[numthreads(64, 1, 1)]
void CsCullDraws(uint3 tid : SV_DispatchThreadID)
{
	uint localIdx = tid.x;
	if (localIdx >= csCounts.x) return;
	uint drawIdx = csCounts.w + localIdx;
	GpuDrawItem d = g_draws[drawIdx];
	if (EvalDrawVisibility(d, localIdx)) {
		uint localSlot = 0u;
		InterlockedAdd(g_indirect[d.groupId * 5u + 1u], 1u, localSlot);
		g_visIds.Store((d.groupBase + localSlot) * 4u, drawIdx);
	}
}

// GPU Super-Bucket Mega-Draw: Culls draws -> compacts visible indices per SuperBucket.
ByteAddressBuffer   g_megaIbRaw    : register(t5);
ByteAddressBuffer   g_visDrawsSrv  : register(t6);
RWByteAddressBuffer g_visDrawsRaw  : register(u4); // 5 uints (20B) per visible draw
RWBuffer<uint>      g_packArgs     : register(u5); // DispatchIndirect { visCount, 1, 1 }
RWByteAddressBuffer g_mergedRefs   : register(u6); // 2 uints (8B) per compacted vertex ref

[numthreads(64, 1, 1)]
void CsCullSuperBuckets(uint3 tid : SV_DispatchThreadID)
{
	uint localIdx = tid.x;
	if (localIdx >= csCounts.x) return;
	uint drawIdx = csCounts.w + localIdx;
	GpuDrawItem d = g_draws[drawIdx];
	if (EvalDrawVisibility(d, localIdx)) {
		uint sbArgBase      = asuint(csDims.z);
		uint mergedPassBase = asuint(csDims.w);
		uint p0End = (csCounts.y == 1u) ? g_indirect[(asuint(csParams.y) + d.groupId) * 4u] : 0u;
		uint dstOff = 0u;
		InterlockedAdd(g_indirect[(sbArgBase + d.groupId) * 4u], d.indexCount, dstOff);
		if (csCounts.y == 1u && dstOff == 0u)
			g_indirect[(sbArgBase + d.groupId) * 4u + 2u] = mergedPassBase + d.groupBase + p0End;
		uint visIdx = 0u;
		InterlockedAdd(g_packArgs[0u], 1u, visIdx);
		uint outByte = visIdx * 20u;
		g_visDrawsRaw.Store4(outByte, uint4(d.indexStart, d.indexCount, d.baseVertex, drawIdx));
		g_visDrawsRaw.Store(outByte + 16u, mergedPassBase + d.groupBase + p0End + dstOff);
	}
}

[numthreads(64, 1, 1)]
void CsPackMergedRefs(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex)
{
	if (csCounts.w == 0xFFFFFFFFu) {
		uint sbIdx = gid.x * 64u + tid;
		if (sbIdx < csCounts.x) {
			uint p1 = g_indirect[(asuint(csParams.y) + sbIdx) * 4u];
			if (p1 > 0u) InterlockedAdd(g_indirect[(asuint(csDims.z) + sbIdx) * 4u], p1);
		}
		return;
	}
	uint  inByte   = gid.x * 20u;
	uint4 r0       = g_visDrawsSrv.Load4(inByte);
	uint  outOff   = g_visDrawsSrv.Load(inByte + 16u);
	uint  maxRefs  = asuint(csParams.z);
	uint  safeCnt  = (outOff < maxRefs) ? min(r0.y, maxRefs - outOff) : 0u;
	for (uint i = tid; i < safeCnt; i += 64u) {
		uint absV = g_megaIbRaw.Load((r0.x + i) * 4u) + r0.z;
		g_mergedRefs.Store2((outOff + i) * 8u, uint2(absV, r0.w));
	}
}

[numthreads(64, 1, 1)]
void CsPackStaticRefs(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex)
{
	if (gid.x >= csCounts.x) return;
	uint drawIdx  = csCounts.w + gid.x;
	GpuDrawItem d = g_draws[drawIdx];
	uint idxStart = d.indexStart;
	uint idxCount = d.indexCount;
	uint baseVert = d.baseVertex;
	uint outOff   = csCounts.y + d.groupBase;
	for (uint i = tid; i < idxCount; i += 64u) {
		uint absV = g_megaIbRaw.Load((idxStart + i) * 4u) + baseVert;
		g_mergedRefs.Store2((outOff + i) * 8u, uint2(absV, drawIdx));
	}
}
)HLSL";
#endif

bool CompileEntry(const char *entry, const char *profile, std::vector<uint8_t> &dxbc)
{
#if defined(MC_HAS_PRECOMPILED_SHADERS)
	return CompileHlsl("", 0u, entry, profile, dxbc, false);
#else
	static std::string s_fullSrc;
	if (s_fullSrc.empty()) { s_fullSrc.reserve(sizeof(kRetainedHlslPart1A) + sizeof(kRetainedHlslPart1B) + sizeof(kRetainedHlslPart2)); s_fullSrc.append(kRetainedHlslPart1A, sizeof(kRetainedHlslPart1A) - 1); s_fullSrc.append(kRetainedHlslPart1B, sizeof(kRetainedHlslPart1B) - 1); s_fullSrc.append(kRetainedHlslPart2, sizeof(kRetainedHlslPart2) - 1); }
	return CompileHlsl(s_fullSrc.data(), s_fullSrc.size(), entry, profile, dxbc, false);
#endif
}

} // namespace

bool RetainedShaders::Init(ID3D11Device *dev)
{
	if (!dev) return false;
	std::vector<uint8_t> vsBc, vsMrgBc, vsSkinBc, vsIm3DBc, bc;
	auto makeVS = [&](const char *e, ID3D11VertexShader *&out, std::vector<uint8_t> *keep = nullptr) {
		std::vector<uint8_t> &v = keep ? *keep : bc;
		return CompileEntry(e, "vs_5_0", v) && SUCCEEDED(dev->CreateVertexShader(v.data(), v.size(), nullptr, &out));
	};
	auto makePS = [&](const char *e, ID3D11PixelShader *&out) {
		return CompileEntry(e, "ps_5_0", bc) && SUCCEEDED(dev->CreatePixelShader(bc.data(), bc.size(), nullptr, &out));
	};
	auto makeCS = [&](const char *e, ID3D11ComputeShader *&out) {
		return CompileEntry(e, "cs_5_0", bc) && SUCCEEDED(dev->CreateComputeShader(bc.data(), bc.size(), nullptr, &out));
	};
	if (!makeVS("VsRetainedRigid", vsRigid, &vsBc) || !makeVS("VsRetainedMerged", vsMerged, &vsMrgBc) ||
	    !makeVS("VsRetainedMergedOpaque", vsMergedOpaque) || !makeVS("VsRetainedMergedCutout", vsMergedCutout) ||
	    !makeVS("VsRetainedSkinned", vsSkinned, &vsSkinBc) || !makeVS("VsRetainedIm3D", vsIm3D, &vsIm3DBc) ||
	    !makePS("PsRetainedArray", psArray) || !makePS("PsRetainedArrayMsaa", psArrayMsaa) || !makePS("PsRetainedSingle", psSingle) || !makePS("PsRetainedSingleMsaa", psSingleMsaa) ||
	    !makePS("PsRetainedArrayOpaque", psArrayOpaque) || !makePS("PsRetainedArrayMergedOpaque", psArrayMergedOpaque) ||
	    !makePS("PsRetainedArrayMergedCutout", psArrayMergedCutout) || !makePS("PsRetainedArrayMergedCutoutMsaa", psArrayMergedCutoutMsaa) || !makePS("PsRetainedSingleOpaque", psSingleOpaque) ||
	    !makePS("PsRetainedArrayCar", psArrayCar) || !makePS("PsRetainedSingleCar", psSingleCar) ||
	    !makePS("PsRetainedIm3D", psIm3D) || !makePS("PsRetainedIm3DOpaque", psIm3DOpaque) ||
	    !makeCS("CsHiZInit4Mips", csHiZInit4) || !makeCS("CsHiZDown3Mips", csHiZDown3) ||
	    !makeCS("CsCullDraws", csCull) || !makeCS("CsCullSuperBuckets", csCullSB) ||
	    !makeCS("CsPackMergedRefs", csPackRefs) || !makeCS("CsPackStaticRefs", csPackStatic)) {
		Shutdown();
		return false;
	}

	// Slot 0: 32B CanonicalRigidVertex. Slot 1: per-instance drawIdx fetched via StartInstanceLocation.
	static constexpr D3D11_INPUT_ELEMENT_DESC kLayout[] = {
		{ "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0,  0, D3D11_INPUT_PER_VERTEX_DATA,   0 },
		{ "NORMAL",   0, DXGI_FORMAT_R32_UINT,        0, 12, D3D11_INPUT_PER_VERTEX_DATA,   0 },
		{ "COLOR",    0, DXGI_FORMAT_R32_UINT,        0, 16, D3D11_INPUT_PER_VERTEX_DATA,   0 },
		{ "COLOR",    1, DXGI_FORMAT_R32_UINT,        0, 20, D3D11_INPUT_PER_VERTEX_DATA,   0 },
		{ "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,    0, 24, D3D11_INPUT_PER_VERTEX_DATA,   0 },
		{ "TEXCOORD", 2, DXGI_FORMAT_R32_UINT,        1,  0, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
	};
	static constexpr D3D11_INPUT_ELEMENT_DESC kSkinLayout[] = {
		{ "POSITION",     0, DXGI_FORMAT_R32G32B32_FLOAT, 0,  0, D3D11_INPUT_PER_VERTEX_DATA,   0 },
		{ "NORMAL",       0, DXGI_FORMAT_R32_UINT,        0, 12, D3D11_INPUT_PER_VERTEX_DATA,   0 },
		{ "COLOR",        0, DXGI_FORMAT_R32_UINT,        0, 16, D3D11_INPUT_PER_VERTEX_DATA,   0 },
		{ "COLOR",        1, DXGI_FORMAT_R32_UINT,        0, 20, D3D11_INPUT_PER_VERTEX_DATA,   0 },
		{ "TEXCOORD",     0, DXGI_FORMAT_R32G32_FLOAT,    0, 24, D3D11_INPUT_PER_VERTEX_DATA,   0 },
		{ "BLENDWEIGHT",  0, DXGI_FORMAT_R32_UINT,        0, 32, D3D11_INPUT_PER_VERTEX_DATA,   0 },
		{ "BLENDINDICES", 0, DXGI_FORMAT_R32_UINT,        0, 36, D3D11_INPUT_PER_VERTEX_DATA,   0 },
		{ "TEXCOORD",     2, DXGI_FORMAT_R32_UINT,        1,  0, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
	};
	static constexpr D3D11_INPUT_ELEMENT_DESC kIm3DLayout[] = {
		{ "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0,  0, D3D11_INPUT_PER_VERTEX_DATA,   0 },
		{ "COLOR",    0, DXGI_FORMAT_B8G8R8A8_UNORM,  0, 12, D3D11_INPUT_PER_VERTEX_DATA,   0 },
		{ "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,    0, 16, D3D11_INPUT_PER_VERTEX_DATA,   0 },
		{ "TEXCOORD", 1, DXGI_FORMAT_R32_UINT,        0, 24, D3D11_INPUT_PER_VERTEX_DATA,   0 },
		{ "TEXCOORD", 3, DXGI_FORMAT_R32_UINT,        0, 28, D3D11_INPUT_PER_VERTEX_DATA,   0 },
		{ "TEXCOORD", 2, DXGI_FORMAT_R32_UINT,        1,  0, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
	};
	static constexpr D3D11_INPUT_ELEMENT_DESC kMergedLayout[] = {
		{ "TEXCOORD", 0, DXGI_FORMAT_R32G32_UINT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0 },
	};
	if (FAILED(dev->CreateInputLayout(kLayout, 6, vsBc.data(), vsBc.size(), &ilRigid)) ||
	    FAILED(dev->CreateInputLayout(kMergedLayout, 1, vsMrgBc.data(), vsMrgBc.size(), &ilMerged)) ||
	    FAILED(dev->CreateInputLayout(kSkinLayout, 8, vsSkinBc.data(), vsSkinBc.size(), &ilSkinned)) ||
	    FAILED(dev->CreateInputLayout(kIm3DLayout, 6, vsIm3DBc.data(), vsIm3DBc.size(), &ilIm3D))) {
		Shutdown();
		return false;
	}
	ShaderCacheFlush();
	return true;
}

void RetainedShaders::Shutdown()
{
	auto rel = [](auto *&p) { if (p) { p->Release(); p = nullptr; } };
	rel(vsRigid); rel(vsMerged); rel(vsMergedOpaque); rel(vsMergedCutout); rel(vsSkinned); rel(vsIm3D);
	rel(psArray); rel(psArrayMsaa); rel(psSingle); rel(psSingleMsaa); rel(psArrayOpaque); rel(psArrayMergedOpaque); rel(psArrayMergedCutout); rel(psArrayMergedCutoutMsaa); rel(psSingleOpaque); rel(psArrayCar); rel(psSingleCar); rel(psIm3D); rel(psIm3DOpaque);
	rel(csHiZInit4); rel(csHiZDown3); rel(csCull); rel(csCullSB); rel(csPackRefs); rel(csPackStatic);
	rel(ilRigid); rel(ilMerged); rel(ilSkinned); rel(ilIm3D);
}

} // namespace mc::gfx
