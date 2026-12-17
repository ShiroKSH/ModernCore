// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_shaders.h"
#include "shader_cache.h"
#include "../core/debug_diag.h"
#include "../core/log.h"

#include <d3dcompiler.h>
#include <stdio.h>
#include <string.h>
#include <string>
#if defined(MC_HAS_PRECOMPILED_SHADERS)
#include "precompiled_shaders.h"
#endif

namespace mc::gfx {

namespace {

#if !defined(MC_HAS_PRECOMPILED_SHADERS)
static const char kFfpVsHlsl[] = R"HLSL(
struct FfpVsIn {
	float4 pos      : POSITION0;
	float3 normal   : NORMAL0;
	float4 diffuse  : COLOR0;
	float4 specular : COLOR1;
	float4 tex0     : TEXCOORD0;
	float4 tex1     : TEXCOORD1;
	float4 tex2     : TEXCOORD2;
	float4 tex3     : TEXCOORD3;
	uint   anchorId : TEXCOORD7;
};

struct VsToPs {
	float4 pos  : SV_POSITION;
	float4 col0 : COLOR0;
	float4 col1 : COLOR1;
	float4 tex0 : TEXCOORD0;
	float4 tex1 : TEXCOORD1;
	float4 tex2 : TEXCOORD2;
	float4 tex3 : TEXCOORD3;
	float  fog  : TEXCOORD8;
};
struct VsToPsMsaa { float4 pos : SV_POSITION; float4 col0 : COLOR0; float4 col1 : COLOR1; sample float4 tex0 : TEXCOORD0; sample float4 tex1 : TEXCOORD1; float4 tex2 : TEXCOORD2; float4 tex3 : TEXCOORD3; float fog : TEXCOORD8; };

struct GpuLight {
	float4 posType;   // xyz=pos, w=type (1=POINT,2=SPOT,3=DIR)
	float4 dirRange;  // xyz=dir, w=range
	float4 diffuse;
	float4 ambient;
	float4 specular;
	float4 attenSpot; // a0,a1,a2,cosPhi2
};

cbuffer FfpVsFrameCB : register(b0) {
	row_major float4x4 mView;
	row_major float4x4 mProj;
	float4 viewport;      // vpX, vpY, 1/vpW, 1/vpH
	float4 viewportZ;     // minZ, maxZ, isOrtho (1 if ortho else 0), 0
	float4 globalAmbient;
	float4 fogParams;     // start, end, density, invRange
	float4 camPosWorld;
	GpuLight lights[8];
	float4 radarCenter;   // cx, cy, rx, ry (HUD radar screen center & radius)
	float4 radarTrig;     // cos(dYaw), sin(dYaw), 1/rx, 1/ry
	float4 localAimRot;   // xy=local player root pivot, z=sin(aimDYaw), w=cos(aimDYaw)
};

struct PassMotionDelta {
	float4 pivot;       // xyz = currRootPos, w = maxDisp
	float4 negDeltaPos; // xyz = prevRootPos - currRootPos, w = localAimFlag
	float4 backQuat;    // xyzw = unit quat (curr -> prev, w >= 0)
};
StructuredBuffer<PassMotionDelta> g_passMotions : register(t7);

cbuffer FfpVsDrawCB : register(b1) {
	row_major float4x4 mWorld;
	float4 mWorldInvT0;
	float4 mWorldInvT1;
	float4 mWorldInvT2;
	float4 matDiffuse;
	float4 matAmbient;
	float4 matSpecular;   // w=power
	float4 matEmissive;
	uint4  flags;         // x=attr+state, y=matSrc+fog+lightCnt, z=tci, w=ttf
};

cbuffer FfpVsTexCB : register(b2) {
	row_major float4x4 mTex[4];
};

cbuffer D3D9VsReproj : register(b3) {
	float4 reprojRow[4];
	float4 reprojFlags;   // x=enable, y=simProj._33, z=simProj._43
};

cbuffer World2DAnchorCB : register(b4) {
	float4 w2dAnchorDelta[512];
};

static const uint kAttrNormal    = 1u << 0;
static const uint kAttrDiffuse   = 1u << 1;
static const uint kAttrSpecular  = 1u << 2;
static const uint kAttrTex0      = 1u << 3;
static const uint kAttrTex1      = 1u << 4;
static const uint kAttrTex2      = 1u << 5;
static const uint kAttrTex3      = 1u << 6;
static const uint kStateLighting = 1u << 7;
static const uint kStateColVert  = 1u << 8;
static const uint kStateSpecEn      = 1u << 9;
static const uint kStateNormNorm    = 1u << 10;
static const uint kStateLocalViewer = 1u << 11;
static const uint kStateFogEn    = 1u << 12;

float4 PickMatCol(uint src, float4 matCol, float4 vDiff, float4 vSpec, uint f)
{
	if ((f & kStateColVert) == 0u || src == 0u) return matCol;
	if (src == 1u) return (f & kAttrDiffuse) ? vDiff : matCol;
	if (src == 2u) return (f & kAttrSpecular) ? vSpec : matCol;
	return matCol;
}

float4 EvalTexCoord(uint st, FfpVsIn inp, float3 posV, float3 normV)
{
	uint tciByte = (flags.z >> (st * 8u)) & 0xFFu;
	uint ttfByte = (flags.w >> (st * 8u)) & 0xFFu;
	uint srcIdx  = tciByte & 7u;
	uint genMode = (tciByte >> 4u) & 7u;
	uint ttfCnt  = ttfByte & 7u;

	float4 tc = float4(0, 0, 0, 1);
	bool is2d = false;
	if (genMode == 0u) {
		is2d = true;
		if (srcIdx == 0u)      tc = (flags.x & kAttrTex0) ? inp.tex0 : float4(0, 0, 0, 1);
		else if (srcIdx == 1u) tc = (flags.x & kAttrTex1) ? inp.tex1 : float4(0, 0, 0, 1);
		else if (srcIdx == 2u) tc = (flags.x & kAttrTex2) ? inp.tex2 : float4(0, 0, 0, 1);
		else                   tc = (flags.x & kAttrTex3) ? inp.tex3 : float4(0, 0, 0, 1);
	} else if (genMode == 1u) {
		tc = float4(normV, 1.0f);
	} else if (genMode == 2u) {
		tc = float4(posV, 1.0f);
	} else if (genMode == 3u) {
		tc = float4(reflect(normalize(posV + float3(0, 0, 1e-6f)), normV), 1.0f);
	} else if (genMode == 4u) {
		float3 r = reflect(normalize(posV + float3(0, 0, 1e-6f)), normV);
		float3 s = float3(r.x, r.y, r.z - 1.0f);
		float m = 2.0f * max(length(s), 1e-5f);
		tc = float4(r.x / m + 0.5f, -r.y / m + 0.5f, 0.0f, 1.0f);
		is2d = true;
	}
	if (ttfCnt > 0u) {
		float4 s = is2d ? float4(tc.x, tc.y, 1.0f, 0.0f) : float4(tc.xyz, 1.0f);
		tc = mul(s, mTex[st]);
	}
	return tc;
}

VsToPs VsFfp3D(FfpVsIn inp)
{
	VsToPs o = (VsToPs)0;
	// Camera-relative transform + double-precision Reversed-Z mProj: eliminates float32 cancellation
	// at large world coords (|posW| ~ 2500m) and aligns depth to 0.002mm with Retained GPU draws.
	float3 objRel = float3(mWorld[3][0], mWorld[3][1], mWorld[3][2]) - camPosWorld.xyz;
	float3 posRel = mul(inp.pos.xyz, (float3x3)mWorld) + objRel;
	uint motionId = (viewportZ.z < 0.5f) ? asuint(mWorldInvT0.w) : 0u;
	float4 mq = float4(0.0f, 0.0f, 0.0f, 1.0f);
	bool mRot = false, mAim = false;
	if (motionId != 0u) {
		PassMotionDelta pm = g_passMotions[motionId];
		float u = (pm.pivot.w < 0.0f) ? 1.0f : camPosWorld.w;
		if (abs(u) > 1e-4f) {
			float4 qv = lerp(float4(0.0f, 0.0f, 0.0f, 1.0f), pm.backQuat, u);
			float ql = length(qv);
			mq = (ql > 1e-5f) ? (qv / ql) : float4(0.0f, 0.0f, 0.0f, 1.0f);
			float3 pivRel = pm.pivot.xyz - camPosWorld.xyz, rel = posRel - pivRel, t = 2.0f * cross(mq.xyz, rel);
			posRel = pivRel + rel + mq.w * t + cross(mq.xyz, t) + pm.negDeltaPos.xyz * u;
			mRot = true;
		}
		if (pm.negDeltaPos.w > 0.5f && abs(localAimRot.z) > 1e-5f) {
			float2 pivRelXY = localAimRot.xy - camPosWorld.xy, r = posRel.xy - pivRelXY;
			posRel.x = pivRelXY.x + r.x * localAimRot.w - r.y * localAimRot.z;
			posRel.y = pivRelXY.y + r.x * localAimRot.z + r.y * localAimRot.w;
			mAim = true;
		}
	}
	float4 posW   = float4(posRel + camPosWorld.xyz, 1.0f);
	float4 posV   = mul(float4(posRel, 1.0f), mView);
	o.pos = mul(posV, mProj); // mProj already holds exact Reversed-Z (near=1.0, far=0.0)
	// D3D9 -> D3D11 half-pixel alignment ONLY for 2D orthographic projections (ID3DXSprite),
	// keeping 3D perspective projections 100% aligned with Retained GPU geometry.
	if (viewportZ.z > 0.5f) {
		o.pos.x += viewport.z * o.pos.w;
		o.pos.y -= viewport.w * o.pos.w;
		if (inp.anchorId != 0u) {
			float4 ad = w2dAnchorDelta[inp.anchorId & 511u];
			if (ad.z < 0.0f) { o.pos = float4(0.0f, 0.0f, -2.0f, 1.0f); return o; }
			o.pos.xy += ad.xy * o.pos.w;
		}
	}

	float3 nW = float3(0, 0, 0);
	if (flags.x & kAttrNormal) {
		nW = float3(dot(inp.normal, mWorldInvT0.xyz),
		            dot(inp.normal, mWorldInvT1.xyz),
		            dot(inp.normal, mWorldInvT2.xyz));
		if (mRot) { float3 nt = 2.0f * cross(mq.xyz, nW); nW = nW + mq.w * nt + cross(mq.xyz, nt); }
		if (mAim) { float2 rn = nW.xy; nW.x = rn.x * localAimRot.w - rn.y * localAimRot.z; nW.y = rn.x * localAimRot.z + rn.y * localAimRot.w; }
		float len = length(nW);
		if (len > 1e-6f) nW /= len;
	}
	float3 nV = mul(nW, (float3x3)mView);
	float nVLen = length(nV);
	if (nVLen > 1e-6f) nV /= nVLen;

	float4 vDiff = (flags.x & kAttrDiffuse)  ? inp.diffuse  : float4(1, 1, 1, 1);
	float4 vSpec = (flags.x & kAttrSpecular) ? inp.specular : float4(0, 0, 0, 1);

	if (flags.x & kStateLighting) {
		uint diffSrc = (flags.y >> 0u) & 3u;
		uint ambSrc  = (flags.y >> 2u) & 3u;
		uint specSrc = (flags.y >> 4u) & 3u;
		uint emisSrc = (flags.y >> 6u) & 3u;
		uint lCount  = (flags.y >> 16u) & 15u;

		float4 dMat = PickMatCol(diffSrc, matDiffuse, vDiff, vSpec, flags.x);
		float4 aMat = PickMatCol(ambSrc,  matAmbient, vDiff, vSpec, flags.x);
		float4 sMat = PickMatCol(specSrc, matSpecular, vDiff, vSpec, flags.x);
		float4 eMat = PickMatCol(emisSrc, matEmissive, vDiff, vSpec, flags.x);

		float3 accDiff = eMat.rgb + aMat.rgb * globalAmbient.rgb;
		float3 accSpec = float3(0, 0, 0);
		float3 infViewDir = -normalize(float3(mView[0][2], mView[1][2], mView[2][2]) + float3(0, 0, 1e-6f));
		float3 viewDir = (flags.x & kStateLocalViewer) ? normalize(-posRel + float3(0, 0, 1e-6f)) : infViewDir;

		[loop]
		for (uint i = 0u; i < lCount; ++i) {
			uint lType = (uint)lights[i].posType.w;
			float3 lDir = float3(0, 0, 1);
			float att = 1.0f;
			if (lType == 3u) {
				lDir = -lights[i].dirRange.xyz;
			} else {
				float3 toL = lights[i].posType.xyz - posW.xyz;
				float dist = length(toL);
				if (dist > lights[i].dirRange.w || dist < 1e-5f) continue;
				lDir = toL / dist;
				att = 1.0f / max(lights[i].attenSpot.x + lights[i].attenSpot.y * dist + lights[i].attenSpot.z * dist * dist, 1e-5f);
			}
			float ndotl = max(dot(nW, lDir), 0.0f);
			accDiff += att * (aMat.rgb * lights[i].ambient.rgb + dMat.rgb * lights[i].diffuse.rgb * ndotl);
			if ((flags.x & kStateSpecEn) && ndotl > 0.0f && matSpecular.w > 0.0f) {
				float3 halfV = normalize(lDir + viewDir);
				float sp = pow(max(dot(nW, halfV), 0.0f), matSpecular.w);
				accSpec += att * sMat.rgb * lights[i].specular.rgb * sp;
			}
		}
		o.col0 = float4(saturate(accDiff), saturate(dMat.a));
		o.col1 = float4(saturate(accSpec), 1.0f);
	} else {
		o.col0 = vDiff;
		o.col1 = vSpec;
	}

	o.tex0 = EvalTexCoord(0u, inp, posV.xyz, nV);
	o.tex1 = EvalTexCoord(1u, inp, posV.xyz, nV);
	o.tex2 = EvalTexCoord(2u, inp, posV.xyz, nV);
	o.tex3 = EvalTexCoord(3u, inp, posV.xyz, nV);

	float fogF = 1.0f;
	if (flags.x & kStateFogEn) {
		uint fMode = (flags.y >> 8u) & 3u;
		float fd = abs(posV.z);
		if (fMode == 3u)      fogF = (fogParams.w > 0.0f) ? saturate((fogParams.y - fd) * fogParams.w) : ((fogParams.w < 0.0f && fd >= fogParams.y) ? 0.0f : 1.0f);
		else if (fMode == 1u) fogF = exp(-fd * fogParams.z);
		else if (fMode == 2u) fogF = exp(-fd * fd * fogParams.z * fogParams.z);
	}
	o.fog = fogF;
	return o;
}

float4 PickRhwTex(uint st, FfpVsIn inp)
{
	uint srcIdx = (flags.z >> (st * 8u)) & 7u;
	if (srcIdx == 0u)      return (flags.x & kAttrTex0) ? inp.tex0 : float4(0, 0, 0, 1);
	else if (srcIdx == 1u) return (flags.x & kAttrTex1) ? inp.tex1 : float4(0, 0, 0, 1);
	else if (srcIdx == 2u) return (flags.x & kAttrTex2) ? inp.tex2 : float4(0, 0, 0, 1);
	return (flags.x & kAttrTex3) ? inp.tex3 : float4(0, 0, 0, 1);
}

VsToPs VsFfpRHW(FfpVsIn inp)
{
	VsToPs o = (VsToPs)0;
	float2 sp = inp.pos.xy;
	if (viewportZ.w > 0.5f) {
		float2 rel = (sp - radarCenter.xy) * radarTrig.zw;
		float2 rot = float2(rel.x * radarTrig.x - rel.y * radarTrig.y,
		                    rel.x * radarTrig.y + rel.y * radarTrig.x);
		sp = radarCenter.xy + rot * radarCenter.zw;
	}
	// D3D9 pixel-center offset (-0.5) converted to D3D11 NDC, preserving viewport MinZ/MaxZ and RHW perspective w.
	float x = ((sp.x + 0.5f) - viewport.x) * viewport.z * 2.0f - 1.0f;
	float y = 1.0f - ((sp.y + 0.5f) - viewport.y) * viewport.w * 2.0f;
	float zSpan = viewportZ.y - viewportZ.x;
	float zNdc = (zSpan > 1e-6f) ? saturate((inp.pos.z - viewportZ.x) / zSpan) : saturate(inp.pos.z);
	float invRhw = (inp.pos.w > 1e-6f) ? (1.0f / inp.pos.w) : 1.0f;
	float denom = reprojFlags.y - zNdc;
	bool isFlat2dMid = (abs(inp.pos.w - 1.0f) < 1e-4f && abs(zNdc - 0.5f) < 1e-3f);
	if (reprojFlags.x > 0.5f && inp.anchorId == 0u && !isFlat2dMid &&
	    zNdc > 1e-4f && zNdc < 0.999999f && reprojFlags.z < -1e-5f && denom > 1e-6f) {
		// Recover true view-space W directly from projected zNdc = simProj._33 + simProj._43 / viewZ.
		// Immune to GTA:SA / Project2DFX scaling RHW as 20.0 / viewZ (which previously shifted depth 20x closer).
		float trueW = -reprojFlags.z / denom;
		if (trueW > 0.05f && trueW < 20000.0f) {
			float4 simClip = float4(x * trueW, y * trueW, zNdc * trueW, trueW);
			float4 liveClip = float4(dot(simClip, reprojRow[0]), dot(simClip, reprojRow[1]),
			                         dot(simClip, reprojRow[2]), dot(simClip, reprojRow[3]));
			o.pos = (liveClip.w > 0.05f) ? float4(liveClip.x, liveClip.y, liveClip.w - liveClip.z, liveClip.w)
			                             : float4(liveClip.x, liveClip.y, 1.0f, -1.0f);
		} else {
			o.pos = float4(x, y, 1.0f - zNdc, 1.0f) * invRhw;
		}
	} else {
		o.pos = float4(x, y, 1.0f - zNdc, 1.0f) * invRhw;
		if (inp.anchorId != 0u) {
			float4 ad = w2dAnchorDelta[inp.anchorId & 511u];
			if (ad.z < 0.0f) { o.pos = float4(0.0f, 0.0f, -2.0f, 1.0f); return o; }
			o.pos.xy += ad.xy * o.pos.w;
		}
	}
	o.col0 = (flags.x & kAttrDiffuse)  ? inp.diffuse  : float4(1, 1, 1, 1);
	o.col1 = (flags.x & kAttrSpecular) ? inp.specular : float4(0, 0, 0, 1);
	o.tex0 = PickRhwTex(0u, inp);
	o.tex1 = PickRhwTex(1u, inp);
	o.tex2 = PickRhwTex(2u, inp);
	o.tex3 = PickRhwTex(3u, inp);
	o.fog  = 1.0f;
	return o;
}
)HLSL";

static const char kFfpPsHlsl[] = R"HLSL(
struct VsToPs {
	float4 pos  : SV_POSITION;
	float4 col0 : COLOR0;
	float4 col1 : COLOR1;
	float4 tex0 : TEXCOORD0;
	float4 tex1 : TEXCOORD1;
	float4 tex2 : TEXCOORD2;
	float4 tex3 : TEXCOORD3;
	float  fog  : TEXCOORD8;
};
struct VsToPsMsaa { float4 pos : SV_POSITION; float4 col0 : COLOR0; float4 col1 : COLOR1; sample float4 tex0 : TEXCOORD0; sample float4 tex1 : TEXCOORD1; float4 tex2 : TEXCOORD2; float4 tex3 : TEXCOORD3; float fog : TEXCOORD8; };

cbuffer FfpPsCB : register(b0) {
	float4 psFogColor;       // rgb = fog color
	float4 psTexFactor;
	uint4  psFlags;          // x=alphaTest(bit0)+func(1..4)+fog(bit5)+specEn(bit6)+stageCnt(8..11)+texMask(12..15), y=alphaRef8(0..255), z=projMask(4x4bits)
	uint4  stageColorOp;     // 4 stages packed: op | (arg1<<8) | (arg2<<16) | (arg0<<24)
	uint4  stageAlphaOp;
	uint4  stageConst;       // 4 stages packed D3DCOLOR (0xAARRGGBB) for D3DTSS_CONSTANT / D3DTA_CONSTANT
	float4 psFogParams;      // x=fogEnd, y=invSpan, z=density, w=0(vertex)|1..3(persp W-fog)|5..7(ortho Z-fog)
};

cbuffer PsCfCB : register(b2) {
	float4 psCfMul;          // rgb = 1 + kRgb for zero-pass in-shader ColourFilter fold, (1,1,1) otherwise
};

Texture2D    g_tex0 : register(t0);
Texture2D    g_tex1 : register(t1);
Texture2D    g_tex2 : register(t2);
Texture2D    g_tex3 : register(t3);
SamplerState g_smp0 : register(s0);
SamplerState g_smp1 : register(s1);
SamplerState g_smp2 : register(s2);
SamplerState g_smp3 : register(s3);

float4 UnpackD3dColor(uint c)
{
	return float4((c >> 16u) & 255u, (c >> 8u) & 255u, c & 255u, (c >> 24u) & 255u) * (1.0f / 255.0f);
}

float4 PickTssArg(uint arg, float4 cur, float4 diff, float4 spec, float4 tex, float4 tfac, float4 stConst)
{
	uint base = arg & 0x0Fu;
	float4 v = cur;
	if (base == 0u)      v = diff;
	else if (base == 1u) v = cur;
	else if (base == 2u) v = tex;
	else if (base == 3u) v = tfac;
	else if (base == 4u) v = spec;
	else if (base == 6u) v = stConst;
	if (arg & 0x10u) v = 1.0f - v;   // D3DTA_COMPLEMENT
	if (arg & 0x20u) v = v.aaaa;     // D3DTA_ALPHAREPLICATE
	return v;
}

float3 EvalColorOp(uint op, float4 a1, float4 a2, float4 a0, float4 cur, float4 diff, float4 tex)
{
	if (op == 2u)  return a1.rgb;                                                // SELECTARG1
	if (op == 3u)  return a2.rgb;                                                // SELECTARG2
	if (op == 4u)  return a1.rgb * a2.rgb;                                       // MODULATE
	if (op == 5u)  return saturate(a1.rgb * a2.rgb * 2.0f);                      // MODULATE2X
	if (op == 6u)  return saturate(a1.rgb * a2.rgb * 4.0f);                      // MODULATE4X
	if (op == 7u)  return saturate(a1.rgb + a2.rgb);                             // ADD
	if (op == 8u)  return saturate(a1.rgb + a2.rgb - 0.5f);                      // ADDSIGNED
	if (op == 9u)  return saturate((a1.rgb + a2.rgb - 0.5f) * 2.0f);             // ADDSIGNED2X
	if (op == 10u) return saturate(a1.rgb - a2.rgb);                             // SUBTRACT
	if (op == 11u) return saturate(a1.rgb + a2.rgb - a1.rgb * a2.rgb);           // ADDSMOOTH
	if (op == 12u) return lerp(a2.rgb, a1.rgb, diff.a);                          // BLENDDIFFUSEALPHA
	if (op == 13u) return lerp(a2.rgb, a1.rgb, tex.a);                           // BLENDTEXTUREALPHA
	if (op == 14u) return lerp(a2.rgb, a1.rgb, psTexFactor.a);                   // BLENDFACTORALPHA
	if (op == 15u) return saturate(a1.rgb + a2.rgb * (1.0f - tex.a));            // BLENDTEXTUREALPHAPM
	if (op == 16u) return lerp(a2.rgb, a1.rgb, cur.a);                           // BLENDCURRENTALPHA
	if (op == 18u) return saturate(a1.rgb + a1.a * a2.rgb);                      // MODULATEALPHA_ADDCOLOR
	if (op == 19u) return saturate(a1.rgb * a2.rgb + a1.a);                      // MODULATECOLOR_ADDALPHA
	if (op == 20u) return saturate((1.0f - a1.a) * a2.rgb + a1.rgb);             // MODULATEINVALPHA_ADDCOLOR
	if (op == 21u) return saturate((1.0f - a1.rgb) * a2.rgb + a1.a);             // MODULATEINVCOLOR_ADDALPHA
	if (op == 24u) { float d = saturate(dot(a1.rgb * 2.0f - 1.0f, a2.rgb * 2.0f - 1.0f)); return float3(d, d, d); } // DOTPRODUCT3
	if (op == 25u) return saturate(a1.rgb * a2.rgb + a0.rgb);                    // MULTIPLYADD
	if (op == 26u) return lerp(a2.rgb, a1.rgb, a0.rgb);                          // LERP
	return a1.rgb * a2.rgb;
}

float EvalAlphaOp(uint op, float4 a1, float4 a2, float4 a0, float4 cur, float4 diff, float4 tex)
{
	if (op == 2u)  return a1.a;
	if (op == 3u)  return a2.a;
	if (op == 4u)  return a1.a * a2.a;
	if (op == 5u)  return saturate(a1.a * a2.a * 2.0f);
	if (op == 6u)  return saturate(a1.a * a2.a * 4.0f);
	if (op == 7u)  return saturate(a1.a + a2.a);
	if (op == 8u)  return saturate(a1.a + a2.a - 0.5f);
	if (op == 9u)  return saturate((a1.a + a2.a - 0.5f) * 2.0f);
	if (op == 10u) return saturate(a1.a - a2.a);
	if (op == 11u) return saturate(a1.a + a2.a - a1.a * a2.a);
	if (op == 12u) return lerp(a2.a, a1.a, diff.a);
	if (op == 13u) return lerp(a2.a, a1.a, tex.a);
	if (op == 14u) return lerp(a2.a, a1.a, psTexFactor.a);
	if (op == 15u) return saturate(a1.a + a2.a * (1.0f - tex.a));
	if (op == 16u) return lerp(a2.a, a1.a, cur.a);
	if (op == 25u) return saturate(a1.a * a2.a + a0.a);
	if (op == 26u) return lerp(a2.a, a1.a, a0.a);
	return a1.a * a2.a;
}

float2 ApplyProjUv(float4 tc, uint projMode)
{
	if (projMode == 3u) {
		float q = (tc.z >= 0.0f) ? max(tc.z, 1e-6f) : min(tc.z, -1e-6f);
		return tc.xy / q;
	}
	if (projMode == 4u) {
		float q = (tc.w >= 0.0f) ? max(tc.w, 1e-6f) : min(tc.w, -1e-6f);
		return tc.xy / q;
	}
	return tc.xy;
}

bool PassFfpAlphaTest(float a)
{
	uint fn   = (psFlags.x >> 1u) & 0xFu;
	uint a8   = (uint)floor(saturate(a) * 255.0f + 0.5f);
	uint ref8 = psFlags.y & 0xFFu;
	if (fn == 5u) return (a8 >  ref8);
	if (fn == 7u) return (a8 >= ref8);
	if (fn == 1u) return false;
	if (fn == 2u) return (a8 <  ref8);
	if (fn == 3u) return (a8 == ref8);
	if (fn == 4u) return (a8 <= ref8);
	if (fn == 6u) return (a8 != ref8);
	return true;
}

float EvalFfpFog(VsToPs inp)
{
	float wm = psFogParams.w;
	if (wm < 0.5f) return saturate(inp.fog);
	float d = (wm < 4.5f) ? rcp(max(abs(inp.pos.w), 1e-6f)) : saturate(1.0f - inp.pos.z);
	float m = (wm < 4.5f) ? wm : (wm - 4.0f);
	if (m < 1.5f) return (psFogParams.y != 0.0f) ? saturate((psFogParams.x - d) * psFogParams.y) : ((d < psFogParams.x) ? 1.0f : 0.0f);
	float e = d * psFogParams.z;
	return (m < 2.5f) ? exp(-e) : exp(-e * e);
}

float4 PsFfp(VsToPs inp) : SV_TARGET
{
	const float4 diffCol = saturate(inp.col0);
	const float4 specCol = saturate(inp.col1);
	float4 cur = diffCol;
	uint stageCnt = (psFlags.x >> 8u) & 7u;
	uint texMask  = (psFlags.x >> 12u) & 15u;
	bool alphaActive = true;

	[unroll]
	for (uint s = 0u; s < 4u; ++s) {
		if (s >= stageCnt) break;
		uint cop = (stageColorOp[s] & 0xFFu);
		if (cop <= 1u) break; // D3DTOP_DISABLE

		const bool hasTex = (texMask & (1u << s)) != 0u;
		uint pMode = (psFlags.z >> (s * 4u)) & 0xFu;
		float4 tex = float4(1, 1, 1, 1);
		if (hasTex) {
			if (s == 0u)      tex = g_tex0.Sample(g_smp0, ApplyProjUv(inp.tex0, pMode));
			else if (s == 1u) tex = g_tex1.Sample(g_smp1, ApplyProjUv(inp.tex1, pMode));
			else if (s == 2u) tex = g_tex2.Sample(g_smp2, ApplyProjUv(inp.tex2, pMode));
			else              tex = g_tex3.Sample(g_smp3, ApplyProjUv(inp.tex3, pMode));
		}

		uint cA1 = (stageColorOp[s] >> 8u) & 0xFFu;
		uint cA2 = (stageColorOp[s] >> 16u) & 0xFFu;
		uint cA0 = (stageColorOp[s] >> 24u) & 0xFFu;
		bool cUsesTex = ((cop != 3u) && ((cA1 & 0x0Fu) == 2u)) ||
		                ((cop >= 3u) && ((cA2 & 0x0Fu) == 2u)) ||
		                ((cop == 25u || cop == 26u) && ((cA0 & 0x0Fu) == 2u)) ||
		                (cop == 13u || cop == 15u);

		float4 stConst = UnpackD3dColor(stageConst[s]);
		float3 outRgb = cur.rgb;
		if (hasTex || !cUsesTex) {
			float4 ca1 = PickTssArg(cA1, cur, diffCol, specCol, tex, psTexFactor, stConst);
			float4 ca2 = PickTssArg(cA2, cur, diffCol, specCol, tex, psTexFactor, stConst);
			float4 ca0 = PickTssArg(cA0, cur, diffCol, specCol, tex, psTexFactor, stConst);
			outRgb = EvalColorOp(cop, ca1, ca2, ca0, cur, diffCol, tex);
		}
		float outA = cur.a;

		uint aop = (stageAlphaOp[s] & 0xFFu);
		if (aop <= 1u) {
			alphaActive = false;
		} else if (alphaActive) {
			uint aA1 = (stageAlphaOp[s] >> 8u) & 0xFFu;
			uint aA2 = (stageAlphaOp[s] >> 16u) & 0xFFu;
			uint aA0 = (stageAlphaOp[s] >> 24u) & 0xFFu;
			bool aUsesTex = ((aop != 3u) && ((aA1 & 0x0Fu) == 2u)) ||
			                ((aop >= 3u) && ((aA2 & 0x0Fu) == 2u)) ||
			                ((aop == 25u || aop == 26u) && ((aA0 & 0x0Fu) == 2u)) ||
			                (aop == 13u || aop == 15u);
			if (hasTex || !aUsesTex) {
				float4 aa1 = PickTssArg(aA1, cur, diffCol, specCol, tex, psTexFactor, stConst);
				float4 aa2 = PickTssArg(aA2, cur, diffCol, specCol, tex, psTexFactor, stConst);
				float4 aa0 = PickTssArg(aA0, cur, diffCol, specCol, tex, psTexFactor, stConst);
				outA = EvalAlphaOp(aop, aa1, aa2, aa0, cur, diffCol, tex);
			}
		}
		cur = float4(outRgb, outA);
	}

	if (psFlags.x & (1u << 6u))
		cur.rgb = saturate(cur.rgb + specCol.rgb);

	if ((psFlags.x & 1u) && !PassFfpAlphaTest(cur.a))
		discard;

	if (psFlags.x & (1u << 5u))
		cur.rgb = lerp(psFogColor.rgb, cur.rgb, EvalFfpFog(inp));

	cur.rgb = saturate(cur.rgb) * psCfMul.rgb;
	if (psFlags.x & 128u) cur.a = 1.0f;
	return cur;
}

// Fast-path FFP pixel shaders: restore hardware Early-Z and eliminate 4-stage uber-PS branching
// on standard textured/colored HUD, CEF tiles, fonts, and 3D FFP passthrough draws.
[earlydepthstencil]
float4 PsFfpTexModNoAT(VsToPs inp) : SV_TARGET
{
	float4 cur = g_tex0.Sample(g_smp0, inp.tex0.xy) * saturate(inp.col0);
	if (psFlags.x & (1u << 6u))
		cur.rgb = saturate(cur.rgb + saturate(inp.col1).rgb);
	if (psFlags.x & (1u << 5u))
		cur.rgb = lerp(psFogColor.rgb, cur.rgb, EvalFfpFog(inp));
	cur.rgb = saturate(cur.rgb) * psCfMul.rgb;
	if (psFlags.x & 128u) cur.a = 1.0f;
	return cur;
}

float4 PsFfpTexModAT(VsToPs inp) : SV_TARGET
{
	float4 cur = g_tex0.Sample(g_smp0, inp.tex0.xy) * saturate(inp.col0);
	if (psFlags.x & (1u << 6u))
		cur.rgb = saturate(cur.rgb + saturate(inp.col1).rgb);
	if (!PassFfpAlphaTest(cur.a)) discard;
	if (psFlags.x & (1u << 5u))
		cur.rgb = lerp(psFogColor.rgb, cur.rgb, EvalFfpFog(inp));
	cur.rgb = saturate(cur.rgb) * psCfMul.rgb;
	if (psFlags.x & 128u) cur.a = 1.0f;
	return cur;
}
float4 PsFfpTexModATMsaa(VsToPsMsaa inp) : SV_TARGET
{
	VsToPs t = { inp.pos, inp.col0, inp.col1, inp.tex0, inp.tex1, inp.tex2, inp.tex3, inp.fog };
	return PsFfpTexModAT(t);
}
float4 PsFfpATMsaa(VsToPsMsaa inp) : SV_TARGET
{
	VsToPs t = { inp.pos, inp.col0, inp.col1, inp.tex0, inp.tex1, inp.tex2, inp.tex3, inp.fog };
	return PsFfp(t);
}

[earlydepthstencil]
float4 PsFfpTexOnlyNoAT(VsToPs inp) : SV_TARGET
{
	float4 cur = g_tex0.Sample(g_smp0, inp.tex0.xy);
	if (psFlags.x & (1u << 6u))
		cur.rgb = saturate(cur.rgb + saturate(inp.col1).rgb);
	if (psFlags.x & (1u << 5u))
		cur.rgb = lerp(psFogColor.rgb, cur.rgb, EvalFfpFog(inp));
	cur.rgb = saturate(cur.rgb) * psCfMul.rgb;
	if (psFlags.x & 128u) cur.a = 1.0f;
	return cur;
}

[earlydepthstencil]
float4 PsFfpColorNoAT(VsToPs inp) : SV_TARGET
{
	float4 cur = saturate(inp.col0);
	if (psFlags.x & (1u << 6u))
		cur.rgb = saturate(cur.rgb + saturate(inp.col1).rgb);
	if (psFlags.x & (1u << 5u))
		cur.rgb = lerp(psFogColor.rgb, cur.rgb, EvalFfpFog(inp));
	cur.rgb = saturate(cur.rgb) * psCfMul.rgb;
	if (psFlags.x & 128u) cur.a = 1.0f;
	return cur;
}

float4 PsFfpColorAT(VsToPs inp) : SV_TARGET
{
	float4 cur = saturate(inp.col0);
	if (psFlags.x & (1u << 6u))
		cur.rgb = saturate(cur.rgb + saturate(inp.col1).rgb);
	if (!PassFfpAlphaTest(cur.a)) discard;
	if (psFlags.x & (1u << 5u))
		cur.rgb = lerp(psFogColor.rgb, cur.rgb, EvalFfpFog(inp));
	cur.rgb = saturate(cur.rgb) * psCfMul.rgb;
	if (psFlags.x & 128u) cur.a = 1.0f;
	return cur;
}

[earlydepthstencil]
float4 PsFfpTfacNoAT(VsToPs inp) : SV_TARGET
{
	float4 cur = psTexFactor;
	if (psFlags.x & (1u << 5u))
		cur.rgb = lerp(psFogColor.rgb, cur.rgb, EvalFfpFog(inp));
	cur.rgb = saturate(cur.rgb) * psCfMul.rgb;
	if (psFlags.x & 128u) cur.a = 1.0f;
	return cur;
}

float4 PsFfpTfacTexAlphaAT(VsToPs inp) : SV_TARGET
{
	float4 cur = float4(psTexFactor.rgb, g_tex0.Sample(g_smp0, inp.tex0.xy).a * psTexFactor.a);
	if ((psFlags.x & 1u) && !PassFfpAlphaTest(cur.a)) discard;
	if (psFlags.x & (1u << 5u))
		cur.rgb = lerp(psFogColor.rgb, cur.rgb, EvalFfpFog(inp));
	cur.rgb = saturate(cur.rgb) * psCfMul.rgb;
	if (psFlags.x & 128u) cur.a = 1.0f;
	return cur;
}

[earlydepthstencil]
float4 PsFfpConstTexAlpha(VsToPs inp) : SV_TARGET
{
	float4 d = saturate(inp.col0), st = UnpackD3dColor(stageConst[0]);
	float4 cur = float4(st.rgb * d.rgb, g_tex0.Sample(g_smp0, inp.tex0.xy).a * d.a);
	if (psFlags.x & (1u << 5u))
		cur.rgb = lerp(psFogColor.rgb, cur.rgb, EvalFfpFog(inp));
	cur.rgb = saturate(cur.rgb) * psCfMul.rgb;
	if (psFlags.x & 128u) cur.a = 1.0f;
	return cur;
}

[earlydepthstencil]
float4 PsFfpCarEnvNoAT(VsToPs inp) : SV_TARGET
{
	float4 cur = g_tex0.Sample(g_smp0, inp.tex0.xy) * saturate(inp.col0);
	float3 env = g_tex1.Sample(g_smp1, inp.tex1.xy).rgb;
	cur.rgb = saturate(cur.rgb + env * psTexFactor.rgb);
	if (psFlags.x & (1u << 6u))
		cur.rgb = saturate(cur.rgb + saturate(inp.col1).rgb);
	if (psFlags.x & (1u << 5u))
		cur.rgb = lerp(psFogColor.rgb, cur.rgb, EvalFfpFog(inp));
	cur.rgb = saturate(cur.rgb) * psCfMul.rgb;
	if (psFlags.x & 128u) cur.a = 1.0f;
	return cur;
}

float4 PsFfpCarEnvAT(VsToPs inp) : SV_TARGET
{
	float4 cur = g_tex0.Sample(g_smp0, inp.tex0.xy) * saturate(inp.col0);
	float3 env = g_tex1.Sample(g_smp1, inp.tex1.xy).rgb;
	cur.rgb = saturate(cur.rgb + env * psTexFactor.rgb);
	if (psFlags.x & (1u << 6u))
		cur.rgb = saturate(cur.rgb + saturate(inp.col1).rgb);
	if (!PassFfpAlphaTest(cur.a)) discard;
	if (psFlags.x & (1u << 5u))
		cur.rgb = lerp(psFogColor.rgb, cur.rgb, EvalFfpFog(inp));
	cur.rgb = saturate(cur.rgb) * psCfMul.rgb;
	if (psFlags.x & 128u) cur.a = 1.0f;
	return cur;
}

struct BlitOut {
	float4 pos : SV_POSITION;
	float2 uv  : TEXCOORD0;
};

cbuffer BlitRectCB : register(b0) {
	float4 blitColorOrUv;
	float4 blitParams;
};

BlitOut VsBlit(uint vid : SV_VertexID)
{
	BlitOut o;
	o.uv  = float2((vid << 1) & 2, vid & 2);
	o.pos = float4(o.uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
	return o;
}

BlitOut VsBlitRect(uint vid : SV_VertexID)
{
	BlitOut o;
	float2 q = float2((vid << 1) & 2, vid & 2);
	o.uv  = blitColorOrUv.xy + q * blitColorOrUv.zw;
	o.pos = float4(q * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), blitParams.x, 1.0f);
	return o;
}

struct HudTileIn {
	float2 pos : POSITION0;
	float2 uv  : TEXCOORD0;
};

BlitOut VsHudTile(HudTileIn inp)
{
	BlitOut o;
	o.pos = float4(inp.pos, 0.0f, 1.0f);
	o.uv  = inp.uv;
	return o;
}

float4 PsBlit(BlitOut inp) : SV_TARGET
{
	return g_tex0.Sample(g_smp0, inp.uv);
}

float4 PsBlitGamma(BlitOut inp) : SV_TARGET
{
	float4 c = g_tex0.Sample(g_smp0, inp.uv);
	float3 u = saturate(c.rgb) * (255.0f / 256.0f) + (0.5f / 256.0f);
	float r = g_tex1.SampleLevel(g_smp1, float2(u.r, 0.5f), 0.0f).r;
	float g = g_tex1.SampleLevel(g_smp1, float2(u.g, 0.5f), 0.0f).g;
	float b = g_tex1.SampleLevel(g_smp1, float2(u.b, 0.5f), 0.0f).b;
	return float4(r, g, b, c.a);
}

float4 PsSolid(BlitOut inp) : SV_TARGET
{
	return blitColorOrUv;
}

float4 PsHudComp(BlitOut inp) : SV_TARGET
{
	float4 c = g_tex0.Sample(g_smp0, inp.uv);
	if (all(c == 0.0f)) discard;
	return c;
}
)HLSL";
#else
static const char kFfpVsHlsl[] = "";
static const char kFfpPsHlsl[] = "";
#endif

} // namespace

bool CompileHlsl(const char *src, size_t len, const char *entry, const char *profile,
                 std::vector<uint8_t> &outDxbc, bool silent)
{
#if defined(MC_HAS_PRECOMPILED_SHADERS)
	{
		const uint8_t *prePtr = nullptr;
		size_t preSz = 0;
		if (entry && profile && LookupPrecompiledDxbc(entry, profile, prePtr, preSz)) {
			outDxbc.assign(prePtr, prePtr + preSz);
			return true;
		}
	}
#endif
	if (ShaderCacheLookup(src, len, entry, profile, outDxbc))
		return true;
	LARGE_INTEGER t0{}, t1{}, fq{};
	QueryPerformanceCounter(&t0);
	ID3DBlob *code = nullptr;
	ID3DBlob *err  = nullptr;
	const HRESULT hr = D3DCompile(src, len, "ModernCore", nullptr, nullptr, entry, profile,
	                              D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &err);
	QueryPerformanceCounter(&t1);
	QueryPerformanceFrequency(&fq);
	if (fq.QuadPart > 0) {
		const float ms = static_cast<float>(static_cast<double>(t1.QuadPart - t0.QuadPart) * 1000.0 /
		                                    static_cast<double>(fq.QuadPart));
		if (ms >= 3.0f)
			LogInfo("CompileHlsl slow: %s/%s took %.1fms", entry ? entry : "?", profile ? profile : "?", ms);
	}
	if (FAILED(hr) || !code) {
		if (!silent) {
			Diag().shaderFail.fetch_add(1u, std::memory_order_relaxed);
			if (err) {
				LogError("HLSL compile failed (%s/%s): %s", entry, profile,
				         reinterpret_cast<const char *>(err->GetBufferPointer()));
			}
		}
		if (err) err->Release();
		if (code) code->Release();
		return false;
	}
	const auto *p = reinterpret_cast<const uint8_t *>(code->GetBufferPointer());
	outDxbc.assign(p, p + code->GetBufferSize());
	code->Release();
	if (err) err->Release();
	ShaderCacheStore(src, len, entry, profile, outDxbc);
	return true;
}

bool FfpShaders::Init(ID3D11Device *dev)
{
	if (!dev) return false;
	const size_t vsLen = sizeof(kFfpVsHlsl) - 1;
	const size_t psLen = sizeof(kFfpPsHlsl) - 1;
	std::vector<uint8_t> psDxbc, psAtMsaaBc, psTexModNoAtBc, psTexModAtBc, psTexModAtMsaaBc, psTexOnlyNoAtBc, psColorNoAtBc;
	std::vector<uint8_t> psColorAtBc, psTfacNoAtBc, psTfacTexAlphaAtBc, psConstTexAlphaBc, psCarEnvNoAtBc, psCarEnvAtBc;
	std::vector<uint8_t> blitVsDxbc, blitRectVsDxbc, hudTileVsDxbc, blitPsDxbc, blitGammaPsDxbc, solidPsDxbc, hudCompPsDxbc;

	if (!CompileHlsl(kFfpVsHlsl, vsLen, "VsFfp3D",             "vs_5_0", vs3dDxbc)           ||
	    !CompileHlsl(kFfpVsHlsl, vsLen, "VsFfpRHW",            "vs_5_0", vsRhwDxbc)          ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "PsFfp",               "ps_5_0", psDxbc)             ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "PsFfpATMsaa",         "ps_5_0", psAtMsaaBc)         ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "PsFfpTexModNoAT",     "ps_5_0", psTexModNoAtBc)     ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "PsFfpTexModAT",       "ps_5_0", psTexModAtBc)       ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "PsFfpTexModATMsaa",   "ps_5_0", psTexModAtMsaaBc)   ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "PsFfpTexOnlyNoAT",    "ps_5_0", psTexOnlyNoAtBc)    ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "PsFfpColorNoAT",      "ps_5_0", psColorNoAtBc)      ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "PsFfpColorAT",        "ps_5_0", psColorAtBc)        ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "PsFfpTfacNoAT",       "ps_5_0", psTfacNoAtBc)       ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "PsFfpTfacTexAlphaAT", "ps_5_0", psTfacTexAlphaAtBc) ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "PsFfpConstTexAlpha",  "ps_5_0", psConstTexAlphaBc)  ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "PsFfpCarEnvNoAT",     "ps_5_0", psCarEnvNoAtBc)     ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "PsFfpCarEnvAT",       "ps_5_0", psCarEnvAtBc)       ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "VsBlit",              "vs_5_0", blitVsDxbc)         ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "VsBlitRect",          "vs_5_0", blitRectVsDxbc)     ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "VsHudTile",           "vs_5_0", hudTileVsDxbc)      ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "PsBlit",              "ps_5_0", blitPsDxbc)         ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "PsBlitGamma",         "ps_5_0", blitGammaPsDxbc)    ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "PsSolid",             "ps_5_0", solidPsDxbc)        ||
	    !CompileHlsl(kFfpPsHlsl, psLen, "PsHudComp",           "ps_5_0", hudCompPsDxbc)) {
		return false;
	}

	static constexpr D3D11_INPUT_ELEMENT_DESC kHudTileElems[2] = {
		{ "POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0 },
		{ "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 8, D3D11_INPUT_PER_VERTEX_DATA, 0 },
	};
	if (FAILED(dev->CreateVertexShader(vs3dDxbc.data(),           vs3dDxbc.size(),           nullptr, &vs3d))                ||
	    FAILED(dev->CreateVertexShader(vsRhwDxbc.data(),          vsRhwDxbc.size(),          nullptr, &vsRhw))               ||
	    FAILED(dev->CreatePixelShader(psDxbc.data(),              psDxbc.size(),             nullptr, &psFfp))               ||
	    FAILED(dev->CreatePixelShader(psAtMsaaBc.data(),          psAtMsaaBc.size(),         nullptr, &psFfpATMsaa))         ||
	    FAILED(dev->CreatePixelShader(psTexModNoAtBc.data(),      psTexModNoAtBc.size(),     nullptr, &psFfpTexModNoAT))     ||
	    FAILED(dev->CreatePixelShader(psTexModAtBc.data(),        psTexModAtBc.size(),       nullptr, &psFfpTexModAT))       ||
	    FAILED(dev->CreatePixelShader(psTexModAtMsaaBc.data(),    psTexModAtMsaaBc.size(),   nullptr, &psFfpTexModATMsaa))   ||
	    FAILED(dev->CreatePixelShader(psTexOnlyNoAtBc.data(),     psTexOnlyNoAtBc.size(),    nullptr, &psFfpTexOnlyNoAT))    ||
	    FAILED(dev->CreatePixelShader(psColorNoAtBc.data(),       psColorNoAtBc.size(),      nullptr, &psFfpColorNoAT))      ||
	    FAILED(dev->CreatePixelShader(psColorAtBc.data(),         psColorAtBc.size(),        nullptr, &psFfpColorAT))        ||
	    FAILED(dev->CreatePixelShader(psTfacNoAtBc.data(),        psTfacNoAtBc.size(),       nullptr, &psFfpTfacNoAT))       ||
	    FAILED(dev->CreatePixelShader(psTfacTexAlphaAtBc.data(),  psTfacTexAlphaAtBc.size(), nullptr, &psFfpTfacTexAlphaAT)) ||
	    FAILED(dev->CreatePixelShader(psConstTexAlphaBc.data(),   psConstTexAlphaBc.size(),  nullptr, &psFfpConstTexAlpha))  ||
	    FAILED(dev->CreatePixelShader(psCarEnvNoAtBc.data(),      psCarEnvNoAtBc.size(),     nullptr, &psFfpCarEnvNoAT))     ||
	    FAILED(dev->CreatePixelShader(psCarEnvAtBc.data(),        psCarEnvAtBc.size(),       nullptr, &psFfpCarEnvAT))       ||
	    FAILED(dev->CreateVertexShader(blitVsDxbc.data(),         blitVsDxbc.size(),         nullptr, &vsBlit))              ||
	    FAILED(dev->CreateVertexShader(blitRectVsDxbc.data(),     blitRectVsDxbc.size(),     nullptr, &vsBlitRect))          ||
	    FAILED(dev->CreateVertexShader(hudTileVsDxbc.data(),      hudTileVsDxbc.size(),      nullptr, &vsHudTile))           ||
	    FAILED(dev->CreateInputLayout(kHudTileElems, 2, hudTileVsDxbc.data(), hudTileVsDxbc.size(), &ilHudTile))             ||
	    FAILED(dev->CreatePixelShader(blitPsDxbc.data(),          blitPsDxbc.size(),         nullptr, &psBlit))              ||
	    FAILED(dev->CreatePixelShader(blitGammaPsDxbc.data(),     blitGammaPsDxbc.size(),    nullptr, &psBlitGamma))         ||
	    FAILED(dev->CreatePixelShader(solidPsDxbc.data(),         solidPsDxbc.size(),        nullptr, &psSolid))             ||
	    FAILED(dev->CreatePixelShader(hudCompPsDxbc.data(),       hudCompPsDxbc.size(),      nullptr, &psHudComp))) {
		Shutdown();
		return false;
	}
	ShaderCacheFlush();
	return true;
}

void FfpShaders::Shutdown()
{
	ShaderCacheFlush();
	if (vs3d)            { vs3d->Release();            vs3d            = nullptr; }
	if (vsRhw)           { vsRhw->Release();           vsRhw           = nullptr; }
	if (psFfp)             { psFfp->Release();             psFfp             = nullptr; }
	if (psFfpATMsaa)       { psFfpATMsaa->Release();       psFfpATMsaa       = nullptr; }
	if (psFfpTexModNoAT)   { psFfpTexModNoAT->Release();   psFfpTexModNoAT   = nullptr; }
	if (psFfpTexModAT)     { psFfpTexModAT->Release();     psFfpTexModAT     = nullptr; }
	if (psFfpTexModATMsaa) { psFfpTexModATMsaa->Release(); psFfpTexModATMsaa = nullptr; }
	if (psFfpTexOnlyNoAT)   { psFfpTexOnlyNoAT->Release();   psFfpTexOnlyNoAT    = nullptr; }
	if (psFfpColorNoAT)     { psFfpColorNoAT->Release();     psFfpColorNoAT      = nullptr; }
	if (psFfpColorAT)       { psFfpColorAT->Release();       psFfpColorAT        = nullptr; }
	if (psFfpTfacNoAT)      { psFfpTfacNoAT->Release();      psFfpTfacNoAT       = nullptr; }
	if (psFfpTfacTexAlphaAT){ psFfpTfacTexAlphaAT->Release();psFfpTfacTexAlphaAT = nullptr; }
	if (psFfpConstTexAlpha) { psFfpConstTexAlpha->Release(); psFfpConstTexAlpha  = nullptr; }
	if (psFfpCarEnvNoAT)    { psFfpCarEnvNoAT->Release();    psFfpCarEnvNoAT     = nullptr; }
	if (psFfpCarEnvAT)      { psFfpCarEnvAT->Release();      psFfpCarEnvAT       = nullptr; }
	if (vsBlit)             { vsBlit->Release();             vsBlit              = nullptr; }
	if (vsBlitRect)         { vsBlitRect->Release();         vsBlitRect          = nullptr; }
	if (vsHudTile)          { vsHudTile->Release();          vsHudTile           = nullptr; }
	if (ilHudTile)          { ilHudTile->Release();          ilHudTile           = nullptr; }
	if (psBlit)             { psBlit->Release();             psBlit              = nullptr; }
	if (psBlitGamma)        { psBlitGamma->Release();        psBlitGamma         = nullptr; }
	if (psSolid)            { psSolid->Release();            psSolid             = nullptr; }
	if (psHudComp)          { psHudComp->Release();          psHudComp           = nullptr; }
}

ID3D11PixelShader *SelectFastFfpPs(const FfpShaders &sh, uint32_t ffpStageCnt, bool hasTex0,
                                   bool hasTex1, bool hasAT, bool hasSpec, bool useMsaaAt,
                                   const uint32_t (&tss0)[33], const uint32_t (&tss1)[33])
{
	ID3D11PixelShader *const fbPs = (useMsaaAt && hasAT && sh.psFfpATMsaa) ? sh.psFfpATMsaa : sh.psFfp;
	ID3D11PixelShader *const tmAt = (useMsaaAt && sh.psFfpTexModATMsaa) ? sh.psFfpTexModATMsaa : sh.psFfpTexModAT;
	auto pickOrFfp = [&](ID3D11PixelShader *fast) { return fast ? fast : fbPs; };
	if (ffpStageCnt == 0u)
		return pickOrFfp(hasAT ? sh.psFfpColorAT : sh.psFfpColorNoAT);
	const uint32_t cop0 = tss0[D3DTSS_COLOROP] & 0xFFu;
	if (cop0 <= 1u)
		return pickOrFfp(hasAT ? sh.psFfpColorAT : sh.psFfpColorNoAT);
	enum class ChSrc : uint8_t { Other, Diff, Tfac, Tex, TexMulDiff, TexMulTfac, ConstMulDiff };
	auto isDiffOrCur = [](uint32_t a) { return a == D3DTA_DIFFUSE || a == D3DTA_CURRENT; };
	auto classify = [&](uint32_t op, uint32_t a1, uint32_t a2) -> ChSrc {
		if (op <= 1u) return ChSrc::Diff;
		if (op == D3DTOP_SELECTARG1 || op == D3DTOP_SELECTARG2) {
			const uint32_t a = (op == D3DTOP_SELECTARG1) ? a1 : a2;
			if (isDiffOrCur(a))        return ChSrc::Diff;
			if (a == D3DTA_TFACTOR)    return ChSrc::Tfac;
			if (a == D3DTA_TEXTURE)    return hasTex0 ? ChSrc::Tex : ChSrc::Diff;
			return ChSrc::Other;
		}
		if (op == D3DTOP_MODULATE) {
			if (!hasTex0 && ((a1 & 0x0Fu) == D3DTA_TEXTURE || (a2 & 0x0Fu) == D3DTA_TEXTURE))
				return ChSrc::Diff;
			if ((a1 == D3DTA_CONSTANT && isDiffOrCur(a2)) || (a2 == D3DTA_CONSTANT && isDiffOrCur(a1)))
				return ChSrc::ConstMulDiff;
			if (hasTex0) {
				if ((a1 == D3DTA_TEXTURE && isDiffOrCur(a2)) || (a2 == D3DTA_TEXTURE && isDiffOrCur(a1)))
					return ChSrc::TexMulDiff;
				if ((a1 == D3DTA_TEXTURE && a2 == D3DTA_TFACTOR) || (a2 == D3DTA_TEXTURE && a1 == D3DTA_TFACTOR))
					return ChSrc::TexMulTfac;
			}
		}
		return ChSrc::Other;
	};
	const ChSrc cSrc = classify(cop0, tss0[D3DTSS_COLORARG1] & 0xFFu, tss0[D3DTSS_COLORARG2] & 0xFFu);
	const ChSrc aSrc = classify(tss0[D3DTSS_ALPHAOP] & 0xFFu, tss0[D3DTSS_ALPHAARG1] & 0xFFu, tss0[D3DTSS_ALPHAARG2] & 0xFFu);
	const bool proj0 = (tss0[D3DTSS_TEXTURETRANSFORMFLAGS] & D3DTTFF_PROJECTED) != 0u;
	if (ffpStageCnt == 2u) {
		const uint32_t cop1 = tss1[D3DTSS_COLOROP] & 0xFFu;
		if (cop1 <= 1u) {
			// Stage 1 disabled: fall through to stage-0 fast paths below.
		} else {
			const uint32_t cA1_1 = tss1[D3DTSS_COLORARG1] & 0xFFu, cA2_1 = tss1[D3DTSS_COLORARG2] & 0xFFu, cA0_1 = tss1[D3DTSS_COLORARG0] & 0xFFu;
			const uint32_t aop1  = tss1[D3DTSS_ALPHAOP] & 0xFFu,   aA1_1 = tss1[D3DTSS_ALPHAARG1] & 0xFFu, aA2_1 = tss1[D3DTSS_ALPHAARG2] & 0xFFu;
			const bool proj1     = (tss1[D3DTSS_TEXTURETRANSFORMFLAGS] & D3DTTFF_PROJECTED) != 0u;
			const bool aPass1    = (aop1 <= 1u) || (aop1 == D3DTOP_SELECTARG1 && aA1_1 == D3DTA_CURRENT) ||
			                       (aop1 == D3DTOP_SELECTARG2 && aA2_1 == D3DTA_CURRENT);
			const bool isEnv1    = (cop1 == D3DTOP_MULTIPLYADD) && (cA0_1 == D3DTA_CURRENT) &&
			                       ((cA1_1 == D3DTA_TEXTURE && cA2_1 == D3DTA_TFACTOR) || (cA1_1 == D3DTA_TFACTOR && cA2_1 == D3DTA_TEXTURE));
			if (cSrc == ChSrc::TexMulDiff && aSrc == ChSrc::TexMulDiff && !proj0 && !proj1 && isEnv1 && aPass1) {
				if (!hasTex1) return pickOrFfp(hasAT ? tmAt : sh.psFfpTexModNoAT);
				return pickOrFfp(hasAT ? (useMsaaAt ? fbPs : sh.psFfpCarEnvAT) : sh.psFfpCarEnvNoAT);
			}
			return fbPs;
		}
	}
	if (cSrc == ChSrc::Diff && aSrc == ChSrc::Diff)
		return pickOrFfp(hasAT ? sh.psFfpColorAT : sh.psFfpColorNoAT);
	if (!hasSpec && cSrc == ChSrc::Tfac && aSrc == ChSrc::Tfac && !hasAT)
		return pickOrFfp(sh.psFfpTfacNoAT);
	if (!proj0) {
		if (!hasSpec && cSrc == ChSrc::Tfac && aSrc == ChSrc::TexMulTfac)
			return pickOrFfp(useMsaaAt ? fbPs : sh.psFfpTfacTexAlphaAT);
		if (!hasSpec && !hasAT && cSrc == ChSrc::ConstMulDiff && aSrc == ChSrc::TexMulDiff)
			return pickOrFfp(sh.psFfpConstTexAlpha);
		if (cSrc == ChSrc::TexMulDiff && aSrc == ChSrc::TexMulDiff)
			return pickOrFfp(hasAT ? tmAt : sh.psFfpTexModNoAT);
		if (cSrc == ChSrc::Tex && aSrc == ChSrc::Tex && !hasAT)
			return pickOrFfp(sh.psFfpTexOnlyNoAT);
	}
	return fbPs;
}

} // namespace mc::gfx
