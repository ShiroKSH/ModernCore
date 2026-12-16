// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "hbao_pass.h"
#include "d3d11_shaders.h"
#include "shader_cache.h"
#include "../core/log.h"

#include <algorithm>
#include <math.h>
#include <string.h>
#include <vector>

namespace mc::gfx {

namespace {

struct alignas(16) HbaoCb {
	float invProjXY[2];   // 1/(proj._11*projScale), 1/(proj._22*projScale)
	float projOffsetXY[2];// proj._31, proj._32 (off-center / widescreen frustum)
	float revZParams[2];  // x = -proj._43 (double), y = proj._33 - 1.0 (double)
	float aoSize[2];      // aoW, aoH
	float invAoSize[2];   // 1/aoW, 1/aoH
	float fullSize[2];    // rtW, rtH
	float invFullSize[2]; // 1/rtW, 1/rtH
	float blurDir[2];     // (1/aoW, 0) or (0, 1/aoH), or srcTexelSize for PsDownZ
	float blurAxis[2];    // (1, 0) for H, (0, 1) for V
	float radiusMeters;   // world-space GTAO contact radius (1.35m Med / 1.65m High)
	float aoPower;        // linear-space contrast exponent (1.45 Med / 1.75 High)
	float aoFloor;        // linear-space minimum shadow floor (0.24 Med / 0.18 High -> ~0.52 / ~0.46 sRGB)
	float maxRadFrac;     // max screen height fraction (0.09 Med / 0.12 High)
	float fadeStart;      // distance/fog fade start (m)
	float fadeEnd;        // distance/fog fade end (m)
	float isHalfRes;      // 1.0 when aoW < rtW
	float pad[3];         // 112 bytes total (16-byte aligned)
};

#if !defined(MC_HAS_PRECOMPILED_SHADERS)
static const char kHbaoHlsl[] = R"HLSL(
cbuffer HbaoCb : register(b0) {
	float2 invProjXY;
	float2 projOffsetXY;
	float2 revZParams;
	float2 aoSize;
	float2 invAoSize;
	float2 fullSize;
	float2 invFullSize;
	float2 blurDir;
	float2 blurAxis;
	float  radiusMeters;
	float  aoPower;
	float  aoFloor;
	float  maxRadFrac;
	float  fadeStart;
	float  fadeEnd;
	float  isHalfRes;
	float3 pad0;
};

Texture2D<float>  gDepth : register(t0);
Texture2D<float4> gAoIn  : register(t1);
Texture2D<float>  gLinZ  : register(t2);
SamplerState      gPt    : register(s0);
SamplerState      gLin   : register(s1);

struct VsOut {
	float4 pos : SV_Position;
	float2 uv  : TEXCOORD0;
};

VsOut VsFull(uint id : SV_VertexID) {
	VsOut o;
	o.uv  = float2((id << 1) & 2, id & 2);
	o.pos = float4(o.uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
	return o;
}

// Clamped strictly to <= 10000.0 so FP16 R16G16B16A16_FLOAT never overflows to +INF (max 65504).
float RevZToViewZ(float revZ) {
	if (revZ <= 1e-6) return 10000.0;
	return min(revZParams.x / max(revZ + revZParams.y, 1e-6), 10000.0);
}

float LoadViewZ(float2 uv) {
	return RevZToViewZ(gDepth.SampleLevel(gPt, uv, 0).r);
}

float3 ViewPosAt(float2 uv, float z) {
	float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
	return float3((ndc - projOffsetXY) * invProjXY * z, z);
}

float InterleavedGradNoise(float2 px) {
	return frac(52.9829189 * frac(dot(px, float2(0.06711056, 0.00583715))));
}

float FastAcos(float x) {
	float ax = abs(clamp(x, -1.0, 1.0));
	float res = -0.156583 * ax + 1.5707963;
	res *= sqrt(1.0 - ax);
	return (x >= 0.0) ? res : (3.14159265 - res);
}

// Pass 0A: Exact full-res texel-snapped linear viewZ at AO resolution (mip 0 of depth pyramid).
float PsLinZ(VsOut i) : SV_Target {
	float2 fPx = floor(i.pos.xy) * ((isHalfRes > 0.5) ? 2.0 : 1.0);
	float2 cUv = (fPx + 0.5) * invFullSize;
	return LoadViewZ(cUv);
}

// Pass 0B: 2x2 depth pyramid downsample — exact 4-tap average on continuous ground/walls (zero tilted-plane
// closer-Z bias at screen bottom), and 2nd-closest REAL sample across true depth discontinuities (zero silhouette halos!).
float PsDownZ(VsOut i) : SV_Target {
	float2 baseUv = (floor(i.pos.xy) * 2.0 + 0.5) * blurDir;
	float z0 = gLinZ.SampleLevel(gPt, baseUv, 0).r;
	float z1 = gLinZ.SampleLevel(gPt, baseUv + float2(blurDir.x, 0.0), 0).r;
	float z2 = gLinZ.SampleLevel(gPt, baseUv + float2(0.0, blurDir.y), 0).r;
	float z3 = gLinZ.SampleLevel(gPt, baseUv + blurDir, 0).r;
	float lo0 = min(z0, z1), hi0 = max(z0, z1);
	float lo1 = min(z2, z3), hi1 = max(z2, z3);
	float zMin = min(lo0, lo1), zMax = max(hi0, hi1);
	if ((zMax - zMin) < max(zMin * 0.15, 0.15))
		return 0.25 * (z0 + z1 + z2 + z3);
	return min(max(lo0, lo1), min(hi0, hi1));
}

// Jimenez GTAO analytic cosine-weighted horizon arc integral (valid for hNeg <= 0 <= hPos).
float IntegrateArc(float h, float n, float cosN, float sinN) {
	return 0.25 * (-cos(2.0 * h - n) + cosN + 2.0 * h * sinN);
}

float4 ComputeGtao(float2 svPos, int numSlices, int numSteps) {
	// Deterministic integer pixel mapping: zero half-res integer-boundary straddling!
	float2 fPx = floor(svPos) * ((isHalfRes > 0.5) ? 2.0 : 1.0);
	float2 cUv = (fPx + 0.5) * invFullSize;
	// Full-res (AO=2) or MSAA depth (pad0.x > 0.5): read linearized 32-bit R32_FLOAT gLinZ mip 0 instead of gDepth.
	const bool isMsaa   = (pad0.x > 0.5);
	const bool useLin0  = (isHalfRes < 0.5) || isMsaa;
	const float2 linUv  = (isHalfRes > 0.5 && isMsaa) ? ((floor(svPos) + 0.5) * invAoSize) : cUv;
	float zC = useLin0 ? gLinZ.SampleLevel(gPt, linUv, 0).r : LoadViewZ(cUv);
	if (zC <= 0.15 || zC >= fadeEnd) return float4(1.0, zC, 0.0, 0.0);

	float3 pC = ViewPosAt(cUv, zC);
	float2 dx = (isHalfRes > 0.5 && isMsaa) ? float2(invAoSize.x, 0.0) : float2(invFullSize.x, 0.0);
	float2 dy = (isHalfRes > 0.5 && isMsaa) ? float2(0.0, invAoSize.y) : float2(0.0, invFullSize.y);
	float zL = useLin0 ? gLinZ.SampleLevel(gPt, linUv - dx, 0).r : LoadViewZ(cUv - dx);
	float zR = useLin0 ? gLinZ.SampleLevel(gPt, linUv + dx, 0).r : LoadViewZ(cUv + dx);
	float zU = useLin0 ? gLinZ.SampleLevel(gPt, linUv - dy, 0).r : LoadViewZ(cUv - dy);
	float zD = useLin0 ? gLinZ.SampleLevel(gPt, linUv + dy, 0).r : LoadViewZ(cUv + dy);

	// Guard screen borders so clamped samples (zD == zC at y=H-1) never snap reconstructed normals into camera-facing walls.
	bool validL = (fPx.x >= 1.0);
	bool validR = (fPx.x < fullSize.x - 1.5);
	bool validU = (fPx.y >= 1.0);
	bool validD = (fPx.y < fullSize.y - 1.5);
	bool useR = validR && (!validL || abs(zR - zC) < abs(zC - zL));
	bool useD = validD && (!validU || abs(zD - zC) < abs(zC - zU));
	float3 dX = useR ? (ViewPosAt(cUv + dx, zR) - pC) : (pC - ViewPosAt(cUv - dx, zL));
	float3 dY = useD ? (ViewPosAt(cUv + dy, zD) - pC) : (pC - ViewPosAt(cUv - dy, zU));
	// Scale 1-pixel tangents to O(1) before cross product so nLenSq never underflows on close floors (z < 3m at 1080p, z < 6m at 4K).
	float nScale = fullSize.y / max(zC, 0.1);
	float3 nC = cross(dX * nScale, dY * nScale);
	float nLenSq = dot(nC, nC);
	nC = (nLenSq > 1e-12) ? (nC * rsqrt(nLenSq)) : float3(0.0, 0.0, -1.0);

	float3 V = normalize(-pC);
	// Force reconstructed normal to face camera: prevents off-center 1px silhouettes from flipping nAngle past +-pi/2!
	if (dot(nC, V) < 0.0) nC = -nC;

	float aoStepScale = (isHalfRes > 0.5 && !isMsaa) ? 2.0 : 1.0;
	float dzdx = (useR ? (zR - zC) : (zC - zL)) * aoStepScale;
	float dzdy = (useD ? (zD - zC) : (zC - zU)) * aoStepScale;
	float maxSlope = zC * 0.25;
	dzdx = clamp(dzdx, -maxSlope, maxSlope);
	dzdy = clamp(dzdy, -maxSlope, maxSlope);

	float radPx = (radiusMeters * 0.5 * aoSize.y) / (zC * invProjXY.y);
	radPx = clamp(radPx, 4.0, aoSize.y * maxRadFrac);
	float2 radUv = radPx * invAoSize;
	float minFrac = 1.25 / max(radPx, 4.0);

	// Static screen-space Interleaved Gradient Noise (zero 4x4 grid stipple, zero temporal flicker).
	float rotFrac = InterleavedGradNoise(floor(svPos));
	float stepJit = InterleavedGradNoise(floor(svPos) + float2(5.588238, 2.317421));
	float phi0 = rotFrac * (3.14159265 / float(numSlices));
	float dPhi = 3.14159265 / float(numSlices);

	float invR2        = 1.0 / (radiusMeters * radiusMeters);
	float invThickSpan = 1.0 / (radiusMeters * 0.55);
	float visSum = 0.0;
	float wSum   = 0.0;

	[unroll]
	for (int sl = 0; sl < numSlices; ++sl) {
		float phi = phi0 + float(sl) * dPhi;
		float2 dirPx = float2(cos(phi), sin(phi));
		float2 dirUv = dirPx * radUv;

		float3 sliceDir = float3(dirPx.x, -dirPx.y, 0.0);
		float3 orthoDir = normalize(sliceDir - dot(sliceDir, V) * V);
		float3 axis     = normalize(cross(orthoDir, V));
		float3 projN    = nC - axis * dot(nC, axis);
		float  projNLen = max(length(projN), 1e-4);
		float  cosN     = clamp(dot(projN, V) / projNLen, 0.0, 1.0);
		float  signN    = (dot(orthoDir, projN) >= 0.0) ? 1.0 : -1.0;
		float  nAngle   = signN * FastAcos(cosN);
		float  sinN     = sin(nAngle);

		// True hemisphere bounds with subtle ~3.1 deg tangent bias (prevents low-poly GTA road acne
		// while preserving crisp contact shadows under tires/feet/curbs even on distant grazing roads).
		static const float kHalfPi = 1.5707963;
		float hNegMin    = clamp(nAngle - (kHalfPi - 0.055), -kHalfPi, 0.0);
		float hPosMax    = clamp(nAngle + (kHalfPi - 0.055),  0.0, kHalfPi);
		float initCosPos = cos(hPosMax);
		float initCosNeg = cos(-hNegMin);
		float maxCosPos  = initCosPos;
		float maxCosNeg  = initCosNeg;

		for (int s = 0; s < numSteps; ++s) {
			float t = (float(s) + 0.20 + stepJit * 0.70) / float(numSteps);
			float fracS = lerp(minFrac, 1.0, t * (0.35 + 0.65 * t));
			float stepPx = fracS * radPx;
			float mip = clamp(floor(log2(max(stepPx, 1.0))) - 1.0, 0.0, 2.0);
			float2 mipSize = max(floor(aoSize * exp2(-mip)), 1.0);
			float2 invMipSize = 1.0 / mipSize;
			float2 offUv = dirUv * fracS;

			float2 uvP = cUv + offUv;
			if (uvP.x > 0.0 && uvP.x < 1.0 && uvP.y > 0.0 && uvP.y < 1.0) {
				// Snap UV to exact mip texel center so ViewPosAt matches the fetched depth 1:1 (zero slope banding!).
				float2 texP = floor(uvP * mipSize);
				float2 uvSnapP = (texP + 0.5) * invMipSize;
				float2 uvPosP  = (isHalfRes > 0.5 && mip < 0.5) ? ((texP * 2.0 + 0.5) * invFullSize) : uvSnapP;
				float zS = gLinZ.SampleLevel(gPt, uvSnapP, mip).r;
				if (zS < fadeEnd) {
					float3 v = ViewPosAt(uvPosP, zS) - pC;
					float d2 = dot(v, v);
					if (d2 > 1e-4 && d2 < radiusMeters * radiusMeters) {
						float invD = rsqrt(d2);
						float falloff = saturate(1.0 - d2 * invR2);
						falloff *= falloff;
						float fgDelta = max(0.0, zC - zS);
						float thickAtten = 1.0 - saturate((fgDelta - radiusMeters * 0.25) * invThickSpan);
						float rawCos = dot(v, V) * invD;
						maxCosPos = max(maxCosPos, lerp(initCosPos, rawCos, falloff * thickAtten));
					}
				}
			}

			float2 uvN = cUv - offUv;
			if (uvN.x > 0.0 && uvN.x < 1.0 && uvN.y > 0.0 && uvN.y < 1.0) {
				float2 texN = floor(uvN * mipSize);
				float2 uvSnapN = (texN + 0.5) * invMipSize;
				float2 uvPosN  = (isHalfRes > 0.5 && mip < 0.5) ? ((texN * 2.0 + 0.5) * invFullSize) : uvSnapN;
				float zS = gLinZ.SampleLevel(gPt, uvSnapN, mip).r;
				if (zS < fadeEnd) {
					float3 v = ViewPosAt(uvPosN, zS) - pC;
					float d2 = dot(v, v);
					if (d2 > 1e-4 && d2 < radiusMeters * radiusMeters) {
						float invD = rsqrt(d2);
						float falloff = saturate(1.0 - d2 * invR2);
						falloff *= falloff;
						float fgDelta = max(0.0, zC - zS);
						float thickAtten = 1.0 - saturate((fgDelta - radiusMeters * 0.25) * invThickSpan);
						float rawCos = dot(v, V) * invD;
						maxCosNeg = max(maxCosNeg, lerp(initCosNeg, rawCos, falloff * thickAtten));
					}
				}
			}
		}

		float hNeg = max(-FastAcos(maxCosNeg), hNegMin);
		float hPos = min( FastAcos(maxCosPos), hPosMax);

		float visSlice   = IntegrateArc(hNeg, nAngle, cosN, sinN) + IntegrateArc(hPos, nAngle, cosN, sinN);
		float unoccSlice = max(IntegrateArc(hNegMin, nAngle, cosN, sinN) + IntegrateArc(hPosMax, nAngle, cosN, sinN), 1e-4);
		visSum += projNLen * saturate(visSlice / unoccSlice);
		wSum   += projNLen;
	}

	float vis = saturate(visSum / max(wSum, 1e-4));
	float nearFade = saturate((zC - 0.35) * 2.5);
	float distFade = saturate((fadeEnd - zC) / max(fadeEnd - fadeStart, 1.0)) * nearFade;
	// Shape occlusion in linear space, then convert to sRGB multiplier so DstColor*AO in GTA:SA's
	// sRGB backbuffer delivers deep grounded contact shadows without crushing darks to muddy black!
	float linAo  = lerp(aoFloor, 1.0, pow(vis, aoPower));
	float srgbAo = pow(saturate(linAo), 1.0 / 2.2);
	float ao = lerp(1.0, srgbAo, distFade);
	return float4(ao, zC, dzdx, dzdy);
}

float4 PsHbaoMed(VsOut i) : SV_Target {
	return ComputeGtao(i.pos.xy, 3, 4);
}

float4 PsHbaoHi(VsOut i) : SV_Target {
	return ComputeGtao(i.pos.xy, 4, 5);
}

float4 PsBlur(VsOut i) : SV_Target {
	float4 center = gAoIn.SampleLevel(gPt, i.uv, 0);
	float zC = center.y;
	if (zC >= fadeEnd) return center;

	static const float kW[5] = { 0.227, 0.194, 0.122, 0.054, 0.016 };
	float slope = dot(center.zw, blurAxis);
	float invTol = 1.0 / (0.028 * zC + 0.045);

	float aoSum = center.x * kW[0];
	float wSum  = kW[0];

	[unroll]
	for (int k = 1; k <= 4; ++k) {
		float fk = float(k);
		float2 off = blurDir * fk;
		float2 uvP = i.uv + off;
		float2 uvN = i.uv - off;
		if (uvP.x >= 0.0 && uvP.x <= 1.0 && uvP.y >= 0.0 && uvP.y <= 1.0) {
			float4 sP = gAoIn.SampleLevel(gPt, uvP, 0);
			float errP = min(abs(sP.y - zC), abs(sP.y - (zC + slope * fk))) * invTol;
			float wP = kW[k] * exp(-errP * errP * 1.4);
			aoSum += sP.x * wP;
			wSum  += wP;
		}
		if (uvN.x >= 0.0 && uvN.x <= 1.0 && uvN.y >= 0.0 && uvN.y <= 1.0) {
			float4 sN = gAoIn.SampleLevel(gPt, uvN, 0);
			float errN = min(abs(sN.y - zC), abs(sN.y - (zC - slope * fk))) * invTol;
			float wN = kW[k] * exp(-errN * errN * 1.4);
			aoSum += sN.x * wN;
			wSum  += wN;
		}
	}
	return float4(aoSum / max(wSum, 1e-4), zC, center.z, center.w);
}

// Aligned 4-tap depth-aware bilateral upsample with closest-depth fallback (ZERO silhouette halos!).
float4 PsApply(VsOut i) : SV_Target {
	if (isHalfRes < 0.5) {
		float ao = gAoIn.SampleLevel(gPt, i.uv, 0).x;
		return float4(ao, ao, ao, 1.0);
	}
	float zFull = LoadViewZ(i.uv);
	if (zFull <= 0.15 || zFull >= fadeEnd) return float4(1.0, 1.0, 1.0, 1.0);

	// Matches ComputeGtao's fPx = floor(svPos)*2 exact sample lattice (zero +0.5px shift!).
	float2 f = floor(i.pos.xy) * 0.5;
	float2 base = floor(f);
	float2 w = frac(f);
	float2 uv00 = (base + 0.5) * invAoSize;
	float2 uv10 = uv00 + float2(invAoSize.x, 0.0);
	float2 uv01 = uv00 + float2(0.0, invAoSize.y);
	float2 uv11 = uv00 + invAoSize;

	float4 s00 = gAoIn.SampleLevel(gPt, uv00, 0);
	float4 s10 = gAoIn.SampleLevel(gPt, uv10, 0);
	float4 s01 = gAoIn.SampleLevel(gPt, uv01, 0);
	float4 s11 = gAoIn.SampleLevel(gPt, uv11, 0);

	float invTol = 1.0 / (0.04 * zFull + 0.05);
	float d00 = abs(s00.y - zFull) * invTol;
	float d10 = abs(s10.y - zFull) * invTol;
	float d01 = abs(s01.y - zFull) * invTol;
	float d11 = abs(s11.y - zFull) * invTol;

	float w00 = (1.0 - w.x) * (1.0 - w.y) * exp(-d00 * d00);
	float w10 = (      w.x) * (1.0 - w.y) * exp(-d10 * d10);
	float w01 = (1.0 - w.x) * (      w.y) * exp(-d01 * d01);
	float w11 = (      w.x) * (      w.y) * exp(-d11 * d11);
	float wSum = w00 + w10 + w01 + w11;

	float ao = 1.0;
	if (wSum > 1e-4) {
		ao = (s00.x * w00 + s10.x * w10 + s01.x * w01 + s11.x * w11) / wSum;
	} else {
		float bestD = d00; ao = s00.x;
		if (d10 < bestD) { bestD = d10; ao = s10.x; }
		if (d01 < bestD) { bestD = d01; ao = s01.x; }
		if (d11 < bestD) { ao = s11.x; }
	}
	return float4(ao, ao, ao, 1.0);
}
)HLSL";

static const char kHbaoMsHlsl[] = R"HLSL(
cbuffer HbaoCb : register(b0) {
	float2 invProjXY; float2 projOffsetXY; float2 revZParams;
	float2 aoSize; float2 invAoSize; float2 fullSize; float2 invFullSize;
	float2 blurDir; float2 blurAxis;
	float radiusMeters; float aoPower; float aoFloor; float maxRadFrac;
	float fadeStart; float fadeEnd; float isHalfRes; float3 pad0;
};
Texture2DMS<float> gDepthMs : register(t0);
Texture2D<float4>  gAoIn    : register(t1);
SamplerState       gPt      : register(s0);
struct VsOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float RevZToViewZ(float revZ) { return (revZ <= 1e-6) ? 10000.0 : min(revZParams.x / max(revZ + revZParams.y, 1e-6), 10000.0); }
float PsLinZMs(VsOut i) : SV_Target {
	int2 px = int2(floor(i.pos.xy) * ((isHalfRes > 0.5) ? 2.0 : 1.0));
	px = clamp(px, int2(0, 0), int2(fullSize) - int2(1, 1));
	return RevZToViewZ(gDepthMs.Load(px, 0).r);
}
float4 PsApplyMs(VsOut i) : SV_Target {
	if (isHalfRes < 0.5) { float ao = gAoIn.SampleLevel(gPt, i.uv, 0).x; return float4(ao, ao, ao, 1.0); }
	int2 px = clamp(int2(floor(i.pos.xy)), int2(0, 0), int2(fullSize) - int2(1, 1));
	float zFull = RevZToViewZ(gDepthMs.Load(px, 0).r);
	if (zFull <= 0.15 || zFull >= fadeEnd) return float4(1.0, 1.0, 1.0, 1.0);
	float2 f = floor(i.pos.xy) * 0.5; float2 base = floor(f); float2 w = frac(f);
	float2 uv00 = (base + 0.5) * invAoSize;
	float4 s00 = gAoIn.SampleLevel(gPt, uv00, 0);
	float4 s10 = gAoIn.SampleLevel(gPt, uv00 + float2(invAoSize.x, 0.0), 0);
	float4 s01 = gAoIn.SampleLevel(gPt, uv00 + float2(0.0, invAoSize.y), 0);
	float4 s11 = gAoIn.SampleLevel(gPt, uv00 + invAoSize, 0);
	float invTol = 1.0 / (0.04 * zFull + 0.05);
	float d00 = abs(s00.y - zFull) * invTol, d10 = abs(s10.y - zFull) * invTol;
	float d01 = abs(s01.y - zFull) * invTol, d11 = abs(s11.y - zFull) * invTol;
	float w00 = (1.0 - w.x) * (1.0 - w.y) * exp(-d00 * d00), w10 = w.x * (1.0 - w.y) * exp(-d10 * d10);
	float w01 = (1.0 - w.x) * w.y * exp(-d01 * d01), w11 = w.x * w.y * exp(-d11 * d11);
	float wSum = w00 + w10 + w01 + w11;
	float ao = (wSum > 1e-4) ? ((s00.x * w00 + s10.x * w10 + s01.x * w01 + s11.x * w11) / wSum) : s00.x;
	if (wSum <= 1e-4) {
		float b = d00;
		if (d10 < b) { b = d10; ao = s10.x; }
		if (d01 < b) { b = d01; ao = s01.x; }
		if (d11 < b) { ao = s11.x; }
	}
	return float4(ao, ao, ao, 1.0);
}
)HLSL";
#else
static const char kHbaoHlsl[] = "";
static const char kHbaoMsHlsl[] = "";
#endif

bool CompileShaderVec(const char *entry, const char *target, std::vector<uint8_t> &outBc)
{
	return CompileHlsl(kHbaoHlsl, sizeof(kHbaoHlsl) - 1u, entry, target, outBc, false);
}

void FillHbaoCb(HbaoCb &cb, float p11, float p22, float p31, float p32, float revA, float revB,
                uint32_t rtW, uint32_t rtH, uint32_t aoW, uint32_t aoH, bool highQ, float fogEnd,
                float blurX, float blurY, float axisX, float axisY, bool isMsaa = false)
{
	cb = HbaoCb{};
	// Canonical positive inverse projection scales (+X right, +Y up, +Z forward) matching sliceDir even when RW proj._11 < 0.
	cb.invProjXY[0]    = 1.0f / fabsf(p11);
	cb.invProjXY[1]    = 1.0f / fabsf(p22);
	cb.projOffsetXY[0] = p31;
	cb.projOffsetXY[1] = p32;
	cb.revZParams[0]   = revA;
	cb.revZParams[1]   = revB;
	cb.aoSize[0]       = static_cast<float>(aoW);
	cb.aoSize[1]       = static_cast<float>(aoH);
	cb.invAoSize[0]    = 1.0f / static_cast<float>(aoW);
	cb.invAoSize[1]    = 1.0f / static_cast<float>(aoH);
	cb.fullSize[0]     = static_cast<float>(rtW);
	cb.fullSize[1]     = static_cast<float>(rtH);
	cb.invFullSize[0]  = 1.0f / static_cast<float>(rtW);
	cb.invFullSize[1]  = 1.0f / static_cast<float>(rtH);
	cb.blurDir[0]      = blurX;
	cb.blurDir[1]      = blurY;
	cb.blurAxis[0]     = axisX;
	cb.blurAxis[1]     = axisY;
	cb.radiusMeters    = highQ ? 0.90f : 0.78f;
	cb.aoPower         = highQ ? 1.35f : 1.20f;
	cb.aoFloor         = highQ ? 0.32f : 0.38f;
	cb.maxRadFrac      = highQ ? 0.065f : 0.055f;
	const float baseEnd   = highQ ? 150.0f : 130.0f;
	const float baseStart = highQ ? 70.0f  : 55.0f;
	const float effEnd    = (fogEnd > 15.0f) ? (std::min)(baseEnd, fogEnd * 0.90f) : baseEnd;
	cb.fadeEnd         = effEnd;
	cb.fadeStart       = (std::min)(baseStart, effEnd * 0.50f);
	cb.isHalfRes       = highQ ? 0.0f : 1.0f;
	cb.pad[0]          = isMsaa ? 1.0f : 0.0f;
}

} // namespace

bool HbaoPass::Init(ID3D11Device *dev)
{
	m_dev = dev;
	return dev != nullptr;
}

void HbaoPass::ReleaseTargets()
{
	auto rel = [](auto *&p) { if (p) { p->Release(); p = nullptr; } };
	for (uint32_t m = 0; m < kLinZMips; ++m) { rel(m_linZMipRtv[m]); rel(m_linZMipSrv[m]); }
	rel(m_linZFullSrv); rel(m_linZTex);
	rel(m_aoSrvA); rel(m_aoRtvA); rel(m_aoTexA);
	rel(m_aoSrvB); rel(m_aoRtvB); rel(m_aoTexB);
	m_aoW = 0;
	m_aoH = 0;
	m_clQuality       = 0;
	m_clRtW           = 0;
	m_clRtH           = 0;
	m_clLastProjScale = -1.0f;
}

void HbaoPass::Shutdown()
{
	ReleaseTargets();
	auto rel = [](auto *&p) { if (p) { p->Release(); p = nullptr; } };
	rel(m_rsNoCull); rel(m_dsOff); rel(m_blendMul); rel(m_blendOff);
	rel(m_smpLinear); rel(m_smpPoint);
	for (uint32_t i = 0; i < kCbPasses; ++i) rel(m_cbPass[i]);
	rel(m_psApplyMs); rel(m_psLinZMs);
	rel(m_psApply); rel(m_psBlur); rel(m_psHbaoHi); rel(m_psHbaoMed);
	rel(m_psDownZ); rel(m_psLinZ); rel(m_vsFull);
	m_shadersOk = false;
	m_shaderErr = false;
	m_dev = nullptr;
}

bool HbaoPass::EnsureShaders()
{
	if (m_shadersOk) return true;
	if (m_shaderErr || !m_dev) return false;

	std::vector<uint8_t> vsB, lzB, dzB, medB, hiB, blurB, appB;
	const bool ok = CompileShaderVec("VsFull",    "vs_4_0", vsB) &&
	                CompileShaderVec("PsLinZ",    "ps_4_0", lzB) &&
	                CompileShaderVec("PsDownZ",   "ps_4_0", dzB) &&
	                CompileShaderVec("PsHbaoMed", "ps_4_0", medB) &&
	                CompileShaderVec("PsHbaoHi",  "ps_4_0", hiB) &&
	                CompileShaderVec("PsBlur",    "ps_4_0", blurB) &&
	                CompileShaderVec("PsApply",   "ps_4_0", appB);
	if (ok) {
		ShaderCacheFlush();
		m_dev->CreateVertexShader(vsB.data(), vsB.size(), nullptr, &m_vsFull);
		m_dev->CreatePixelShader(lzB.data(),  lzB.size(),  nullptr, &m_psLinZ);
		m_dev->CreatePixelShader(dzB.data(),  dzB.size(),  nullptr, &m_psDownZ);
		m_dev->CreatePixelShader(medB.data(), medB.size(), nullptr, &m_psHbaoMed);
		m_dev->CreatePixelShader(hiB.data(),  hiB.size(),  nullptr, &m_psHbaoHi);
		m_dev->CreatePixelShader(blurB.data(),blurB.size(),nullptr, &m_psBlur);
		m_dev->CreatePixelShader(appB.data(), appB.size(), nullptr, &m_psApply);
		if (m_dev->GetFeatureLevel() >= D3D_FEATURE_LEVEL_10_1) {
			std::vector<uint8_t> lzMsB, appMsB;
			if (CompileHlsl(kHbaoMsHlsl, sizeof(kHbaoMsHlsl) - 1u, "PsLinZMs", "ps_4_1", lzMsB, false) &&
			    CompileHlsl(kHbaoMsHlsl, sizeof(kHbaoMsHlsl) - 1u, "PsApplyMs", "ps_4_1", appMsB, false)) {
				ShaderCacheFlush();
				m_dev->CreatePixelShader(lzMsB.data(), lzMsB.size(), nullptr, &m_psLinZMs);
				m_dev->CreatePixelShader(appMsB.data(), appMsB.size(), nullptr, &m_psApplyMs);
			}
		}
	}

	D3D11_BUFFER_DESC cbd{};
	cbd.ByteWidth      = sizeof(HbaoCb);
	cbd.Usage          = D3D11_USAGE_DYNAMIC;
	cbd.BindFlags      = D3D11_BIND_CONSTANT_BUFFER;
	cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
	bool allCbsOk = true;
	for (uint32_t i = 0; i < kCbPasses; ++i) {
		if (FAILED(m_dev->CreateBuffer(&cbd, nullptr, &m_cbPass[i])) || !m_cbPass[i])
			allCbsOk = false;
	}

	D3D11_SAMPLER_DESC sd{};
	sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
	sd.ComparisonFunc = D3D11_COMPARISON_NEVER;
	sd.MaxLOD = D3D11_FLOAT32_MAX;
	sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
	m_dev->CreateSamplerState(&sd, &m_smpPoint);
	sd.Filter = D3D11_FILTER_MIN_MAG_LINEAR_MIP_POINT;
	m_dev->CreateSamplerState(&sd, &m_smpLinear);

	D3D11_BLEND_DESC bd{};
	bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
	m_dev->CreateBlendState(&bd, &m_blendOff);

	bd.RenderTarget[0].BlendEnable           = TRUE;
	bd.RenderTarget[0].SrcBlend              = D3D11_BLEND_ZERO;
	bd.RenderTarget[0].DestBlend             = D3D11_BLEND_SRC_COLOR;
	bd.RenderTarget[0].BlendOp               = D3D11_BLEND_OP_ADD;
	bd.RenderTarget[0].SrcBlendAlpha         = D3D11_BLEND_ZERO;
	bd.RenderTarget[0].DestBlendAlpha        = D3D11_BLEND_ONE;
	bd.RenderTarget[0].BlendOpAlpha          = D3D11_BLEND_OP_ADD;
	bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_RED | D3D11_COLOR_WRITE_ENABLE_GREEN | D3D11_COLOR_WRITE_ENABLE_BLUE;
	m_dev->CreateBlendState(&bd, &m_blendMul);

	D3D11_DEPTH_STENCIL_DESC dsd{};
	dsd.DepthEnable    = FALSE;
	dsd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
	m_dev->CreateDepthStencilState(&dsd, &m_dsOff);

	D3D11_RASTERIZER_DESC rd{};
	rd.FillMode = D3D11_FILL_SOLID;
	rd.CullMode = D3D11_CULL_NONE;
	m_dev->CreateRasterizerState(&rd, &m_rsNoCull);

	m_shadersOk = (m_vsFull && m_psLinZ && m_psDownZ && m_psHbaoMed && m_psHbaoHi && m_psBlur && m_psApply &&
	               allCbsOk && m_smpPoint && m_smpLinear && m_blendOff && m_blendMul && m_dsOff && m_rsNoCull);
	if (!m_shadersOk) {
		m_shaderErr = true;
		LogError("HbaoPass: initialization failed");
		return false;
	}
	LogInfo("HbaoPass: native D3D11 GTAO/HBAO+ (4-mip Linear-Z) ready");
	return true;
}

bool HbaoPass::EnsureTargets(uint32_t aoW, uint32_t aoH)
{
	if (m_aoTexA && m_aoTexB && m_linZTex && m_aoW == aoW && m_aoH == aoH)
		return true;
	ReleaseTargets();
	if (!m_dev || aoW < 64u || aoH < 64u)
		return false;

	D3D11_TEXTURE2D_DESC lzd{};
	lzd.Width      = aoW;
	lzd.Height     = aoH;
	lzd.MipLevels  = kLinZMips;
	lzd.ArraySize  = 1;
	lzd.Format     = DXGI_FORMAT_R32_FLOAT;
	lzd.SampleDesc = { 1, 0 };
	lzd.Usage      = D3D11_USAGE_DEFAULT;
	lzd.BindFlags  = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
	if (FAILED(m_dev->CreateTexture2D(&lzd, nullptr, &m_linZTex))) { ReleaseTargets(); return false; }

	D3D11_SHADER_RESOURCE_VIEW_DESC lfs{};
	lfs.Format              = DXGI_FORMAT_R32_FLOAT;
	lfs.ViewDimension       = D3D11_SRV_DIMENSION_TEXTURE2D;
	lfs.Texture2D.MipLevels = kLinZMips;
	if (FAILED(m_dev->CreateShaderResourceView(m_linZTex, &lfs, &m_linZFullSrv))) { ReleaseTargets(); return false; }

	for (uint32_t m = 0; m < kLinZMips; ++m) {
		D3D11_RENDER_TARGET_VIEW_DESC rd{};
		rd.Format             = DXGI_FORMAT_R32_FLOAT;
		rd.ViewDimension      = D3D11_RTV_DIMENSION_TEXTURE2D;
		rd.Texture2D.MipSlice = m;
		D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
		sd.Format                    = DXGI_FORMAT_R32_FLOAT;
		sd.ViewDimension             = D3D11_SRV_DIMENSION_TEXTURE2D;
		sd.Texture2D.MostDetailedMip = m;
		sd.Texture2D.MipLevels       = 1;
		if (FAILED(m_dev->CreateRenderTargetView(m_linZTex, &rd, &m_linZMipRtv[m])) ||
		    FAILED(m_dev->CreateShaderResourceView(m_linZTex, &sd, &m_linZMipSrv[m]))) {
			ReleaseTargets();
			return false;
		}
	}

	D3D11_TEXTURE2D_DESC td{};
	td.Width      = aoW;
	td.Height     = aoH;
	td.MipLevels  = 1;
	td.ArraySize  = 1;
	td.Format     = DXGI_FORMAT_R16G16B16A16_FLOAT; // .x=AO, .y=viewZ, .z=dzdx, .w=dzdy
	td.SampleDesc = { 1, 0 };
	td.Usage      = D3D11_USAGE_DEFAULT;
	td.BindFlags  = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;

	if (FAILED(m_dev->CreateTexture2D(&td, nullptr, &m_aoTexA)) ||
	    FAILED(m_dev->CreateRenderTargetView(m_aoTexA, nullptr, &m_aoRtvA)) ||
	    FAILED(m_dev->CreateShaderResourceView(m_aoTexA, nullptr, &m_aoSrvA)) ||
	    FAILED(m_dev->CreateTexture2D(&td, nullptr, &m_aoTexB)) ||
	    FAILED(m_dev->CreateRenderTargetView(m_aoTexB, nullptr, &m_aoRtvB)) ||
	    FAILED(m_dev->CreateShaderResourceView(m_aoTexB, nullptr, &m_aoSrvB))) {
		ReleaseTargets();
		return false;
	}
	m_aoW = aoW;
	m_aoH = aoH;
	return true;
}

void HbaoPass::UpdateReplayClCbs(ID3D11DeviceContext *immCtx, float projScale, bool firstUpload,
                                 uint32_t *outMaps)
{
	if (!immCtx || !m_shadersOk || m_clQuality == 0u || m_clRtW < 128u || m_clRtH < 128u)
		return;
	if (!firstUpload && fabsf(projScale - m_clLastProjScale) < 1e-5f)
		return;

	const float effScale = (fabsf(projScale - 1.0f) > 1e-4f) ? projScale : 1.0f;
	const float p11      = m_clProj._11 * effScale;
	const float p22      = m_clProj._22 * effScale;
	if (fabsf(p11) < 0.1f || fabsf(p22) < 0.1f || fabsf(m_clProj._43) < 1e-4f)
		return;

	const bool highQ   = (m_clQuality >= 2u);
	const uint32_t aoW = highQ ? m_clRtW : (m_clRtW + 1u) / 2u;
	const uint32_t aoH = highQ ? m_clRtH : (m_clRtH + 1u) / 2u;
	const float revA   = static_cast<float>(-static_cast<double>(m_clProj._43));
	const float revB   = static_cast<float>(static_cast<double>(m_clProj._33) - 1.0);

	auto uploadSlot = [&](uint32_t passIdx, float blurX, float blurY, float axisX, float axisY) {
		ID3D11Buffer *buf = m_cbPass[passIdx];
		if (!buf) return;
		D3D11_MAPPED_SUBRESOURCE ms{};
		if (SUCCEEDED(immCtx->Map(buf, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
			if (ms.pData) {
				HbaoCb cb{};
				FillHbaoCb(cb, p11, p22, m_clProj._31, m_clProj._32, revA, revB, m_clRtW, m_clRtH, aoW, aoH, highQ, m_clFogEnd, blurX, blurY, axisX, axisY, m_clIsMsaa);
				memcpy(ms.pData, &cb, sizeof(cb));
			}
			immCtx->Unmap(buf, 0);
			if (outMaps) ++(*outMaps);
		}
	};

	uploadSlot(0u, 0.0f, 0.0f, 0.0f, 0.0f);
	for (uint32_t m = 1u; m < kLinZMips; ++m) {
		const uint32_t srcW = (std::max)(1u, aoW >> (m - 1u));
		const uint32_t srcH = (std::max)(1u, aoH >> (m - 1u));
		uploadSlot(m, 1.0f / static_cast<float>(srcW), 1.0f / static_cast<float>(srcH), 0.0f, 0.0f);
	}
	uploadSlot(4u, 0.0f, 0.0f, 0.0f, 0.0f);
	uploadSlot(5u, 1.0f / static_cast<float>(aoW), 0.0f, 1.0f, 0.0f);
	uploadSlot(6u, 0.0f, 1.0f / static_cast<float>(aoH), 0.0f, 1.0f);
	m_clLastProjScale = projScale;
}

void HbaoPass::Apply(ID3D11DeviceContext *ctx, ID3D11RenderTargetView *colorRtv,
                     ID3D11DepthStencilView *curDsv, ID3D11ShaderResourceView *depthSrv,
                     const D3DVIEWPORT9 &vp, uint32_t rtW, uint32_t rtH,
                     const D3DMATRIX &proj, float projScale, uint32_t quality, float fogEnd,
                     bool recordingCl, bool *outClUsed, bool *outClAbort, bool dumpDiag)
{
	if (!ctx || !colorRtv || !depthSrv || quality == 0u || rtW < 128u || rtH < 128u)
		return;
	// Skip letterboxed cutscenes / sub-viewports / compressed-Z so full-screen AO never shifts or squashes.
	if (vp.X != 0u || vp.Y != 0u || vp.Width != rtW || vp.Height != rtH ||
	    fabsf(vp.MinZ) > 1e-4f || fabsf(vp.MaxZ - 1.0f) > 1e-4f)
		return;
	const float p11 = proj._11 * ((fabsf(projScale - 1.0f) > 1e-4f) ? projScale : 1.0f);
	const float p22 = proj._22 * ((fabsf(projScale - 1.0f) > 1e-4f) ? projScale : 1.0f);
	if (fabsf(p11) < 0.1f || fabsf(p22) < 0.1f || fabsf(proj._43) < 1e-4f)
		return;

	const bool highQ = (quality >= 2u);
	const uint32_t aoW = highQ ? rtW : (rtW + 1u) / 2u;
	const uint32_t aoH = highQ ? rtH : (rtH + 1u) / 2u;

	D3D11_SHADER_RESOURCE_VIEW_DESC dSrvDesc{};
	depthSrv->GetDesc(&dSrvDesc);
	const bool isMsaa = (dSrvDesc.ViewDimension == D3D11_SRV_DIMENSION_TEXTURE2DMS);

	if (recordingCl) {
		if (!m_shadersOk || (isMsaa && (!m_psLinZMs || !m_psApplyMs)) || !m_aoTexA || !m_aoTexB || !m_linZTex || m_aoW != aoW || m_aoH != aoH) {
			if (outClAbort) *outClAbort = true;
			return;
		}
		m_clVp            = vp;
		m_clRtW           = rtW;
		m_clRtH           = rtH;
		m_clQuality       = quality;
		m_clProj          = proj;
		m_clFogEnd        = fogEnd;
		m_clLastProjScale = -1.0f;
		m_clIsMsaa        = isMsaa;
		if (outClUsed) *outClUsed = true;
	} else {
		if (!EnsureShaders())
			return;
		if (isMsaa && (!m_psLinZMs || !m_psApplyMs))
			return;
		if (!EnsureTargets(aoW, aoH))
			return;
	}

	const float bf[4] = { 0, 0, 0, 0 };
	ID3D11ShaderResourceView *nullSrvs[3] = { nullptr, nullptr, nullptr };
	ID3D11SamplerState *smps[2] = { m_smpPoint, m_smpLinear };

	const float revA = static_cast<float>(-static_cast<double>(proj._43));
	const float revB = static_cast<float>(static_cast<double>(proj._33) - 1.0);

	auto bindPassCb = [&](uint32_t passIdx, float blurX, float blurY, float axisX, float axisY) {
		ID3D11Buffer *cbBuf = m_cbPass[passIdx];
		if (!recordingCl) {
			D3D11_MAPPED_SUBRESOURCE ms{};
			if (SUCCEEDED(ctx->Map(cbBuf, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
				if (ms.pData) {
					HbaoCb cb{};
					FillHbaoCb(cb, p11, p22, proj._31, proj._32, revA, revB, rtW, rtH, aoW, aoH, highQ, fogEnd, blurX, blurY, axisX, axisY, isMsaa);
					memcpy(ms.pData, &cb, sizeof(cb));
				}
				ctx->Unmap(cbBuf, 0);
			}
		}
		ctx->PSSetConstantBuffers(0, 1, &cbBuf);
	};

	ctx->IASetInputLayout(nullptr);
	ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	ctx->VSSetShader(m_vsFull, nullptr, 0);
	ctx->PSSetSamplers(0, 2, smps);
	ctx->OMSetDepthStencilState(m_dsOff, 0);
	ctx->RSSetState(m_rsNoCull);
	ctx->OMSetBlendState(m_blendOff, bf, 0xFFFFFFFFu);

	// Pass 0A: Linearize full-res depth into mip 0 of 4-mip Linear-Z pyramid (DSV unbound -> 0 hazard).
	D3D11_VIEWPORT vpAo{ 0.0f, 0.0f, static_cast<float>(aoW), static_cast<float>(aoH), 0.0f, 1.0f };
	ctx->RSSetViewports(1, &vpAo);
	ctx->OMSetRenderTargets(1, &m_linZMipRtv[0], nullptr);
	bindPassCb(0u, 0.0f, 0.0f, 0.0f, 0.0f);
	ctx->PSSetShader(isMsaa ? m_psLinZMs : m_psLinZ, nullptr, 0);
	ctx->PSSetShaderResources(0, 1, &depthSrv);
	ctx->Draw(3, 0);
	ctx->PSSetShaderResources(0, 3, nullSrvs);

	// Pass 0B: Downsample Linear-Z mips 1..3 (eliminates horizon march shimmering on far taps!).
	ctx->PSSetShader(m_psDownZ, nullptr, 0);
	for (uint32_t m = 1u; m < kLinZMips; ++m) {
		const uint32_t srcW = (std::max)(1u, aoW >> (m - 1u));
		const uint32_t srcH = (std::max)(1u, aoH >> (m - 1u));
		const uint32_t dstW = (std::max)(1u, aoW >> m);
		const uint32_t dstH = (std::max)(1u, aoH >> m);
		D3D11_VIEWPORT vpm{ 0.0f, 0.0f, static_cast<float>(dstW), static_cast<float>(dstH), 0.0f, 1.0f };
		ctx->RSSetViewports(1, &vpm);
		ctx->OMSetRenderTargets(1, &m_linZMipRtv[m], nullptr);
		bindPassCb(m, 1.0f / static_cast<float>(srcW), 1.0f / static_cast<float>(srcH), 0.0f, 0.0f);
		ctx->PSSetShaderResources(2, 1, &m_linZMipSrv[m - 1u]);
		ctx->Draw(3, 0);
		ctx->PSSetShaderResources(0, 3, nullSrvs);
	}

	// Pass 1: Variance-free quadratic GTAO using full-res center/normal + 4-mip Linear-Z march.
	ctx->RSSetViewports(1, &vpAo);
	ctx->OMSetRenderTargets(1, &m_aoRtvA, nullptr);
	bindPassCb(4u, 0.0f, 0.0f, 0.0f, 0.0f);
	ctx->PSSetShader(highQ ? m_psHbaoHi : m_psHbaoMed, nullptr, 0);
	ID3D11ShaderResourceView *gtaoSrvs[3] = { isMsaa ? nullptr : depthSrv, nullptr, m_linZFullSrv };
	ctx->PSSetShaderResources(0, 3, gtaoSrvs);
	ctx->Draw(3, 0);
	ctx->PSSetShaderResources(0, 3, nullSrvs);

	// Pass 2: Horizontal plane-aware bilateral blur (A -> B).
	ctx->OMSetRenderTargets(1, &m_aoRtvB, nullptr);
	bindPassCb(5u, 1.0f / static_cast<float>(aoW), 0.0f, 1.0f, 0.0f);
	ctx->PSSetShader(m_psBlur, nullptr, 0);
	ctx->PSSetShaderResources(1, 1, &m_aoSrvA);
	ctx->Draw(3, 0);
	ctx->PSSetShaderResources(0, 3, nullSrvs);

	// Pass 3: Vertical plane-aware bilateral blur (B -> A).
	ctx->OMSetRenderTargets(1, &m_aoRtvA, nullptr);
	bindPassCb(6u, 0.0f, 1.0f / static_cast<float>(aoH), 0.0f, 1.0f);
	ctx->PSSetShaderResources(1, 1, &m_aoSrvB);
	ctx->Draw(3, 0);
	ctx->PSSetShaderResources(0, 3, nullSrvs);

	if (dumpDiag && !recordingCl && m_dev && m_aoTexA && aoH >= 200u) {
		auto halfToF32 = [](uint16_t h) -> float {
			const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
			const uint32_t e = (h >> 10) & 0x1Fu;
			const uint32_t m = h & 0x03FFu;
			uint32_t f = 0u;
			if (e == 0u)      f = (m == 0u) ? s : (s | ((127u - 14u) << 23) | (m << 13));
			else if (e == 31u) f = s | 0x7F800000u | (m << 13);
			else              f = s | ((e + 112u) << 23) | (m << 13);
			float out = 0.0f;
			memcpy(&out, &f, 4);
			return out;
		};
		const uint32_t stripH = 160u;
		const uint32_t xCol   = aoW / 2u;
		const uint32_t yStart = aoH - stripH;
		D3D11_TEXTURE2D_DESC stgDesc{};
		stgDesc.Width = 1u; stgDesc.Height = stripH; stgDesc.MipLevels = 1u; stgDesc.ArraySize = 1u;
		stgDesc.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; stgDesc.SampleDesc = { 1, 0 };
		stgDesc.Usage = D3D11_USAGE_STAGING; stgDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
		ID3D11Texture2D *stg = nullptr;
		if (SUCCEEDED(m_dev->CreateTexture2D(&stgDesc, nullptr, &stg)) && stg) {
			D3D11_BOX bx{ xCol, yStart, 0u, xCol + 1u, aoH, 1u };
			ctx->CopySubresourceRegion(stg, 0u, 0u, 0u, 0u, m_aoTexA, 0u, &bx);
			D3D11_MAPPED_SUBRESOURCE ms{};
			if (SUCCEEDED(ctx->Map(stg, 0u, D3D11_MAP_READ, 0u, &ms)) && ms.pData) {
				LogInfo("HBAO_DIAG: q=%u ao=%ux%u p11=%.4f p22=%.4f p31=%.4f p32=%.4f p33=%.6f p43=%.5f rev=(%.5f,%.6f)",
				        quality, aoW, aoH, p11, p22, proj._31, proj._32, proj._33, proj._43, revA, revB);
				for (uint32_t r = 0u; r < stripH; r += 4u) {
					const auto *px = reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(ms.pData) + r * ms.RowPitch);
					const float ao = halfToF32(px[0]), z = halfToF32(px[1]), dx = halfToF32(px[2]), dy = halfToF32(px[3]);
					LogInfo("HBAO_ROW y=%u ao=%.3f z=%.3f dx=%.4f dy=%.4f", yStart + r, ao, z, dx, dy);
				}
				for (uint32_t r = (stripH > 10u ? stripH - 10u : 0u); r < stripH; ++r) {
					const auto *px = reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(ms.pData) + r * ms.RowPitch);
					LogInfo("HBAO_BOT y=%u ao=%.3f z=%.3f dx=%.4f dy=%.4f", yStart + r, halfToF32(px[0]), halfToF32(px[1]), halfToF32(px[2]), halfToF32(px[3]));
				}
				ctx->Unmap(stg, 0u);
			}
			stg->Release();
		}
	}

	// Pass 4: Full-res multiplicative blend with aligned depth-aware bilateral upsampling.
	D3D11_VIEWPORT vpFull{ 0.0f, 0.0f, static_cast<float>(rtW), static_cast<float>(rtH), 0.0f, 1.0f };
	ctx->RSSetViewports(1, &vpFull);
	ctx->OMSetRenderTargets(1, &colorRtv, nullptr);
	ctx->OMSetBlendState(m_blendMul, bf, 0xFFFFFFFFu);
	ctx->PSSetShader(isMsaa ? m_psApplyMs : m_psApply, nullptr, 0);
	ID3D11ShaderResourceView *applySrvs[2] = { depthSrv, m_aoSrvA };
	ctx->PSSetShaderResources(0, 2, applySrvs);
	ctx->Draw(3, 0);

	// Cleanly unbind SRVs and restore main RTV + DSV + exact caller viewport!
	ctx->PSSetShaderResources(0, 3, nullSrvs);
	ctx->OMSetRenderTargets(1, &colorRtv, curDsv);
	D3D11_VIEWPORT rvp{
		static_cast<float>(vp.X), static_cast<float>(vp.Y),
		static_cast<float>(vp.Width), static_cast<float>(vp.Height),
		1.0f - vp.MaxZ, 1.0f - vp.MinZ
	};
	ctx->RSSetViewports(1, &rvp);
}

} // namespace mc::gfx
