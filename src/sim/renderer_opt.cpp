// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "renderer_opt.h"
#include "decoupled_loop.h"

#include "../core/config.h"
#include "../core/log.h"
#include "../core/patch.h"
#include "../core/sentinel.h"

#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <windows.h>

namespace mc::sim {

namespace {

struct Vec3 { float x, y, z; };

struct RwMat {
	float rx, ry, rz; uint32_t flags;
	float ux, uy, uz; uint32_t pad1;
	float ax, ay, az; uint32_t pad2;
	float px, py, pz; uint32_t pad3;
};

struct PtrNode {
	uint8_t *item;
	PtrNode *next;
};

struct AlphaLink {
	uint32_t   data0;
	uint32_t   data1;
	float      dist;
	AlphaLink *prev;
	AlphaLink *next;
};

struct AlphaLinkList {
	AlphaLink usedHead; // +0x00 (usedHead.next at +0x10)
	AlphaLink usedTail; // +0x14
	AlphaLink freeHead; // +0x28 (freeHead.next at +0x38)
	AlphaLink freeTail; // +0x3C
};

using SetupEntityVisFn    = int(__cdecl *)(uint8_t *ent, float *outDist);
using SetupMapEntityVisFn = int(__cdecl *)(uint8_t *ent, uint8_t *mi, float dist, bool bTimeOk);
using GetIsOnScreenFn     = bool(__fastcall *)(uint8_t *ent, void *edx);
using SetupScanListsFn    = void(__cdecl *)(int sx, int sy);
using RequestModelFn      = void(__cdecl *)(int modelId, int flags);
using AddEntityToRenderFn = void(__cdecl *)(uint8_t *ent, float dist);
using AddToLodRenderFn    = void(__cdecl *)(uint8_t *ent, float dist);
using IsInTimeRangeFn     = bool(__cdecl *)(int on, int off);
using IsOccludedFn        = bool(__fastcall *)(uint8_t *ent, void *edx);
using ModelAsAtomicFn     = uint8_t *(__fastcall *)(uint8_t *mi, void *edx);
using ModelGetTypeFn      = uint8_t(__fastcall *)(uint8_t *mi, void *edx);
using ModelGetTimeInfoFn  = uint8_t *(__fastcall *)(uint8_t *mi, void *edx);
using EntityDeleteRwFn    = void(__fastcall *)(uint8_t *ent, void *edx);
using EntityCreateRwFn    = void(__fastcall *)(uint8_t *ent, void *edx);

constexpr uintptr_t kIsSphereVisMat       = 0x420C40u;
constexpr uintptr_t kIsSphereVis2         = 0x420D40u;
constexpr uintptr_t kEntityGetIsOnScreen  = 0x534540u;
constexpr uintptr_t kSetupBigBuildingVis  = 0x554650u;
constexpr uintptr_t kScanSectorList       = 0x554840u;
constexpr uintptr_t kScanBigBuildingList  = 0x554B10u;
constexpr uintptr_t kInsertSorted         = 0x733910u;

constexpr uintptr_t kTheCamera            = 0xB6F028u;
constexpr uintptr_t kNearClipZ            = 0xC3EFA0u;
constexpr uintptr_t kFarClipZ             = 0xC3EF9Cu;
constexpr uintptr_t kNumActiveOccluders   = 0xC73CC0u;
constexpr uintptr_t kCurrArea             = 0xB72914u;
constexpr uintptr_t kScanCode             = 0xB7CD78u;
constexpr uintptr_t kCamPos               = 0xB76870u;
constexpr uintptr_t kCamHeading           = 0xB7684Cu;
constexpr uintptr_t kNoOfInvisEnts        = 0xB7683Cu;
constexpr uintptr_t kNoOfVisEnts          = 0xB76844u;
constexpr uintptr_t kInSectorPoly         = 0xB76850u;
constexpr uintptr_t kLoadingPriority      = 0xB76851u;
constexpr uintptr_t kScanLists            = 0xC8E0C8u;
constexpr uintptr_t kDisableStreaming     = 0x9654B0u;
constexpr uintptr_t kNumModelsRequested   = 0x8E4CB8u;

constexpr uintptr_t kFnSetupScanLists     = 0x553540u;
constexpr uintptr_t kFnRequestModel       = 0x4087E0u;
constexpr uintptr_t kFnAddEntityToRender  = 0x5534B0u;
constexpr uintptr_t kFnAddToLodRenderList = 0x553710u;
constexpr uintptr_t kFnIsInTimeRange      = 0x52CEE0u;
constexpr uintptr_t kFnIsOccluded         = 0x71FAE0u;

// Dynamically captured live operands (FLA / core.asi / arizona.asi / vorbisfile.dll safe).
uintptr_t        g_modelInfoPtrsOnScreen = 0xA9B0C8u;
bool             g_unsignedIdOnScreen    = false;

uintptr_t        g_modelInfoPtrsBig      = 0xA9B0C8u;
bool             g_unsignedIdBig         = false;
SetupMapEntityVisFn g_fnSetupMapVis      = reinterpret_cast<SetupMapEntityVisFn>(0x553F60u);
GetIsOnScreenFn  g_fnIsVisibleBig        = reinterpret_cast<GetIsOnScreenFn>(0x536BC0u);

SetupEntityVisFn g_fnSetupEntityVis      = reinterpret_cast<SetupEntityVisFn>(0x554230u);
GetIsOnScreenFn  g_fnGetIsOnScreenScan   = reinterpret_cast<GetIsOnScreenFn>(0x534540u);
uintptr_t        g_streamLoadStateBase   = 0x8E4CD0u;
uintptr_t        g_modelInfoPtrsScan     = 0xA9B0C8u;
uintptr_t        g_invisEntPtrs          = 0xB745D8u;
int32_t          g_maxInvisEnts          = 0x95;
bool             g_unsignedIdStream      = false;
bool             g_unsignedIdReq         = false;
bool             g_unsignedIdObj         = false;

uintptr_t        g_lodPtrLists           = 0xB99EB8u;
bool             g_unsignedIdLodReq      = false;

float            g_cachedHeading         = -9999.0f;
float            g_cachedSinH            = 0.0f;
float            g_cachedCosH            = 1.0f;
uint16_t         g_frustumCacheScan      = 0xFFFFu;
const uint8_t   *g_frustumCacheCam       = nullptr;
alignas(16) float g_frustumNA[4]{};
alignas(16) float g_frustumNY[4]{};

bool             g_installed             = false;
bool             g_alphaSortInstalled    = false;
bool             g_retainedReady         = true;
bool             g_wideFrustumActive     = false;
bool             g_wideRenderPhase       = false;
bool             g_inExtraSectorScan     = false;
bool             g_inExtraLodScan        = false;
uint16_t         g_lastGuardScanCode     = 0xFFFFu;
uint16_t         g_lastGuardLodScanCode  = 0xFFFFu;
float            g_wideNearShellR        = 0.0f;
float            g_wideGuardSin          = 0.0f;
float            g_wideNearPad           = 0.0f;
int              g_wideSectorRad         = 0;

void UpdateWideFrustumParams()
{
	if (!g_cfg.decoupledTick || !g_cfg.cameraInterp || SentinelLevel() < DegradeLevel::kL4UniversalUltra) {
		g_wideNearShellR = 0.0f;
		g_wideGuardSin   = 0.0f;
		g_wideNearPad    = 0.0f;
		g_wideSectorRad  = 0;
		return;
	}
	// Use configured SimHz (never MeasuredSimHz) so transient lag spikes cannot trigger a draw-call feedback spiral.
	float simHz = (g_cfg.simHz > 0u) ? static_cast<float>(g_cfg.simHz) : 100.0f;
	const float simMs = 1000.0f / (simHz > 10.0f ? simHz : 10.0f);
	float t = (simMs - 12.5f) / 17.5f;
	if (t < 0.0f) t = 0.0f;
	if (t > 1.0f) t = 1.0f;
	if (g_retainedReady) {
		// Keep wide-guard tight at >=80 Hz Sim so behind-camera entities never overflow GTA's 1000-entity visible list!
		g_wideNearShellR = (t > 0.05f) ? (12.0f + 30.0f * t) : 8.0f;
		g_wideGuardSin   = 0.22f + 0.85f * t;
		g_wideNearPad    = 4.0f  + 20.0f * t;
		g_wideSectorRad  = (t >= 0.45f) ? 1 : 0;
	} else {
		// Passthrough / Virtual GPU: avoid 360-deg near shell & 3x3 sector bloat at >=80 Hz Sim (where 1 tick <= 8 deg).
		g_wideNearShellR = (t > 0.05f) ? (15.0f + 30.0f * t) : 0.0f;
		g_wideGuardSin   = 0.18f + 0.47f * t;
		g_wideNearPad    = 4.0f  + 11.0f * t;
		g_wideSectorRad  = (t >= 0.25f) ? 1 : 0;
	}
}

inline int32_t Rel32(const void *from, const void *to)
{
	return static_cast<int32_t>(reinterpret_cast<intptr_t>(to) - (reinterpret_cast<intptr_t>(from) + 5));
}

inline bool SafeMatch(uintptr_t addr, const uint8_t *expect, size_t len)
{
	return IsReadableRange(reinterpret_cast<const void *>(addr), len) &&
	       memcmp(reinterpret_cast<const void *>(addr), expect, len) == 0;
}

inline bool WriteJmp5(uintptr_t addr, const void *target)
{
	uint8_t jmp[5] = { 0xE9u, 0, 0, 0, 0 };
	const int32_t rel = Rel32(reinterpret_cast<const void *>(addr), target);
	memcpy(jmp + 1, &rel, 4);
	return PatchBytes(addr, nullptr, jmp, 5);
}

inline uintptr_t ResolveCallTarget(uintptr_t callSite)
{
	int32_t rel = 0;
	memcpy(&rel, reinterpret_cast<const void *>(callSite + 1u), 4);
	return callSite + 5u + static_cast<uintptr_t>(static_cast<intptr_t>(rel));
}

inline void FastSinCos(float a, float &s, float &c)
{
	if (a == 0.0f) { s = 0.0f; c = 1.0f; return; }
	static constexpr float kTwoOverPi  = 0.63661977236758134308f;
	static constexpr float kPiOver2Hi  = 1.5707962512969970703125f;
	static constexpr float kPiOver2Lo  = 7.54978941586159635335207e-8f;
	static constexpr float kPiOver2Lo2 = 5.39030252995776476554468e-15f;

	const float kf = floorf(a * kTwoOverPi + 0.5f);
	const int k = static_cast<int>(kf);
	const float r = ((a - kf * kPiOver2Hi) - kf * kPiOver2Lo) - kf * kPiOver2Lo2;
	const float r2 = r * r;
	const float sr = r + r * r2 * (-0.16666667163372039795f + r2 * (0.00833333102054893970f - r2 * 0.00019839523980044760f));
	const float cr = 1.0f + r2 * (-0.5f + r2 * (0.04166666418313980103f - r2 * 0.00138883973018452525f));
	switch (k & 3) {
	case 0: s = sr;  c = cr;  break;
	case 1: s = cr;  c = -sr; break;
	case 2: s = -sr; c = -cr; break;
	case 3: s = -cr; c = sr;  break;
	}
}

inline void GetHeadingSinCos(float &sinH, float &cosH)
{
	const float h = *reinterpret_cast<const float *>(kCamHeading);
	if (h != g_cachedHeading) {
		g_cachedHeading = h;
		FastSinCos(h, g_cachedSinH, g_cachedCosH);
	}
	sinH = g_cachedSinH;
	cosH = g_cachedCosH;
}

inline int ReadModelId(const uint8_t *ent, bool isUnsigned)
{
	return isUnsigned
		? static_cast<int>(*reinterpret_cast<const uint16_t *>(ent + 0x22))
		: static_cast<int>(*reinterpret_cast<const int16_t *>(ent + 0x22));
}

inline bool IsSphereVisibleMatSse2(const uint8_t *cam, float ox, float oy, float oz, float radius, const RwMat *m)
{
	const __m128 vx = _mm_set1_ps(ox);
	const __m128 vy = _mm_set1_ps(oy);
	const __m128 vz = _mm_set1_ps(oz);
	const __m128 r0 = _mm_loadu_ps(&m->rx);
	const __m128 r1 = _mm_loadu_ps(&m->ux);
	const __m128 r2 = _mm_loadu_ps(&m->ax);
	const __m128 r3 = _mm_loadu_ps(&m->px);
	const __m128 t  = _mm_add_ps(_mm_add_ps(_mm_mul_ps(vx, r0), _mm_mul_ps(vy, r1)),
	                             _mm_add_ps(_mm_mul_ps(vz, r2), r3));

	const __m128 vY = _mm_shuffle_ps(t, t, _MM_SHUFFLE(1, 1, 1, 1));
	const float ty = _mm_cvtss_f32(vY);
	const float nearClip = *reinterpret_cast<const float *>(kNearClipZ);
	const float farClip  = *reinterpret_cast<const float *>(kFarClipZ);
	if (!(ty - radius <= farClip))
		return false;

	float effRadius = radius;
	const bool alphaFull = !g_alphaSortInstalled &&
	                       (*reinterpret_cast<const uintptr_t *>(0x00C88158u) == 0x00C8815Cu);
	const bool wideOn = (g_wideFrustumActive || g_wideRenderPhase) && !alphaFull &&
	                    (*reinterpret_cast<const int32_t *>(kNoOfVisEnts) < 750);
	if (wideOn && (g_wideNearShellR > 0.0f || g_wideGuardSin > 0.0f)) {
		if (g_wideNearShellR > 0.0f) {
			alignas(16) float tv[4];
			_mm_store_ps(tv, t);
			const float shellR = g_wideNearShellR + radius;
			if (tv[0] * tv[0] + tv[1] * tv[1] + tv[2] * tv[2] <= shellR * shellR)
				return true;
		}
		if (ty + radius < nearClip - g_wideNearPad)
			return false;
		effRadius = radius + g_wideGuardSin * (ty > 0.0f ? ty : 0.0f) + g_wideNearPad;
	} else if (ty + radius < nearClip) {
		return false;
	}

	const uint16_t curScan = *reinterpret_cast<const uint16_t *>(kScanCode);
	const auto *fn = reinterpret_cast<const float *>(cam + 0xB24);
	__m128 nA, nY;
	if (curScan == g_frustumCacheScan && cam == g_frustumCacheCam && fn[0] == g_frustumNA[0] && fn[1] == g_frustumNY[0]) {
		nA = _mm_load_ps(g_frustumNA);
		nY = _mm_load_ps(g_frustumNY);
	} else {
		const __m128 n01  = _mm_loadu_ps(fn + 0);
		const __m128 n12  = _mm_loadu_ps(fn + 4);
		const __m128 n23  = _mm_loadu_ps(fn + 8);
		nA                = _mm_shuffle_ps(n01, n23, _MM_SHUFFLE(3, 0, 3, 0));
		const __m128 nYlo = _mm_shuffle_ps(n01, n12, _MM_SHUFFLE(0, 0, 1, 1));
		const __m128 nYhi = _mm_shuffle_ps(n12, n23, _MM_SHUFFLE(2, 2, 3, 3));
		nY                = _mm_shuffle_ps(nYlo, nYhi, _MM_SHUFFLE(2, 0, 2, 0));
		_mm_store_ps(g_frustumNA, nA);
		_mm_store_ps(g_frustumNY, nY);
		g_frustumCacheScan = curScan;
		g_frustumCacheCam  = cam;
	}
	const __m128 vA   = _mm_shuffle_ps(t, t, _MM_SHUFFLE(2, 2, 0, 0));
	const __m128 dots = _mm_add_ps(_mm_mul_ps(vA, nA), _mm_mul_ps(vY, nY));

	return _mm_movemask_ps(_mm_cmple_ps(dots, _mm_set1_ps(effRadius))) == 0xF;
}

bool __fastcall HkIsSphereVisibleMat(const uint8_t *cam, void *, const Vec3 *origin, float radius, const RwMat *mat)
{
	return IsSphereVisibleMatSse2(cam, origin->x, origin->y, origin->z, radius, mat);
}

bool __fastcall HkIsSphereVisible2(const uint8_t *cam, void *, const Vec3 *origin, float radius)
{
	if (IsSphereVisibleMatSse2(cam, origin->x, origin->y, origin->z, radius,
	                           reinterpret_cast<const RwMat *>(cam + 0xA4C)))
		return true;
	if (*(cam + 0x970) != 0u) {
		return IsSphereVisibleMatSse2(cam, origin->x, origin->y, origin->z, radius,
		                              reinterpret_cast<const RwMat *>(cam + 0xA94));
	}
	return false;
}

__forceinline uintptr_t LiveModelInfoPtrs(uintptr_t &cached) noexcept
{
	const auto *pGet = reinterpret_cast<const uint8_t *>(0x00403DA4u);
	if (pGet[0] == 0x8Bu && pGet[1] == 0x04u && pGet[2] == 0x85u) {
		uintptr_t liveArr = 0; memcpy(&liveArr, pGet + 3, 4);
		if (liveArr >= 0x10000u) cached = liveArr;
	}
	return cached;
}

bool __fastcall HkEntityGetIsOnScreen(const uint8_t *ent, void *)
{
	const int modelId = ReadModelId(ent, g_unsignedIdOnScreen);
	const auto *const *miTable = reinterpret_cast<const uint8_t *const *>(LiveModelInfoPtrs(g_modelInfoPtrsOnScreen));
	const uint8_t *mi = miTable[modelId];
	if (reinterpret_cast<uintptr_t>(mi) < 0x10000u) return false;
	const uint8_t *col = *reinterpret_cast<const uint8_t *const *>(mi + 0x14);
	if (reinterpret_cast<uintptr_t>(col) < 0x10000u) return false;
	const auto *bs = reinterpret_cast<const float *>(col + 0x18); // cx, cy, cz, radius

	float wx = 0.0f, wy = 0.0f, wz = 0.0f;
	const auto *mat = *reinterpret_cast<const RwMat *const *>(ent + 0x14);
	if (mat) {
		const __m128 vx = _mm_set1_ps(bs[0]);
		const __m128 vy = _mm_set1_ps(bs[1]);
		const __m128 vz = _mm_set1_ps(bs[2]);
		const __m128 p = _mm_add_ps(_mm_add_ps(_mm_mul_ps(vx, _mm_loadu_ps(&mat->rx)),
		                                       _mm_mul_ps(vy, _mm_loadu_ps(&mat->ux))),
		                            _mm_add_ps(_mm_mul_ps(vz, _mm_loadu_ps(&mat->ax)),
		                                       _mm_loadu_ps(&mat->px)));
		alignas(16) float tmp[4];
		_mm_store_ps(tmp, p);
		wx = tmp[0]; wy = tmp[1]; wz = tmp[2];
	} else {
		const auto *st = reinterpret_cast<const float *>(ent + 0x04); // x, y, z, heading
		if (st[3] == 0.0f) {
			wx = st[0] + bs[0];
			wy = st[1] + bs[1];
			wz = st[2] + bs[2];
		} else {
			float s = 0.0f, c = 1.0f;
			FastSinCos(st[3], s, c);
			wx = st[0] + bs[0] * c - bs[1] * s;
			wy = st[1] + bs[0] * s + bs[1] * c;
			wz = st[2] + bs[2];
		}
	}

	const auto *cam = reinterpret_cast<const uint8_t *>(kTheCamera);
	if (IsSphereVisibleMatSse2(cam, wx, wy, wz, bs[3], reinterpret_cast<const RwMat *>(cam + 0xA4C)))
		return true;
	if (*(cam + 0x970) != 0u) {
		return IsSphereVisibleMatSse2(cam, wx, wy, wz, bs[3], reinterpret_cast<const RwMat *>(cam + 0xA94));
	}
	return false;
}

int __cdecl HkSetupBigBuildingVisibility(uint8_t *ent, float *outDist)
{
	const int32_t currArea = *reinterpret_cast<const int32_t *>(kCurrArea);
	const int modelId = ReadModelId(ent, g_unsignedIdBig);
	auto *const *miTable = reinterpret_cast<uint8_t *const *>(LiveModelInfoPtrs(g_modelInfoPtrsBig));
	uint8_t *mi = miTable[modelId];
	if (reinterpret_cast<uintptr_t>(mi) < 0x10000u)
		return 0;

	const uint8_t areaCode = *(ent + 0x2F);
	if (static_cast<int32_t>(areaCode) != currArea && areaCode != 13u)
		return 0;

	bool bTimeOk = true;
	void **miVt = *reinterpret_cast<void ***>(mi);
	const uint8_t modelType = reinterpret_cast<ModelGetTypeFn>(miVt[4])(mi, nullptr);
	if (modelType == 3u) {
		const uint8_t *ti = reinterpret_cast<ModelGetTimeInfoFn>(miVt[5])(mi, nullptr);
		const int16_t otherTimeModel = *reinterpret_cast<const int16_t *>(ti + 2);
		uint8_t *otherMi = (otherTimeModel != -1) ? miTable[otherTimeModel] : nullptr;
		const bool otherLoaded = (reinterpret_cast<uintptr_t>(otherMi) >= 0x10000u) &&
		                         (*reinterpret_cast<void **>(otherMi + 0x1C) != nullptr);
		const bool inRange = reinterpret_cast<IsInTimeRangeFn>(kFnIsInTimeRange)(ti[0], ti[1]);
		if (!inRange) {
			if (otherTimeModel == -1 || otherLoaded) {
				void **entVt = *reinterpret_cast<void ***>(ent);
				reinterpret_cast<EntityDeleteRwFn>(entVt[8])(ent, nullptr);
				return 0;
			}
			bTimeOk = false;
		} else if (otherLoaded) {
			*(mi + 0x0C) = 0xFFu;
		}
	} else if (modelType == 6u) {
		if (!g_fnIsVisibleBig(ent, nullptr))
			return 0;
		if (*reinterpret_cast<const int32_t *>(kNumActiveOccluders) != 0 &&
		    reinterpret_cast<IsOccludedFn>(kFnIsOccluded)(ent, nullptr))
			return 0;
		return 1;
	}

	uint8_t *lod = *reinterpret_cast<uint8_t **>(ent + 0x30);
	const uint8_t *posOwner = lod ? lod : ent;
	const uint8_t *mat = *reinterpret_cast<const uint8_t *const *>(posOwner + 0x14);
	const auto *pos = reinterpret_cast<const float *>(mat ? (mat + 0x30) : (posOwner + 0x04));
	const auto *cam = reinterpret_cast<const float *>(kCamPos);
	const float dx = pos[0] - cam[0];
	const float dy = pos[1] - cam[1];
	const float dz = pos[2] - cam[2];
	const float dist = _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(dx * dx + dy * dy + dz * dz)));
	*outDist = dist;

	const int8_t numChildrenRendered = *reinterpret_cast<const int8_t *>(ent + 0x35);
	if (numChildrenRendered > 0) {
		if (lod)
			++(*reinterpret_cast<uint8_t *>(lod + 0x35));
		if (*(ent + 0x34) > 1u) {
			reinterpret_cast<AddToLodRenderFn>(kFnAddToLodRenderList)(ent, dist);
		} else {
			*(ent + 0x35) = 0;
		}
		if (*reinterpret_cast<void **>(ent + 0x18) == nullptr) {
			void **entVt = *reinterpret_cast<void ***>(ent);
			reinterpret_cast<EntityCreateRwFn>(entVt[7])(ent, nullptr);
		}
		return 3;
	}

	const int vis = g_fnSetupMapVis(ent, mi, dist, bTimeOk);
	if (vis == 1 && *(ent + 0x34) > 1u) {
		if (lod && *(mi + 0x0C) == 0xFFu)
			++(*reinterpret_cast<uint8_t *>(lod + 0x35));
		reinterpret_cast<AddToLodRenderFn>(kFnAddToLodRenderList)(ent, dist);
		return 0;
	}
	return vis;
}

__forceinline int FastFloorToInt(float x) noexcept
{
	const int i = _mm_cvtt_ss2si(_mm_set_ss(x));
	return i - static_cast<int>(x < static_cast<float>(i));
}

void __cdecl HkScanSectorList(int sx, int sy)
{
	// NOTE: Do NOT reject sx/sy outside [0, 119]! Vanilla CRenderer::ScanSectorList (0x554840)
	// passes out-of-bounds sectors straight to CRenderer::SetupScanLists (0x553540), which wraps
	// (sx & 15, sy & 15) into CWorld::ms_aRepeatSectors to render peds, vehicles, and custom objects
	// on arenas/maps placed beyond [-3000, +3000].
	const auto *cam = reinterpret_cast<const float *>(kCamPos);
	const uint16_t scanCode = *reinterpret_cast<const uint16_t *>(kScanCode);
	if (!g_inExtraSectorScan && scanCode != g_lastGuardScanCode) {
		g_lastGuardScanCode = scanCode;
		UpdateWideFrustumParams();
		g_wideRenderPhase = (g_wideNearShellR > 0.0f || g_wideGuardSin > 0.0f);
		if (g_wideSectorRad > 0 && fabsf(cam[0]) < 1e6f && fabsf(cam[1]) < 1e6f) {
			g_inExtraSectorScan = true;
			const int camSx = FastFloorToInt((cam[0] + 3000.0f) * 0.02f);
			const int camSy = FastFloorToInt((cam[1] + 3000.0f) * 0.02f);
			// Scan center-out by ring, stopping early before crowding out forward-frustum buildings from ms_aVisibleEntityPtrs[1000].
			for (int ring = 0; ring <= g_wideSectorRad && *reinterpret_cast<const int32_t *>(kNoOfVisEnts) < 650; ++ring) {
				for (int oy = -ring; oy <= ring && *reinterpret_cast<const int32_t *>(kNoOfVisEnts) < 650; ++oy) {
					for (int ox = -ring; ox <= ring && *reinterpret_cast<const int32_t *>(kNoOfVisEnts) < 650; ++ox) {
						if (ring > 0 && abs(ox) < ring && abs(oy) < ring) continue;
						HkScanSectorList(camSx + ox, camSy + oy);
					}
				}
			}
			g_inExtraSectorScan = false;
		}
	}
	const float dx = static_cast<float>(sx - 60) * 50.0f + 25.0f - cam[0];
	const float dy = static_cast<float>(sy - 60) * 50.0f + 25.0f - cam[1];
	const float distSq = dx * dx + dy * dy;

	// Zero-atan2 / zero-sqrt cone test equivalent to |LimitRadianAngle(atan2(-dx, dy) - H)| < 0.36f.
	// cos(0.36f)^2 = 0.875896263f.
	bool bRequest = (distSq < 10000.0f);
	if (!bRequest) {
		float sinH = 0.0f, cosH = 1.0f;
		GetHeadingSinCos(sinH, cosH);
		const float dot = -dx * sinH + dy * cosH;
		if (dot > 0.0f && (dot * dot) > distSq * 0.875896263f)
			bRequest = true;
	}

	reinterpret_cast<SetupScanListsFn>(kFnSetupScanLists)(sx, sy);

	const bool prevWide = g_wideFrustumActive;
	g_wideFrustumActive = (g_wideNearShellR > 0.0f);
	auto *const *scanLists = reinterpret_cast<PtrNode *const *const *>(kScanLists);
	const auto *streamStates = reinterpret_cast<const uint8_t *>(g_streamLoadStateBase);
	auto *const *miTable = reinterpret_cast<uint8_t *const *>(LiveModelInfoPtrs(g_modelInfoPtrsScan));
	auto **invisArr = reinterpret_cast<uint8_t **>(g_invisEntPtrs);

	for (int li = 0; li < 5; ++li) {
		PtrNode *const *listPtr = scanLists[li];
		if (!listPtr) continue;
		PtrNode *node = *listPtr;
		while (node) {
			PtrNode *next = node->next;
			if (next) {
				_mm_prefetch(reinterpret_cast<const char *>(next), _MM_HINT_T0);
				if (next->item)
					_mm_prefetch(reinterpret_cast<const char *>(next->item), _MM_HINT_T0);
			}
			uint8_t *ent = node->item;
			node = next;

			if (*reinterpret_cast<const uint16_t *>(ent + 0x2C) == scanCode)
				continue;
			*reinterpret_cast<uint16_t *>(ent + 0x2C) = scanCode;

			uint32_t flags = *reinterpret_cast<uint32_t *>(ent + 0x1C);
			flags &= 0xFFFDFFFFu;
			*reinterpret_cast<uint32_t *>(ent + 0x1C) = flags;

			float dist = 0.0f;
			const int vis = g_fnSetupEntityVis(ent, &dist);
			switch (vis) {
			case 0: {
				if ((*(ent + 0x36) & 7u) != 4u)
					break;
				const int mid = ReadModelId(ent, g_unsignedIdObj);
				uint8_t *mi = miTable[mid];
				if (reinterpret_cast<uintptr_t>(mi) < 0x10000u) break;
				void **miVt = *reinterpret_cast<void ***>(mi);
				uint8_t *atomicMi = reinterpret_cast<ModelAsAtomicFn>(miVt[1])(mi, nullptr);
				if (!atomicMi) break;
				const uint16_t mf = *reinterpret_cast<const uint16_t *>(atomicMi + 0x12) & 0x7800u;
				if (mf != 0x2000u && mf != 0x2800u)
					break;
				// Fall through to case 2 (exact vanilla behavior at 0x554A1F).
			}
			[[fallthrough]];
			case 2: {
				uint32_t f2 = *reinterpret_cast<uint32_t *>(ent + 0x1C) | 0x20000u;
				*reinterpret_cast<uint32_t *>(ent + 0x1C) = f2;
				if ((f2 & 0x200000u) == 0u)
					break;
				const uint8_t *mat = *reinterpret_cast<const uint8_t *const *>(ent + 0x14);
				const auto *pos = reinterpret_cast<const float *>(mat ? (mat + 0x30) : (ent + 0x04));
				float thresh = 30.0f;
				if (((*(ent + 0x36) & 7u) == 2u) && ((*(ent + 0x42D) & 1u) != 0u))
					thresh = 200.0f;
				const float rx = cam[0] - pos[0];
				if (rx > -thresh && rx < thresh) {
					const float ry = cam[1] - pos[1];
					if (ry > -thresh && ry < thresh) {
						int32_t cnt = *reinterpret_cast<int32_t *>(kNoOfInvisEnts);
						if (cnt < g_maxInvisEnts) {
							invisArr[cnt] = ent;
							*reinterpret_cast<int32_t *>(kNoOfInvisEnts) = cnt + 1;
						}
					}
				}
				break;
			}
			case 1:
				reinterpret_cast<AddEntityToRenderFn>(kFnAddEntityToRender)(ent, dist);
				break;
			case 3: {
				if (*reinterpret_cast<const uint8_t *>(kDisableStreaming) != 0u)
					break;
				if (!g_fnGetIsOnScreenScan(ent, nullptr))
					break;
				if (*reinterpret_cast<const uint8_t *>(kLoadingPriority) != 0u)
					break;
				const int midS = ReadModelId(ent, g_unsignedIdStream);
				const uint8_t loadSt = (midS >= 0) ? streamStates[static_cast<size_t>(midS) * 20u] : 1u;
				if (loadSt != 1u) {
					const bool occ = (*reinterpret_cast<const int32_t *>(kNumActiveOccluders) != 0) &&
					                 reinterpret_cast<IsOccludedFn>(kFnIsOccluded)(ent, nullptr);
					if (!occ && bRequest)
						*reinterpret_cast<uint8_t *>(kInSectorPoly) = 1u;
					if (!bRequest && *reinterpret_cast<const uint8_t *>(kInSectorPoly) != 0u &&
					    *reinterpret_cast<const int32_t *>(kNumModelsRequested) >= 1)
						break;
				} else if (!bRequest && *reinterpret_cast<const uint8_t *>(kInSectorPoly) != 0u &&
				           *reinterpret_cast<const int32_t *>(kNumModelsRequested) >= 1) {
					break;
				}
				const int midR = ReadModelId(ent, g_unsignedIdReq);
				reinterpret_cast<RequestModelFn>(kFnRequestModel)(midR, 0);
				break;
			}
			default:
				break;
			}
		}
	}
	g_wideFrustumActive = prevWide;
}

void __cdecl HkScanBigBuildingList(int sx, int sy)
{
	if (sx < 0 || sy < 0 || sx >= 30 || sy >= 30)
		return;

	const auto *cam = reinterpret_cast<const float *>(kCamPos);
	const uint16_t scanCode = *reinterpret_cast<const uint16_t *>(kScanCode);
	if (!g_inExtraLodScan && scanCode != g_lastGuardLodScanCode && g_wideSectorRad > 0) {
		g_lastGuardLodScanCode = scanCode;
		g_inExtraLodScan = true;
		const int camLx = FastFloorToInt((cam[0] + 3000.0f) * 0.005f);
		const int camLy = FastFloorToInt((cam[1] + 3000.0f) * 0.005f);
		for (int oy = -1; oy <= 1; ++oy) {
			for (int ox = -1; ox <= 1; ++ox) {
				const int nx = camLx + ox, ny = camLy + oy;
				if (nx >= 0 && nx < 30 && ny >= 0 && ny < 30)
					HkScanBigBuildingList(nx, ny);
			}
		}
		g_inExtraLodScan = false;
	}

	PtrNode *node = reinterpret_cast<PtrNode *const *>(g_lodPtrLists)[sy * 30 + sx];
	if (!node)
		return;

	const float dx = static_cast<float>(sx - 15) * 200.0f + 100.0f - cam[0];
	const float dy = static_cast<float>(sy - 15) * 200.0f + 100.0f - cam[1];
	const float distSq = dx * dx + dy * dy;

	// Zero-atan2 / zero-sqrt cone test equivalent to |LimitRadianAngle(atan2(-dx, dy) - H)| <= 0.70f.
	// cos(0.70f)^2 = 0.584983578f.
	bool bRequest = (distSq < 80000.0f);
	if (!bRequest) {
		float sinH = 0.0f, cosH = 1.0f;
		GetHeadingSinCos(sinH, cosH);
		const float dot = -dx * sinH + dy * cosH;
		if (dot > 0.0f && (dot * dot) >= distSq * 0.584983578f)
			bRequest = true;
	}

	const bool prevWide = g_wideFrustumActive;
	g_wideFrustumActive = (g_wideNearShellR > 0.0f);
	while (node) {
		PtrNode *next = node->next;
		if (next) {
			_mm_prefetch(reinterpret_cast<const char *>(next), _MM_HINT_T0);
			if (next->item)
				_mm_prefetch(reinterpret_cast<const char *>(next->item), _MM_HINT_T0);
		}
		uint8_t *ent = node->item;
		node = next;

		if (*reinterpret_cast<const uint16_t *>(ent + 0x2C) == scanCode)
			continue;
		*reinterpret_cast<uint16_t *>(ent + 0x2C) = scanCode;

		float dist = 0.0f;
		const int vis = HkSetupBigBuildingVisibility(ent, &dist);
		if (vis == 1) {
			reinterpret_cast<AddEntityToRenderFn>(kFnAddEntityToRender)(ent, dist + 0.01f);
			*reinterpret_cast<uint32_t *>(ent + 0x1C) &= 0xFFFDFFFFu;
		} else if (vis == 3) {
			if (bRequest && *reinterpret_cast<const uint8_t *>(kDisableStreaming) == 0u) {
				const int mid = ReadModelId(ent, g_unsignedIdLodReq);
				reinterpret_cast<RequestModelFn>(kFnRequestModel)(mid, 0);
			}
		}
	}
	g_wideFrustumActive = prevWide;
}

// Finger-indexed CLinkList<AlphaObjectInfo>::InsertSorted (0x733910):
// Turns O(N^2) x87 linked-list scan (up to 4000 FLA nodes) into O(log 64 + ~12 hops) with zero struct changes.
struct FingerEntry {
	float      key;
	AlphaLink *node;
};

struct ListIndex {
	AlphaLinkList *list     = nullptr;
	uint32_t       frameCnt = 0;
	int            inserts  = 0;
	int            nFing    = 0;
	FingerEntry    fing[64]{};
};

constexpr int kMaxTrackedLists = 8;
ListIndex g_listIdx[kMaxTrackedLists]{};

ListIndex *FindOrInitListIndex(AlphaLinkList *list)
{
	for (int i = 0; i < kMaxTrackedLists; ++i) {
		if (g_listIdx[i].list == list)
			return &g_listIdx[i];
	}
	for (int i = 0; i < kMaxTrackedLists; ++i) {
		if (g_listIdx[i].list == nullptr) {
			g_listIdx[i].list    = list;
			g_listIdx[i].inserts = 0;
			g_listIdx[i].nFing   = 0;
			return &g_listIdx[i];
		}
	}
	return nullptr;
}

AlphaLink *__fastcall HkInsertSorted(AlphaLinkList *list, void *, const AlphaLink *item)
{
	AlphaLink *const tail     = &list->usedTail;
	AlphaLink *const freeTail = &list->freeTail;
	AlphaLink *const headNext = list->usedHead.next;
	const float key = item->dist;
	const uint32_t curFrame = *reinterpret_cast<const uint32_t *>(0xB7CB4Cu); // CTimer::m_FrameCounter

	ListIndex *idx = FindOrInitListIndex(list);
	if (idx && (headNext == tail || idx->frameCnt != curFrame)) {
		idx->frameCnt = curFrame;
		idx->inserts  = 0;
		idx->nFing    = 0;
	}

	AlphaLink *cur = headNext;
	bool usedFinger = false;
	if (idx && idx->nFing > 0 && cur != tail) {
		int lo = 0, hi = idx->nFing;
		while (lo < hi) {
			const int mid = (lo + hi) >> 1;
			if (idx->fing[mid].key < key)
				lo = mid + 1;
			else
				hi = mid;
		}
		if (lo > 0) {
			const FingerEntry &fe = idx->fing[lo - 1];
			if (fe.node && fe.node->next && fe.node->prev && fe.node->dist == fe.key) {
				cur = fe.node->next;
				usedFinger = true;
			} else {
				idx->nFing   = 0;
				idx->inserts = 0;
			}
		}
	}

	while (cur != tail && cur != freeTail && cur->dist < key)
		cur = cur->next;
	if (usedFinger && cur == freeTail) {
		// External Remove() invalidated a finger into freeList: reset and scan cleanly from head.
		if (idx) { idx->nFing = 0; idx->inserts = 0; }
		cur = headNext;
		while (cur != tail && cur->dist < key)
			cur = cur->next;
	}

	AlphaLink *freeNode = list->freeHead.next;
	if (freeNode == freeTail) {
		freeNode = static_cast<AlphaLink *>(GrowAlphaLinkFreeList(list));
		if (!freeNode) return nullptr;
	}
	freeNode->data0 = item->data0; freeNode->data1 = item->data1; freeNode->dist = key;
	freeNode->next->prev = freeNode->prev; freeNode->prev->next = freeNode->next;
	AlphaLink *prev = cur->prev;
	freeNode->next = prev->next; prev->next->prev = freeNode;
	freeNode->prev = prev; prev->next = freeNode;
	if (idx && ((++idx->inserts & 15) == 0)) {
		if (idx->nFing >= 64) {
			int w = 0;
			for (int i = 1; i < 64; i += 2) idx->fing[w++] = idx->fing[i];
			idx->nFing = w;
		}
		int pos = 0;
		while (pos < idx->nFing && idx->fing[pos].key < key) ++pos;
		if (!(pos < idx->nFing && idx->fing[pos].key == key)) {
			for (int j = idx->nFing; j > pos; --j) idx->fing[j] = idx->fing[j - 1];
			idx->fing[pos] = { key, freeNode }; ++idx->nFing;
		}
	}
	return freeNode;
}

} // namespace

void InstallRendererOpt(bool retainedReady)
{
	g_retainedReady = retainedReady;
	if (g_installed || !IsGta10US()) return;
	g_installed = true;
	int hooked = 0;

	// 1. CCamera::IsSphereVisible (0x420C40 & 0x420D40)
	static constexpr uint8_t kSigSphereMat[16] = { 0x83, 0xEC, 0x0C, 0x8B, 0x44, 0x24, 0x10, 0xD9, 0x40, 0x04, 0x8B, 0x54, 0x24, 0x18, 0x56, 0x52 };
	static constexpr uint8_t kSigSphere2[16]   = { 0x53, 0x8B, 0x5C, 0x24, 0x08, 0x56, 0x57, 0x8B, 0x7C, 0x24, 0x14, 0x8B, 0xF1, 0x8D, 0x86, 0x4C };
	bool okSphMat = SafeMatch(kIsSphereVisMat, kSigSphereMat, sizeof(kSigSphereMat)) &&
	                WriteJmp5(kIsSphereVisMat, reinterpret_cast<const void *>(&HkIsSphereVisibleMat));
	bool okSph2   = SafeMatch(kIsSphereVis2, kSigSphere2, sizeof(kSigSphere2)) &&
	                WriteJmp5(kIsSphereVis2, reinterpret_cast<const void *>(&HkIsSphereVisible2));
	if (okSphMat) ++hooked;
	if (okSph2)   ++hooked;

	// 2. FLA-safe fused CEntity::GetIsOnScreen (0x534540) — also supports E9 pre-filter stubs (e.g. aggmain localPlayer check).
	static constexpr uint8_t kSigOnScreenA[7] = { 0x83, 0xEC, 0x10, 0x56, 0x8B, 0xF1, 0x0F };
	static constexpr uint8_t kSigOnScreenB[5] = { 0x46, 0x22, 0x8B, 0x0C, 0x85 };
	static constexpr uint8_t kSigOnScreenC[3] = { 0x8B, 0x51, 0x14 };
	bool okOnScreen = false;
	if (SafeMatch(kEntityGetIsOnScreen, kSigOnScreenA, sizeof(kSigOnScreenA)) &&
	    SafeMatch(kEntityGetIsOnScreen + 8u, kSigOnScreenB, sizeof(kSigOnScreenB)) &&
	    SafeMatch(kEntityGetIsOnScreen + 17u, kSigOnScreenC, sizeof(kSigOnScreenC))) {
		const uint8_t op = *reinterpret_cast<const uint8_t *>(kEntityGetIsOnScreen + 7u);
		if (op == 0xBFu || op == 0xB7u) {
			g_unsignedIdOnScreen = (op == 0xB7u);
			memcpy(&g_modelInfoPtrsOnScreen, reinterpret_cast<const void *>(kEntityGetIsOnScreen + 13u), 4);
			okOnScreen = WriteJmp5(kEntityGetIsOnScreen, reinterpret_cast<const void *>(&HkEntityGetIsOnScreen));
			if (okOnScreen) ++hooked;
		}
	} else if (IsReadableRange(reinterpret_cast<const void *>(kEntityGetIsOnScreen), 20u) &&
	           *reinterpret_cast<const uint8_t *>(kEntityGetIsOnScreen) == 0xE9u &&
	           *reinterpret_cast<const uint8_t *>(kEntityGetIsOnScreen + 6u) == 0x0Fu &&
	           SafeMatch(kEntityGetIsOnScreen + 8u, kSigOnScreenB, sizeof(kSigOnScreenB)) &&
	           SafeMatch(kEntityGetIsOnScreen + 17u, kSigOnScreenC, sizeof(kSigOnScreenC))) {
		const uint8_t op = *reinterpret_cast<const uint8_t *>(kEntityGetIsOnScreen + 7u);
		const uintptr_t stubVa = ResolveCallTarget(kEntityGetIsOnScreen);
		if ((op == 0xBFu || op == 0xB7u) && stubVa >= 0x10000u &&
		    IsReadableRange(reinterpret_cast<const void *>(stubVa), 64u)) {
			const auto *sb = reinterpret_cast<const uint8_t *>(stubVa);
			bool stubRestoresAndResumes = false;
			for (size_t off = 0; off + 8u <= 64u; ++off) {
				if (memcmp(sb + off, kSigOnScreenA, 6u) != 0) continue;
				const size_t after = off + 6u;
				if (after + 2u <= 64u && sb[after] == 0xFFu && sb[after + 1u] == 0xE0u && off >= 5u && sb[off - 5u] == 0xB8u) {
					uint32_t retVa = 0; memcpy(&retVa, sb + off - 4u, 4);
					if (retVa == kEntityGetIsOnScreen + 6u) { stubRestoresAndResumes = true; break; }
				}
				if (after + 5u <= 64u && sb[after] == 0xE9u && ResolveCallTarget(stubVa + after) == kEntityGetIsOnScreen + 6u) {
					stubRestoresAndResumes = true; break;
				}
			}
			if (stubRestoresAndResumes) {
				static auto *s_midStub = []() -> uint8_t * {
					auto *m = static_cast<uint8_t *>(VirtualAlloc(nullptr, 32u, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
					if (!m) return nullptr;
					// Unwind `sub esp, 0x10; push esi; mov esi, ecx` executed by pre-filter stub, then tail-jmp HkEntityGetIsOnScreen.
					static constexpr uint8_t kUnwind[6] = { 0x8B, 0xCE, 0x5E, 0x83, 0xC4, 0x10 }; // mov ecx, esi; pop esi; add esp, 0x10
					memcpy(m, kUnwind, 6u);
					m[6] = 0xE9u;
					const int32_t r = Rel32(m + 6, reinterpret_cast<const void *>(&HkEntityGetIsOnScreen));
					memcpy(m + 7, &r, 4);
					DWORD oldProt = 0; VirtualProtect(m, 32u, PAGE_EXECUTE_READ, &oldProt);
					FlushInstructionCache(GetCurrentProcess(), m, 11u);
					return m;
				}();
				if (s_midStub) {
					g_unsignedIdOnScreen = (op == 0xB7u);
					memcpy(&g_modelInfoPtrsOnScreen, reinterpret_cast<const void *>(kEntityGetIsOnScreen + 13u), 4);
					okOnScreen = WriteJmp5(kEntityGetIsOnScreen + 6u, s_midStub);
					if (okOnScreen) ++hooked;
				}
			}
		}
	}

	// 3. FLA-safe CRenderer::SetupBigBuildingVisibility (0x554650)
	static constexpr uint8_t kSigBigVisA[15] = {
		0x83, 0xEC, 0x10, 0x8B, 0x15, 0x14, 0x29, 0xB7,
		0x00, 0x56, 0x8B, 0x74, 0x24, 0x18, 0x0F
	};
	static constexpr uint8_t kSigBigVisB[6] = { 0x46, 0x22, 0x57, 0x8B, 0x3C, 0x85 };
	bool okBigVis = false;
	if (SafeMatch(kSetupBigBuildingVis, kSigBigVisA, sizeof(kSigBigVisA)) &&
	    SafeMatch(kSetupBigBuildingVis + 16u, kSigBigVisB, sizeof(kSigBigVisB)) &&
	    IsReadableRange(reinterpret_cast<const void *>(0x554714u), 5) &&
	    IsReadableRange(reinterpret_cast<const void *>(0x55480Au), 5) &&
	    *reinterpret_cast<const uint8_t *>(0x554714u) == 0xE8u &&
	    *reinterpret_cast<const uint8_t *>(0x55480Au) == 0xE8u) {
		const uint8_t op = *reinterpret_cast<const uint8_t *>(kSetupBigBuildingVis + 15u);
		if (op == 0xBFu || op == 0xB7u) {
			g_unsignedIdBig  = (op == 0xB7u);
			memcpy(&g_modelInfoPtrsBig, reinterpret_cast<const void *>(kSetupBigBuildingVis + 22u), 4);
			g_fnIsVisibleBig = reinterpret_cast<GetIsOnScreenFn>(ResolveCallTarget(0x554714u));
			g_fnSetupMapVis  = reinterpret_cast<SetupMapEntityVisFn>(ResolveCallTarget(0x55480Au));
			okBigVis = WriteJmp5(kSetupBigBuildingVis, reinterpret_cast<const void *>(&HkSetupBigBuildingVisibility));
			if (okBigVis) ++hooked;
		}
	}

	// 4. CRenderer::ScanSectorList (0x554840) — captures live core.asi / arizona.asi / FLA operands!
	static constexpr uint8_t kSigScanSec[20] = {
		0x83, 0xEC, 0x0C, 0x53, 0x55, 0x56, 0x8B, 0x74,
		0x24, 0x1C, 0x8D, 0x46, 0xC4, 0x89, 0x44, 0x24,
		0x1C, 0xDB, 0x44, 0x24
	};
	static constexpr uint8_t kSigStreamOp[3] = { 0x80, 0x3C, 0x95 };
	static constexpr uint8_t kSigMiOp[3]     = { 0x8B, 0x0C, 0x85 };
	static constexpr uint8_t kSigInvisOp[3]  = { 0x89, 0x34, 0x85 };
	bool okScanSec = false;
	if (SafeMatch(kScanSectorList, kSigScanSec, sizeof(kSigScanSec)) &&
	    IsReadableRange(reinterpret_cast<const void *>(0x554937u), 0x1A0u) &&
	    *reinterpret_cast<const uint8_t *>(0x554937u) == 0xE8u &&
	    *reinterpret_cast<const uint8_t *>(0x55495Eu) == 0xE8u &&
	    SafeMatch(0x55497Fu, kSigStreamOp, 3) &&
	    SafeMatch(0x5549F3u, kSigMiOp, 3) &&
	    *reinterpret_cast<const uint8_t *>(0x554ABDu) == 0x3Du &&
	    SafeMatch(0x554AC4u, kSigInvisOp, 3)) {
		const uint8_t opS = *reinterpret_cast<const uint8_t *>(0x554979u);
		const uint8_t opR = *reinterpret_cast<const uint8_t *>(0x5549BAu);
		const uint8_t opO = *reinterpret_cast<const uint8_t *>(0x5549F0u);
		if ((opS == 0xBFu || opS == 0xB7u) && (opR == 0xBFu || opR == 0xB7u) && (opO == 0xBFu || opO == 0xB7u)) {
			g_fnSetupEntityVis    = reinterpret_cast<SetupEntityVisFn>(ResolveCallTarget(0x554937u));
			g_fnGetIsOnScreenScan = reinterpret_cast<GetIsOnScreenFn>(ResolveCallTarget(0x55495Eu));
			memcpy(&g_streamLoadStateBase, reinterpret_cast<const void *>(0x554982u), 4);
			memcpy(&g_modelInfoPtrsScan,   reinterpret_cast<const void *>(0x5549F6u), 4);
			memcpy(&g_maxInvisEnts,        reinterpret_cast<const void *>(0x554ABEu), 4);
			memcpy(&g_invisEntPtrs,        reinterpret_cast<const void *>(0x554AC7u), 4);
			g_unsignedIdStream = (opS == 0xB7u);
			g_unsignedIdReq    = (opR == 0xB7u);
			g_unsignedIdObj    = (opO == 0xB7u);
			okScanSec = WriteJmp5(kScanSectorList, reinterpret_cast<const void *>(&HkScanSectorList));
			if (okScanSec) ++hooked;
		}
	}

	// 5. CRenderer::ScanBigBuildingList (0x554B10) — only if SetupBigBuildingVisibility succeeded cleanly
	static constexpr uint8_t kSigScanBig[20] = {
		0x8B, 0x4C, 0x24, 0x04, 0x85, 0xC9, 0x0F, 0x8C,
		0x36, 0x01, 0x00, 0x00, 0x8B, 0x44, 0x24, 0x08,
		0x85, 0xC0, 0x0F, 0x8C
	};
	static constexpr uint8_t kSigLodOp[3] = { 0x8D, 0x14, 0x95 };
	static constexpr uint8_t kSigLodCmpX[3] = { 0x83, 0xF9, 0x1E }; // cmp ecx, 30
	static constexpr uint8_t kSigLodCmpY[3] = { 0x83, 0xF8, 0x1E }; // cmp eax, 30
	static constexpr uint8_t kSigLodMul[3]  = { 0x6B, 0xD2, 0x1E }; // imul edx, edx, 30
	static constexpr uint8_t kSigLodOffX[3] = { 0x83, 0xC1, 0xF1 }; // add ecx, -15
	static constexpr uint8_t kSigLodOffY[3] = { 0x83, 0xC0, 0xF1 }; // add eax, -15
	bool okScanBig = false;
	if (okBigVis && SafeMatch(kScanBigBuildingList, kSigScanBig, sizeof(kSigScanBig)) &&
	    SafeMatch(0x554B28u, kSigLodCmpX, 3) && SafeMatch(0x554B31u, kSigLodCmpY, 3) &&
	    SafeMatch(0x554B3Bu, kSigLodMul, 3)  && SafeMatch(0x554B41u, kSigLodOffX, 3) &&
	    SafeMatch(0x554B48u, kSigLodOffY, 3) &&
	    SafeMatch(0x554B54u, kSigLodOp, 3) && IsReadableRange(reinterpret_cast<const void *>(0x554C16u), 1)) {
		const uint8_t opL = *reinterpret_cast<const uint8_t *>(0x554C16u);
		if (opL == 0xBFu || opL == 0xB7u) {
			memcpy(&g_lodPtrLists, reinterpret_cast<const void *>(0x554B57u), 4);
			g_unsignedIdLodReq = (opL == 0xB7u);
			okScanBig = WriteJmp5(kScanBigBuildingList, reinterpret_cast<const void *>(&HkScanBigBuildingList));
			if (okScanBig) ++hooked;
		}
	}

	// 6. CLinkList<AlphaObjectInfo>::InsertSorted (0x733910)
	static constexpr uint8_t kSigInsertSorted[16] = {
		0x8B, 0x51, 0x10, 0x56, 0x8B, 0x74, 0x24, 0x08,
		0x57, 0x8D, 0x79, 0x14, 0x3B, 0xD7, 0x74, 0x14
	};
	bool okInsert = SafeMatch(kInsertSorted, kSigInsertSorted, sizeof(kSigInsertSorted)) &&
	                WriteJmp5(kInsertSorted, reinterpret_cast<const void *>(&HkInsertSorted));
	g_alphaSortInstalled = okInsert;
	if (okInsert) ++hooked;

	// 7. Full CRenderer::PreRender (0x553910) + non-CObject InsertEntityIntoSortedList fast path.
	uintptr_t preMiPtrs = g_modelInfoPtrsOnScreen;
	bool      preUnsId  = g_unsignedIdOnScreen;
	if (preMiPtrs == 0xA9B0C8u && okBigVis && g_modelInfoPtrsBig != 0xA9B0C8u) {
		preMiPtrs = g_modelInfoPtrsBig;
		preUnsId  = g_unsignedIdBig;
	} else if (preMiPtrs == 0xA9B0C8u && okScanSec && g_modelInfoPtrsScan != 0xA9B0C8u) {
		preMiPtrs = g_modelInfoPtrsScan;
		preUnsId  = g_unsignedIdObj;
	}
	const int preRes = InstallRendererPreAndInsertOpt(
		preMiPtrs, preUnsId,
		okInsert ? reinterpret_cast<void *>(&HkInsertSorted) : reinterpret_cast<void *>(kInsertSorted));
	const bool okPreRnd = (preRes & 1) != 0;
	if (okPreRnd) ++hooked;

	LogInfo("RendererOpt: %d/8 hooks active (Sph=%d/%d OnScr=%d BigVis=%d ScanSec=%d ScanBig=%d AlphaSort=%d PreRnd=%d FLA=%d)",
	        hooked, okSphMat ? 1 : 0, okSph2 ? 1 : 0, okOnScreen ? 1 : 0,
	        okBigVis ? 1 : 0, okScanSec ? 1 : 0, okScanBig ? 1 : 0, okInsert ? 1 : 0, okPreRnd ? 1 : 0,
	        (g_modelInfoPtrsOnScreen != 0xA9B0C8u) ? 1 : 0);
}

void SetRendererOptWidePhase(bool active)
{
	g_wideRenderPhase = active;
}

} // namespace mc::sim
