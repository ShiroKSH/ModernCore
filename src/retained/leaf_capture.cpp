// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "leaf_capture.h"
#include "car_envmap.h"
#include "geometry_cache.h"
#include "im3d_capture.h"
#include "im3d_shadow_motion.h"
#include "motion_tracker.h"
#include "ped_attach_lock.h"
#include "ped_skin_batch.h"
#include "world2d_anchors.h"
#include "../core/config.h"
#include "../core/debug_diag.h"
#include "../core/debug_session.h"
#include "../core/debug_session_cam_deep.h"
#include "../core/gta_addrs.h"
#include "../core/log.h"
#include "../core/patch.h"
#include "../core/render_debug.h"
#include "../core/rw_types.h"
#include "../core/sentinel.h"
#include "../sim/cpu_opt_gta.h"
#include "../gfx/d3d11_device9.h"

#include <algorithm>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <xmmintrin.h>

namespace mc::retained {

namespace {

using RenderCbFn     = void(__cdecl *)(void *repEntry, void *object, uint8_t type, uint32_t flags);
using AllInOneNodeFn = int32_t(__cdecl *)(void *self, const rw::RxPipelineNodeParam *params);
using SkinNodeFn     = int32_t(__cdecl *)(void *self, const rw::RxPipelineNodeParam *params);
using GeomDestroyFn  = int32_t(__cdecl *)(rw::RpGeometry *geom);
using ClumpRenderFn  = void *(__cdecl *)(void *clump);
using VehRenderFn    = void(__fastcall *)(void *veh, void *edx);
using FrameGetLtmFn  = rw::RwMatrix *(__cdecl *)(rw::RwFrame *frame);

RenderCbFn     g_origBuildingDnCb  = nullptr;
RenderCbFn     g_origBuildingCb    = nullptr;
RenderCbFn     g_origCarEnvMapCb   = nullptr;
RenderCbFn     g_origMatFxCb       = nullptr;
RenderCbFn     g_origDefaultCb     = nullptr;
AllInOneNodeFn g_origAllInOneNode  = nullptr;
SkinNodeFn     g_origSkinNode      = nullptr;
GeomDestroyFn  g_origGeomDestroy   = nullptr;
ClumpRenderFn  g_origClumpRender   = nullptr;
VehRenderFn    g_origVehicleRender = nullptr;
bool           g_inAllInOneFallback = false, g_leafCapturedInNode = false;
int            g_inClumpRender      = 0;

mc::gfx::ProxyD3D11Device9 *g_dev = nullptr;
GeometryCache              *g_geomCache = nullptr;
PedSkinBatcher             *g_skinBatch = nullptr;
struct RwLightSnap {
	float amb[3] = { 0.45f, 0.45f, 0.45f }, sun[3] = { 0.0f, 0.0f, 0.0f }, dir[3] = { 0.0f, 0.0f, -1.0f };
	bool  valid  = false;
};

struct PendingDrawBuf {
	mc::gfx::RetainedDrawSubmit *ptr = nullptr; size_t cnt = 0, cap = 0;
	void Reserve(size_t n) {
		if (n <= cap) return;
		size_t newCap = cap ? cap : 4096u; while (newCap < n) newCap *= 2u;
		if (auto *mem = static_cast<mc::gfx::RetainedDrawSubmit *>(realloc(ptr, newCap * sizeof(mc::gfx::RetainedDrawSubmit)))) { ptr = mem; cap = newCap; }
	}
	mc::gfx::RetainedDrawSubmit &PushUninitialized() { if (cnt >= cap) Reserve(cnt + 1u); return ptr[cnt++]; }
	bool empty() const { return cnt == 0; } size_t size() const { return cnt; } void clear() { cnt = 0; }
	void resize(size_t n) { if (n < cnt) cnt = n; } mc::gfx::RetainedDrawSubmit *data() { return ptr; }
	void Release() { free(ptr); ptr = nullptr; cnt = 0; cap = 0; }
};

PendingDrawBuf g_pendingAlphaDraws;
uint32_t       g_pendingStart          = 0u;
uint32_t       g_pendingCount          = 0u;
bool           g_pendingHasLit         = false;
RwLightSnap g_pendingLights{};
uint32_t    g_sortSeq = 0;
uint64_t    g_dbgLastSimFrame = 0;
uint32_t    g_dbgBatchIdx = 0;
bool        g_installed = false;
int         g_sehFaults = 0;

void CopyRwTexNameSafe(const rw::RpMaterial *mat, char out[24])
{
	out[0] = '\0';
	if (!mat || !mat->texture) return;
	for (int i = 0; i < 23; ++i) {
		const char ch = mat->texture->name[i];
		if (ch == '\0') break;
		out[i] = (ch >= 32 && ch < 127) ? ch : '?';
		out[i + 1] = '\0';
	}
}

void RecordDebugReject(rw::RpAtomic *atomic, const rw::RpGeometry *geom, uint8_t reason,
                       bool isDnPipe, bool isBuildingPipe, bool isCarPipe,
                       uint32_t extraCode, const rw::RpMaterial *mat,
                       const mc::gfx::ProxyD3D11Device9::RetainedRenderStates *rs,
                       const rw::RwMatrix *ltm)
{
	if (!mc::IsRenderDebugRecording() || !g_dev) return;
	mc::RndDbgRejectedItem r{};
	r.simFrameId = g_dev->CurrentFrameId();
	r.atomicLow  = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(atomic));
	r.numMeshes  = (geom && geom->mesh) ? geom->mesh->numMeshes : 0u;
	r.extraCode  = extraCode;
	r.reason     = reason;
	r.pipe       = isCarPipe ? 3u : (isDnPipe ? 2u : (isBuildingPipe ? 1u : 0u));
	if (rs) {
		r.zWrite     = rs->zWrite ? 1u : 0u;
		r.alphaBlend = rs->alphaBlend ? 1u : 0u;
		r.cullMode   = static_cast<uint8_t>(rs->cullMode & 0xFFu);
		r.alphaRef   = static_cast<uint8_t>(rs->alphaRef & 0xFFu);
	}
	if (ltm) {
		r.worldPos[0] = ltm->pos.x; r.worldPos[1] = ltm->pos.y; r.worldPos[2] = ltm->pos.z;
	}
	CopyRwTexNameSafe(mat, r.texName);
	mc::RenderDebugRecordRejected(r);
}

void SampleRwLightsNoSeh(RwLightSnap &out)
{
	out = RwLightSnap{};
	const rw::RpLight *pAmb = *reinterpret_cast<const rw::RpLight *const *>(gta::kLightAmbient);
	if (pAmb && reinterpret_cast<uintptr_t>(pAmb) >= 0x10000u) {
		if (pAmb->object.object.flags & rw::kRpLightAtomicsFlag) {
			out.amb[0] = pAmb->color.r;
			out.amb[1] = pAmb->color.g;
			out.amb[2] = pAmb->color.b;
		} else {
			out.amb[0] = out.amb[1] = out.amb[2] = 0.0f;
		}
	}
	const rw::RpLight *pDir = *reinterpret_cast<const rw::RpLight *const *>(gta::kLightDirect);
	if (pDir && reinterpret_cast<uintptr_t>(pDir) >= 0x10000u) {
		if (pDir->object.object.flags & rw::kRpLightAtomicsFlag) {
			out.sun[0] = pDir->color.r;
			out.sun[1] = pDir->color.g;
			out.sun[2] = pDir->color.b;
		}
		if (pDir->object.object.parent) {
			static uint64_t s_sunFid = UINT64_MAX; static const void *s_sunParent = nullptr; static float s_sunDir[3] = { 0.0f, 0.0f, -1.0f };
			const uint64_t fid = g_dev ? g_dev->CurrentFrameId() : 0u;
			if (fid != s_sunFid || pDir->object.object.parent != s_sunParent) {
				if (const rw::RwMatrix *lLtm = reinterpret_cast<FrameGetLtmFn>(gta::kRwFrameGetLtm)(static_cast<rw::RwFrame *>(pDir->object.object.parent))) { s_sunDir[0] = lLtm->at.x; s_sunDir[1] = lLtm->at.y; s_sunDir[2] = lLtm->at.z; }
				s_sunFid = fid; s_sunParent = pDir->object.object.parent;
			}
			out.dir[0] = s_sunDir[0]; out.dir[1] = s_sunDir[1]; out.dir[2] = s_sunDir[2];
		}
	}
	out.valid = true;
}

inline uint8_t QuantLight2(float v)
{
	if (v <= 0.0f) return 0u;
	if (v >= 2.0f) return 255u;
	return static_cast<uint8_t>(v * 127.5f + 0.5f);
}

// Per-draw ambient RGB + sunScale (0..2.0) encoding: allows 1,998 vehicles with different ground-shadow
// ambient/sun brightnesses to merge into ONE Retained batch instead of flushing 600-940 times & breaking ReplayCL!
bool TryPackPerDrawLight(RwLightSnap &batch, const RwLightSnap &cur, uint32_t &outPacked)
{
	for (int i = 0; i < 3; ++i) {
		if (fabsf(batch.dir[i] - cur.dir[i]) > 0.01f) return false;
		if (cur.amb[i] < -0.01f || cur.amb[i] > 2.0f) return false;
	}
	float maxB = (std::max)(batch.sun[0], (std::max)(batch.sun[1], batch.sun[2]));
	const float maxC = (std::max)(cur.sun[0], (std::max)(cur.sun[1], cur.sun[2]));
	float sunScale = 1.0f;
	if (maxC <= 1e-4f) {
		sunScale = 0.0f;
	} else if (maxB <= 1e-4f) {
		memcpy(batch.sun, cur.sun, 12);
		sunScale = 1.0f;
	} else {
		float num = 0.0f, den = 0.0f;
		for (int i = 0; i < 3; ++i) { num += cur.sun[i] * batch.sun[i]; den += batch.sun[i] * batch.sun[i]; }
		sunScale = (den > 1e-6f) ? (num / den) : 1.0f;
		if (sunScale < 0.0f || sunScale > 2.0f) return false;
		for (int i = 0; i < 3; ++i) {
			if (fabsf(cur.sun[i] - batch.sun[i] * sunScale) > 0.02f) return false;
		}
	}
	outPacked = static_cast<uint32_t>(QuantLight2(cur.amb[0])) |
	            (static_cast<uint32_t>(QuantLight2(cur.amb[1])) << 8u) |
	            (static_cast<uint32_t>(QuantLight2(cur.amb[2])) << 16u) |
	            (static_cast<uint32_t>(QuantLight2(sunScale)) << 24u);
	return true;
}

uint32_t HashPersistSlot(const rw::RpAtomic *atomic, uint16_t submeshIdx)
{
	uintptr_t v = reinterpret_cast<uintptr_t>(atomic) ^ (static_cast<uintptr_t>(submeshIdx) * 0x9E3779B9u);
	v ^= v >> 16;
	v *= 0x85EBCA6Bu;
	v ^= v >> 13;
	return static_cast<uint32_t>(v) & (mc::gfx::RetainedGpuRenderer::kPersistSlots - 1u);
}

bool HasMatFxPass(const rw::RpMaterial *mat, uint32_t passMaskBits)
{
	if (!mat) return false;
	if (reinterpret_cast<uintptr_t>(mat) < 0x10000u || mat->pipeline != nullptr) return true;
	if (passMaskBits != 0u) {
		uint32_t passMask = 0; memcpy(&passMask, &mat->surfaceProps.specular, sizeof(passMask));
		if ((passMask & passMaskBits) != 0u) return true;
	}
	return false;
}

mc::gfx::D11Texture9 *ExtractProxyTexture(const rw::RwTexture *rwTex, bool &outHasAlpha, bool &outSwapped,
                                          bool allowFrameCache)
{
	outHasAlpha = false;
	outSwapped  = false;
	if (!rwTex || !rwTex->raster || !g_dev)
		return nullptr;

	static int32_t s_extOff = 0;
	if (s_extOff <= 0) {
		SafeReadBytes(reinterpret_cast<const void *>(gta::kRwD3D9RasterExtOffset), &s_extOff, 4);
		if (s_extOff <= 0) return nullptr;
	}
	if (reinterpret_cast<uintptr_t>(rwTex->raster) < 0x10000u)
		return nullptr;

	const auto *ext = reinterpret_cast<const rw::RwD3D9RasterExt *>(
		reinterpret_cast<const uint8_t *>(rwTex->raster) + s_extOff);
	if (!ext->texture)
		return nullptr;

	outHasAlpha = (ext->alpha != 0);
	auto *d3dTex = static_cast<IDirect3DTexture9 *>(ext->texture);
	IDirect3DDevice9 *rwDev = *reinterpret_cast<IDirect3DDevice9 * const *>(gta::kRwD3D9Device);
	mc::gfx::D11Texture9 *pTex = g_dev->ResolveExternalTexture(d3dTex, rwDev, outSwapped, allowFrameCache);
	if (pTex && outSwapped && allowFrameCache) {
		const D3DFORMAT f = pTex->Format();
		if (f == D3DFMT_A8R8G8B8 || f == D3DFMT_A8B8G8R8 || f == D3DFMT_A4R4G4B4 ||
		    f == D3DFMT_A1R5G5B5 || f == D3DFMT_DXT3 || f == D3DFMT_DXT5) {
			outHasAlpha = true;
		}
	}
	return pTex;
}

bool TryCaptureBuildingAtomic(rw::RpAtomic *atomic, uint32_t geomFlags, bool isDnPipe, bool isBuildingPipe,
                              bool isCarPipe = false, bool isMatFxPipe = false, const CachedGeometry *preCg = nullptr)
{
	if (!g_dev || !g_geomCache || !g_cfg.retainedStatic || SentinelLevel() < DegradeLevel::kL3CoupledRetained) return false;
	if (!atomic || !atomic->geometry || !atomic->object.object.parent ||
	    !g_dev->IsRenderingToMainTarget() || g_dev->HasCustomShadersBound()) return false;
	if (g_pendingCount == 0u) FlushIm3DBatch();
	const rw::RpGeometry *geom = atomic->geometry;
	if (!geom->mesh || geom->mesh->numMeshes == 0 || (geom->flags & 0x03000000u) != 0u) return false;

	// Non-prelit geometry WITH vertex normals uses RetainedGpuRenderer's exact RenderWare sun+ambient path.
	if ((geomFlags & rw::kRpGeomPrelit) == 0 && (geomFlags & rw::kRpGeomNormals) == 0) {
		if (IsDebugSessionActive()) DebugDeepRecordLeafReject(0u);
		if (IsSimDumpActive())
			DebugDumpLine("  LEAF_REJ noPrelitNoNorm pipe=%d bld=%d flags=0x%X meshes=%u",
			              isDnPipe ? 1 : 0, isBuildingPipe ? 1 : 0, geomFlags, geom->mesh->numMeshes);
		return false;
	}

	const CachedGeometry *cg = preCg ? preCg : g_geomCache->GetOrExtract(g_dev, geom, isDnPipe);
	if (!cg || cg->submeshes.size() != geom->mesh->numMeshes) {
		if (IsDebugSessionActive()) DebugDeepRecordLeafReject(1u);
		if (IsSimDumpActive())
			DebugDumpLine("  LEAF_REJ geomCache pipe=%d bld=%d numV=%d meshes=%u",
			              isDnPipe ? 1 : 0, isBuildingPipe ? 1 : 0, geom->numVertices, geom->mesh->numMeshes);
		return false;
	}

	auto *atmFr = static_cast<rw::RwFrame *>(atomic->object.object.parent);
	auto *rootFr = atmFr->root ? atmFr->root : atmFr;
	const bool ltmWasDirty = (((atmFr->object.privateFlags & 0x05u) | (rootFr->object.privateFlags & 0x01u)) != 0u);
	const rw::RwMatrix *ltm = !ltmWasDirty ? &atmFr->ltm : reinterpret_cast<FrameGetLtmFn>(gta::kRwFrameGetLtm)(atmFr);
	if (!ltm) return false;

	const float s2x = ltm->right.x * ltm->right.x + ltm->right.y * ltm->right.y + ltm->right.z * ltm->right.z;
	const float s2y = ltm->up.x    * ltm->up.x    + ltm->up.y    * ltm->up.y    + ltm->up.z    * ltm->up.z;
	const float s2z = ltm->at.x    * ltm->at.x    + ltm->at.y    * ltm->at.y    + ltm->at.z    * ltm->at.z;
	const float maxS2 = (std::max)({ s2x, s2y, s2z, 1e-8f });
	const float maxScale = (fabsf(maxS2 - 1.0f) < 1e-3f) ? 1.0f : sqrtf(maxS2);

	const uint16_t numMeshes = geom->mesh->numMeshes;
	if (numMeshes >= mc::gfx::RetainedGpuRenderer::kMaxDrawsPerBatch) return false;
	if ((*reinterpret_cast<const uint32_t *>(gta::kRwD3D9DirtyRsCount) | *reinterpret_cast<const uint32_t *>(gta::kRwD3D9DirtyTssCount)) != 0u)
		reinterpret_cast<void(__cdecl *)()>(gta::kRwD3D9RenderStateFlush)();
	const auto &rs = g_dev->SnapshotRetainedRenderStates();
	const rw::RpMesh *rwMeshes = rw::FirstMesh(geom->mesh);
	const float *camP = reinterpret_cast<const float *>(gta::kTheCamera + 0x9A4u);
	const float cdx = ltm->pos.x - camP[0], cdy = ltm->pos.y - camP[1], cdz = ltm->pos.z - camP[2];
	const bool isCamSky = (!isBuildingPipe && !isCarPipe && (cdx * cdx + cdy * cdy + cdz * cdz) < 0.04f);
	const bool ignoreStaleTtf = isCarPipe || isBuildingPipe;
	if (isCamSky || !rs.zEnable || rs.stencilEnable || (rs.colorWriteMask & 0xFu) != 0xFu ||
	    (!ignoreStaleTtf && rs.stage0Ttf != D3DTTFF_DISABLE) ||
	    fabsf(rs.depthBias) > 1e-7f || rs.alphaFuncUnsupported ||
	    (rs.zFunc != D3DCMP_LESSEQUAL && rs.zFunc != D3DCMP_LESS && rs.zFunc != 0u) ||
	    (rs.alphaBlend && (rs.srcBlend != D3DBLEND_SRCALPHA || rs.dstBlend != D3DBLEND_INVSRCALPHA ||
	                       (rs.blendOp != D3DBLENDOP_ADD && rs.blendOp != 0u)))) {
		if (mc::IsRenderDebugRecording()) {
			const uint32_t code = (rs.stage1ColorOp & 0xFFu) | ((rs.srcBlend & 0xFu) << 8u) | ((rs.dstBlend & 0xFu) << 12u) |
			                      (rs.alphaFuncUnsupported ? 0x10000u : 0u) | (rs.zEnable ? 0u : 0x20000u);
			RecordDebugReject(atomic, geom, 4u, isDnPipe, isBuildingPipe, isCarPipe, code, rwMeshes[0].material, &rs, ltm);
		}
		if (IsDebugSessionActive()) DebugDeepRecordLeafReject(2u);
		FlushLeafCaptureRigidAndSkinned();
		return false;
	}
	if (g_pendingCount + numMeshes >= mc::gfx::RetainedGpuRenderer::kMaxDrawsPerBatch)
		FlushLeafCaptureBatch();

	const bool atomicWillBeLit = (geomFlags & rw::kRpGeomLight) != 0;
	RwLightSnap curLights{};
	uint32_t packedLight = 0u;
	bool usePackedLight = false;
	if (atomicWillBeLit) {
		SampleRwLightsNoSeh(curLights);
		if (g_pendingHasLit && g_pendingLights.valid) {
			if (!TryPackPerDrawLight(g_pendingLights, curLights, packedLight)) {
				FlushLeafCaptureRigidAndSkinned();
				usePackedLight = TryPackPerDrawLight(curLights, curLights, packedLight);
			} else {
				usePackedLight = true;
			}
		} else {
			usePackedLight = TryPackPerDrawLight(curLights, curLights, packedLight);
		}
	}

	auto &draws = g_dev->RetainedDrawStream();
	if (draws.cap < 4096u) draws.Reserve(4096u);
	if (g_pendingCount == 0u) g_pendingStart = draws.size();
	const uint32_t startCount = draws.size();
	bool atomicHasLit = false;
	float dispPad = 0.0f;
	const float posArr[3] = { ltm->pos.x, ltm->pos.y, ltm->pos.z };
	const bool trackMotion = !isBuildingPipe || ltmWasDirty || atomic->clump != nullptr || g_inClumpRender > 0 ||
	                         PedAttachLock::IsInCObjectRender() || PedAttachLock::IsInPedRender() || PedAttachLock::IsInPedWeaponRender() ||
	                         MotionTracker::Instance().IsFrameTrackedOrNearLocal(atmFr, posArr);
	uint32_t motionId = 0u;
	if (TryResolveForeignVehChildMid(atomic, motionId)) dispPad = motionId ? 4.0f : 0.0f;
	else if (trackMotion) motionId = MotionTracker::Instance().TrackAtomic(atomic, g_dev->CurrentFrameId(), dispPad, false, ltm);
	CarAtomicEnvCtx carEnv{};
	if (isCarPipe)
		BeginCarAtomicEnv(atomic, ltm, carEnv);

	const uint32_t passMaskBits = isBuildingPipe ? 0x1u : 0u;
	const bool modMatCol = (geomFlags & rw::kRpGeomModulateMatCol) != 0;
	const bool hasTexCoords = (geomFlags & (rw::kRpGeomTextured | rw::kRpGeomTextured2)) != 0;
	const bool hasPrelit = (geomFlags & rw::kRpGeomPrelit) != 0;
	const bool useLighting = (geomFlags & rw::kRpGeomLight) != 0;
	const uint8_t cullCode = (rs.cullMode <= D3DCULL_NONE) ? 1u : ((rs.cullMode == D3DCULL_CW) ? 2u : 0u);

	for (uint16_t m = 0; m < numMeshes; ++m) {
		if (m + 1u < numMeshes && rwMeshes[m + 1u].material)
			_mm_prefetch(reinterpret_cast<const char *>(rwMeshes[m + 1u].material), _MM_HINT_T0);
		const rw::RpMaterial *mat = rwMeshes[m].material;
		const bool rejectMat = isCarPipe
			? !IsCarMaterialRetainedSupported(mat, geomFlags)
			: (isMatFxPipe ? !IsMatFxMaterialRetainedSupported(mat, geomFlags) : HasMatFxPass(mat, passMaskBits));
		if (rejectMat) {
			uint32_t pm = 0;
			if (mat && reinterpret_cast<uintptr_t>(mat) >= 0x10000u) memcpy(&pm, &mat->surfaceProps.specular, sizeof(pm));
			if (IsSimDumpActive()) {
				DebugDumpLine("  LEAF_REJ matfx pipe=%d bld=%d car=%d matPipe=%p specMask=0x%X meshes=%u",
				              isDnPipe ? 1 : 0, isBuildingPipe ? 1 : 0, isCarPipe ? 1 : 0,
				              (mat && reinterpret_cast<uintptr_t>(mat) >= 0x10000u) ? static_cast<void *>(mat->pipeline) : nullptr, pm, numMeshes);
			}
			if (IsDebugSessionActive()) DebugDeepRecordLeafReject(5u);
			if (mc::IsRenderDebugRecording())
				RecordDebugReject(atomic, geom, 1u, isDnPipe, isBuildingPipe, isCarPipe, pm, mat, nullptr, nullptr);
			draws.resize(startCount);
			g_dev->RestoreProxyTex0IfDirty();
			return false;
		}
		const auto &cs = cg->submeshes[m];
		if (cs.indexCount == 0) continue;

		rw::RwRGBA mCol = (mat && modMatCol) ? mat->color : rw::RwRGBA{ 255, 255, 255, 255 };
		if (modMatCol && mCol.a == 0) continue;

		bool texHasAlpha = false, swapped = false;
		const rw::RwTexture *rwTex = (hasTexCoords && mat && reinterpret_cast<uintptr_t>(mat->texture) >= 0x10000u) ? mat->texture : nullptr;
		mc::gfx::D11Texture9 *pTex = rwTex ? ExtractProxyTexture(rwTex, texHasAlpha, swapped, !isCarPipe) : nullptr;
		if ((rwTex && (!pTex || !pTex->Srv())) || (swapped && g_dev->HasCustomPixelShaderBound())) {
			if (IsDebugSessionActive()) DebugDeepRecordLeafReject(6u);
			if (IsSimDumpActive())
				DebugDumpLine("  LEAF_REJ tex pipe=%d bld=%d swapped=%d pTex=%p meshes=%u",
				              isDnPipe ? 1 : 0, isBuildingPipe ? 1 : 0, swapped ? 1 : 0, static_cast<void *>(pTex), numMeshes);
			if (mc::IsRenderDebugRecording())
				RecordDebugReject(atomic, geom, 5u, isDnPipe, isBuildingPipe, isCarPipe, swapped ? 1u : 2u, mat, &rs, ltm);
			draws.resize(startCount);
			g_dev->RestoreProxyTex0IfDirty();
			return false;
		}

		auto &item = draws.PushUninitialized();
		item.worldRow0[0] = ltm->right.x; item.worldRow0[1] = ltm->up.x; item.worldRow0[2] = ltm->at.x; item.worldRow0[3] = ltm->pos.x;
		item.worldRow1[0] = ltm->right.y; item.worldRow1[1] = ltm->up.y; item.worldRow1[2] = ltm->at.y; item.worldRow1[3] = ltm->pos.y;
		item.worldRow2[0] = ltm->right.z; item.worldRow2[1] = ltm->up.z; item.worldRow2[2] = ltm->at.z; item.worldRow2[3] = ltm->pos.z;

		const float lx = cs.localSphere[0], ly = cs.localSphere[1], lz = cs.localSphere[2];
		item.boundSphere[0] = lx * ltm->right.x + ly * ltm->up.x + lz * ltm->at.x + ltm->pos.x;
		item.boundSphere[1] = lx * ltm->right.y + ly * ltm->up.y + lz * ltm->at.y + ltm->pos.y;
		item.boundSphere[2] = lx * ltm->right.z + ly * ltm->up.z + lz * ltm->at.z + ltm->pos.z;
		item.boundSphere[3] = cs.localSphere[3] * maxScale + dispPad;
		item.motionId       = motionId;

		item.indexStart   = cs.indexStart;
		item.indexCount   = cs.indexCount;
		item.baseVertex   = cg->baseVertex;
		item.envSrv       = nullptr;
		item.envScaleUv   = 0u;
		item.envOffUv     = 0u;
		item.envSpecPack  = 0u;
		item.surfPropPack = 0u;
		item.packedLight  = usePackedLight ? packedLight : 0u;

		uint32_t flags = 0;
		const bool isLit = useLighting;
		if (isCarPipe && mat && !FillCarMaterialRetained(g_dev, carEnv, mat, geomFlags, isLit, mCol, flags, item)) {
			if (IsDebugSessionActive()) DebugDeepRecordLeafReject(7u); draws.resize(startCount); g_dev->RestoreProxyTex0IfDirty(); return false;
		}
		if (isMatFxPipe && mat && !FillMatFxMaterialRetained(g_dev, mat, isLit, flags, item)) {
			if (IsDebugSessionActive()) DebugDeepRecordLeafReject(7u); draws.resize(startCount); g_dev->RestoreProxyTex0IfDirty(); return false;
		}
		if (!isCarPipe && !isMatFxPipe && isLit && mat) {
			const float dProp = (geomFlags & rw::kRpGeomNormals) ? mat->surfaceProps.diffuse : 0.0f;
			item.surfPropPack = PackSurfPropsHalf2(dProp, mat->surfaceProps.ambient);
			flags |= 512u;
		}
		item.matColor = static_cast<uint32_t>(mCol.r) | (static_cast<uint32_t>(mCol.g) << 8u) |
		                (static_cast<uint32_t>(mCol.b) << 16u) | (static_cast<uint32_t>(mCol.a) << 24u);
		if (!useLighting && !hasPrelit) { draws.resize(startCount); g_dev->RestoreProxyTex0IfDirty(); return false; }

		const bool isTranslucent = texHasAlpha || (!isLit && cs.hasVertexAlpha) || (mCol.a < 255u);
		const bool rwAlphaTest   = isTranslucent && rs.alphaFuncActive;

		if (pTex) flags |= 1u;
		if (hasPrelit) {
			flags |= 32u;
			if (isDnPipe && cg->hasDayNight) flags |= 2u;
		}
		if (isLit) { flags |= 4u; if (usePackedLight) flags |= 262144u; }
		if (rwAlphaTest) flags |= 8u;
		if (rs.fogEnable) flags |= 16u;
		item.flags       = flags;
		item.alphaRef    = rs.alphaRefF;
		item.sortOrder   = g_sortSeq++;
		item.persistSlot = HashPersistSlot(atomic, m);
		item.cullMode    = cullCode;
		item.pad         = 0u;

		if (pTex) {
			g_dev->RetainTextureInCmd(pTex);
			item.srcTex = pTex->m_noArrayPool ? nullptr : pTex->D3DTex(); item.srcSrv = pTex->Srv();
			item.texKey = pTex->UniqueId(); item.texRev = pTex->ContentRevision();
			item.texValidMips = static_cast<uint8_t>(pTex->ValidMipCount());
		} else {
			item.srcTex = nullptr; item.srcSrv = nullptr; item.texKey = 0u; item.texRev = 0u; item.texValidMips = 0u;
		}

		if (!rs.zWrite || (!isCarPipe && mCol.a < 255u && rs.alphaRef == 0u)) {
			item.pass  = mc::gfx::RetainedPass::Transparent; item.flags |= 64u;
		} else if (isTranslucent) {
			item.pass  = mc::gfx::RetainedPass::AlphaCutout; item.flags |= 64u;
		} else {
			item.pass  = mc::gfx::RetainedPass::SolidOpaque; item.flags &= ~8u;
		}

		if ((item.flags & 4u) != 0u) atomicHasLit = true;
		if (mc::IsRenderDebugRecording()) {
			const uint64_t fid = g_dev->CurrentFrameId();
			if (fid != g_dbgLastSimFrame) { g_dbgLastSimFrame = fid; g_dbgBatchIdx = 0u; }
			mc::RndDbgCapturedItem dc{};
			dc.simFrameId = fid; dc.batchIdx = g_dbgBatchIdx; dc.sortOrder = item.sortOrder;
			dc.flags = item.flags; dc.matColor = item.matColor; dc.baseVertex = item.baseVertex;
			dc.indexStart = item.indexStart; dc.indexCount = item.indexCount; dc.motionId = item.motionId;
			dc.persistSlot = item.persistSlot; dc.atomicLow = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(atomic));
			dc.texKey = item.texKey; dc.texRev = item.texRev; dc.alphaRef = item.alphaRef;
			memcpy(dc.sphere, item.boundSphere, 16);
			dc.worldPos[0] = ltm->pos.x; dc.worldPos[1] = ltm->pos.y; dc.worldPos[2] = ltm->pos.z;
			dc.pass = static_cast<uint8_t>(item.pass);
			dc.pipe = isCarPipe ? 3u : (isDnPipe ? 2u : (isBuildingPipe ? 1u : 0u));
			dc.cullMode = item.cullMode; dc.texMips = item.texValidMips;
			dc.rsBits = (rs.zWrite ? 1u : 0u) | (rs.alphaBlend ? 2u : 0u) | (texHasAlpha ? 4u : 0u) |
			            (cs.hasVertexAlpha ? 8u : 0u) | (cg->hasDayNight ? 16u : 0u) | (cg->hasNormals ? 32u : 0u);
			CopyRwTexNameSafe(mat, dc.texName);
			mc::RenderDebugRecordCaptured(dc);
		}
	}
	g_pendingCount = static_cast<uint32_t>(draws.size()) - g_pendingStart;
	if (atomicHasLit && curLights.valid && !g_pendingHasLit) {
		g_pendingHasLit = true;
		g_pendingLights = curLights;
	}
	const_cast<rw::RpGeometry *>(geom)->lockedSinceLastInst = 0;
	if (isCarPipe && IsSubTickInterpActive()) {
		const float vehPos[3] = { ltm->pos.x, ltm->pos.y, ltm->pos.z };
		World2DAnchorCollector::Instance().RecordVehicleAnchor(vehPos, 1.0f, motionId);
	}
	return true;
}

void FlushLeafCaptureIfTransparent()
{
	// Opaque main-RT 3D draws (AB=0, ZEnable=1, ZWrite=1) commute with both SolidOpaque/AlphaCutout
	// via hardware Z-buffer and strictly benefit from deferring Transparent (ZWrite=0) draws until after
	// opaque geometry writes depth/color. Only flush Im3D (e.g. ZEnable=0 sky dome) before opaque passthrough.
	FlushIm3DBatch();
}

void FlushLeafCaptureIfLit()
{
	// Rigid draws carry per-draw ambient/sun via TryPackPerDrawLight (zero flush on D3DRS_AMBIENT);
	// only flush pending skinned peds when D3DRS_AMBIENT changes.
	if (g_skinBatch && g_skinBatch->HasPending())
		FlushLeafCaptureRigidAndSkinned();
}

bool TryCaptureSeh(rw::RpAtomic *atomic, uint32_t flags, bool isDn, bool isBuildingPipe, bool isCarPipe = false, bool isMatFxPipe = false)
{
	if (!g_dev || !g_geomCache || !g_cfg.retainedStatic || !atomic || SentinelLevel() < DegradeLevel::kL3CoupledRetained ||
	    !g_dev->IsRenderingToMainTarget() || g_dev->HasCustomShadersBound()) return false;
	// Zero-SEH fast path for already-validated cached geometry (skips fs:[0] EH3 frame on 99.9% of rigid draws).
	if (g_sehFaults == 0 && reinterpret_cast<uintptr_t>(atomic) >= 0x10000u &&
	    reinterpret_cast<uintptr_t>(atomic->geometry) >= 0x10000u &&
	    reinterpret_cast<uintptr_t>(atomic->object.object.parent) >= 0x10000u) {
		if (const CachedGeometry *cg = g_geomCache->PeekCached(atomic->geometry, g_dev->CurrentFrameId(), isDn))
			return TryCaptureBuildingAtomic(atomic, flags, isDn, isBuildingPipe, isCarPipe, isMatFxPipe, cg);
	}
	__try {
		return TryCaptureBuildingAtomic(atomic, flags, isDn, isBuildingPipe, isCarPipe, isMatFxPipe);
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		if (++g_sehFaults >= 3)
			SentinelStepDown("LeafCapture SEH fault threshold -> L2 passthrough");
		return false;
	}
}

bool ComputeAtomicWorldSphereSeh(rw::RpAtomic *atomic, float dispPad, float outSphere[4])
{
	if (!atomic) return false;
	__try {
		if (!atomic->geometry || !atomic->geometry->morphTarget || !atomic->object.object.parent)
			return false;
		const rw::RwSphere &ls = atomic->geometry->morphTarget[0].boundingSphere;
		if (!(ls.radius > 0.01f && ls.radius < 10000.0f))
			return false;
		if (!isfinite(ls.center.x) || !isfinite(ls.center.y) || !isfinite(ls.center.z))
			return false;
		float localR = ls.radius;
		if (atomic->boundingSphere.radius > localR && atomic->boundingSphere.radius < 10000.0f &&
		    isfinite(atomic->boundingSphere.radius)) {
			localR = atomic->boundingSphere.radius;
		}
		auto fnGetLtm = reinterpret_cast<FrameGetLtmFn>(gta::kRwFrameGetLtm);
		const rw::RwMatrix *ltm = fnGetLtm(static_cast<rw::RwFrame *>(atomic->object.object.parent));
		if (!ltm)
			return false;
		const float s2x = ltm->right.x * ltm->right.x + ltm->right.y * ltm->right.y + ltm->right.z * ltm->right.z;
		const float s2y = ltm->up.x    * ltm->up.x    + ltm->up.y    * ltm->up.y    + ltm->up.z    * ltm->up.z;
		const float s2z = ltm->at.x    * ltm->at.x    + ltm->at.y    * ltm->at.y    + ltm->at.z    * ltm->at.z;
		const float maxS2 = (std::max)({ s2x, s2y, s2z, 1e-8f });
		const float maxScale = (fabsf(maxS2 - 1.0f) < 1e-3f) ? 1.0f : sqrtf(maxS2);
		if (!isfinite(maxScale) || maxScale > 1000.0f)
			return false;
		outSphere[0] = ls.center.x * ltm->right.x + ls.center.y * ltm->up.x + ls.center.z * ltm->at.x + ltm->pos.x;
		outSphere[1] = ls.center.x * ltm->right.y + ls.center.y * ltm->up.y + ls.center.z * ltm->at.y + ltm->pos.y;
		outSphere[2] = ls.center.x * ltm->right.z + ls.center.y * ltm->up.z + ls.center.z * ltm->at.z + ltm->pos.z;
		outSphere[3] = localR * maxScale + dispPad + 1.0f;
		return isfinite(outSphere[0]) && isfinite(outSphere[1]) && isfinite(outSphere[2]) && isfinite(outSphere[3]);
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return false;
	}
}

bool IsNoDepthSkyboxState()
{
	if (!g_dev) return false;
	if ((*reinterpret_cast<const uint32_t *>(gta::kRwD3D9DirtyRsCount) |
	     *reinterpret_cast<const uint32_t *>(gta::kRwD3D9DirtyTssCount)) != 0u) {
		reinterpret_cast<void(__cdecl *)()>(gta::kRwD3D9RenderStateFlush)();
	}
	const auto &rs = g_dev->SnapshotRetainedRenderStates();
	return !rs.zEnable && !rs.zWrite;
}

bool IsCamCenteredRwObjSeh(const void *rwObjPtr)
{
	if (!g_dev || !rwObjPtr) return false;
	float eye[3]{};
	if (!g_dev->GetLast3DEyePos(eye)) return false;
	__try {
		const auto *obj = static_cast<const rw::RwObject *>(rwObjPtr);
		if (reinterpret_cast<uintptr_t>(obj) < 0x10000u) return false;
		const auto *fr = static_cast<const rw::RwFrame *>(obj->parent);
		if (!fr || reinterpret_cast<uintptr_t>(fr) < 0x10000u) return false;
		const float dx = fr->ltm.pos.x - eye[0], dy = fr->ltm.pos.y - eye[1], dz = fr->ltm.pos.z - eye[2];
		return (dx * dx + dy * dy + dz * dz) < 0.04f;
	} __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

struct ScopedPassthroughMotion {
	uint32_t mid = 0u, prev = 0u;
	float    pad = 0.0f;
	bool     pushed = false;
	void Push(uint32_t m) {
		mid = m;
		if (m && g_dev) { prev = g_dev->PushPassthroughMotionId(m); pushed = true; }
	}
	void TrackAtomicIf(const rw::RpAtomic *a, bool skipSky) {
		if (!a || !g_dev || !g_dev->IsRenderingToMainTarget() || !IsSubTickInterpActive()) return;
		uint32_t fMid = 0u; if (TryResolveForeignVehChildMid(a, fMid)) { if (fMid) Push(fMid); return; }
		if (skipSky && (IsNoDepthSkyboxState() || IsCamCenteredRwObjSeh(a))) return;
		Push(MotionTracker::Instance().TrackAtomic(a, g_dev->CurrentFrameId(), pad, false));
	}
	~ScopedPassthroughMotion() { if (pushed && g_dev) g_dev->PopPassthroughMotionId(prev); }
};

bool ShouldTrackBuildingPassthroughSeh(const rw::RpAtomic *a)
{
	if (!a) return false;
	if (g_inClumpRender > 0 || PedAttachLock::IsInCObjectRender() || PedAttachLock::IsInPedRender() || PedAttachLock::IsInPedWeaponRender()) return true;
	__try {
		if (a->clump != nullptr) return true;
		auto *fr = static_cast<rw::RwFrame *>(a->object.object.parent);
		if (!fr || reinterpret_cast<uintptr_t>(fr) < 0x10000u) return false;
		auto *rfr = (fr->root && reinterpret_cast<uintptr_t>(fr->root) >= 0x10000u) ? fr->root : fr;
		if (((fr->object.privateFlags & 0x05u) | (rfr->object.privateFlags & 0x01u)) != 0u) return true;
		const float pos[3] = { fr->ltm.pos.x, fr->ltm.pos.y, fr->ltm.pos.z };
		return MotionTracker::Instance().IsFrameTrackedOrNearLocal(fr, pos);
	} __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

void __cdecl hkBuildingDnRenderCB(void *repEntry, void *object, uint8_t type, uint32_t flags)
{
	auto *atomic = static_cast<rw::RpAtomic *>(object);
	if (!g_inAllInOneFallback && type == 1u && TryCaptureSeh(atomic, flags, ResolveBuildingAtomicIsDnSeh(atomic), true)) { g_leafCapturedInNode = true; return; }
	FlushLeafCaptureIfTransparent();
	ScopedPassthroughMotion pm;
	if (type == 1u && ShouldTrackBuildingPassthroughSeh(atomic)) pm.TrackAtomicIf(atomic, false);
	g_origBuildingDnCb(repEntry, object, type, flags);
}

void __cdecl hkBuildingRenderCB(void *repEntry, void *object, uint8_t type, uint32_t flags)
{
	auto *atomic = static_cast<rw::RpAtomic *>(object);
	if (!g_inAllInOneFallback && type == 1u && TryCaptureSeh(atomic, flags, false, true)) { g_leafCapturedInNode = true; return; }
	FlushLeafCaptureIfTransparent();
	ScopedPassthroughMotion pm;
	if (type == 1u && ShouldTrackBuildingPassthroughSeh(atomic)) pm.TrackAtomicIf(atomic, false);
	g_origBuildingCb(repEntry, object, type, flags);
}

void __cdecl hkDefaultRenderCB(void *repEntry, void *object, uint8_t type, uint32_t flags)
{
	// Capture standard rigid atomics (SA-MP CreateObject ЦР stalls, ped weapons & accessories with full 4x3 scale).
	auto *atomic = static_cast<rw::RpAtomic *>(object);
	const bool isDefaultRigid = !g_inAllInOneFallback && (type == 1u) && atomic &&
		(!atomic->pipeline || atomic->pipeline->pluginId == 0u);
	if (isDefaultRigid && TryCaptureSeh(atomic, flags, false, false)) { g_leafCapturedInNode = true; return; }
	FlushLeafCaptureIfTransparent();
	ScopedPassthroughMotion pm;
	if (type == 1u) pm.TrackAtomicIf(atomic, true);
	g_origDefaultCb(repEntry, object, type, flags);
}

void __cdecl hkCarEnvMapRenderCB(void *repEntry, void *object, uint8_t type, uint32_t flags)
{
	// Vehicles (_ok/_dam/_vlo, paint/remap/lights/plates/dirt + crash deformation via lockedSinceLastInst).
	auto *atomic = static_cast<rw::RpAtomic *>(object);
	const bool extCar = ShouldRouteCurCarToPassthrough(g_dev ? g_dev->CurrentFrameId() : 0ull, reinterpret_cast<uintptr_t>(&hkCarEnvMapRenderCB), atomic);
	if (!extCar && !g_inAllInOneFallback && g_cfg.retainedDynamic && type == 1u && TryCaptureSeh(atomic, flags, false, false, true)) { g_leafCapturedInNode = true; return; }
	FlushLeafCaptureIfTransparent();
	ScopedPassthroughMotion pm;
	if (type == 1u) pm.TrackAtomicIf(atomic, false);
	float sph[4];
	if (type == 1u && g_dev && IsSubTickInterpActive() && g_dev->IsRenderingToMainTarget() &&
	    ComputeAtomicWorldSphereSeh(atomic, pm.pad, sph)) {
		World2DAnchorCollector::Instance().RecordVehicleAnchor(sph, 1.0f, pm.mid);
	}
	g_origCarEnvMapCb(repEntry, object, type, flags);
}

void __cdecl hkMatFxRenderCB(void *repEntry, void *object, uint8_t type, uint32_t flags)
{
	// RpMatFX D3D9 pipeline: capture rpMATFXEFFECTNULL atomics into RetainedBatch; active MatFX effects passthrough cleanly.
	auto *atomic = static_cast<rw::RpAtomic *>(object);
	if (!g_inAllInOneFallback && g_cfg.retainedDynamic && type == 1u && TryCaptureSeh(atomic, flags, false, false, false, true)) { g_leafCapturedInNode = true; return; }
	FlushLeafCaptureIfTransparent();
	ScopedPassthroughMotion pm;
	if (type == 1u) pm.TrackAtomicIf(atomic, true);
	g_origMatFxCb(repEntry, object, type, flags);
}

void __fastcall hkCVehicleRender(void *veh, void *edx)
{
	ScopedVehicleRenderGuard vehGuard; ScopedExternalCarPipeProbe carProbe(g_dev, veh, reinterpret_cast<uintptr_t>(&hkCarEnvMapRenderCB));
	ScopedPassthroughMotion pm; uint32_t vMid = 0u;
	if (veh && g_dev && g_dev->IsRenderingToMainTarget() && IsSubTickInterpActive()) {
		vMid = MotionTracker::Instance().TrackEntity(veh, g_dev->CurrentFrameId());
		pm.Push(vMid); RecordRenderedVehicleMotion(veh, vMid);
	}
	ScopedActiveVehMotion activeVeh(veh, vMid);
	g_origVehicleRender(veh, edx);
}

void *__cdecl hkRpClumpRender(void *clump)
{
	ScopedPassthroughMotion pm;
	if (clump && g_dev && g_dev->IsRenderingToMainTarget() && IsSubTickInterpActive()) {
		uint32_t fMid = 0u; if (TryResolveForeignVehChildMid(clump, fMid)) { if (fMid) pm.Push(fMid); }
		else if (!IsNoDepthSkyboxState() && !IsCamCenteredRwObjSeh(clump)) pm.Push(MotionTracker::Instance().TrackClump(clump, g_dev->CurrentFrameId()));
	}
	++g_inClumpRender; void *ret = g_origClumpRender(clump); --g_inClumpRender; return ret;
}

bool TryCaptureSkinnedSeh(rw::RpAtomic *atomic)
{
	if (!g_dev || !g_skinBatch || !g_cfg.retainedDynamic || !atomic ||
	    SentinelLevel() < DegradeLevel::kL3CoupledRetained || !g_dev->IsRenderingToMainTarget())
		return false;
	__try {
		if (!atomic->geometry) return false;
		static int32_t s_atmOff = 0, s_geomOff = 0;
		if (s_atmOff <= 0 || s_geomOff <= 0) {
			SafeReadBytes(reinterpret_cast<const void *>(gta::kSkinGlobalsAtomicOff), &s_atmOff, 4);
			SafeReadBytes(reinterpret_cast<const void *>(gta::kSkinGlobalsGeomOff), &s_geomOff, 4);
			if (s_atmOff <= 0 || s_geomOff <= 0) return false;
		}
		const auto *hier = *reinterpret_cast<const rw::RpHAnimHierarchy *const *>(reinterpret_cast<const uint8_t *>(atomic) + s_atmOff);
		const auto *skin = *reinterpret_cast<const rw::RpSkin *const *>(reinterpret_cast<const uint8_t *>(atomic->geometry) + s_geomOff);
		if (!skin || !hier) return false;
		if (!g_skinBatch->HasPending()) FlushIm3DBatch();
		return g_skinBatch->CaptureSkinnedAtomic(g_dev, atomic, skin, hier);
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		if (++g_sehFaults >= 3) SentinelStepDown("SkinnedCapture SEH fault threshold -> L2 passthrough");
		return false;
	}
}

int32_t __cdecl hkD3D9AtomicAllInOneNode(void *self, const rw::RxPipelineNodeParam *params)
{
	// Early-intercept rigid Retained atomics ONLY when all pipeline callbacks are vanilla & no custom shaders are bound.
	if (self && params && params->dataParam && g_dev && g_cfg.retainedStatic &&
	    SentinelLevel() >= DegradeLevel::kL3CoupledRetained && g_dev->IsRenderingToMainTarget()) {
		const auto *privData = *reinterpret_cast<const uint8_t *const *>(reinterpret_cast<const uint8_t *>(self) + 0x14);
		if (privData) {
			auto *atomic = static_cast<rw::RpAtomic *>(params->dataParam);
			auto isGtaCb = [](uintptr_t p) -> bool { return p == 0u || (p >= 0x00401000u && p < 0x00857000u); };
			const uintptr_t icb  = *reinterpret_cast<const uintptr_t *>(privData + 0x00);
			const uintptr_t ricb = *reinterpret_cast<const uintptr_t *>(privData + 0x04);
			const uintptr_t lcb  = *reinterpret_cast<const uintptr_t *>(privData + 0x08);
			const uintptr_t rcb  = *reinterpret_cast<const uintptr_t *>(privData + 0x0C);
			const bool isCarPid = atomic && atomic->pipeline && atomic->pipeline->pluginId == rw::kCustomCarEnvMapPipeId;
			bool matched = false, isDn = false, isBld = false, isCar = false, isMfx = false;
			// Once repEntry is instanced, RxD3D9AllInOneNode never invokes icb again - so an external icb
			// (e.g. Arizona core.asi+0x72DB0) with vanilla ricb/lcb/rcb is 100% safe for RetainedGpu after 1st draw.
			const bool icbSafe = isGtaCb(icb) || (atomic && (atomic->repEntry != nullptr || (atomic->geometry && atomic->geometry->repEntry != nullptr)));
			if (!g_dev->HasCustomShadersBound() && icbSafe && isGtaCb(ricb) && isGtaCb(lcb)) {
				if (rcb == gta::kBuildingDnRenderCB && g_origBuildingDnCb) { matched = true; isDn = ResolveBuildingAtomicIsDnSeh(atomic); isBld = true; }
				else if (rcb == gta::kBuildingRenderCB && g_origBuildingCb) { matched = true; isBld = true; }
				else if (rcb == gta::kCarEnvMapRenderCB && g_cfg.retainedDynamic && g_origCarEnvMapCb &&
				         !ShouldRouteCurCarToPassthrough(g_dev->CurrentFrameId(), reinterpret_cast<uintptr_t>(&hkCarEnvMapRenderCB), atomic)) { matched = true; isCar = true; }
				else if (rcb == gta::kMatFxRenderCB && g_cfg.retainedDynamic && g_origMatFxCb) { matched = true; isMfx = true; }
				else if (rcb == gta::kDefaultRenderCB && g_origDefaultCb) { matched = true; }
			}
			const bool prevFb = g_inAllInOneFallback; ScopedPassthroughMotion pm;
			if (matched) {
				const rw::RpGeometry *geom = atomic ? atomic->geometry : nullptr;
				if (geom && geom->numVertices > 0 && (geom->flags & 0x03000000u) == 0u &&
				    (geom->flags & (rw::kRpGeomPrelit | rw::kRpGeomNormals)) != 0u &&
				    geom->mesh && geom->mesh->numMeshes > 0 && (isBld || isCar || isMfx || !atomic->pipeline || atomic->pipeline->pluginId == 0u)) {
					if (TryCaptureSeh(atomic, geom->flags, isDn, isBld, isCar, isMfx)) return 1;
					pm.TrackAtomicIf(atomic, !isCarPid);
					g_inAllInOneFallback = true;
					const int32_t r = g_origAllInOneNode(self, params);
					g_inAllInOneFallback = prevFb; return r;
				}
				if (IsDebugSessionActive()) DebugDeepRecordLeafReject(4u);
				pm.TrackAtomicIf(atomic, !isCarPid);
			} else {
				LogExtAllInOneCallbacksOnce(icb, ricb, lcb, rcb);
				// Leaf-Delegation Capture: let external rcb (e.g. arizona.asi) run icb/lcb & its own per-draw shader check;
				// if it delegates to vanilla FFP (0x5D6480/0x5D77D0/0x756DF0), our leaf hook captures it cleanly with 0 flicker.
				const bool allowDeleg = isGtaCb(lcb) && !HasGlobalGraphicOverhaulMod(g_dev->CurrentFrameId());
				if (!allowDeleg) FlushLeafCaptureIfTransparent();
				if (!allowDeleg || isCarPid || ShouldTrackBuildingPassthroughSeh(atomic)) pm.TrackAtomicIf(atomic, !isCarPid);
				const bool prevCap = g_leafCapturedInNode; g_leafCapturedInNode = false;
				g_inAllInOneFallback = !allowDeleg;
				const int32_t r = g_origAllInOneNode(self, params);
				const bool didCap = g_leafCapturedInNode; g_leafCapturedInNode = prevCap;
				g_inAllInOneFallback = prevFb;
				if (!didCap && IsDebugSessionActive()) DebugDeepRecordLeafReject(3u);
				return r;
			}
			g_inAllInOneFallback = true;
			const int32_t r = g_origAllInOneNode(self, params);
			g_inAllInOneFallback = prevFb; return r;
		}
	}
	return g_origAllInOneNode(self, params);
}

int32_t __cdecl hkSkinD3D9AtomicAllInOneNode(void *self, const rw::RxPipelineNodeParam *params)
{
	auto *atomic = (params && params->dataParam) ? static_cast<rw::RpAtomic *>(params->dataParam) : nullptr;
	if (atomic && TryCaptureSkinnedSeh(atomic)) return 1;
	FlushLeafCaptureBatch(); ScopedPassthroughMotion pm;
	if (atomic) pm.TrackAtomicIf(atomic, false);
	return g_origSkinNode(self, params);
}

int32_t __cdecl hkRpGeometryDestroy(rw::RpGeometry *geom)
{
	if (geom && geom->refCount <= 1) {
		FlushLeafCaptureRigidAndSkinned();
		if (g_geomCache) g_geomCache->Evict(geom);
		if (g_skinBatch) g_skinBatch->EvictGeometry(geom);
	}
	return g_origGeomDestroy(geom);
}

void ReadLiveRwEnvLights(mc::gfx::RetainedFrameEnv &env)
{
	__try {
		const rw::RpLight *pAmb = *reinterpret_cast<const rw::RpLight *const *>(gta::kLightAmbient);
		if (pAmb && reinterpret_cast<uintptr_t>(pAmb) >= 0x10000u && (pAmb->object.object.flags & rw::kRpLightAtomicsFlag)) {
			env.ambientColor[0] = pAmb->color.r; env.ambientColor[1] = pAmb->color.g; env.ambientColor[2] = pAmb->color.b;
		}
		const rw::RpLight *pDir = *reinterpret_cast<const rw::RpLight *const *>(gta::kLightDirect);
		if (pDir && reinterpret_cast<uintptr_t>(pDir) >= 0x10000u) {
			if (pDir->object.object.flags & rw::kRpLightAtomicsFlag) {
				env.sunColor[0] = pDir->color.r; env.sunColor[1] = pDir->color.g; env.sunColor[2] = pDir->color.b;
			}
			if (pDir->object.object.parent) {
				if (const rw::RwMatrix *lLtm = reinterpret_cast<FrameGetLtmFn>(gta::kRwFrameGetLtm)(static_cast<rw::RwFrame *>(pDir->object.object.parent))) {
					env.sunDir[0] = lLtm->at.x; env.sunDir[1] = lLtm->at.y; env.sunDir[2] = lLtm->at.z;
				}
			}
		}
		const float dn = *reinterpret_cast<const float *>(gta::kDnBalanceParam);
		env.dnBalance = (std::max)(0.0f, (std::min)(1.0f, dn));
		mc::sim::RefreshBuildingDnExternalMod();
	} __except (EXCEPTION_EXECUTE_HANDLER) {
	}
}

} // namespace

bool IsBuildingDnRetainedActive() { return g_installed && g_origBuildingDnCb != nullptr; }

void FlushLeafCaptureRigidAndSkinned()
{
	if (!g_dev) return;
	bool flushedAny = false;
	MotionTracker::Instance().FlushToDevice(g_dev);

	const bool hasSkin = (g_skinBatch && g_skinBatch->HasPending());
	mc::gfx::RetainedFrameEnv env{};
	bool hasDeferredAlpha = false;
	if (g_pendingCount > 0u) {
		auto &draws = g_dev->RetainedDrawStream();
		const uint32_t startIdx = g_pendingStart;
		const uint32_t cnt      = (startIdx < draws.size())
			? (std::min)(g_pendingCount, static_cast<uint32_t>(draws.size()) - startIdx) : 0u;
		g_pendingStart = 0u; g_pendingCount = 0u;
		if (cnt > 0u) {
			g_dev->FillRetainedFrameEnv(env);
			ReadLiveRwEnvLights(env);
			if (g_pendingHasLit && g_pendingLights.valid) {
				memcpy(env.ambientColor, g_pendingLights.amb, 12);
				memcpy(env.sunColor,     g_pendingLights.sun, 12);
				memcpy(env.sunDir,       g_pendingLights.dir, 12);
			}
			if (mc::IsRenderDebugRecording()) {
				const uint64_t fid = g_dev->CurrentFrameId();
				if (fid != g_dbgLastSimFrame) { g_dbgLastSimFrame = fid; g_dbgBatchIdx = 0u; }
				mc::RenderDebugNotifyBatchFlush(fid, g_dbgBatchIdx, cnt, env.dnBalance, env.fogStart, env.fogEnd);
				++g_dbgBatchIdx;
			}
			if (hasSkin) {
				g_pendingAlphaDraws.clear();
				uint32_t solidCnt = 0u;
				auto *arr = draws.data() + startIdx;
				for (uint32_t i = 0; i < cnt; ++i) {
					if (arr[i].pass == mc::gfx::RetainedPass::SolidOpaque) { if (solidCnt != i) arr[solidCnt] = arr[i]; ++solidCnt; }
					else g_pendingAlphaDraws.PushUninitialized() = arr[i];
				}
				draws.resize(startIdx + solidCnt);
				if (solidCnt > 0u) g_dev->SubmitRetainedBatchRange(env, startIdx, solidCnt);
				hasDeferredAlpha = !g_pendingAlphaDraws.empty();
			} else {
				g_dev->SubmitRetainedBatchRange(env, startIdx, cnt);
			}
			flushedAny = true;
		}
		g_pendingHasLit = false; g_pendingLights.valid = false;
	}
	if (hasSkin) { g_skinBatch->Flush(g_dev); flushedAny = true; }
	if (hasDeferredAlpha) {
		g_dev->SubmitRetainedBatch(env, g_pendingAlphaDraws.data(), static_cast<uint32_t>(g_pendingAlphaDraws.size()));
		g_pendingAlphaDraws.clear(); flushedAny = true;
	}
	if (flushedAny) {
		// Invalidate RenderWare's cached vertex declaration / FVF so when 100% of 3D geometry is captured
		// by Retained (e.g. interiors), RW cannot elide SetVertexDeclaration(Im2DVertexDecl) for the HUD
		// after an external D3D9 caller (SA-MP/Sprite) left FVF=0x44 (no TEX1) on the device.
		*reinterpret_cast<uint32_t *>(gta::kRwD3D9LastFvf)        = 0xFFFFFFFFu;
		*reinterpret_cast<uint32_t *>(gta::kRwD3D9LastVertexDecl) = 0xFFFFFFFFu;
	}
	g_dev->RestoreProxyTex0IfDirty();
}

void FlushLeafCaptureBatch() { FlushLeafCaptureRigidAndSkinned(); FlushIm3DBatch(); }

void OnRetainedDeviceReset()
{
	g_pendingStart = 0u; g_pendingCount = 0u; g_sortSeq = 0; g_pendingAlphaDraws.clear();
	g_pendingHasLit = false; g_pendingLights.valid = false;
	if (g_geomCache) g_geomCache->Clear();
	if (g_skinBatch) g_skinBatch->ClearCache();
	MotionTracker::Instance().ResetAll(); PedAttachLock::Instance().ResetAll();
	World2DAnchorCollector::Instance().ResetFrame(); ResetIm3DCapture();
}

bool InstallLeafCapture(mc::gfx::ProxyD3D11Device9 *dev)
{
	if (g_installed || !dev || !dev->IsRetainedReady() || !g_cfg.retainedStatic ||
	    SentinelLevel() < DegradeLevel::kL3CoupledRetained || !IsGta10US()) {
		return false;
	}

	g_dev = dev;
	if (!g_geomCache) g_geomCache = new GeometryCache();
	g_skinBatch = &PedSkinBatcher::Instance();
	g_pendingAlphaDraws.Reserve(512);

	// Verified 1.0 US prologues from gta_sa.exe.
	static constexpr uint8_t kExpectBuildingCb[6] = { 0x51, 0x0F, 0xB6, 0x44, 0x24, 0x10 };
	static constexpr uint8_t kExpectCarCb[9]      = { 0x83, 0xEC, 0x3C, 0xD9, 0x05, 0xD0, 0x12, 0x8D, 0x00 };
	static constexpr uint8_t kExpectMatFxCb[8]    = { 0x8B, 0x44, 0x24, 0x0C, 0x8B, 0x4C, 0x24, 0x08 };
	static constexpr uint8_t kExpectDefaultCb[5]  = { 0xA1, 0x4C, 0x24, 0x8E, 0x00 };
	static constexpr uint8_t kExpectAllInOne[7]   = { 0x8B, 0x44, 0x24, 0x08, 0x83, 0xEC, 0x0C };
	static constexpr uint8_t kExpectSkinNode[7]   = { 0x83, 0xEC, 0x20, 0x8B, 0x54, 0x24, 0x28 };
	static constexpr uint8_t kExpectGeomDest[5]   = { 0x56, 0x8B, 0x74, 0x24, 0x08 };
	static constexpr uint8_t kExpectClumpRnd[7]   = { 0x8B, 0x44, 0x24, 0x04, 0x53, 0x55, 0x56 };
	static constexpr uint8_t kExpectVehRnd[9]     = { 0x56, 0x8B, 0xF1, 0xD9, 0x86, 0xB0, 0x04, 0x00, 0x00 };

	const bool okDest     = PatchTrampoline(gta::kRpGeometryDestroy, 5, kExpectGeomDest, reinterpret_cast<void *>(&hkRpGeometryDestroy), reinterpret_cast<void **>(&g_origGeomDestroy));
	const bool okDn       = PatchTrampoline(gta::kBuildingDnRenderCB, 6, kExpectBuildingCb, reinterpret_cast<void *>(&hkBuildingDnRenderCB), reinterpret_cast<void **>(&g_origBuildingDnCb));
	const bool okBld      = PatchTrampoline(gta::kBuildingRenderCB, 6, kExpectBuildingCb, reinterpret_cast<void *>(&hkBuildingRenderCB), reinterpret_cast<void **>(&g_origBuildingCb));
	const bool okCar      = g_cfg.retainedDynamic && PatchTrampoline(gta::kCarEnvMapRenderCB, 9, kExpectCarCb, reinterpret_cast<void *>(&hkCarEnvMapRenderCB), reinterpret_cast<void **>(&g_origCarEnvMapCb));
	const bool okMatFx    = PatchTrampoline(gta::kMatFxRenderCB, 8, kExpectMatFxCb, reinterpret_cast<void *>(&hkMatFxRenderCB), reinterpret_cast<void **>(&g_origMatFxCb));
	const bool okDef      = PatchTrampoline(gta::kDefaultRenderCB, 5, kExpectDefaultCb, reinterpret_cast<void *>(&hkDefaultRenderCB), reinterpret_cast<void **>(&g_origDefaultCb));
	const bool okAllInOne = PatchTrampoline(gta::kD3D9AtomicAllInOne, 7, kExpectAllInOne, reinterpret_cast<void *>(&hkD3D9AtomicAllInOneNode), reinterpret_cast<void **>(&g_origAllInOneNode));
	const bool okSkin     = g_cfg.retainedDynamic && PatchTrampoline(gta::kSkinD3D9AtomicAllInOne, 7, kExpectSkinNode, reinterpret_cast<void *>(&hkSkinD3D9AtomicAllInOneNode), reinterpret_cast<void **>(&g_origSkinNode));
	const bool okClump    = PatchTrampoline(gta::kRpClumpRender, 7, kExpectClumpRnd, reinterpret_cast<void *>(&hkRpClumpRender), reinterpret_cast<void **>(&g_origClumpRender));
	const bool okVeh      = PatchTrampoline(gta::kCVehicleRender, 9, kExpectVehRnd, reinterpret_cast<void *>(&hkCVehicleRender), reinterpret_cast<void **>(&g_origVehicleRender));
	const bool okIm3D     = InstallIm3DCapture(dev);
	PedAttachLock::Instance().Install(dev);

	g_installed = okDn || okBld || okCar || okMatFx || okDef || okAllInOne || okSkin || okIm3D;
	if (g_installed)
		g_dev->SetRetainedCallbacks(&FlushLeafCaptureBatch, &OnRetainedDeviceReset,
		                            &FlushLeafCaptureIfTransparent, &FlushLeafCaptureIfLit);

	LogInfo("LeafCapture: installed (DN=%d Bld=%d Car=%d MatFX=%d Def=%d AllInOne=%d Skin=%d Clump=%d Veh=%d Im3D=%d GeomDestroy=%d)",
	        okDn ? 1 : 0, okBld ? 1 : 0, okCar ? 1 : 0, okMatFx ? 1 : 0, okDef ? 1 : 0,
	        okAllInOne ? 1 : 0, okSkin ? 1 : 0, okClump ? 1 : 0, okVeh ? 1 : 0, okIm3D ? 1 : 0, okDest ? 1 : 0);
	return g_installed;
}

void ShutdownLeafCapture()
{
	if (g_dev) g_dev->SetRetainedCallbacks(nullptr, nullptr);
	PedAttachLock::Instance().Shutdown();
	ShutdownIm3DCapture();
	g_pendingStart = 0u; g_pendingCount = 0u;
	g_pendingAlphaDraws.Release();
	if (g_skinBatch) g_skinBatch->ClearCache();
	g_skinBatch = nullptr; delete g_geomCache; g_geomCache = nullptr;
	g_dev = nullptr; g_installed = false;
}

} // namespace mc::retained
