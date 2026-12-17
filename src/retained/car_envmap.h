// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include "../core/rw_types.h"
#include "../gfx/retained_gpu.h"

#include <stdint.h>

namespace mc::gfx {
class ProxyD3D11Device9;
class D11Texture9;
}

namespace mc::retained {

struct CarAtomicEnvCtx {
	const rw::RpAtomic *atomic = nullptr;
	float envPos[3]     = {};
	float envUp[3]      = {};
	float envAt[3]      = {};
	float specIntensity = 1.85f;
	int32_t fxQuality   = 2;
	bool  noReflections = false;
	bool  valid         = false;
};

// Packs surfaceProps (diffuse, ambient) clamped to [0, 4] as two IEEE-754 float16 values for RetainedGpuRenderer.
uint32_t PackSurfPropsHalf2(float diffuse, float ambient);

// Samples per-vehicle CCustomCarEnvMapPipeline state at capture time (before CVehicle::RemoveLighting).
void BeginCarAtomicEnv(const rw::RpAtomic *atomic, const rw::RwMatrix *ltm, CarAtomicEnvCtx &out);

// Checks whether a car material is supported in Retained GPU (EnvMap1 + Specular supported; EnvMap2/custom pipe fallback).
bool IsCarMaterialRetainedSupported(const rw::RpMaterial *mat, uint32_t geomFlags);

// Applies GTA:SA CustomPipeRenderCB placeholder-color masking, surfaceProps, EnvMap1 UV/shininess, and Specular.
// Returns false if EnvMap1 texture could not be resolved (caller should fall back to passthrough).
bool FillCarMaterialRetained(mc::gfx::ProxyD3D11Device9 *dev, const CarAtomicEnvCtx &ctx,
                             const rw::RpMaterial *mat, uint32_t geomFlags, bool useLighting,
                             rw::RwRGBA &ioMatCol, uint32_t &ioFlags,
                             mc::gfx::RetainedDrawSubmit &ioItem);

// Checks whether an RpMatFX material (NULL or 2D camera-space ENVMAP) is supported in Retained GPU.
bool IsMatFxMaterialRetainedSupported(const rw::RpMaterial *mat, uint32_t geomFlags);

// Populates RpMatFX 2D camera-space ENVMAP (effect==2) & surfaceProps into RetainedDrawSubmit.
bool FillMatFxMaterialRetained(mc::gfx::ProxyD3D11Device9 *dev, const rw::RpMaterial *mat,
                               bool useLighting, uint32_t &ioFlags,
                               mc::gfx::RetainedDrawSubmit &ioItem);

// Detects early or late external hooks on CCustomCarEnvMapPipeline (0x5D9900), its callees, RW D3D9 set/draw, or D3D9 vtable.
bool HasExternalCarPipeHook(uint64_t frameId, uintptr_t expectedCarCbTarget);
bool ShouldRouteCurCarToPassthrough(uint64_t frameId, uintptr_t expectedCarCbTarget, const rw::RpAtomic *atomic = nullptr);

// Per-vehicle probe for generic D3D9/RW hooks (direct car-pipe hooks route all car atomics to passthrough unconditionally).
struct ScopedExternalCarPipeProbe {
	mc::gfx::ProxyD3D11Device9 *dev;
	uintptr_t clumpKey;
	uint64_t  frameId;
	uint32_t  startCustSeq;
	bool      prevRoute;
	bool      probing;
	ScopedExternalCarPipeProbe(mc::gfx::ProxyD3D11Device9 *d, void *v, uintptr_t expectedCarCbTarget);
	~ScopedExternalCarPipeProbe();
};

// Logs unique non-GTA RxD3D9AllInOne render callbacks once for telemetry diagnostics.
void LogExtAllInOneCallbacksOnce(uintptr_t icb, uintptr_t ricb, uintptr_t lcb, uintptr_t rcb);

// Detects global graphic overhaul mods (SkyGFX / ENB / PS2Reflections / RenderHook / local d3d9) that override world FFP.
bool HasGlobalGraphicOverhaulMod(uint64_t frameId);

// Resolves true Day/Night vs Day-only status of a building atomic via vanilla GTA:SA GetPipelineID plugin (0x008D6080).
bool ResolveBuildingAtomicIsDnSeh(const rw::RpAtomic *atomic);

// Tracks active CVehicle::Render root & welded motionId so foreign-root custom plates rendered inside CVehicle::Render inherit it.
struct ScopedActiveVehMotion {
	const void *prevRoot;
	uint32_t    prevMid;
	ScopedActiveVehMotion(const void *veh, uint32_t mid);
	~ScopedActiveVehMotion();
};
uint32_t ResolveForeignVehChildMid(const void *rwObjPtr);
bool TryResolveForeignVehChildMid(const void *rwObjPtr, uint32_t &outMid);

} // namespace mc::retained
