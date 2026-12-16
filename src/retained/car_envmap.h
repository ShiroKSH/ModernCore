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
bool ShouldRouteCurCarToPassthrough(uint64_t frameId, uintptr_t expectedCarCbTarget);

// Per-vehicle staggered 1-in-64 probe: routes only custom-shader (e.g. gradient paint) cars to passthrough while keeping normal cars in RetainedGpu.
struct ScopedExternalCarPipeProbe {
	mc::gfx::ProxyD3D11Device9 *dev;
	void     *veh;
	uint64_t  frameId;
	uint32_t  startCustSeq;
	bool      prevRoute;
	bool      probing;
	ScopedExternalCarPipeProbe(mc::gfx::ProxyD3D11Device9 *d, void *v, uintptr_t expectedCarCbTarget);
	~ScopedExternalCarPipeProbe();
};

// Per-geometry custom-shader probe for external RxD3D9AllInOne pipes (e.g. NormalMapFix.asi / Arizona / Rodina):
// captures ordinary FFP buildings/roads/props into RetainedGpu while keeping custom-shader draws in passthrough.
enum class ExtGeomProbeAction : uint8_t {
	kSkip = 0,
	kCapture,
	kPassthrough,
	kProbe,
};
ExtGeomProbeAction QueryExtAllInOneGeomProbe(mc::gfx::ProxyD3D11Device9 *dev, const rw::RpAtomic *atomic,
                                             uintptr_t icb, uintptr_t ricb, uintptr_t lcb, uintptr_t rcb,
                                             uintptr_t expectedCarCbTarget,
                                             bool &outIsDn, bool &outIsBld, bool &outIsCar);
void FinishExtAllInOneGeomProbe(mc::gfx::ProxyD3D11Device9 *dev, const rw::RpGeometry *geom, uint32_t startCustSeq);
void EvictExtAllInOneGeomProbe(const rw::RpGeometry *geom);
void ResetExtAllInOneGeomProbe();

// Tracks active CVehicle::Render root & welded motionId so foreign-root custom plates rendered inside CVehicle::Render inherit it.
struct ScopedActiveVehMotion {
	const void *prevRoot;
	uint32_t    prevMid;
	ScopedActiveVehMotion(const void *veh, uint32_t mid);
	~ScopedActiveVehMotion();
};
uint32_t ResolveForeignVehChildMid(const void *rwObjPtr);

} // namespace mc::retained
