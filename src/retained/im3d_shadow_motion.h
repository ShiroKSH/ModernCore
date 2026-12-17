// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include "gfx/retained_gpu.h"

#include <stdint.h>

namespace mc::retained {

// Called from hkCVehicleRender for every moving vehicle rendered this frame (enables automatic shadow motion
// attribution even when mods like AmazingNeon bypass CShadows::StoreShadowForVehicle).
void RecordRenderedVehicleMotion(const void *veh, uint32_t motionId);
void RecordRenderedPedMotion(const float pos[3], uint32_t motionId);

// Builds stored-shadow OBBs from GTA's CShadows::aShadowsStoredToBeRendered (0xC40430) at the start of
// CShadows::RenderStoredShadows(), matching unhooked slots (e.g. AmazingNeon) against rendered moving vehicles.
void BuildStoredShadowMotionBoxes(const uint32_t *slotMotionIds, uint32_t slotCap);

// Clears per-frame shadow boxes and rendered vehicle motion table after CShadows::RenderStoredShadows().
void ClearStoredShadowMotionBoxes();

// Returns true if any moving shadow box is active for the current CShadows::RenderStoredShadows() pass.
bool HasActiveShadowMotionBoxes();

// Assigns a SINGLE uniform motionId per connected polygon component using exact affine UV-(0.5, 0.5) center
// recovery (fallback: component centroid inside OBB), so triangles are NEVER torn apart at box boundaries.
void ApplyStoredShadowMotionToMesh(mc::gfx::WorldIm3DVertex *verts, uint32_t numVerts,
                                   const uint16_t *indices, uint32_t numIndices);

// Verifies strict 4-vertex quad topology per 6-index group before running ParticleMotionTracker::TrackQuad
// (mathematically prevents clipped shadow/water polygons from ever being sliced into fake 4-vert quads).
void ApplyVerifiedQuadParticleMotion(mc::gfx::WorldIm3DVertex *verts, uint32_t numVerts,
                                     const uint16_t *indices, uint32_t numIndices, uint64_t frameId);

// Tracks unindexed 6-vertex (2-triangle) particle quads (e.g. FxManager_c nitro exhaust flames) per-quad.
// Returns true if the buffer matched 6-vertex quad topology (caller should skip whole-batch strip fallback).
bool ApplyUnindexedQuadParticleMotion(mc::gfx::WorldIm3DVertex *verts, uint32_t numVerts, uint64_t frameId);

// Applies moving-vehicle / particle motion tracking to non-indexed / strip / fan FX (e.g. nitro ribbons & exhaust plumes).
void ApplyIm3DStripParticleMotion(mc::gfx::WorldIm3DVertex *verts, uint32_t numVerts, uint64_t frameId);

// Detects square radar mods (radarrect.asi / Arizona / Rodina / Radmir HUD) by checking vanilla circular
// CRadar::LimitRadarPoint (0x5832F0) and CRadar::DrawRadarMask (0x585700) prologues.
bool IsSquareRadarActive();

// Resolves corona motionId from aCoronas (supporting Open Limit Adjuster / EvolveLimits up to 4096 slots)
// with universal spatial+velocity fallback against moving vehicle roots when unattached or outside aCoronas.
uint32_t ResolveCoronaMotionIdImpl(uint64_t fid, float wx, float wy, float wz);

} // namespace mc::retained
