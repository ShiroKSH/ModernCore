// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <stdint.h>

namespace mc::gfx { class ProxyD3D11Device9; }

namespace mc::retained {

struct RemoteAttachDelta {
	float pivot[3];
	float negDelta[3];
	float backQuat[4];
	float carryNegDelta[3];
	float carryBackQuat[4];
	bool  hasDelta;
	bool  hasCarry;
};

// [SimThread] Tracks streamed remote ped skeletons and locks attached CObjects/weapons
// to their exact host bone (pivot, delta, and uPrev carry matching PedSkinBatcher bit-for-bit).
class PedAttachLock {
public:
	static PedAttachLock &Instance();

	bool Install(mc::gfx::ProxyD3D11Device9 *dev);
	void Shutdown();
	void ResetAll();

	// Samples all active streamed remote peds from CPools::ms_pPedPool for `frameId`.
	void SampleRemotePeds(uint64_t frameId);

	// Matches or verifies a rigid atomic against active remote ped bones.
	// Returns true if bound to a remote ped bone (even on cull-reentry frames).
	bool ResolveRemoteAttach(uint64_t frameId, uintptr_t targetRootKey,
	                         const float currPos[3], const float currQuat[4], bool flipped,
	                         bool hasPrevObj, const float prevObjPos[3], const float prevObjQuat[4],
	                         uintptr_t &ioPedKey, int16_t &ioBoneIdx,
	                         float ioLocalPos[3], float ioLocalQuat[4],
	                         RemoteAttachDelta &outDelta);

	// Advances per-bone uPrev carry for all active remote peds (matches PedSkinBatcher::PatchHandoffUPrev).
	void PatchHandoffUPrev(float uPrev);

	// Scoped render context flags (SimThread only).
	static bool  IsInCObjectRender();
	static void *CurrentRenderObject();
	static bool  IsInPedRender();
	static bool  IsInPedWeaponRender();
	static bool  IsInLocalWeaponRender();
	static bool  IsInVehicleRender();
	static void  SetInVehicleRender(bool inVeh);

	// Called from our 0x0053EA03 post-hook to rescue ConstructRenderList-culled attached CObjects.
	void RescueCulledAttachedObjects(uint64_t frameId);

	// Exposed for deterministic C++ math unit tests.
	static void AdvanceBoneCarry(float &ndX, float &ndY, float &ndZ, float bq[4],
	                             bool &ioHasCarry, float ioCarryNd[3], float ioCarryBq[4], float uPrev);

private:
	PedAttachLock() = default;
};

struct ScopedVehicleRenderGuard {
	bool prev;
	ScopedVehicleRenderGuard() : prev(PedAttachLock::IsInVehicleRender()) { PedAttachLock::SetInVehicleRender(true); }
	~ScopedVehicleRenderGuard() { PedAttachLock::SetInVehicleRender(prev); }
};

} // namespace mc::retained
