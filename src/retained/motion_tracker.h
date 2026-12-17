// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include "local_live_pose.h"
#include "../core/rw_types.h"
#include "../gfx/retained_gpu.h"

#include <stdint.h>
#include <vector>

namespace mc::gfx { class ProxyD3D11Device9; }

namespace mc::retained {

// [SimThread] Tracks moving dynamic entities (vehicles, peds, weapons, accessories) by RwFrame::root
// so all parts of a vehicle (chassis, wheels, doors, bumpers, spoilers) share one exact sub-tick motion delta.
class MotionTracker {
public:
	static MotionTracker &Instance();

	// Resolves or records sub-tick motionId for `atomic` on `frameId`. Returns 0 for static/snapped/disabled.
	// useRootFrame=true groups vehicle sub-parts (chassis/doors/wheels) under RwFrame::root; false tracks the atomic's own frame (held weapons/attachments).
	uint32_t TrackAtomic(const rw::RpAtomic *atomic, uint64_t frameId, float &outDispPad,
	                     bool useRootFrame = true, const rw::RwMatrix *precomputedLtm = nullptr);

	// Resolves or records sub-tick motionId for a CEntity* (e.g. CVehicle*) via its RwObject->parent->root frame,
	// sharing the exact same motionId slot as TrackAtomic(..., useRootFrame=true) for zero-drift lights/shadows/coronas!
	uint32_t TrackEntity(const void *entity, uint64_t frameId);
	// Resolves or records sub-tick motionId for an RpClump* via clump->object.parent->root.
	uint32_t TrackClump(const void *clump, uint64_t frameId);

	// Registers a pure-translation GpuMotionDelta (backQuat = identity) for an Im3D FX particle quad.
	uint32_t AddTranslationMotion(uint64_t frameId, const float currPos[3], const float negDelta[3]);

	// Uploads any newly added GpuMotionDelta entries for the current frame into the command stream.
	void FlushToDevice(mc::gfx::ProxyD3D11Device9 *dev);
	// Applies exact C0-continuous handoff uPrev from Camera1000Hz::PublishSimView to all moving entities
	// in-place before SubmitSlot so bikes/cars never snap relative to the camera on Sim jitter!
	void PatchHandoffUPrev(mc::gfx::ProxyD3D11Device9 *dev, float uPrev);
	// Seamless Subtick -> origIdle exit handoff: replaces a local entity's 50 ms delta with the exact
	// displayed 100+ Hz live pose delta and clears stale prev carry before PatchHandoffUPrev runs.
	void OverrideDeltaForExitHandoff(uint32_t motionId, const float negDeltaPos[3], const float backQuat[4]);

	// Resets frame table on device reset.
	void ResetAll();

	// Resolves nearest moving entity's motionId within sqrt(maxDistSq) meters on the current frame (for unattached nitro/headlight coronas & additive FX).
	uint32_t FindNearestMovingMotionId(float wx, float wy, float wz, float maxDistSq) const;
	// Resolves nearest moving entity whose velocity aligns with (corDx, corDy, corDz): dot > 0 and |corDelta - vehDelta| < 0.6 m.
	uint32_t FindNearestMovingMotionIdByVelocity(float wx, float wy, float wz,
	                                             float corDx, float corDy, float corDz, float maxDistSq) const;
	// Reads the current-frame negDeltaPos (prevPos - currPos, uPrev carry-patched after PatchHandoffUPrev) for motionId.
	bool GetDeltaNegPos(uint32_t motionId, float outNegDelta[3]) const;

	// Fast O(1) check for LeafCapture building-pipe atomics: true if frame is tracked or near local ped/vehicle.
	bool IsFrameTrackedOrNearLocal(const rw::RwFrame *fr, const float pos[3]) const;
	// Finds nearest moving vehicle motionId within sqrt(maxDistSq) meters (for nitro/exhaust particles & vehicle FX).
	uint32_t FindNearestVehicleMotionId(float wx, float wy, float wz, float maxDistSq) const;
	// Finds nearest moving vehicle root whose exact rigid-body displacement (v + omega x r) matches (dx, dy, dz).
	uint32_t FindNearestVehicleMotionIdByVelocity(float wx, float wy, float wz,
	                                              float dx, float dy, float dz, float maxDistSq) const;

	bool HasMovingEntities() const { return m_hasMoving; }
	float FrameMaxDistSq() const { return m_frameMaxDistSq; }

private:
	MotionTracker();

	struct Entry {
		uintptr_t key        = 0;
		uint64_t  lastFrame  = 0;
		float     pos[3]     = {};
		float     quat[4]    = { 0.0f, 0.0f, 0.0f, 1.0f };
		float     prevMat[12]= {};
		bool      flipped    = false;
		bool      hasMat     = false;
		uint32_t  motionId        = 0;
		float     dispPad         = 0.0f;
		float     prevNegDelta[3] = {};
		float     prevBackQuat[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
		bool      hasPrevDelta    = false;
		bool      wheelDelegated  = false;
		uintptr_t delegatedKey          = 0;
		uintptr_t attachedPedKey        = 0;
		uint64_t  vehicleRootFrame      = 0;
		int16_t   attachedBoneIdx       = -1;
		int16_t   attachedRemoteBoneIdx = -1;
		float     attachLocalPos[3]  = {};
		float     attachLocalQuat[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
	};

	static constexpr size_t   kTableSize = 16384u; // Power of 2, <20% load on dense scenes
	static constexpr size_t   kTableMask = kTableSize - 1u;
	static constexpr uint32_t kGridSize  = 1024u;
	static constexpr uint32_t kGridMask  = kGridSize - 1u;
	static constexpr float    kInvCell   = 0.25f; // 4.0 m cells

	void BeginFrameIfNeeded(uint64_t frameId);
	void ResetGrid();
	void InsertGrid(uint32_t mid, float x, float y, float z);
	Entry *FindOrAlloc(uintptr_t key);
	Entry *FindExisting(uintptr_t key);
	uint32_t TrackFrame(rw::RwFrame *targetFr, uint64_t frameId, float &outDispPad, int depth,
	                    const rw::RwMatrix *precomputedLtm = nullptr, bool ignoreCurObj = false);

	struct VehSnap {
		rw::RwFrame *root = nullptr;
		uint32_t     mid  = 0u;
		float        pos[3]{}, quat[4]{ 0.0f, 0.0f, 0.0f, 1.0f };
		float        prevPos[3]{}, prevQuat[4]{ 0.0f, 0.0f, 0.0f, 1.0f };
		bool         hasPrev = false, isLocal = false;
	};
	static constexpr uint32_t kMaxVehSnaps = 64u;
	void     RecordVehSnap(rw::RwFrame *root, uint32_t mid, const float pos[3], const float quat[4],
	                       bool hasPrev, const float prevPos[3], const float prevQuat[4], bool isLocal);
	uint32_t ResolveVehicleAttach(uint64_t frameId, const float currPos[3], const float currQuat[4],
	                              bool hasPrevObj, const float prevObjPos[3], const float prevObjQuat[4]);

	std::vector<uintptr_t>           m_keys;  // Hot 4B/slot key array (16 keys/cache-line)
	std::vector<Entry>               m_table;
	std::vector<gfx::GpuMotionDelta> m_deltas;
	std::vector<Entry *>             m_deltaEntries;
	uint16_t                         m_gridHead[kGridSize]{};
	uint16_t                         m_gridGen[kGridSize]{};
	uint16_t                         m_gridNext[gfx::RetainedGpuRenderer::kMaxMotionEntities]{};
	uint16_t                         m_gridCurGen = 1u;
	uint64_t                         m_curFrameId   = UINT64_MAX;
	uint32_t                         m_frameWheelFb = 0;
	uint32_t                         m_frameSnaps     = 0;
	uint32_t                         m_particleDeltas = 0;
	bool                             m_dirtyUpload     = false;
	bool                             m_hasMoving       = false;
	bool                             m_localAiming       = false;
	rw::RwFrame                     *m_localPlayerRoot   = nullptr;
	rw::RwFrame                     *m_localWeaponRoot   = nullptr;
	rw::RwFrame                     *m_localVehRoot      = nullptr;
	uint64_t                         m_prevLocalRootFr   = UINT64_MAX;
	float                            m_prevLocalRootPos[3] = {};
	float                            m_localRootNegDp[3]   = {};
	uint32_t                         m_localBoneCnt        = 0;
	uint32_t                         m_prevLocalBoneCnt    = 0;
	int32_t                          m_localRHandIdx       = -1;
	uint64_t                         m_localBonesFrame     = UINT64_MAX;
	uint64_t                         m_prevLocalBonesFrame = UINT64_MAX;
	LocalBonePose                    m_localBones[kMaxLocalLiveBones]{};
	LocalBonePose                    m_prevLocalBones[kMaxLocalLiveBones]{};
	VehSnap                          m_vehSnaps[kMaxVehSnaps]{};
	VehSnap                          m_prevVehSnaps[kMaxVehSnaps]{};
	uint32_t                         m_vehSnapCnt = 0u, m_prevVehSnapCnt = 0u;
	float                            m_localPedPos[3] = {}, m_localVehPos[3] = {};
	bool                             m_hasLocalPedPos = false, m_hasLocalVehPos = false, m_inResolveVehAttach = false;
	int64_t                          m_prevFrameQpc   = 0;
	float                            m_frameMaxDistSq = 144.0f;
};

} // namespace mc::retained
