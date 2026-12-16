// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include "core/rw_types.h"

#include <stdint.h>

namespace mc::retained {

constexpr uint32_t kMaxLocalLiveBones    = 64u;
constexpr uint32_t kMaxLocalMotionSlots  = 128u;
constexpr uint32_t kMaxLocalAttachBones  = 12u;

struct LocalBonePose {
	float pos[3];
	float quat[4];
};

struct LiveRigidDelta {
	float pivot[3];    // captured anchor world position (P_0)
	float deltaPos[3]; // livePos - P_0
	float deltaQuat[4];// Q_live * conj(Q_0)
};

struct LiveAttachBatch {
	uint32_t       boneCount;
	LiveRigidDelta deltas[kMaxLocalAttachBones];
	uint32_t       idCount;
	uint32_t       ids[kMaxLocalMotionSlots];
	uint8_t        groupOfId[kMaxLocalMotionSlots];
};

// Called by PedSkinBatcher on SimThread during origIdle() when the local player's skinned atomic is captured.
// Returns true iff this atomic is the registered primary local ped skeleton (<= kMaxLocalLiveBones, matching invBind).
bool RegisterLocalPedSkeleton(const void *clump, const rw::RpHAnimHierarchy *hier,
                              const rw::RwFrame *atomicFrame, const rw::RwMatrix *invBind,
                              uint32_t boneCount, bool localSpace, bool noMats, uint64_t frameId = 0u);

// Called by MotionTracker on SimThread during origIdle() to reset, sample ped bones & record local attachment / vehicle motionIds.
void BeginLocalLiveMotionFrame(const rw::RwFrame *localVehRoot);
bool SampleLocalPedBonesForFrame(LocalBonePose *outBones, uint32_t &outCount, int32_t &outRHandIdx);
void RecordLocalAttachMotionId(uint32_t motionId, uint32_t boneIdx);
void RecordLocalWeaponMotionId(uint32_t motionId);
void RecordLocalVehicleMotionId(uint32_t motionId);
bool IsLocalVehicleMotionId(uint32_t motionId);

// Occupants (driver + passengers) and bed/roof surfers on localOrContactVeh (refreshed once per Sim frame).
void RefreshLocalVehOccupants(const rw::RwFrame *localVehRoot);
bool IsLocalVehOccupantRoot(const rw::RwFrame *root);
bool IsLocalVehOccupantPed(const void *ped);

// Called right before origIdle() submits frameSeq to RenderThread so capVeh/capHand match frameSeq atomically!
void SyncLocalLivePoseFrameSeq(uint32_t frameSeq, int64_t overridePubQpc = 0, int64_t overridePeriodQpc = 0, bool forceSnap = false);

// Called by SubtickEngine right after RunPlayerPostSimStep() at 100+ Hz (or GuardPreRenderWater()).
void PublishLocalLivePose(int64_t periodQpc, bool isSubtick, int64_t overridePubQpc = 0, bool isPreRender = false, bool forceSnap = false);
void PublishLocalVehPosePreRender(int64_t periodQpc, int64_t pubQpc, bool forceSnap = false);
void PublishLocalPedRootPreRender(int64_t periodQpc, int64_t pubQpc, bool forceSnap = false);
void SetLocalPreRenderRejected(bool rejected);

// Seamless Subtick -> origIdle exit handoff (e.g. opening SA-MP chat at 250 km/h): seeds MotionTracker
// local vehicle/weapon with the exact displayed 100+ Hz pose delta and clears local live pose cleanly.
void HandoffLocalLivePoseOnExit(int64_t evalQpc);
void DeactivateLocalLivePose();

// Clears live pose on shutdown / ped model change / reset.
void ResetLocalLivePose();

// Fast check on RenderThread: true ONLY while SubtickEngine has published a newer 100+ Hz subtick pose
// than the last origIdle() frame (zero overhead when rendering at full >= 100 Hz!).
bool HasLocalLivePose();
void BeginRtLocalLivePoseFrame(int64_t evalQpc = 0);
void LatchRtLocalLivePose(int64_t nowQpc);

// Lock-free seqlock read on RenderThread: outputs 100->500 FPS rigid-interpolated (pos lerp + quat nlerp)
// transposed 3x4 bone matrices (boneCount * 12 floats). Zero limb collapse during rotations!
bool ReadLocalPedLivePose(float *outBones3x4, uint32_t &outBoneCount, int64_t nowQpc);
bool ReadRtLocalPedRootPos(float outPos[3], int64_t nowQpc);
bool ReadRtLocalVehRootPos(float outPos[3], int64_t nowQpc);

// Lock-free seqlock read on RenderThread for local ped bone-attached rigid objects (weapons, masks, hats, backpacks) & local vehicle.
bool ReadLocalAttachLiveDeltas(uint32_t frameSeq, LiveAttachBatch &outBatch, int64_t nowQpc);
bool ReadLocalVehicleLiveDelta(uint32_t frameSeq, uint32_t *outIds, uint32_t &outCount, LiveRigidDelta &outDelta, int64_t nowQpc);
bool ReadLocalVehicleLiveDeltaOnly(uint32_t frameSeq, LiveRigidDelta &outDelta, int64_t nowQpc);
bool EvalLocalVehLiveDeltaForPoint(uint32_t frameSeq, const float inPos[3], int64_t nowQpc, float outPos[3]);
bool MatchLocalPedSimPoint(const float worldPos[3], bool hasPrev, const float prevWorld[3], uint8_t &outBoneIdx);
bool ReadLocalPedLiveBoneDeltaOnly(uint32_t frameSeq, uint32_t boneIdx, float outDeltaPos[3], int64_t nowQpc);
bool EvalLocalPedLiveDeltaForPoint(uint32_t frameSeq, uint32_t boneIdx, const float inPos[3], int64_t nowQpc, float outPos[3]);

struct LocalLivePoseStats {
	uint32_t origSyncs          = 0;
	uint32_t subPublishes       = 0;
	uint32_t pedHits            = 0;
	uint32_t pedMisses          = 0;
	uint32_t vehHits            = 0;
	uint32_t vehSeqMisses       = 0;
	uint32_t vehSlotsMax        = 0;
	uint32_t weapHits           = 0;
	uint32_t weapSeqMisses      = 0;
	uint32_t weapSlotsMax       = 0;
	float    pedMaxJumpCm       = 0.0f;
	float    vehMaxJumpCm       = 0.0f;
	float    weapMaxJumpCm      = 0.0f;
	uint32_t pedPosRev          = 0;
	uint32_t pedJumpGe3cm       = 0;
	float    pedMaxBoneDeg      = 0.0f;
	uint32_t pedBoneRev         = 0;
	uint32_t pedBoneJumpGe8     = 0;
	uint32_t pedFlipSnaps       = 0;
	float    pedMaxStaleMs      = 0.0f;
	uint32_t pedExtrapCnt       = 0;
	uint32_t weapPosRev         = 0;
	float    weapMaxAngDeg      = 0.0f;
	float    weapHandMaxDriftCm = 0.0f;
	uint32_t vehPosRev          = 0;
	uint32_t vehAngRev          = 0;
	float    vehMaxAngDeg       = 0.0f;
};

void ResetLocalLivePoseStats();
LocalLivePoseStats ReadLocalLivePoseStats();

} // namespace mc::retained
