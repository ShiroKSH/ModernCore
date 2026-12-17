// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "retained/local_live_pose.h"
#include "retained/motion_tracker.h"

#include "core/config.h"
#include "core/debug_session.h"
#include "core/gta_addrs.h"
#include "input/camera_1000hz.h"
#include "sim/subtick_engine.h"

#include <algorithm>
#include <atomic>
#include <math.h>
#include <string.h>
#include <windows.h>

namespace mc::retained {
void QuatDeltaVecDegInternal(const float cur[4], const float prev[4], float outVec[3], float &outDeg);
void MatrixToQuatPosScaleInternal(const rw::RwMatrix &m, float outPos[3], float outQuat[4], float outScale[3], bool &outFlipped);
void RigidPoseToMatrixInternal(const float pos[3], const float q[4], const float sc[3], bool flipped, rw::RwMatrix &m);
void TransformPoseByRootDeltaInternal(const float oldRootPos[3], const float newRootPos[3], const float dQ[4], float ioPos[3], float ioQuat[4]);
float PoseMaxDistSqInternal(int64_t dtQpc, int64_t qpcFreq, float baseDist);
bool InterpRigidPoseFieldsInternal(const float aPos[3], const float aQ[4], const float aSc[3], bool aFlip,
                                   const float bPos[3], const float bQ[4], const float bSc[3], bool bFlip,
                                   float t, float outPos[3], float outQ[4], float outSc[3], bool &outFlip, float maxDistSq);
void QuatMulConjBInternal(const float a[4], const float b[4], float out[4]);
void MulRwMatrixInternal(const rw::RwMatrix &a, const rw::RwMatrix &b, rw::RwMatrix &o);
bool MatchLocalPedPointInternal(const float (*capBonePos)[3], uint32_t boneCount, bool hasPrevRoot, const float prevRoot[3],
                                const float worldPos[3], bool hasPrev, const float prevWorld[3], uint8_t &outBoneIdx);
namespace {

constexpr uintptr_t kPlayerInFocusAddr   = 0x00B7CD74u;
constexpr uintptr_t kPlayersArrayPedAddr = 0x00B7CD98u;
constexpr int32_t   kBoneTagRightHand    = 24;
using RwFrameGetLtmFn = rw::RwMatrix *(__cdecl *)(rw::RwFrame *);

struct RigidPose {
	float pos[3];
	float quat[4];
	float scale[3];
	bool  flipped;
};

struct SkeletonReg {
	const void *clump = nullptr; const rw::RpHAnimHierarchy *hier = nullptr; const rw::RwFrame *atomicFrame = nullptr;
	uint64_t invBindHash = 0, lastRegFrameId = 0;
	uint32_t boneCount = 0; int32_t rHandIdx = -1;
	bool localSpace = false, noMats = false, hasCapBones = false, hasLastRoot = false, hasPrevCapRoot = false;
	rw::RwMatrix invBind[kMaxLocalLiveBones]{};
	RigidPose capBones[kMaxLocalLiveBones]{};
	RigidPose lastRoot{};
	float prevCapRootPos[3]{};
};

struct MotionReg {
	uint32_t frameSeq = 0, attachCount = 0, vehCount = 0;
	const rw::RwFrame *vehRoot = nullptr;
	bool hasCapVeh = false; RigidPose capVeh{};
	uint32_t attachIds[kMaxLocalMotionSlots]{}, vehIds[kMaxLocalMotionSlots]{};
	uint8_t attachBone[kMaxLocalMotionSlots]{};
};

struct FrameAnchor {
	uint32_t frameSeq = 0, attachBoneCount = 0, attachCount = 0, vehCount = 0; int64_t capQpc = 0;
	bool hasAttach = false, hasVeh = false, hasPed = false;
	uint8_t pedBoneCount = 0;
	uint8_t attachBoneIdx[kMaxLocalAttachBones]{};
	RigidPose capAttachBone[kMaxLocalAttachBones]{};
	uint32_t attachIds[kMaxLocalMotionSlots]{}, vehIds[kMaxLocalMotionSlots]{};
	uint8_t attachGroup[kMaxLocalMotionSlots]{};
	RigidPose capVeh{};
	float capPedBonePos[kMaxLocalLiveBones][3]{};
};

constexpr uint32_t kAnchorSlots = 8u;

struct LiveSnapshot {
	uint32_t boneCount = 0; int32_t rHandIdx = -1;
	int64_t publishQpc = 0, periodQpc = 0, vehPublishQpc = 0, vehPeriodQpc = 0;
	bool hasPrev = false, hasWeap = false, hasVeh = false, hasPrevVeh = false;
	float pedMaxD2 = 16.0f, vehMaxD2 = 16.0f;
	rw::RwMatrix invBind[kMaxLocalLiveBones]{};
	RigidPose prevNode[kMaxLocalLiveBones]{}, currNode[kMaxLocalLiveBones]{};
	RigidPose prevVeh{}, currVeh{};
	FrameAnchor anchors[kAnchorSlots]{};
};

SkeletonReg g_reg{}; MotionReg g_mreg{};
bool g_preSyncedPed = false, g_preSyncedVeh = false, g_preSyncedPedArticPending = false, g_preRenderRejected = false;
int64_t g_emaPedDtQpc = 0, g_emaVehDtQpc = 0, g_qpcFreq = 0;
std::atomic<uint32_t> g_seq{ 0u }; std::atomic<bool> g_active{ false };
LiveSnapshot g_snap{};

// Lightweight lock-free diagnostics for /mc debug ([7k. LOCAL LIVE POSE])
std::atomic<uint32_t> g_stOrigSyncs{ 0u }, g_stSubPubs{ 0u };
std::atomic<uint32_t> g_stPedHits{ 0u }, g_stPedMiss{ 0u };
std::atomic<uint32_t> g_stVehHits{ 0u }, g_stVehSeqMiss{ 0u }, g_stVehSlotsMax{ 0u };
std::atomic<uint32_t> g_stWeapHits{ 0u }, g_stWeapSeqMiss{ 0u }, g_stWeapSlotsMax{ 0u };
std::atomic<uint32_t> g_stPedMaxJumpMm{ 0u }, g_stVehMaxJumpMm{ 0u }, g_stWeapMaxJumpMm{ 0u };
std::atomic<uint32_t> g_stPedPosRev{ 0u }, g_stPedJumpGe3{ 0u }, g_stPedMaxBoneTenthDeg{ 0u };
std::atomic<uint32_t> g_stPedBoneRev{ 0u }, g_stPedBoneJumpGe8{ 0u }, g_stPedFlipSnaps{ 0u };
std::atomic<uint32_t> g_stPedMaxStaleTenthMs{ 0u }, g_stPedExtrapCnt{ 0u };
std::atomic<uint32_t> g_stWeapPosRev{ 0u }, g_stWeapMaxAngTenthDeg{ 0u }, g_stWeapHandDriftMm{ 0u };
std::atomic<uint32_t> g_stVehPosRev{ 0u }, g_stVehAngRev{ 0u }, g_stVehMaxAngTenthDeg{ 0u };
// RenderThread-only pose/bone continuity trackers (+ atomic gen to avoid bogus post-chat/reset spikes)
std::atomic<uint32_t> g_rtTrackGen{ 1u };
struct RtPoseTracker {
	uint32_t seenGen = 0u;
	bool     hasPrev = false, hasStep = false, hasDq = false;
	int64_t  prevQpc = 0;
	float    prevPos[3]{}, prevStep[3]{}, prevQ[4]{ 0, 0, 0, 1 }, prevDq[3]{};
};
RtPoseTracker g_rtTrkPed{}, g_rtTrkWeap{}, g_rtTrkVeh{};
uint32_t g_rtBoneGen = 0u, g_rtBonePrevCnt = 0u;
int64_t  g_rtBonePrevQpc = 0, g_rtLastWeapQpc = 0;
float    g_rtBonePrevQ[kMaxLocalLiveBones][4]{}, g_rtBonePrevDq[kMaxLocalLiveBones][3]{};
bool     g_rtBoneHasDq[kMaxLocalLiveBones]{};
float    g_rtLastWeapPos[3]{};
LiveSnapshot g_rtSnap{};
uint64_t     g_rtFrameId = 1u, g_rtSnapFrameId = 0u;
int64_t      g_rtSnapEvalQpc = 0;
uint32_t     g_rtSnapGen = 0u, g_rtSnapSeq = 0u;
bool         g_rtSnapValid = false;

bool LatchRtSnap(int64_t nowQpc)
{
	const uint32_t curGen = g_rtTrackGen.load(std::memory_order_acquire);
	// Keep one atomic snapshot within a single RenderThread frame (g_rtFrameId), NEVER across different frames!
	if (g_rtSnapValid && g_rtSnapFrameId == g_rtFrameId && g_rtSnapEvalQpc == nowQpc && g_rtSnapGen == curGen)
		return true;
	for (int attempt = 0; attempt < 6; ++attempt) {
		const uint32_t s0 = g_seq.load(std::memory_order_acquire);
		if (s0 & 1u) continue;
		g_rtSnap = g_snap;
		const uint32_t s1 = g_seq.load(std::memory_order_acquire);
		if (s0 == s1) {
			g_rtSnapFrameId = g_rtFrameId; g_rtSnapEvalQpc = nowQpc; g_rtSnapGen = curGen; g_rtSnapSeq = s0; g_rtSnapValid = true;
			return true;
		}
	}
	g_rtSnapValid = false;
	return false;
}

inline void AtomicMaxU32(std::atomic<uint32_t> &a, uint32_t v)
{
	uint32_t cur = a.load(std::memory_order_relaxed);
	while (v > cur && !a.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
}

inline void QuatDeltaVecDeg(const float cur[4], const float prev[4], float outVec[3], float &outDeg) { QuatDeltaVecDegInternal(cur, prev, outVec, outDeg); }

inline void TrackPoseRt(RtPoseTracker &t, const float curPos[3], const float curQ[4], int64_t nowQpc,
                        uint8_t kind, float alpha, float ageMs, float extraCm,
                        std::atomic<uint32_t> &maxMm, std::atomic<uint32_t> *posRev,
                        std::atomic<uint32_t> *angRev, std::atomic<uint32_t> *maxAngTenth)
{
	const uint32_t curGen = g_rtTrackGen.load(std::memory_order_acquire);
	if (t.seenGen != curGen || (t.prevQpc > 0 && (nowQpc - t.prevQpc) > (g_qpcFreq / 20LL))) {
		t.seenGen = curGen; t.hasPrev = false; t.hasStep = false; t.hasDq = false;
	}
	if (t.hasPrev) {
		const float dx = curPos[0] - t.prevPos[0], dy = curPos[1] - t.prevPos[1], dz = curPos[2] - t.prevPos[2];
		const float dM = sqrtf(dx * dx + dy * dy + dz * dz), dCm = dM * 100.0f;
		if (dCm < 5000.0f) AtomicMaxU32(maxMm, static_cast<uint32_t>(dCm * 10.0f));
		if (mc::IsDebugSessionActive() && dCm < 5000.0f) {
			const float dtMs = static_cast<float>(static_cast<double>(nowQpc - t.prevQpc) * 1000.0 / static_cast<double>(g_qpcFreq));
			bool rev = false;
			const float minRevM = (kind == 3u) ? 0.020f : 0.015f;
			if (t.hasStep && dM > minRevM) {
				const float pLen = sqrtf(t.prevStep[0] * t.prevStep[0] + t.prevStep[1] * t.prevStep[1] + t.prevStep[2] * t.prevStep[2]);
				if (pLen > minRevM) {
					const float cosA = (dx * t.prevStep[0] + dy * t.prevStep[1] + dz * t.prevStep[2]) / (dM * pLen);
					if (cosA < -0.5f) { rev = true; if (posRev) posRev->fetch_add(1u, std::memory_order_relaxed); }
				}
			}
			float dq[3]{}, dDeg = 0.0f;
			if (curQ) {
				QuatDeltaVecDeg(curQ, t.prevQ, dq, dDeg);
				if (maxAngTenth) AtomicMaxU32(*maxAngTenth, static_cast<uint32_t>(dDeg * 10.0f));
				const float minAng = (kind == 3u) ? 2.5f : 4.0f;
				if (t.hasDq && dDeg > minAng) {
					const float l1 = sqrtf(dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2]);
					const float l0 = sqrtf(t.prevDq[0] * t.prevDq[0] + t.prevDq[1] * t.prevDq[1] + t.prevDq[2] * t.prevDq[2]);
					if (l1 > 0.01f && l0 > 0.01f && (dq[0] * t.prevDq[0] + dq[1] * t.prevDq[1] + dq[2] * t.prevDq[2]) / (l1 * l0) < -0.5f) {
						rev = true;
						if (angRev) angRev->fetch_add(1u, std::memory_order_relaxed);
					}
				}
				if (dDeg > 0.25f) { t.prevDq[0] = dq[0]; t.prevDq[1] = dq[1]; t.prevDq[2] = dq[2]; t.hasDq = true; }
			}
			if (kind == 0u && dCm >= 3.0f) g_stPedJumpGe3.fetch_add(1u, std::memory_order_relaxed);
			if (rev || dCm >= 3.0f || dDeg >= 6.0f || extraCm >= 2.0f)
				mc::DebugSessionRecordPoseGlitch(kind, dtMs, alpha, ageMs, dCm, dDeg, 0u, rev, false, extraCm);
			if (dM > 0.002f) { t.prevStep[0] = dx; t.prevStep[1] = dy; t.prevStep[2] = dz; t.hasStep = true; }
		}
	}
	t.prevPos[0] = curPos[0]; t.prevPos[1] = curPos[1]; t.prevPos[2] = curPos[2];
	if (curQ) { t.prevQ[0] = curQ[0]; t.prevQ[1] = curQ[1]; t.prevQ[2] = curQ[2]; t.prevQ[3] = curQ[3]; }
	t.prevQpc = nowQpc; t.hasPrev = true;
}

inline int64_t QpcNow() { LARGE_INTEGER li{}; QueryPerformanceCounter(&li); return li.QuadPart; }
inline void EnsureQpcFreq() { if (g_qpcFreq == 0) { LARGE_INTEGER f{}; QueryPerformanceFrequency(&f); g_qpcFreq = (f.QuadPart > 0) ? f.QuadPart : 10000000LL; } }

inline void MatrixToRigidPose(const rw::RwMatrix &m, RigidPose &out) { MatrixToQuatPosScaleInternal(m, out.pos, out.quat, out.scale, out.flipped); }
inline void RigidPoseToMatrix(const RigidPose &p, rw::RwMatrix &m) { RigidPoseToMatrixInternal(p.pos, p.quat, p.scale, p.flipped, m); }
inline float MapSmoothAlphaPose(float rawA)
{
	if (rawA <= 0.0f) return 0.0f;
	if (rawA <= 1.0f) return rawA;
	constexpr float kMaxExtrap = 0.35f;
	const float ex = (rawA - 1.0f < 6.0f) ? (rawA - 1.0f) : 6.0f;
	return 1.0f + kMaxExtrap * (1.0f - expf(-ex / kMaxExtrap));
}
inline void InterpRigidPose(const RigidPose &a, const RigidPose &b, float t, RigidPose &out, float maxD2 = 16.0f)
{
	if (!InterpRigidPoseFieldsInternal(a.pos, a.quat, a.scale, a.flipped, b.pos, b.quat, b.scale, b.flipped, t, out.pos, out.quat, out.scale, out.flipped, maxD2)) out = b;
}

inline void QuatMulConjB(const float a[4], const float b[4], float out[4]) { QuatMulConjBInternal(a, b, out); }
inline void MulRwMatrix(const rw::RwMatrix &a, const rw::RwMatrix &b, rw::RwMatrix &o) { MulRwMatrixInternal(a, b, o); }

inline void StoreBoneTransposed3x4(const rw::RwMatrix &m, float *dst)
{
	dst[0] = m.right.x; dst[1] = m.up.x; dst[2]  = m.at.x; dst[3]  = m.pos.x;
	dst[4] = m.right.y; dst[5] = m.up.y; dst[6]  = m.at.y; dst[7]  = m.pos.y;
	dst[8] = m.right.z; dst[9] = m.up.z; dst[10] = m.at.z; dst[11] = m.pos.z;
}

inline const void *GetLocalPedClump()
{
	const uint8_t idx = *reinterpret_cast<const uint8_t *>(kPlayerInFocusAddr);
	if (idx >= 2u) return nullptr;
	const uint8_t *ped = *reinterpret_cast<const uint8_t *const *>(kPlayersArrayPedAddr + static_cast<size_t>(idx) * 0x190u);
	return ped ? *reinterpret_cast<const void *const *>(ped + 0x18u) : nullptr;
}

inline const rw::RwFrame *GetLocalPedRootFrame()
{
	const auto *rwObj = static_cast<const rw::RwObject *>(GetLocalPedClump());
	if (!rwObj || reinterpret_cast<uintptr_t>(rwObj) < 0x10000u || !rwObj->parent || reinterpret_cast<uintptr_t>(rwObj->parent) < 0x10000u) return nullptr;
	const auto *fr = static_cast<const rw::RwFrame *>(rwObj->parent);
	return (fr->root && reinterpret_cast<uintptr_t>(fr->root) >= 0x10000u) ? fr->root : fr;
}

inline const rw::RwFrame *GetLocalVehRootFrame()
{
	const uint8_t idx = *reinterpret_cast<const uint8_t *>(kPlayerInFocusAddr);
	if (idx >= 2u) return nullptr;
	const uint8_t *ped = *reinterpret_cast<const uint8_t *const *>(kPlayersArrayPedAddr + static_cast<size_t>(idx) * 0x190u);
	if (!ped) return nullptr;
	const uint8_t *veh = nullptr;
	if ((*reinterpret_cast<const uint32_t *>(ped + 0x46Cu) & 0x100u) != 0u)
		veh = *reinterpret_cast<const uint8_t *const *>(ped + 0x58Cu);
	if (!veh || reinterpret_cast<uintptr_t>(veh) < 0x10000u) {
		const uint8_t *c = *reinterpret_cast<const uint8_t *const *>(ped + 0x584u);
		if (c && reinterpret_cast<uintptr_t>(c) >= 0x10000u && (c[0x36u] & 7u) == 2u) veh = c;
	}
	if (!veh || reinterpret_cast<uintptr_t>(veh) < 0x10000u) return nullptr;
	const auto *rwObj = *reinterpret_cast<const rw::RwObject *const *>(veh + 0x18u);
	if (!rwObj || reinterpret_cast<uintptr_t>(rwObj) < 0x10000u || !rwObj->parent || reinterpret_cast<uintptr_t>(rwObj->parent) < 0x10000u) return nullptr;
	const auto *fr = static_cast<const rw::RwFrame *>(rwObj->parent);
	return (fr->root && reinterpret_cast<uintptr_t>(fr->root) >= 0x10000u) ? fr->root : fr;
}

bool SampleHierarchyWorldPoses(const SkeletonReg &reg, RigidPose *outNodes)
{
	const auto fnGetLtm = reinterpret_cast<RwFrameGetLtmFn>(mc::gta::kRwFrameGetLtm);
	rw::RwMatrix atomicLtm{};
	if (reg.localSpace || reg.noMats) {
		if (!reg.atomicFrame) return false;
		const rw::RwMatrix *ltm = ((reg.atomicFrame->object.privateFlags & 0x03u) == 0u)
			? &reg.atomicFrame->ltm : fnGetLtm(const_cast<rw::RwFrame *>(reg.atomicFrame));
		if (!ltm) return false;
		atomicLtm = *ltm;
	}
	if (reg.noMats) {
		if (!reg.hier->pNodeInfo) return false;
		for (uint32_t b = 0; b < reg.boneCount; ++b) {
			const rw::RwFrame *nf = reg.hier->pNodeInfo[b].pFrame;
			const rw::RwMatrix *ltm = nf ? fnGetLtm(const_cast<rw::RwFrame *>(nf)) : &atomicLtm;
			MatrixToRigidPose(ltm ? *ltm : atomicLtm, outNodes[b]);
		}
		return true;
	}
	const rw::RwMatrix *mats = reg.hier->pMatrixArray;
	if (!mats || reg.hier->numNodes < static_cast<int32_t>(reg.boneCount))
		return false;
	for (uint32_t b = 0; b < reg.boneCount; ++b) {
		rw::RwMatrix nodeWorld{};
		if (reg.localSpace)
			MulRwMatrix(mats[b], atomicLtm, nodeWorld);
		else
			nodeWorld = mats[b];
		MatrixToRigidPose(nodeWorld, outNodes[b]);
	}
	return true;
}

bool SampleFramePose(const rw::RwFrame *fr, RigidPose &out)
{
	if (!fr || reinterpret_cast<uintptr_t>(fr) < 0x10000u) return false;
	const auto fnGetLtm = reinterpret_cast<RwFrameGetLtmFn>(mc::gta::kRwFrameGetLtm);
	const rw::RwMatrix *ltm = ((fr->object.privateFlags & 0x03u) == 0u)
		? &fr->ltm : fnGetLtm(const_cast<rw::RwFrame *>(fr));
	if (!ltm) return false;
	MatrixToRigidPose(*ltm, out);
	return true;
}

inline void ResolvePrePubTime(int64_t &outPubQpc, int64_t &outPerQpc)
{
	EnsureQpcFreq();
	// Never backdate pubQpc into the past (causes 0.00 -> 0.22 alpha teleport & prevNode rewind on fallback publish).
	outPubQpc = QpcNow();
	const int64_t camPer = mc::input::Camera1000Hz::Instance().LastSubPeriodQpc();
	outPerQpc = (camPer > 0) ? camPer : ((g_snap.periodQpc > 0) ? g_snap.periodQpc : (g_qpcFreq / 100LL));
}

inline uint64_t HashInvBind(const rw::RwMatrix *invBind, uint32_t boneCount)
{
	uint64_t h = 14695981039346656037ull;
	const auto *p = reinterpret_cast<const uint32_t *>(invBind);
	const uint32_t n = boneCount * static_cast<uint32_t>(sizeof(rw::RwMatrix) / 4u);
	for (uint32_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
	return h;
}

inline void EvalRootShift(const RigidPose &p0, const RigidPose &c0, float delta, float outOff[3], float maxD2 = 16.0f)
{
	outOff[0] = outOff[1] = outOff[2] = 0.0f;
	if (fabsf(delta) <= 1e-4f) return;
	const float dx = c0.pos[0] - p0.pos[0], dy = c0.pos[1] - p0.pos[1], dz = c0.pos[2] - p0.pos[2];
	if (dx * dx + dy * dy + dz * dz <= maxD2) { outOff[0] = delta * dx; outOff[1] = delta * dy; outOff[2] = delta * dz; }
}

void AdvancePedSnapLocked(const RigidPose *nodes, uint32_t nBones, int64_t nowQpc, int64_t perQpc, bool lockToCamPeriod = false, bool forceSnap = false)
{
	const int64_t dtQpc = (g_snap.publishQpc > 0) ? (nowQpc - g_snap.publishQpc) : 0;
	const bool cont = !forceSnap && (g_snap.publishQpc > 0 && dtQpc >= 0 && dtQpc < (g_qpcFreq / 4LL));
	if (cont && dtQpc > 0 && dtQpc < (g_qpcFreq * 80LL) / 1000LL) g_emaPedDtQpc = (g_emaPedDtQpc <= 0) ? dtQpc : ((g_emaPedDtQpc * 3LL + dtQpc) / 4LL);
	else if (!cont) g_emaPedDtQpc = 0;
	const float prevT = (cont && g_snap.periodQpc > 0)
		? (std::clamp)(MapSmoothAlphaPose(static_cast<float>(static_cast<double>(dtQpc) / static_cast<double>(g_snap.periodQpc))), 0.02f, 1.35f)
		: 1.0f;
	if (cont && g_snap.boneCount == nBones && g_snap.hasPrev) {
		const float tArt = (std::min)(prevT, 1.0f);
		float rEx[3]{}; EvalRootShift(g_snap.prevNode[0], g_snap.currNode[0], (prevT > 1.0f) ? (prevT - 1.0f) : 0.0f, rEx, g_snap.pedMaxD2);
		for (uint32_t b = 0; b < nBones; ++b) {
			InterpRigidPose(g_snap.prevNode[b], g_snap.currNode[b], tArt, g_snap.prevNode[b], g_snap.pedMaxD2);
			g_snap.prevNode[b].pos[0] += rEx[0]; g_snap.prevNode[b].pos[1] += rEx[1]; g_snap.prevNode[b].pos[2] += rEx[2];
		}
		g_snap.hasPrev = true;
	} else if (cont && g_snap.boneCount == nBones) {
		memcpy(g_snap.prevNode, g_snap.currNode, nBones * sizeof(RigidPose));
		g_snap.hasPrev = true;
	} else {
		memcpy(g_snap.prevNode, nodes, nBones * sizeof(RigidPose));
		g_snap.hasPrev = false;
	}
	memcpy(g_snap.currNode, nodes, nBones * sizeof(RigidPose));
	memcpy(g_snap.invBind, g_reg.invBind, nBones * sizeof(rw::RwMatrix));
	g_snap.boneCount  = nBones;
	g_snap.rHandIdx   = g_reg.rHandIdx;
	g_snap.publishQpc = nowQpc;
	const int64_t basePer = (perQpc > 0) ? perQpc : ((g_snap.periodQpc > 0) ? g_snap.periodQpc : (g_qpcFreq / 100LL));
	const int64_t effPer  = (lockToCamPeriod && perQpc > 0) ? basePer
		: ((perQpc > 0 && g_emaPedDtQpc <= (basePer * 5LL) / 4LL) ? basePer : (std::max)(basePer, g_emaPedDtQpc));
	g_snap.periodQpc = (std::min)((g_qpcFreq * (lockToCamPeriod ? 250LL : 35LL)) / 1000LL, effPer);
	g_snap.pedMaxD2  = cont ? PoseMaxDistSqInternal((std::max)(dtQpc, g_snap.periodQpc), g_qpcFreq, 4.0f) : 16.0f;
}

void AdvanceVehSnapLocked(const RigidPose &veh, int64_t nowQpc, int64_t perQpc, bool lockToCamPeriod = false, bool forceSnap = false)
{
	const int64_t dtQpc = (g_snap.vehPublishQpc > 0) ? (nowQpc - g_snap.vehPublishQpc) : 0;
	const bool cont = !forceSnap && (g_snap.vehPublishQpc > 0 && dtQpc >= 0 && dtQpc < (g_qpcFreq / 4LL));
	if (cont && dtQpc > 0 && dtQpc < (g_qpcFreq * 80LL) / 1000LL)
		g_emaVehDtQpc = (g_emaVehDtQpc <= 0) ? dtQpc : ((g_emaVehDtQpc * 3LL + dtQpc) / 4LL);
	else if (!cont)
		g_emaVehDtQpc = 0;
	const int64_t curVPer = (g_snap.vehPeriodQpc > 0) ? g_snap.vehPeriodQpc : g_snap.periodQpc;
	const float prevT = (cont && curVPer > 0)
		? (std::clamp)(MapSmoothAlphaPose(static_cast<float>(static_cast<double>(dtQpc) / static_cast<double>(curVPer))), 0.02f, 1.35f)
		: 1.0f;
	if (cont && g_snap.hasVeh && g_snap.hasPrevVeh) InterpRigidPose(g_snap.prevVeh, g_snap.currVeh, prevT, g_snap.prevVeh, g_snap.vehMaxD2);
	else g_snap.prevVeh = (cont && g_snap.hasVeh) ? g_snap.currVeh : veh;
	g_snap.hasPrevVeh = (cont && g_snap.hasVeh); g_snap.currVeh = veh; g_snap.hasVeh = true; g_snap.vehPublishQpc = nowQpc;
	const int64_t basePer = (perQpc > 0) ? perQpc : ((curVPer > 0) ? curVPer : (g_qpcFreq / 100LL));
	const int64_t effPer  = (lockToCamPeriod && perQpc > 0) ? basePer
		: ((perQpc > 0 && g_emaVehDtQpc <= (basePer * 5LL) / 4LL) ? basePer : (std::max)(basePer, g_emaVehDtQpc));
	g_snap.vehPeriodQpc = (std::min)((g_qpcFreq * (lockToCamPeriod ? 250LL : 35LL)) / 1000LL, effPer);
	g_snap.vehMaxD2     = cont ? PoseMaxDistSqInternal((std::max)(dtQpc, g_snap.vehPeriodQpc), g_qpcFreq, 12.0f) : 144.0f;
}

} // namespace

bool RegisterLocalPedSkeleton(const void *clump, const rw::RpHAnimHierarchy *hier,
                              const rw::RwFrame *atomicFrame, const rw::RwMatrix *invBind,
                              uint32_t boneCount, bool localSpace, bool noMats, uint64_t frameId)
{
	if (!clump || !hier || !invBind || boneCount == 0u || boneCount > kMaxLocalLiveBones)
		return false;
	const uint64_t ibHash = HashInvBind(invBind, boneCount);
	const bool changed = (g_reg.clump != clump || g_reg.hier != hier || g_reg.boneCount != boneCount || g_reg.invBindHash != ibHash);
	// Modular/multi-atomic custom skins (e.g. Amazing RP 7-atomic outfits): keep primary body skeleton intact,
	// unless the earlier atomic lacked RightHand bone 24 (e.g. hair/head piece) and this atomic has it!
	if (frameId != 0u && g_reg.lastRegFrameId == frameId && changed) {
		bool promoteBody = false;
		if (g_reg.rHandIdx < 0) {
			__try {
				if (hier->pNodeInfo && hier->numNodes > 0) {
					const uint32_t lim = (std::min)(static_cast<uint32_t>(hier->numNodes), boneCount);
					for (uint32_t i = 0; i < lim; ++i) if (hier->pNodeInfo[i].nodeID == kBoneTagRightHand) { promoteBody = true; break; }
				}
			} __except (EXCEPTION_EXECUTE_HANDLER) { promoteBody = false; }
		}
		if (!promoteBody) return false;
	}
	if (frameId != 0u) g_reg.lastRegFrameId = frameId;
	g_reg.clump = clump; g_reg.hier = hier; g_reg.atomicFrame = atomicFrame;
	g_reg.boneCount = boneCount; g_reg.invBindHash = ibHash; g_reg.localSpace = localSpace; g_reg.noMats = noMats;
	if (changed) {
		memcpy(g_reg.invBind, invBind, boneCount * sizeof(rw::RwMatrix));
		g_reg.rHandIdx = -1;
		__try {
			if (hier->pNodeInfo && hier->numNodes > 0) {
				const uint32_t lim = (std::min)(static_cast<uint32_t>(hier->numNodes), boneCount);
				for (uint32_t i = 0; i < lim; ++i) if (hier->pNodeInfo[i].nodeID == kBoneTagRightHand) { g_reg.rHandIdx = static_cast<int32_t>(i); break; }
			}
		} __except (EXCEPTION_EXECUTE_HANDLER) { g_reg.rHandIdx = -1; }
		g_active.store(false, std::memory_order_relaxed);
		g_reg.hasCapBones = false; g_reg.hasLastRoot = false; g_reg.hasPrevCapRoot = false; g_preSyncedPedArticPending = false;
	}
	const bool wantPrePub = !changed && !g_preSyncedPed && !g_preRenderRejected && mc::sim::IsSubtickEngineActive() && !mc::sim::IsSubtickExiting() && g_active.load(std::memory_order_relaxed);
	const bool wantArtic  = !changed && g_preSyncedPedArticPending && g_snap.boneCount == boneCount;
	RigidPose nodes[kMaxLocalLiveBones];
	RigidPose rootPose{};
	bool sampledNodes = false, sampledRoot = false;
	if (!g_reg.hasCapBones || wantPrePub || wantArtic) {
		__try {
			sampledNodes = SampleHierarchyWorldPoses(g_reg, nodes);
			if (sampledNodes) sampledRoot = SampleFramePose(GetLocalPedRootFrame(), rootPose);
		} __except (EXCEPTION_EXECUTE_HANDLER) { sampledNodes = false; sampledRoot = false; }
	}
	if (sampledNodes) {
		memcpy(g_reg.capBones, nodes, boneCount * sizeof(RigidPose)); g_reg.hasCapBones = true;
		if (sampledRoot) { g_reg.lastRoot = rootPose; g_reg.hasLastRoot = true; }
		if (wantArtic) {
			const uint32_t s = g_seq.load(std::memory_order_relaxed);
			g_seq.store(s + 1u, std::memory_order_release);
			memcpy(g_snap.currNode, nodes, boneCount * sizeof(RigidPose));
			memcpy(g_snap.invBind, g_reg.invBind, boneCount * sizeof(rw::RwMatrix));
			g_seq.store(s + 2u, std::memory_order_release);
			g_preSyncedPedArticPending = false;
		} else if (wantPrePub) {
			int64_t pubQpc = 0, perQpc = 0; ResolvePrePubTime(pubQpc, perQpc);
			const uint32_t s = g_seq.load(std::memory_order_relaxed);
			g_seq.store(s + 1u, std::memory_order_release);
			AdvancePedSnapLocked(nodes, boneCount, pubQpc, perQpc, perQpc > 0);
			g_seq.store(s + 2u, std::memory_order_release);
			g_preSyncedPed = true;
		}
	}
	return true;
}

void BeginLocalLiveMotionFrame(const rw::RwFrame *localVehRoot)
{
	if (g_reg.hasCapBones && g_reg.boneCount > 0u) { memcpy(g_reg.prevCapRootPos, g_reg.capBones[0].pos, 12u); g_reg.hasPrevCapRoot = true; }
	else g_reg.hasPrevCapRoot = false;
	g_mreg.vehRoot = localVehRoot; g_mreg.attachCount = 0; g_mreg.vehCount = 0; g_mreg.hasCapVeh = false; g_reg.hasCapBones = false;
	RefreshLocalVehOccupants(localVehRoot);
	if (localVehRoot) { __try { g_mreg.hasCapVeh = SampleFramePose(localVehRoot, g_mreg.capVeh); } __except (EXCEPTION_EXECUTE_HANDLER) { g_mreg.hasCapVeh = false; } }
	if (!g_preSyncedVeh && !g_preRenderRejected && g_mreg.hasCapVeh && mc::sim::IsSubtickEngineActive() && !mc::sim::IsSubtickExiting() && g_active.load(std::memory_order_relaxed)) {
		int64_t pubQpc = 0, perQpc = 0; ResolvePrePubTime(pubQpc, perQpc);
		const uint32_t s = g_seq.load(std::memory_order_relaxed);
		g_seq.store(s + 1u, std::memory_order_release);
		AdvanceVehSnapLocked(g_mreg.capVeh, pubQpc, perQpc, perQpc > 0);
		g_seq.store(s + 2u, std::memory_order_release);
		g_preSyncedVeh = true;
	}
}

bool SampleLocalPedBonesForFrame(LocalBonePose *outBones, uint32_t &outCount, int32_t &outRHandIdx)
{
	outCount = 0u; outRHandIdx = g_reg.rHandIdx;
	if (!outBones || !g_reg.clump || !g_reg.hier || g_reg.boneCount == 0u || g_reg.boneCount > kMaxLocalLiveBones) return false;
	bool ok = false;
	__try { if (GetLocalPedClump() == g_reg.clump) ok = SampleHierarchyWorldPoses(g_reg, g_reg.capBones); }
	__except (EXCEPTION_EXECUTE_HANDLER) { ok = false; }
	if (!ok) return false;
	g_reg.hasCapBones = true; outCount = g_reg.boneCount;
	for (uint32_t i = 0; i < g_reg.boneCount; ++i) {
		memcpy(outBones[i].pos, g_reg.capBones[i].pos, 12u); memcpy(outBones[i].quat, g_reg.capBones[i].quat, 16u);
	}
	return true;
}

void RecordLocalAttachMotionId(uint32_t motionId, uint32_t boneIdx)
{
	if (motionId == 0u || boneIdx >= kMaxLocalLiveBones || g_mreg.attachCount >= kMaxLocalMotionSlots) return;
	for (uint32_t i = 0; i < g_mreg.attachCount; ++i)
		if (g_mreg.attachIds[i] == motionId) return;
	g_mreg.attachIds[g_mreg.attachCount] = motionId;
	g_mreg.attachBone[g_mreg.attachCount++] = static_cast<uint8_t>(boneIdx);
}

void RecordLocalWeaponMotionId(uint32_t motionId)
{
	if (g_reg.rHandIdx >= 0) RecordLocalAttachMotionId(motionId, static_cast<uint32_t>(g_reg.rHandIdx));
}

void RecordLocalVehicleMotionId(uint32_t motionId)
{
	if (motionId == 0u || g_mreg.vehCount >= kMaxLocalMotionSlots) return;
	for (uint32_t i = 0; i < g_mreg.vehCount; ++i)
		if (g_mreg.vehIds[i] == motionId) return;
	g_mreg.vehIds[g_mreg.vehCount++] = motionId;
}

bool IsLocalVehicleMotionId(uint32_t motionId)
{
	if (motionId == 0u || g_mreg.vehCount == 0u) return false;
	for (uint32_t i = 0; i < g_mreg.vehCount; ++i)
		if (g_mreg.vehIds[i] == motionId) return true;
	return false;
}

void SyncLocalLivePoseFrameSeq(uint32_t frameSeq, int64_t overridePubQpc, int64_t overridePeriodQpc, bool forceSnap)
{
	EnsureQpcFreq();
	g_mreg.frameSeq = frameSeq;
	const bool prePed = g_preSyncedPed, preVeh = g_preSyncedVeh;
	g_preSyncedPed = false; g_preSyncedVeh = false; g_preSyncedPedArticPending = false; g_preRenderRejected = false;
	const bool subAct = mc::sim::IsSubtickEngineActive();
	if (frameSeq == 0u || (!subAct && g_cfg.pedTickHz == 0u)) return;
	RigidPose curNodes[kMaxLocalLiveBones]{};
	bool hasCurNodes = false;
	if (subAct && !prePed && g_reg.clump && g_reg.hier && g_reg.boneCount > 0u && g_reg.boneCount <= kMaxLocalLiveBones) {
		__try { if (GetLocalPedClump() == g_reg.clump) hasCurNodes = SampleHierarchyWorldPoses(g_reg, curNodes); }
		__except (EXCEPTION_EXECUTE_HANDLER) { hasCurNodes = false; }
	}
	const int64_t nowQpc = (overridePubQpc > 0) ? overridePubQpc : QpcNow();
	const uint32_t s = g_seq.load(std::memory_order_relaxed);
	g_seq.store(s + 1u, std::memory_order_release);
	FrameAnchor &anc = g_snap.anchors[frameSeq & (kAnchorSlots - 1u)];
	anc.frameSeq = frameSeq; anc.capQpc = nowQpc; anc.hasAttach = false; anc.attachBoneCount = 0u; anc.attachCount = 0u; anc.hasVeh = false; anc.vehCount = 0u; anc.hasPed = false; anc.pedBoneCount = 0u;
	if (subAct && !prePed && hasCurNodes) AdvancePedSnapLocked(curNodes, g_reg.boneCount, nowQpc, overridePeriodQpc, overridePubQpc > 0 && overridePeriodQpc > 0, forceSnap);
	if (g_reg.hasCapBones && g_reg.boneCount > 0u && g_reg.boneCount <= kMaxLocalLiveBones) {
		anc.hasPed = true; anc.pedBoneCount = static_cast<uint8_t>(g_reg.boneCount);
		for (uint32_t b = 0; b < g_reg.boneCount; ++b) memcpy(anc.capPedBonePos[b], g_reg.capBones[b].pos, 12u);
	}
	if (g_reg.hasCapBones && g_mreg.attachCount > 0u && g_reg.boneCount > 0u) {
		for (uint32_t i = 0; i < g_mreg.attachCount; ++i) {
			const uint8_t b = g_mreg.attachBone[i];
			if (b >= g_reg.boneCount) continue;
			uint32_t gIdx = anc.attachBoneCount;
			for (uint32_t g = 0; g < anc.attachBoneCount; ++g) if (anc.attachBoneIdx[g] == b) { gIdx = g; break; }
			if (gIdx == anc.attachBoneCount) {
				if (anc.attachBoneCount >= kMaxLocalAttachBones) continue;
				anc.attachBoneIdx[gIdx] = b; anc.capAttachBone[gIdx] = g_reg.capBones[b]; ++anc.attachBoneCount;
			}
			anc.attachIds[anc.attachCount] = g_mreg.attachIds[i]; anc.attachGroup[anc.attachCount++] = static_cast<uint8_t>(gIdx);
		}
		if (anc.attachCount > 0u) { anc.hasAttach = true; g_snap.hasWeap = true; AtomicMaxU32(g_stWeapSlotsMax, anc.attachCount); }
		else g_snap.hasWeap = false;
	} else { g_snap.hasWeap = false; }
	if (g_mreg.hasCapVeh && g_mreg.vehCount > 0u) {
		anc.capVeh = g_mreg.capVeh; anc.vehCount = g_mreg.vehCount;
		memcpy(anc.vehIds, g_mreg.vehIds, g_mreg.vehCount * sizeof(uint32_t));
		anc.hasVeh = true;
		if (subAct && !preVeh) AdvanceVehSnapLocked(g_mreg.capVeh, nowQpc, overridePeriodQpc, overridePubQpc > 0 && overridePeriodQpc > 0, forceSnap);
		AtomicMaxU32(g_stVehSlotsMax, g_mreg.vehCount);
	} else { g_snap.hasVeh = false; }
	g_seq.store(s + 2u, std::memory_order_release);
	if (subAct) g_stOrigSyncs.fetch_add(1u, std::memory_order_relaxed);
}

void PublishLocalLivePose(int64_t periodQpc, bool isSubtick, int64_t overridePubQpc, bool isPreRender, bool forceSnap)
{
	EnsureQpcFreq();
	g_preSyncedPed = false; g_preSyncedVeh = false; g_preSyncedPedArticPending = false; g_preRenderRejected = false;
	if (!mc::sim::IsSubtickEngineActive()) {
		g_active.store(false, std::memory_order_release);
		return;
	}
	if (!g_reg.clump || !g_reg.hier || g_reg.boneCount == 0u || g_reg.boneCount > kMaxLocalLiveBones)
		return;

	RigidPose tmpNodes[kMaxLocalLiveBones]{};
	RigidPose tmpVeh{}, tmpRoot{};
	uint32_t  nBones = g_reg.boneCount;
	bool      okPed  = false, okVeh = false, okRoot = false;
	__try {
		if (GetLocalPedClump() == g_reg.clump) {
			okPed = SampleHierarchyWorldPoses(g_reg, tmpNodes);
			if (okPed) okRoot = SampleFramePose(GetLocalPedRootFrame(), tmpRoot);
		}
		if (g_mreg.hasCapVeh && g_mreg.vehRoot && g_mreg.vehCount > 0u) okVeh = SampleFramePose(g_mreg.vehRoot, tmpVeh);
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		okPed = false; okVeh = false; okRoot = false;
	}
	if (!okPed && !okVeh) return;
	if (okRoot) { g_reg.lastRoot = tmpRoot; g_reg.hasLastRoot = true; }

	const int64_t nowQpc = (overridePubQpc > 0) ? overridePubQpc : QpcNow();
	const int64_t usePer = (periodQpc > 0) ? periodQpc : (g_qpcFreq / 100LL);
	const bool camLocked = (overridePubQpc > 0 && periodQpc > 0);
	const uint32_t s = g_seq.load(std::memory_order_relaxed);
	g_seq.store(s + 1u, std::memory_order_release);
	if (okPed) {
		AdvancePedSnapLocked(tmpNodes, nBones, nowQpc, usePer, camLocked, forceSnap);
		g_snap.hasWeap = (g_reg.hasCapBones && g_mreg.attachCount > 0u);
	}
	if (okVeh) AdvanceVehSnapLocked(tmpVeh, nowQpc, usePer, camLocked, forceSnap);
	else g_snap.hasVeh = false;
	g_seq.store(s + 2u, std::memory_order_release);
	if (isPreRender) { g_preSyncedPed = okPed; g_preSyncedVeh = okVeh; }

	if (isSubtick) {
		const bool wasActive = g_active.exchange(true, std::memory_order_release);
		if (!wasActive) g_rtTrackGen.fetch_add(1u, std::memory_order_release);
		g_stSubPubs.fetch_add(1u, std::memory_order_relaxed);
	}
}

void PublishLocalVehPosePreRender(int64_t periodQpc, int64_t pubQpc, bool forceSnap)
{
	EnsureQpcFreq();
	if (periodQpc <= 0 || pubQpc <= 0 || !mc::sim::IsSubtickEngineActive() || mc::sim::IsSubtickExiting() ||
	    !g_active.load(std::memory_order_relaxed) || !g_mreg.hasCapVeh || !g_mreg.vehRoot || g_mreg.vehCount == 0u)
		return;
	RigidPose tmpVeh{}; bool okVeh = false;
	__try {
		if (GetLocalVehRootFrame() == g_mreg.vehRoot) okVeh = SampleFramePose(g_mreg.vehRoot, tmpVeh);
	} __except (EXCEPTION_EXECUTE_HANDLER) { okVeh = false; }
	if (!okVeh) return;
	const uint32_t s = g_seq.load(std::memory_order_relaxed);
	g_seq.store(s + 1u, std::memory_order_release);
	AdvanceVehSnapLocked(tmpVeh, pubQpc, periodQpc, true, forceSnap);
	g_seq.store(s + 2u, std::memory_order_release);
	g_preSyncedVeh = true;
}

void SetLocalPreRenderRejected(bool rejected) { g_preRenderRejected = rejected; }

void PublishLocalPedRootPreRender(int64_t periodQpc, int64_t pubQpc, bool forceSnap)
{
	EnsureQpcFreq();
	if (periodQpc <= 0 || pubQpc <= 0 || !mc::sim::IsSubtickEngineActive() || mc::sim::IsSubtickExiting() ||
	    !g_active.load(std::memory_order_relaxed) || !g_reg.clump || g_reg.boneCount == 0u ||
	    g_reg.boneCount > kMaxLocalLiveBones || !g_reg.hasLastRoot || g_snap.boneCount != g_reg.boneCount)
		return;
	RigidPose newRoot{}; bool okRoot = false;
	__try {
		if (GetLocalPedClump() == g_reg.clump) okRoot = SampleFramePose(GetLocalPedRootFrame(), newRoot);
	} __except (EXCEPTION_EXECUTE_HANDLER) { okRoot = false; }
	if (!okRoot || newRoot.flipped != g_reg.lastRoot.flipped) return;
	const float dpx = newRoot.pos[0] - g_reg.lastRoot.pos[0], dpy = newRoot.pos[1] - g_reg.lastRoot.pos[1], dpz = newRoot.pos[2] - g_reg.lastRoot.pos[2];
	const float rootMaxD2 = PoseMaxDistSqInternal((g_snap.publishQpc > 0 && pubQpc > g_snap.publishQpc) ? (std::max)(pubQpc - g_snap.publishQpc, periodQpc) : periodQpc, g_qpcFreq, 4.0f);
	if (!forceSnap && dpx * dpx + dpy * dpy + dpz * dpz > rootMaxD2) return;
	float dQ[4]{}; QuatMulConjB(newRoot.quat, g_reg.lastRoot.quat, dQ);
	RigidPose tmpNodes[kMaxLocalLiveBones]{};
	const uint32_t nBones = g_reg.boneCount;
	for (uint32_t b = 0; b < nBones; ++b) {
		tmpNodes[b] = g_snap.currNode[b];
		TransformPoseByRootDeltaInternal(g_reg.lastRoot.pos, newRoot.pos, dQ, tmpNodes[b].pos, tmpNodes[b].quat);
	}
	const uint32_t s = g_seq.load(std::memory_order_relaxed);
	g_seq.store(s + 1u, std::memory_order_release);
	AdvancePedSnapLocked(tmpNodes, nBones, pubQpc, periodQpc, true, forceSnap);
	g_seq.store(s + 2u, std::memory_order_release);
	g_reg.lastRoot = newRoot; g_preSyncedPed = true; g_preSyncedPedArticPending = true;
}

void DeactivateLocalLivePose()
{
	g_active.store(false, std::memory_order_release);
	g_rtTrackGen.fetch_add(1u, std::memory_order_release);
	g_preSyncedPed = false; g_preSyncedVeh = false; g_preSyncedPedArticPending = false; g_preRenderRejected = false; g_emaPedDtQpc = 0; g_emaVehDtQpc = 0;
	const uint32_t s = g_seq.load(std::memory_order_relaxed);
	g_seq.store(s + 1u, std::memory_order_release);
	g_snap.publishQpc = 0; g_snap.vehPublishQpc = 0; g_snap.vehPeriodQpc = 0;
	g_snap.hasPrev = false; g_snap.hasPrevVeh = false; g_snap.pedMaxD2 = 16.0f; g_snap.vehMaxD2 = 16.0f;
	g_seq.store(s + 2u, std::memory_order_release);
}

void HandoffLocalLivePoseOnExit(int64_t evalQpc)
{
	EnsureQpcFreq();
	if (g_active.load(std::memory_order_acquire) && g_snap.periodQpc > 0) {
		const int64_t nowQpc = (evalQpc > 0) ? evalQpc : QpcNow();
		auto &mt = MotionTracker::Instance();
		if (g_mreg.hasCapVeh && g_mreg.vehCount > 0u && g_snap.hasVeh &&
		    g_snap.vehPublishQpc > 0 && (nowQpc - g_snap.vehPublishQpc) < (g_qpcFreq / 4LL)) {
			const int64_t vPer = (g_snap.vehPeriodQpc > 0) ? g_snap.vehPeriodQpc : g_snap.periodQpc;
			const float alpha = MapSmoothAlphaPose(static_cast<float>(static_cast<double>(nowQpc - g_snap.vehPublishQpc) / static_cast<double>(vPer)));
			RigidPose disp{};
			if (g_snap.hasPrevVeh) InterpRigidPose(g_snap.prevVeh, g_snap.currVeh, alpha, disp, g_snap.vehMaxD2);
			else disp = g_snap.currVeh;
			const float negD[3] = { disp.pos[0] - g_mreg.capVeh.pos[0], disp.pos[1] - g_mreg.capVeh.pos[1], disp.pos[2] - g_mreg.capVeh.pos[2] };
			float bq[4]{};
			QuatMulConjB(disp.quat, g_mreg.capVeh.quat, bq);
			for (uint32_t i = 0; i < g_mreg.vehCount; ++i)
				mt.OverrideDeltaForExitHandoff(g_mreg.vehIds[i], negD, bq);
		}
		if (g_reg.hasCapBones && g_mreg.attachCount > 0u && g_snap.hasWeap &&
		    g_snap.publishQpc > 0 && (nowQpc - g_snap.publishQpc) < (g_qpcFreq / 5LL)) {
			const float alpha = MapSmoothAlphaPose(static_cast<float>(static_cast<double>(nowQpc - g_snap.publishQpc) / static_cast<double>(g_snap.periodQpc)));
			for (uint32_t i = 0; i < g_mreg.attachCount; ++i) {
				const uint32_t bi = g_mreg.attachBone[i];
				if (bi >= g_snap.boneCount || bi >= g_reg.boneCount) continue;
				RigidPose disp{};
				if (g_snap.hasPrev) InterpRigidPose(g_snap.prevNode[bi], g_snap.currNode[bi], alpha, disp);
				else disp = g_snap.currNode[bi];
				const float negD[3] = { disp.pos[0] - g_reg.capBones[bi].pos[0], disp.pos[1] - g_reg.capBones[bi].pos[1], disp.pos[2] - g_reg.capBones[bi].pos[2] };
				float bq[4]{}; QuatMulConjB(disp.quat, g_reg.capBones[bi].quat, bq);
				mt.OverrideDeltaForExitHandoff(g_mreg.attachIds[i], negD, bq);
			}
		}
	}
	DeactivateLocalLivePose();
}

void ResetLocalLivePose()
{
	g_active.store(false, std::memory_order_relaxed);
	g_rtTrackGen.fetch_add(1u, std::memory_order_release);
	g_preSyncedPed = false; g_preSyncedVeh = false; g_preSyncedPedArticPending = false; g_preRenderRejected = false;
	g_reg.clump = nullptr; g_reg.hier = nullptr; g_reg.boneCount = 0; g_reg.hasCapBones = false; g_reg.hasLastRoot = false; g_reg.hasPrevCapRoot = false;
	g_mreg.vehRoot = nullptr; g_mreg.hasCapVeh = false; g_mreg.attachCount = 0; g_mreg.vehCount = 0;
	RefreshLocalVehOccupants(nullptr);
	const uint32_t s = g_seq.load(std::memory_order_relaxed);
	g_seq.store(s + 1u, std::memory_order_release);
	g_snap.boneCount = 0; g_snap.publishQpc = 0; g_snap.vehPublishQpc = 0; g_snap.hasPrev = false; g_snap.hasWeap = false; g_snap.hasVeh = false;
	for (auto &a : g_snap.anchors) { a.frameSeq = 0; a.hasAttach = false; a.hasVeh = false; a.hasPed = false; a.pedBoneCount = 0u; }
	g_seq.store(s + 2u, std::memory_order_release);
}

bool ReadRtLocalPedRootPos(float outPos[3], int64_t nowQpc)
{
	if (!outPos || !HasLocalLivePose()) return false;
	EnsureQpcFreq();
	if (!LatchRtSnap(nowQpc)) return false;
	const int64_t pubQpc = g_rtSnap.publishQpc, perQpc = g_rtSnap.periodQpc;
	if (g_rtSnap.boneCount == 0u || pubQpc <= 0 || (nowQpc - pubQpc) > (g_qpcFreq * 250LL) / 1000LL) return false;
	const float alpha = (!mc::input::Camera1000Hz::Instance().LastRtSnapped() && g_rtSnap.hasPrev && perQpc > 0)
		? MapSmoothAlphaPose(static_cast<float>(static_cast<double>(nowQpc - pubQpc) / static_cast<double>(perQpc)))
		: 1.0f;
	RigidPose interp{};
	if (g_rtSnap.hasPrev && fabsf(alpha - 1.0f) > 1e-4f) InterpRigidPose(g_rtSnap.prevNode[0], g_rtSnap.currNode[0], alpha, interp, g_rtSnap.pedMaxD2);
	else interp = g_rtSnap.currNode[0];
	outPos[0] = interp.pos[0]; outPos[1] = interp.pos[1]; outPos[2] = interp.pos[2];
	return true;
}

bool ReadRtLocalVehRootPos(float outPos[3], int64_t nowQpc)
{
	if (!outPos || !HasLocalLivePose()) return false;
	EnsureQpcFreq();
	if (!LatchRtSnap(nowQpc) || !g_rtSnap.hasVeh) return false;
	const int64_t pubQpc = g_rtSnap.vehPublishQpc, perQpc = (g_rtSnap.vehPeriodQpc > 0) ? g_rtSnap.vehPeriodQpc : g_rtSnap.periodQpc;
	if (pubQpc <= 0 || (nowQpc - pubQpc) > (g_qpcFreq * 250LL) / 1000LL) return false;
	const float alpha = (!mc::input::Camera1000Hz::Instance().LastRtSnapped() && g_rtSnap.hasPrevVeh && perQpc > 0) ? MapSmoothAlphaPose(static_cast<float>(static_cast<double>(nowQpc - pubQpc) / static_cast<double>(perQpc))) : 1.0f;
	RigidPose interp{};
	if (g_rtSnap.hasPrevVeh && fabsf(alpha - 1.0f) > 1e-4f) InterpRigidPose(g_rtSnap.prevVeh, g_rtSnap.currVeh, alpha, interp, g_rtSnap.vehMaxD2);
	else interp = g_rtSnap.currVeh;
	outPos[0] = interp.pos[0]; outPos[1] = interp.pos[1]; outPos[2] = interp.pos[2];
	return true;
}

bool HasLocalLivePose() { return mc::sim::IsSubtickEngineActive() && g_active.load(std::memory_order_acquire); }
void BeginRtLocalLivePoseFrame(int64_t evalQpc)
{
	if (evalQpc > 0 && g_rtSnapValid && g_rtSnapEvalQpc == evalQpc && g_rtSnapGen == g_rtTrackGen.load(std::memory_order_acquire)) return;
	++g_rtFrameId;
}
void LatchRtLocalLivePose(int64_t nowQpc) { ++g_rtFrameId; LatchRtSnap(nowQpc); }

bool ReadLocalPedLivePose(float *outBones3x4, uint32_t &outBoneCount, int64_t nowQpc)
{
	if (!outBones3x4 || !HasLocalLivePose()) return false;
	EnsureQpcFreq();
	if (!LatchRtSnap(nowQpc)) {
		g_stPedMiss.fetch_add(1u, std::memory_order_relaxed);
		return false;
	}
	const uint32_t nBones   = g_rtSnap.boneCount;
	const int32_t  rHandIdx = g_rtSnap.rHandIdx;
	const int64_t  pubQpc   = g_rtSnap.publishQpc;
	const int64_t  perQpc   = g_rtSnap.periodQpc;
	const bool     hasPrev  = g_rtSnap.hasPrev;
	if (nBones == 0u || nBones > kMaxLocalLiveBones || pubQpc <= 0 || (nowQpc - pubQpc) > (g_qpcFreq * 250LL) / 1000LL)
		return false;
	const float ageMs = static_cast<float>(static_cast<double>(nowQpc - pubQpc) * 1000.0 / static_cast<double>(g_qpcFreq));
	const float alpha = (!mc::input::Camera1000Hz::Instance().LastRtSnapped() && hasPrev && perQpc > 0)
		? MapSmoothAlphaPose(static_cast<float>(static_cast<double>(nowQpc - pubQpc) / static_cast<double>(perQpc)))
		: 1.0f;
	const bool dbg = mc::IsDebugSessionActive();
	const uint32_t curGen = g_rtTrackGen.load(std::memory_order_acquire);
	const bool boneCont = dbg && (g_rtBoneGen == curGen) && (g_rtBonePrevCnt == nBones) &&
	                      (g_rtBonePrevQpc > 0) && ((nowQpc - g_rtBonePrevQpc) <= (g_qpcFreq / 20LL));
	if (dbg) {
		AtomicMaxU32(g_stPedMaxStaleTenthMs, static_cast<uint32_t>(ageMs > 0.0f ? ageMs * 10.0f : 0.0f));
		if (alpha > 1.001f) g_stPedExtrapCnt.fetch_add(1u, std::memory_order_relaxed);
		if (!boneCont) { g_rtBoneGen = curGen; g_rtBonePrevCnt = nBones; memset(g_rtBoneHasDq, 0, sizeof(g_rtBoneHasDq)); }
	}
	const bool aimLock = mc::input::Camera1000Hz::Instance().IsRtLocalAiming();
	const float tArt = (std::min)(alpha, 1.0f);
	float rootEx[3]{};
	if (hasPrev) EvalRootShift(g_rtSnap.prevNode[0], g_rtSnap.currNode[0], aimLock ? (alpha - 1.0f) : ((alpha > 1.0f) ? (alpha - 1.0f) : 0.0f), rootEx, g_rtSnap.pedMaxD2);
	float maxBDeg = 0.0f; uint8_t worstB = 0u; bool anyBRev = false, anyBFlip = false;
	for (uint32_t b = 0; b < nBones; ++b) {
		RigidPose interp{};
		if (!aimLock && hasPrev && fabsf(tArt - 1.0f) > 1e-4f) InterpRigidPose(g_rtSnap.prevNode[b], g_rtSnap.currNode[b], tArt, interp, g_rtSnap.pedMaxD2);
		else interp = g_rtSnap.currNode[b];
		interp.pos[0] += rootEx[0]; interp.pos[1] += rootEx[1]; interp.pos[2] += rootEx[2];
		if (b == 0u) TrackPoseRt(g_rtTrkPed, interp.pos, nullptr, nowQpc, 0u, alpha, ageMs, 0.0f, g_stPedMaxJumpMm, &g_stPedPosRev, nullptr, nullptr);
		if (rHandIdx >= 0 && b == static_cast<uint32_t>(rHandIdx) && dbg && g_rtLastWeapQpc == nowQpc) {
			const float hx = interp.pos[0] - g_rtLastWeapPos[0], hy = interp.pos[1] - g_rtLastWeapPos[1], hz = interp.pos[2] - g_rtLastWeapPos[2];
			const float handDriftCm = sqrtf(hx * hx + hy * hy + hz * hz) * 100.0f;
			if (handDriftCm < 5000.0f) {
				AtomicMaxU32(g_stWeapHandDriftMm, static_cast<uint32_t>(handDriftCm * 10.0f));
				if (handDriftCm >= 2.0f) mc::DebugSessionRecordPoseGlitch(2u, 0.0f, alpha, ageMs, 0.0f, 0.0f, 0u, false, false, handDriftCm);
			}
		}
		if (dbg) {
			if (hasPrev && g_rtSnap.prevNode[b].flipped != g_rtSnap.currNode[b].flipped) { anyBFlip = true; worstB = static_cast<uint8_t>(b); }
			if (boneCont) {
				float dq[3]{}, bDeg = 0.0f;
				QuatDeltaVecDeg(interp.quat, g_rtBonePrevQ[b], dq, bDeg);
				if (bDeg > maxBDeg) { maxBDeg = bDeg; worstB = static_cast<uint8_t>(b); }
				if (g_rtBoneHasDq[b] && bDeg > 4.0f) {
					const float l1 = sqrtf(dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2]);
					const float l0 = sqrtf(g_rtBonePrevDq[b][0] * g_rtBonePrevDq[b][0] + g_rtBonePrevDq[b][1] * g_rtBonePrevDq[b][1] + g_rtBonePrevDq[b][2] * g_rtBonePrevDq[b][2]);
					if (l1 > 0.02f && l0 > 0.02f && (dq[0] * g_rtBonePrevDq[b][0] + dq[1] * g_rtBonePrevDq[b][1] + dq[2] * g_rtBonePrevDq[b][2]) / (l1 * l0) < -0.5f)
						{ anyBRev = true; worstB = static_cast<uint8_t>(b); }
				}
				if (bDeg > 0.5f) { g_rtBonePrevDq[b][0] = dq[0]; g_rtBonePrevDq[b][1] = dq[1]; g_rtBonePrevDq[b][2] = dq[2]; g_rtBoneHasDq[b] = true; }
			}
			memcpy(g_rtBonePrevQ[b], interp.quat, 16u);
		}
		rw::RwMatrix nodeM{}, skinM{};
		RigidPoseToMatrix(interp, nodeM);
		MulRwMatrix(g_rtSnap.invBind[b], nodeM, skinM);
		StoreBoneTransposed3x4(skinM, &outBones3x4[b * 12u]);
	}
	if (dbg) {
		if (maxBDeg > 0.0f) AtomicMaxU32(g_stPedMaxBoneTenthDeg, static_cast<uint32_t>(maxBDeg * 10.0f));
		if (maxBDeg >= 8.0f) g_stPedBoneJumpGe8.fetch_add(1u, std::memory_order_relaxed);
		if (anyBRev) g_stPedBoneRev.fetch_add(1u, std::memory_order_relaxed);
		if (anyBFlip) g_stPedFlipSnaps.fetch_add(1u, std::memory_order_relaxed);
		if (boneCont && (maxBDeg >= 8.0f || anyBRev || anyBFlip)) {
			const float dtMs = static_cast<float>(static_cast<double>(nowQpc - g_rtBonePrevQpc) * 1000.0 / static_cast<double>(g_qpcFreq));
			mc::DebugSessionRecordPoseGlitch(1u, dtMs, alpha, ageMs, 0.0f, maxBDeg, worstB, anyBRev, anyBFlip, 0.0f);
		}
		g_rtBonePrevQpc = nowQpc;
	}
	outBoneCount = nBones;
	g_stPedHits.fetch_add(1u, std::memory_order_relaxed);
	return true;
}

bool ReadLocalAttachLiveDeltas(uint32_t frameSeq, LiveAttachBatch &outBatch, int64_t nowQpc)
{
	outBatch.boneCount = 0u; outBatch.idCount = 0u;
	if (frameSeq == 0u || !HasLocalLivePose()) return false;
	EnsureQpcFreq();
	if (!LatchRtSnap(nowQpc)) return false;
	const FrameAnchor &anc = g_rtSnap.anchors[frameSeq & (kAnchorSlots - 1u)];
	if (anc.frameSeq != frameSeq) { if (g_rtSnap.hasWeap) g_stWeapSeqMiss.fetch_add(1u, std::memory_order_relaxed); return false; }
	if (!g_rtSnap.hasWeap || !anc.hasAttach || anc.attachBoneCount == 0u || anc.attachBoneCount > kMaxLocalAttachBones ||
	    anc.attachCount == 0u || anc.attachCount > kMaxLocalMotionSlots) return false;
	const int64_t pubQpc = g_rtSnap.publishQpc, perQpc = g_rtSnap.periodQpc;
	if (pubQpc <= 0 || (nowQpc - pubQpc) > (g_qpcFreq * 250LL) / 1000LL) return false;
	const float alpha = (!mc::input::Camera1000Hz::Instance().LastRtSnapped() && g_rtSnap.hasPrev && perQpc > 0)
		? MapSmoothAlphaPose(static_cast<float>(static_cast<double>(nowQpc - pubQpc) / static_cast<double>(perQpc))) : 1.0f;
	const bool aimLock = mc::input::Camera1000Hz::Instance().IsRtLocalAiming();
	const float tArt = (std::min)(alpha, 1.0f);
	float rootEx[3]{};
	if (g_rtSnap.hasPrev) EvalRootShift(g_rtSnap.prevNode[0], g_rtSnap.currNode[0], aimLock ? (alpha - 1.0f) : ((alpha > 1.0f) ? (alpha - 1.0f) : 0.0f), rootEx, g_rtSnap.pedMaxD2);
	const float ageMs = static_cast<float>(static_cast<double>(nowQpc - pubQpc) * 1000.0 / static_cast<double>(g_qpcFreq));
	for (uint32_t g = 0; g < anc.attachBoneCount; ++g) {
		const uint32_t bi = anc.attachBoneIdx[g];
		if (bi >= g_rtSnap.boneCount) { outBatch.deltas[g] = { {}, {}, { 0, 0, 0, 1 } }; continue; }
		RigidPose live{};
		if (!aimLock && g_rtSnap.hasPrev && fabsf(tArt - 1.0f) > 1e-4f) InterpRigidPose(g_rtSnap.prevNode[bi], g_rtSnap.currNode[bi], tArt, live, g_rtSnap.pedMaxD2);
		else live = g_rtSnap.currNode[bi];
		live.pos[0] += rootEx[0]; live.pos[1] += rootEx[1]; live.pos[2] += rootEx[2];
		if (g_rtSnap.rHandIdx >= 0 && bi == static_cast<uint32_t>(g_rtSnap.rHandIdx)) {
			g_rtLastWeapPos[0] = live.pos[0]; g_rtLastWeapPos[1] = live.pos[1]; g_rtLastWeapPos[2] = live.pos[2]; g_rtLastWeapQpc = nowQpc;
			TrackPoseRt(g_rtTrkWeap, live.pos, live.quat, nowQpc, 2u, alpha, ageMs, 0.0f, g_stWeapMaxJumpMm, &g_stWeapPosRev, nullptr, &g_stWeapMaxAngTenthDeg);
		}
		const RigidPose &cap = anc.capAttachBone[g];
		LiveRigidDelta &d = outBatch.deltas[g];
		d.pivot[0] = cap.pos[0]; d.pivot[1] = cap.pos[1]; d.pivot[2] = cap.pos[2];
		d.deltaPos[0] = live.pos[0] - cap.pos[0]; d.deltaPos[1] = live.pos[1] - cap.pos[1]; d.deltaPos[2] = live.pos[2] - cap.pos[2];
		QuatMulConjB(live.quat, cap.quat, d.deltaQuat);
	}
	outBatch.boneCount = anc.attachBoneCount; outBatch.idCount = anc.attachCount;
	memcpy(outBatch.ids, anc.attachIds, anc.attachCount * sizeof(uint32_t));
	memcpy(outBatch.groupOfId, anc.attachGroup, anc.attachCount);
	g_stWeapHits.fetch_add(1u, std::memory_order_relaxed);
	return true;
}

bool EvalRtVehDelta(uint32_t frameSeq, LiveRigidDelta &outDelta, int64_t nowQpc, uint32_t *outIds, uint32_t *outCount)
{
	if (frameSeq == 0u || !HasLocalLivePose()) return false;
	EnsureQpcFreq();
	if (!LatchRtSnap(nowQpc)) return false;
	const FrameAnchor &anc = g_rtSnap.anchors[frameSeq & (kAnchorSlots - 1u)];
	if (anc.frameSeq != frameSeq) { if (outIds && g_rtSnap.hasVeh) g_stVehSeqMiss.fetch_add(1u, std::memory_order_relaxed); return false; }
	const int64_t pubQpc = g_rtSnap.vehPublishQpc, perQpc = (g_rtSnap.vehPeriodQpc > 0) ? g_rtSnap.vehPeriodQpc : g_rtSnap.periodQpc;
	if (!g_rtSnap.hasVeh || !anc.hasVeh || anc.vehCount == 0u || anc.vehCount > kMaxLocalMotionSlots || pubQpc <= 0 || (nowQpc - pubQpc) > (g_qpcFreq * 250LL) / 1000LL || mc::input::Camera1000Hz::Instance().LastRtSnapFallback()) return false;
	const float alpha = (!mc::input::Camera1000Hz::Instance().LastRtSnapped() && g_rtSnap.hasPrevVeh && perQpc > 0) ? MapSmoothAlphaPose(static_cast<float>(static_cast<double>(nowQpc - pubQpc) / static_cast<double>(perQpc))) : 1.0f;
	RigidPose live{};
	if (g_rtSnap.hasPrevVeh && fabsf(alpha - 1.0f) > 1e-4f) InterpRigidPose(g_rtSnap.prevVeh, g_rtSnap.currVeh, alpha, live, g_rtSnap.vehMaxD2);
	else live = g_rtSnap.currVeh;
	if (outIds && outCount) {
		const float ageMs = static_cast<float>(static_cast<double>(nowQpc - pubQpc) * 1000.0 / static_cast<double>(g_qpcFreq));
		TrackPoseRt(g_rtTrkVeh, live.pos, live.quat, nowQpc, 3u, alpha, ageMs, 0.0f, g_stVehMaxJumpMm, &g_stVehPosRev, &g_stVehAngRev, &g_stVehMaxAngTenthDeg);
		memcpy(outIds, anc.vehIds, anc.vehCount * sizeof(uint32_t));
		*outCount = anc.vehCount; g_stVehHits.fetch_add(1u, std::memory_order_relaxed);
	}
	outDelta.pivot[0] = anc.capVeh.pos[0]; outDelta.pivot[1] = anc.capVeh.pos[1]; outDelta.pivot[2] = anc.capVeh.pos[2];
	outDelta.deltaPos[0] = live.pos[0] - anc.capVeh.pos[0]; outDelta.deltaPos[1] = live.pos[1] - anc.capVeh.pos[1]; outDelta.deltaPos[2] = live.pos[2] - anc.capVeh.pos[2];
	QuatMulConjB(live.quat, anc.capVeh.quat, outDelta.deltaQuat);
	return true;
}

bool ReadLocalVehicleLiveDelta(uint32_t frameSeq, uint32_t *outIds, uint32_t &outCount, LiveRigidDelta &outDelta, int64_t nowQpc) { return outIds && EvalRtVehDelta(frameSeq, outDelta, nowQpc, outIds, &outCount); }
bool ReadLocalVehicleLiveDeltaOnly(uint32_t frameSeq, LiveRigidDelta &outDelta, int64_t nowQpc) { return EvalRtVehDelta(frameSeq, outDelta, nowQpc, nullptr, nullptr); }

bool MatchLocalPedSimPoint(const float worldPos[3], bool hasPrev, const float prevWorld[3], uint8_t &outBoneIdx)
{
	if (!g_reg.hasCapBones || g_reg.boneCount == 0u || g_reg.boneCount > kMaxLocalLiveBones) return false;
	float capPos[kMaxLocalLiveBones][3]{};
	for (uint32_t b = 0; b < g_reg.boneCount; ++b) memcpy(capPos[b], g_reg.capBones[b].pos, 12u);
	return MatchLocalPedPointInternal(capPos, g_reg.boneCount, g_reg.hasPrevCapRoot, g_reg.prevCapRootPos, worldPos, hasPrev, prevWorld, outBoneIdx);
}

bool ReadLocalPedLiveBoneDeltaOnly(uint32_t frameSeq, uint32_t boneIdx, float outDeltaPos[3], int64_t nowQpc)
{
	if (frameSeq == 0u || !outDeltaPos || !HasLocalLivePose()) return false;
	EnsureQpcFreq();
	if (!LatchRtSnap(nowQpc)) return false;
	const FrameAnchor &anc = g_rtSnap.anchors[frameSeq & (kAnchorSlots - 1u)];
	if (anc.frameSeq != frameSeq || !anc.hasPed || anc.pedBoneCount == 0u || g_rtSnap.boneCount == 0u) return false;
	const int64_t pubQpc = g_rtSnap.publishQpc, perQpc = g_rtSnap.periodQpc;
	if (pubQpc <= 0 || (nowQpc - pubQpc) > (g_qpcFreq * 250LL) / 1000LL) return false;
	const float alpha = (!mc::input::Camera1000Hz::Instance().LastRtSnapped() && g_rtSnap.hasPrev && perQpc > 0)
		? MapSmoothAlphaPose(static_cast<float>(static_cast<double>(nowQpc - pubQpc) / static_cast<double>(perQpc))) : 1.0f;
	const bool aimLock = mc::input::Camera1000Hz::Instance().IsRtLocalAiming();
	const float tArt = (std::min)(alpha, 1.0f);
	float rootEx[3]{};
	if (g_rtSnap.hasPrev) EvalRootShift(g_rtSnap.prevNode[0], g_rtSnap.currNode[0], aimLock ? (alpha - 1.0f) : ((alpha > 1.0f) ? (alpha - 1.0f) : 0.0f), rootEx, g_rtSnap.pedMaxD2);
	const uint32_t bi = (boneIdx < g_rtSnap.boneCount && boneIdx < anc.pedBoneCount) ? boneIdx : 0u;
	RigidPose live{};
	if (!aimLock && g_rtSnap.hasPrev && fabsf(tArt - 1.0f) > 1e-4f) InterpRigidPose(g_rtSnap.prevNode[bi], g_rtSnap.currNode[bi], tArt, live, g_rtSnap.pedMaxD2);
	else live = g_rtSnap.currNode[bi];
	const float dx = (live.pos[0] + rootEx[0]) - anc.capPedBonePos[bi][0];
	const float dy = (live.pos[1] + rootEx[1]) - anc.capPedBonePos[bi][1];
	const float dz = (live.pos[2] + rootEx[2]) - anc.capPedBonePos[bi][2];
	const float capD2 = (anc.capQpc > 0 && nowQpc > anc.capQpc) ? PoseMaxDistSqInternal(nowQpc - anc.capQpc, g_qpcFreq, 4.0f) : g_rtSnap.pedMaxD2;
	if (dx * dx + dy * dy + dz * dz > (std::max)(capD2, g_rtSnap.pedMaxD2)) return false;
	outDeltaPos[0] = dx; outDeltaPos[1] = dy; outDeltaPos[2] = dz;
	return true;
}

void ResetLocalLivePoseStats()
{
	g_rtTrackGen.fetch_add(1u, std::memory_order_release);
	std::atomic<uint32_t> *const st[] = {
		&g_stOrigSyncs, &g_stSubPubs, &g_stPedHits, &g_stPedMiss, &g_stVehHits, &g_stVehSeqMiss, &g_stVehSlotsMax, &g_stWeapHits, &g_stWeapSeqMiss,
		&g_stWeapSlotsMax, &g_stPedMaxJumpMm, &g_stVehMaxJumpMm, &g_stWeapMaxJumpMm, &g_stPedPosRev, &g_stPedJumpGe3, &g_stPedMaxBoneTenthDeg, &g_stPedBoneRev,
		&g_stPedBoneJumpGe8, &g_stPedFlipSnaps, &g_stPedMaxStaleTenthMs, &g_stPedExtrapCnt, &g_stWeapPosRev, &g_stWeapMaxAngTenthDeg, &g_stWeapHandDriftMm,
		&g_stVehPosRev, &g_stVehAngRev, &g_stVehMaxAngTenthDeg
	};
	for (auto *a : st) a->store(0u, std::memory_order_relaxed);
}

LocalLivePoseStats ReadLocalLivePoseStats()
{
	auto ld = [](const std::atomic<uint32_t> &a) { return a.load(std::memory_order_relaxed); };
	auto ld10 = [&](const std::atomic<uint32_t> &a) { return static_cast<float>(ld(a)) * 0.1f; };
	LocalLivePoseStats s{};
	s.origSyncs = ld(g_stOrigSyncs); s.subPublishes = ld(g_stSubPubs); s.pedHits = ld(g_stPedHits); s.pedMisses = ld(g_stPedMiss);
	s.vehHits = ld(g_stVehHits); s.vehSeqMisses = ld(g_stVehSeqMiss); s.vehSlotsMax = ld(g_stVehSlotsMax); s.weapHits = ld(g_stWeapHits);
	s.weapSeqMisses = ld(g_stWeapSeqMiss); s.weapSlotsMax = ld(g_stWeapSlotsMax); s.pedMaxJumpCm = ld10(g_stPedMaxJumpMm); s.vehMaxJumpCm = ld10(g_stVehMaxJumpMm);
	s.weapMaxJumpCm = ld10(g_stWeapMaxJumpMm); s.pedPosRev = ld(g_stPedPosRev); s.pedJumpGe3cm = ld(g_stPedJumpGe3); s.pedMaxBoneDeg = ld10(g_stPedMaxBoneTenthDeg);
	s.pedBoneRev = ld(g_stPedBoneRev); s.pedBoneJumpGe8 = ld(g_stPedBoneJumpGe8); s.pedFlipSnaps = ld(g_stPedFlipSnaps); s.pedMaxStaleMs = ld10(g_stPedMaxStaleTenthMs);
	s.pedExtrapCnt = ld(g_stPedExtrapCnt); s.weapPosRev = ld(g_stWeapPosRev); s.weapMaxAngDeg = ld10(g_stWeapMaxAngTenthDeg);
	s.weapHandMaxDriftCm = ld10(g_stWeapHandDriftMm); s.vehPosRev = ld(g_stVehPosRev); s.vehAngRev = ld(g_stVehAngRev); s.vehMaxAngDeg = ld10(g_stVehMaxAngTenthDeg);
	return s;
}

} // namespace mc::retained
