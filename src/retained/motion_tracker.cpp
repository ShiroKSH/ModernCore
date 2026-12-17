// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "motion_tracker.h"
#include "local_live_pose.h"
#include "ped_attach_lock.h"
#include "../input/camera_1000hz.h"
#include "../core/config.h"
#include "../core/debug_session.h"
#include "../core/gta_addrs.h"
#include "../gfx/d3d11_device9.h"

#include <math.h>
#include <string.h>
#include <windows.h>

namespace mc::retained {

namespace {

using FrameGetLtmFn = rw::RwMatrix *(__cdecl *)(rw::RwFrame *);

void Vec3Norm(float v[3])
{
	const float l = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
	if (l > 1e-6f) { const float inv = 1.0f / l; v[0] *= inv; v[1] *= inv; v[2] *= inv; }
}

void BasisToQuatMt(const float c0[3], const float c1[3], const float c2[3], float q[4])
{
	const float m00 = c0[0], m01 = c1[0], m02 = c2[0];
	const float m10 = c0[1], m11 = c1[1], m12 = c2[1];
	const float m20 = c0[2], m21 = c1[2], m22 = c2[2];
	const float tr = m00 + m11 + m22;
	if (tr > 0.0f) {
		const float s = sqrtf(tr + 1.0f) * 2.0f;
		q[3] = 0.25f * s; q[0] = (m21 - m12) / s; q[1] = (m02 - m20) / s; q[2] = (m10 - m01) / s;
	} else if (m00 > m11 && m00 > m22) {
		const float s = sqrtf(1.0f + m00 - m11 - m22) * 2.0f;
		q[3] = (m21 - m12) / s; q[0] = 0.25f * s; q[1] = (m01 + m10) / s; q[2] = (m02 + m20) / s;
	} else if (m11 > m22) {
		const float s = sqrtf(1.0f + m11 - m00 - m22) * 2.0f;
		q[3] = (m02 - m20) / s; q[0] = (m01 + m10) / s; q[1] = 0.25f * s; q[2] = (m12 + m21) / s;
	} else {
		const float s = sqrtf(1.0f + m22 - m00 - m11) * 2.0f;
		q[3] = (m10 - m01) / s; q[0] = (m02 + m20) / s; q[1] = (m12 + m21) / s; q[2] = 0.25f * s;
	}
	const float n = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
	if (n > 1e-6f) { const float inv = 1.0f / n; q[0] *= inv; q[1] *= inv; q[2] *= inv; q[3] *= inv; }
	else { q[0] = q[1] = q[2] = 0.0f; q[3] = 1.0f; }
}

void QuatMulConjB(const float a[4], const float b[4], float out[4])
{
	// a * conj(b), where conj(b) = (-bx, -by, -bz, bw)
	const float bx = -b[0], by = -b[1], bz = -b[2], bw = b[3];
	out[0] = a[3] * bx + a[0] * bw + a[1] * bz - a[2] * by;
	out[1] = a[3] * by - a[0] * bz + a[1] * bw + a[2] * bx;
	out[2] = a[3] * bz + a[0] * by - a[1] * bx + a[2] * bw;
	out[3] = a[3] * bw - a[0] * bx - a[1] * by - a[2] * bz;
	if (out[3] < 0.0f) { out[0] = -out[0]; out[1] = -out[1]; out[2] = -out[2]; out[3] = -out[3]; }
	const float n = sqrtf(out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]);
	if (n > 1e-6f) { const float inv = 1.0f / n; out[0] *= inv; out[1] *= inv; out[2] *= inv; out[3] *= inv; }
	else { out[0] = out[1] = out[2] = 0.0f; out[3] = 1.0f; }
}

void QuatMulMt(const float a[4], const float b[4], float out[4])
{
	out[0] = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
	out[1] = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
	out[2] = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
	out[3] = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
	if (out[3] < 0.0f) { out[0] = -out[0]; out[1] = -out[1]; out[2] = -out[2]; out[3] = -out[3]; }
	const float n = sqrtf(out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]);
	if (n > 1e-6f) { const float inv = 1.0f / n; out[0] *= inv; out[1] *= inv; out[2] *= inv; out[3] *= inv; }
	else { out[0] = out[1] = out[2] = 0.0f; out[3] = 1.0f; }
}

void QuatRotVecMt(const float q[4], const float v[3], float out[3])
{
	const float tx = 2.0f * (q[1] * v[2] - q[2] * v[1]);
	const float ty = 2.0f * (q[2] * v[0] - q[0] * v[2]);
	const float tz = 2.0f * (q[0] * v[1] - q[1] * v[0]);
	out[0] = v[0] + q[3] * tx + (q[1] * tz - q[2] * ty);
	out[1] = v[1] + q[3] * ty + (q[2] * tx - q[0] * tz);
	out[2] = v[2] + q[3] * tz + (q[0] * ty - q[1] * tx);
}

void QuatMulConjAMt(const float a[4], const float b[4], float out[4])
{
	const float ca[4] = { -a[0], -a[1], -a[2], a[3] };
	QuatMulMt(ca, b, out);
}

inline void OrthonormalizeBasisMt(float c0[3], float c1[3], float c2[3], bool &outFlipped)
{
	Vec3Norm(c0); Vec3Norm(c1); Vec3Norm(c2);
	const float det = c0[0] * (c1[1] * c2[2] - c1[2] * c2[1])
	                - c0[1] * (c1[0] * c2[2] - c1[2] * c2[0])
	                + c0[2] * (c1[0] * c2[1] - c1[1] * c2[0]);
	outFlipped = (det < 0.0f);
	if (outFlipped) { c0[0] = -c0[0]; c0[1] = -c0[1]; c0[2] = -c0[2]; }
	// Gram-Schmidt orthonormalization eliminates shear on non-uniformly scaled attachments.
	const float d01 = c0[0] * c1[0] + c0[1] * c1[1] + c0[2] * c1[2];
	c1[0] -= d01 * c0[0]; c1[1] -= d01 * c0[1]; c1[2] -= d01 * c0[2]; Vec3Norm(c1);
	c2[0] = c0[1] * c1[2] - c0[2] * c1[1]; c2[1] = c0[2] * c1[0] - c0[0] * c1[2]; c2[2] = c0[0] * c1[1] - c0[1] * c1[0];
}

bool ReadFrameLtmSeh(rw::RwFrame *targetFr, uintptr_t &outKey, float outPos[3], float outQuat[4], bool &outFlipped)
{
	__try {
		if (!targetFr || reinterpret_cast<uintptr_t>(targetFr) < 0x10000u) return false;
		outKey = reinterpret_cast<uintptr_t>(targetFr);
		auto fnGetLtm = reinterpret_cast<FrameGetLtmFn>(gta::kRwFrameGetLtm);
		const rw::RwMatrix *ltm = fnGetLtm(targetFr);
		if (!ltm || !isfinite(ltm->pos.x) || !isfinite(ltm->pos.y) || !isfinite(ltm->pos.z))
			return false;
		float c0[3] = { ltm->right.x, ltm->right.y, ltm->right.z };
		float c1[3] = { ltm->up.x,    ltm->up.y,    ltm->up.z };
		float c2[3] = { ltm->at.x,    ltm->at.y,    ltm->at.z };
		OrthonormalizeBasisMt(c0, c1, c2, outFlipped);
		BasisToQuatMt(c0, c1, c2, outQuat);
		outPos[0] = ltm->pos.x; outPos[1] = ltm->pos.y; outPos[2] = ltm->pos.z;
		return true;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return false;
	}
}

rw::RwFrame *ResolveAtomicFrameSeh(const rw::RpAtomic *atomic, bool useRootFrame)
{
	__try {
		if (!atomic || !atomic->object.object.parent) return nullptr;
		auto *fr = static_cast<rw::RwFrame *>(atomic->object.object.parent);
		if (reinterpret_cast<uintptr_t>(fr) < 0x10000u) return nullptr;
		if (useRootFrame && fr->root && reinterpret_cast<uintptr_t>(fr->root) >= 0x10000u)
			return fr->root;
		return fr;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return nullptr;
	}
}

rw::RwFrame *GetParentFrameSeh(rw::RwFrame *fr)
{
	__try {
		if (!fr || reinterpret_cast<uintptr_t>(fr) < 0x10000u) return nullptr;
		if (fr->root && fr == fr->root) return nullptr;
		auto *p = static_cast<rw::RwFrame *>(fr->object.parent);
		if (!p || p == fr || reinterpret_cast<uintptr_t>(p) < 0x10000u) return nullptr;
		return p;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return nullptr;
	}
}

rw::RwFrame *ResolveRwObjectRootFrameSeh(const void *rwObjPtr)
{
	__try {
		const auto *rwObj = static_cast<const rw::RwObject *>(rwObjPtr);
		if (!rwObj || reinterpret_cast<uintptr_t>(rwObj) < 0x10000u ||
		    !rwObj->parent || reinterpret_cast<uintptr_t>(rwObj->parent) < 0x10000u)
			return nullptr;
		auto *fr = static_cast<rw::RwFrame *>(rwObj->parent);
		return (fr->root && reinterpret_cast<uintptr_t>(fr->root) >= 0x10000u) ? fr->root : fr;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return nullptr;
	}
}

rw::RwFrame *ResolveEntityRootFrameSeh(const void *entity)
{
	__try {
		if (!entity || reinterpret_cast<uintptr_t>(entity) < 0x10000u) return nullptr;
		const auto *rwObj = *reinterpret_cast<const rw::RwObject *const *>(
			reinterpret_cast<const uint8_t *>(entity) + 0x18u);
		return ResolveRwObjectRootFrameSeh(rwObj);
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return nullptr;
	}
}

void ResolveLocalPlayerAimRootsSeh(rw::RwFrame *&outPedRoot, rw::RwFrame *&outWeapRoot, rw::RwFrame *&outVehRoot)
{
	outPedRoot = nullptr; outWeapRoot = nullptr; outVehRoot = nullptr;
	__try {
		const auto *pPlayer = *reinterpret_cast<const uint8_t *const *>(0x00B6F5F0u);
		if (!pPlayer || reinterpret_cast<uintptr_t>(pPlayer) < 0x10000u) return;
		outPedRoot = ResolveEntityRootFrameSeh(pPlayer);
		const auto *weapObj = *reinterpret_cast<const rw::RwObject *const *>(pPlayer + 0x4F4u);
		if (weapObj && reinterpret_cast<uintptr_t>(weapObj) >= 0x10000u &&
		    weapObj->parent && reinterpret_cast<uintptr_t>(weapObj->parent) >= 0x10000u) {
			auto *wf = static_cast<rw::RwFrame *>(weapObj->parent);
			outWeapRoot = (wf->root && reinterpret_cast<uintptr_t>(wf->root) >= 0x10000u) ? wf->root : wf;
		}
		const uint8_t *veh = nullptr;
		if ((*reinterpret_cast<const uint32_t *>(pPlayer + 0x46Cu) & 0x100u) != 0u)
			veh = *reinterpret_cast<const uint8_t *const *>(pPlayer + 0x58Cu);
		if (!veh || reinterpret_cast<uintptr_t>(veh) < 0x10000u) {
			const uint8_t *c = *reinterpret_cast<const uint8_t *const *>(pPlayer + 0x584u);
			if (c && reinterpret_cast<uintptr_t>(c) >= 0x10000u && (c[0x36u] & 7u) == 2u) veh = c;
		}
		if (veh && reinterpret_cast<uintptr_t>(veh) >= 0x10000u)
			outVehRoot = ResolveEntityRootFrameSeh(veh);
	} __except (EXCEPTION_EXECUTE_HANDLER) {
	}
}

} // namespace

MotionTracker::MotionTracker()
{
	m_keys.assign(kTableSize, 0u);
	m_table.resize(kTableSize);
	m_deltas.reserve(256);
	m_deltaEntries.reserve(256);
	gfx::GpuMotionDelta ident{};
	ident.backQuat[3] = 1.0f;
	m_deltas.push_back(ident);
	m_deltaEntries.push_back(nullptr);
}

MotionTracker &MotionTracker::Instance()
{
	static MotionTracker s_inst;
	return s_inst;
}

void MotionTracker::ResetGrid()
{
	if (++m_gridCurGen == 0u) {
		memset(m_gridGen, 0, sizeof(m_gridGen));
		m_gridCurGen = 1u;
	}
}

void MotionTracker::InsertGrid(uint32_t mid, float x, float y, float z)
{
	if (mid == 0u || mid >= gfx::RetainedGpuRenderer::kMaxMotionEntities) return;
	const int gx = static_cast<int>(floorf(x * kInvCell));
	const int gy = static_cast<int>(floorf(y * kInvCell));
	const int gz = static_cast<int>(floorf(z * kInvCell));
	const uint32_t b = ((static_cast<uint32_t>(gx) * 73856093u) ^
	                    (static_cast<uint32_t>(gy) * 19349663u) ^
	                    (static_cast<uint32_t>(gz) * 83492791u)) & kGridMask;
	m_gridNext[mid] = (m_gridGen[b] == m_gridCurGen) ? m_gridHead[b] : 0u;
	m_gridHead[b]   = static_cast<uint16_t>(mid);
	m_gridGen[b]    = m_gridCurGen;
}

void MotionTracker::ResetAll()
{
	memset(m_keys.data(), 0, m_keys.size() * sizeof(uintptr_t));
	for (auto &e : m_table) e.key = 0;
	m_deltas.resize(1);
	m_deltaEntries.resize(1);
	ResetGrid();
	m_curFrameId   = UINT64_MAX;
	m_frameWheelFb   = 0;
	m_frameSnaps     = 0;
	m_particleDeltas = 0;
	m_dirtyUpload  = false;
	m_hasMoving    = false;
	m_localAiming  = false;
	m_localPlayerRoot = nullptr; m_localWeaponRoot = nullptr; m_localVehRoot = nullptr;
	m_prevLocalRootFr = UINT64_MAX;
	m_localRootNegDp[0] = m_localRootNegDp[1] = m_localRootNegDp[2] = 0.0f;
	m_localBoneCnt = 0; m_prevLocalBoneCnt = 0; m_localRHandIdx = -1;
	m_localBonesFrame = UINT64_MAX; m_prevLocalBonesFrame = UINT64_MAX;
	m_vehSnapCnt = 0u; m_prevVehSnapCnt = 0u; m_hasLocalPedPos = false; m_hasLocalVehPos = false; m_inResolveVehAttach = false;
	m_prevFrameQpc = 0; m_frameMaxDistSq = 144.0f;
}

void MotionTracker::BeginFrameIfNeeded(uint64_t frameId)
{
	if (m_curFrameId == frameId)
		return;
	const bool prevConsec = (m_curFrameId != UINT64_MAX && m_curFrameId + 1u == frameId);
	m_curFrameId   = frameId;
	LARGE_INTEGER nowLi{}, freqLi{}; QueryPerformanceCounter(&nowLi); QueryPerformanceFrequency(&freqLi);
	const float dtSec = (prevConsec && m_prevFrameQpc > 0 && freqLi.QuadPart > 0)
		? static_cast<float>(static_cast<double>(nowLi.QuadPart - m_prevFrameQpc) / static_cast<double>(freqLi.QuadPart)) : 0.0f;
	m_prevFrameQpc = nowLi.QuadPart;
	float maxD = 250.0f * dtSec; if (maxD < 12.0f) maxD = 12.0f; else if (maxD > 60.0f) maxD = 60.0f;
	m_frameMaxDistSq = maxD * maxD;
	m_deltas.resize(1);
	m_deltaEntries.resize(1);
	ResetGrid();
	if (prevConsec && m_vehSnapCnt > 0u) {
		memcpy(m_prevVehSnaps, m_vehSnaps, m_vehSnapCnt * sizeof(VehSnap));
		m_prevVehSnapCnt = m_vehSnapCnt;
	} else { m_prevVehSnapCnt = 0u; }
	m_vehSnapCnt = 0u; m_hasLocalPedPos = false; m_hasLocalVehPos = false;
	m_frameWheelFb = 0; m_frameSnaps = 0; m_particleDeltas = 0;
	m_dirtyUpload = false; m_hasMoving = false;
	m_localAiming = mc::input::Camera1000Hz::Instance().IsSimAimingYawLocked();
	m_localRootNegDp[0] = m_localRootNegDp[1] = m_localRootNegDp[2] = 0.0f;
	ResolveLocalPlayerAimRootsSeh(m_localPlayerRoot, m_localWeaponRoot, m_localVehRoot);
	BeginLocalLiveMotionFrame(m_localVehRoot);
	if (m_localBonesFrame + 1u == frameId && m_localBoneCnt > 0u) {
		memcpy(m_prevLocalBones, m_localBones, m_localBoneCnt * sizeof(LocalBonePose));
		m_prevLocalBoneCnt = m_localBoneCnt; m_prevLocalBonesFrame = m_localBonesFrame;
	} else { m_prevLocalBoneCnt = 0u; m_prevLocalBonesFrame = UINT64_MAX; }
	if (SampleLocalPedBonesForFrame(m_localBones, m_localBoneCnt, m_localRHandIdx) && m_localBoneCnt > 0u) {
		m_localBonesFrame = frameId;
		memcpy(m_localPedPos, m_localBones[0].pos, 12u); m_hasLocalPedPos = true;
	} else { m_localBoneCnt = 0u; m_localBonesFrame = UINT64_MAX; }
	if (!m_hasLocalPedPos && m_localPlayerRoot) {
		uintptr_t pk = 0; float pQ[4]{}; bool pFl = false;
		if (ReadFrameLtmSeh(m_localPlayerRoot, pk, m_localPedPos, pQ, pFl)) m_hasLocalPedPos = true;
	}
	if (m_localVehRoot) {
		// Pre-track local vehicle root before any rear-bumper CObject/plate frame renders front-to-back!
		if (Entry *ve = FindOrAlloc(reinterpret_cast<uintptr_t>(m_localVehRoot))) ve->vehicleRootFrame = frameId;
		float vPad = 0.0f;
		TrackFrame(m_localVehRoot, frameId, vPad, 0, nullptr, true);
	}
	if (m_localAiming) {
		uintptr_t rk = 0; float rPos[3]{}, rQ[4]{}; bool rFl = false;
		if (m_localPlayerRoot && ReadFrameLtmSeh(m_localPlayerRoot, rk, rPos, rQ, rFl)) {
			if (m_prevLocalRootFr + 1u == frameId) {
				const float rx = m_prevLocalRootPos[0] - rPos[0];
				const float ry = m_prevLocalRootPos[1] - rPos[1];
				const float rz = m_prevLocalRootPos[2] - rPos[2];
				if (rx * rx + ry * ry + rz * rz <= m_frameMaxDistSq) {
					m_localRootNegDp[0] = rx; m_localRootNegDp[1] = ry; m_localRootNegDp[2] = rz;
				}
			}
			m_prevLocalRootPos[0] = rPos[0]; m_prevLocalRootPos[1] = rPos[1]; m_prevLocalRootPos[2] = rPos[2];
			m_prevLocalRootFr = frameId;
		} else {
			m_prevLocalRootFr = UINT64_MAX;
		}
	} else {
		m_prevLocalRootFr = UINT64_MAX;
	}
	if ((frameId & 0xFFu) == 0u) {
		for (size_t i = 0; i < kTableSize; ++i) {
			if (m_keys[i] != 0u && (frameId > m_table[i].lastFrame + 64u)) {
				m_keys[i] = 0u;
				m_table[i].key = 0u;
			}
		}
	}
}

MotionTracker::Entry *MotionTracker::FindOrAlloc(uintptr_t key)
{
	uint32_t h = static_cast<uint32_t>(key >> 4u);
	h ^= h >> 16u;
	h *= 0x85EBCA6Bu;
	h ^= h >> 13u;
	const size_t idx = static_cast<size_t>(h) & kTableMask;
	size_t oldestIdx = kTableSize;
	uint64_t oldestFrame = UINT64_MAX;
	for (size_t probe = 0; probe < 16u; ++probe) {
		const size_t s = (idx + probe) & kTableMask;
		const uintptr_t k = m_keys[s];
		if (k == key) return &m_table[s];
		if (k == 0u) {
			m_keys[s] = key;
			m_table[s] = Entry{};
			m_table[s].key = key;
			return &m_table[s];
		}
		if (m_table[s].lastFrame < oldestFrame) {
			oldestFrame = m_table[s].lastFrame;
			oldestIdx   = s;
		}
	}
	if (oldestIdx < kTableSize && oldestFrame != m_curFrameId) {
		m_keys[oldestIdx] = key;
		m_table[oldestIdx] = Entry{};
		m_table[oldestIdx].key = key;
		return &m_table[oldestIdx];
	}
	return nullptr;
}

MotionTracker::Entry *MotionTracker::FindExisting(uintptr_t key)
{
	if (!key) return nullptr;
	uint32_t h = static_cast<uint32_t>(key >> 4u);
	h ^= h >> 16u;
	h *= 0x85EBCA6Bu;
	h ^= h >> 13u;
	const size_t idx = static_cast<size_t>(h) & kTableMask;
	for (size_t probe = 0; probe < 16u; ++probe) {
		const size_t s = (idx + probe) & kTableMask;
		const uintptr_t k = m_keys[s];
		if (k == key) return &m_table[s];
		if (k == 0u) return nullptr;
	}
	return nullptr;
}

uint32_t MotionTracker::TrackFrame(rw::RwFrame *targetFr, uint64_t frameId, float &outDispPad, int depth,
                                   const rw::RwMatrix *precomputedLtm, bool ignoreCurObj)
{
	outDispPad = 0.0f;
	if (!targetFr)
		return 0u;

	void *curObjUpfront = ignoreCurObj ? nullptr : PedAttachLock::CurrentRenderObject();
	const uintptr_t rawKey = reinterpret_cast<uintptr_t>(targetFr);
	const uintptr_t key = curObjUpfront ? (rawKey ^ (reinterpret_cast<uintptr_t>(curObjUpfront) * 0x9E3779B9u)) : rawKey;
	Entry *e = FindOrAlloc(key);
	if (!e) return 0u;
	if (e->lastFrame == frameId && precomputedLtm) {
		const float sdx = precomputedLtm->pos.x - e->pos[0];
		const float sdy = precomputedLtm->pos.y - e->pos[1];
		const float sdz = precomputedLtm->pos.z - e->pos[2];
		if (sdx * sdx + sdy * sdy + sdz * sdz <= 1e-4f) {
			outDispPad = e->dispPad;
			return e->motionId;
		}
	}

	const rw::RwFrame *frRoot = (targetFr->root && reinterpret_cast<uintptr_t>(targetFr->root) >= 0x10000u)
		? targetFr->root : targetFr;
	const Entry *rootE = (frRoot == targetFr && key == rawKey) ? e : FindExisting(reinterpret_cast<uintptr_t>(frRoot));
	const bool isLocalWeapon = (m_localWeaponRoot && frRoot == m_localWeaponRoot) || PedAttachLock::IsInLocalWeaponRender();
	const bool isLocalVeh    = (m_localVehRoot    && frRoot == m_localVehRoot);
	const bool isVehOcc      = (!isLocalVeh && IsLocalVehOccupantRoot(frRoot));
	const bool isAnyVeh      = isLocalVeh || PedAttachLock::IsInVehicleRender() ||
	                           (rootE && (rootE->vehicleRootFrame == frameId || rootE->vehicleRootFrame + 1u == frameId));
	const bool isLocalAim    = m_localAiming && ((m_localPlayerRoot && frRoot == m_localPlayerRoot) || isLocalWeapon);
	const bool forceLocalSlot = isLocalAim || isLocalWeapon || isLocalVeh || isVehOcc || (!isAnyVeh && e->attachedBoneIdx >= 0);

	float m12[12]{};
	if (precomputedLtm) {
		// Fast stationary skip directly against precomputedLtm (zero stack copy on parked cars / static props!).
		if (!forceLocalSlot && e->hasMat && e->lastFrame + 1u == frameId &&
		    memcmp(&precomputedLtm->right, &e->prevMat[0], 12) == 0 &&
		    memcmp(&precomputedLtm->up,    &e->prevMat[3], 12) == 0 &&
		    memcmp(&precomputedLtm->at,    &e->prevMat[6], 12) == 0 &&
		    memcmp(&precomputedLtm->pos,   &e->prevMat[9], 12) == 0) {
			e->lastFrame = frameId; e->motionId = 0u; e->dispPad = 0.0f; e->hasPrevDelta = false;
			return 0u;
		}
		m12[0] = precomputedLtm->right.x; m12[1] = precomputedLtm->right.y; m12[2]  = precomputedLtm->right.z;
		m12[3] = precomputedLtm->up.x;    m12[4] = precomputedLtm->up.y;    m12[5]  = precomputedLtm->up.z;
		m12[6] = precomputedLtm->at.x;    m12[7] = precomputedLtm->at.y;    m12[8]  = precomputedLtm->at.z;
		m12[9] = precomputedLtm->pos.x;   m12[10]= precomputedLtm->pos.y;   m12[11] = precomputedLtm->pos.z;
	}

	uintptr_t sehKey = key;
	float currPos[3]{}, currQuat[4]{};
	bool flipped = false;
	if (precomputedLtm) {
		float c0[3] = { m12[0], m12[1], m12[2] };
		float c1[3] = { m12[3], m12[4], m12[5] };
		float c2[3] = { m12[6], m12[7], m12[8] };
		OrthonormalizeBasisMt(c0, c1, c2, flipped);
		BasisToQuatMt(c0, c1, c2, currQuat);
		currPos[0] = m12[9]; currPos[1] = m12[10]; currPos[2] = m12[11];
	} else if (!ReadFrameLtmSeh(targetFr, sehKey, currPos, currQuat, flipped)) {
		return 0u;
	}

	bool reusedKey = false;
	if (e->lastFrame == frameId) {
		const float sdx = currPos[0] - e->pos[0], sdy = currPos[1] - e->pos[1], sdz = currPos[2] - e->pos[2];
		if (sdx * sdx + sdy * sdy + sdz * sdz <= 1e-4f) { outDispPad = e->dispPad; return e->motionId; }
		// Same RwFrame reused at a different position (twin pistol or shared SA-MP CObject template):
		const uintptr_t altKey = key ^ 0x9E3779B9u;
		e = FindOrAlloc(altKey);
		if (!e) return 0u;
		reusedKey = true;
		if (e->lastFrame == frameId) {
			const float s2x = currPos[0] - e->pos[0], s2y = currPos[1] - e->pos[1], s2z = currPos[2] - e->pos[2];
			if (s2x * s2x + s2y * s2y + s2z * s2z <= 1e-4f) { outDispPad = e->dispPad; return e->motionId; }
			return (isAnyVeh || PedAttachLock::IsInCObjectRender()) ? FindNearestVehicleMotionId(currPos[0], currPos[1], currPos[2], 30.25f) : 0u;
		}
	}

	// Universal 6-DOF rigid-body kinematic bone-lock detector for local ped attachments (masks, hats, glasses, backpacks, twin pistols).
	int32_t boundBone = -1;
	const bool hasCurrBones = (m_localBonesFrame == frameId && m_localBoneCnt > 0u);
	const bool hasPrevBones = hasCurrBones && (m_prevLocalBonesFrame + 1u == frameId && m_prevLocalBoneCnt == m_localBoneCnt);
	if (isAnyVeh) { e->attachedBoneIdx = -1; e->attachedPedKey = 0u; e->attachedRemoteBoneIdx = -1; }
	if (isLocalWeapon && !reusedKey && hasCurrBones && m_localRHandIdx >= 0 && static_cast<uint32_t>(m_localRHandIdx) < m_localBoneCnt) {
		boundBone = m_localRHandIdx;
	} else if (!isAnyVeh && hasCurrBones) {
		if (e->attachedBoneIdx >= 0 && static_cast<uint32_t>(e->attachedBoneIdx) < m_localBoneCnt) {
			const LocalBonePose &bn = m_localBones[e->attachedBoneIdx];
			float rotOff[3]{}, predQ[4]{};
			QuatRotVecMt(bn.quat, e->attachLocalPos, rotOff);
			QuatMulMt(bn.quat, e->attachLocalQuat, predQ);
			const float ex = currPos[0] - (bn.pos[0] + rotOff[0]);
			const float ey = currPos[1] - (bn.pos[1] + rotOff[1]);
			const float ez = currPos[2] - (bn.pos[2] + rotOff[2]);
			const float qd = fabsf(currQuat[0] * predQ[0] + currQuat[1] * predQ[1] + currQuat[2] * predQ[2] + currQuat[3] * predQ[3]);
			if (ex * ex + ey * ey + ez * ez < 2.5e-5f && qd > 0.9994f) boundBone = e->attachedBoneIdx;
			else e->attachedBoneIdx = -1;
		}
		if (boundBone < 0 && hasPrevBones && e->lastFrame + 1u == frameId && e->flipped == flipped) {
			const float rdx = currPos[0] - m_localBones[0].pos[0], rdy = currPos[1] - m_localBones[0].pos[1], rdz = currPos[2] - m_localBones[0].pos[2];
			if (rdx * rdx + rdy * rdy + rdz * rdz < 6.25f) {
				int32_t bestB = -1; float bestScore = 1e30f;
				for (uint32_t b = 0; b < m_localBoneCnt; ++b) {
					const LocalBonePose &bc = m_localBones[b], &bp = m_prevLocalBones[b];
					const float bdx = bc.pos[0] - bp.pos[0], bdy = bc.pos[1] - bp.pos[1], bdz = bc.pos[2] - bp.pos[2];
					const float bdot = fabsf(bc.quat[0] * bp.quat[0] + bc.quat[1] * bp.quat[1] + bc.quat[2] * bp.quat[2] + bc.quat[3] * bp.quat[3]);
					if (bdx * bdx + bdy * bdy + bdz * bdz <= 2.25e-6f && bdot >= 0.99999f) continue;
					float dq[4]{}, rel[3] = { e->pos[0] - bp.pos[0], e->pos[1] - bp.pos[1], e->pos[2] - bp.pos[2] }, rRel[3]{}, predQ[4]{};
					QuatMulConjB(bc.quat, bp.quat, dq);
					QuatRotVecMt(dq, rel, rRel);
					QuatMulMt(dq, e->quat, predQ);
					const float ex = currPos[0] - (bc.pos[0] + rRel[0]), ey = currPos[1] - (bc.pos[1] + rRel[1]), ez = currPos[2] - (bc.pos[2] + rRel[2]);
					const float pe2 = ex * ex + ey * ey + ez * ez;
					const float qd = fabsf(currQuat[0] * predQ[0] + currQuat[1] * predQ[1] + currQuat[2] * predQ[2] + currQuat[3] * predQ[3]);
					if (pe2 < 9.0e-6f && qd > 0.99994f) {
						const float lx = currPos[0] - bc.pos[0], ly = currPos[1] - bc.pos[1], lz = currPos[2] - bc.pos[2];
						const float l2 = lx * lx + ly * ly + lz * lz;
						if (l2 > 1.5625f) continue;
						const float sc = pe2 + (1.0f - qd) * 0.1f + l2 * 1e-7f;
						if (sc < bestScore) { bestScore = sc; bestB = static_cast<int32_t>(b); }
					}
				}
				if (bestB >= 0) {
					const LocalBonePose &bc = m_localBones[bestB];
					const float invQ[4] = { -bc.quat[0], -bc.quat[1], -bc.quat[2], bc.quat[3] };
					const float relC[3] = { currPos[0] - bc.pos[0], currPos[1] - bc.pos[1], currPos[2] - bc.pos[2] };
					QuatRotVecMt(invQ, relC, e->attachLocalPos);
					QuatMulConjAMt(bc.quat, currQuat, e->attachLocalQuat);
					e->attachedBoneIdx = static_cast<int16_t>(bestB);
					boundBone = bestB;
				} else if (rdx * rdx + rdy * rdy + rdz * rdz < 2.25f) {
					// Soft root-lock fallback for animated/bobbing/spinning local ped accessories (reject stationary rotating pickups!).
					const float bdx = m_localBones[0].pos[0] - m_prevLocalBones[0].pos[0];
					const float bdy = m_localBones[0].pos[1] - m_prevLocalBones[0].pos[1];
					const float bdz = m_localBones[0].pos[2] - m_prevLocalBones[0].pos[2];
					const float odx = currPos[0] - e->pos[0], ody = currPos[1] - e->pos[1], odz = currPos[2] - e->pos[2];
					const float bd2 = bdx * bdx + bdy * bdy + bdz * bdz, od2 = odx * odx + ody * ody + odz * odz;
					const float ex = odx - bdx, ey = ody - bdy, ez = odz - bdz;
					const float dotOB = odx * bdx + ody * bdy + odz * bdz;
					if (od2 > 2.5e-5f && bd2 > 2.5e-5f && dotOB > 0.5f * bd2 && (ex * ex + ey * ey + ez * ez) < (std::min)(0.0225f, 0.25f * bd2))
						boundBone = 0;
				}
			}
		}
	}
	const bool isLocalAttach = (boundBone >= 0);
	RemoteAttachDelta remoteDelta{};
	bool isRemoteAttach = false;
	if (!isLocalAttach && !isAnyVeh && !isLocalWeapon && !isLocalAim) {
		const bool hasPrevObj = (e->lastFrame + 1u == frameId && e->flipped == flipped);
		if (!m_inResolveVehAttach) {
			if (const uint32_t vehMid = ResolveVehicleAttach(frameId, currPos, currQuat, hasPrevObj, e->pos, e->quat)) {
				e->pos[0] = currPos[0]; e->pos[1] = currPos[1]; e->pos[2] = currPos[2];
				memcpy(e->quat, currQuat, sizeof(currQuat));
				if (precomputedLtm) { memcpy(e->prevMat, m12, sizeof(m12)); e->hasMat = true; } else e->hasMat = false;
				e->flipped = flipped; e->lastFrame = frameId; e->motionId = vehMid; e->dispPad = 4.0f; outDispPad = 4.0f;
				return vehMid;
			}
		}
		isRemoteAttach = PedAttachLock::Instance().ResolveRemoteAttach(
			frameId, reinterpret_cast<uintptr_t>(frRoot),
			currPos, currQuat, flipped, hasPrevObj, e->pos, e->quat,
			e->attachedPedKey, e->attachedRemoteBoneIdx, e->attachLocalPos, e->attachLocalQuat, remoteDelta);
	}
	const bool effLocalAim = isLocalAim || (m_localAiming && isLocalAttach);
	const float *pivPos = isLocalAttach ? m_localBones[boundBone].pos : (isRemoteAttach ? remoteDelta.pivot : currPos);

	uint32_t mid = 0u;
	float dispPad = 0.0f;
	const bool canEmitDelta = (e->lastFrame + 1u == frameId && e->flipped == flipped) || (isRemoteAttach && remoteDelta.hasDelta);
	if (canEmitDelta) {
		const bool useBoneDelta = isLocalAttach && hasPrevBones;
		const float ndx = effLocalAim ? m_localRootNegDp[0] : (useBoneDelta ? (m_prevLocalBones[boundBone].pos[0] - m_localBones[boundBone].pos[0]) : (isRemoteAttach ? remoteDelta.negDelta[0] : (e->pos[0] - currPos[0])));
		const float ndy = effLocalAim ? m_localRootNegDp[1] : (useBoneDelta ? (m_prevLocalBones[boundBone].pos[1] - m_localBones[boundBone].pos[1]) : (isRemoteAttach ? remoteDelta.negDelta[1] : (e->pos[1] - currPos[1])));
		const float ndz = effLocalAim ? m_localRootNegDp[2] : (useBoneDelta ? (m_prevLocalBones[boundBone].pos[2] - m_localBones[boundBone].pos[2]) : (isRemoteAttach ? remoteDelta.negDelta[2] : (e->pos[2] - currPos[2])));
		const float d2  = ndx * ndx + ndy * ndy + ndz * ndz;

		float backQ[4];
		if (effLocalAim) {
			backQ[0] = 0.0f; backQ[1] = 0.0f; backQ[2] = 0.0f; backQ[3] = 1.0f;
		} else if (useBoneDelta) {
			QuatMulConjB(m_prevLocalBones[boundBone].quat, m_localBones[boundBone].quat, backQ);
		} else if (isRemoteAttach) {
			memcpy(backQ, remoteDelta.backQuat, sizeof(backQ));
		} else {
			QuatMulConjB(e->quat, currQuat, backQ);
		}

		// Fast-spinning child frame (wheels/rotors) with hysteresis (enter >40 deg/tick, exit <20 deg/tick):
		// prevents 125 Hz wheel delegation strobing at 80-110 km/h and caps wheel NLERP carry distortion.
		rw::RwFrame *parentFr = (!effLocalAim && !isLocalAttach && !isRemoteAttach && depth < 4) ? GetParentFrameSeh(targetFr) : nullptr;
		const float delegCos = e->wheelDelegated ? 0.985f : 0.940f;
		if (parentFr && d2 <= m_frameMaxDistSq && backQ[3] < delegCos) {
			++m_frameWheelFb;
			e->pos[0] = currPos[0]; e->pos[1] = currPos[1]; e->pos[2] = currPos[2];
			memcpy(e->quat, currQuat, sizeof(currQuat));
			e->flipped        = flipped;
			e->lastFrame      = frameId;
			e->hasPrevDelta   = false;
			e->wheelDelegated = true;
			e->delegatedKey   = reinterpret_cast<uintptr_t>(parentFr);
			const uint32_t parentMid = TrackFrame(parentFr, frameId, dispPad, depth + 1, nullptr, ignoreCurObj);
			if (isLocalVeh && parentMid != 0u) RecordLocalVehicleMotionId(parentMid);
			e->motionId  = parentMid;
			e->dispPad   = dispPad;
			outDispPad   = dispPad;
			return parentMid;
		}
		e->wheelDelegated = false;

		// Teleport / extreme spin guard (> 12 m/tick = 240 m/s @ 20 Hz or > 150 deg/tick -> snap cleanly)
		// Stationary skip (< 1 mm and < 0.06 deg -> motionId = 0, prevents static CObject tiebreaker flicker)
		if (d2 > m_frameMaxDistSq || backQ[3] < 0.258f) {
			++m_frameSnaps;
			e->hasPrevDelta = false;
			e->delegatedKey = 0;
		} else if (effLocalAim || d2 > 1e-6f || backQ[3] < 0.9999995f) {
			if (isRemoteAttach) {
				e->hasPrevDelta = remoteDelta.hasCarry;
				if (remoteDelta.hasCarry) {
					e->prevNegDelta[0] = remoteDelta.carryNegDelta[0];
					e->prevNegDelta[1] = remoteDelta.carryNegDelta[1];
					e->prevNegDelta[2] = remoteDelta.carryNegDelta[2];
					memcpy(e->prevBackQuat, remoteDelta.carryBackQuat, sizeof(e->prevBackQuat));
				}
			} else if (!e->hasPrevDelta && e->delegatedKey != 0u) {
				uintptr_t pk = e->delegatedKey;
				for (int hop = 0; hop < 4 && pk != 0u; ++hop) {
					Entry *pe = FindExisting(pk);
					if (!pe) break;
					if (pe->hasPrevDelta && pe->lastFrame + 1u >= frameId) {
						e->prevNegDelta[0] = pe->prevNegDelta[0];
						e->prevNegDelta[1] = pe->prevNegDelta[1];
						e->prevNegDelta[2] = pe->prevNegDelta[2];
						memcpy(e->prevBackQuat, pe->prevBackQuat, sizeof(e->prevBackQuat));
						e->hasPrevDelta = true;
						break;
					}
					pk = pe->delegatedKey;
				}
				e->delegatedKey = 0u;
			}
	if (m_deltas.size() < gfx::RetainedGpuRenderer::kMaxMotionEntities) {
		mid = static_cast<uint32_t>(m_deltas.size()); dispPad = sqrtf(d2);
		gfx::GpuMotionDelta gd{};
		gd.pivot[0] = pivPos[0]; gd.pivot[1] = pivPos[1]; gd.pivot[2] = pivPos[2]; gd.pivot[3] = dispPad;
		gd.negDeltaPos[0] = (d2 > 1e-6f) ? ndx : 0.0f; gd.negDeltaPos[1] = (d2 > 1e-6f) ? ndy : 0.0f;
		gd.negDeltaPos[2] = (d2 > 1e-6f) ? ndz : 0.0f; gd.negDeltaPos[3] = effLocalAim ? 1.0f : 0.0f;
		memcpy(gd.backQuat, backQ, 16);
		m_deltas.push_back(gd); m_deltaEntries.push_back(e);
		InsertGrid(mid, currPos[0], currPos[1], currPos[2]);
		m_dirtyUpload = true; m_hasMoving = true;
	}
		} else {
			e->hasPrevDelta = false;
			e->delegatedKey = 0u;
		}
	} else if (effLocalAim && m_deltas.size() < gfx::RetainedGpuRenderer::kMaxMotionEntities) {
		mid = static_cast<uint32_t>(m_deltas.size());
		const float rd2 = m_localRootNegDp[0] * m_localRootNegDp[0] + m_localRootNegDp[1] * m_localRootNegDp[1] + m_localRootNegDp[2] * m_localRootNegDp[2];
		dispPad = sqrtf(rd2);
		gfx::GpuMotionDelta gd{};
		gd.pivot[0] = pivPos[0]; gd.pivot[1] = pivPos[1]; gd.pivot[2] = pivPos[2]; gd.pivot[3] = dispPad;
		gd.negDeltaPos[0] = m_localRootNegDp[0]; gd.negDeltaPos[1] = m_localRootNegDp[1]; gd.negDeltaPos[2] = m_localRootNegDp[2];
		gd.negDeltaPos[3] = 1.0f;
		gd.backQuat[3]    = 1.0f;
		m_deltas.push_back(gd);
		m_deltaEntries.push_back(e);
		InsertGrid(mid, currPos[0], currPos[1], currPos[2]);
		m_dirtyUpload = true;
		m_hasMoving   = true;
	} else if (!effLocalAim && !isLocalAttach && !isRemoteAttach && depth < 4) {
		// Cold-start vehicle sub-atomic (brake light, turn signal, damage/LOD/tuning part): inherit parent/root
		// motionId for this 1 tick instead of snapping 30-50 cm ahead of the moving chassis!
		if (rw::RwFrame *parentFr = GetParentFrameSeh(targetFr)) {
			const uint32_t parentMid = TrackFrame(parentFr, frameId, dispPad, depth + 1, nullptr, ignoreCurObj);
			if (parentMid != 0u) {
				mid = parentMid;
				e->delegatedKey = reinterpret_cast<uintptr_t>(parentFr);
			}
		}
	}

	const bool isVehOccAttach = isRemoteAttach && IsLocalVehOccupantPed(reinterpret_cast<const void *>(e->attachedPedKey));
	const bool weldToLocalVeh = isLocalVeh || isVehOcc || isVehOccAttach;
	if (mid == 0u && (isLocalWeapon || isLocalAttach || weldToLocalVeh) && m_deltas.size() < gfx::RetainedGpuRenderer::kMaxMotionEntities) {
		mid = static_cast<uint32_t>(m_deltas.size());
		gfx::GpuMotionDelta gd{};
		gd.pivot[0] = pivPos[0]; gd.pivot[1] = pivPos[1]; gd.pivot[2] = pivPos[2];
		gd.negDeltaPos[3] = effLocalAim ? 1.0f : 0.0f;
		gd.backQuat[3]    = 1.0f;
		m_deltas.push_back(gd);
		m_deltaEntries.push_back(e);
		m_dirtyUpload = true;
	}
	if (mid != 0u) {
		if (isLocalAttach)      { RecordLocalAttachMotionId(mid, static_cast<uint32_t>(boundBone)); if (dispPad < 2.5f) dispPad = 2.5f; }
		else if (isLocalWeapon) { RecordLocalWeaponMotionId(mid); if (dispPad < 2.5f) dispPad = 2.5f; }
		else if (isRemoteAttach){ if (dispPad < 1.5f) dispPad = 1.5f; }
		if (weldToLocalVeh)     { RecordLocalVehicleMotionId(mid); if (dispPad < 4.0f) dispPad = 4.0f; }
		if (isAnyVeh && targetFr == frRoot) {
			RecordVehSnap(targetFr, mid, currPos, currQuat, e->lastFrame + 1u == frameId && e->flipped == flipped, e->pos, e->quat, isLocalVeh);
		}
	}
	if (isLocalVeh && targetFr == frRoot) { memcpy(m_localVehPos, currPos, 12u); m_hasLocalVehPos = true; }

	e->pos[0] = currPos[0]; e->pos[1] = currPos[1]; e->pos[2] = currPos[2];
	memcpy(e->quat, currQuat, sizeof(currQuat));
	if (precomputedLtm) { memcpy(e->prevMat, m12, sizeof(m12)); e->hasMat = true; }
	else                { e->hasMat = false; }
	e->flipped   = flipped;
	e->lastFrame = frameId;
	e->motionId  = mid;
	e->dispPad   = dispPad;
	outDispPad   = dispPad;
	return mid;
}

uint32_t MotionTracker::TrackAtomic(const rw::RpAtomic *atomic, uint64_t frameId, float &outDispPad,
                                    bool useRootFrame, const rw::RwMatrix *precomputedLtm)
{
	outDispPad = 0.0f;
	if (!IsSubTickInterpActive() || !atomic)
		return 0u;

	BeginFrameIfNeeded(frameId);
	if (precomputedLtm && !useRootFrame && atomic->object.object.parent) {
		auto *fr = static_cast<rw::RwFrame *>(atomic->object.object.parent);
		if (reinterpret_cast<uintptr_t>(fr) >= 0x10000u)
			return TrackFrame(fr, frameId, outDispPad, 0, precomputedLtm);
	}
	rw::RwFrame *targetFr = ResolveAtomicFrameSeh(atomic, useRootFrame);
	return targetFr ? TrackFrame(targetFr, frameId, outDispPad, 0, nullptr) : 0u;
}

uint32_t MotionTracker::TrackClump(const void *clump, uint64_t frameId)
{
	if (!IsSubTickInterpActive() || !clump) return 0u;
	BeginFrameIfNeeded(frameId);
	rw::RwFrame *rootFr = ResolveRwObjectRootFrameSeh(clump);
	float pad = 0.0f;
	return rootFr ? TrackFrame(rootFr, frameId, pad, 0, nullptr) : 0u;
}

uint32_t MotionTracker::TrackEntity(const void *entity, uint64_t frameId)
{
	if (!IsSubTickInterpActive() || !entity)
		return 0u;

	BeginFrameIfNeeded(frameId);

	// Fast O(1) same-frame hit before calling RwFrameGetLtm + 3x Vec3Norm + BasisToQuatMt.
	rw::RwFrame *rootFr = ResolveEntityRootFrameSeh(entity);
	if (!rootFr) return 0u;
	const uintptr_t fastKey = reinterpret_cast<uintptr_t>(rootFr);
	Entry *fastE = FindOrAlloc(fastKey);
	if (!fastE) return 0u;
	fastE->vehicleRootFrame = frameId;
	if (fastE->lastFrame == frameId)
		return fastE->motionId;

	uintptr_t key = 0;
	float currPos[3]{}, currQuat[4]{};
	bool flipped = false;
	if (!ReadFrameLtmSeh(rootFr, key, currPos, currQuat, flipped))
		return 0u;

	Entry *e = fastE;

	uint32_t mid = 0u;
	float dispPad = 0.0f;
	if (e->lastFrame + 1u == frameId && e->flipped == flipped) {
		const float ndx = e->pos[0] - currPos[0];
		const float ndy = e->pos[1] - currPos[1];
		const float ndz = e->pos[2] - currPos[2];
		const float d2  = ndx * ndx + ndy * ndy + ndz * ndz;

		float backQ[4];
		QuatMulConjB(e->quat, currQuat, backQ);
		if (d2 > m_frameMaxDistSq || backQ[3] < 0.258f) {
			++m_frameSnaps;
			e->hasPrevDelta = false;
		} else if (d2 > 1e-8f || backQ[3] < 0.9999995f) {
			if (m_deltas.size() < gfx::RetainedGpuRenderer::kMaxMotionEntities) {
				mid = static_cast<uint32_t>(m_deltas.size()); dispPad = sqrtf(d2);
				gfx::GpuMotionDelta gd{};
				gd.pivot[0] = currPos[0]; gd.pivot[1] = currPos[1]; gd.pivot[2] = currPos[2]; gd.pivot[3] = dispPad;
				gd.negDeltaPos[0] = ndx; gd.negDeltaPos[1] = ndy; gd.negDeltaPos[2] = ndz;
				memcpy(gd.backQuat, backQ, 16);
				m_deltas.push_back(gd); m_deltaEntries.push_back(e);
				InsertGrid(mid, currPos[0], currPos[1], currPos[2]);
				m_dirtyUpload = true; m_hasMoving = true;
			}
		} else {
			e->hasPrevDelta = false;
			e->delegatedKey = 0u;
		}
	}

	if (mid == 0u && m_localVehRoot && rootFr == m_localVehRoot && m_deltas.size() < gfx::RetainedGpuRenderer::kMaxMotionEntities) {
		mid = static_cast<uint32_t>(m_deltas.size());
		gfx::GpuMotionDelta gd{};
		gd.pivot[0] = currPos[0]; gd.pivot[1] = currPos[1]; gd.pivot[2] = currPos[2];
		gd.backQuat[3] = 1.0f;
		m_deltas.push_back(gd);
		m_deltaEntries.push_back(e);
		m_dirtyUpload = true;
	}
	if (mid != 0u) {
		const bool isLocV = (m_localVehRoot && rootFr == m_localVehRoot);
		if (isLocV) { RecordLocalVehicleMotionId(mid); if (dispPad < 4.0f) dispPad = 4.0f; }
		RecordVehSnap(rootFr, mid, currPos, currQuat, e->lastFrame + 1u == frameId && e->flipped == flipped, e->pos, e->quat, isLocV);
	}
	if (m_localVehRoot && rootFr == m_localVehRoot) { memcpy(m_localVehPos, currPos, 12u); m_hasLocalVehPos = true; }

	e->pos[0] = currPos[0]; e->pos[1] = currPos[1]; e->pos[2] = currPos[2];
	memcpy(e->quat, currQuat, sizeof(currQuat));
	e->hasMat    = false;
	e->flipped   = flipped;
	e->lastFrame = frameId;
	e->motionId  = mid;
	e->dispPad   = dispPad;
	return mid;
}

uint32_t MotionTracker::AddTranslationMotion(uint64_t frameId, const float currPos[3], const float negDelta[3])
{
	BeginFrameIfNeeded(frameId);
	if (m_particleDeltas >= 768u || m_deltas.size() >= gfx::RetainedGpuRenderer::kMaxMotionEntities)
		return 0u;
	const uint32_t mid = static_cast<uint32_t>(m_deltas.size());
	gfx::GpuMotionDelta gd{};
	gd.pivot[0] = currPos[0]; gd.pivot[1] = currPos[1]; gd.pivot[2] = currPos[2];
	gd.pivot[3] = sqrtf(negDelta[0] * negDelta[0] + negDelta[1] * negDelta[1] + negDelta[2] * negDelta[2]);
	gd.negDeltaPos[0] = negDelta[0]; gd.negDeltaPos[1] = negDelta[1]; gd.negDeltaPos[2] = negDelta[2];
	gd.backQuat[3] = 1.0f;
	m_deltas.push_back(gd); m_deltaEntries.push_back(nullptr);
	++m_particleDeltas; m_dirtyUpload = true; m_hasMoving = true;
	return mid;
}

uint32_t MotionTracker::FindNearestMovingMotionId(float wx, float wy, float wz, float maxDistSq) const
{
	if (!m_hasMoving || m_deltas.size() <= 1u)
		return 0u;
	uint32_t bestId = 0u;
	float bestD2 = maxDistSq;
	const int gx = static_cast<int>(floorf(wx * kInvCell));
	const int gy = static_cast<int>(floorf(wy * kInvCell));
	const int gz = static_cast<int>(floorf(wz * kInvCell));
	const int rad = (maxDistSq <= 16.0f) ? 1 : (static_cast<int>(ceilf(sqrtf(maxDistSq) * kInvCell)) < 3 ? static_cast<int>(ceilf(sqrtf(maxDistSq) * kInvCell)) : 3);
	for (int dz = -rad; dz <= rad; ++dz) {
		const uint32_t hz = static_cast<uint32_t>(gz + dz) * 83492791u;
		for (int dy = -rad; dy <= rad; ++dy) {
			const uint32_t hyz = (static_cast<uint32_t>(gy + dy) * 19349663u) ^ hz;
			for (int dx = -rad; dx <= rad; ++dx) {
				const uint32_t b = ((static_cast<uint32_t>(gx + dx) * 73856093u) ^ hyz) & kGridMask;
				if (m_gridGen[b] != m_gridCurGen) continue;
				for (uint16_t i = m_gridHead[b]; i != 0u; i = m_gridNext[i]) {
					const auto &gd = m_deltas[i];
					const float ox = gd.pivot[0] - wx, oy = gd.pivot[1] - wy, oz = gd.pivot[2] - wz;
					const float d2 = ox * ox + oy * oy + oz * oz;
					if (d2 < bestD2) { bestD2 = d2; bestId = i; }
				}
			}
		}
	}
	return bestId;
}

uint32_t MotionTracker::FindNearestMovingMotionIdByVelocity(float wx, float wy, float wz,
                                                            float corDx, float corDy, float corDz, float maxDistSq) const
{
	if (!m_hasMoving || m_deltas.size() <= 1u)
		return 0u;
	uint32_t bestId = 0u;
	float bestD2 = maxDistSq;
	const int gx = static_cast<int>(floorf(wx * kInvCell));
	const int gy = static_cast<int>(floorf(wy * kInvCell));
	const int gz = static_cast<int>(floorf(wz * kInvCell));
	const int rad = (maxDistSq <= 16.0f) ? 1 : (static_cast<int>(ceilf(sqrtf(maxDistSq) * kInvCell)) < 3 ? static_cast<int>(ceilf(sqrtf(maxDistSq) * kInvCell)) : 3);
	for (int dz = -rad; dz <= rad; ++dz) {
		const uint32_t hz = static_cast<uint32_t>(gz + dz) * 83492791u;
		for (int dy = -rad; dy <= rad; ++dy) {
			const uint32_t hyz = (static_cast<uint32_t>(gy + dy) * 19349663u) ^ hz;
			for (int dx = -rad; dx <= rad; ++dx) {
				const uint32_t b = ((static_cast<uint32_t>(gx + dx) * 73856093u) ^ hyz) & kGridMask;
				if (m_gridGen[b] != m_gridCurGen) continue;
				for (uint16_t i = m_gridHead[b]; i != 0u; i = m_gridNext[i]) {
					const auto &gd = m_deltas[i];
					const float ox = gd.pivot[0] - wx, oy = gd.pivot[1] - wy, oz = gd.pivot[2] - wz;
					const float d2 = ox * ox + oy * oy + oz * oz;
					if (d2 >= bestD2) continue;
					// Exact rigid-body point displacement (includes omega x r at vehicle corners during sharp turns).
					const float r[3] = { -ox, -oy, -oz };
					float rPrev[3]{};
					QuatRotVecMt(gd.backQuat, r, rPrev);
					const float vx = -gd.negDeltaPos[0] + (r[0] - rPrev[0]);
					const float vy = -gd.negDeltaPos[1] + (r[1] - rPrev[1]);
					const float vz = -gd.negDeltaPos[2] + (r[2] - rPrev[2]);
					if (corDx * vx + corDy * vy + corDz * vz <= 0.0f) continue;
					const float ddx = corDx - vx, ddy = corDy - vy, ddz = corDz - vz;
					if (ddx * ddx + ddy * ddy + ddz * ddz >= 0.49f) continue;
					bestD2 = d2;
					bestId = i;
				}
			}
		}
	}
	return bestId;
}

bool MotionTracker::GetDeltaNegPos(uint32_t motionId, float outNegDelta[3]) const
{
	if (!outNegDelta || motionId == 0u || motionId >= m_deltas.size())
		return false;
	const auto &gd = m_deltas[motionId];
	outNegDelta[0] = gd.negDeltaPos[0];
	outNegDelta[1] = gd.negDeltaPos[1];
	outNegDelta[2] = gd.negDeltaPos[2];
	return true;
}

void MotionTracker::FlushToDevice(mc::gfx::ProxyD3D11Device9 *)
{
	// Motion deltas are uploaded once per frame at Present via PatchHandoffUPrev -> FrameCmdBuffer::SetMotionDeltas.
	m_dirtyUpload = false;
}

void MotionTracker::OverrideDeltaForExitHandoff(uint32_t motionId, const float negDeltaPos[3], const float backQuat[4])
{
	if (motionId == 0u || motionId >= m_deltas.size()) return;
	auto &gd = m_deltas[motionId];
	gd.negDeltaPos[0] = negDeltaPos[0];
	gd.negDeltaPos[1] = negDeltaPos[1];
	gd.negDeltaPos[2] = negDeltaPos[2];
	gd.pivot[3] = sqrtf(negDeltaPos[0] * negDeltaPos[0] + negDeltaPos[1] * negDeltaPos[1] + negDeltaPos[2] * negDeltaPos[2]);
	memcpy(gd.backQuat, backQuat, 16);
	if (motionId < m_deltaEntries.size() && m_deltaEntries[motionId])
		m_deltaEntries[motionId]->hasPrevDelta = false;
}

void MotionTracker::PatchHandoffUPrev(mc::gfx::ProxyD3D11Device9 *dev, float uPrev)
{
	const uint32_t cnt = static_cast<uint32_t>(m_deltas.size());
	float maxCarryCm = 0.0f, maxCarryDeg = 0.0f;
	const bool spikeClear = (uPrev < 0.0f);
	const float effU      = spikeClear ? 0.0f : ((uPrev > 0.98f) ? 0.98f : uPrev);
	const bool applyCarry = (effU > 1e-4f);
	bool anyPatched = false;
	for (uint32_t i = 1u; i < cnt; ++i) {
		Entry *e = (i < m_deltaEntries.size()) ? m_deltaEntries[i] : nullptr;
		auto &gd = m_deltas[i];
		if (e && e->hasPrevDelta && applyCarry) {
			const float cx = effU * e->prevNegDelta[0];
			const float cy = effU * e->prevNegDelta[1];
			const float cz = effU * e->prevNegDelta[2];
			const float nx = gd.negDeltaPos[0] + cx, ny = gd.negDeltaPos[1] + cy, nz = gd.negDeltaPos[2] + cz;
			const float nd2 = nx * nx + ny * ny + nz * nz;
			const float maxCarryD2 = (std::max)(400.0f, m_frameMaxDistSq * 2.25f);
			if (nd2 <= maxCarryD2) {
				gd.negDeltaPos[0] = nx; gd.negDeltaPos[1] = ny; gd.negDeltaPos[2] = nz;
				gd.pivot[3] = sqrtf(nd2);
				const float cCm = sqrtf(cx * cx + cy * cy + cz * cz) * 100.0f;
				if (cCm > maxCarryCm) maxCarryCm = cCm;
			}

			float qc[4] = {
				e->prevBackQuat[0] * effU,
				e->prevBackQuat[1] * effU,
				e->prevBackQuat[2] * effU,
				(1.0f - effU) + e->prevBackQuat[3] * effU
			};
			const float qn = sqrtf(qc[0] * qc[0] + qc[1] * qc[1] + qc[2] * qc[2] + qc[3] * qc[3]);
			if (qn > 1e-6f) { const float inv = 1.0f / qn; qc[0] *= inv; qc[1] *= inv; qc[2] *= inv; qc[3] *= inv; }
			else            { qc[0] = qc[1] = qc[2] = 0.0f; qc[3] = 1.0f; }
			const float cDeg = 2.0f * acosf((qc[3] < -1.0f) ? -1.0f : ((qc[3] > 1.0f) ? 1.0f : qc[3])) * 57.2957795f;
			if (cDeg > maxCarryDeg) maxCarryDeg = cDeg;

			float rawQ[4];
			memcpy(rawQ, gd.backQuat, sizeof(rawQ));
			QuatMulMt(qc, rawQ, gd.backQuat);
			anyPatched = true;
		}
		if (e) {
			e->prevNegDelta[0] = gd.negDeltaPos[0]; e->prevNegDelta[1] = gd.negDeltaPos[1]; e->prevNegDelta[2] = gd.negDeltaPos[2];
			memcpy(e->prevBackQuat, gd.backQuat, sizeof(e->prevBackQuat));
			e->hasPrevDelta = !spikeClear;
		}
	}
	if (dev && cnt > 1u)
		dev->PatchSubmittedMotionDeltas(m_deltas.data(), cnt);
	if (IsDebugSessionActive())
		DebugSessionRecordMotionFrame((cnt > 1u) ? (cnt - 1u) : 0u, m_frameWheelFb, m_frameSnaps, effU, maxCarryCm, maxCarryDeg);
}

} // namespace mc::retained
