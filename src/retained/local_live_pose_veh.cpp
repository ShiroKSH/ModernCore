// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "retained/local_live_pose.h"

#include "core/patch.h"

#include <math.h>
#include <stdint.h>
#include <string.h>
#include <windows.h>

namespace mc::retained {
namespace {

constexpr uintptr_t kPlayerInFocusAddr   = 0x00B7CD74u;
constexpr uintptr_t kPlayersArrayPedAddr = 0x00B7CD98u;
constexpr uintptr_t kLocalPedPtrAddr     = 0x00B6F5F0u;
constexpr uint32_t  kMaxVehOccupants     = 24u;

struct GtaPool {
	uint8_t     *objects;
	signed char *flags;
	int32_t      size;
	int32_t      firstFree;
};

struct VehOccupantEntry {
	const void        *ped;
	const rw::RwFrame *root;
};

VehOccupantEntry g_occ[kMaxVehOccupants]{};
uint32_t         g_occCount      = 0u;
bool             g_poolProbed    = false;
uintptr_t        g_pedPoolAddr   = 0x00B74490u;
int              g_pedStride     = 0x7C4;

void ProbePedPoolOnce()
{
	if (g_poolProbed) return;
	g_poolProbed = true;
	auto readU32 = [](uintptr_t addr, uint32_t &out) -> bool {
		return IsReadableRange(reinterpret_cast<const void *>(addr), 4) &&
		       SafeReadBytes(reinterpret_cast<const void *>(addr), &out, 4);
	};
	auto matchB = [](uintptr_t addr, const uint8_t *pat, size_t n) -> bool {
		uint8_t buf[8]{};
		return n <= sizeof(buf) && SafeReadBytes(reinterpret_cast<const void *>(addr), buf, n) &&
		       memcmp(buf, pat, n) == 0;
	};
	static constexpr uint8_t kMovEdi[2]  = { 0x8B, 0x3D };
	static constexpr uint8_t kImulEbx[2] = { 0x69, 0xDB };
	static constexpr uint8_t kSubEbx[2]  = { 0x81, 0xEB };
	uint32_t pPool = 0, pStr1 = 0, pStr2 = 0;
	if (matchB(0x00571BC3u, kMovEdi, 2) && matchB(0x00571BD2u, kImulEbx, 2) && matchB(0x00571BE0u, kSubEbx, 2) &&
	    readU32(0x00571BC5u, pPool) && readU32(0x00571BD4u, pStr1) && readU32(0x00571BE2u, pStr2) &&
	    pStr1 == pStr2 && pStr1 >= 0x200u && pStr1 <= 0x4000u &&
	    IsReadableRange(reinterpret_cast<const void *>(pPool), 4)) {
		g_pedPoolAddr = pPool;
		g_pedStride   = static_cast<int>(pStr1);
	}
}

inline const rw::RwFrame *EntityRootFrame(const uint8_t *ent)
{
	if (!ent || reinterpret_cast<uintptr_t>(ent) < 0x10000u) return nullptr;
	const auto *rwObj = *reinterpret_cast<const rw::RwObject *const *>(ent + 0x18u);
	if (!rwObj || reinterpret_cast<uintptr_t>(rwObj) < 0x10000u ||
	    !rwObj->parent || reinterpret_cast<uintptr_t>(rwObj->parent) < 0x10000u)
		return nullptr;
	const auto *fr = static_cast<const rw::RwFrame *>(rwObj->parent);
	return (fr->root && reinterpret_cast<uintptr_t>(fr->root) >= 0x10000u) ? fr->root : fr;
}

inline void AddOccupant(const uint8_t *ped, const uint8_t *localPed)
{
	if (!ped || ped == localPed || reinterpret_cast<uintptr_t>(ped) < 0x10000u || g_occCount >= kMaxVehOccupants)
		return;
	for (uint32_t i = 0; i < g_occCount; ++i)
		if (g_occ[i].ped == ped) return;
	const rw::RwFrame *root = EntityRootFrame(ped);
	if (!root) return;
	g_occ[g_occCount++] = { ped, root };
}

void RefreshOccupantsSeh(const rw::RwFrame *localVehRoot)
{
	__try {
		const uint8_t *localPed = nullptr;
		const uint8_t idx = *reinterpret_cast<const uint8_t *>(kPlayerInFocusAddr);
		if (idx < 2u)
			localPed = *reinterpret_cast<const uint8_t *const *>(kPlayersArrayPedAddr + static_cast<size_t>(idx) * 0x190u);
		if (!localPed) localPed = *reinterpret_cast<const uint8_t *const *>(kLocalPedPtrAddr);
		if (!localPed || reinterpret_cast<uintptr_t>(localPed) < 0x10000u) return;

		const uint8_t *veh = nullptr;
		if ((*reinterpret_cast<const uint32_t *>(localPed + 0x46Cu) & 0x100u) != 0u)
			veh = *reinterpret_cast<const uint8_t *const *>(localPed + 0x58Cu);
		if (!veh || reinterpret_cast<uintptr_t>(veh) < 0x10000u) {
			const uint8_t *c = *reinterpret_cast<const uint8_t *const *>(localPed + 0x584u);
			if (c && reinterpret_cast<uintptr_t>(c) >= 0x10000u && (c[0x36u] & 7u) == 2u) veh = c;
		}
		if (!veh || reinterpret_cast<uintptr_t>(veh) < 0x10000u) return;
		if (EntityRootFrame(veh) != localVehRoot) return;

		// 1. Driver (CVehicle::m_pDriver at +0x460) and passengers (m_apPassengers[0..7] at +0x464..+0x480).
		AddOccupant(*reinterpret_cast<const uint8_t *const *>(veh + 0x460u), localPed);
		for (uint32_t s = 0; s < 8u; ++s)
			AddOccupant(*reinterpret_cast<const uint8_t *const *>(veh + 0x464u + s * 4u), localPed);

		// 2. Remote peds standing in the bed/on the roof (m_pContactEntity == veh) or riding in custom seats.
		const GtaPool *pool = *reinterpret_cast<GtaPool *const *>(g_pedPoolAddr);
		if (!pool || !pool->objects || !pool->flags || pool->size <= 0 || pool->size > 16384) return;
		for (int32_t i = 0; i < pool->size && g_occCount < kMaxVehOccupants; ++i) {
			if (pool->flags[i] < 0) continue;
			const uint8_t *p = pool->objects + static_cast<size_t>(i) * static_cast<size_t>(g_pedStride);
			if (p == localPed) continue;
			const uint8_t *contact = *reinterpret_cast<const uint8_t *const *>(p + 0x584u);
			const bool inSameVeh = ((*reinterpret_cast<const uint32_t *>(p + 0x46Cu) & 0x100u) != 0u) &&
			                       (*reinterpret_cast<const uint8_t *const *>(p + 0x58Cu) == veh);
			if (contact == veh || inSameVeh)
				AddOccupant(p, localPed);
		}
	} __except (EXCEPTION_EXECUTE_HANDLER) {
	}
}

} // namespace

void RefreshLocalVehOccupants(const rw::RwFrame *localVehRoot)
{
	g_occCount = 0u;
	if (!localVehRoot) return;
	ProbePedPoolOnce();
	RefreshOccupantsSeh(localVehRoot);
}

bool IsLocalVehOccupantRoot(const rw::RwFrame *root)
{
	if (!root || g_occCount == 0u) return false;
	for (uint32_t i = 0; i < g_occCount; ++i)
		if (g_occ[i].root == root) return true;
	return false;
}

bool IsLocalVehOccupantPed(const void *ped)
{
	if (!ped || g_occCount == 0u) return false;
	for (uint32_t i = 0; i < g_occCount; ++i)
		if (g_occ[i].ped == ped) return true;
	return false;
}

bool EvalLocalVehLiveDeltaForPoint(uint32_t frameSeq, const float inPos[3], int64_t nowQpc, float outPos[3])
{
	if (!inPos || !outPos) return false;
	LiveRigidDelta d{};
	if (!ReadLocalVehicleLiveDeltaOnly(frameSeq, d, nowQpc)) return false;
	// Exact same rigid transform as ApplySubTickMotionRel (retained_shaders.cpp):
	// liveP = pivot + QuatRot(deltaQuat, inPos - pivot) + deltaPos.
	const float rx = inPos[0] - d.pivot[0];
	const float ry = inPos[1] - d.pivot[1];
	const float rz = inPos[2] - d.pivot[2];
	const float qx = d.deltaQuat[0], qy = d.deltaQuat[1], qz = d.deltaQuat[2], qw = d.deltaQuat[3];
	const float tx = 2.0f * (qy * rz - qz * ry);
	const float ty = 2.0f * (qz * rx - qx * rz);
	const float tz = 2.0f * (qx * ry - qy * rx);
	outPos[0] = d.pivot[0] + rx + qw * tx + (qy * tz - qz * ty) + d.deltaPos[0];
	outPos[1] = d.pivot[1] + ry + qw * ty + (qz * tx - qx * tz) + d.deltaPos[1];
	outPos[2] = d.pivot[2] + rz + qw * tz + (qx * ty - qy * tx) + d.deltaPos[2];
	return true;
}

bool EvalLocalPedLiveDeltaForPoint(uint32_t frameSeq, uint32_t boneIdx, const float inPos[3], int64_t nowQpc, float outPos[3])
{
	if (!inPos || !outPos) return false;
	float dPos[3]{};
	if (!ReadLocalPedLiveBoneDeltaOnly(frameSeq, boneIdx, dPos, nowQpc)) return false;
	outPos[0] = inPos[0] + dPos[0];
	outPos[1] = inPos[1] + dPos[1];
	outPos[2] = inPos[2] + dPos[2];
	return true;
}

bool MatchLocalPedPointInternal(const float (*capBonePos)[3], uint32_t boneCount, bool hasPrevRoot, const float prevRoot[3],
                                const float worldPos[3], bool hasPrev, const float prevWorld[3], uint8_t &outBoneIdx)
{
	if (!capBonePos || boneCount == 0u || boneCount > kMaxLocalLiveBones || !worldPos) return false;
	float bestD2 = 1e9f;
	uint32_t bestB = 0u;
	for (uint32_t b = 0; b < boneCount; ++b) {
		const float dx = worldPos[0] - capBonePos[b][0];
		const float dy = worldPos[1] - capBonePos[b][1];
		const float dz = worldPos[2] - capBonePos[b][2];
		const float d2 = dx * dx + dy * dy + dz * dz;
		if (d2 < bestD2) { bestD2 = d2; bestB = b; }
	}
	if (bestD2 > 0.36f) return false; // > 60 cm from every local ped bone
	if (hasPrev && prevWorld && hasPrevRoot && prevRoot) {
		const float adx = worldPos[0] - prevWorld[0], ady = worldPos[1] - prevWorld[1], adz = worldPos[2] - prevWorld[2];
		const float pdx = capBonePos[0][0] - prevRoot[0], pdy = capBonePos[0][1] - prevRoot[1], pdz = capBonePos[0][2] - prevRoot[2];
		const float ancMoveSq = adx * adx + ady * ady + adz * adz;
		const float pedMoveSq = pdx * pdx + pdy * pdy + pdz * pdz;
		if (pedMoveSq >= 4e-4f) {
			// Local ped moved >= 2 cm this origIdle: reject stationary 3D labels & differently-moving players.
			if (ancMoveSq < 1e-4f) return false;
			const float ex = adx - pdx, ey = ady - pdy, ez = adz - pdz;
			if (ex * ex + ey * ey + ez * ez > 0.16f) return false;
			if (pedMoveSq >= 0.01f && (adx * pdx + ady * pdy + adz * pdz) <= 0.0f) return false;
		} else {
			if (ancMoveSq >= 0.01f) return false; // another entity walked past stationary local ped
			if (bestD2 > 0.0625f) return false;   // stationary: require <= 25 cm to a bone (BoneHP is at ~0 cm)
		}
	} else {
		if (bestD2 > 0.09f) return false; // frame-1: require <= 30 cm to a local ped bone
	}
	outBoneIdx = static_cast<uint8_t>(bestB);
	return true;
}

void QuatDeltaVecDegInternal(const float cur[4], const float prev[4], float outVec[3], float &outDeg)
{
	const float bx = -prev[0], by = -prev[1], bz = -prev[2], bw = prev[3];
	float x = cur[3] * bx + cur[0] * bw + cur[1] * bz - cur[2] * by;
	float y = cur[3] * by - cur[0] * bz + cur[1] * bw + cur[2] * bx;
	float z = cur[3] * bz + cur[0] * by - cur[1] * bx + cur[2] * bw;
	float w = cur[3] * bw - cur[0] * bx - cur[1] * by - cur[2] * bz;
	if (w < 0.0f) { x = -x; y = -y; z = -z; w = -w; }
	if (w > 1.0f) w = 1.0f;
	outVec[0] = x; outVec[1] = y; outVec[2] = z;
	outDeg = 2.0f * acosf(w) * 57.2957795f;
}

void MatrixToQuatPosScaleInternal(const rw::RwMatrix &m, float outPos[3], float outQuat[4], float outScale[3], bool &outFlipped)
{
	auto normLen = [](float v[3], float fx, float fy, float fz) -> float {
		const float l = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
		if (l > 1e-6f) { const float inv = 1.0f / l; v[0] *= inv; v[1] *= inv; v[2] *= inv; return l; }
		v[0] = fx; v[1] = fy; v[2] = fz; return 0.0f;
	};
	float c0[3] = { m.right.x, m.right.y, m.right.z };
	float c1[3] = { m.up.x,    m.up.y,    m.up.z };
	float c2[3] = { m.at.x,    m.at.y,    m.at.z };
	outScale[0] = normLen(c0, 1.0f, 0.0f, 0.0f);
	outScale[1] = normLen(c1, 0.0f, 1.0f, 0.0f);
	outScale[2] = normLen(c2, 0.0f, 0.0f, 1.0f);
	const float det = c0[0] * (c1[1] * c2[2] - c1[2] * c2[1])
	                - c0[1] * (c1[0] * c2[2] - c1[2] * c2[0])
	                + c0[2] * (c1[0] * c2[1] - c1[1] * c2[0]);
	outFlipped = (det < 0.0f);
	if (outFlipped) { c0[0] = -c0[0]; c0[1] = -c0[1]; c0[2] = -c0[2]; }
	// Gram-Schmidt orthonormalization: clean SO(3) rotation even on non-uniformly scaled/sheared attachments.
	const float d01 = c0[0] * c1[0] + c0[1] * c1[1] + c0[2] * c1[2];
	c1[0] -= d01 * c0[0]; c1[1] -= d01 * c0[1]; c1[2] -= d01 * c0[2]; normLen(c1, 0.0f, 1.0f, 0.0f);
	c2[0] = c0[1] * c1[2] - c0[2] * c1[1]; c2[1] = c0[2] * c1[0] - c0[0] * c1[2]; c2[2] = c0[0] * c1[1] - c0[1] * c1[0];
	const float m00 = c0[0], m01 = c1[0], m02 = c2[0];
	const float m10 = c0[1], m11 = c1[1], m12 = c2[1];
	const float m20 = c0[2], m21 = c1[2], m22 = c2[2];
	const float tr  = m00 + m11 + m22;
	float *q = outQuat;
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
	outPos[0] = m.pos.x; outPos[1] = m.pos.y; outPos[2] = m.pos.z;
}

void RigidPoseToMatrixInternal(const float pos[3], const float q[4], const float sc[3], bool flipped, rw::RwMatrix &m)
{
	const float x = q[0], y = q[1], z = q[2], w = q[3];
	const float xx = x * x, yy = y * y, zz = z * z, xy = x * y, xz = x * z, yz = y * z, wx = w * x, wy = w * y, wz = w * z;
	const float sx = (flipped ? -1.0f : 1.0f) * sc[0], sy = sc[1], sz = sc[2];
	m.right.x = sx * (1.0f - 2.0f * (yy + zz)); m.right.y = sx * (2.0f * (xy + wz)); m.right.z = sx * (2.0f * (xz - wy)); m.flags = 0;
	m.up.x    = sy * (2.0f * (xy - wz));        m.up.y    = sy * (1.0f - 2.0f * (xx + zz)); m.up.z = sy * (2.0f * (yz + wx)); m.pad1 = 0;
	m.at.x    = sz * (2.0f * (xz + wy));        m.at.y    = sz * (2.0f * (yz - wx)); m.at.z = sz * (1.0f - 2.0f * (xx + yy)); m.pad2 = 0;
	m.pos.x   = pos[0]; m.pos.y = pos[1]; m.pos.z = pos[2]; m.pad3 = 0;
}

void TransformPoseByRootDeltaInternal(const float oldRootPos[3], const float newRootPos[3], const float dQ[4],
                                      float ioPos[3], float ioQuat[4])
{
	const float rx = ioPos[0] - oldRootPos[0], ry = ioPos[1] - oldRootPos[1], rz = ioPos[2] - oldRootPos[2];
	const float tx = 2.0f * (dQ[1] * rz - dQ[2] * ry), ty = 2.0f * (dQ[2] * rx - dQ[0] * rz), tz = 2.0f * (dQ[0] * ry - dQ[1] * rx);
	ioPos[0] = newRootPos[0] + rx + dQ[3] * tx + (dQ[1] * tz - dQ[2] * ty);
	ioPos[1] = newRootPos[1] + ry + dQ[3] * ty + (dQ[2] * tx - dQ[0] * tz);
	ioPos[2] = newRootPos[2] + rz + dQ[3] * tz + (dQ[0] * ty - dQ[1] * tx);
	const float oq[4] = { ioQuat[0], ioQuat[1], ioQuat[2], ioQuat[3] };
	ioQuat[0] = dQ[3] * oq[0] + dQ[0] * oq[3] + dQ[1] * oq[2] - dQ[2] * oq[1];
	ioQuat[1] = dQ[3] * oq[1] - dQ[0] * oq[2] + dQ[1] * oq[3] + dQ[2] * oq[0];
	ioQuat[2] = dQ[3] * oq[2] + dQ[0] * oq[1] - dQ[1] * oq[0] + dQ[2] * oq[3];
	ioQuat[3] = dQ[3] * oq[3] - dQ[0] * oq[0] - dQ[1] * oq[1] - dQ[2] * oq[2];
}

float PoseMaxDistSqInternal(int64_t dtQpc, int64_t qpcFreq, float baseDist)
{
	const float dtSec = (qpcFreq > 0 && dtQpc > 0) ? static_cast<float>(static_cast<double>(dtQpc) / static_cast<double>(qpcFreq)) : 0.0f;
	float d = 250.0f * dtSec;
	if (d < baseDist) d = baseDist;
	if (d > 60.0f) d = 60.0f;
	return d * d;
}

bool InterpRigidPoseFieldsInternal(const float aPos[3], const float aQ[4], const float aSc[3], bool aFlip,
                                   const float bPos[3], const float bQ[4], const float bSc[3], bool bFlip,
                                   float t, float outPos[3], float outQ[4], float outSc[3], bool &outFlip, float maxDistSq)
{
	if (aFlip != bFlip) return false;
	const float dx = bPos[0] - aPos[0], dy = bPos[1] - aPos[1], dz = bPos[2] - aPos[2];
	if (dx * dx + dy * dy + dz * dz > maxDistSq) return false;
	outPos[0] = aPos[0] + t * dx; outPos[1] = aPos[1] + t * dy; outPos[2] = aPos[2] + t * dz;
	const float dot = aQ[0] * bQ[0] + aQ[1] * bQ[1] + aQ[2] * bQ[2] + aQ[3] * bQ[3];
	const float tq = (fabsf(dot) > 0.85f) ? t : ((t < 0.0f) ? 0.0f : ((t > 1.0f) ? 1.0f : t));
	const float itq = 1.0f - tq, s = (dot < 0.0f) ? -tq : tq;
	outQ[0] = aQ[0] * itq + bQ[0] * s; outQ[1] = aQ[1] * itq + bQ[1] * s;
	outQ[2] = aQ[2] * itq + bQ[2] * s; outQ[3] = aQ[3] * itq + bQ[3] * s;
	const float n = sqrtf(outQ[0] * outQ[0] + outQ[1] * outQ[1] + outQ[2] * outQ[2] + outQ[3] * outQ[3]);
	if (n > 1e-6f) { const float inv = 1.0f / n; outQ[0] *= inv; outQ[1] *= inv; outQ[2] *= inv; outQ[3] *= inv; }
	else { memcpy(outQ, bQ, 16u); }
	const float ts = (t < 0.0f) ? 0.0f : ((t > 1.0f) ? 1.0f : t);
	outSc[0] = aSc[0] + ts * (bSc[0] - aSc[0]); outSc[1] = aSc[1] + ts * (bSc[1] - aSc[1]);
	outSc[2] = aSc[2] + ts * (bSc[2] - aSc[2]); outFlip = bFlip;
	return true;
}

void QuatMulConjBInternal(const float a[4], const float b[4], float out[4])
{
	const float bx = -b[0], by = -b[1], bz = -b[2], bw = b[3];
	out[0] = a[3] * bx + a[0] * bw + a[1] * bz - a[2] * by;
	out[1] = a[3] * by - a[0] * bz + a[1] * bw + a[2] * bx;
	out[2] = a[3] * bz + a[0] * by - a[1] * bx + a[2] * bw;
	out[3] = a[3] * bw - a[0] * bx - a[1] * by - a[2] * bz;
	if (out[3] < 0.0f) { out[0] = -out[0]; out[1] = -out[1]; out[2] = -out[2]; out[3] = -out[3]; }
}

void MulRwMatrixInternal(const rw::RwMatrix &a, const rw::RwMatrix &b, rw::RwMatrix &o)
{
	o.right.x = a.right.x * b.right.x + a.right.y * b.up.x + a.right.z * b.at.x; o.right.y = a.right.x * b.right.y + a.right.y * b.up.y + a.right.z * b.at.y; o.right.z = a.right.x * b.right.z + a.right.y * b.up.z + a.right.z * b.at.z; o.flags = 0;
	o.up.x    = a.up.x * b.right.x + a.up.y * b.up.x + a.up.z * b.at.x;          o.up.y    = a.up.x * b.right.y + a.up.y * b.up.y + a.up.z * b.at.y;          o.up.z    = a.up.x * b.right.z + a.up.y * b.up.z + a.up.z * b.at.z;          o.pad1  = 0;
	o.at.x    = a.at.x * b.right.x + a.at.y * b.up.x + a.at.z * b.at.x;          o.at.y    = a.at.x * b.right.y + a.at.y * b.up.y + a.at.z * b.at.y;          o.at.z    = a.at.x * b.right.z + a.at.y * b.up.z + a.at.z * b.at.z;          o.pad2  = 0;
	o.pos.x   = a.pos.x * b.right.x + a.pos.y * b.up.x + a.pos.z * b.at.x + b.pos.x; o.pos.y = a.pos.x * b.right.y + a.pos.y * b.up.y + a.pos.z * b.at.y + b.pos.y; o.pos.z = a.pos.x * b.right.z + a.pos.y * b.up.z + a.pos.z * b.at.z + b.pos.z; o.pad3 = 0;
}

} // namespace mc::retained
