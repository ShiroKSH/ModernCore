// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "retained/im3d_shadow_motion.h"

#include "core/config.h"
#include "core/gta_addrs.h"
#include "core/patch.h"
#include "core/rw_types.h"
#include "retained/particle_motion.h"

#include <algorithm>
#include <math.h>
#include <string.h>
#include <vector>

namespace mc::retained {
namespace {

struct VehMotionPos {
	float    x, y, z;
	uint32_t motionId;
};

struct ShadowMotionBox {
	float    cx, cy;
	float    hx, hy;
	float    ax, ay, bx, by;
	float    invDet;
	uint32_t motionId;
};

constexpr uint32_t kMaxVehMotionPos = 128u;
constexpr uint32_t kMaxShadowBoxes  = 48u;

VehMotionPos    g_vehPos[kMaxVehMotionPos]{};
uint32_t        g_vehPosCount = 0u;

ShadowMotionBox g_boxes[kMaxShadowBoxes]{};
uint32_t        g_boxCount = 0u;

bool ReadEntityPosSeh(const void *veh, float &ox, float &oy, float &oz)
{
	__try {
		const auto *e = static_cast<const uint8_t *>(veh);
		const auto *rwObj = *reinterpret_cast<const rw::RwObject *const *>(e + 0x18u);
		if (rwObj && reinterpret_cast<uintptr_t>(rwObj) >= 0x10000u &&
		    rwObj->parent && reinterpret_cast<uintptr_t>(rwObj->parent) >= 0x10000u) {
			const auto *fr = static_cast<const rw::RwFrame *>(rwObj->parent);
			const auto *root = (fr->root && reinterpret_cast<uintptr_t>(fr->root) >= 0x10000u) ? fr->root : fr;
			ox = root->ltm.pos.x; oy = root->ltm.pos.y; oz = root->ltm.pos.z;
			return isfinite(ox) && isfinite(oy) && isfinite(oz);
		}
		const auto *mat = *reinterpret_cast<const uint8_t *const *>(e + 0x14u);
		const float *p = (mat && reinterpret_cast<uintptr_t>(mat) >= 0x10000u)
			? reinterpret_cast<const float *>(mat + 0x30u)
			: reinterpret_cast<const float *>(e + 0x04u);
		ox = p[0]; oy = p[1]; oz = p[2];
		return isfinite(ox) && isfinite(oy) && isfinite(oz);
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return false;
	}
}

uint32_t MatchBoxByPoint(float px, float py, float maxCenterDistSq)
{
	uint32_t bestMid = 0u;
	float    bestD2  = maxCenterDistSq;
	for (uint32_t k = 0; k < g_boxCount; ++k) {
		const auto &b = g_boxes[k];
		const float dx = px - b.cx, dy = py - b.cy;
		const float d2 = dx * dx + dy * dy;
		if (d2 <= bestD2) {
			bestD2  = d2;
			bestMid = b.motionId;
		}
	}
	return bestMid;
}

uint32_t MatchBoxByObb(float px, float py)
{
	uint32_t bestMid = 0u;
	float    bestD2  = 1e30f;
	for (uint32_t k = 0; k < g_boxCount; ++k) {
		const auto &b = g_boxes[k];
		const float dx = px - b.cx, dy = py - b.cy;
		if (fabsf(dx) > b.hx || fabsf(dy) > b.hy) continue;
		const float u = (dx * b.by - dy * b.bx) * b.invDet;
		if (fabsf(u) > 1.08f) continue;
		const float v = (b.ax * dy - b.ay * dx) * b.invDet;
		if (fabsf(v) <= 1.08f) {
			const float d2 = dx * dx + dy * dy;
			if (d2 < bestD2) {
				bestD2  = d2;
				bestMid = b.motionId;
			}
		}
	}
	return bestMid;
}

} // namespace

void RecordRenderedVehicleMotion(const void *veh, uint32_t motionId)
{
	if (!veh || motionId == 0u || g_vehPosCount >= kMaxVehMotionPos) return;
	float x = 0.0f, y = 0.0f, z = 0.0f;
	if (!ReadEntityPosSeh(veh, x, y, z)) return;
	g_vehPos[g_vehPosCount++] = { x, y, z, motionId };
}

void BuildStoredShadowMotionBoxes(const uint32_t *slotMotionIds, uint32_t slotCap)
{
	g_boxCount = 0u;
	if (!IsSubTickInterpActive()) return;
	const uint16_t cnt = *reinterpret_cast<const uint16_t *>(gta::kShadowsStoredCount);
	const auto *arr = reinterpret_cast<const uint8_t *>(gta::kShadowsStoredArray);
	for (uint16_t i = 0; i < cnt && i < kMaxShadowBoxes; ++i) {
		const uint8_t *s = arr + static_cast<size_t>(i) * 0x34u;
		const float cx = *reinterpret_cast<const float *>(s + 0x00u);
		const float cy = *reinterpret_cast<const float *>(s + 0x04u);
		const float cz = *reinterpret_cast<const float *>(s + 0x08u);
		uint32_t mid = (slotMotionIds && i < slotCap) ? slotMotionIds[i] : 0u;
		// Fallback for modded/unhooked vehicle shadows (e.g. AmazingNeon bypassing StoreShadowForVehicle):
		// match shadow center against rendered moving vehicle centers within tight 1.5m XY / 2.5m Z tolerance.
		if (mid == 0u && g_vehPosCount > 0u) {
			float bestD2 = 2.25f;
			for (uint32_t v = 0; v < g_vehPosCount; ++v) {
				const float dx = cx - g_vehPos[v].x;
				const float dy = cy - g_vehPos[v].y;
				const float dz = cz - g_vehPos[v].z;
				if (fabsf(dz) > 2.5f) continue;
				const float d2 = dx * dx + dy * dy;
				if (d2 <= bestD2) {
					bestD2 = d2;
					mid    = g_vehPos[v].motionId;
				}
			}
		}
		if (mid == 0u) continue;
		const float ax = *reinterpret_cast<const float *>(s + 0x0Cu);
		const float ay = *reinterpret_cast<const float *>(s + 0x10u);
		const float bx = *reinterpret_cast<const float *>(s + 0x14u);
		const float by = *reinterpret_cast<const float *>(s + 0x18u);
		const float det = ax * by - ay * bx;
		if (fabsf(det) > 1e-4f) {
			g_boxes[g_boxCount++] = {
				cx, cy,
				(fabsf(ax) + fabsf(bx)) * 1.09f, (fabsf(ay) + fabsf(by)) * 1.09f,
				ax, ay, bx, by, 1.0f / det, mid
			};
		}
	}
}

void ClearStoredShadowMotionBoxes()
{
	g_boxCount    = 0u;
	g_vehPosCount = 0u;
}

bool HasActiveShadowMotionBoxes()
{
	return g_boxCount > 0u;
}

void ApplyStoredShadowMotionToMesh(mc::gfx::WorldIm3DVertex *verts, uint32_t numVerts,
                                   const uint16_t *indices, uint32_t numIndices)
{
	if (!verts || !indices || numVerts < 3u || numIndices < 3u || g_boxCount == 0u || numVerts > 4096u)
		return;

	static std::vector<uint16_t> s_parent;
	static std::vector<uint32_t> s_compMid;
	static std::vector<float>    s_sumX, s_sumY;
	static std::vector<uint32_t> s_cnt;
	s_parent.resize(numVerts);
	for (uint32_t i = 0; i < numVerts; ++i) s_parent[i] = static_cast<uint16_t>(i);

	auto findRoot = [&](uint16_t x) -> uint16_t {
		while (s_parent[x] != x) {
			s_parent[x] = s_parent[s_parent[x]];
			x = s_parent[x];
		}
		return x;
	};
	auto unite = [&](uint16_t a, uint16_t b) {
		a = findRoot(a); b = findRoot(b);
		if (a != b) s_parent[b] = a;
	};

	for (uint32_t i = 0; i + 2u < numIndices; i += 3u) {
		const uint16_t i0 = indices[i], i1 = indices[i + 1u], i2 = indices[i + 2u];
		if (i0 >= numVerts || i1 >= numVerts || i2 >= numVerts) continue;
		unite(i0, i1);
		unite(i0, i2);
	}

	s_compMid.assign(numVerts, 0u);
	s_sumX.assign(numVerts, 0.0f);
	s_sumY.assign(numVerts, 0.0f);
	s_cnt.assign(numVerts, 0u);

	// Step 1: Exact affine UV-(0.5, 0.5) center recovery per connected polygon component!
	// Recovers exact CRegisteredShadow (cx, cy) to millimeter accuracy even on 30m unclipped road triangles.
	for (uint32_t i = 0; i + 2u < numIndices; i += 3u) {
		const uint16_t i0 = indices[i], i1 = indices[i + 1u], i2 = indices[i + 2u];
		if (i0 >= numVerts || i1 >= numVerts || i2 >= numVerts) continue;
		const uint16_t root = findRoot(i0);
		if (s_compMid[root] != 0u) continue;
		const auto &v0 = verts[i0], &v1 = verts[i1], &v2 = verts[i2];
		const float du1 = v1.u - v0.u, dv1 = v1.v - v0.v;
		const float du2 = v2.u - v0.u, dv2 = v2.v - v0.v;
		const float det = du1 * dv2 - dv1 * du2;
		if (fabsf(det) > 1e-6f) {
			const float invDet = 1.0f / det;
			const float a = ((0.5f - v0.u) * dv2 - (0.5f - v0.v) * du2) * invDet;
			const float b = (du1 * (0.5f - v0.v) - dv1 * (0.5f - v0.u)) * invDet;
			const float rx = v0.posW[0] + a * (v1.posW[0] - v0.posW[0]) + b * (v2.posW[0] - v0.posW[0]);
			const float ry = v0.posW[1] + a * (v1.posW[1] - v0.posW[1]) + b * (v2.posW[1] - v0.posW[1]);
			const uint32_t mid = MatchBoxByPoint(rx, ry, 0.25f);
			if (mid != 0u) s_compMid[root] = mid;
		}
	}

	// Step 2: Accumulate component centroids for fallback OBB matching if UV was degenerate.
	for (uint32_t v = 0; v < numVerts; ++v) {
		const uint16_t root = findRoot(static_cast<uint16_t>(v));
		if (s_compMid[root] == 0u) {
			s_sumX[root] += verts[v].posW[0];
			s_sumY[root] += verts[v].posW[1];
			++s_cnt[root];
		}
	}
	for (uint32_t v = 0; v < numVerts; ++v) {
		if (s_parent[v] == v && s_compMid[v] == 0u && s_cnt[v] > 0u) {
			const float inv = 1.0f / static_cast<float>(s_cnt[v]);
			s_compMid[v] = MatchBoxByObb(s_sumX[v] * inv, s_sumY[v] * inv);
		}
	}

	// Step 3: Stamp uniform motionId across all vertices of each polygon component (ZERO mid-triangle tearing!).
	for (uint32_t v = 0; v < numVerts; ++v) {
		const uint32_t mid = s_compMid[findRoot(static_cast<uint16_t>(v))];
		if (mid != 0u) verts[v].motionId = mid;
	}
}

void ApplyVerifiedQuadParticleMotion(mc::gfx::WorldIm3DVertex *verts, uint32_t numVerts,
                                     const uint16_t *indices, uint32_t numIndices, uint64_t frameId)
{
	if (!verts || !indices || numVerts < 4u || (numVerts & 3u) != 0u) return;
	if (numIndices != (numVerts >> 2u) * 6u) return;

	auto &pmt = ParticleMotionTracker::Instance();
	for (uint32_t q = 0; q < numVerts; q += 4u) {
		const uint32_t triOff = (q >> 2u) * 6u;
		bool validQuad = true;
		for (uint32_t k = 0; k < 6u; ++k) {
			const uint16_t idx = indices[triOff + k];
			if (idx < q || idx >= q + 4u) { validQuad = false; break; }
		}
		if (!validQuad) continue;
		const float dx = verts[q + 2u].posW[0] - verts[q].posW[0];
		const float dy = verts[q + 2u].posW[1] - verts[q].posW[1];
		const float dz = verts[q + 2u].posW[2] - verts[q].posW[2];
		const float diagSq = dx * dx + dy * dy + dz * dz;
		if (diagSq > 16.0f) continue;
		const float cx = 0.25f * (verts[q].posW[0] + verts[q + 1u].posW[0] + verts[q + 2u].posW[0] + verts[q + 3u].posW[0]);
		const float cy = 0.25f * (verts[q].posW[1] + verts[q + 1u].posW[1] + verts[q + 2u].posW[1] + verts[q + 3u].posW[1]);
		const float cz = 0.25f * (verts[q].posW[2] + verts[q + 1u].posW[2] + verts[q + 2u].posW[2] + verts[q + 3u].posW[2]);
		const uint32_t qMid = pmt.TrackQuad(frameId, cx, cy, cz, diagSq);
		if (qMid != 0u)
			verts[q].motionId = verts[q + 1u].motionId = verts[q + 2u].motionId = verts[q + 3u].motionId = qMid;
	}
}

bool ApplyUnindexedQuadParticleMotion(mc::gfx::WorldIm3DVertex *verts, uint32_t numVerts, uint64_t frameId)
{
	if (!verts || numVerts < 6u || (numVerts % 6u) != 0u) return false;
	auto samePos = [](const mc::gfx::WorldIm3DVertex &a, const mc::gfx::WorldIm3DVertex &b) -> bool {
		const float dx = a.posW[0] - b.posW[0], dy = a.posW[1] - b.posW[1], dz = a.posW[2] - b.posW[2];
		return (dx * dx + dy * dy + dz * dz) <= 1e-4f;
	};
	// Verify first group is a 2-triangle quad (2 shared vertices between tri0 [0..2] and tri1 [3..5]).
	int shared0 = 0;
	for (uint32_t a = 0; a < 3u; ++a)
		for (uint32_t b = 3u; b < 6u; ++b)
			if (samePos(verts[a], verts[b])) { ++shared0; break; }
	if (shared0 < 2) return false;

	auto &pmt = ParticleMotionTracker::Instance();
	for (uint32_t q = 0; q < numVerts; q += 6u) {
		float minX = verts[q].posW[0], maxX = minX;
		float minY = verts[q].posW[1], maxY = minY;
		float minZ = verts[q].posW[2], maxZ = minZ;
		for (uint32_t k = 1u; k < 6u; ++k) {
			const float x = verts[q + k].posW[0], y = verts[q + k].posW[1], z = verts[q + k].posW[2];
			if (x < minX) minX = x; if (x > maxX) maxX = x;
			if (y < minY) minY = y; if (y > maxY) maxY = y;
			if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
		}
		const float dx = maxX - minX, dy = maxY - minY, dz = maxZ - minZ;
		const float diagSq = dx * dx + dy * dy + dz * dz;
		if (!(diagSq > 1e-6f) || diagSq > 16.0f) continue;
		const float cx = 0.5f * (minX + maxX), cy = 0.5f * (minY + maxY), cz = 0.5f * (minZ + maxZ);
		const uint32_t qMid = pmt.TrackQuad(frameId, cx, cy, cz, diagSq);
		if (qMid != 0u) {
			for (uint32_t k = 0u; k < 6u; ++k) verts[q + k].motionId = qMid;
		}
	}
	return true;
}

void ApplyIm3DStripParticleMotion(mc::gfx::WorldIm3DVertex *verts, uint32_t numVerts, uint64_t frameId)
{
	if (!verts || numVerts < 3u || numVerts > 256u) return;
	float minX = verts[0].posW[0], maxX = minX;
	float minY = verts[0].posW[1], maxY = minY;
	float minZ = verts[0].posW[2], maxZ = minZ;
	for (uint32_t i = 1u; i < numVerts; ++i) {
		const float x = verts[i].posW[0], y = verts[i].posW[1], z = verts[i].posW[2];
		if (x < minX) minX = x; if (x > maxX) maxX = x;
		if (y < minY) minY = y; if (y > maxY) maxY = y;
		if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
	}
	const float dx = maxX - minX, dy = maxY - minY, dz = maxZ - minZ;
	const float diagSq = dx * dx + dy * dy + dz * dz;
	if (!(diagSq > 1e-6f) || diagSq > 16.0f) return;
	const float cx = 0.5f * (minX + maxX), cy = 0.5f * (minY + maxY), cz = 0.5f * (minZ + maxZ);
	const uint32_t mid = ParticleMotionTracker::Instance().TrackQuad(frameId, cx, cy, cz, diagSq);
	if (mid != 0u) {
		for (uint32_t i = 0u; i < numVerts; ++i) verts[i].motionId = mid;
	}
}

bool IsSquareRadarActive()
{
	static uint64_t s_lastCheckMs = 0ull;
	static bool     s_isSquare    = false;
	const uint64_t nowMs = GetTickCount64();
	if (s_lastCheckMs == 0ull || nowMs - s_lastCheckMs >= 1000ull) {
		s_lastCheckMs = nowMs;
		static constexpr uint8_t kExpLimit[5] = { 0xA0u, 0xA1u, 0x67u, 0xBAu, 0x00u };
		static constexpr uint8_t kExpMask[6]  = { 0x55u, 0x8Bu, 0xECu, 0x83u, 0xE4u, 0xF8u };
		uint8_t curLimit[5]{}, curMask[6]{};
		const bool okLimit = SafeReadBytes(reinterpret_cast<const void *>(0x005832F0u), curLimit, 5) &&
		                     memcmp(curLimit, kExpLimit, 5) == 0;
		const bool okMask  = SafeReadBytes(reinterpret_cast<const void *>(0x00585700u), curMask, 6) &&
		                     memcmp(curMask, kExpMask, 6) == 0;
		s_isSquare = !(okLimit && okMask);
	}
	return s_isSquare;
}

} // namespace mc::retained
