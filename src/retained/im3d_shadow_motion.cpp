// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "retained/im3d_shadow_motion.h"

#include "core/config.h"
#include "core/gta_addrs.h"
#include "core/patch.h"
#include "core/rw_types.h"
#include "retained/motion_tracker.h"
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
constexpr uint32_t kMaxShadowBoxes  = 256u;

VehMotionPos    g_vehPos[kMaxVehMotionPos]{};
uint32_t        g_vehPosCount = 0u;
VehMotionPos    g_pedPos[kMaxVehMotionPos]{};
uint32_t        g_pedPosCount = 0u;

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

void RecordRenderedPedMotion(const float pos[3], uint32_t motionId)
{
	if (!pos || motionId == 0u || g_pedPosCount >= kMaxVehMotionPos) return;
	if (!isfinite(pos[0]) || !isfinite(pos[1]) || !isfinite(pos[2])) return;
	g_pedPos[g_pedPosCount++] = { pos[0], pos[1], pos[2], motionId };
}

const uint8_t *ResolveShadowsStoredArraySeh()
{
	static const uint8_t *s_cached = nullptr;
	if (s_cached) return s_cached;
	uintptr_t resolved = gta::kShadowsStoredArray;
	__try {
		// Probe CShadows::RenderStoredShadows (0x0070A9EE: `mov eax, asShadowsStored+0x32`; 0x0070AA10: `mov al, [ebp+asShadowsStored+0x32]`)
		// and StoreShadowToBeRendered (0x007073B0: `add eax, asShadowsStored`) for OLA/FLA-relocated shadow arrays.
		const auto *pMov = reinterpret_cast<const uint8_t *>(0x0070A9EEu);
		const auto *pLd  = reinterpret_cast<const uint8_t *>(0x0070AA10u);
		const auto *pAdd = reinterpret_cast<const uint8_t *>(0x007073B0u);
		uintptr_t candA = 0u, candB = 0u, candC = 0u;
		if (pMov[0] == 0xB8u) {
			uint32_t v = 0u; memcpy(&v, pMov + 1, 4);
			if (v > 0x10032u) candA = static_cast<uintptr_t>(v - 0x32u);
		}
		if (pLd[0] == 0x8Au && pLd[1] == 0x85u) {
			uint32_t v = 0u; memcpy(&v, pLd + 2, 4);
			if (v > 0x10032u) candB = static_cast<uintptr_t>(v - 0x32u);
		}
		if (pAdd[0] == 0x05u) {
			uint32_t v = 0u; memcpy(&v, pAdd + 1, 4);
			if (v > 0x10000u) candC = static_cast<uintptr_t>(v);
		}
		if (candA != 0u && (candA == candB || candA == candC)) resolved = candA;
		else if (candB != 0u && candB == candC)               resolved = candB;
		else if (candA != 0u && candA != gta::kShadowsStoredArray) resolved = candA;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		resolved = gta::kShadowsStoredArray;
	}
	s_cached = reinterpret_cast<const uint8_t *>(resolved);
	return s_cached;
}

void BuildStoredShadowMotionBoxes(const uint32_t *slotMotionIds, uint32_t slotCap)
{
	g_boxCount = 0u;
	if (!IsSubTickInterpActive()) return;
	const uint16_t cnt = *reinterpret_cast<const uint16_t *>(gta::kShadowsStoredCount);
	const uint8_t *arr = ResolveShadowsStoredArraySeh();
	for (uint16_t i = 0; i < cnt && i < kMaxShadowBoxes; ++i) {
		const uint8_t *s = arr + static_cast<size_t>(i) * 0x34u;
		const float cx = *reinterpret_cast<const float *>(s + 0x00u);
		const float cy = *reinterpret_cast<const float *>(s + 0x04u);
		const float cz = *reinterpret_cast<const float *>(s + 0x08u);
		uint32_t mid = (slotMotionIds && i < slotCap) ? slotMotionIds[i] : 0u;
		// Fallback for modded/unhooked vehicle shadows/neons (e.g. AmazingNeon / Evolve underglow):
		// match shadow center against rendered moving vehicle centers within 3.2m XY / 2.5m Z tolerance.
		if (mid == 0u && g_vehPosCount > 0u) {
			float bestD2 = 10.24f;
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
		if (mid == 0u && g_pedPosCount > 0u) {
			float bestD2 = 3.24f; // 1.8m XY / 2.2m Z for real-time ped shadows (shadows.asi)
			for (uint32_t p = 0; p < g_pedPosCount; ++p) {
				const float dx = cx - g_pedPos[p].x, dy = cy - g_pedPos[p].y, dz = cz - g_pedPos[p].z;
				if (fabsf(dz) > 2.2f) continue;
				const float d2 = dx * dx + dy * dy;
				if (d2 <= bestD2) { bestD2 = d2; mid = g_pedPos[p].motionId; }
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
	g_pedPosCount = 0u;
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
	// If a large unclipped road triangle's centroid fell outside the vehicle OBB, test individual component vertices.
	for (uint32_t v = 0; v < numVerts; ++v) {
		const uint16_t root = findRoot(static_cast<uint16_t>(v));
		if (s_compMid[root] == 0u) {
			const uint32_t mid = MatchBoxByObb(verts[v].posW[0], verts[v].posW[1]);
			if (mid != 0u) s_compMid[root] = mid;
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

uint32_t ResolveCoronaMotionIdImpl(uint64_t fid, float wx, float wy, float wz)
{
	if (!IsSubTickInterpActive()) return 0u;
	struct ActiveCor { float wx, wy, wz; const void *ent; uint32_t id; };
	struct CoronaPrev { uint32_t id = 0; uint64_t frame = 0; float pos[3]{}; };
	struct SpCor { float x, y, z; bool used; };
	static constexpr uint32_t kCorPrevSize = 2048u;
	static constexpr uint32_t kCorPrevMask = kCorPrevSize - 1u;
	static constexpr uint32_t kSpCap       = 512u;
	static const uint8_t     *s_corBase    = nullptr;
	static uint32_t           s_corMax     = 0u;
	static uint64_t           s_corCacheFid = UINT64_MAX;
	static std::vector<ActiveCor> s_activeCors;
	static uint32_t           s_corCursor  = 0u;
	static CoronaPrev         s_corPrev[kCorPrevSize]{};
	static SpCor              s_spBuf[2][kSpCap]{};
	static uint32_t           s_spCnt[2]{};
	static uint32_t           s_spCur      = 0u;
	static uint64_t           s_spFid      = UINT64_MAX;

	__try {
		if (s_corBase == nullptr) {
			const uint8_t *base = reinterpret_cast<const uint8_t *>(gta::kCoronasArray);
			uint32_t maxCoronas = 64u;
			const auto *code = reinterpret_cast<const uint8_t *>(0x006FAF41u);
			if (code[0] == 0xE9u) {
				int32_t rel = 0; memcpy(&rel, code + 1, 4);
				const uintptr_t tgt = 0x006FAF41u + 5u + static_cast<uintptr_t>(rel);
				if (tgt >= 0x10000u) code = reinterpret_cast<const uint8_t *>(tgt);
			}
			if (code[0] == 0xBFu) {
				uintptr_t ptrPlus38 = 0; memcpy(&ptrPlus38, code + 1, 4);
				if (ptrPlus38 >= 0x10038u) base = reinterpret_cast<const uint8_t *>(ptrPlus38 - 0x38u);
			}
			if (code[5] == 0xC7u && code[6] == 0x44u && code[7] == 0x24u && code[8] == 0x58u) {
				uint32_t cnt = 0; memcpy(&cnt, code + 9, 4);
				if (cnt >= 1u) maxCoronas = (cnt <= 4096u) ? cnt : 4096u;
			} else {
				// Probe CCoronas::Render loop end (0x006FB365: cmp edi, endPtr) for LimitAdjusters (OLA / EvolveLimits).
				const auto *endCode = reinterpret_cast<const uint8_t *>(0x006FB365u);
				if (endCode[0] == 0x81u && endCode[1] == 0xFFu) {
					uintptr_t endPtr = 0; memcpy(&endPtr, endCode + 2, 4);
					const uintptr_t startPtr = reinterpret_cast<uintptr_t>(base) + 0x38u;
					if (endPtr > startPtr) {
						const uint32_t cnt = static_cast<uint32_t>((endPtr - startPtr) / 0x3Cu);
						if (cnt >= 1u) maxCoronas = (cnt <= 4096u) ? cnt : 4096u;
					}
				} else if (base != reinterpret_cast<const uint8_t *>(gta::kCoronasArray)) {
					maxCoronas = 1024u;
				}
			}
			s_corBase = base;
			s_corMax  = maxCoronas;
		}
		if (s_corCacheFid != fid) {
			s_corCacheFid = fid;
			s_activeCors.clear();
			s_corCursor = 0u;
			for (uint32_t i = 0; i < s_corMax && s_activeCors.size() < 4096u; ++i) {
				const uint8_t *c = s_corBase + static_cast<size_t>(i) * 0x3Cu;
				const uint32_t id = *reinterpret_cast<const uint32_t *>(c + 0x0Cu);
				if (id == 0u) continue;
				const uint8_t *ent = *reinterpret_cast<const uint8_t *const *>(c + 0x38u);
				const float lx = *reinterpret_cast<const float *>(c + 0x00u);
				const float ly = *reinterpret_cast<const float *>(c + 0x04u);
				const float lz = *reinterpret_cast<const float *>(c + 0x08u);
				float ax = lx, ay = ly, az = lz;
				const void *validEnt = nullptr;
				if (ent && reinterpret_cast<uintptr_t>(ent) >= 0x10000u) {
					validEnt = ent;
					const uint8_t *mat = *reinterpret_cast<const uint8_t *const *>(ent + 0x14u);
					if (mat && reinterpret_cast<uintptr_t>(mat) >= 0x10000u) {
						const auto *m = reinterpret_cast<const rw::RwMatrix *>(mat);
						ax = lx * m->right.x + ly * m->up.x + lz * m->at.x + m->pos.x;
						ay = lx * m->right.y + ly * m->up.y + lz * m->at.y + m->pos.y;
						az = lx * m->right.z + ly * m->up.z + lz * m->at.z + m->pos.z;
					} else {
						ax += *reinterpret_cast<const float *>(ent + 0x04u);
						ay += *reinterpret_cast<const float *>(ent + 0x08u);
						az += *reinterpret_cast<const float *>(ent + 0x0Cu);
					}
				}
				s_activeCors.push_back({ ax, ay, az, validEnt, id });
			}
		}
		if (s_spFid != fid) {
			const bool consec = (s_spFid != UINT64_MAX && fid == s_spFid + 1u);
			s_spFid = fid;
			if (!consec) { s_spCnt[0] = 0u; s_spCnt[1] = 0u; s_spCur = 0u; }
			else {
				s_spCur ^= 1u; s_spCnt[s_spCur] = 0u;
				auto *prevA = s_spBuf[s_spCur ^ 1u];
				for (uint32_t i = 0; i < s_spCnt[s_spCur ^ 1u]; ++i) prevA[i].used = false;
			}
		}
		if (s_spCnt[s_spCur] < kSpCap) s_spBuf[s_spCur][s_spCnt[s_spCur]++] = { wx, wy, wz, false };

		const uint32_t actCnt = static_cast<uint32_t>(s_activeCors.size());
		const void *bestEnt = nullptr;
		uint32_t bestId = 0u;
		float bestPos[3]{ wx, wy, wz };
		float bestD2 = 0.09f;
		bool foundAny = false;
		for (uint32_t step = 0; step < 2u && (s_corCursor + step) < actCnt; ++step) {
			const auto &ac = s_activeCors[s_corCursor + step];
			const float dx = ac.wx - wx, dy = ac.wy - wy, dz = ac.wz - wz;
			const float d2 = dx * dx + dy * dy + dz * dz;
			if (d2 < 0.04f) {
				bestD2 = d2; bestEnt = ac.ent; bestId = ac.id;
				bestPos[0] = ac.wx; bestPos[1] = ac.wy; bestPos[2] = ac.wz;
				foundAny = true; s_corCursor = s_corCursor + step + 1u; break;
			}
		}
		if (!foundAny) {
			for (uint32_t i = 0; i < actCnt; ++i) {
				const auto &ac = s_activeCors[i];
				const float dx = ac.wx - wx, dy = ac.wy - wy, dz = ac.wz - wz;
				const float d2 = dx * dx + dy * dy + dz * dz;
				if (d2 < bestD2) {
					bestD2 = d2; bestEnt = ac.ent; bestId = ac.id;
					bestPos[0] = ac.wx; bestPos[1] = ac.wy; bestPos[2] = ac.wz;
					foundAny = true; s_corCursor = i + 1u;
				}
			}
		}
		if (foundAny && bestEnt)
			return MotionTracker::Instance().TrackEntity(bestEnt, fid);

		bool moved = false;
		float corDx = 0.0f, corDy = 0.0f, corDz = 0.0f;
		if (foundAny && bestId != 0u) {
			const uint32_t h0 = (bestId * 2654435761u) & kCorPrevMask;
			int freeSlot = -1, oldestSlot = static_cast<int>(h0);
			uint64_t oldestFrame = UINT64_MAX;
			for (uint32_t probe = 0; probe < 32u; ++probe) {
				const uint32_t slot = (h0 + probe) & kCorPrevMask;
				CoronaPrev &cp = s_corPrev[slot];
				if (cp.id == bestId) {
					if (cp.frame < fid && fid - cp.frame <= 2u) {
						const float invDt = (fid - cp.frame == 2u) ? 0.5f : 1.0f;
						corDx = (bestPos[0] - cp.pos[0]) * invDt;
						corDy = (bestPos[1] - cp.pos[1]) * invDt;
						corDz = (bestPos[2] - cp.pos[2]) * invDt;
						moved = (corDx * corDx + corDy * corDy + corDz * corDz) > 1e-4f;
					}
					cp.frame = fid; cp.pos[0] = bestPos[0]; cp.pos[1] = bestPos[1]; cp.pos[2] = bestPos[2];
					freeSlot = -2; break;
				}
				if (cp.id == 0u) { if (freeSlot < 0) freeSlot = static_cast<int>(slot); break; }
				if (freeSlot < 0 && cp.frame + 4u < fid) freeSlot = static_cast<int>(slot);
				if (cp.frame < oldestFrame) { oldestFrame = cp.frame; oldestSlot = static_cast<int>(slot); }
			}
			if (freeSlot >= 0) s_corPrev[freeSlot] = { bestId, fid, { bestPos[0], bestPos[1], bestPos[2] } };
			else if (freeSlot == -1) s_corPrev[oldestSlot] = { bestId, fid, { bestPos[0], bestPos[1], bestPos[2] } };
		}
		// Universal spatial+velocity fallback (handles LimitAdjuster-relocated aCoronas & unattached/ephemeral headlight IDs).
		if (!moved) {
			const uint32_t prevI = s_spCur ^ 1u;
			const uint32_t prevC = s_spCnt[prevI];
			auto *prevA = s_spBuf[prevI];
			// First verify this corona is not stationary (streetlamp/traffic light).
			for (uint32_t i = 0; i < prevC; ++i) {
				const float sx = wx - prevA[i].x, sy = wy - prevA[i].y, sz = wz - prevA[i].z;
				if (sx * sx + sy * sy + sz * sz <= 1e-4f) return 0u;
			}
			// Match against nearest moving vehicle's predicted prev position!
			const uint32_t nearVeh = MotionTracker::Instance().FindNearestVehicleMotionId(wx, wy, wz, 20.25f);
			float predX = wx, predY = wy, predZ = wz;
			if (nearVeh != 0u) {
				float nd[3]{};
				if (MotionTracker::Instance().GetDeltaNegPos(nearVeh, nd)) {
					predX += nd[0]; predY += nd[1]; predZ += nd[2];
				}
			}
			int bestIdx = -1;
			float bestSpD2 = 1.0f;
			for (uint32_t i = 0; i < prevC; ++i) {
				if (prevA[i].used) continue;
				const float px = prevA[i].x - predX, py = prevA[i].y - predY, pz = prevA[i].z - predZ;
				const float d2 = px * px + py * py + pz * pz;
				if (d2 < bestSpD2) { bestSpD2 = d2; bestIdx = static_cast<int>(i); }
			}
			if (bestIdx >= 0) {
				prevA[bestIdx].used = true;
				corDx = wx - prevA[bestIdx].x; corDy = wy - prevA[bestIdx].y; corDz = wz - prevA[bestIdx].z;
				moved = (corDx * corDx + corDy * corDy + corDz * corDz) > 1e-4f;
			}
		}
		if (!moved) return 0u;
		if (const uint32_t vMid = MotionTracker::Instance().FindNearestVehicleMotionIdByVelocity(
			    bestPos[0], bestPos[1], bestPos[2], corDx, corDy, corDz, 20.25f))
			return vMid;
		return MotionTracker::Instance().FindNearestMovingMotionIdByVelocity(
			bestPos[0], bestPos[1], bestPos[2], corDx, corDy, corDz, 16.0f);
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return 0u;
	}
}

} // namespace mc::retained
