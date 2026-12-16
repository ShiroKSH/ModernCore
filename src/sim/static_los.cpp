// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "static_los.h"
#include "../core/gta_addrs.h"
#include "../core/job_system.h"
#include "../core/log.h"
#include "../core/patch.h"
#include "../core/sentinel.h"

#include <algorithm>
#include <math.h>
#include <windows.h>

namespace mc::sim {

namespace {

constexpr int   kNumSectorsX       = 120;
constexpr int   kNumSectorsY       = 120;
constexpr int   kNumRepeatX        = 16;
constexpr int   kNumRepeatY        = 16;
constexpr float kSectorSize        = 50.0f;
constexpr float kSectorOrigin      = 60.0f;
constexpr int   kMaxDdaSteps       = 24;
constexpr int   kMaxListNodes      = 128;
constexpr int   kSeenCap           = 64;

struct PtrNodeRaw {
	void       *item;
	PtrNodeRaw *next;
};

struct SectorRaw {
	PtrNodeRaw *buildings;
	PtrNodeRaw *dummies;
};

struct RepeatSectorRaw {
	PtrNodeRaw *vehicles;
	PtrNodeRaw *peds;
	PtrNodeRaw *objects;
};

struct MatrixRaw {
	float rx, ry, rz, p0;
	float fx, fy, fz, p1;
	float ux, uy, uz, p2;
	float tx, ty, tz, p3;
};

struct ColBoxRaw {
	float   minV[3];
	float   maxV[3];
	uint8_t surf, piece, light, pad;
};

struct ColSphereRaw {
	float   center[3];
	float   radius;
	uint8_t surf, piece, light, pad;
};

struct ColTriRaw {
	uint16_t a, b, c;
	uint8_t  surf, light;
};

struct ColDataRaw {
	uint16_t      nSpheres;
	uint16_t      nBoxes;
	uint16_t      nTriangles;
	uint8_t       nLines;
	uint8_t       flags;
	ColSphereRaw *spheres;
	ColBoxRaw    *boxes;
	void         *lines;
	int16_t     (*verts)[3];
	ColTriRaw    *tris;
};

struct ColModelRaw {
	float       boxMin[3];
	float       boxMax[3];
	float       sphereCenter[3];
	float       sphereRadius;
	uint8_t     level;
	uint8_t     flags;
	uint16_t    pad;
	ColDataRaw *colData;
};

struct EntityXform {
	float rx, ry, rz;
	float fx, fy, fz;
	float ux, uy, uz;
	float tx, ty, tz;
};

bool RayIntersectsAabb(const float o[3], const float d[3], const float bmin[3], const float bmax[3],
                       float tMin, float tMax)
{
	for (int i = 0; i < 3; ++i) {
		if (fabsf(d[i]) < 1e-7f) {
			if (o[i] < bmin[i] || o[i] > bmax[i]) return false;
		} else {
			const float invD = 1.0f / d[i];
			float t0 = (bmin[i] - o[i]) * invD;
			float t1 = (bmax[i] - o[i]) * invD;
			if (t0 > t1) { const float tmp = t0; t0 = t1; t1 = tmp; }
			if (t0 > tMin) tMin = t0;
			if (t1 < tMax) tMax = t1;
			if (tMin > tMax) return false;
		}
	}
	return tMax >= tMin;
}

bool RayIntersectsSphere(const float o[3], const float d[3], const float c[3], float r,
                         float tMin, float tMax)
{
	const float ocx = o[0] - c[0];
	const float ocy = o[1] - c[1];
	const float ocz = o[2] - c[2];
	const float a = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
	if (a < 1e-9f) return false;
	const float b = ocx * d[0] + ocy * d[1] + ocz * d[2];
	const float cc = ocx * ocx + ocy * ocy + ocz * ocz - r * r;
	const float disc = b * b - a * cc;
	if (disc < 0.0f) return false;
	const float sq = sqrtf(disc);
	const float invA = 1.0f / a;
	const float t0 = (-b - sq) * invA;
	if (t0 >= tMin && t0 <= tMax) return true;
	const float t1 = (-b + sq) * invA;
	return (t1 >= tMin && t1 <= tMax);
}

bool RayIntersectsTri(const float o[3], const float d[3],
                      const float v0[3], const float v1[3], const float v2[3],
                      float tMin, float tMax)
{
	const float e1x = v1[0] - v0[0], e1y = v1[1] - v0[1], e1z = v1[2] - v0[2];
	const float e2x = v2[0] - v0[0], e2y = v2[1] - v0[1], e2z = v2[2] - v0[2];
	const float hx = d[1] * e2z - d[2] * e2y;
	const float hy = d[2] * e2x - d[0] * e2z;
	const float hz = d[0] * e2y - d[1] * e2x;
	const float a = e1x * hx + e1y * hy + e1z * hz;
	if (fabsf(a) < 1e-7f) return false;
	const float f = 1.0f / a;
	const float sx = o[0] - v0[0], sy = o[1] - v0[1], sz = o[2] - v0[2];
	const float u = f * (sx * hx + sy * hy + sz * hz);
	if (u < 0.0f || u > 1.0f) return false;
	const float qx = sy * e1z - sz * e1y;
	const float qy = sz * e1x - sx * e1z;
	const float qz = sx * e1y - sy * e1x;
	const float v = f * (d[0] * qx + d[1] * qy + d[2] * qz);
	if (v < 0.0f || u + v > 1.0f) return false;
	const float t = f * (e2x * qx + e2y * qy + e2z * qz);
	return t >= tMin && t <= tMax;
}

bool ReadEntityTransformReadOnly(const uint8_t *ent, EntityXform &xf)
{
	const auto *matPtr = *reinterpret_cast<const MatrixRaw *const *>(ent + 0x14);
	if (matPtr) {
		xf.rx = matPtr->rx; xf.ry = matPtr->ry; xf.rz = matPtr->rz;
		xf.fx = matPtr->fx; xf.fy = matPtr->fy; xf.fz = matPtr->fz;
		xf.ux = matPtr->ux; xf.uy = matPtr->uy; xf.uz = matPtr->uz;
		xf.tx = matPtr->tx; xf.ty = matPtr->ty; xf.tz = matPtr->tz;
		return true;
	}
	const auto *pl = reinterpret_cast<const float *>(ent + 0x04);
	const float h = pl[3];
	const float c = cosf(h);
	const float s = sinf(h);
	// CSimpleTransform: right=(cos,sin,0), fwd=(-sin,cos,0), up=(0,0,1)
	xf.rx =  c; xf.ry = s; xf.rz = 0.0f;
	xf.fx = -s; xf.fy = c; xf.fz = 0.0f;
	xf.ux = 0.0f; xf.uy = 0.0f; xf.uz = 1.0f;
	xf.tx = pl[0]; xf.ty = pl[1]; xf.tz = pl[2];
	return true;
}

bool TestEntityCollision(const uint8_t *ent, const ModelInfoTable &miTable,
                         const float worldO[3], const float worldD[3], float tMin, float tMax)
{
	if (!ent) return false;
	const uint32_t flags = *reinterpret_cast<const uint32_t *>(ent + 0x1C);
	if ((flags & 1u) == 0u) return false; // !bUsesCollision

	const uint32_t modelId = miTable.uint16Index
		? static_cast<uint32_t>(*reinterpret_cast<const uint16_t *>(ent + 0x22))
		: static_cast<uint32_t>(static_cast<int32_t>(*reinterpret_cast<const int16_t *>(ent + 0x22)));
	if (miTable.count <= 0 || modelId >= static_cast<uint32_t>(miTable.count)) return false;

	const auto *mi = reinterpret_cast<const uint8_t *>(miTable.ptrs[modelId]);
	if (!mi) return false;
	const auto *col = *reinterpret_cast<const ColModelRaw *const *>(mi + 0x14);
	if (!col || !col->colData) return false;

	EntityXform xf{};
	ReadEntityTransformReadOnly(ent, xf);

	// Transform ray into entity-local space using transpose of orthonormal basis (read-only, zero allocations).
	const float dx0 = worldO[0] - xf.tx;
	const float dy0 = worldO[1] - xf.ty;
	const float dz0 = worldO[2] - xf.tz;
	const float locO[3] = {
		dx0 * xf.rx + dy0 * xf.ry + dz0 * xf.rz,
		dx0 * xf.fx + dy0 * xf.fy + dz0 * xf.fz,
		dx0 * xf.ux + dy0 * xf.uy + dz0 * xf.uz
	};
	const float locD[3] = {
		worldD[0] * xf.rx + worldD[1] * xf.ry + worldD[2] * xf.rz,
		worldD[0] * xf.fx + worldD[1] * xf.fy + worldD[2] * xf.fz,
		worldD[0] * xf.ux + worldD[1] * xf.uy + worldD[2] * xf.uz
	};

	if (!RayIntersectsAabb(locO, locD, col->boxMin, col->boxMax, tMin, tMax))
		return false;

	const ColDataRaw *cd = col->colData;
	if (cd->nBoxes > 0 && cd->boxes) {
		const uint16_t nb = (std::min)(cd->nBoxes, static_cast<uint16_t>(512u));
		for (uint16_t i = 0; i < nb; ++i) {
			if (RayIntersectsAabb(locO, locD, cd->boxes[i].minV, cd->boxes[i].maxV, tMin, tMax))
				return true;
		}
	}
	if (cd->nSpheres > 0 && cd->spheres) {
		const uint16_t ns = (std::min)(cd->nSpheres, static_cast<uint16_t>(256u));
		for (uint16_t i = 0; i < ns; ++i) {
			if (RayIntersectsSphere(locO, locD, cd->spheres[i].center, cd->spheres[i].radius, tMin, tMax))
				return true;
		}
	}
	if (cd->nTriangles > 0 && cd->tris && cd->verts) {
		constexpr float kInv128 = 1.0f / 128.0f;
		const uint16_t nt = (std::min)(cd->nTriangles, static_cast<uint16_t>(4096u));
		for (uint16_t i = 0; i < nt; ++i) {
			const ColTriRaw &tr = cd->tris[i];
			const int16_t *p0 = cd->verts[tr.a];
			const int16_t *p1 = cd->verts[tr.b];
			const int16_t *p2 = cd->verts[tr.c];
			const float v0[3] = { p0[0] * kInv128, p0[1] * kInv128, p0[2] * kInv128 };
			const float v1[3] = { p1[0] * kInv128, p1[1] * kInv128, p1[2] * kInv128 };
			const float v2[3] = { p2[0] * kInv128, p2[1] * kInv128, p2[2] * kInv128 };
			if (RayIntersectsTri(locO, locD, v0, v1, v2, tMin, tMax))
				return true;
		}
	}
	return false;
}

bool TestSectorList(PtrNodeRaw *head, const ModelInfoTable &miTable,
                    uintptr_t seen[kSeenCap], int &seenCount,
                    const float o[3], const float d[3], float tMin, float tMax)
{
	int steps = 0;
	for (PtrNodeRaw *n = head; reinterpret_cast<uintptr_t>(n) >= 0x10000u && steps < kMaxListNodes; n = n->next, ++steps) {
		const auto ptr = reinterpret_cast<uintptr_t>(n->item);
		if (ptr < 0x10000u) continue;
		bool dup = false;
		for (int i = 0; i < seenCount; ++i) {
			if (seen[i] == ptr) { dup = true; break; }
		}
		if (dup) continue;
		if (seenCount < kSeenCap) seen[seenCount++] = ptr;
		if (TestEntityCollision(reinterpret_cast<const uint8_t *>(ptr), miTable, o, d, tMin, tMax))
			return true;
	}
	return false;
}

uint8_t TraceSingleRaySeh(const float eye[3], const float tgt[3], const ModelInfoTable &miTable)
{
	__try {
		const float d[3] = { tgt[0] - eye[0], tgt[1] - eye[1], tgt[2] - eye[2] };
		const float distSq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
		if (distSq < 0.04f) return 1u;

		// Margin [0.02, 0.96] avoids self-occlusion against floor/wall the label sits on.
		const float tMin = 0.02f;
		const float tMax = 0.96f;

		const auto *sectors = reinterpret_cast<const SectorRaw *>(gta::kWorldSectors);
		const auto *rSectors = reinterpret_cast<const RepeatSectorRaw *>(gta::kWorldRepeatSectors);

		float fx0 = eye[0] / kSectorSize + kSectorOrigin;
		float fy0 = eye[1] / kSectorSize + kSectorOrigin;
		float fx1 = tgt[0] / kSectorSize + kSectorOrigin;
		float fy1 = tgt[1] / kSectorSize + kSectorOrigin;

		int x = static_cast<int>(floorf(fx0));
		int y = static_cast<int>(floorf(fy0));
		const int xEnd = static_cast<int>(floorf(fx1));
		const int yEnd = static_cast<int>(floorf(fy1));

		const float ddx = fx1 - fx0;
		const float ddy = fy1 - fy0;
		const int stepX = (ddx >= 0.0f) ? 1 : -1;
		const int stepY = (ddy >= 0.0f) ? 1 : -1;
		const float tDeltaX = (fabsf(ddx) > 1e-6f) ? fabsf(1.0f / ddx) : 1e30f;
		const float tDeltaY = (fabsf(ddy) > 1e-6f) ? fabsf(1.0f / ddy) : 1e30f;
		float tMaxX = (fabsf(ddx) > 1e-6f)
			? (((stepX > 0) ? (static_cast<float>(x + 1) - fx0) : (fx0 - static_cast<float>(x))) * tDeltaX)
			: 1e30f;
		float tMaxY = (fabsf(ddy) > 1e-6f)
			? (((stepY > 0) ? (static_cast<float>(y + 1) - fy0) : (fy0 - static_cast<float>(y))) * tDeltaY)
			: 1e30f;

		uintptr_t seen[kSeenCap]{};
		int seenCount = 0;

		for (int step = 0; step < kMaxDdaSteps; ++step) {
			if (x >= 0 && x < kNumSectorsX && y >= 0 && y < kNumSectorsY) {
				const SectorRaw &sec = sectors[x + y * kNumSectorsX];
				if (TestSectorList(sec.buildings, miTable, seen, seenCount, eye, d, tMin, tMax)) return 0u;
				if (TestSectorList(sec.dummies,   miTable, seen, seenCount, eye, d, tMin, tMax)) return 0u;
			}

			const RepeatSectorRaw &rsec = rSectors[(x & (kNumRepeatX - 1)) + (y & (kNumRepeatY - 1)) * kNumRepeatX];
			if (TestSectorList(rsec.objects, miTable, seen, seenCount, eye, d, tMin, tMax)) return 0u;

			if (x == xEnd && y == yEnd) break;
			if (tMaxX < tMaxY) {
				tMaxX += tDeltaX;
				x += stepX;
			} else {
				tMaxY += tDeltaY;
				y += stepY;
			}
		}
		return 1u;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return 1u; // Fail-open visible on any concurrent streaming pointer race
	}
}

struct BatchCtx {
	float               eye[3];
	const LosRayInput  *rays;
	uint8_t            *outVis;
	ModelInfoTable      miTable;
};

void LosWorkerChunk(uint32_t begin, uint32_t end, void *user)
{
	ScopedSehProbe probe;
	auto *c = static_cast<BatchCtx *>(user);
	for (uint32_t i = begin; i < end; ++i) {
		if (!c->rays[i].testLos) {
			c->outVis[i] = 1u;
		} else {
			c->outVis[i] = TraceSingleRaySeh(c->eye, c->rays[i].target, c->miTable);
		}
	}
}

uint8_t CallGtaLosSeh(const float eye[3], const float tgt[3])
{
	__try {
		using GtaLosFn = bool(__cdecl *)(const float *, const float *, bool, bool, bool, bool, bool, bool, bool);
		auto fn = reinterpret_cast<GtaLosFn>(gta::kWorldGetIsLineOfSightClear);
		return fn(eye, tgt, true, false, false, true, true, false, false) ? 1u : 0u;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return 1u;
	}
}

// FLA-safe cached LOS path (SimThread): uses GTA's own FLA-patched CWorld::GetIsLineOfSightClear
// with a lightweight temporal spatial cache so 3D labels run at full L5 GPU speed even with FLA.
void FlaCachedLosQueryBatch(const float eye[3], const LosRayInput *rays, uint32_t count, uint8_t *outVis)
{
	struct CacheSlot {
		uint64_t key;
		DWORD    tick;
		uint8_t  vis;
	};
	static constexpr uint32_t kCacheSize = 256u;
	static constexpr DWORD    kCacheTtlMs = 80u;
	static CacheSlot s_cache[kCacheSize]{};

	const DWORD now = GetTickCount();
	const int32_t ex = static_cast<int32_t>(floorf(eye[0] * 2.0f));
	const int32_t ey = static_cast<int32_t>(floorf(eye[1] * 2.0f));
	const int32_t ez = static_cast<int32_t>(floorf(eye[2] * 2.0f));

	for (uint32_t i = 0; i < count; ++i) {
		if (!rays[i].testLos) {
			outVis[i] = 1u;
			continue;
		}
		const float *t = rays[i].target;
		const int32_t tx = static_cast<int32_t>(floorf(t[0] * 4.0f));
		const int32_t ty = static_cast<int32_t>(floorf(t[1] * 4.0f));
		const int32_t tz = static_cast<int32_t>(floorf(t[2] * 4.0f));

		uint64_t h = 14695981039346656037ull;
		auto mix = [&](int32_t v) { h ^= static_cast<uint64_t>(static_cast<uint32_t>(v)); h *= 1099511628211ull; };
		mix(ex); mix(ey); mix(ez); mix(tx); mix(ty); mix(tz);
		if (h == 0ull) h = 1ull;

		CacheSlot &slot = s_cache[h & (kCacheSize - 1u)];
		if (slot.key == h && (now - slot.tick) <= kCacheTtlMs) {
			outVis[i] = slot.vis;
			continue;
		}
		const uint8_t vis = CallGtaLosSeh(eye, t);
		slot.key  = h;
		slot.tick = now;
		slot.vis  = vis;
		outVis[i] = vis;
	}
}

} // namespace

void PureStaticLosQueryBatch(const float eyePos[3], const LosRayInput *rays, uint32_t count,
                             uint8_t *outVisible)
{
	if (!rays || !outVisible || count == 0) return;

	const ModelInfoTable miTable = ProbeModelInfoTable();
	const bool hasLimitAdj = SentinelEnv().hasFLA ||
	                         (miTable.ptrs && reinterpret_cast<uintptr_t>(miTable.ptrs) != gta::kModelInfoPtrsDefault);
	if (hasLimitAdj) {
		if (IsGta10US()) {
			ScopedSehProbe probe;
			FlaCachedLosQueryBatch(eyePos, rays, count, outVisible);
		} else {
			for (uint32_t i = 0; i < count; ++i) outVisible[i] = 1u;
		}
		return;
	}

	BatchCtx ctx{};
	ctx.eye[0]  = eyePos[0];
	ctx.eye[1]  = eyePos[1];
	ctx.eye[2]  = eyePos[2];
	ctx.rays    = rays;
	ctx.outVis  = outVisible;
	ctx.miTable = miTable;
	if (!ctx.miTable.ptrs || ctx.miTable.count <= 0) {
		for (uint32_t i = 0; i < count; ++i) outVisible[i] = 1u;
		return;
	}

	if (count >= 8u) {
		JobSystem::Instance().ParallelFor(count, 4u, &LosWorkerChunk, &ctx);
	} else {
		LosWorkerChunk(0u, count, &ctx);
	}
}

} // namespace mc::sim
