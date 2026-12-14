// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "math_sse2.h"

#include <immintrin.h>
#include <malloc.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace mc::sim {

namespace {

struct Vec3 { float x, y, z; };
struct ColLine { Vec3 start; float pad0; Vec3 end; float pad1; };
struct ColSphereMin { float x, y, z, r; };
struct CompressedVec { int16_t x, y, z; };
struct ColTriangle { uint16_t a, b, c; uint8_t material, light; };
struct ColTrianglePlane { int16_t nx, ny, nz, dist; uint8_t orient; uint8_t pad; };
struct ColPoint {
	Vec3 point;
	float pad0;
	Vec3 normal;
	float pad1;
	uint8_t surfA;
	uint8_t pieceA;
	uint8_t lightA;
	uint8_t surfB;
	uint8_t pieceB;
	uint8_t lightB;
	uint16_t pad2;
	float depth;
};
struct StoredCollPoly {
	Vec3 verts[3];
	uint8_t valid;
	uint8_t pad[3];
	uint32_t light;
};

constexpr float kInv4096 = 1.0f / 4096.0f;
constexpr float kInv128  = 1.0f / 128.0f;

__forceinline __m128 UnpackInt16x4(const void *p) noexcept
{
	__m128i w = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p));
	__m128i d = _mm_srai_epi32(_mm_unpacklo_epi16(w, w), 16);
	return _mm_cvtepi32_ps(d);
}

__forceinline Vec3 UnpackVert(const CompressedVec &v) noexcept
{
	return { v.x * kInv128, v.y * kInv128, v.z * kInv128 };
}

__forceinline float Dot3(__m128 a, __m128 b) noexcept
{
	__m128 p = _mm_mul_ps(a, b);
	__m128 y = _mm_shuffle_ps(p, p, _MM_SHUFFLE(1, 1, 1, 1));
	__m128 z = _mm_movehl_ps(p, p);
	return _mm_cvtss_f32(_mm_add_ss(_mm_add_ss(p, y), z));
}

__forceinline bool PointInTri2D(uint8_t orient, const CompressedVec &va, const CompressedVec &vb,
                                const CompressedVec &vc, float px, float py, float pz) noexcept
{
	float au, av, v1u, v1v, v2u, v2v, pu, pv;
	switch (orient) {
	case 0: au = va.y; av = va.z; v1u = vb.y; v1v = vb.z; v2u = vc.y; v2v = vc.z; pu = py; pv = pz; break;
	case 1: au = va.y; av = va.z; v1u = vc.y; v1v = vc.z; v2u = vb.y; v2v = vb.z; pu = py; pv = pz; break;
	case 2: au = va.z; av = va.x; v1u = vb.z; v1v = vb.x; v2u = vc.z; v2v = vc.x; pu = pz; pv = px; break;
	case 3: au = va.z; av = va.x; v1u = vc.z; v1v = vc.x; v2u = vb.z; v2v = vb.x; pu = pz; pv = px; break;
	case 4: au = va.x; av = va.y; v1u = vb.x; v1v = vb.y; v2u = vc.x; v2v = vc.y; pu = px; pv = py; break;
	case 5: au = va.x; av = va.y; v1u = vc.x; v1v = vc.y; v2u = vb.x; v2v = vb.y; pu = px; pv = py; break;
	default: return false;
	}
	const float du = pu - au, dv = pv - av;
	if ((v2u - au) * dv - (v2v - av) * du < 0.0f) return false;
	if ((v1u - au) * dv - (v1v - av) * du > 0.0f) return false;
	return ((pv - v2v) * (v1u - v2u) - (pu - v2u) * (v1v - v2v) >= 0.0f);
}

__forceinline bool IsSeeThroughFast(uint8_t mat) noexcept
{
	return ((*reinterpret_cast<const uint32_t *>(0x00B79538u + 0x94u + static_cast<uint32_t>(mat) * 12u) >> 12u) & 1u) != 0u;
}

__forceinline bool IsShootThroughFast(uint8_t mat) noexcept
{
	return ((*reinterpret_cast<const uint32_t *>(0x00B79538u + 0x94u + static_cast<uint32_t>(mat) * 12u) >> 13u) & 1u) != 0u;
}

struct alignas(16) SoaPlaneQuad {
	float nx[4], ny[4], nz[4], d32[4];
};

struct SoaPlaneCacheEntry {
	const ColTrianglePlane *planes = nullptr;
	int32_t                 nTris  = 0;
	uint64_t                sig0   = 0;
	uint64_t                sigEnd = 0;
	uint32_t                nQuads = 0;
	SoaPlaneQuad           *quads  = nullptr;
};

constexpr uint32_t kSoaPlaneCacheSlots = 2048u;
constexpr int32_t  kSoaCacheMinTris    = 4;
constexpr int32_t  kSoaCacheMaxTris    = 16384;
constexpr size_t   kSoaMaxTotalBytes   = 16u * 1024u * 1024u;
SoaPlaneCacheEntry g_soaPlaneCache[kSoaPlaneCacheSlots]{};
size_t             g_soaTotalBytes = 0u;

__forceinline uint64_t ReadPlaneSig(const ColTrianglePlane *p) noexcept
{
	uint64_t v = 0;
	memcpy(&v, p, 8);
	return v;
}

const SoaPlaneQuad *GetOrBuildSoaPlanes(const ColTrianglePlane *planes, int32_t nTris) noexcept
{
	if (nTris < kSoaCacheMinTris || nTris > kSoaCacheMaxTris)
		return nullptr;
	const uint64_t sig0   = ReadPlaneSig(&planes[0]);
	const uint64_t sigEnd = ReadPlaneSig(&planes[nTris - 1]);
	const uint32_t h = (static_cast<uint32_t>(reinterpret_cast<uintptr_t>(planes) >> 4u) ^
	                    (static_cast<uint32_t>(nTris) * 2654435761u)) & (kSoaPlaneCacheSlots - 1u);
	SoaPlaneCacheEntry &e = g_soaPlaneCache[h];
	if (e.planes == planes && e.nTris == nTris && e.sig0 == sig0 && e.sigEnd == sigEnd && e.quads)
		return e.quads;

	const uint32_t nQuads = static_cast<uint32_t>(nTris >> 2);
	if (e.nQuads < nQuads || !e.quads) {
		const size_t oldBytes = static_cast<size_t>(e.nQuads) * sizeof(SoaPlaneQuad);
		const size_t newBytes = static_cast<size_t>(nQuads) * sizeof(SoaPlaneQuad);
		if (g_soaTotalBytes - oldBytes + newBytes > kSoaMaxTotalBytes)
			return nullptr;
		if (e.quads) {
			_aligned_free(e.quads);
			g_soaTotalBytes -= oldBytes;
		}
		e.quads  = static_cast<SoaPlaneQuad *>(_aligned_malloc(newBytes, 16));
		e.nQuads = e.quads ? nQuads : 0u;
		if (e.quads) g_soaTotalBytes += newBytes;
	}
	if (!e.quads) return nullptr;

	const __m128 v32 = _mm_set1_ps(32.0f);
	for (uint32_t q = 0; q < nQuads; ++q) {
		const int32_t base = static_cast<int32_t>(q << 2);
		__m128 p0 = UnpackInt16x4(&planes[base + 0]);
		__m128 p1 = UnpackInt16x4(&planes[base + 1]);
		__m128 p2 = UnpackInt16x4(&planes[base + 2]);
		__m128 p3 = UnpackInt16x4(&planes[base + 3]);
		_MM_TRANSPOSE4_PS(p0, p1, p2, p3);
		_mm_store_ps(e.quads[q].nx,  p0);
		_mm_store_ps(e.quads[q].ny,  p1);
		_mm_store_ps(e.quads[q].nz,  p2);
		_mm_store_ps(e.quads[q].d32, _mm_mul_ps(p3, v32));
	}
	e.planes = planes;
	e.nTris  = nTris;
	e.sig0   = sig0;
	e.sigEnd = sigEnd;
	return e.quads;
}

__forceinline bool TestCrossingTriInline(int32_t idx, float s0, float s1,
                                         const CompressedVec *verts, const ColTriangle *tris,
                                         const ColTrianglePlane *planes, __m128 vSt, __m128 vDir,
                                         __m128 vPlaneScale, __m128 v128,
                                         float &maxT, ColPoint *colPoint, StoredCollPoly *collPoly,
                                         uint32_t bCheckSeeThrough, uint32_t bCheckShootThrough) noexcept
{
	const float denom  = s1 - s0;
	const float absDen = fabsf(denom);
	if (!(absDen > 0.0f && maxT > 0.0f && fabsf(s0) < maxT * absDen)) return false;

	const ColTriangle &tri = tris[idx];
	if (bCheckSeeThrough && IsSeeThroughFast(tri.material)) return false;
	if (bCheckShootThrough && IsShootThroughFast(tri.material)) return false;

	const float t = -s0 / denom;
	if (!(t < maxT)) return false;

	const __m128 vP    = _mm_add_ps(vSt, _mm_mul_ps(vDir, _mm_set1_ps(t)));
	const __m128 vP128 = _mm_mul_ps(vP, v128);
	const float px = _mm_cvtss_f32(vP128);
	const float py = _mm_cvtss_f32(_mm_shuffle_ps(vP128, vP128, _MM_SHUFFLE(1, 1, 1, 1)));
	const float pz = _mm_cvtss_f32(_mm_movehl_ps(vP128, vP128));

	const CompressedVec &va = verts[tri.a], &vb = verts[tri.b], &vc = verts[tri.c];
	if (!PointInTri2D(planes[idx].orient, va, vb, vc, px, py, pz)) return false;

	const __m128 pl = _mm_mul_ps(_mm_mul_ps(UnpackInt16x4(&planes[idx]), vPlaneScale), _mm_set1_ps(kInv4096));
	_mm_storel_pi(reinterpret_cast<__m64 *>(&colPoint->point.x), vP);
	_mm_store_ss(&colPoint->point.z, _mm_movehl_ps(vP, vP));
	_mm_storel_pi(reinterpret_cast<__m64 *>(&colPoint->normal.x), pl);
	_mm_store_ss(&colPoint->normal.z, _mm_movehl_ps(pl, pl));
	colPoint->surfA  = 0;
	colPoint->pieceA = 0;
	colPoint->surfB  = tri.material;
	colPoint->pieceB = 0;
	colPoint->lightB = tri.light;

	if (collPoly) {
		collPoly->verts[0] = UnpackVert(va);
		collPoly->verts[1] = UnpackVert(vb);
		collPoly->verts[2] = UnpackVert(vc);
		collPoly->valid    = 1;
		collPoly->light    = tri.light;
	} else {
		++(*reinterpret_cast<uint32_t *>(0x009655D0u));
	}
	maxT = t;
	return true;
}

__forceinline bool RayHitsBoxSlab(const float *box, float sx, float sy, float sz,
                                  float invX, float invY, float invZ, uint32_t zeroMask, float maxT) noexcept
{
	static constexpr float kPad = 1e-3f;
	float tMin = 0.0f;
	float tMax = maxT;
	if (zeroMask & 1u) {
		if (sx < box[0] - kPad || sx > box[3] + kPad) return false;
	} else {
		float t0 = (box[0] - kPad - sx) * invX;
		float t1 = (box[3] + kPad - sx) * invX;
		if (t0 > t1) { const float tmp = t0; t0 = t1; t1 = tmp; }
		if (t0 > tMin) tMin = t0;
		if (t1 < tMax) tMax = t1;
		if (tMin > tMax) return false;
	}
	if (zeroMask & 2u) {
		if (sy < box[1] - kPad || sy > box[4] + kPad) return false;
	} else {
		float t0 = (box[1] - kPad - sy) * invY;
		float t1 = (box[4] + kPad - sy) * invY;
		if (t0 > t1) { const float tmp = t0; t0 = t1; t1 = tmp; }
		if (t0 > tMin) tMin = t0;
		if (t1 < tMax) tMax = t1;
		if (tMin > tMax) return false;
	}
	if (zeroMask & 4u) {
		if (sz < box[2] - kPad || sz > box[5] + kPad) return false;
	} else {
		float t0 = (box[2] - kPad - sz) * invZ;
		float t1 = (box[5] + kPad - sz) * invZ;
		if (t0 > t1) { const float tmp = t0; t0 = t1; t1 = tmp; }
		if (t0 > tMin) tMin = t0;
		if (t1 < tMax) tMax = t1;
		if (tMin > tMax) return false;
	}
	return true;
}

__forceinline bool TestSphereTriVertsInline(float cx, float cy, float cz, float r2,
                                            const CompressedVec *verts, const ColTriangle *tri) noexcept
{
	const Vec3 a = UnpackVert(verts[tri->a]), b = UnpackVert(verts[tri->b]), c = UnpackVert(verts[tri->c]);
	const float abx = b.x - a.x, aby = b.y - a.y, abz = b.z - a.z;
	const float acx = c.x - a.x, acy = c.y - a.y, acz = c.z - a.z;
	const float apx = cx - a.x,  apy = cy - a.y,  apz = cz - a.z;
	auto hitPt = [&](float qx, float qy, float qz) {
		const float dx = cx - qx, dy = cy - qy, dz = cz - qz;
		return dx * dx + dy * dy + dz * dz <= r2;
	};
	const float d1 = abx * apx + aby * apy + abz * apz;
	const float d2 = acx * apx + acy * apy + acz * apz;
	if (d1 <= 0.0f && d2 <= 0.0f) return hitPt(a.x, a.y, a.z);
	const float bpx = cx - b.x, bpy = cy - b.y, bpz = cz - b.z;
	const float d3 = abx * bpx + aby * bpy + abz * bpz;
	const float d4 = acx * bpx + acy * bpy + acz * bpz;
	if (d3 >= 0.0f && d4 <= d3) return hitPt(b.x, b.y, b.z);
	const float vc = d1 * d4 - d3 * d2;
	if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
		const float v = d1 / (d1 - d3);
		return hitPt(a.x + v * abx, a.y + v * aby, a.z + v * abz);
	}
	const float cpx = cx - c.x, cpy = cy - c.y, cpz = cz - c.z;
	const float d5 = abx * cpx + aby * cpy + abz * cpz;
	const float d6 = acx * cpx + acy * cpy + acz * cpz;
	if (d6 >= 0.0f && d5 <= d6) return hitPt(c.x, c.y, c.z);
	const float vb = d5 * d2 - d1 * d6;
	if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
		const float w = d2 / (d2 - d6);
		return hitPt(a.x + w * acx, a.y + w * acy, a.z + w * acz);
	}
	const float va = d3 * d6 - d5 * d4;
	if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
		const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
		return hitPt(b.x + w * (c.x - b.x), b.y + w * (c.y - b.y), b.z + w * (c.z - b.z));
	}
	return true;
}

void RunLineOfSightTriLoopImpl(const uint8_t *colData, const void *linePtr,
                               float *maxTouchDist, void *colPointPtr, StoredCollPoly *collPoly,
                               uint32_t bCheckSeeThrough, uint32_t bCheckShootThrough)
{
	const int32_t nTris = *reinterpret_cast<const int16_t *>(colData + 0x04u);
	if (nTris <= 0) return;
	const auto *verts  = *reinterpret_cast<const CompressedVec *const *>(colData + 0x14u);
	const auto *tris   = *reinterpret_cast<const ColTriangle *const *>(colData + 0x18u);
	const auto *planes = *reinterpret_cast<const ColTrianglePlane *const *>(colData + 0x1Cu);
	if (!verts || !tris || !planes) return;

	const auto *line = static_cast<const ColLine *>(linePtr);
	auto *colPoint   = static_cast<ColPoint *>(colPointPtr);
	float maxT       = *maxTouchDist;
	if (!(maxT > 0.0f)) return;

	const __m128 vSt         = _mm_loadu_ps(&line->start.x);
	const __m128 vEn         = _mm_loadu_ps(&line->end.x);
	const __m128 vDir        = _mm_sub_ps(vEn, vSt);
	const __m128 vPlaneScale = _mm_set_ps(32.0f, 1.0f, 1.0f, 1.0f);
	const __m128 v128        = _mm_set1_ps(128.0f);

	const float sx = line->start.x, sy = line->start.y, sz = line->start.z;
	const float dx = line->end.x - sx, dy = line->end.y - sy, dz = line->end.z - sz;
	const __m128 vStX  = _mm_set1_ps(sx), vStY = _mm_set1_ps(sy), vStZ = _mm_set1_ps(sz);
	const __m128 vDx   = _mm_set1_ps(dx), vDy  = _mm_set1_ps(dy), vDz  = _mm_set1_ps(dz);
	const float effMax = (maxT < 1.0f) ? maxT : 1.0f;
	__m128 vMaxT       = _mm_set1_ps(effMax);
	__m128 vEnX        = _mm_add_ps(vStX, _mm_mul_ps(vDx, vMaxT));
	__m128 vEnY        = _mm_add_ps(vStY, _mm_mul_ps(vDy, vMaxT));
	__m128 vEnZ        = _mm_add_ps(vStZ, _mm_mul_ps(vDz, vMaxT));
	const __m128 v32   = _mm_set1_ps(32.0f);
	const __m128 vZero = _mm_setzero_ps();

	const SoaPlaneQuad *const cached = GetOrBuildSoaPlanes(planes, nTris);
	const int32_t cachedEnd = nTris & ~3;

	auto updateClampEnd = [&]() {
		vMaxT = _mm_set1_ps(maxT);
		vEnX  = _mm_add_ps(vStX, _mm_mul_ps(vDx, vMaxT));
		vEnY  = _mm_add_ps(vStY, _mm_mul_ps(vDy, vMaxT));
		vEnZ  = _mm_add_ps(vStZ, _mm_mul_ps(vDz, vMaxT));
	};

	auto testQuad = [&](int32_t baseIdx, __m128 p0, __m128 p1, __m128 p2, __m128 vDist) {
		const __m128 vS0 = _mm_sub_ps(_mm_add_ps(_mm_add_ps(_mm_mul_ps(p0, vStX), _mm_mul_ps(p1, vStY)), _mm_mul_ps(p2, vStZ)), vDist);
		const __m128 vS1 = _mm_sub_ps(_mm_add_ps(_mm_add_ps(_mm_mul_ps(p0, vEnX), _mm_mul_ps(p1, vEnY)), _mm_mul_ps(p2, vEnZ)), vDist);
		const int mask   = _mm_movemask_ps(_mm_cmple_ps(_mm_mul_ps(vS0, vS1), vZero));
		if (mask == 0) return;
		const __m128 vS1Full = _mm_add_ps(vS0, _mm_add_ps(_mm_add_ps(_mm_mul_ps(p0, vDx), _mm_mul_ps(p1, vDy)), _mm_mul_ps(p2, vDz)));
		alignas(16) float s0Arr[4], s1Arr[4];
		_mm_store_ps(s0Arr, vS0);
		_mm_store_ps(s1Arr, vS1Full);
		bool hit = false;
		if (mask & 1) hit |= TestCrossingTriInline(baseIdx + 0, s0Arr[0], s1Arr[0], verts, tris, planes, vSt, vDir, vPlaneScale, v128, maxT, colPoint, collPoly, bCheckSeeThrough, bCheckShootThrough);
		if (mask & 2) hit |= TestCrossingTriInline(baseIdx + 1, s0Arr[1], s1Arr[1], verts, tris, planes, vSt, vDir, vPlaneScale, v128, maxT, colPoint, collPoly, bCheckSeeThrough, bCheckShootThrough);
		if (mask & 4) hit |= TestCrossingTriInline(baseIdx + 2, s0Arr[2], s1Arr[2], verts, tris, planes, vSt, vDir, vPlaneScale, v128, maxT, colPoint, collPoly, bCheckSeeThrough, bCheckShootThrough);
		if (mask & 8) hit |= TestCrossingTriInline(baseIdx + 3, s0Arr[3], s1Arr[3], verts, tris, planes, vSt, vDir, vPlaneScale, v128, maxT, colPoint, collPoly, bCheckSeeThrough, bCheckShootThrough);
		if (hit) updateClampEnd();
	};

	auto testScalar = [&](int32_t idx) {
		const __m128 plRaw = _mm_mul_ps(UnpackInt16x4(&planes[idx]), vPlaneScale);
		const float dist   = _mm_cvtss_f32(_mm_shuffle_ps(plRaw, plRaw, _MM_SHUFFLE(3, 3, 3, 3)));
		const float s0     = Dot3(plRaw, vSt) - dist;
		const float s1     = Dot3(plRaw, vEn) - dist;
		if (s0 * s1 <= 0.0f &&
		    TestCrossingTriInline(idx, s0, s1, verts, tris, planes, vSt, vDir, vPlaneScale, v128, maxT, colPoint, collPoly, bCheckSeeThrough, bCheckShootThrough)) {
			updateClampEnd();
		}
	};

	auto testRange = [&](int32_t first, int32_t lastIncl) {
		int32_t i = first;
		if (cached) {
			while (i <= lastIncl && (i & 3) != 0) { testScalar(i); ++i; }
			for (; i + 3 <= lastIncl && i < cachedEnd; i += 4) {
				const SoaPlaneQuad &q = cached[i >> 2];
				testQuad(i, _mm_load_ps(q.nx), _mm_load_ps(q.ny), _mm_load_ps(q.nz), _mm_load_ps(q.d32));
			}
		} else {
			for (; i + 3 <= lastIncl; i += 4) {
				__m128 p0 = UnpackInt16x4(&planes[i + 0]);
				__m128 p1 = UnpackInt16x4(&planes[i + 1]);
				__m128 p2 = UnpackInt16x4(&planes[i + 2]);
				__m128 p3 = UnpackInt16x4(&planes[i + 3]);
				_MM_TRANSPOSE4_PS(p0, p1, p2, p3);
				testQuad(i, p0, p1, p2, _mm_mul_ps(p3, v32));
			}
		}
		for (; i <= lastIncl; ++i) testScalar(i);
	};

	if ((*reinterpret_cast<const uint8_t *>(colData + 0x07u) & 2u) != 0u) {
		const auto *triBytes = reinterpret_cast<const uint8_t *>(tris);
		const int32_t nGroups = *reinterpret_cast<const int32_t *>(triBytes - 4);
		if (nGroups > 0 && nGroups <= 4096) {
			const uint32_t zMask = (fabsf(dx) < 1e-12f ? 1u : 0u) |
			                       (fabsf(dy) < 1e-12f ? 2u : 0u) |
			                       (fabsf(dz) < 1e-12f ? 4u : 0u);
			const float invX = (zMask & 1u) ? 0.0f : (1.0f / dx);
			const float invY = (zMask & 2u) ? 0.0f : (1.0f / dy);
			const float invZ = (zMask & 4u) ? 0.0f : (1.0f / dz);
			for (int32_t g = 0; g < nGroups; ++g) {
				const uint8_t *fg = triBytes - 0x20u - static_cast<size_t>(g) * 0x1Cu;
				const float rayCap = (maxT < 1.0f) ? maxT : 1.0f;
				if (!RayHitsBoxSlab(reinterpret_cast<const float *>(fg), sx, sy, sz, invX, invY, invZ, zMask, rayCap))
					continue;
				int32_t sFace = *reinterpret_cast<const int16_t *>(fg + 0x18u);
				int32_t eFace = *reinterpret_cast<const int16_t *>(fg + 0x1Au);
				if (sFace < 0) sFace = 0;
				if (eFace >= nTris) eFace = nTris - 1;
				if (sFace <= eFace) testRange(sFace, eFace);
			}
			*maxTouchDist = maxT;
			return;
		}
	}

	testRange(0, nTris - 1);
	*maxTouchDist = maxT;
}

} // namespace

void __cdecl ProcessLineOfSightTriLoop(const uint8_t *colData, const void *linePtr,
                                       float *maxTouchDist, void *colPointPtr, uint32_t bCheckSeeThrough)
{
	RunLineOfSightTriLoopImpl(colData, linePtr, maxTouchDist, colPointPtr,
	                          reinterpret_cast<StoredCollPoly *>(0x009659FCu), bCheckSeeThrough, 0u);
}

void __cdecl ProcessLineOfSightFullTriLoop(const uint8_t *colData, const void *linePtr,
                                           float *maxTouchDist, void *colPointPtr,
                                           uint32_t bCheckSeeThrough, uint32_t bCheckShootThrough)
{
	RunLineOfSightTriLoopImpl(colData, linePtr, maxTouchDist, colPointPtr, nullptr,
	                          bCheckSeeThrough, bCheckShootThrough);
}

int32_t __cdecl ProcessColModelsSphereTriLoop(const uint8_t *colData, const void *sphPtr, int32_t curCnt)
{
	const auto *sph = static_cast<const ColSphereMin *>(sphPtr);
	if (!colData || !sph || curCnt >= 0x257) return curCnt;
	const auto *verts  = *reinterpret_cast<const CompressedVec *const *>(colData + 0x14u);
	const auto *tris   = *reinterpret_cast<const ColTriangle *const *>(colData + 0x18u);
	const auto *planes = *reinterpret_cast<const ColTrianglePlane *const *>(colData + 0x1Cu);
	if (!verts || !tris || !planes) return curCnt;
	auto *const outIdx = reinterpret_cast<int32_t *>(0x009666E0u);
	const int32_t totalTris = *reinterpret_cast<const int16_t *>(colData + 0x04u);
	const SoaPlaneQuad *soa = GetOrBuildSoaPlanes(planes, totalTris);
	const __m128 sp = _mm_loadu_ps(&sph->x);
	const __m128 vR = _mm_shuffle_ps(sp, sp, 0xFF);
	const __m128 spPlusR  = _mm_add_ps(sp, vR);
	const __m128 spMinusR = _mm_sub_ps(sp, vR);
	const __m128 vPlScale = _mm_set_ps(kInv128, kInv4096, kInv4096, kInv4096);
	const float cx = sph->x, cy = sph->y, cz = sph->z, r = sph->r, r2 = r * r;
	const __m128 vCx = _mm_set1_ps(cx), vCy = _mm_set1_ps(cy), vCz = _mm_set1_ps(cz);
	const __m128 vR4096 = _mm_set1_ps(r * 4096.0f);
	const __m128 vAbsMask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
	const int32_t spMinX = static_cast<int32_t>(floorf((cx - r) * 128.0f)) - 1;
	const int32_t spMaxX = static_cast<int32_t>(ceilf ((cx + r) * 128.0f)) + 1;
	const int32_t spMinY = static_cast<int32_t>(floorf((cy - r) * 128.0f)) - 1;
	const int32_t spMaxY = static_cast<int32_t>(ceilf ((cy + r) * 128.0f)) + 1;
	const int32_t spMinZ = static_cast<int32_t>(floorf((cz - r) * 128.0f)) - 1;
	const int32_t spMaxZ = static_cast<int32_t>(ceilf ((cz + r) * 128.0f)) + 1;

	auto testTriWithAabb = [&](const ColTriangle &tri) [[msvc::forceinline]] -> bool {
		const CompressedVec &va = verts[tri.a], &vb = verts[tri.b], &vc = verts[tri.c];
		if ((va.x < spMinX && vb.x < spMinX && vc.x < spMinX) || (va.x > spMaxX && vb.x > spMaxX && vc.x > spMaxX) ||
		    (va.y < spMinY && vb.y < spMinY && vc.y < spMinY) || (va.y > spMaxY && vb.y > spMaxY && vc.y > spMaxY) ||
		    (va.z < spMinZ && vb.z < spMinZ && vc.z < spMinZ) || (va.z > spMaxZ && vb.z > spMaxZ && vc.z > spMaxZ))
			return false;
		return TestSphereTriVertsInline(cx, cy, cz, r2, verts, &tri);
	};

	auto testTriRange = [&](int32_t first, int32_t lastIncl) [[msvc::forceinline]] {
		int32_t ti = first;
		if (soa) {
			while (ti <= lastIncl && (ti & 3) != 0) {
				const __m128 pl = _mm_mul_ps(UnpackInt16x4(&planes[ti]), vPlScale);
				const float dTo = Dot3(pl, sp) - _mm_cvtss_f32(_mm_shuffle_ps(pl, pl, 0xFF));
				if (fabsf(dTo) <= r && testTriWithAabb(tris[ti])) {
					outIdx[curCnt++] = ti; if (curCnt >= 0x257) return;
				}
				++ti;
			}
			for (; ti + 3 <= lastIncl && (ti + 3) < (totalTris & ~3); ti += 4) {
				const SoaPlaneQuad &q = soa[ti >> 2];
				__m128 d = _mm_add_ps(_mm_mul_ps(_mm_load_ps(q.nx), vCx), _mm_mul_ps(_mm_load_ps(q.ny), vCy));
				d = _mm_sub_ps(_mm_add_ps(d, _mm_mul_ps(_mm_load_ps(q.nz), vCz)), _mm_load_ps(q.d32));
				const int mask = _mm_movemask_ps(_mm_cmple_ps(_mm_and_ps(d, vAbsMask), vR4096));
				if (!mask) continue;
				for (int lane = 0; lane < 4; ++lane) {
					if ((mask & (1 << lane)) && testTriWithAabb(tris[ti + lane])) {
						outIdx[curCnt++] = ti + lane; if (curCnt >= 0x257) return;
					}
				}
			}
		}
		for (; ti <= lastIncl; ++ti) {
			const __m128 pl = _mm_mul_ps(UnpackInt16x4(&planes[ti]), vPlScale);
			const float dTo = Dot3(pl, sp) - _mm_cvtss_f32(_mm_shuffle_ps(pl, pl, 0xFF));
			if (fabsf(dTo) <= r && testTriWithAabb(tris[ti])) {
				outIdx[curCnt++] = ti; if (curCnt >= 0x257) return;
			}
		}
	};

	if ((*reinterpret_cast<const uint8_t *>(colData + 0x07u) & 2u) != 0u) {
		const auto *triBytes = reinterpret_cast<const uint8_t *>(tris);
		const int32_t nGroups = *reinterpret_cast<const int32_t *>(triBytes - 4);
		for (int32_t g = 0; g < nGroups && curCnt < 0x257; ++g) {
			const uint8_t *fg = triBytes - 0x20u - static_cast<size_t>(g) * 0x1Cu;
			const auto *fgF = reinterpret_cast<const float *>(fg);
			const __m128 ok = _mm_and_ps(_mm_cmpge_ps(spPlusR, _mm_loadu_ps(fgF)), _mm_cmple_ps(spMinusR, _mm_loadu_ps(fgF + 3)));
			if ((_mm_movemask_ps(ok) & 7) != 7) continue;
			const int32_t sFace = *reinterpret_cast<const int16_t *>(fg + 0x18u);
			const int32_t eFace = *reinterpret_cast<const int16_t *>(fg + 0x1Au);
			if (sFace <= eFace) testTriRange(sFace, eFace);
		}
	} else if (totalTris > 0) {
		testTriRange(0, totalTris - 1);
	}
	return curCnt;
}

} // namespace mc::sim
