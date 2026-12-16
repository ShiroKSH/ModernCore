// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "math_sse2.h"

#include "../core/config.h"
#include "../core/log.h"
#include "../core/patch.h"

#include <immintrin.h>
#include <malloc.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <windows.h>

namespace mc::sim {

namespace {

struct Vec3 { float x, y, z; };
struct ColLine { Vec3 start; float pad0; Vec3 end; float pad1; };
struct ColSphereFull {
	Vec3 center;
	float radius;
	uint8_t surface;
	uint8_t piece;
	uint8_t light;
	uint8_t pad;
};
struct ColSphereMin { float x, y, z, r; };
struct ColBox { float minX, minY, minZ, maxX, maxY, maxZ; };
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
struct GtaMatrix {
	float rx, ry, rz; DWORD pad0;
	float ux, uy, uz; DWORD pad1;
	float ax, ay, az; DWORD pad2;
	float px, py, pz; DWORD pad3;
};

constexpr uintptr_t kTestLineTri         = 0x413AC0u;
constexpr uintptr_t kProcessLineTri      = 0x4140F0u;
constexpr uintptr_t kTestSphereTri       = 0x4165B0u;
constexpr uintptr_t kProcessSphereTri    = 0x416BA0u;
constexpr uintptr_t kTestSphereBox       = 0x4120C0u;
constexpr uintptr_t kGetIsTouchingEnt    = 0x5343F0u;
constexpr uintptr_t kGetIsTouchingPt     = 0x5344B0u;
constexpr uintptr_t kProcessSphereSphere = 0x416450u;
constexpr uintptr_t kModelInfoPtrs       = 0xA9B0C8u;

constexpr float kInv4096 = 1.0f / 4096.0f;
constexpr float kInv128  = 1.0f / 128.0f;

inline int32_t Rel32(const void *from, const void *to)
{
	return static_cast<int32_t>(reinterpret_cast<intptr_t>(to) - (reinterpret_cast<intptr_t>(from) + 5));
}

inline bool IsExecReadableProtect(DWORD prot)
{
	if ((prot & (PAGE_GUARD | PAGE_NOACCESS)) != 0u)
		return false;
	const DWORD base = prot & 0xFFu;
	return base == PAGE_EXECUTE_READ || base == PAGE_EXECUTE_READWRITE || base == PAGE_EXECUTE_WRITECOPY;
}

inline bool SafeMatch(uintptr_t addr, const uint8_t *expect, size_t len)
{
	return IsReadableRange(reinterpret_cast<const void *>(addr), len) &&
	       memcmp(reinterpret_cast<const void *>(addr), expect, len) == 0;
}

inline __m128 UnpackInt16x4(const void *p)
{
	__m128i w = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p));
	__m128i d = _mm_srai_epi32(_mm_unpacklo_epi16(w, w), 16);
	return _mm_cvtepi32_ps(d);
}

inline Vec3 UnpackVert(const CompressedVec &v)
{
	return { v.x * kInv128, v.y * kInv128, v.z * kInv128 };
}

inline float Dot3(__m128 a, __m128 b)
{
	__m128 p = _mm_mul_ps(a, b);
	__m128 y = _mm_shuffle_ps(p, p, _MM_SHUFFLE(1, 1, 1, 1));
	__m128 z = _mm_movehl_ps(p, p);
	return _mm_cvtss_f32(_mm_add_ss(_mm_add_ss(p, y), z));
}

inline float DistSq3(__m128 a, __m128 b)
{
	__m128 d  = _mm_sub_ps(a, b);
	__m128 d2 = _mm_mul_ps(d, d);
	__m128 y  = _mm_shuffle_ps(d2, d2, _MM_SHUFFLE(1, 1, 1, 1));
	__m128 z  = _mm_movehl_ps(d2, d2);
	return _mm_cvtss_f32(_mm_add_ss(_mm_add_ss(d2, y), z));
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

bool __cdecl HkTestLineTriangle(const ColLine *line, const CompressedVec *verts,
                                const ColTriangle *tri, const ColTrianglePlane *plane)
{
	const __m128 plRaw = _mm_mul_ps(UnpackInt16x4(plane), _mm_set_ps(32.0f, 1.0f, 1.0f, 1.0f));
	const float dist   = _mm_cvtss_f32(_mm_shuffle_ps(plRaw, plRaw, _MM_SHUFFLE(3, 3, 3, 3)));
	const __m128 vSt   = _mm_loadu_ps(&line->start.x);
	const __m128 vEn   = _mm_loadu_ps(&line->end.x);
	const float s0     = Dot3(plRaw, vSt) - dist;
	const float s1     = Dot3(plRaw, vEn) - dist;
	if (!(s0 * s1 <= 0.0f)) return false;
	const float denom  = s1 - s0;
	if (denom == 0.0f) return false;
	const __m128 vP128 = _mm_mul_ps(_mm_add_ps(vSt, _mm_mul_ps(_mm_sub_ps(vEn, vSt), _mm_set1_ps(-s0 / denom))), _mm_set1_ps(128.0f));
	return PointInTri2D(plane->orient, verts[tri->a], verts[tri->b], verts[tri->c],
	                    _mm_cvtss_f32(vP128), _mm_cvtss_f32(_mm_shuffle_ps(vP128, vP128, 0x55)),
	                    _mm_cvtss_f32(_mm_movehl_ps(vP128, vP128)));
}

bool __cdecl HkProcessLineTriangle(const ColLine *line, const CompressedVec *verts,
                                   const ColTriangle *tri, const ColTrianglePlane *plane,
                                   ColPoint *colPoint, float *maxTouchDist, StoredCollPoly *collPoly)
{
	// Keep plane normal scaled by 4096 (dist by 32 = 4096/128): identical signs & t, defer kInv4096 to hit path.
	const __m128 plRaw = _mm_mul_ps(UnpackInt16x4(plane), _mm_set_ps(32.0f, 1.0f, 1.0f, 1.0f));
	const float dist   = _mm_cvtss_f32(_mm_shuffle_ps(plRaw, plRaw, _MM_SHUFFLE(3, 3, 3, 3)));
	const __m128 vSt   = _mm_loadu_ps(&line->start.x);
	const __m128 vEn   = _mm_loadu_ps(&line->end.x);
	const float s0     = Dot3(plRaw, vSt) - dist;
	const float s1     = Dot3(plRaw, vEn) - dist;
	if (!(s0 * s1 <= 0.0f))
		return false;

	const float denom  = s1 - s0;
	const float maxT   = *maxTouchDist;
	const float absDen = fabsf(denom);
	if (!(absDen > 0.0f && maxT > 0.0f && fabsf(s0) < maxT * absDen))
		return false;

	const float t = -s0 / denom;
	if (!(t < maxT))
		return false;

	const __m128 vDir = _mm_sub_ps(vEn, vSt);
	const __m128 vP   = _mm_add_ps(vSt, _mm_mul_ps(vDir, _mm_set1_ps(t)));
	const __m128 vP128 = _mm_mul_ps(vP, _mm_set1_ps(128.0f));
	const float px  = _mm_cvtss_f32(vP128);
	const float py  = _mm_cvtss_f32(_mm_shuffle_ps(vP128, vP128, _MM_SHUFFLE(1, 1, 1, 1)));
	const float pz  = _mm_cvtss_f32(_mm_movehl_ps(vP128, vP128));

	const CompressedVec &va = verts[tri->a], &vb = verts[tri->b], &vc = verts[tri->c];
	if (!PointInTri2D(plane->orient, va, vb, vc, px, py, pz)) return false;

	const __m128 pl = _mm_mul_ps(plRaw, _mm_set1_ps(kInv4096));
	_mm_storel_pi(reinterpret_cast<__m64 *>(&colPoint->point.x), vP);
	_mm_store_ss(&colPoint->point.z, _mm_movehl_ps(vP, vP));
	_mm_storel_pi(reinterpret_cast<__m64 *>(&colPoint->normal.x), pl);
	_mm_store_ss(&colPoint->normal.z, _mm_movehl_ps(pl, pl));
	colPoint->surfA  = 0;
	colPoint->pieceA = 0;
	colPoint->surfB  = tri->material;
	colPoint->pieceB = 0;
	colPoint->lightB = tri->light;

	if (collPoly) {
		collPoly->verts[0] = UnpackVert(va);
		collPoly->verts[1] = UnpackVert(vb);
		collPoly->verts[2] = UnpackVert(vc);
		collPoly->valid    = 1;
		collPoly->light    = tri->light;
	}
	*maxTouchDist = t;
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

bool __cdecl HkTestSphereTriangle(const ColSphereFull *sphere, const CompressedVec *verts,
                                  const ColTriangle *tri, const ColTrianglePlane *plane)
{
	const __m128 pl = _mm_mul_ps(UnpackInt16x4(plane), _mm_set_ps(kInv128, kInv4096, kInv4096, kInv4096));
	const __m128 sp = _mm_loadu_ps(&sphere->center.x);
	const float r   = _mm_cvtss_f32(_mm_shuffle_ps(sp, sp, _MM_SHUFFLE(3, 3, 3, 3)));
	const float dTo = Dot3(pl, sp) - _mm_cvtss_f32(_mm_shuffle_ps(pl, pl, _MM_SHUFFLE(3, 3, 3, 3)));
	if (!(fabsf(dTo) <= r)) return false;
	return TestSphereTriVertsInline(sphere->center.x, sphere->center.y, sphere->center.z, r * r, verts, tri);
}

bool __cdecl HkProcessSphereTriangle(const ColSphereFull *sphere, const CompressedVec *verts,
                                     const ColTriangle *tri, const ColTrianglePlane *plane,
                                     ColPoint *colPoint, float *maxTouchDistSq)
{
	if (*maxTouchDistSq == 0.0f) return false;
	const __m128 pl = _mm_mul_ps(UnpackInt16x4(plane), _mm_set_ps(kInv128, kInv4096, kInv4096, kInv4096));
	const __m128 sp = _mm_loadu_ps(&sphere->center.x);
	const float r   = _mm_cvtss_f32(_mm_shuffle_ps(sp, sp, _MM_SHUFFLE(3, 3, 3, 3)));
	const float dPl = _mm_cvtss_f32(_mm_shuffle_ps(pl, pl, _MM_SHUFFLE(3, 3, 3, 3)));
	const float dTo = Dot3(pl, sp) - dPl;
	if (!(fabsf(dTo) <= r))
		return false;

	const float maxSq = *maxTouchDistSq;
	if (!(dTo * dTo <= maxSq))
		return false;

	const float cx = sphere->center.x, cy = sphere->center.y, cz = sphere->center.z;
	const CompressedVec &pva = verts[tri->a], &pvb = verts[tri->b], &pvc = verts[tri->c];
	const int32_t minX = static_cast<int32_t>(floorf((cx - r) * 128.0f)) - 1;
	const int32_t maxX = static_cast<int32_t>(ceilf((cx + r) * 128.0f)) + 1;
	if ((pva.x < minX && pvb.x < minX && pvc.x < minX) || (pva.x > maxX && pvb.x > maxX && pvc.x > maxX)) return false;
	const int32_t minY = static_cast<int32_t>(floorf((cy - r) * 128.0f)) - 1;
	const int32_t maxY = static_cast<int32_t>(ceilf((cy + r) * 128.0f)) + 1;
	if ((pva.y < minY && pvb.y < minY && pvc.y < minY) || (pva.y > maxY && pvb.y > maxY && pvc.y > maxY)) return false;
	const int32_t minZ = static_cast<int32_t>(floorf((cz - r) * 128.0f)) - 1;
	const int32_t maxZ = static_cast<int32_t>(ceilf((cz + r) * 128.0f)) + 1;
	if ((pva.z < minZ && pvb.z < minZ && pvc.z < minZ) || (pva.z > maxZ && pvb.z > maxZ && pvc.z > maxZ)) return false;

	const Vec3 a = UnpackVert(pva);
	const Vec3 b = UnpackVert(pvb);
	const Vec3 c = UnpackVert(pvc);

	const float abx = b.x - a.x, aby = b.y - a.y, abz = b.z - a.z;
	const float acx = c.x - a.x, acy = c.y - a.y, acz = c.z - a.z;
	const float apx = cx - a.x,  apy = cy - a.y,  apz = cz - a.z;

	float qx, qy, qz;
	const float d1 = abx * apx + aby * apy + abz * apz;
	const float d2 = acx * apx + acy * apy + acz * apz;
	if (d1 <= 0.0f && d2 <= 0.0f) {
		qx = a.x; qy = a.y; qz = a.z;
	} else {
		const float bpx = cx - b.x, bpy = cy - b.y, bpz = cz - b.z;
		const float d3 = abx * bpx + aby * bpy + abz * bpz;
		const float d4 = acx * bpx + acy * bpy + acz * bpz;
		if (d3 >= 0.0f && d4 <= d3) {
			qx = b.x; qy = b.y; qz = b.z;
		} else {
			const float vc = d1 * d4 - d3 * d2;
			if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
				const float v = d1 / (d1 - d3);
				qx = a.x + v * abx; qy = a.y + v * aby; qz = a.z + v * abz;
			} else {
				const float cpx = cx - c.x, cpy = cy - c.y, cpz = cz - c.z;
				const float d5 = abx * cpx + aby * cpy + abz * cpz;
				const float d6 = acx * cpx + acy * cpy + acz * cpz;
				if (d6 >= 0.0f && d5 <= d6) {
					qx = c.x; qy = c.y; qz = c.z;
				} else {
					const float vb = d5 * d2 - d1 * d6;
					if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
						const float w = d2 / (d2 - d6);
						qx = a.x + w * acx; qy = a.y + w * acy; qz = a.z + w * acz;
					} else {
						const float va = d3 * d6 - d5 * d4;
						if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
							const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
							qx = b.x + w * (c.x - b.x); qy = b.y + w * (c.y - b.y); qz = b.z + w * (c.z - b.z);
						} else {
							const float nx = _mm_cvtss_f32(pl);
							const float ny = _mm_cvtss_f32(_mm_shuffle_ps(pl, pl, _MM_SHUFFLE(1, 1, 1, 1)));
							const float nz = _mm_cvtss_f32(_mm_movehl_ps(pl, pl));
							qx = cx - nx * dTo;
							qy = cy - ny * dTo;
							qz = cz - nz * dTo;
						}
					}
				}
			}
		}
	}

	const float dx = cx - qx, dy = cy - qy, dz = cz - qz;
	const float distSq = dx * dx + dy * dy + dz * dz;
	if (!(distSq < r * r) || !(distSq < maxSq))
		return false;

	const float dist = sqrtf(distSq);
	if (dist > 0.0f) {
		const float invD = 1.0f / dist;
		colPoint->normal.x = dx * invD;
		colPoint->normal.y = dy * invD;
		colPoint->normal.z = dz * invD;
	} else {
		colPoint->normal.x = 1.0f;
		colPoint->normal.y = 0.0f;
		colPoint->normal.z = 0.0f;
	}
	colPoint->point.x = qx;
	colPoint->point.y = qy;
	colPoint->point.z = qz;
	colPoint->surfA   = sphere->surface;
	colPoint->pieceA  = sphere->piece;
	colPoint->lightA  = sphere->light;
	colPoint->surfB   = tri->material;
	colPoint->pieceB  = 0;
	colPoint->depth   = r - dist;
	*maxTouchDistSq   = distSq;
	return true;
}

bool IsOrigColTrampoline(const uint8_t *tramp, uintptr_t target, const uint8_t *expect, size_t expectLen, uintptr_t altTarget)
{
	if (!tramp) return false;
	if (altTarget && reinterpret_cast<uintptr_t>(tramp) == altTarget) return true;

	MEMORY_BASIC_INFORMATION mbi{};
	if (!VirtualQuery(tramp, &mbi, sizeof(mbi)) || mbi.State != MEM_COMMIT || !IsExecReadableProtect(mbi.Protect))
		return false;
	const uintptr_t regEnd = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
	const size_t avail = regEnd > reinterpret_cast<uintptr_t>(tramp) ? static_cast<size_t>(regEnd - reinterpret_cast<uintptr_t>(tramp)) : 0u;
	if (avail < 6u) return false;

	const size_t scanMax = avail < 24u ? avail : 24u;
	if (altTarget) {
		for (size_t j = 0; j + 5u <= scanMax; ++j) {
			if (tramp[j] == 0xE9u) {
				int32_t rel = 0;
				memcpy(&rel, tramp + j + 1, 4);
				const uintptr_t dest = reinterpret_cast<uintptr_t>(tramp + j + 5) + static_cast<uintptr_t>(static_cast<intptr_t>(rel));
				if (dest == altTarget || (dest >= target + 5u && dest <= target + 16u))
					return true;
			}
			if (j + 6u <= scanMax && tramp[j] == 0x68u && tramp[j + 5] == 0xC3u) {
				uint32_t imm = 0;
				memcpy(&imm, tramp + j + 1, 4);
				if (imm == altTarget || (imm >= target + 5u && imm <= target + 16u))
					return true;
			}
		}
		return false;
	}

	const size_t prefix = expectLen >= 5u ? 5u : expectLen;
	if (avail < prefix || memcmp(tramp, expect, prefix) != 0)
		return false;
	for (size_t j = prefix; j + 5u <= scanMax; ++j) {
		if (tramp[j] == 0xE9u) {
			int32_t rel = 0;
			memcpy(&rel, tramp + j + 1, 4);
			const uintptr_t dest = reinterpret_cast<uintptr_t>(tramp + j + 5) + static_cast<uintptr_t>(static_cast<intptr_t>(rel));
			if (dest >= target + 5u && dest <= target + 20u)
				return true;
		}
	}
	return false;
}

bool TryHookColFn(uintptr_t target, const uint8_t *expect, size_t expectLen, uintptr_t altTarget, const void *hkFunc, bool &chained)
{
	chained = false;
	if (SafeMatch(target, expect, expectLen)) {
		uint8_t jmp[5] = { 0xE9u, 0, 0, 0, 0 };
		const int32_t rel = Rel32(reinterpret_cast<const void *>(target), hkFunc);
		memcpy(jmp + 1, &rel, 4);
		return PatchBytes(target, nullptr, jmp, 5);
	}

	const auto *cur = reinterpret_cast<const uint8_t *>(target);
	if (!IsReadableRange(cur, 5) || cur[0] != 0xE9u) return false;
	for (int hop = 0; hop < 2 && IsReadableRange(cur, 5) && cur[0] == 0xE9u; ++hop) {
		int32_t rel = 0;
		memcpy(&rel, cur + 1, 4);
		cur = cur + 5 + rel;
	}

	MEMORY_BASIC_INFORMATION mbi{};
	if (!VirtualQuery(cur, &mbi, sizeof(mbi)) || mbi.State != MEM_COMMIT || !IsExecReadableProtect(mbi.Protect))
		return false;
	const uintptr_t regEnd = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
	const size_t avail = regEnd > reinterpret_cast<uintptr_t>(cur) ? static_cast<size_t>(regEnd - reinterpret_cast<uintptr_t>(cur)) : 0u;
	const size_t scanMax = avail < 0x180u ? avail : 0x180u;
	for (size_t i = 0; i + 6u <= scanMax; ++i) {
		if (cur[i] != 0xFFu || cur[i + 1] != 0x25u) continue;
		uint32_t slotAddr = 0;
		memcpy(&slotAddr, cur + i + 2, 4);
		if (slotAddr < 0x10000u || !IsReadableRange(reinterpret_cast<const void *>(static_cast<uintptr_t>(slotAddr)), 4)) continue;
		const auto *tramp = *reinterpret_cast<const uint8_t *const *>(static_cast<uintptr_t>(slotAddr));
		if (!IsOrigColTrampoline(tramp, target, expect, expectLen, altTarget)) continue;
		const void *newTarget = hkFunc;
		if (PatchBytes(slotAddr, &tramp, &newTarget, 4)) {
			chained = true;
			return true;
		}
	}
	return false;
}

using SphereContactFn = bool(__cdecl *)(const ColSphereMin *, const ColSphereMin *, void *, float *);

bool __cdecl HkProcessSpherePair(const ColSphereMin *a, const ColSphereMin *b, void *contact, float *closest)
{
	const auto orig = reinterpret_cast<SphereContactFn>(kProcessSphereSphere);
	if (*reinterpret_cast<const uint32_t *>(kProcessSphereSphere) != 0x5328EC83u)
		return orig(a, b, contact, closest);
	if (*closest == 0.0f) return false;
	const __m128 av = _mm_loadu_ps(&a->x), bv = _mm_loadu_ps(&b->x);
	const __m128 d  = _mm_sub_ps(av, bv);
	const __m128 sq = _mm_mul_ps(d, d);
	const float xy  = _mm_cvtss_f32(_mm_add_ss(sq, _mm_shuffle_ps(sq, sq, 0x55)));
	const float dSq = xy + _mm_cvtss_f32(_mm_movehl_ps(sq, sq));
	const float inf = (a->r + b->r) * 1.00002f + 0.0001f;
	if (dSq > inf * inf && a->r >= 0.0f && b->r >= 0.0f)
		return false;
	return orig(a, b, contact, closest);
}

bool __cdecl HkTestSphereBox(const ColSphereMin *s, const ColBox *b)
{
	__m128 c    = _mm_loadu_ps(&s->x);
	__m128 r    = _mm_shuffle_ps(c, c, 0xFF);
	__m128 bmin = _mm_loadu_ps(&b->minX);
	__m128 bmax = _mm_set_ps(0.0f, b->maxZ, b->maxY, b->maxX);
	__m128 ok   = _mm_and_ps(_mm_cmpge_ps(_mm_add_ps(c, r), bmin),
	                         _mm_cmple_ps(_mm_sub_ps(c, r), bmax));
	return (_mm_movemask_ps(ok) & 7) == 7;
}

inline void FastSinCosBox(float a, float &s, float &c)
{
	static constexpr float kTwoOverPi  = 0.63661977236758134308f;
	static constexpr float kPiOver2Hi  = 1.5707962512969970703125f;
	static constexpr float kPiOver2Lo  = 7.54978941586159635335207e-8f;
	static constexpr float kPiOver2Lo2 = 5.39030252995776476554468e-15f;
	const float kf = floorf(a * kTwoOverPi + 0.5f);
	const int k = static_cast<int>(kf);
	const float r = ((a - kf * kPiOver2Hi) - kf * kPiOver2Lo) - kf * kPiOver2Lo2;
	const float r2 = r * r;
	const float sr = r + r * r2 * (-0.16666667163372039795f + r2 * (0.00833333102054893970f - r2 * 0.00019839523980044760f));
	const float cr = 1.0f + r2 * (-0.5f + r2 * (0.04166666418313980103f - r2 * 0.00138883973018452525f));
	switch (k & 3) {
	case 0: s = sr;  c = cr;  break;
	case 1: s = cr;  c = -sr; break;
	case 2: s = -sr; c = -cr; break;
	case 3: s = -cr; c = sr;  break;
	}
}

inline bool IsValidPtr(const void *p)
{
	const uintptr_t v = reinterpret_cast<uintptr_t>(p);
	return v >= 0x10000u && v < 0xFFFE0000u;
}

inline int LiveModelCount(const uint8_t *const *ptrs)
{
	if (ptrs == reinterpret_cast<const uint8_t *const *>(kModelInfoPtrs)) return 20000;
	if (*reinterpret_cast<const uint8_t *>(0x4C5956u) == 0x81u && *reinterpret_cast<const uint8_t *>(0x4C5957u) == 0xF9u) {
		int32_t cnt = 0;
		memcpy(&cnt, reinterpret_cast<const void *>(0x4C5958u), 4);
		if (cnt >= 1000 && cnt <= 524288) return cnt;
	}
	return 65535;
}

inline bool BoundSphereWorld(const uint8_t *ent, __m128 &outCenter, float &outRadius)
{
	const auto *const *ptrs = *reinterpret_cast<const uint8_t *const *const *>(0x5343FDu);
	const int modelId = (*reinterpret_cast<const uint8_t *>(0x5343F7u) == 0xB7u)
		? static_cast<int>(*reinterpret_cast<const uint16_t *>(ent + 0x22))
		: static_cast<int>(*reinterpret_cast<const int16_t *>(ent + 0x22));
	if (!IsValidPtr(ptrs) || modelId < 0 || modelId == 0xFFFF || modelId >= LiveModelCount(ptrs))
		return false;
	const uint8_t *mi = ptrs[modelId];
	if (!IsValidPtr(mi)) return false;
	const uint8_t *col = *reinterpret_cast<const uint8_t *const *>(mi + 0x14);
	if (!IsValidPtr(col)) return false;
	const auto *bs = reinterpret_cast<const float *>(col + 0x18);
	outRadius = bs[3];

	const auto *m = *reinterpret_cast<const GtaMatrix *const *>(ent + 0x14);
	if (IsValidPtr(m)) {
		outCenter = _mm_add_ps(
			_mm_add_ps(_mm_mul_ps(_mm_set1_ps(bs[0]), _mm_loadu_ps(&m->rx)),
			           _mm_mul_ps(_mm_set1_ps(bs[1]), _mm_loadu_ps(&m->ux))),
			_mm_add_ps(_mm_mul_ps(_mm_set1_ps(bs[2]), _mm_loadu_ps(&m->ax)),
			           _mm_loadu_ps(&m->px)));
		return true;
	}
	const auto *st = reinterpret_cast<const float *>(ent + 0x04);
	const float h = st[3];
	if (h == 0.0f) {
		outCenter = _mm_add_ps(_mm_loadu_ps(st), _mm_loadu_ps(bs));
		return true;
	}
	float s = 0.0f, c = 1.0f;
	FastSinCosBox(h, s, c);
	outCenter = _mm_set_ps(0.0f, st[2] + bs[2], c * bs[1] + s * bs[0] + st[1], c * bs[0] - s * bs[1] + st[0]);
	return true;
}

int __fastcall HkGetIsTouchingEnt(const uint8_t *self, void *, const uint8_t *other)
{
	__m128 c1, c2;
	float r1 = 0.0f, r2 = 0.0f;
	if (!self || !other || !BoundSphereWorld(self, c1, r1) || !BoundSphereWorld(other, c2, r2))
		return 0;
	const float rsum = r1 + r2;
	return DistSq3(c1, c2) < rsum * rsum ? 1 : 0;
}

int __fastcall HkGetIsTouchingPt(const uint8_t *self, void *, const Vec3 *pt, float radius)
{
	__m128 c1;
	float r1 = 0.0f;
	if (!self || !pt || !BoundSphereWorld(self, c1, r1))
		return 0;
	const __m128 c2 = _mm_set_ps(0.0f, pt->z, pt->y, pt->x);
	const float rsum = r1 + radius;
	return DistSq3(c1, c2) < rsum * rsum ? 1 : 0;
}

} // namespace

void InstallColSse2()
{
	static constexpr uint8_t kExTestLine[] = { 0x83, 0xEC, 0x28, 0x8B, 0x54, 0x24, 0x38, 0x0F, 0xBF, 0x02 };
	static constexpr uint8_t kExLine[]     = { 0x83, 0xEC, 0x44, 0x8B, 0x4C, 0x24, 0x54, 0x0F, 0xBF, 0x01 };
	static constexpr uint8_t kExSphere[]   = { 0x90, 0xE9, 0xD1, 0xAE, 0xFE, 0xFF };
	static constexpr uint8_t kExProcSph[]  = { 0x81, 0xEC, 0x38, 0x01, 0x00, 0x00, 0x8B, 0x84, 0x24, 0x48, 0x01, 0x00, 0x00 };
	static constexpr uintptr_t kTestSphereAlt = 0x00401487u;

	int triDone = 0, triChained = 0;
	bool ch = false, lineTriChained = false, sphTriChained = false;
	if (TryHookColFn(kTestLineTri, kExTestLine, sizeof(kExTestLine), 0, reinterpret_cast<const void *>(&HkTestLineTriangle), ch)) {
		++triDone; if (ch) ++triChained;
	}
	if (TryHookColFn(kProcessLineTri, kExLine, sizeof(kExLine), 0, reinterpret_cast<const void *>(&HkProcessLineTriangle), ch)) {
		++triDone; if (ch) { ++triChained; lineTriChained = true; }
	}
	if (TryHookColFn(kTestSphereTri, kExSphere, sizeof(kExSphere), kTestSphereAlt, reinterpret_cast<const void *>(&HkTestSphereTriangle), ch)) {
		++triDone; if (ch) ++triChained;
	}
	if (TryHookColFn(kProcessSphereTri, kExProcSph, sizeof(kExProcSph), 0, reinterpret_cast<const void *>(&HkProcessSphereTriangle), ch)) {
		++triDone; if (ch) { ++triChained; sphTriChained = true; }
	}

	static constexpr uint8_t kExBox[] = { 0x8B, 0x4C, 0x24, 0x04, 0xD9, 0x01, 0x8B, 0x54, 0x24, 0x08, 0xD8, 0x41, 0x0C };
	static constexpr uint8_t kExEnt[] = { 0x83, 0xEC, 0x18, 0x56, 0x8B, 0xF1, 0x0F, 0xBF, 0x46, 0x22 };
	static constexpr uint8_t kExPt[]  = { 0x83, 0xEC, 0x0C, 0x56, 0x8B, 0xF1, 0x0F, 0xBF, 0x46, 0x22, 0x90, 0x90, 0xE9 };
	int boxDone = 0;
	auto patchJmp = [](uintptr_t addr, const uint8_t *ex, size_t n, const void *hk) -> bool {
		if (!SafeMatch(addr, ex, n)) return false;
		uint8_t jmp[5] = { 0xE9u, 0, 0, 0, 0 };
		const int32_t rel = Rel32(reinterpret_cast<const void *>(addr), hk);
		memcpy(jmp + 1, &rel, 4);
		return PatchBytes(addr, nullptr, jmp, 5);
	};
	if (patchJmp(kTestSphereBox, kExBox, sizeof(kExBox), reinterpret_cast<const void *>(&HkTestSphereBox))) ++boxDone;
	if (patchJmp(kGetIsTouchingEnt, kExEnt, sizeof(kExEnt), reinterpret_cast<const void *>(&HkGetIsTouchingEnt))) ++boxDone;
	if (patchJmp(kGetIsTouchingPt, kExPt, sizeof(kExPt), reinterpret_cast<const void *>(&HkGetIsTouchingPt))) ++boxDone;

	int pairDone = 0;
	if (IsReadableRange(reinterpret_cast<const void *>(kProcessSphereSphere), 0x4165A8u - kProcessSphereSphere)) {
		uint32_t hash = 2166136261u;
		for (uintptr_t at = kProcessSphereSphere; at < 0x4165A8u; ++at)
			hash = (hash ^ *reinterpret_cast<const uint8_t *>(at)) * 16777619u;
		if (hash == 0xF40B4700u) {
			static constexpr uintptr_t kPairSites[2] = { 0x418D60u, 0x419173u };
			for (uintptr_t at : kPairSites) {
				uint8_t before[5] = { 0xE8u, 0, 0, 0, 0 };
				uint8_t after[5]  = { 0xE8u, 0, 0, 0, 0 };
				const int32_t r0 = Rel32(reinterpret_cast<const void *>(at), reinterpret_cast<const void *>(kProcessSphereSphere));
				const int32_t r1 = Rel32(reinterpret_cast<const void *>(at), reinterpret_cast<const void *>(&HkProcessSpherePair));
				memcpy(before + 1, &r0, 4);
				memcpy(after + 1, &r1, 4);
				if (PatchBytes(at, before, after, 5)) ++pairDone;
			}
		}
	}

	int losLoopDone = 0;
	static constexpr uintptr_t kLosTriLoopStart = 0x00417DA4u;
	static constexpr uintptr_t kLosTriLoopEnd   = 0x00417DFEu;
	static constexpr uint8_t kExLosLoop[14] = {
		0x33, 0xDB, 0x8A, 0x44, 0x24, 0x54, 0x84, 0xC0, 0x74, 0x17, 0x8B, 0x56, 0x18, 0x0F
	};
	static constexpr uint8_t kExLosCall[5] = { 0xE8, 0x01, 0xC3, 0xFF, 0xFF };
	if (!lineTriChained &&
	    SafeMatch(kLosTriLoopStart, kExLosLoop, sizeof(kExLosLoop)) &&
	    SafeMatch(0x00417DEAu, kExLosCall, sizeof(kExLosCall))) {
		auto *stub = static_cast<uint8_t *>(VirtualAlloc(nullptr, 64, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
		if (stub) {
			uint8_t code[34] = {
				0x0F, 0xB6, 0x44, 0x24, 0x54, // movzx eax, byte ptr [esp+0x54]
				0x50,                         // push eax (bCheckSeeThrough)
				0xFF, 0x74, 0x24, 0x50,       // push dword ptr [esp+0x50] (colPoint)
				0x8D, 0x44, 0x24, 0x50,       // lea eax, [esp+0x50] (&maxTouchDist)
				0x50,                         // push eax
				0x8D, 0x44, 0x24, 0x28,       // lea eax, [esp+0x28] (&localLine)
				0x50,                         // push eax
				0x56,                         // push esi (colData)
				0xE8, 0, 0, 0, 0,             // call ProcessLineOfSightTriLoop
				0x83, 0xC4, 0x14,             // add esp, 0x14
				0xE9, 0, 0, 0, 0              // jmp 0x00417DFE
			};
			const int32_t relCall = Rel32(stub + 21, reinterpret_cast<const void *>(&ProcessLineOfSightTriLoop));
			const int32_t relRet  = Rel32(stub + 29, reinterpret_cast<const void *>(kLosTriLoopEnd));
			memcpy(code + 22, &relCall, 4);
			memcpy(code + 30, &relRet, 4);
			memcpy(stub, code, sizeof(code));
			FlushInstructionCache(GetCurrentProcess(), stub, sizeof(code));
			uint8_t jmp[5] = { 0xE9u, 0, 0, 0, 0 };
			const int32_t relStub = Rel32(reinterpret_cast<const void *>(kLosTriLoopStart), stub);
			memcpy(jmp + 1, &relStub, 4);
			if (PatchBytes(kLosTriLoopStart, nullptr, jmp, 5))
				losLoopDone = 1;
		}
	}

	int losFullDone = 0;
	static constexpr uintptr_t kLosFullStart = 0x00417B00u;
	static constexpr uintptr_t kLosFullEnd   = 0x00417B7Au;
	static constexpr uint8_t kExLosFull[12]  = { 0x8A, 0x44, 0x24, 0x60, 0x84, 0xC0, 0x74, 0x17, 0x8B, 0x56, 0x18, 0x0F };
	static constexpr uint8_t kExLosFCall[5]  = { 0xE8, 0x8F, 0xC5, 0xFF, 0xFF };
	if (!lineTriChained &&
	    SafeMatch(kLosFullStart, kExLosFull, sizeof(kExLosFull)) &&
	    SafeMatch(0x00417B5Cu, kExLosFCall, sizeof(kExLosFCall))) {
		auto *stub = static_cast<uint8_t *>(VirtualAlloc(nullptr, 64, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
		if (stub) {
			uint8_t code[37] = {
				0x0F, 0xB6, 0x44, 0x24, 0x64, // movzx eax, byte ptr [esp+0x64] (bCheckShootThrough)
				0x50,                         // push eax
				0x0F, 0xB6, 0x44, 0x24, 0x64, // movzx eax, byte ptr [esp+0x64] (orig [esp+0x60], bCheckSeeThrough)
				0x50,                         // push eax
				0x53,                         // push ebx (colPoint)
				0x8D, 0x44, 0x24, 0x60,       // lea eax, [esp+0x60] (orig [esp+0x54], &maxTouchDist)
				0x50,                         // push eax
				0x8D, 0x44, 0x24, 0x38,       // lea eax, [esp+0x38] (orig [esp+0x28], &localLine)
				0x50,                         // push eax
				0x56,                         // push esi (colData)
				0xE8, 0, 0, 0, 0,             // call ProcessLineOfSightFullTriLoop
				0x83, 0xC4, 0x18,             // add esp, 0x18
				0xE9, 0, 0, 0, 0              // jmp 0x00417B7A
			};
			const int32_t rCall = Rel32(stub + 24, reinterpret_cast<const void *>(&ProcessLineOfSightFullTriLoop));
			const int32_t rRet  = Rel32(stub + 32, reinterpret_cast<const void *>(kLosFullEnd));
			memcpy(code + 25, &rCall, 4); memcpy(code + 33, &rRet, 4);
			memcpy(stub, code, sizeof(code));
			FlushInstructionCache(GetCurrentProcess(), stub, sizeof(code));
			uint8_t jmp[5] = { 0xE9u, 0, 0, 0, 0 };
			const int32_t rStub = Rel32(reinterpret_cast<const void *>(kLosFullStart), stub);
			memcpy(jmp + 1, &rStub, 4);
			if (PatchBytes(kLosFullStart, nullptr, jmp, 5)) losFullDone = 1;
		}
	}

	int fgLoopDone = 0;
	static constexpr uintptr_t kFgLoopStart = 0x00418B15u;
	static constexpr uintptr_t kFgLoopEnd   = 0x00418C80u;
	static constexpr uint8_t kExFgStart[10] = { 0xF6, 0x43, 0x07, 0x02, 0x0F, 0x84, 0x1C, 0x01, 0x00, 0x00 };
	static constexpr uint8_t kExFgEnd[8]    = { 0x8B, 0x7C, 0x24, 0x4C, 0x89, 0x6C, 0x24, 0x44 };
	if (!sphTriChained &&
	    SafeMatch(kFgLoopStart, kExFgStart, sizeof(kExFgStart)) && SafeMatch(kFgLoopEnd, kExFgEnd, sizeof(kExFgEnd))) {
		auto *stub = static_cast<uint8_t *>(VirtualAlloc(nullptr, 64, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
		if (stub) {
			uint8_t code[22] = {
				0x55,                   // push ebp (curCnt)
				0x8D, 0x44, 0x24, 0x5C, // lea eax, [esp+0x5C] (&sphere)
				0x50,                   // push eax
				0x53,                   // push ebx (colData)
				0xE8, 0, 0, 0, 0,       // call ProcessColModelsSphereTriLoop
				0x83, 0xC4, 0x0C,       // add esp, 0x0C
				0x89, 0xC5,             // mov ebp, eax
				0xE9, 0, 0, 0, 0        // jmp 0x00418C80
			};
			const int32_t rCall = Rel32(stub + 7, reinterpret_cast<const void *>(&ProcessColModelsSphereTriLoop));
			const int32_t rRet  = Rel32(stub + 17, reinterpret_cast<const void *>(kFgLoopEnd));
			memcpy(code + 8, &rCall, 4); memcpy(code + 18, &rRet, 4);
			memcpy(stub, code, sizeof(code));
			FlushInstructionCache(GetCurrentProcess(), stub, sizeof(code));
			uint8_t jmp[5] = { 0xE9u, 0, 0, 0, 0 };
			const int32_t rStub = Rel32(reinterpret_cast<const void *>(kFgLoopStart), stub);
			memcpy(jmp + 1, &rStub, 4);
			if (PatchBytes(kFgLoopStart, nullptr, jmp, 5)) fgLoopDone = 1;
		}
	}

	LogInfo("MathSse2 [Col]: Tri=%d/4(chained=%d) Box=%d/3 SphPair=%d/2 LosLoop=%d/%d FgLoop=%d",
	        triDone, triChained, boxDone, pairDone, losLoopDone, losFullDone, fgLoopDone);
}

void InstallMathSse2()
{
	static bool s_installed = false;
	if (s_installed) return;
	if (!g_cfg.mathSse2) {
		LogInfo("MathSse2: disabled in ModernCore.ini");
		return;
	}
	if (!IsGta10US()) {
		LogInfo("MathSse2: non-1.0US exe - skipped");
		return;
	}
	if (GetModuleHandleA("ModernFpsBoost.asi") != nullptr) {
		LogInfo("MathSse2: ModernFpsBoost.asi detected - skipped");
		return;
	}
	s_installed = true;
	InstallColSse2();
	InstallMatAnimSse2();
}

} // namespace mc::sim
