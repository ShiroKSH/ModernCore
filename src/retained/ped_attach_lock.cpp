// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "retained/ped_attach_lock.h"
#include "retained/motion_tracker.h"

#include "core/config.h"
#include "core/gta_addrs.h"
#include "core/log.h"
#include "core/patch.h"
#include "core/rw_types.h"
#include "gfx/d3d11_device9.h"

#include <algorithm>
#include <math.h>
#include <string.h>
#include <vector>
#include <windows.h>

namespace mc::retained {
namespace {

constexpr uint32_t kMaxRemoteBones    = 64u;
constexpr uint32_t kMaxRemotePeds     = 256u;
constexpr uint32_t kPedTableMask      = kMaxRemotePeds - 1u;
constexpr uint32_t kGridSize          = 512u;
constexpr uint32_t kGridMask          = kGridSize - 1u;
constexpr float    kInvCell           = 0.25f; // 4.0 m cells
constexpr uint32_t kMaxRescues        = 128u;
constexpr uint32_t kMaxCjFix          = 16u;
constexpr int      kDefaultPedStride  = 0x7C4;
constexpr int      kDefaultObjStride  = 0x19C;

using RwFrameGetLtmFn    = rw::RwMatrix *(__cdecl *)(rw::RwFrame *);
using CObjectRenderFn    = void(__fastcall *)(void *self, void *edx);
using VoidCdeclFn        = void(__cdecl *)();
using AddEntityVisibleFn = void(__cdecl *)(void *entity, float dist);

struct GtaPool {
	uint8_t     *objects;
	signed char *flags;
	int          size;
};

struct RwClumpHead {
	rw::RwObject object;
	rw::RwLLLink atomicList;
};

struct BonePose {
	float pos[3];
	float quat[4];
	bool  flipped;
};

struct BoneCarry {
	float   negDelta[3];
	float   backQuat[4];
	uint8_t hasPrev;
};

struct RemotePedEntry {
	uintptr_t pedKey      = 0u;
	uintptr_t hierKey     = 0u;
	uintptr_t rootFrame   = 0u;
	uint64_t  lastFrame   = 0u;
	uint32_t  boneCount   = 0u;
	bool      hasPrev     = false;
	float     rootPos[3]  = {};
	BonePose  currBones[kMaxRemoteBones]{};
	BonePose  prevBones[kMaxRemoteBones]{};
	float     rawNegDelta[kMaxRemoteBones][3]{};
	float     rawBackQuat[kMaxRemoteBones][4]{};
	uint8_t   rawValid[kMaxRemoteBones]{};
	BoneCarry prevCarry[kMaxRemoteBones]{};
};

struct RescueEntry {
	void    *obj           = nullptr;
	void    *hostPed       = nullptr;
	int8_t   objPoolRef    = -1;
	int8_t   pedPoolRef    = -1;
	uint64_t lastSeenFrame = 0u;
};

mc::gfx::ProxyD3D11Device9 *g_dev              = nullptr;
bool                        g_installed        = false;
bool                        g_objHooked        = false, g_weapHooked = false, g_pedRndHooked = false;
bool                        g_postPedsHooked   = false;
CObjectRenderFn             g_origCObjectRnd   = nullptr, g_origPedWeapRnd = nullptr, g_origPedRnd = nullptr;
VoidCdeclFn                 g_origPostPeds     = nullptr;
uint8_t                     g_savedPostCall[5] = {};
uint8_t                     g_savedObjE9[5] = {}, g_savedWeapE9[5] = {}, g_savedPedE9[5] = {};
bool                        g_objChained = false, g_weapChained = false, g_pedChained = false;

uintptr_t g_pedPoolAddr = gta::kPedPoolPtr;
int       g_pedStride   = kDefaultPedStride;
uintptr_t g_objPoolAddr = gta::kObjectPoolPtr;
int       g_objStride   = kDefaultObjStride;
uintptr_t g_visArrAddr  = gta::kVisibleEntitiesArray;
uintptr_t g_visCntAddr  = gta::kVisibleEntitiesCount;
int32_t   g_skinAtmOff  = 0;

void *g_curRenderObj = nullptr;
void *g_curWeapPed   = nullptr;
int   g_inPedRender  = 0;
bool  g_inVehRender  = false;

uint64_t       g_curFrameId   = UINT64_MAX;
uint32_t       g_activeCount  = 0u;
uint16_t       g_activeSlots[kMaxRemotePeds]{};
RemotePedEntry g_peds[kMaxRemotePeds]{};

uint16_t g_gridHead[kGridSize]{};
uint16_t g_gridGen[kGridSize]{};
uint16_t g_gridNext[kMaxRemotePeds]{};
uint16_t g_gridCurGen = 1u;

RescueEntry g_rescues[kMaxRescues]{};
uint32_t    g_rescueCount = 0u;

inline uint32_t HashPtr(uintptr_t v)
{
	uint32_t x = static_cast<uint32_t>(v);
	x ^= x >> 16u;
	x *= 0x7FEB352Du;
	x ^= x >> 15u;
	return x;
}

inline uint32_t CellHash(int ix, int iy, int iz)
{
	return (static_cast<uint32_t>(ix) * 73856093u ^
	        static_cast<uint32_t>(iy) * 19349663u ^
	        static_cast<uint32_t>(iz) * 83492791u) & kGridMask;
}

inline void Vec3Norm(float v[3])
{
	const float l2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
	if (l2 > 1e-12f) {
		const float inv = 1.0f / sqrtf(l2);
		v[0] *= inv; v[1] *= inv; v[2] *= inv;
	}
}

inline void BasisToQuat(const float c0[3], const float c1[3], const float c2[3], float q[4])
{
	const float m00 = c0[0], m01 = c1[0], m02 = c2[0];
	const float m10 = c0[1], m11 = c1[1], m12 = c2[1];
	const float m20 = c0[2], m21 = c1[2], m22 = c2[2];
	const float tr  = m00 + m11 + m22;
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
	else           { q[0] = q[1] = q[2] = 0.0f; q[3] = 1.0f; }
}

inline void ExtractNodePose(const rw::RwMatrix &m, BonePose &out)
{
	float c0[3] = { m.right.x, m.right.y, m.right.z };
	float c1[3] = { m.up.x,    m.up.y,    m.up.z };
	float c2[3] = { m.at.x,    m.at.y,    m.at.z };
	Vec3Norm(c0); Vec3Norm(c1); Vec3Norm(c2);
	const float det = c0[0] * (c1[1] * c2[2] - c1[2] * c2[1])
	                - c0[1] * (c1[0] * c2[2] - c1[2] * c2[0])
	                + c0[2] * (c1[0] * c2[1] - c1[1] * c2[0]);
	out.flipped = (det < 0.0f);
	if (out.flipped) { c0[0] = -c0[0]; c0[1] = -c0[1]; c0[2] = -c0[2]; }
	// Gram-Schmidt orthonormalization removes shear from non-uniformly scaled attachments.
	const float d01 = c0[0] * c1[0] + c0[1] * c1[1] + c0[2] * c1[2];
	c1[0] -= d01 * c0[0]; c1[1] -= d01 * c0[1]; c1[2] -= d01 * c0[2]; Vec3Norm(c1);
	c2[0] = c0[1] * c1[2] - c0[2] * c1[1]; c2[1] = c0[2] * c1[0] - c0[0] * c1[2]; c2[2] = c0[0] * c1[1] - c0[1] * c1[0];
	BasisToQuat(c0, c1, c2, out.quat);
	out.pos[0] = m.pos.x; out.pos[1] = m.pos.y; out.pos[2] = m.pos.z;
}

inline void MulRwMatrix(const rw::RwMatrix &a, const rw::RwMatrix &b, rw::RwMatrix &o)
{
	o.right.x = a.right.x * b.right.x + a.right.y * b.up.x + a.right.z * b.at.x;
	o.right.y = a.right.x * b.right.y + a.right.y * b.up.y + a.right.z * b.at.y;
	o.right.z = a.right.x * b.right.z + a.right.y * b.up.z + a.right.z * b.at.z;
	o.flags   = 0;
	o.up.x    = a.up.x * b.right.x + a.up.y * b.up.x + a.up.z * b.at.x;
	o.up.y    = a.up.x * b.right.y + a.up.y * b.up.y + a.up.z * b.at.y;
	o.up.z    = a.up.x * b.right.z + a.up.y * b.up.z + a.up.z * b.at.z;
	o.pad1    = 0;
	o.at.x    = a.at.x * b.right.x + a.at.y * b.up.x + a.at.z * b.at.x;
	o.at.y    = a.at.x * b.right.y + a.at.y * b.up.y + a.at.z * b.at.y;
	o.at.z    = a.at.x * b.right.z + a.at.y * b.up.z + a.at.z * b.at.z;
	o.pad2    = 0;
	o.pos.x   = a.pos.x * b.right.x + a.pos.y * b.up.x + a.pos.z * b.at.x + b.pos.x;
	o.pos.y   = a.pos.x * b.right.y + a.pos.y * b.up.y + a.pos.z * b.at.y + b.pos.y;
	o.pos.z   = a.pos.x * b.right.z + a.pos.y * b.up.z + a.pos.z * b.at.z + b.pos.z;
	o.pad3    = 0;
}

inline void QuatMul(const float a[4], const float b[4], float out[4])
{
	out[0] = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
	out[1] = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
	out[2] = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
	out[3] = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
	if (out[3] < 0.0f) { out[0] = -out[0]; out[1] = -out[1]; out[2] = -out[2]; out[3] = -out[3]; }
}

inline void QuatMulConjB(const float a[4], const float b[4], float out[4])
{
	const float bx = -b[0], by = -b[1], bz = -b[2], bw = b[3];
	out[0] = a[3] * bx + a[0] * bw + a[1] * bz - a[2] * by;
	out[1] = a[3] * by - a[0] * bz + a[1] * bw + a[2] * bx;
	out[2] = a[3] * bz + a[0] * by - a[1] * bx + a[2] * bw;
	out[3] = a[3] * bw - a[0] * bx - a[1] * by - a[2] * bz;
	if (out[3] < 0.0f) { out[0] = -out[0]; out[1] = -out[1]; out[2] = -out[2]; out[3] = -out[3]; }
}

inline void QuatMulConjA(const float a[4], const float b[4], float out[4])
{
	const float ax = -a[0], ay = -a[1], az = -a[2], aw = a[3];
	out[0] = aw * b[0] + ax * b[3] + ay * b[2] - az * b[1];
	out[1] = aw * b[1] - ax * b[2] + ay * b[3] + az * b[0];
	out[2] = aw * b[2] + ax * b[1] - ay * b[0] + az * b[3];
	out[3] = aw * b[3] - ax * b[0] - ay * b[1] - az * b[2];
	if (out[3] < 0.0f) { out[0] = -out[0]; out[1] = -out[1]; out[2] = -out[2]; out[3] = -out[3]; }
}

inline void QuatRotVec(const float q[4], const float v[3], float out[3])
{
	const float tx = 2.0f * (q[1] * v[2] - q[2] * v[1]);
	const float ty = 2.0f * (q[2] * v[0] - q[0] * v[2]);
	const float tz = 2.0f * (q[0] * v[1] - q[1] * v[0]);
	out[0] = v[0] + q[3] * tx + (q[1] * tz - q[2] * ty);
	out[1] = v[1] + q[3] * ty + (q[2] * tx - q[0] * tz);
	out[2] = v[2] + q[3] * tz + (q[0] * ty - q[1] * tx);
}

void ProbeLiveAddresses()
{
	auto readU32 = [](uintptr_t addr, uint32_t &out) -> bool {
		return IsReadableRange(reinterpret_cast<const void *>(addr), 4) &&
		       SafeReadBytes(reinterpret_cast<const void *>(addr), &out, 4);
	};
	auto matchB = [](uintptr_t addr, const uint8_t *pat, size_t n) -> bool {
		uint8_t buf[8]{};
		return n <= sizeof(buf) && SafeReadBytes(reinterpret_cast<const void *>(addr), buf, n) &&
		       memcmp(buf, pat, n) == 0;
	};
	// FLA-safe probe of CPools::ms_pPedPool / ms_pObjectPool (matches ref_pool_fix.cpp).
	static constexpr uint8_t kMovEdi[2]  = { 0x8B, 0x3D };
	static constexpr uint8_t kImulEbx[2] = { 0x69, 0xDB };
	static constexpr uint8_t kSubEbx[2]  = { 0x81, 0xEB };
	static constexpr uint8_t kMovEbx[2]  = { 0x8B, 0x1D };
	static constexpr uint8_t kImulEdi[2] = { 0x69, 0xFF };
	static constexpr uint8_t kSubEdi[2]  = { 0x81, 0xEF };

	uint32_t pPool = 0, pStr1 = 0, pStr2 = 0;
	if (matchB(0x00571BC3u, kMovEdi, 2) && matchB(0x00571BD2u, kImulEbx, 2) && matchB(0x00571BE0u, kSubEbx, 2) &&
	    readU32(0x00571BC5u, pPool) && readU32(0x00571BD4u, pStr1) && readU32(0x00571BE2u, pStr2) &&
	    pStr1 == pStr2 && pStr1 >= 0x200u && pStr1 <= 0x4000u &&
	    IsReadableRange(reinterpret_cast<const void *>(pPool), 4)) {
		g_pedPoolAddr = pPool;
		g_pedStride   = static_cast<int>(pStr1);
	}
	uint32_t oPool = 0, oStr1 = 0, oStr2 = 0;
	if (matchB(0x00571C51u, kMovEbx, 2) && matchB(0x00571C60u, kImulEdi, 2) && matchB(0x00571C6Eu, kSubEdi, 2) &&
	    readU32(0x00571C53u, oPool) && readU32(0x00571C62u, oStr1) && readU32(0x00571C70u, oStr2) &&
	    oStr1 == oStr2 && oStr1 >= 0x100u && oStr1 <= 0x4000u &&
	    IsReadableRange(reinterpret_cast<const void *>(oPool), 4)) {
		g_objPoolAddr = oPool;
		g_objStride   = static_cast<int>(oStr1);
	}
	// FLA-safe probe of CRenderer::ms_nNoOfVisibleEntities / ms_aVisibleEntityPtrs inside AddEntityToRenderList.
	static constexpr uint8_t kMovEax[1]    = { 0xA1 };
	static constexpr uint8_t kStoreVis[3]  = { 0x89, 0x34, 0x85 };
	uint32_t visCnt = 0, visArr = 0;
	if (matchB(0x00553521u, kMovEax, 1) && readU32(0x00553522u, visCnt) &&
	    IsReadableRange(reinterpret_cast<const void *>(visCnt), 4)) {
		g_visCntAddr = visCnt;
	}
	if (matchB(0x00553526u, kStoreVis, 3) && readU32(0x00553529u, visArr) &&
	    IsReadableRange(reinterpret_cast<const void *>(visArr), 16)) {
		g_visArrAddr = visArr;
	}
}

inline const uint8_t *GetLocalPlayerPed()
{
	const uint8_t idx = *reinterpret_cast<const uint8_t *>(0x00B7CD74u);
	if (idx < 2u) {
		const uint8_t *p = *reinterpret_cast<const uint8_t *const *>(0x00B7CD98u + static_cast<size_t>(idx) * 0x190u);
		if (p) return p;
	}
	return *reinterpret_cast<const uint8_t *const *>(0x00B6F5F0u);
}

inline bool CheckPoolSlotLiveness(uintptr_t poolAddr, int stride, const void *ptr, int8_t &outRef)
{
	outRef = -1;
	if (!ptr || stride <= 0) return false;
	const GtaPool *pool = *reinterpret_cast<GtaPool *const *>(poolAddr);
	if (!pool || !pool->objects || !pool->flags || pool->size <= 0 || pool->size > 131072) return false;
	const uintptr_t base = reinterpret_cast<uintptr_t>(pool->objects);
	const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
	if (addr < base) return false;
	const uintptr_t diff = addr - base;
	const size_t idx = diff / static_cast<size_t>(stride);
	if (idx >= static_cast<size_t>(pool->size) || (diff % static_cast<size_t>(stride)) != 0u) return false;
	const signed char f = pool->flags[idx];
	if (f < 0) return false;
	outRef = static_cast<int8_t>(f);
	return true;
}

void RegisterRescueObj(void *obj, void *hostPed, uint64_t frameId)
{
	if (!obj || !hostPed) return;
	int8_t oRef = -1, pRef = -1;
	__try {
		if (!CheckPoolSlotLiveness(g_objPoolAddr, g_objStride, obj, oRef)) return;
		if (!CheckPoolSlotLiveness(g_pedPoolAddr, g_pedStride, hostPed, pRef)) return;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return;
	}
	for (uint32_t i = 0; i < g_rescueCount; ++i) {
		if (g_rescues[i].obj == obj) {
			g_rescues[i].hostPed       = hostPed;
			g_rescues[i].objPoolRef    = oRef;
			g_rescues[i].pedPoolRef    = pRef;
			g_rescues[i].lastSeenFrame = frameId;
			return;
		}
	}
	if (g_rescueCount < kMaxRescues) {
		g_rescues[g_rescueCount++] = { obj, hostPed, oRef, pRef, frameId };
	} else {
		uint32_t oldest = 0u;
		for (uint32_t i = 1u; i < kMaxRescues; ++i)
			if (g_rescues[i].lastSeenFrame < g_rescues[oldest].lastSeenFrame) oldest = i;
		g_rescues[oldest] = { obj, hostPed, oRef, pRef, frameId };
	}
}

void ResetGrid()
{
	if (++g_gridCurGen == 0u) {
		memset(g_gridGen, 0, sizeof(g_gridGen));
		g_gridCurGen = 1u;
	}
}

void InsertGrid(uint16_t slot, float x, float y, float z)
{
	const int ix = static_cast<int>(floorf(x * kInvCell));
	const int iy = static_cast<int>(floorf(y * kInvCell));
	const int iz = static_cast<int>(floorf(z * kInvCell));
	const uint32_t h = CellHash(ix, iy, iz);
	g_gridNext[slot] = (g_gridGen[h] == g_gridCurGen) ? g_gridHead[h] : 0xFFFFu;
	g_gridGen[h]     = g_gridCurGen;
	g_gridHead[h]    = slot;
}

RemotePedEntry *FindOrAllocPed(uintptr_t pedKey, uint16_t &outSlot)
{
	const uint32_t start = HashPtr(pedKey) & kPedTableMask;
	uint32_t freeSlot = kMaxRemotePeds;
	uint32_t staleSlot = kMaxRemotePeds;
	uint64_t oldestFrame = UINT64_MAX;
	for (uint32_t p = 0; p < kMaxRemotePeds; ++p) {
		const uint32_t idx = (start + p) & kPedTableMask;
		if (g_peds[idx].pedKey == pedKey) {
			outSlot = static_cast<uint16_t>(idx);
			return &g_peds[idx];
		}
		if (g_peds[idx].pedKey == 0u) {
			if (freeSlot == kMaxRemotePeds) freeSlot = idx;
			break;
		}
		if (g_peds[idx].lastFrame != g_curFrameId && g_peds[idx].lastFrame < oldestFrame) {
			oldestFrame = g_peds[idx].lastFrame;
			staleSlot   = idx;
		}
	}
	const uint32_t useIdx = (freeSlot < kMaxRemotePeds) ? freeSlot : staleSlot;
	if (useIdx >= kMaxRemotePeds) return nullptr;
	g_peds[useIdx] = RemotePedEntry{};
	g_peds[useIdx].pedKey = pedKey;
	outSlot = static_cast<uint16_t>(useIdx);
	return &g_peds[useIdx];
}

RemotePedEntry *FindExistingPed(uintptr_t pedKey)
{
	const uint32_t start = HashPtr(pedKey) & kPedTableMask;
	for (uint32_t p = 0; p < kMaxRemotePeds; ++p) {
		const uint32_t idx = (start + p) & kPedTableMask;
		if (g_peds[idx].pedKey == pedKey) return &g_peds[idx];
		if (g_peds[idx].pedKey == 0u) return nullptr;
	}
	return nullptr;
}

bool ExtractPedHierarchy(const uint8_t *ped, const rw::RpHAnimHierarchy *&outHier,
                         const rw::RwFrame *&outAtmFr, rw::RwMatrix &outAtmLtm)
{
	if (g_skinAtmOff <= 0) {
		int32_t off = 0;
		SafeReadBytes(reinterpret_cast<const void *>(gta::kSkinGlobalsAtomicOff), &off, 4);
		if (off <= 0 || off > 0x2000) return false;
		g_skinAtmOff = off;
	}
	const auto *clump = *reinterpret_cast<const RwClumpHead *const *>(ped + 0x18u);
	if (!clump || reinterpret_cast<uintptr_t>(clump) < 0x10000u || clump->object.type != 2u) return false;

	const rw::RwLLLink *sentinel = &clump->atomicList;
	const rw::RwLLLink *link = sentinel->next;
	for (int step = 0; step < 16 && link && link != sentinel && reinterpret_cast<uintptr_t>(link) >= 0x10000u; ++step) {
		const auto *atomic = reinterpret_cast<const rw::RpAtomic *>(
			reinterpret_cast<const uint8_t *>(link) - offsetof(rw::RpAtomic, inClumpLink));
		if (atomic->clump != clump) break;
		const auto *hier = *reinterpret_cast<const rw::RpHAnimHierarchy *const *>(
			reinterpret_cast<const uint8_t *>(atomic) + g_skinAtmOff);
		if (hier && reinterpret_cast<uintptr_t>(hier) >= 0x10000u &&
		    hier->numNodes > 0 && hier->numNodes <= static_cast<int32_t>(kMaxRemoteBones) &&
		    atomic->object.object.parent && reinterpret_cast<uintptr_t>(atomic->object.object.parent) >= 0x10000u) {
			const auto *atmFr = static_cast<const rw::RwFrame *>(atomic->object.object.parent);
			auto fnGetLtm = reinterpret_cast<RwFrameGetLtmFn>(gta::kRwFrameGetLtm);
			const rw::RwMatrix *ltm = ((atmFr->object.privateFlags & 0x03u) == 0u)
				? &atmFr->ltm : fnGetLtm(const_cast<rw::RwFrame *>(atmFr));
			if (!ltm) return false;
			outHier   = hier;
			outAtmFr  = atmFr;
			outAtmLtm = *ltm;
			return true;
		}
		link = link->next;
	}
	return false;
}

void SampleRemotePedsSeh(uint64_t frameId)
{
	__try {
		const GtaPool *pedPool = *reinterpret_cast<GtaPool *const *>(g_pedPoolAddr);
		if (!pedPool || !pedPool->objects || !pedPool->flags || pedPool->size <= 0 || pedPool->size > 65536) return;
		const uint8_t *localPed = GetLocalPlayerPed();
		auto fnGetLtm = reinterpret_cast<RwFrameGetLtmFn>(gta::kRwFrameGetLtm);
		BonePose tmpBones[kMaxRemoteBones]{};

		for (int i = 0; i < pedPool->size; ++i) {
			if (pedPool->flags[i] < 0) continue;
			const uint8_t *ped = pedPool->objects + static_cast<size_t>(i) * static_cast<size_t>(g_pedStride);
			if (ped == localPed) continue;

			const rw::RpHAnimHierarchy *hier = nullptr;
			const rw::RwFrame *atmFr = nullptr;
			rw::RwMatrix atmLtm{};
			if (!ExtractPedHierarchy(ped, hier, atmFr, atmLtm)) continue;

			const uint32_t nBones = static_cast<uint32_t>(hier->numNodes);
			const bool noMats = (hier->flags & rw::kHAnimNoMatrices) != 0;
			const bool localSpace = !noMats && ((hier->flags & rw::kHAnimLocalSpaceMat) != 0);
			if (noMats) {
				if (!hier->pNodeInfo || reinterpret_cast<uintptr_t>(hier->pNodeInfo) < 0x10000u) continue;
				for (uint32_t b = 0; b < nBones; ++b) {
					rw::RwFrame *nf = hier->pNodeInfo[b].pFrame;
					const rw::RwMatrix *ltm = (nf && reinterpret_cast<uintptr_t>(nf) >= 0x10000u)
						? (((nf->object.privateFlags & 0x03u) == 0u) ? &nf->ltm : fnGetLtm(nf))
						: &atmLtm;
					ExtractNodePose(ltm ? *ltm : atmLtm, tmpBones[b]);
				}
			} else {
				if (!hier->pMatrixArray || reinterpret_cast<uintptr_t>(hier->pMatrixArray) < 0x10000u) continue;
				for (uint32_t b = 0; b < nBones; ++b) {
					rw::RwMatrix nodeWorld{};
					if (localSpace) MulRwMatrix(hier->pMatrixArray[b], atmLtm, nodeWorld);
					else            nodeWorld = hier->pMatrixArray[b];
					ExtractNodePose(nodeWorld, tmpBones[b]);
				}
			}

			uint16_t slot = 0u;
			RemotePedEntry *pe = FindOrAllocPed(reinterpret_cast<uintptr_t>(ped), slot);
			if (!pe) continue;

			const uintptr_t hKey = reinterpret_cast<uintptr_t>(hier);
			const bool cont = (pe->lastFrame + 1u == frameId && pe->boneCount == nBones && pe->hierKey == hKey);
			if (cont) {
				memcpy(pe->prevBones, pe->currBones, nBones * sizeof(BonePose));
				pe->hasPrev = true;
			} else {
				pe->hasPrev = false;
				memset(pe->prevCarry, 0, nBones * sizeof(BoneCarry));
			}
			memcpy(pe->currBones, tmpBones, nBones * sizeof(BonePose));
			pe->hierKey   = hKey;
			pe->rootFrame = reinterpret_cast<uintptr_t>((atmFr->root && reinterpret_cast<uintptr_t>(atmFr->root) >= 0x10000u) ? atmFr->root : atmFr);
			pe->lastFrame = frameId;
			pe->boneCount = nBones;
			pe->rootPos[0] = tmpBones[0].pos[0];
			pe->rootPos[1] = tmpBones[0].pos[1];
			pe->rootPos[2] = tmpBones[0].pos[2];

			for (uint32_t b = 0; b < nBones; ++b) {
				if (pe->hasPrev && pe->prevBones[b].flipped == pe->currBones[b].flipped) {
					const float ndx = pe->prevBones[b].pos[0] - pe->currBones[b].pos[0];
					const float ndy = pe->prevBones[b].pos[1] - pe->currBones[b].pos[1];
					const float ndz = pe->prevBones[b].pos[2] - pe->currBones[b].pos[2];
					const float bd2 = ndx * ndx + ndy * ndy + ndz * ndz;
					float bq[4]{};
					QuatMulConjB(pe->prevBones[b].quat, pe->currBones[b].quat, bq);
					// Exact same validity threshold as PedSkinBatcher::SolveBoneJobsRange (ped_skin_batch.cpp:761).
					if (bd2 <= MotionTracker::Instance().FrameMaxDistSq() && bq[3] >= 0.258f && (bd2 > 1e-8f || bq[3] < 0.9999995f)) {
						pe->rawNegDelta[b][0] = ndx;
						pe->rawNegDelta[b][1] = ndy;
						pe->rawNegDelta[b][2] = ndz;
						memcpy(pe->rawBackQuat[b], bq, 16u);
						pe->rawValid[b] = 1u;
						continue;
					}
				}
				pe->rawNegDelta[b][0] = pe->rawNegDelta[b][1] = pe->rawNegDelta[b][2] = 0.0f;
				pe->rawBackQuat[b][0] = pe->rawBackQuat[b][1] = pe->rawBackQuat[b][2] = 0.0f;
				pe->rawBackQuat[b][3] = 1.0f;
				pe->rawValid[b]       = 0u;
			}

			if (g_activeCount < kMaxRemotePeds)
				g_activeSlots[g_activeCount++] = slot;
			InsertGrid(slot, pe->rootPos[0], pe->rootPos[1], pe->rootPos[2]);
		}
	} __except (EXCEPTION_EXECUTE_HANDLER) {
	}
}

void __fastcall hkCObjectRender(void *self, void *edx)
{
	void *prev = g_curRenderObj;
	g_curRenderObj = self;
	g_origCObjectRnd(self, edx);
	g_curRenderObj = prev;
}

void __fastcall hkCPedRenderWeapon(void *self, void *edx)
{
	void *prev = g_curWeapPed;
	g_curWeapPed = self;
	g_origPedWeapRnd(self, edx);
	g_curWeapPed = prev;
}

void __fastcall hkCPedRender(void *self, void *edx)
{
	++g_inPedRender;
	g_origPedRnd(self, edx);
	--g_inPedRender;
}

bool HookTrampolineOrChainE9(uintptr_t addr, size_t copyLen, const uint8_t *expect, void *hook,
                             CObjectRenderFn &outOrig, uint8_t savedE9[5], bool &outChained)
{
	outChained = false;
	if (PatchTrampoline(addr, copyLen, expect, hook, reinterpret_cast<void **>(&outOrig)))
		return true;
	uint8_t cur[5]{};
	if (!SafeReadBytes(reinterpret_cast<const void *>(addr), cur, 5) || cur[0] != 0xE9u)
		return false;
	int32_t origRel = 0; memcpy(&origRel, cur + 1, 4);
	const uintptr_t target = (addr + 5u) + static_cast<uintptr_t>(static_cast<intptr_t>(origRel));
	if (!IsExecutableCodeAddr(target)) return false;
	memcpy(savedE9, cur, 5);
	uint8_t patch[5] = { 0xE9u, 0, 0, 0, 0 };
	const int32_t newRel = static_cast<int32_t>(reinterpret_cast<uintptr_t>(hook) - (addr + 5u));
	memcpy(patch + 1, &newRel, 4);
	if (!PatchBytes(addr, cur, patch, 5)) return false;
	outOrig = reinterpret_cast<CObjectRenderFn>(target);
	outChained = true;
	return true;
}

void __cdecl hkProcessPedsAfterPreRender()
{
	// Pre-call: temporarily clear bDontUpdateHierarchy (0x800000) on CJ peds (modelId == 0)
	// so samp.dll / azmp.dll UpdateRpHAnim refreshes hier->pMatrixArray before attaching CObjects.
	uint8_t *clearedCj[kMaxCjFix]{};
	uint32_t nCj = 0u;
	__try {
		const GtaPool *pedPool = *reinterpret_cast<GtaPool *const *>(g_pedPoolAddr);
		if (pedPool && pedPool->objects && pedPool->flags && pedPool->size > 0 && pedPool->size <= 65536) {
			for (int i = 0; i < pedPool->size && nCj < kMaxCjFix; ++i) {
				if (pedPool->flags[i] < 0) continue;
				uint8_t *ped = pedPool->objects + static_cast<size_t>(i) * static_cast<size_t>(g_pedStride);
				if (*reinterpret_cast<const void *const *>(ped + 0x18u) == nullptr) continue;
				if (*reinterpret_cast<const int16_t *>(ped + 0x22u) != 0) continue;
				uint32_t &flags = *reinterpret_cast<uint32_t *>(ped + 0x1Cu);
				if ((flags & 0x00800000u) != 0u) {
					flags &= ~0x00800000u;
					clearedCj[nCj++] = ped;
				}
			}
		}
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		nCj = 0u;
	}

	if (g_origPostPeds)
		g_origPostPeds();

	if (nCj > 0u) {
		__try {
			for (uint32_t i = 0; i < nCj; ++i)
				*reinterpret_cast<uint32_t *>(clearedCj[i] + 0x1Cu) |= 0x00800000u;
		} __except (EXCEPTION_EXECUTE_HANDLER) {
		}
	}

	if (g_dev && IsSubTickInterpActive()) {
		const uint64_t fid = g_dev->CurrentFrameId();
		PedAttachLock::Instance().RescueCulledAttachedObjects(fid);
		PedAttachLock::Instance().SampleRemotePeds(fid);
	}
}

} // namespace

PedAttachLock &PedAttachLock::Instance()
{
	static PedAttachLock s_inst;
	return s_inst;
}

bool PedAttachLock::IsInCObjectRender()   { return g_curRenderObj != nullptr; }
void *PedAttachLock::CurrentRenderObject(){ return g_curRenderObj; }
bool PedAttachLock::IsInPedRender()       { return g_inPedRender > 0; }
bool PedAttachLock::IsInPedWeaponRender() { return g_curWeapPed != nullptr; }
bool PedAttachLock::IsInLocalWeaponRender()
{
	if (!g_curWeapPed) return false;
	void *localPed = nullptr;
	return SafeReadBytes(reinterpret_cast<const void *>(0x00B6F5F0u), &localPed, sizeof(localPed)) && localPed == g_curWeapPed;
}
bool PedAttachLock::IsInVehicleRender()   { return g_inVehRender; }
void PedAttachLock::SetInVehicleRender(bool inVeh) { g_inVehRender = inVeh; }

bool PedAttachLock::Install(mc::gfx::ProxyD3D11Device9 *dev)
{
	if (g_installed || !dev || !IsGta10US()) return false;
	g_dev = dev;
	ProbeLiveAddresses();

	// Verified 1.0 US prologues with automatic E9 JMP-chaining when samp.dll / azmp.dll / _core.asi already hooked.
	static constexpr uint8_t kExpectObjRnd[9]  = { 0x56, 0x8B, 0xF1, 0x8B, 0x8E, 0x40, 0x01, 0x00, 0x00 };
	static constexpr uint8_t kExpectWeapRnd[7] = { 0x53, 0x56, 0x57, 0x6A, 0xFF, 0x8B, 0xF9 };
	static constexpr uint8_t kExpectPedRnd[7]  = { 0x83, 0xEC, 0x14, 0x53, 0x55, 0x8B, 0xE9 };
	g_objHooked    = HookTrampolineOrChainE9(gta::kCObjectRender, 9, kExpectObjRnd, reinterpret_cast<void *>(&hkCObjectRender), g_origCObjectRnd, g_savedObjE9, g_objChained);
	g_weapHooked   = HookTrampolineOrChainE9(gta::kCPedRenderWeapon, 7, kExpectWeapRnd, reinterpret_cast<void *>(&hkCPedRenderWeapon), g_origPedWeapRnd, g_savedWeapE9, g_weapChained);
	g_pedRndHooked = HookTrampolineOrChainE9(gta::kCPedRender, 7, kExpectPedRnd, reinterpret_cast<void *>(&hkCPedRender), g_origPedRnd, g_savedPedE9, g_pedChained);

	// Chain existing E8 rel32 call at 0x0053EA03 (Idle -> CWorld::ProcessPedsAfterPreRender, already hooked by samp.dll/azmp.dll).
	uint8_t curCall[5]{};
	if (SafeReadBytes(reinterpret_cast<const void *>(gta::kIdleProcessPedsAfterPreRenderCall), curCall, 5) &&
	    curCall[0] == 0xE8u) {
		int32_t origRel = 0;
		memcpy(&origRel, curCall + 1, 4);
		const uintptr_t origTarget = (gta::kIdleProcessPedsAfterPreRenderCall + 5u) + static_cast<uintptr_t>(origRel);
		g_origPostPeds = reinterpret_cast<VoidCdeclFn>(origTarget);
		memcpy(g_savedPostCall, curCall, 5);
		const int32_t newRel = static_cast<int32_t>(
			reinterpret_cast<uintptr_t>(&hkProcessPedsAfterPreRender) - (gta::kIdleProcessPedsAfterPreRenderCall + 5u));
		uint8_t patch[5] = { 0xE8u, 0, 0, 0, 0 };
		memcpy(patch + 1, &newRel, 4);
		g_postPedsHooked = PatchBytes(gta::kIdleProcessPedsAfterPreRenderCall, curCall, patch, 5);
	}

	g_installed = g_objHooked || g_weapHooked || g_pedRndHooked || g_postPedsHooked;
	LogInfo("PedAttachLock: installed (CObj=%d(ch=%d) Weap=%d Ped=%d PostPeds=%d pedPool=0x%08X/+0x%X visArr=0x%08X)",
	        g_objHooked ? 1 : 0, g_objChained ? 1 : 0, g_weapHooked ? 1 : 0, g_pedRndHooked ? 1 : 0, g_postPedsHooked ? 1 : 0,
	        static_cast<unsigned>(g_pedPoolAddr), g_pedStride, static_cast<unsigned>(g_visArrAddr));
	return g_installed;
}

void PedAttachLock::Shutdown()
{
	if (g_objChained)   { PatchBytes(gta::kCObjectRender, nullptr, g_savedObjE9, 5); g_objChained = false; }
	if (g_weapChained)  { PatchBytes(gta::kCPedRenderWeapon, nullptr, g_savedWeapE9, 5); g_weapChained = false; }
	if (g_pedChained)   { PatchBytes(gta::kCPedRender, nullptr, g_savedPedE9, 5); g_pedChained = false; }
	if (g_postPedsHooked) { PatchBytes(gta::kIdleProcessPedsAfterPreRenderCall, nullptr, g_savedPostCall, 5); g_postPedsHooked = false; }
	g_origPostPeds = nullptr; g_curRenderObj = nullptr; g_curWeapPed = nullptr; g_inPedRender = 0; g_inVehRender = false;
	g_dev = nullptr; g_installed = false;
	ResetAll();
}

void PedAttachLock::ResetAll()
{
	memset(g_peds, 0, sizeof(g_peds));
	g_activeCount  = 0u;
	g_rescueCount  = 0u;
	g_curFrameId   = UINT64_MAX;
	ResetGrid();
}

void PedAttachLock::SampleRemotePeds(uint64_t frameId)
{
	if (g_curFrameId == frameId) return;
	g_curFrameId  = frameId;
	g_activeCount = 0u;
	ResetGrid();
	SampleRemotePedsSeh(frameId);
}

void PedAttachLock::RescueCulledAttachedObjects(uint64_t frameId)
{
	if (g_rescueCount == 0u) return;
	__try {
		const uint32_t visCount = *reinterpret_cast<const uint32_t *>(g_visCntAddr);
		void *const *visArr = reinterpret_cast<void *const *>(g_visArrAddr);
		if (!visArr || visCount == 0u || visCount > 65536u) return;

		bool hostVis[kMaxRescues]{};
		bool objVis[kMaxRescues]{};

		// Fast 512-slot open-addressed pointer filter over g_rescues so the single pass over visArr is O(visCount).
		constexpr uint32_t kFSize = 512u;
		constexpr uint32_t kFMask = kFSize - 1u;
		uintptr_t fKeys[kFSize]{};
		auto markKey = [&](uintptr_t k) {
			uint32_t h = HashPtr(k) & kFMask;
			for (uint32_t p = 0; p < 16u; ++p) {
				const uint32_t idx = (h + p) & kFMask;
				if (fKeys[idx] == k || fKeys[idx] == 0u) { fKeys[idx] = k; return; }
			}
		};
		for (uint32_t i = 0; i < g_rescueCount; ++i) {
			markKey(reinterpret_cast<uintptr_t>(g_rescues[i].hostPed));
			markKey(reinterpret_cast<uintptr_t>(g_rescues[i].obj));
		}

		for (uint32_t v = 0; v < visCount; ++v) {
			void *ent = visArr[v];
			const uintptr_t k = reinterpret_cast<uintptr_t>(ent);
			if (k < 0x10000u) continue;
			uint32_t h = HashPtr(k) & kFMask;
			bool maybe = false;
			for (uint32_t p = 0; p < 16u; ++p) {
				const uint32_t idx = (h + p) & kFMask;
				if (fKeys[idx] == k) { maybe = true; break; }
				if (fKeys[idx] == 0u) break;
			}
			if (!maybe) continue;
			for (uint32_t i = 0; i < g_rescueCount; ++i) {
				if (g_rescues[i].hostPed == ent) hostVis[i] = true;
				if (g_rescues[i].obj == ent)     objVis[i]  = true;
			}
		}

		const auto fnAdd = reinterpret_cast<AddEntityVisibleFn>(gta::kAddEntityToRenderList);
		uint32_t writeIdx = 0u;
		for (uint32_t i = 0; i < g_rescueCount; ++i) {
			RescueEntry &r = g_rescues[i];
			int8_t oRef = -1, pRef = -1;
			const bool alive = CheckPoolSlotLiveness(g_objPoolAddr, g_objStride, r.obj, oRef) &&
			                   CheckPoolSlotLiveness(g_pedPoolAddr, g_pedStride, r.hostPed, pRef) &&
			                   (oRef == r.objPoolRef) && (pRef == r.pedPoolRef);
			if (!alive || (r.lastSeenFrame + 6u < frameId)) continue;

			if (hostVis[i] && !objVis[i]) {
				const auto *objBytes = static_cast<const uint8_t *>(r.obj);
				const void *rwObj = *reinterpret_cast<const void *const *>(objBytes + 0x18u);
				const uint32_t entFlags = *reinterpret_cast<const uint32_t *>(objBytes + 0x1Cu);
				const uint32_t objFlags = *reinterpret_cast<const uint32_t *>(objBytes + 0x140u);
				if (rwObj && reinterpret_cast<uintptr_t>(rwObj) >= 0x10000u &&
				    (entFlags & 0x80u) != 0u && (objFlags & 0x02000000u) == 0u) {
					const float *camP = reinterpret_cast<const float *>(gta::kTheCamera + 0x9A4u);
					float dist = 10.0f;
					if (const RemotePedEntry *pe = FindExistingPed(reinterpret_cast<uintptr_t>(r.hostPed))) {
						const float dx = pe->rootPos[0] - camP[0];
						const float dy = pe->rootPos[1] - camP[1];
						const float dz = pe->rootPos[2] - camP[2];
						const float d2 = dx * dx + dy * dy + dz * dz;
						if (isfinite(d2) && d2 >= 0.0f && d2 < 9e6f) dist = sqrtf(d2);
					}
					fnAdd(r.obj, dist);
					r.lastSeenFrame = frameId;
				}
			}
			if (writeIdx != i) g_rescues[writeIdx] = r;
			++writeIdx;
		}
		g_rescueCount = writeIdx;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
	}
}

bool PedAttachLock::ResolveRemoteAttach(uint64_t frameId, uintptr_t targetRootKey,
                                        const float currPos[3], const float currQuat[4], bool flipped,
                                        bool hasPrevObj, const float prevObjPos[3], const float prevObjQuat[4],
                                        uintptr_t &ioPedKey, int16_t &ioBoneIdx,
                                        float ioLocalPos[3], float ioLocalQuat[4],
                                        RemoteAttachDelta &outDelta)
{
	outDelta = RemoteAttachDelta{};
	outDelta.backQuat[3]      = 1.0f;
	outDelta.carryBackQuat[3] = 1.0f;
	if (g_inVehRender || g_curFrameId != frameId || g_activeCount == 0u)
		return false;

	RemotePedEntry *boundPed = nullptr;
	int32_t boundBone = -1;

	// 1. Steady-state O(1) verification (works even across cull-reentry frames where hasPrevObj == false!).
	if (ioPedKey != 0u && ioBoneIdx >= 0) {
		RemotePedEntry *pe = FindExistingPed(ioPedKey);
		if (pe && pe->lastFrame == frameId && pe->rootFrame != targetRootKey &&
		    static_cast<uint32_t>(ioBoneIdx) < pe->boneCount) {
			const BonePose &bn = pe->currBones[ioBoneIdx];
			float rotOff[3]{}, predQ[4]{};
			QuatRotVec(bn.quat, ioLocalPos, rotOff);
			QuatMul(bn.quat, ioLocalQuat, predQ);
			const float ex = currPos[0] - (bn.pos[0] + rotOff[0]);
			const float ey = currPos[1] - (bn.pos[1] + rotOff[1]);
			const float ez = currPos[2] - (bn.pos[2] + rotOff[2]);
			const float qd = fabsf(currQuat[0] * predQ[0] + currQuat[1] * predQ[1] +
			                       currQuat[2] * predQ[2] + currQuat[3] * predQ[3]);
			if (ex * ex + ey * ey + ez * ez < 2.5e-5f && qd > 0.9994f) {
				boundPed  = pe;
				boundBone = ioBoneIdx;
			} else {
				ioPedKey  = 0u;
				ioBoneIdx = -1;
			}
		} else {
			ioPedKey  = 0u;
			ioBoneIdx = -1;
		}
	}

	// 2. Unbound O(1) spatial-grid 6-DOF rigid-body bone-lock acquisition across nearby moving remote peds.
	if (!boundPed && hasPrevObj) {
		const int cx = static_cast<int>(floorf(currPos[0] * kInvCell));
		const int cy = static_cast<int>(floorf(currPos[1] * kInvCell));
		const int cz = static_cast<int>(floorf(currPos[2] * kInvCell));
		RemotePedEntry *bestPed = nullptr;
		int32_t bestBone = -1;
		float bestScore = 1e30f;

		for (int dx = -1; dx <= 1; ++dx) {
			for (int dy = -1; dy <= 1; ++dy) {
				for (int dz = -1; dz <= 1; ++dz) {
					const uint32_t h = CellHash(cx + dx, cy + dy, cz + dz);
					if (g_gridGen[h] != g_gridCurGen) continue;
					for (uint16_t slot = g_gridHead[h]; slot != 0xFFFFu; slot = g_gridNext[slot]) {
						RemotePedEntry &pe = g_peds[slot];
						if (!pe.hasPrev || pe.rootFrame == targetRootKey) continue;
						const float rdx = currPos[0] - pe.rootPos[0];
						const float rdy = currPos[1] - pe.rootPos[1];
						const float rdz = currPos[2] - pe.rootPos[2];
						if (rdx * rdx + rdy * rdy + rdz * rdz >= 4.0f) continue;

						for (uint32_t b = 0; b < pe.boneCount; ++b) {
							if (!pe.rawValid[b]) continue;
							const BonePose &bc = pe.currBones[b];
							const BonePose &bp = pe.prevBones[b];
							if (bc.flipped != bp.flipped) continue;
							const float lx = currPos[0] - bc.pos[0];
							const float ly = currPos[1] - bc.pos[1];
							const float lz = currPos[2] - bc.pos[2];
							const float l2 = lx * lx + ly * ly + lz * lz;
							if (l2 > 1.5625f) continue; // > 1.25 m from bone -> not a ped accessory

							float dq[4]{}, rRel[3]{}, predQ[4]{};
							const float rel[3] = { prevObjPos[0] - bp.pos[0], prevObjPos[1] - bp.pos[1], prevObjPos[2] - bp.pos[2] };
							QuatMulConjB(bc.quat, bp.quat, dq);
							QuatRotVec(dq, rel, rRel);
							QuatMul(dq, prevObjQuat, predQ);
							const float ex = currPos[0] - (bc.pos[0] + rRel[0]);
							const float ey = currPos[1] - (bc.pos[1] + rRel[1]);
							const float ez = currPos[2] - (bc.pos[2] + rRel[2]);
							const float pe2 = ex * ex + ey * ey + ez * ez;
							const float qd = fabsf(currQuat[0] * predQ[0] + currQuat[1] * predQ[1] +
							                       currQuat[2] * predQ[2] + currQuat[3] * predQ[3]);
							if (pe2 < 9.0e-6f && qd > 0.99994f) {
								const float sc = pe2 + (1.0f - qd) * 0.1f + l2 * 1e-7f;
								if (sc < bestScore) { bestScore = sc; bestPed = &pe; bestBone = static_cast<int32_t>(b); }
							}
						}
					}
				}
			}
		}

		if (bestPed && bestBone >= 0) {
			const BonePose &bc = bestPed->currBones[bestBone];
			const float invQ[4] = { -bc.quat[0], -bc.quat[1], -bc.quat[2], bc.quat[3] };
			const float relC[3] = { currPos[0] - bc.pos[0], currPos[1] - bc.pos[1], currPos[2] - bc.pos[2] };
			QuatRotVec(invQ, relC, ioLocalPos);
			QuatMulConjA(bc.quat, currQuat, ioLocalQuat);
			ioPedKey  = bestPed->pedKey;
			ioBoneIdx = static_cast<int16_t>(bestBone);
			boundPed  = bestPed;
			boundBone = bestBone;
		}
	}

	if (!boundPed || boundBone < 0)
		return false;

	if (g_curRenderObj)
		RegisterRescueObj(g_curRenderObj, reinterpret_cast<void *>(boundPed->pedKey), frameId);

	const uint32_t b = static_cast<uint32_t>(boundBone);
	const BonePose &bc = boundPed->currBones[b];
	outDelta.pivot[0] = bc.pos[0];
	outDelta.pivot[1] = bc.pos[1];
	outDelta.pivot[2] = bc.pos[2];

	if (boundPed->rawValid[b]) {
		outDelta.hasDelta    = true;
		outDelta.negDelta[0] = boundPed->rawNegDelta[b][0];
		outDelta.negDelta[1] = boundPed->rawNegDelta[b][1];
		outDelta.negDelta[2] = boundPed->rawNegDelta[b][2];
		memcpy(outDelta.backQuat, boundPed->rawBackQuat[b], 16u);
		const BoneCarry &pc = boundPed->prevCarry[b];
		if (pc.hasPrev) {
			outDelta.hasCarry         = true;
			outDelta.carryNegDelta[0] = pc.negDelta[0];
			outDelta.carryNegDelta[1] = pc.negDelta[1];
			outDelta.carryNegDelta[2] = pc.negDelta[2];
			memcpy(outDelta.carryBackQuat, pc.backQuat, 16u);
		}
	}
	(void)flipped;
	return true;
}

void PedAttachLock::AdvanceBoneCarry(float &ndX, float &ndY, float &ndZ, float bq[4],
                                     bool &ioHasCarry, float ioCarryNd[3], float ioCarryBq[4], float uPrev)
{
	const float bd2 = ndX * ndX + ndY * ndY + ndZ * ndZ;
	const bool boneMoved = (bd2 > 1e-12f || bq[3] < 0.9999999f);
	if (boneMoved) {
		if (ioHasCarry && fabsf(uPrev) > 1e-4f) {
			ndX += uPrev * ioCarryNd[0];
			ndY += uPrev * ioCarryNd[1];
			ndZ += uPrev * ioCarryNd[2];
			float qc[4] = {
				ioCarryBq[0] * uPrev,
				ioCarryBq[1] * uPrev,
				ioCarryBq[2] * uPrev,
				(1.0f - uPrev) + ioCarryBq[3] * uPrev
			};
			const float qn = sqrtf(qc[0] * qc[0] + qc[1] * qc[1] + qc[2] * qc[2] + qc[3] * qc[3]);
			if (qn > 1e-6f) { const float inv = 1.0f / qn; qc[0] *= inv; qc[1] *= inv; qc[2] *= inv; qc[3] *= inv; }
			else            { qc[0] = qc[1] = qc[2] = 0.0f; qc[3] = 1.0f; }
			float rawQ[4] = { bq[0], bq[1], bq[2], bq[3] };
			QuatMul(qc, rawQ, bq);
		}
		ioCarryNd[0] = ndX; ioCarryNd[1] = ndY; ioCarryNd[2] = ndZ;
		memcpy(ioCarryBq, bq, 16u);
		ioHasCarry = true;
	} else {
		ioHasCarry = false;
	}
}

void PedAttachLock::PatchHandoffUPrev(float uPrev)
{
	const bool spikeClear = (uPrev < 0.0f);
	const float effU = spikeClear ? 0.0f : ((uPrev > 0.98f) ? 0.98f : uPrev);
	for (uint32_t i = 0; i < g_activeCount; ++i) {
		RemotePedEntry &pe = g_peds[g_activeSlots[i]];
		for (uint32_t b = 0; b < pe.boneCount; ++b) {
			BoneCarry &pc = pe.prevCarry[b];
			if (!pe.rawValid[b] || spikeClear) { pc.hasPrev = 0u; continue; }
			float ndX = pe.rawNegDelta[b][0], ndY = pe.rawNegDelta[b][1], ndZ = pe.rawNegDelta[b][2];
			float bq[4]; memcpy(bq, pe.rawBackQuat[b], 16u);
			bool hasCarry = (pc.hasPrev != 0u);
			AdvanceBoneCarry(ndX, ndY, ndZ, bq, hasCarry, pc.negDelta, pc.backQuat, effU);
			pc.hasPrev = hasCarry ? 1u : 0u;
		}
	}
}

} // namespace mc::retained
