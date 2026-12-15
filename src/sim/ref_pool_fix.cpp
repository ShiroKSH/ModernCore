// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "ref_pool_fix.h"
#include "../core/config.h"
#include "../core/log.h"
#include "../core/patch.h"
#include "../core/sentinel.h"

#include <stdint.h>
#include <string.h>
#include <windows.h>

namespace mc::sim {
namespace {

constexpr uintptr_t kRefEmptyList    = 0x00BA1768u; // CReferences::pEmptyList
constexpr uintptr_t kRefHeadLoad     = 0x00571BB3u; // mov eax, [pEmptyList] inside CEntity::RegisterReference
constexpr uintptr_t kPruneReferences = 0x00571A90u; // CEntity::PruneReferences
constexpr uintptr_t kPedPool         = 0x00B74490u; // CPools::ms_pPedPool
constexpr uintptr_t kVehiclePool     = 0x00B74494u; // CPools::ms_pVehiclePool
constexpr uintptr_t kObjectPool      = 0x00B7449Cu; // CPools::ms_pObjectPool
constexpr int       kPedStride       = 0x7C4;
constexpr int       kVehicleStride   = 0xA18;
constexpr int       kObjectStride    = 0x19C;
constexpr int       kRefBlockSize    = 4096;
constexpr int       kRefMaxBlocks    = 64;

struct GtaPool {
	uint8_t     *objects;
	signed char *flags;
	int          size;
};

uintptr_t g_pedPoolAddr = kPedPool;
uintptr_t g_vehPoolAddr = kVehiclePool;
uintptr_t g_objPoolAddr = kObjectPool;
int       g_pedStride   = kPedStride;
int       g_vehStride   = kVehicleStride;
int       g_objStride   = kObjectStride;
int       g_refBlocks   = 0;
DWORD     g_refPrunedAt = 0;
int       g_pruneCursor = 0;
bool      g_installed   = false;

void PrunePoolRange(uintptr_t poolPtr, int stride, int from, int to)
{
	using PruneFn = void(__thiscall *)(void *);
	GtaPool *p = *reinterpret_cast<GtaPool *const *>(poolPtr);
	if (!p || !p->objects || !p->flags) return;
	if (to > p->size) to = p->size;
	auto fn = reinterpret_cast<PruneFn>(kPruneReferences);
	for (int i = from; i < to; ++i) {
		if (p->flags[i] >= 0)
			fn(p->objects + static_cast<size_t>(i) * static_cast<size_t>(stride));
	}
}

// Incrementally prunes 1/64 of all entity pools every ~16 ms (full sweep ~1x/sec)
// instead of walking every ped, vehicle and object on every single RegisterReference overflow.
void PruneSlice()
{
	const struct { uintptr_t pool; int stride; } kPools[3] = {
		{ g_pedPoolAddr, g_pedStride },
		{ g_vehPoolAddr, g_vehStride },
		{ g_objPoolAddr, g_objStride },
	};
	int total = 0;
	for (const auto &q : kPools) {
		if (GtaPool *p = *reinterpret_cast<GtaPool *const *>(q.pool))
			total += p->size;
	}
	if (total <= 0) return;

	const int n = (total + 63) / 64;
	if (g_pruneCursor >= total) g_pruneCursor = 0;
	int base = 0;
	for (const auto &q : kPools) {
		GtaPool *p = *reinterpret_cast<GtaPool *const *>(q.pool);
		const int size = p ? p->size : 0;
		if (g_pruneCursor < base + size && g_pruneCursor + n > base) {
			const int from = (g_pruneCursor > base) ? (g_pruneCursor - base) : 0;
			PrunePoolRange(q.pool, q.stride, from, g_pruneCursor + n - base);
		}
		base += size;
	}
	g_pruneCursor += n;
}

DWORD __cdecl hkRefPoolHead()
{
	DWORD &head = *reinterpret_cast<DWORD *>(kRefEmptyList);
	const DWORD now = GetTickCount();
	if (now - g_refPrunedAt >= 16u) {
		g_refPrunedAt = now;
		PruneSlice();
	}
	if (!head && g_refBlocks < kRefMaxBlocks) {
		auto *block = static_cast<DWORD *>(
			VirtualAlloc(nullptr, static_cast<size_t>(kRefBlockSize) * 8u,
			             MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
		if (block) {
			for (int i = 0; i + 1 < kRefBlockSize; ++i)
				block[2 * i] = static_cast<DWORD>(reinterpret_cast<uintptr_t>(&block[2 * i + 2]));
			head = static_cast<DWORD>(reinterpret_cast<uintptr_t>(block));
			++g_refBlocks;
		}
	}
	return head;
}

bool CaptureLivePoolLayout(uintptr_t &outPedPool, int &outPedStride,
                           uintptr_t &outVehPool, int &outVehStride,
                           uintptr_t &outObjPool, int &outObjStride)
{
	auto readU32 = [](uintptr_t addr, uint32_t &out) -> bool {
		if (!IsReadableRange(reinterpret_cast<const void *>(addr), 4)) return false;
		memcpy(&out, reinterpret_cast<const void *>(addr), 4);
		return true;
	};
	auto matchB = [](uintptr_t addr, const uint8_t *pat, size_t n) -> bool {
		return IsReadableRange(reinterpret_cast<const void *>(addr), n) &&
		       memcmp(reinterpret_cast<const void *>(addr), pat, n) == 0;
	};
	static constexpr uint8_t kMovEdi[2]  = { 0x8B, 0x3D };
	static constexpr uint8_t kMovEbx[2]  = { 0x8B, 0x1D };
	static constexpr uint8_t kSizeEdi[3] = { 0x8B, 0x77, 0x08 };
	static constexpr uint8_t kImulEbx[2] = { 0x69, 0xDB };
	static constexpr uint8_t kFlagsEdi[3]= { 0x8B, 0x57, 0x04 };
	static constexpr uint8_t kSubEbx[2]  = { 0x81, 0xEB };
	static constexpr uint8_t kObjsEdi[2] = { 0x8B, 0x0F };
	static constexpr uint8_t kImulEdi[2] = { 0x69, 0xFF };
	static constexpr uint8_t kSubEdi[2]  = { 0x81, 0xEF };

	uint32_t pPool = 0, pStr1 = 0, pStr2 = 0;
	uint32_t vPool = 0, vStr1 = 0, vStr2 = 0;
	uint32_t oPool = 0, oStr1 = 0, oStr2 = 0;
	if (!matchB(0x00571BC3u, kMovEdi, 2) || !matchB(0x00571BC9u, kSizeEdi, 3) ||
	    !matchB(0x00571BD2u, kImulEbx, 2) || !matchB(0x00571BD8u, kFlagsEdi, 3) ||
	    !matchB(0x00571BE0u, kSubEbx, 2) || !matchB(0x00571BEAu, kObjsEdi, 2) ||
	    !readU32(0x00571BC5u, pPool) || !readU32(0x00571BD4u, pStr1) || !readU32(0x00571BE2u, pStr2) ||
	    pStr1 != pStr2 || pStr1 < 0x200u || pStr1 > 0x4000u ||
	    !IsReadableRange(reinterpret_cast<const void *>(pPool), 4))
		return false;

	if (!matchB(0x00571C0Eu, kMovEbx, 2) || !matchB(0x00571C1Du, kImulEdi, 2) || !matchB(0x00571C2Bu, kSubEdi, 2) ||
	    !readU32(0x00571C10u, vPool) || !readU32(0x00571C1Fu, vStr1) || !readU32(0x00571C2Du, vStr2) ||
	    vStr1 != vStr2 || vStr1 < 0x200u || vStr1 > 0x4000u ||
	    !IsReadableRange(reinterpret_cast<const void *>(vPool), 4))
		return false;

	if (!matchB(0x00571C51u, kMovEbx, 2) || !matchB(0x00571C60u, kImulEdi, 2) || !matchB(0x00571C6Eu, kSubEdi, 2) ||
	    !readU32(0x00571C53u, oPool) || !readU32(0x00571C62u, oStr1) || !readU32(0x00571C70u, oStr2) ||
	    oStr1 != oStr2 || oStr1 < 0x100u || oStr1 > 0x4000u ||
	    !IsReadableRange(reinterpret_cast<const void *>(oPool), 4))
		return false;

	outPedPool = pPool; outPedStride = static_cast<int>(pStr1);
	outVehPool = vPool; outVehStride = static_cast<int>(vStr1);
	outObjPool = oPool; outObjStride = static_cast<int>(oStr1);
	return true;
}

} // namespace

bool InstallRefPoolFix()
{
	if (g_installed || !g_cfg.refPoolFix || !IsGta10US())
		return false;

	// Validate live CEntity::RegisterReference pool pointers & strides directly in memory so we work
	// cleanly even with fastman92limitAdjuster (e.g. Amazing Online raises Vehicles/Objects but keeps 3000 Refs),
	// and skip cleanly if FLA or another mod actually relocated CReferences or altered pool struct layouts.
	if (!CaptureLivePoolLayout(g_pedPoolAddr, g_pedStride, g_vehPoolAddr, g_vehStride, g_objPoolAddr, g_objStride)) {
		LogInfo("RefPoolFix: CEntity::RegisterReference pool layout modified by mod/FLA - skipped");
		return false;
	}

	// Verify exact original 5 bytes: A1 68 17 BA 00 (mov eax, [0x00BA1768]).
	// If standalone RefPoolFix.asi / ModernFpsBoost.asi / FLA already patched this site, skip cleanly.
	static constexpr uint8_t kExpect[5] = { 0xA1, 0x68, 0x17, 0xBA, 0x00 };
	uint8_t call[5] = { 0xE8 };
	const int32_t rel = static_cast<int32_t>(
		reinterpret_cast<intptr_t>(&hkRefPoolHead) - static_cast<intptr_t>(kRefHeadLoad + 5u));
	memcpy(call + 1, &rel, 4);

	if (!PatchBytes(kRefHeadLoad, kExpect, call, 5)) {
		LogInfo("RefPoolFix: 0x571BB3 already patched by another mod - skipped");
		return false;
	}

	g_installed = true;
	LogInfo("RefPoolFix: installed (block=%d, maxBlocks=%d, fla=%d, strides=0x%X/0x%X/0x%X)",
	        kRefBlockSize, kRefMaxBlocks, SentinelEnv().hasFLA ? 1 : 0,
	        g_pedStride, g_vehStride, g_objStride);
	return true;
}

} // namespace mc::sim
