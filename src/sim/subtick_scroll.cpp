// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "subtick_scroll.h"
#include "subtick_engine.h"
#include "../core/debug_session.h"
#include "../core/gta_addrs.h"
#include "../core/patch.h"

#include <algorithm>
#include <string.h>
#include <windows.h>

namespace mc::sim {
namespace {

constexpr uintptr_t kPad0Addr            = 0x00B73458u;
constexpr uintptr_t kNewMouseStateAddr   = 0x00B73418u;
constexpr uintptr_t kPlayerInFocusAddr   = 0x00B7CD74u;
constexpr uintptr_t kPlayersArrayPedAddr = 0x00B7CD98u;

bool    g_deferL                = false;
bool    g_deferR                = false;
bool    g_deferWheelUp          = false;
bool    g_deferWheelDn          = false;
bool    g_restoreNewL           = false;
bool    g_restoreNewR           = false;
int16_t g_prevNewL              = 0;
int16_t g_prevNewR              = 0;
bool    g_cycleBlockedSubtick   = false;
int8_t  g_lastObservedSlot      = -1;
float   g_gpAccumTs             = 0.0f;
float   g_gpAccumTsNc           = 0.0f;

struct GtaPedPoolRaw {
	uint8_t     *objects;
	signed char *flags;
	int32_t      size;
	int32_t      firstFree;
};
struct GpSuppressedPed {
	int32_t  slot;
	uint8_t *ped;
	uint32_t clearEntMask;
	uint32_t clearPhysMask;
	uint32_t restoreEntMask;
	uint32_t restorePhysMask;
};
constexpr uint32_t kMaxGpSuppressedPeds = 32u;
constexpr int32_t  kMaxGpScanPedSlots   = 4096;
GpSuppressedPed    g_gpSupPeds[kMaxGpSuppressedPeds]{};
uint32_t           g_gpSupCount         = 0u;
bool               g_gpPoolProbed       = false;
uintptr_t          g_gpPedPoolAddr      = 0x00B74490u;
int32_t            g_gpPedStride        = 0x7C4;

void ProbeGpPedPoolOnce()
{
	if (g_gpPoolProbed) return;
	g_gpPoolProbed = true;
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
		g_gpPedPoolAddr = pPool;
		g_gpPedStride   = static_cast<int32_t>(pStr1);
	}
}

inline GtaPedPoolRaw *GetGpPedPool()
{
	ProbeGpPedPoolOnce();
	auto *pool = *reinterpret_cast<GtaPedPoolRaw *const *>(g_gpPedPoolAddr);
	if (!pool || reinterpret_cast<uintptr_t>(pool) < 0x10000u ||
	    !pool->objects || !pool->flags || pool->size <= 0 || pool->size > 65536)
		return nullptr;
	return pool;
}

void RestoreGpSuppressedPedsSeh()
{
	if (g_gpSupCount == 0u) return;
	__try {
		GtaPedPoolRaw *pool = GetGpPedPool();
		if (!pool) return;
		for (uint32_t i = 0; i < g_gpSupCount; ++i) {
			GpSuppressedPed &e = g_gpSupPeds[i];
			if ((e.restoreEntMask | e.restorePhysMask) == 0u) continue;
			if (e.slot >= 0 && e.slot < pool->size && pool->flags[e.slot] >= 0) {
				uint8_t *ped = pool->objects + static_cast<size_t>(e.slot) * static_cast<size_t>(g_gpPedStride);
				if (ped == e.ped) {
					if (e.restoreEntMask)  *reinterpret_cast<uint32_t *>(ped + 0x1Cu) |= e.restoreEntMask;
					if (e.restorePhysMask) *reinterpret_cast<uint32_t *>(ped + 0x40u) |= e.restorePhysMask;
				}
			}
			e.restoreEntMask  = 0u;
			e.restorePhysMask = 0u;
		}
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		g_gpSupCount = 0u;
	}
}

void ApplyGpSuppressedPedsSeh()
{
	if (g_gpSupCount == 0u) return;
	__try {
		GtaPedPoolRaw *pool = GetGpPedPool();
		if (!pool) return;
		for (uint32_t i = 0; i < g_gpSupCount; ++i) {
			GpSuppressedPed &e = g_gpSupPeds[i];
			if (e.slot < 0 || e.slot >= pool->size || pool->flags[e.slot] < 0) continue;
			uint8_t *ped = pool->objects + static_cast<size_t>(e.slot) * static_cast<size_t>(g_gpPedStride);
			if (ped != e.ped) continue;
			if (e.clearEntMask) {
				auto *pEnt = reinterpret_cast<uint32_t *>(ped + 0x1Cu);
				const uint32_t cur = *pEnt;
				e.restoreEntMask |= (cur & e.clearEntMask);
				*pEnt = cur & ~e.clearEntMask;
			}
			if (e.clearPhysMask) {
				auto *pPhys = reinterpret_cast<uint32_t *>(ped + 0x40u);
				const uint32_t cur = *pPhys;
				e.restorePhysMask |= (cur & e.clearPhysMask);
				*pPhys = cur & ~e.clearPhysMask;
			}
		}
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		g_gpSupCount = 0u;
	}
}

void SnapshotGpPedFlagsSeh(uint64_t (&preCol)[64], uint64_t (&preGrav)[64], int32_t &outCount)
{
	outCount = 0;
	__try {
		GtaPedPoolRaw *pool = GetGpPedPool();
		if (!pool) return;
		const int32_t n = (std::min)(pool->size, kMaxGpScanPedSlots);
		const size_t stride = static_cast<size_t>(g_gpPedStride);
		for (int32_t i = 0; i < n; ++i) {
			if (pool->flags[i] < 0) continue;
			const uint8_t *ped = pool->objects + static_cast<size_t>(i) * stride;
			const uint32_t w = static_cast<uint32_t>(i) >> 6u;
			const uint64_t b = 1ull << (static_cast<uint32_t>(i) & 63u);
			if ((*reinterpret_cast<const uint32_t *>(ped + 0x1Cu) & 0x01u) != 0u) preCol[w]  |= b;
			if ((*reinterpret_cast<const uint32_t *>(ped + 0x40u) & 0x02u) != 0u) preGrav[w] |= b;
		}
		outCount = n;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		outCount = 0;
	}
}

void CaptureGpSuppressedPedsSeh(const uint64_t (&preCol)[64], const uint64_t (&preGrav)[64], int32_t preCount)
{
	g_gpSupCount = 0u;
	if (preCount <= 0) return;
	__try {
		GtaPedPoolRaw *pool = GetGpPedPool();
		if (!pool) return;
		const int32_t n = (std::min)(pool->size, preCount);
		const size_t stride = static_cast<size_t>(g_gpPedStride);
		for (int32_t i = 0; i < n; ++i) {
			if (pool->flags[i] < 0) continue;
			const uint32_t w = static_cast<uint32_t>(i) >> 6u;
			const uint64_t b = 1ull << (static_cast<uint32_t>(i) & 63u);
			const bool hadCol  = (preCol[w]  & b) != 0u;
			const bool hadGrav = (preGrav[w] & b) != 0u;
			if (!hadCol && !hadGrav) continue;
			uint8_t *ped = pool->objects + static_cast<size_t>(i) * stride;
			const uint32_t postEnt  = *reinterpret_cast<const uint32_t *>(ped + 0x1Cu);
			const uint32_t postPhys = *reinterpret_cast<const uint32_t *>(ped + 0x40u);
			const bool clearedCol  = hadCol  && ((postEnt  & 0x01u) == 0u);
			const bool clearedGrav = hadGrav && ((postPhys & 0x02u) == 0u);
			if (!clearedCol && !clearedGrav) continue;
			if (g_gpSupCount >= kMaxGpSuppressedPeds) break;
			GpSuppressedPed &e = g_gpSupPeds[g_gpSupCount++];
			e.slot            = i;
			e.ped             = ped;
			e.clearEntMask    = ((postEnt  & 0x01u) == 0u) ? 0x01u : 0u;
			e.clearPhysMask   = ((postPhys & 0x02u) == 0u) ? 0x02u : 0u;
			e.restoreEntMask  = 0u;
			e.restorePhysMask = 0u;
		}
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		g_gpSupCount = 0u;
	}
}

inline const uint8_t *GetLocalPed()
{
	const uint8_t idx = *reinterpret_cast<const uint8_t *>(kPlayerInFocusAddr);
	return (idx < 2u) ? *reinterpret_cast<const uint8_t *const *>(kPlayersArrayPedAddr + static_cast<size_t>(idx) * 0x190u) : nullptr;
}

inline bool IsPedInVehicle(const uint8_t *ped)
{
	if (!ped) return false;
	return ((*reinterpret_cast<const uint32_t *>(ped + 0x46C) & 0x100u) != 0u) &&
	       (*reinterpret_cast<void *const *>(ped + 0x58C) != nullptr);
}

inline int8_t ReadActiveSlot(const uint8_t *ped)
{
	return ped ? *reinterpret_cast<const int8_t *>(ped + 0x718) : static_cast<int8_t>(-1);
}

} // namespace

void SubtickScrollReset()
{
	g_deferL = g_deferR = g_deferWheelUp = g_deferWheelDn = false;
	g_cycleBlockedSubtick = false;
}

void SubtickScrollBeginSubtick(bool allowDefer, bool &outChangedDisable)
{
	outChangedDisable     = false;
	g_cycleBlockedSubtick = false;
	if (!allowDefer) return;
	__try {
		const uint8_t *ped = GetLocalPed();
		if (!ped || IsPedInVehicle(ped)) return;
		auto *pad0 = reinterpret_cast<uint8_t *>(kPad0Addr);
		if (pad0[0x11Du] == 0u) {
			pad0[0x11Du]          = 1u;
			outChangedDisable     = true;
			g_cycleBlockedSubtick = true;
		}
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		outChangedDisable     = false;
		g_cycleBlockedSubtick = false;
	}
}

void SubtickScrollEndSubtick(bool changedDisable)
{
	g_cycleBlockedSubtick = false;
	if (!changedDisable) return;
	__try {
		auto *pad0 = reinterpret_cast<uint8_t *>(kPad0Addr);
		if (pad0[0x11Du] != 0u) pad0[0x11Du] = 0u;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
	}
}

void SubtickScrollBeforeUpdatePads()
{
	if (!g_restoreNewL && !g_restoreNewR) return;
	__try {
		auto *pad0 = reinterpret_cast<uint8_t *>(kPad0Addr);
		if (g_restoreNewL) {
			*reinterpret_cast<int16_t *>(pad0 + 0x0Eu) = g_prevNewL;
			g_restoreNewL = false;
		}
		if (g_restoreNewR) {
			*reinterpret_cast<int16_t *>(pad0 + 0x0Au) = g_prevNewR;
			g_restoreNewR = false;
		}
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		g_restoreNewL = g_restoreNewR = false;
	}
}

void SubtickScrollAfterUpdatePads(bool inSimOnlyTick, uint32_t renderSubmitHz)
{
	__try {
		auto *pad0 = reinterpret_cast<uint8_t *>(kPad0Addr);
		auto *ms   = reinterpret_cast<uint8_t *>(kNewMouseStateAddr);
		const uint16_t ctrlDis = *reinterpret_cast<const uint16_t *>(pad0 + 0x10Eu);
		const uint8_t  cycDis  = pad0[0x11Du];
		int16_t &nR = *reinterpret_cast<int16_t *>(pad0 + 0x0Au);
		int16_t &oR = *reinterpret_cast<int16_t *>(pad0 + 0x3Au);
		int16_t &nL = *reinterpret_cast<int16_t *>(pad0 + 0x0Eu);
		int16_t &oL = *reinterpret_cast<int16_t *>(pad0 + 0x3Eu);
		uint8_t &wUp = ms[0x03u];
		uint8_t &wDn = ms[0x04u];

		if (inSimOnlyTick) {
			if (!g_cycleBlockedSubtick || renderSubmitHz < 60u || ctrlDis != 0u) return;
			const bool trigL  = (nL != 0 && oL == 0);
			const bool trigR  = (nR != 0 && oR == 0);
			const bool trigWU = (wUp != 0u);
			const bool trigWD = (wDn != 0u);
			if (trigL)  g_deferL       = true;
			if (trigR)  g_deferR       = true;
			if (trigWU) g_deferWheelUp = true;
			if (trigWD) g_deferWheelDn = true;
			if ((trigL || trigR || trigWU || trigWD) && mc::IsDebugSessionActive()) {
				const int8_t slot = ReadActiveSlot(GetLocalPed());
				mc::DebugSessionRecordWeaponScroll(0u, slot, slot, true, false, trigWU, trigWD, trigL, trigR);
			}
			return;
		}

		if (!g_deferL && !g_deferR && !g_deferWheelUp && !g_deferWheelDn) return;
		const bool injL  = g_deferL;
		const bool injR  = g_deferR;
		const bool injWU = g_deferWheelUp;
		const bool injWD = g_deferWheelDn;
		g_deferL = g_deferR = g_deferWheelUp = g_deferWheelDn = false;

		const bool padDis = (ctrlDis != 0u) || (cycDis != 0u);
		if (!padDis) {
			if (injL) { g_prevNewL = nL; g_restoreNewL = true; nL = 255; oL = 0; }
			if (injR) { g_prevNewR = nR; g_restoreNewR = true; nR = 255; oR = 0; }
			if (injWU) wUp = 1u;
			if (injWD) wDn = 1u;
		}
		if (mc::IsDebugSessionActive()) {
			const int8_t slot = ReadActiveSlot(GetLocalPed());
			mc::DebugSessionRecordWeaponScroll(1u, slot, slot, false, padDis, injWU, injWD, injL, injR);
		}
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		SubtickScrollReset();
	}
}

bool SubtickScrollHasPending()
{
	return g_deferL || g_deferR || g_deferWheelUp || g_deferWheelDn;
}

void SubtickScrollObserveSlot(bool inSimOnlyTick)
{
	if (!mc::IsDebugSessionActive()) {
		g_lastObservedSlot = -1;
		return;
	}
	__try {
		const uint8_t *ped = GetLocalPed();
		const int8_t slot = ReadActiveSlot(ped);
		if (slot >= 0 && g_lastObservedSlot >= 0 && slot != g_lastObservedSlot) {
			const auto *pad0 = reinterpret_cast<const uint8_t *>(kPad0Addr);
			const auto *ms   = reinterpret_cast<const uint8_t *>(kNewMouseStateAddr);
			const bool padDis = (*reinterpret_cast<const uint16_t *>(pad0 + 0x10Eu) != 0u) || (pad0[0x11Du] != 0u);
			const bool cL = (*reinterpret_cast<const int16_t *>(pad0 + 0x0Eu) != 0);
			const bool cR = (*reinterpret_cast<const int16_t *>(pad0 + 0x0Au) != 0);
			mc::DebugSessionRecordWeaponScroll(2u, g_lastObservedSlot, slot, inSimOnlyTick, padDis, ms[0x03u] != 0u, ms[0x04u] != 0u, cL, cR);
		}
		g_lastObservedSlot = slot;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
	}
}

void SubtickGpEventReset()
{
	RestoreGpSuppressedPedsSeh();
	g_gpSupCount  = 0u;
	g_gpAccumTs   = 0.0f;
	g_gpAccumTsNc = 0.0f;
}

void SubtickGpEventInvoke(void(__cdecl *origFn)(), bool inSimOnlyTick)
{
	auto *pTs = reinterpret_cast<float *>(mc::gta::kTimerTimeStep);
	auto *pNc = reinterpret_cast<float *>(mc::gta::kTimerTimeStepNonClipped);
	if (inSimOnlyTick) {
		const float ts = *pTs;
		const float nc = *pNc;
		if (ts > 0.0f && ts < 3.0f) g_gpAccumTs   = (std::min)(3.0f, g_gpAccumTs + ts);
		if (nc > 0.0f && nc < 5.0f) g_gpAccumTsNc = (std::min)(5.0f, g_gpAccumTsNc + nc);
		ApplyGpSuppressedPedsSeh();
		return;
	}
	RestoreGpSuppressedPedsSeh();
	const float accTs = g_gpAccumTs;
	const float accNc = g_gpAccumTsNc;
	g_gpAccumTs   = 0.0f;
	g_gpAccumTsNc = 0.0f;
	if (!origFn) return;
	const bool trackSup = IsSubtickEngineActive();
	uint64_t preCol[64]{}, preGrav[64]{};
	int32_t preCount = 0;
	if (trackSup) SnapshotGpPedFlagsSeh(preCol, preGrav, preCount);
	else g_gpSupCount = 0u;
	if (!(accTs > 0.0f) && !(accNc > 0.0f)) {
		origFn();
	} else {
		const float oTs = *pTs;
		const float oNc = *pNc;
		const float nTs = (accTs > 0.0f) ? (std::min)(3.0f, oTs + accTs) : oTs;
		const float nNc = (accNc > 0.0f) ? (std::min)(5.0f, oNc + accNc) : oNc;
		if (accTs > 0.0f) *pTs = nTs;
		if (accNc > 0.0f) *pNc = nNc;
		__try {
			origFn();
		} __finally {
			if (accTs > 0.0f && *pTs == nTs) *pTs = oTs;
			if (accNc > 0.0f && *pNc == nNc) *pNc = oNc;
		}
	}
	if (trackSup && preCount > 0) CaptureGpSuppressedPedsSeh(preCol, preGrav, preCount);
}

} // namespace mc::sim
