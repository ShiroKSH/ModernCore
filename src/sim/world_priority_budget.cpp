// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "sim/world_priority_budget.h"
#include "sim/subtick_engine.h"

#include "core/log.h"
#include "core/patch.h"

#include <windows.h>

namespace mc::sim {
namespace {

// Verified GTA:SA 1.0 US addresses (checked directly against gta_sa.exe)
constexpr uintptr_t kGameProcessWorldCall  = 0x0053C095u; // E8 06 C4 02 00 -> CWorld::Process (0x005684A0)
constexpr uintptr_t kWorldProcessFn        = 0x005684A0u;
constexpr uintptr_t kAutoSkipPhysicsCall   = 0x006B2108u; // E8 A3 12 E9 FF -> CPhysical::SkipPhysics (0x005433B0)
constexpr uintptr_t kPhysicalSkipPhysicsFn = 0x005433B0u;
constexpr uintptr_t kAutoProcessControlFn  = 0x006B1880u; // 81 EC D8 00 00 00 (6 bytes)
constexpr uintptr_t kPhysProcessColFn      = 0x0054DFB0u; // 6A FF 64 A1 00 00 00 00 (8 bytes)
constexpr uintptr_t kPhysProcessShiftFn    = 0x0054DB10u; // 55 8B EC 83 E4 F8 (6 bytes)
constexpr uintptr_t kLocalPedPtrAddr       = 0x00B6F5F0u; // CWorld::Players[0].m_pPed (FindPlayerPed)
constexpr uintptr_t kLocalVehPtrAddr       = 0x00BA18FCu; // FindPlayerVehicle cache (or ped+0x58C)
constexpr uintptr_t kEntityUpdateRwMatFn   = 0x00446F90u; // CEntity::UpdateRwMatrix
constexpr uintptr_t kEntityUpdateRwFrameFn = 0x00532B00u; // CEntity::UpdateRwFrame (marks root dirty for RwFrameGetLTM)

// Verified GTA:SA 1.0 US struct offsets (sa_modern + gta_sa.exe)
constexpr size_t   kOffEntityMatrix       = 0x14u;
constexpr size_t   kOffMatrixPos          = 0x30u;
constexpr size_t   kOffEntityFlags        = 0x1Cu;
constexpr uint32_t kFlagIsInSafePos       = 0x00000020u; // bit 5
constexpr uint32_t kFlagWasPostponed      = 0x00000040u; // bit 6
constexpr size_t   kOffEntityInfo         = 0x36u;
constexpr uint8_t  kEntityTypeMask        = 0x07u;
constexpr uint8_t  kEntityTypeVehicle     = 2u;
constexpr uint8_t  kEntityTypePed         = 3u;
constexpr uint8_t  kStatusAbandoned       = 4u;
constexpr uint8_t  kStatusWrecked         = 5u;

constexpr size_t   kOffPhysFlags          = 0x40u;
constexpr uint32_t kPhysFlagInWater       = 0x00000100u;
constexpr size_t   kOffPhysMoveSpeed      = 0x44u;
constexpr size_t   kOffPhysTurnSpeed      = 0x50u;
constexpr size_t   kOffPhysStaticFrames   = 0xB8u;
constexpr size_t   kOffPhysDamageImpulse  = 0xD8u;
constexpr size_t   kOffPhysAttachTo       = 0xFCu;

constexpr size_t   kOffVehDriver          = 0x460u;
constexpr size_t   kOffVehNumPassengers   = 0x484u;
constexpr size_t   kOffVehHealth          = 0x4C0u;
constexpr size_t   kOffVehTowing          = 0x4C4u;
constexpr size_t   kOffVehBeingTowed      = 0x4C8u;
constexpr size_t   kOffPedVehPtr          = 0x58Cu;

// Time budgets per CWorld::Process tick (keeps total CWorld::Process <= ~4 ms even on 2,000 falling cars)
constexpr int64_t  kCtrlBudgetUs          = 2400LL; // 2.4 ms for distant abandoned vehicle ProcessControl
constexpr int64_t  kColBudgetUs           = 3400LL; // 3.4 ms for distant non-priority ProcessCollision
constexpr int64_t  kShiftBudgetUs         = 3800LL; // 3.8 ms for distant non-priority ProcessShift
constexpr float    kLocalPriorityDistSq   = 10.0f * 10.0f; // 10 m touch radius for abandoned cars: ALWAYS 100%
constexpr float    kDriverPriorityDistSq  = 55.0f * 55.0f; // 55 m for occupied vehicles: ALWAYS 100%

using VoidFn        = void(__cdecl *)();
using ThisCallVoid  = void(__thiscall *)(void *);

bool         g_installed         = false;
int64_t      g_qpcFreq           = 0;
int64_t      g_ctrlBudgetQpc     = 0;
int64_t      g_colBudgetQpc      = 0;
int64_t      g_shiftBudgetQpc    = 0;
int64_t      g_curCtrlBudgetQpc  = 0;
int64_t      g_curColBudgetQpc   = 0;
int64_t      g_curShiftBudgetQpc = 0;

VoidFn       g_origWorldProcess  = nullptr;
ThisCallVoid g_origSkipPhysics   = nullptr;
ThisCallVoid g_origAutoProcCtrl  = nullptr;
ThisCallVoid g_origPhysProcCol   = nullptr;
ThisCallVoid g_origPhysProcShift = nullptr;

// Per-tick state (SimThread-only)
bool         g_inWorldProcess    = false;
int64_t      g_worldStartQpc     = 0;
uint32_t     g_worldTickId       = 0;
const void  *g_localPed          = nullptr;
const void  *g_localVeh          = nullptr;
float        g_localX            = 0.0f;
float        g_localY            = 0.0f;
float        g_localZ            = 0.0f;
bool         g_hasLocalPos       = false;
bool         g_ctrlOverBudget    = false;
bool         g_colOverBudget     = false;
bool         g_shiftOverBudget   = false;
uint32_t     g_qpcPollCounter    = 0;
volatile LONG g_clampedGraceTicks = 0;

inline int64_t QpcNow()
{
	LARGE_INTEGER li{};
	QueryPerformanceCounter(&li);
	return li.QuadPart;
}

inline uintptr_t ReadRel32Target(uintptr_t callAddr)
{
	const uint8_t *p = reinterpret_cast<const uint8_t *>(callAddr);
	if (p[0] != 0xE8u) return 0;
	int32_t rel = 0;
	memcpy(&rel, p + 1, 4);
	return static_cast<uintptr_t>(static_cast<intptr_t>(callAddr + 5u) + static_cast<intptr_t>(rel));
}

inline bool PatchRel32Call(uintptr_t callAddr, void *hookFn, uintptr_t &outOrigTarget)
{
	const uintptr_t curTarget = ReadRel32Target(callAddr);
	if (!curTarget) return false;
	outOrigTarget = curTarget;
	uint8_t expect[5]{};
	memcpy(expect, reinterpret_cast<const void *>(callAddr), 5);
	uint8_t patch[5]{};
	patch[0] = 0xE8u;
	const int32_t rel = static_cast<int32_t>(
		reinterpret_cast<intptr_t>(hookFn) - static_cast<intptr_t>(callAddr + 5u));
	memcpy(patch + 1, &rel, 4);
	return mc::PatchBytes(callAddr, expect, patch, 5);
}

inline bool GetEntityPos(const void *ent, float &x, float &y, float &z)
{
	if (!ent) return false;
	const auto *base = reinterpret_cast<const uint8_t *>(ent);
	const auto *mat  = *reinterpret_cast<const uint8_t *const *>(base + kOffEntityMatrix);
	if (!mat) return false;
	const auto *pos = reinterpret_cast<const float *>(mat + kOffMatrixPos);
	x = pos[0];
	y = pos[1];
	z = pos[2];
	return true;
}

inline float DistSqToLocal(const void *ent)
{
	if (!g_hasLocalPos) return 0.0f;
	float x = 0.0f, y = 0.0f, z = 0.0f;
	if (!GetEntityPos(ent, x, y, z)) return 0.0f;
	const float dx = x - g_localX;
	const float dy = y - g_localY;
	const float dz = z - g_localZ;
	return dx * dx + dy * dy + dz * dz;
}

inline uint32_t PtrHash(const void *p)
{
	uint32_t v = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p));
	v ^= v >> 16;
	v *= 0x7FEB352Du;
	v ^= v >> 15;
	return v;
}

inline bool IsSafeToSleepVehicle(const uint8_t *veh)
{
	if (veh == g_localVeh) return false;
	const uint8_t info   = veh[kOffEntityInfo];
	const uint8_t type   = info & kEntityTypeMask;
	const uint8_t status = static_cast<uint8_t>(info >> 3);
	if (type != kEntityTypeVehicle) return false;
	if (status != kStatusAbandoned && status != kStatusWrecked) return false;
	if (*reinterpret_cast<const void *const *>(veh + kOffVehDriver) != nullptr) return false;
	if (veh[kOffVehNumPassengers] != 0u) return false;
	if (*reinterpret_cast<const void *const *>(veh + kOffVehTowing) != nullptr) return false;
	if (*reinterpret_cast<const void *const *>(veh + kOffVehBeingTowed) != nullptr) return false;
	if (*reinterpret_cast<const void *const *>(veh + kOffPhysAttachTo) != nullptr) return false;
	if (status != kStatusWrecked && *reinterpret_cast<const float *>(veh + kOffVehHealth) < 250.0f) return false;
	if ((*reinterpret_cast<const uint32_t *>(veh + kOffPhysFlags) & kPhysFlagInWater) != 0u) return false;
	if (*reinterpret_cast<const float *>(veh + kOffPhysDamageImpulse) > 0.0f) return false;
	return true;
}

inline bool IsNearZeroMotion(const uint8_t *phys)
{
	const auto *v = reinterpret_cast<const float *>(phys + kOffPhysMoveSpeed);
	const auto *w = reinterpret_cast<const float *>(phys + kOffPhysTurnSpeed);
	const float vSq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
	const float wSq = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
	return (vSq < 0.00025f) && (wSq < 0.00008f);
}

// Priority 0: entities that MUST ALWAYS run at 100% full fidelity every tick (never skipped or budgeted).
inline bool IsPriority0Entity(const void *ent)
{
	if (!ent || ent == g_localPed || ent == g_localVeh) return true;
	const auto *e = reinterpret_cast<const uint8_t *>(ent);
	const uint8_t type = e[kOffEntityInfo] & kEntityTypeMask;
	if (type == kEntityTypePed) {
		// Nearby peds (players/NPCs in combat range) always get full physics.
		return DistSqToLocal(ent) <= (45.0f * 45.0f);
	}
	if (type == kEntityTypeVehicle) {
		const uint8_t status = static_cast<uint8_t>(e[kOffEntityInfo] >> 3);
		// Occupied vehicles within 55m, burning (non-wrecked) vehicles, or abandoned cars within 10m touch radius.
		if (*reinterpret_cast<const void *const *>(e + kOffVehDriver) != nullptr)
			return DistSqToLocal(ent) <= kDriverPriorityDistSq;
		if (e[kOffVehNumPassengers] != 0u)
			return DistSqToLocal(ent) <= kDriverPriorityDistSq;
		if (status != kStatusWrecked && *reinterpret_cast<const float *>(e + kOffVehHealth) < 250.0f)
			return true;
		return DistSqToLocal(ent) <= kLocalPriorityDistSq;
	}
	return DistSqToLocal(ent) <= kLocalPriorityDistSq;
}

void __cdecl HkWorldProcess()
{
	g_inWorldProcess  = true;
	g_worldStartQpc   = QpcNow();
	++g_worldTickId;
	g_ctrlOverBudget  = false;
	g_colOverBudget   = false;
	g_shiftOverBudget = false;
	g_qpcPollCounter  = 0;

	const bool inSub = IsInSimOnlyTick();
	const uint32_t subHz = inSub ? GetSubtickTargetHz() : 0u;
	if (subHz > 100u) {
		const int64_t floorQpc = (g_qpcFreq * 400LL) / 1000000LL;
		const int64_t div = static_cast<int64_t>(subHz);
		g_curCtrlBudgetQpc  = (g_ctrlBudgetQpc * 100LL) / div;  if (g_curCtrlBudgetQpc  < floorQpc) g_curCtrlBudgetQpc  = floorQpc;
		g_curColBudgetQpc   = (g_colBudgetQpc * 100LL) / div;   if (g_curColBudgetQpc   < floorQpc) g_curColBudgetQpc   = floorQpc;
		g_curShiftBudgetQpc = (g_shiftBudgetQpc * 100LL) / div; if (g_curShiftBudgetQpc < floorQpc) g_curShiftBudgetQpc = floorQpc;
	} else {
		g_curCtrlBudgetQpc  = g_ctrlBudgetQpc;
		g_curColBudgetQpc   = g_colBudgetQpc;
		g_curShiftBudgetQpc = g_shiftBudgetQpc;
	}

	g_localPed = *reinterpret_cast<void *const *>(kLocalPedPtrAddr);
	g_localVeh = nullptr;
	if (g_localPed) {
		const auto *lp = reinterpret_cast<const uint8_t *>(g_localPed);
		g_localVeh = *reinterpret_cast<void *const *>(lp + kOffPedVehPtr);
		if (!g_localVeh) {
			auto *c = *reinterpret_cast<uint8_t *const *>(lp + 0x584u);
			if (c && reinterpret_cast<uintptr_t>(c) >= 0x10000u && (c[0x36u] & 7u) == 2u) g_localVeh = c;
		}
	}
	if (!g_localVeh)
		g_localVeh = *reinterpret_cast<void *const *>(kLocalVehPtrAddr);

	g_hasLocalPos = GetEntityPos(g_localVeh ? g_localVeh : g_localPed, g_localX, g_localY, g_localZ);

	__try {
		if (g_origWorldProcess) g_origWorldProcess();
	} __finally {
		g_inWorldProcess = false;
		if (!inSub) {
			const int64_t worldDur = QpcNow() - g_worldStartQpc;
			if ((g_ctrlOverBudget || g_colOverBudget || g_shiftOverBudget) && worldDur >= (g_qpcFreq * 5500LL) / 1000000LL) {
				InterlockedExchange(&g_clampedGraceTicks, 30);
			} else {
				const LONG cur = InterlockedCompareExchange(&g_clampedGraceTicks, 0, 0);
				if (cur > 0) InterlockedDecrement(&g_clampedGraceTicks);
			}
		}
	}
}

// Preserve vanilla CWorld::Process Pass-1 contract: CAutomobile::OpenDoor / PreRender mutate child
// door/wheel modelling matrices without calling RwFrameUpdateObjects(), relying on Pass-1 UpdateRwMatrix
// + UpdateRwFrame to leave root->privateFlags dirty so RwFrameGetLTM syncs child door/wheel LTMs.
inline void SyncSleepingVehicleRw(void *veh)
{
	if (!veh) return;
	if (*reinterpret_cast<void *const *>(reinterpret_cast<const uint8_t *>(veh) + 0x18u) == nullptr) return;
	reinterpret_cast<ThisCallVoid>(kEntityUpdateRwMatFn)(veh);
	reinterpret_cast<ThisCallVoid>(kEntityUpdateRwFrameFn)(veh);
}

// Hook on CALL CPhysical::SkipPhysics inside CAutomobile::ProcessControl (0x006B2108).
// Vanilla SkipPhysics sets bIsInSafePosition=false, forcing 7x O(N^2) collision passes on sleeping cars!
// For verified safe abandoned/wrecked cars with zero velocity, mark bIsInSafePosition=true so CWorld::Process
// skips all 7 collision/shift passes, while preserving UpdateRwMatrix+UpdateRwFrame so door animations still sync.
void __fastcall HkAutoSkipPhysics(void *veh, void *)
{
	if (g_origSkipPhysics) g_origSkipPhysics(veh);
	if (!veh) return;
	auto *v = reinterpret_cast<uint8_t *>(veh);
	if (IsSafeToSleepVehicle(v) && IsNearZeroMotion(v)) {
		SyncSleepingVehicleRw(veh);
		*reinterpret_cast<uint32_t *>(v + kOffEntityFlags) |= kFlagIsInSafePos;
	}
}

void __fastcall HkAutoProcessControl(void *veh, void *)
{
	if (!g_inWorldProcess || !veh || veh == g_localVeh) {
		if (g_origAutoProcCtrl) g_origAutoProcCtrl(veh);
		return;
	}

	auto *v = reinterpret_cast<uint8_t *>(veh);
	if (IsSafeToSleepVehicle(v)) {
		// Poll QPC every 16 vehicles to avoid QPC overhead while keeping budget razor-tight.
		if (!g_ctrlOverBudget && ((++g_qpcPollCounter & 15u) == 0u)) {
			if ((QpcNow() - g_worldStartQpc) >= g_curCtrlBudgetQpc)
				g_ctrlOverBudget = true;
		}
		// Under world overload (e.g. 2,000 /zveh cars), round-robin distant abandoned cars (1/8 per tick)
		// while local car + <24m vehicles ALWAYS run 100% every tick.
		if (g_ctrlOverBudget && DistSqToLocal(veh) > kLocalPriorityDistSq) {
			if (((PtrHash(veh) + g_worldTickId) & 7u) != 0u) {
				if (DistSqToLocal(veh) <= kDriverPriorityDistSq) SyncSleepingVehicleRw(veh);
				auto *flags = reinterpret_cast<uint32_t *>(v + kOffEntityFlags);
				*flags = (*flags & ~kFlagWasPostponed) | kFlagIsInSafePos;
				return;
			}
		}
		// Settled stacked abandoned/wrecked car: GTA caps m_nNoOfStaticFrames at 10; outside 8m bump radius,
		// sleep 3/4 ticks and mark bIsInSafePosition=true so 7x O(N^2) collision passes are skipped.
		if (v[kOffPhysStaticFrames] >= 10u && IsNearZeroMotion(v) && DistSqToLocal(veh) > (8.0f * 8.0f)) {
			if (((PtrHash(veh) + g_worldTickId) & 3u) != 0u) {
				if (g_origSkipPhysics) g_origSkipPhysics(veh);
				if (!g_ctrlOverBudget || DistSqToLocal(veh) <= kDriverPriorityDistSq) SyncSleepingVehicleRw(veh);
				*reinterpret_cast<uint32_t *>(v + kOffEntityFlags) |= kFlagIsInSafePos;
				return;
			}
		}
	}

	if (g_origAutoProcCtrl) g_origAutoProcCtrl(veh);
}

void __fastcall HkPhysProcessCollision(void *phys, void *)
{
	if (!g_inWorldProcess || !phys || IsPriority0Entity(phys)) {
		if (g_origPhysProcCol) g_origPhysProcCol(phys);
		return;
	}

	if (!g_colOverBudget && ((++g_qpcPollCounter & 7u) == 0u)) {
		if ((QpcNow() - g_worldStartQpc) >= g_curColBudgetQpc)
			g_colOverBudget = true;
	}

	if (g_colOverBudget) {
		// World collision budget exceeded: mark this non-priority distant entity safe for the rest of THIS tick
		// so all 6 remaining collision passes skip it cleanly. Local ped/car + nearby entities stay 100%.
		*reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(phys) + kOffEntityFlags) |= kFlagIsInSafePos;
		return;
	}

	if (g_origPhysProcCol) g_origPhysProcCol(phys);
}

void __fastcall HkPhysProcessShift(void *phys, void *)
{
	if (!g_inWorldProcess || !phys || IsPriority0Entity(phys)) {
		if (g_origPhysProcShift) g_origPhysProcShift(phys);
		return;
	}

	if (!g_shiftOverBudget && ((++g_qpcPollCounter & 7u) == 0u)) {
		if ((QpcNow() - g_worldStartQpc) >= g_curShiftBudgetQpc)
			g_shiftOverBudget = true;
	}

	if (g_shiftOverBudget) {
		*reinterpret_cast<uint32_t *>(reinterpret_cast<uint8_t *>(phys) + kOffEntityFlags) |= kFlagIsInSafePos;
		return;
	}

	if (g_origPhysProcShift) g_origPhysProcShift(phys);
}

} // namespace

void InstallWorldPriorityBudget()
{
	if (g_installed || !mc::IsGta10US()) return;

	LARGE_INTEGER freq{};
	QueryPerformanceFrequency(&freq);
	g_qpcFreq        = (freq.QuadPart > 0) ? freq.QuadPart : 10000000LL;
	g_ctrlBudgetQpc  = (g_qpcFreq * kCtrlBudgetUs)  / 1000000LL;
	g_colBudgetQpc   = (g_qpcFreq * kColBudgetUs)   / 1000000LL;
	g_shiftBudgetQpc = (g_qpcFreq * kShiftBudgetUs) / 1000000LL;

	uintptr_t origWorld = 0;
	const bool okWorld = PatchRel32Call(kGameProcessWorldCall, reinterpret_cast<void *>(&HkWorldProcess), origWorld);
	if (okWorld) g_origWorldProcess = reinterpret_cast<VoidFn>(origWorld);

	uintptr_t origSkip = 0;
	const bool okSkip = PatchRel32Call(kAutoSkipPhysicsCall, reinterpret_cast<void *>(&HkAutoSkipPhysics), origSkip);
	if (okSkip) g_origSkipPhysics = reinterpret_cast<ThisCallVoid>(origSkip);
	else        g_origSkipPhysics = reinterpret_cast<ThisCallVoid>(kPhysicalSkipPhysicsFn);

	static constexpr uint8_t kAutoExpect[6]  = { 0x81, 0xEC, 0xD8, 0x00, 0x00, 0x00 };
	static constexpr uint8_t kColExpect[8]   = { 0x6A, 0xFF, 0x64, 0xA1, 0x00, 0x00, 0x00, 0x00 };
	static constexpr uint8_t kShiftExpect[6] = { 0x55, 0x8B, 0xEC, 0x83, 0xE4, 0xF8 };

	void *origAuto = nullptr, *origCol = nullptr, *origShift = nullptr;
	const bool okAuto  = okWorld && mc::PatchTrampoline(kAutoProcessControlFn, 6, kAutoExpect,
	                                                    reinterpret_cast<void *>(&HkAutoProcessControl), &origAuto);
	const bool okCol   = okWorld && mc::PatchTrampoline(kPhysProcessColFn, 8, kColExpect,
	                                                    reinterpret_cast<void *>(&HkPhysProcessCollision), &origCol);
	const bool okShift = okWorld && mc::PatchTrampoline(kPhysProcessShiftFn, 6, kShiftExpect,
	                                                    reinterpret_cast<void *>(&HkPhysProcessShift), &origShift);

	if (okAuto)  g_origAutoProcCtrl  = reinterpret_cast<ThisCallVoid>(origAuto);
	if (okCol)   g_origPhysProcCol   = reinterpret_cast<ThisCallVoid>(origCol);
	if (okShift) g_origPhysProcShift = reinterpret_cast<ThisCallVoid>(origShift);

	g_installed = okWorld || okSkip;
	mc::LogInfo("WorldPriorityBudget: world=%d skip=%d auto=%d col=%d shift=%d (budgets=%.1f/%.1f/%.1fms)",
	            okWorld ? 1 : 0, okSkip ? 1 : 0, okAuto ? 1 : 0, okCol ? 1 : 0, okShift ? 1 : 0,
	            static_cast<double>(kCtrlBudgetUs) / 1000.0,
	            static_cast<double>(kColBudgetUs) / 1000.0,
	            static_cast<double>(kShiftBudgetUs) / 1000.0);
}

void ShutdownWorldPriorityBudget()
{
	g_inWorldProcess = false;
	InterlockedExchange(&g_clampedGraceTicks, 0);
}

bool WasWorldBudgetClampedRecently()
{
	return InterlockedCompareExchange(&g_clampedGraceTicks, 0, 0) > 0;
}

} // namespace mc::sim
