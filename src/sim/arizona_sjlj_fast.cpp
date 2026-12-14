// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "arizona_sjlj_fast.h"

#include "../core/config.h"
#include "../core/log.h"
#include "../core/patch.h"
#include "../core/sentinel.h"

#include <intrin.h>
#include <stdint.h>
#include <string.h>
#include <windows.h>

namespace mc::sim {

namespace {

struct SjLjContext {
	SjLjContext *prev;
};

using RegisterFn    = void(__cdecl *)(SjLjContext *);
using UnregisterFn  = void(__cdecl *)(SjLjContext *);
using GetSpecificFn = void *(__cdecl *)(uint32_t);
using SetSpecificFn = int(__cdecl *)(uint32_t, void *);

void *const kEmptySentinel = reinterpret_cast<void *>(static_cast<uintptr_t>(1u));

struct SjLjMod {
	const char        *name;
	HMODULE            mod;
	DWORD              tlsSlot;
	volatile int32_t  *pUseFcKey;
	volatile uint32_t *pFcKey;
	RegisterFn         origReg;
	UnregisterFn       origUnreg;
	GetSpecificFn      origGet;
	SetSpecificFn      origSet;
	bool               done;
};

constexpr int kMaxMods = 4;
SjLjMod g_mods[kMaxMods] = {
	{ "vorbisFile.dll", nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, false },
	{ "crashlog.dll",   nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, false },
	{ "AZVoice.asi",    nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, false },
	{ nullptr,          nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, false },
};

uint8_t *g_trampPage  = nullptr;
size_t   g_trampOff   = 0;
int      g_tickTries  = 0;
bool     g_tickDone   = true;
bool     g_allowed    = false;

bool IsArizonaLauncherOnly()
{
	if (GetModuleHandleA("aggmain.asi") != nullptr || GetModuleHandleA("azmp.dll") != nullptr)
		return false;
	if (GetModuleHandleA("ModernFpsBoost.asi") != nullptr)
		return false;
	return SentinelEnv().hasArizona ||
	       GetModuleHandleA("arizona.asi") != nullptr ||
	       GetModuleHandleA("_chat.asi") != nullptr ||
	       GetModuleHandleA("AZVoice.asi") != nullptr;
}

inline int32_t Rel32(const void *from, const void *to)
{
	return static_cast<int32_t>(reinterpret_cast<intptr_t>(to) - (reinterpret_cast<intptr_t>(from) + 5));
}

inline bool InModuleRange(uintptr_t start, uintptr_t end, const void *ptr)
{
	const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
	return p >= start && p < end;
}

inline bool IsExecReadableProtect(DWORD prot)
{
	if ((prot & (PAGE_GUARD | PAGE_NOACCESS)) != 0u)
		return false;
	const DWORD base = prot & 0xFFu;
	return base == PAGE_EXECUTE_READ || base == PAGE_EXECUTE_READWRITE || base == PAGE_EXECUTE_WRITECOPY;
}

__forceinline void *FastTlsGet(DWORD slot)
{
	if (slot < 64u)
		return reinterpret_cast<void *>(static_cast<uintptr_t>(__readfsdword(0xE10u + slot * 4u)));
	auto **exp = reinterpret_cast<void **>(static_cast<uintptr_t>(__readfsdword(0xF94u)));
	return exp ? exp[slot - 64u] : nullptr;
}

__forceinline void FastTlsSet(DWORD slot, void *val)
{
	if (slot < 64u) {
		__writefsdword(0xE10u + slot * 4u, static_cast<DWORD>(reinterpret_cast<uintptr_t>(val)));
		return;
	}
	auto **exp = reinterpret_cast<void **>(static_cast<uintptr_t>(__readfsdword(0xF94u)));
	if (exp) {
		exp[slot - 64u] = val;
		return;
	}
	const DWORD err = __readfsdword(0x34u);
	TlsSetValue(slot, val);
	__writefsdword(0x34u, err);
}

template <int I>
void __cdecl HkRegister(SjLjContext *fc)
{
	SjLjMod &m = g_mods[I];
	if (*m.pUseFcKey != 1) {
		m.origReg(fc);
		return;
	}
	void *cur = FastTlsGet(m.tlsSlot);
	if (!cur) {
		void *old = m.origGet(*m.pFcKey);
		cur = old ? old : kEmptySentinel;
	}
	fc->prev = (cur == kEmptySentinel) ? nullptr : static_cast<SjLjContext *>(cur);
	FastTlsSet(m.tlsSlot, fc);
}

template <int I>
void __cdecl HkUnregister(SjLjContext *fc)
{
	SjLjMod &m = g_mods[I];
	if (*m.pUseFcKey != 1) {
		m.origUnreg(fc);
		return;
	}
	SjLjContext *prev = fc->prev;
	FastTlsSet(m.tlsSlot, prev ? static_cast<void *>(prev) : kEmptySentinel);
}

template <int I>
void *__cdecl HkGetSpecific(uint32_t key)
{
	SjLjMod &m = g_mods[I];
	if (*m.pUseFcKey == 1 && key == *m.pFcKey) {
		void *cur = FastTlsGet(m.tlsSlot);
		if (!cur) {
			void *old = m.origGet(key);
			FastTlsSet(m.tlsSlot, old ? old : kEmptySentinel);
			return old;
		}
		return (cur == kEmptySentinel) ? nullptr : cur;
	}
	return m.origGet(key);
}

template <int I>
int __cdecl HkSetSpecific(uint32_t key, void *val)
{
	SjLjMod &m = g_mods[I];
	if (*m.pUseFcKey == 1 && key == *m.pFcKey) {
		FastTlsSet(m.tlsSlot, val ? val : kEmptySentinel);
		return 0;
	}
	return m.origSet(key, val);
}

struct HookTable {
	RegisterFn    reg;
	UnregisterFn  unreg;
	GetSpecificFn get;
	SetSpecificFn set;
};

constexpr HookTable kHooks[kMaxMods] = {
	{ HkRegister<0>, HkUnregister<0>, HkGetSpecific<0>, HkSetSpecific<0> },
	{ HkRegister<1>, HkUnregister<1>, HkGetSpecific<1>, HkSetSpecific<1> },
	{ HkRegister<2>, HkUnregister<2>, HkGetSpecific<2>, HkSetSpecific<2> },
	{ HkRegister<3>, HkUnregister<3>, HkGetSpecific<3>, HkSetSpecific<3> },
};

uint8_t *AllocRawStub(size_t bytes)
{
	if (!g_trampPage) {
		g_trampPage = static_cast<uint8_t *>(VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
		if (!g_trampPage)
			return nullptr;
		g_trampOff = 0;
	}
	const size_t need = (bytes + 15u) & ~static_cast<size_t>(15u);
	if (g_trampOff + need > 4096u)
		return nullptr;
	uint8_t *stub = g_trampPage + g_trampOff;
	g_trampOff += need;
	return stub;
}

uint8_t *AllocTrampoline(const uint8_t *src, size_t stolenLen)
{
	uint8_t *stub = AllocRawStub(stolenLen + 5u);
	if (!stub)
		return nullptr;
	memcpy(stub, src, stolenLen);
	stub[stolenLen] = 0xE9u;
	const int32_t rel = Rel32(stub + stolenLen, src + stolenLen);
	memcpy(stub + stolenLen + 1u, &rel, 4);
	FlushInstructionCache(GetCurrentProcess(), stub, stolenLen + 5u);
	return stub;
}

bool WriteAtomicJmp(uint8_t *site, const void *dest, size_t stolenLen)
{
	if (!site || !dest || stolenLen < 5u || stolenLen > 16u)
		return false;
	if (!IsReadableRange(site, 8))
		return false;

	uint8_t patch[8]{};
	memcpy(patch, site, 8);
	patch[0] = 0xE9u;
	const int32_t rel = Rel32(site, dest);
	memcpy(patch + 1, &rel, 4);
	const size_t padEnd = stolenLen < 8u ? stolenLen : 8u;
	for (size_t i = 5u; i < padEnd; ++i)
		patch[i] = 0x90u;

	__try {
		DWORD oldProt = 0;
		if (!VirtualProtect(site, 8, PAGE_EXECUTE_READWRITE, &oldProt))
			return false;

		long long curQ = 0;
		long long newQ = 0;
		memcpy(&curQ, site, 8);
		memcpy(&newQ, patch, 8);
		const long long prevQ = _InterlockedCompareExchange64(reinterpret_cast<volatile long long *>(site), newQ, curQ);

		VirtualProtect(site, 8, oldProt, &oldProt);
		FlushInstructionCache(GetCurrentProcess(), site, 8);
		return prevQ == curQ;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return false;
	}
}

struct SjLjTargets {
	uint8_t           *fnReg;
	uint8_t           *fnUnreg;
	uint8_t           *fnGet;
	uint8_t           *fnSet;
	volatile int32_t  *pUseFcKey;
	volatile uint32_t *pFcKey;
};

bool MatchAt(uintptr_t modStart, uintptr_t modEnd, const uint8_t *p, size_t avail, SjLjTargets &out)
{
	if (avail < 0xE0u)
		return false;
	if (p[0] != 0x53u || p[1] != 0x83u || p[2] != 0xECu || p[3] != 0x18u || p[4] != 0xA1u)
		return false;
	if (p[9] != 0x8Bu || p[10] != 0x5Cu || p[11] != 0x24u || p[12] != 0x20u)
		return false;
	if (p[13] != 0x85u || p[14] != 0xC0u || p[15] != 0x78u)
		return false;
	if (p[17] != 0x85u || p[18] != 0xC0u || p[19] != 0x75u)
		return false;

	uint32_t useFcAddr = 0;
	memcpy(&useFcAddr, p + 5, 4);
	const void *useFcPtr = reinterpret_cast<const void *>(static_cast<uintptr_t>(useFcAddr));
	if (!InModuleRange(modStart, modEnd, useFcPtr) || !IsReadableRange(useFcPtr, 4))
		return false;

	const int8_t off1 = static_cast<int8_t>(p[20]);
	if (off1 < 8 || off1 > 0x40)
		return false;
	const size_t tlsOff = 21u + static_cast<size_t>(off1);
	if (tlsOff + 0x25u > avail)
		return false;
	const uint8_t *t = p + tlsOff;

	if (t[0] != 0xA1u || t[5] != 0x89u || t[6] != 0x04u || t[7] != 0x24u || t[8] != 0xE8u)
		return false;
	if (t[13] != 0x89u || t[14] != 0x03u || t[15] != 0xA1u)
		return false;
	if (t[20] != 0x89u || t[21] != 0x5Cu || t[22] != 0x24u || t[23] != 0x04u)
		return false;
	if (t[24] != 0x89u || t[25] != 0x04u || t[26] != 0x24u || t[27] != 0xE8u)
		return false;
	if (t[32] != 0x83u || t[33] != 0xC4u || t[34] != 0x18u || t[35] != 0x5Bu || t[36] != 0xC3u)
		return false;

	uint32_t fcKey1 = 0;
	uint32_t fcKey2 = 0;
	memcpy(&fcKey1, t + 1, 4);
	memcpy(&fcKey2, t + 16, 4);
	const void *fcKeyPtr = reinterpret_cast<const void *>(static_cast<uintptr_t>(fcKey1));
	if (fcKey1 != fcKey2 || !InModuleRange(modStart, modEnd, fcKeyPtr) || !IsReadableRange(fcKeyPtr, 4))
		return false;

	int32_t relGet = 0;
	int32_t relSet = 0;
	memcpy(&relGet, t + 9, 4);
	memcpy(&relSet, t + 28, 4);
	auto *fnGet = const_cast<uint8_t *>(t + 8 + 5 + relGet);
	auto *fnSet = const_cast<uint8_t *>(t + 27 + 5 + relSet);
	if (!InModuleRange(modStart, modEnd, fnGet) || !InModuleRange(modStart, modEnd, fnSet))
		return false;
	if (!IsReadableRange(fnGet, 8) || !IsReadableRange(fnSet, 8))
		return false;

	if (fnGet[0] != 0x55u || fnGet[1] != 0x57u || fnGet[2] != 0x56u || fnGet[3] != 0x53u || fnGet[4] != 0x83u || fnGet[5] != 0xECu)
		return false;
	if (fnSet[0] != 0x55u || fnSet[1] != 0x57u || fnSet[2] != 0x56u || fnSet[3] != 0x53u || fnSet[4] != 0x83u || fnSet[5] != 0xECu)
		return false;

	const size_t scanStart = tlsOff + 37u;
	const size_t scanEnd   = (avail > 0x160u ? 0x160u : avail) - 0x45u;
	for (size_t u = scanStart; u < scanEnd; ++u) {
		const uint8_t *q = p + u;
		if (q[0] != 0x53u || q[1] != 0x83u || q[2] != 0xECu || q[3] != 0x18u)
			continue;
		if (q[4] != 0x8Bu || q[5] != 0x44u || q[6] != 0x24u || q[7] != 0x20u || q[8] != 0x8Bu || q[9] != 0x18u || q[10] != 0xA1u)
			continue;
		uint32_t useFc2 = 0;
		memcpy(&useFc2, q + 11, 4);
		if (useFc2 != useFcAddr)
			continue;
		if (q[15] != 0x85u || q[16] != 0xC0u || q[17] != 0x78u)
			continue;
		if (q[19] != 0x85u || q[20] != 0xC0u || q[21] != 0x75u)
			continue;

		const int8_t off2 = static_cast<int8_t>(q[22]);
		if (off2 < 6 || off2 > 0x38)
			continue;
		const size_t utOff = 23u + static_cast<size_t>(off2);
		if (u + utOff + 22u > avail)
			continue;
		const uint8_t *ut = q + utOff;
		if (ut[0] != 0xA1u || ut[5] != 0x89u || ut[6] != 0x5Cu || ut[7] != 0x24u || ut[8] != 0x04u)
			continue;
		if (ut[9] != 0x89u || ut[10] != 0x04u || ut[11] != 0x24u || ut[12] != 0xE8u)
			continue;
		if (ut[17] != 0x83u || ut[18] != 0xC4u || ut[19] != 0x18u || ut[20] != 0x5Bu || ut[21] != 0xC3u)
			continue;

		uint32_t fcKey3 = 0;
		int32_t relSet2 = 0;
		memcpy(&fcKey3, ut + 1, 4);
		memcpy(&relSet2, ut + 13, 4);
		auto *fnSet2 = const_cast<uint8_t *>(ut + 12 + 5 + relSet2);
		if (fcKey3 != fcKey1 || fnSet2 != fnSet)
			continue;

		out.fnReg     = const_cast<uint8_t *>(p);
		out.fnUnreg   = const_cast<uint8_t *>(q);
		out.fnGet     = fnGet;
		out.fnSet     = fnSet;
		out.pUseFcKey = reinterpret_cast<volatile int32_t *>(static_cast<uintptr_t>(useFcAddr));
		out.pFcKey    = reinterpret_cast<volatile uint32_t *>(static_cast<uintptr_t>(fcKey1));
		return true;
	}
	return false;
}

bool ScanModule(HMODULE mod, SjLjTargets &out)
{
	uintptr_t start = 0;
	uintptr_t end   = 0;
	if (!GetModuleImageRange(mod, start, end) || end <= start)
		return false;

	__try {
		auto *cur   = reinterpret_cast<uint8_t *>(start);
		auto *limit = reinterpret_cast<uint8_t *>(end);
		while (cur < limit) {
			MEMORY_BASIC_INFORMATION mbi{};
			if (!VirtualQuery(cur, &mbi, sizeof(mbi)))
				break;
			auto *regEnd = static_cast<uint8_t *>(mbi.BaseAddress) + mbi.RegionSize;
			if (regEnd <= cur)
				break;
			if (regEnd > limit)
				regEnd = limit;

			if (mbi.State == MEM_COMMIT && IsExecReadableProtect(mbi.Protect)) {
				const size_t sz = static_cast<size_t>(regEnd - cur);
				if (sz >= 0xE0u) {
					const size_t maxOff = sz - 0xE0u;
					for (size_t i = 0; i <= maxOff; ++i) {
						if (cur[i] != 0x53u)
							continue;
						if (MatchAt(start, end, cur + i, sz - i, out))
							return true;
					}
				}
			}
			cur = regEnd;
		}
		return false;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return false;
	}
}

bool InstallAtomicFastStubs(uint8_t *fnReg, uint8_t *fnUnreg, DWORD slot,
                            const void *coldRegFn, const void *coldUnregFn)
{
	if (slot < 64u) {
		const uint32_t tebOff = 0xE10u + slot * 4u;

		uint8_t *regStub   = AllocRawStub(36);
		uint8_t *unregStub = AllocRawStub(23);
		if (!regStub || !unregStub)
			return false;

		uint8_t regCode[36]{};
		regCode[0] = 0x8Bu; regCode[1] = 0x54u; regCode[2] = 0x24u; regCode[3] = 0x04u;
		regCode[4] = 0x64u; regCode[5] = 0xA1u; memcpy(regCode + 6, &tebOff, 4);
		regCode[10] = 0x85u; regCode[11] = 0xC0u;
		regCode[12] = 0x0Fu; regCode[13] = 0x84u;
		const int32_t relCold = static_cast<int32_t>(
			reinterpret_cast<intptr_t>(coldRegFn) - reinterpret_cast<intptr_t>(regStub + 18));
		memcpy(regCode + 14, &relCold, 4);
		regCode[18] = 0x31u; regCode[19] = 0xC9u;
		regCode[20] = 0x83u; regCode[21] = 0xF8u; regCode[22] = 0x01u;
		regCode[23] = 0x0Fu; regCode[24] = 0x44u; regCode[25] = 0xC1u;
		regCode[26] = 0x89u; regCode[27] = 0x02u;
		regCode[28] = 0x64u; regCode[29] = 0x89u; regCode[30] = 0x15u; memcpy(regCode + 31, &tebOff, 4);
		regCode[35] = 0xC3u;

		uint8_t unregCode[23]{};
		unregCode[0] = 0x8Bu; unregCode[1] = 0x44u; unregCode[2] = 0x24u; unregCode[3] = 0x04u;
		unregCode[4] = 0x8Bu; unregCode[5] = 0x00u;
		unregCode[6] = 0xBAu; unregCode[7] = 0x01u; unregCode[8] = 0x00u; unregCode[9] = 0x00u; unregCode[10] = 0x00u;
		unregCode[11] = 0x85u; unregCode[12] = 0xC0u;
		unregCode[13] = 0x0Fu; unregCode[14] = 0x44u; unregCode[15] = 0xC2u;
		unregCode[16] = 0x64u; unregCode[17] = 0xA3u; memcpy(unregCode + 18, &tebOff, 4);
		unregCode[22] = 0xC3u;

		memcpy(regStub, regCode, sizeof(regCode));
		memcpy(unregStub, unregCode, sizeof(unregCode));
		FlushInstructionCache(GetCurrentProcess(), regStub, sizeof(regCode));
		FlushInstructionCache(GetCurrentProcess(), unregStub, sizeof(unregCode));
		return WriteAtomicJmp(fnReg, regStub, 9) && WriteAtomicJmp(fnUnreg, unregStub, 8);
	}

	// Expansion TLS slot (>= 64): direct fs:[0xF94] load + baked immediate (slot - 64) * 4 offset (branchless cmove).
	const uint32_t expDisp = (slot - 64u) * 4u;
	uint8_t *regStub   = AllocRawStub(50);
	uint8_t *unregStub = AllocRawStub(38);
	if (!regStub || !unregStub)
		return false;

	uint8_t regCode[50]{};
	regCode[0] = 0x64u; regCode[1] = 0x8Bu; regCode[2] = 0x0Du;
	regCode[3] = 0x94u; regCode[4] = 0x0Fu; regCode[5] = 0x00u; regCode[6] = 0x00u;
	regCode[7] = 0x85u; regCode[8] = 0xC9u;
	regCode[9] = 0x0Fu; regCode[10] = 0x84u;
	const int32_t relCold1 = static_cast<int32_t>(
		reinterpret_cast<intptr_t>(coldRegFn) - reinterpret_cast<intptr_t>(regStub + 15));
	memcpy(regCode + 11, &relCold1, 4);
	regCode[15] = 0x8Bu; regCode[16] = 0x81u; memcpy(regCode + 17, &expDisp, 4);
	regCode[21] = 0x85u; regCode[22] = 0xC0u;
	regCode[23] = 0x0Fu; regCode[24] = 0x84u;
	const int32_t relCold2 = static_cast<int32_t>(
		reinterpret_cast<intptr_t>(coldRegFn) - reinterpret_cast<intptr_t>(regStub + 29));
	memcpy(regCode + 25, &relCold2, 4);
	regCode[29] = 0x31u; regCode[30] = 0xD2u;                                       // xor edx, edx
	regCode[31] = 0x83u; regCode[32] = 0xF8u; regCode[33] = 0x01u;                  // cmp eax, 1
	regCode[34] = 0x0Fu; regCode[35] = 0x44u; regCode[36] = 0xC2u;                  // cmove eax, edx
	regCode[37] = 0x8Bu; regCode[38] = 0x54u; regCode[39] = 0x24u; regCode[40] = 0x04u; // mov edx, [esp+4]
	regCode[41] = 0x89u; regCode[42] = 0x02u;                                       // mov [edx], eax
	regCode[43] = 0x89u; regCode[44] = 0x91u; memcpy(regCode + 45, &expDisp, 4);    // mov [ecx+expDisp], edx
	regCode[49] = 0xC3u;                                                            // ret

	uint8_t unregCode[38]{};
	unregCode[0] = 0x64u; unregCode[1] = 0x8Bu; unregCode[2] = 0x0Du;
	unregCode[3] = 0x94u; unregCode[4] = 0x0Fu; unregCode[5] = 0x00u; unregCode[6] = 0x00u;
	unregCode[7] = 0x85u; unregCode[8] = 0xC9u;
	unregCode[9] = 0x0Fu; unregCode[10] = 0x84u;
	const int32_t relColdU = static_cast<int32_t>(
		reinterpret_cast<intptr_t>(coldUnregFn) - reinterpret_cast<intptr_t>(unregStub + 15));
	memcpy(unregCode + 11, &relColdU, 4);
	unregCode[15] = 0x8Bu; unregCode[16] = 0x44u; unregCode[17] = 0x24u; unregCode[18] = 0x04u;
	unregCode[19] = 0x8Bu; unregCode[20] = 0x00u;
	unregCode[21] = 0xBAu; unregCode[22] = 0x01u; unregCode[23] = 0x00u; unregCode[24] = 0x00u; unregCode[25] = 0x00u;
	unregCode[26] = 0x85u; unregCode[27] = 0xC0u;
	unregCode[28] = 0x0Fu; unregCode[29] = 0x44u; unregCode[30] = 0xC2u;
	unregCode[31] = 0x89u; unregCode[32] = 0x81u; memcpy(unregCode + 33, &expDisp, 4);
	unregCode[37] = 0xC3u;

	memcpy(regStub, regCode, sizeof(regCode));
	memcpy(unregStub, unregCode, sizeof(unregCode));
	FlushInstructionCache(GetCurrentProcess(), regStub, sizeof(regCode));
	FlushInstructionCache(GetCurrentProcess(), unregStub, sizeof(unregCode));
	return WriteAtomicJmp(fnReg, regStub, 9) && WriteAtomicJmp(fnUnreg, unregStub, 8);
}

bool HookModuleSlot(int idx)
{
	SjLjMod &m = g_mods[idx];
	if (!m.name || m.done)
		return false;
	HMODULE mod = GetModuleHandleA(m.name);
	if (!mod)
		return false;

	m.done = true;
	m.mod  = mod;

	SjLjTargets t{};
	if (!ScanModule(mod, t)) {
		LogInfo("ArizonaSjljFast: %s has no MinGW SJLJ signature - skipped", m.name);
		return false;
	}

	const DWORD slot = TlsAlloc();
	if (slot == TLS_OUT_OF_INDEXES) {
		LogWarn("ArizonaSjljFast: TlsAlloc failed for %s - skipped", m.name);
		return false;
	}

	uint8_t *trGet   = AllocTrampoline(t.fnGet, 7);
	uint8_t *trSet   = AllocTrampoline(t.fnSet, 7);
	uint8_t *trReg   = AllocTrampoline(t.fnReg, 9);
	uint8_t *trUnreg = AllocTrampoline(t.fnUnreg, 8);
	if (!trGet || !trSet || !trReg || !trUnreg) {
		TlsFree(slot);
		LogWarn("ArizonaSjljFast: trampoline alloc failed for %s - skipped", m.name);
		return false;
	}

	m.tlsSlot   = slot;
	m.pUseFcKey = t.pUseFcKey;
	m.pFcKey    = t.pFcKey;
	m.origGet   = reinterpret_cast<GetSpecificFn>(trGet);
	m.origSet   = reinterpret_cast<SetSpecificFn>(trSet);
	m.origReg   = reinterpret_cast<RegisterFn>(trReg);
	m.origUnreg = reinterpret_cast<UnregisterFn>(trUnreg);

	bool ok = WriteAtomicJmp(t.fnGet, reinterpret_cast<const void *>(kHooks[idx].get), 7) &&
	          WriteAtomicJmp(t.fnSet, reinterpret_cast<const void *>(kHooks[idx].set), 7);
	bool fastStub = false;
	if (ok) {
		if (*t.pUseFcKey == 1 && slot < 1088u) {
			fastStub = InstallAtomicFastStubs(t.fnReg, t.fnUnreg, slot,
			                                  reinterpret_cast<const void *>(kHooks[idx].reg),
			                                  reinterpret_cast<const void *>(kHooks[idx].unreg));
			ok = fastStub;
		} else {
			ok = WriteAtomicJmp(t.fnReg, reinterpret_cast<const void *>(kHooks[idx].reg), 9) &&
			     WriteAtomicJmp(t.fnUnreg, reinterpret_cast<const void *>(kHooks[idx].unreg), 8);
		}
	}
	if (!ok) {
		LogWarn("ArizonaSjljFast: failed to patch %s", m.name);
		return false;
	}

	LogInfo("ArizonaSjljFast: %s hooked (reg=+%05X unreg=+%05X get=+%05X set=+%05X tlsSlot=%u fastStub=%d)",
	        m.name,
	        static_cast<unsigned>(t.fnReg - reinterpret_cast<uint8_t *>(mod)),
	        static_cast<unsigned>(t.fnUnreg - reinterpret_cast<uint8_t *>(mod)),
	        static_cast<unsigned>(t.fnGet - reinterpret_cast<uint8_t *>(mod)),
	        static_cast<unsigned>(t.fnSet - reinterpret_cast<uint8_t *>(mod)),
	        static_cast<unsigned>(slot),
	        fastStub ? 1 : 0);
	return true;
}

void TryHookLoaded()
{
	bool allDone = true;
	for (int i = 0; i < kMaxMods && g_mods[i].name; ++i) {
		if (!g_mods[i].done)
			HookModuleSlot(i);
		if (!g_mods[i].done)
			allDone = false;
	}
	if (allDone)
		g_tickDone = true;
}

} // namespace

void InstallArizonaSjljFast()
{
	if (!g_cfg.arizonaCpuOpt) {
		LogInfo("ArizonaSjljFast: disabled in ModernCore.ini");
		return;
	}
	if (!IsArizonaLauncherOnly())
		return;

	g_allowed  = true;
	g_tickDone = false;
	g_tickTries = 0;
	TryHookLoaded();
}

void TickArizonaSjljFast()
{
	if (!g_allowed || g_tickDone)
		return;
	TryHookLoaded();
	if (++g_tickTries >= 20)
		g_tickDone = true;
}

} // namespace mc::sim
