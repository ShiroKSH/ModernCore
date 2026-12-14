// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "arizona_api_cache.h"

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

using GetModuleHandleAFn   = HMODULE(WINAPI *)(LPCSTR);
using GetModuleHandleWFn   = HMODULE(WINAPI *)(LPCWSTR);
using GetFileAttributesAFn = DWORD(WINAPI *)(LPCSTR);
using GetFileAttributesWFn = DWORD(WINAPI *)(LPCWSTR);
using GetAsyncKeyStateFn   = SHORT(WINAPI *)(int);

using LdrDllNotifyFn               = VOID(CALLBACK *)(ULONG reason, const void *data, PVOID ctx);
using LdrRegisterDllNotificationFn = LONG(NTAPI *)(ULONG flags, LdrDllNotifyFn fn, PVOID ctx, PVOID *cookie);

constexpr DWORD kCacheTtlMs     = 500u;
constexpr DWORD kStartupGraceMs = 8000u;

constexpr int kModSlots  = 256;
constexpr int kModMask   = kModSlots - 1;
constexpr int kMaxModLen = 128;

constexpr int kFileSlots  = 1024;
constexpr int kFileMask   = kFileSlots - 1;
constexpr int kMaxPathLen = 260;

struct ModSlot {
	uint32_t hash;
	uint16_t len;
	bool     used;
	bool     confirmed;
	LONG     epoch;
	DWORD    time;
	HMODULE  mod;
	DWORD    lastErr;
	char     name[kMaxModLen];
};

struct FileAttrSlot {
	uint32_t hash;
	uint16_t len;
	bool     used;
	bool     confirmed;
	DWORD    time;
	DWORD    attrs;
	DWORD    lastErr;
	char     path[kMaxPathLen];
};

struct ModSlotW {
	uint32_t hash;
	uint16_t len;
	bool     used;
	bool     confirmed;
	LONG     epoch;
	DWORD    time;
	HMODULE  mod;
	DWORD    lastErr;
	wchar_t  name[kMaxModLen];
};

struct FileAttrSlotW {
	uint32_t hash;
	uint16_t len;
	bool     used;
	bool     confirmed;
	DWORD    time;
	DWORD    attrs;
	DWORD    lastErr;
	wchar_t  path[kMaxPathLen];
};

struct AsyncKeySlot {
	uint32_t gen;
	SHORT    val;
};

GetModuleHandleAFn   g_origGetModHandle  = nullptr;
GetModuleHandleWFn   g_origGetModHandleW = nullptr;
GetFileAttributesAFn g_origGetFileAttr   = nullptr;
GetFileAttributesWFn g_origGetFileAttrW  = nullptr;
GetAsyncKeyStateFn   g_origGetAsyncKey   = nullptr;
DWORD                g_mainThreadId      = 0;
DWORD                g_startTick         = 0;
PVOID                g_ldrCookie         = nullptr;
volatile LONG        g_dllEpoch          = 1;
volatile LONG        g_keyGen            = 1;
bool                 g_installed         = false;

ModSlot       g_modSlots[kModSlots]{};
ModSlotW      g_modSlotsW[kModSlots]{};
FileAttrSlot  g_fileSlots[kFileSlots]{};
FileAttrSlotW g_fileSlotsW[kFileSlots]{};
AsyncKeySlot  g_asyncKeySlots[256]{};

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

template <int MaxLen>
inline bool HashCi(const char *p, uint32_t &outHash, uint16_t &outLen)
{
	uint32_t h = 2166136261u;
	uint16_t n = 0;
	for (; n < static_cast<uint16_t>(MaxLen); ++n) {
		unsigned char c = static_cast<unsigned char>(p[n]);
		if (c == 0u) {
			if (n == 0u)
				return false;
			outHash = h;
			outLen  = n;
			return true;
		}
		if (c >= 'A' && c <= 'Z')
			c |= 0x20u;
		h = (h ^ c) * 16777619u;
	}
	return false;
}

inline bool EqualCi(const char *a, const char *b, uint16_t len)
{
	for (uint16_t i = 0; i < len; ++i) {
		unsigned char ca = static_cast<unsigned char>(a[i]);
		unsigned char cb = static_cast<unsigned char>(b[i]);
		if (ca >= 'A' && ca <= 'Z') ca |= 0x20u;
		if (cb >= 'A' && cb <= 'Z') cb |= 0x20u;
		if (ca != cb)
			return false;
	}
	return true;
}

template <int MaxLen>
inline bool HashCiW(const wchar_t *p, uint32_t &outHash, uint16_t &outLen)
{
	uint32_t h = 2166136261u;
	uint16_t n = 0;
	for (; n < static_cast<uint16_t>(MaxLen); ++n) {
		wchar_t c = p[n];
		if (c == 0) {
			if (n == 0u)
				return false;
			outHash = h;
			outLen  = n;
			return true;
		}
		if (c >= L'A' && c <= L'Z')
			c = static_cast<wchar_t>(c | 0x20u);
		h = (h ^ static_cast<uint32_t>(static_cast<uint16_t>(c))) * 16777619u;
	}
	return false;
}

inline bool EqualCiW(const wchar_t *a, const wchar_t *b, uint16_t len)
{
	for (uint16_t i = 0; i < len; ++i) {
		wchar_t ca = a[i];
		wchar_t cb = b[i];
		if (ca >= L'A' && ca <= L'Z') ca = static_cast<wchar_t>(ca | 0x20u);
		if (cb >= L'A' && cb <= L'Z') cb = static_cast<wchar_t>(cb | 0x20u);
		if (ca != cb)
			return false;
	}
	return true;
}

VOID CALLBACK OnDllNotify(ULONG, const void *, PVOID)
{
	InterlockedIncrement(&g_dllEpoch);
}

HMODULE WINAPI HkGetModuleHandleA(LPCSTR name)
{
	if (!name) {
		const auto *peb = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(__readfsdword(0x30u)));
		return *reinterpret_cast<HMODULE const *>(peb + 8);
	}
	if (GetCurrentThreadId() != g_mainThreadId)
		return g_origGetModHandle(name);

	const DWORD now = GetTickCount();
	if ((now - g_startTick) < kStartupGraceMs)
		return g_origGetModHandle(name);

	uint32_t hash = 0;
	uint16_t len  = 0;
	if (!HashCi<kMaxModLen>(name, hash, len))
		return g_origGetModHandle(name);

	const LONG epoch = g_dllEpoch;
	const int idx0 = static_cast<int>(hash & kModMask);
	const int idx1 = (idx0 + 1) & kModMask;

	ModSlot *match = nullptr;
	if (g_modSlots[idx0].used && g_modSlots[idx0].hash == hash && g_modSlots[idx0].len == len &&
	    EqualCi(g_modSlots[idx0].name, name, len)) {
		match = &g_modSlots[idx0];
	} else if (g_modSlots[idx1].used && g_modSlots[idx1].hash == hash && g_modSlots[idx1].len == len &&
	           EqualCi(g_modSlots[idx1].name, name, len)) {
		match = &g_modSlots[idx1];
	}

	if (match && match->epoch == epoch && (now - match->time) < kCacheTtlMs) {
		if (match->confirmed) {
			if (!match->mod)
				__writefsdword(0x34u, match->lastErr);
			return match->mod;
		}
		HMODULE mod = g_origGetModHandle(name);
		const DWORD err = mod ? 0u : __readfsdword(0x34u);
		if (mod == match->mod) {
			match->confirmed = true;
		} else {
			match->mod       = mod;
			match->lastErr   = err;
			match->confirmed = false;
		}
		match->epoch = g_dllEpoch;
		match->time  = now;
		return mod;
	}

	HMODULE mod = g_origGetModHandle(name);
	const DWORD err = mod ? 0u : __readfsdword(0x34u);

	ModSlot *dst = match;
	if (!dst) {
		if (!g_modSlots[idx0].used || g_modSlots[idx0].epoch != epoch || (now - g_modSlots[idx0].time) >= kCacheTtlMs)
			dst = &g_modSlots[idx0];
		else if (!g_modSlots[idx1].used || g_modSlots[idx1].epoch != epoch || (now - g_modSlots[idx1].time) >= kCacheTtlMs)
			dst = &g_modSlots[idx1];
		else
			dst = (static_cast<int32_t>(g_modSlots[idx0].time - g_modSlots[idx1].time) <= 0) ? &g_modSlots[idx0] : &g_modSlots[idx1];
	}

	dst->hash      = hash;
	dst->len       = len;
	dst->used      = true;
	dst->confirmed = false;
	dst->epoch     = g_dllEpoch;
	dst->time      = now;
	dst->mod       = mod;
	dst->lastErr   = err;
	memcpy(dst->name, name, len);
	dst->name[len] = '\0';
	return mod;
}

DWORD WINAPI HkGetFileAttributesA(LPCSTR path)
{
	if (!path || GetCurrentThreadId() != g_mainThreadId)
		return g_origGetFileAttr(path);

	const DWORD now = GetTickCount();
	if ((now - g_startTick) < kStartupGraceMs)
		return g_origGetFileAttr(path);

	uint32_t hash = 0;
	uint16_t len  = 0;
	if (!HashCi<kMaxPathLen>(path, hash, len))
		return g_origGetFileAttr(path);

	const int idx0 = static_cast<int>(hash & kFileMask);
	const int idx1 = (idx0 + 1) & kFileMask;

	FileAttrSlot *match = nullptr;
	if (g_fileSlots[idx0].used && g_fileSlots[idx0].hash == hash && g_fileSlots[idx0].len == len &&
	    EqualCi(g_fileSlots[idx0].path, path, len)) {
		match = &g_fileSlots[idx0];
	} else if (g_fileSlots[idx1].used && g_fileSlots[idx1].hash == hash && g_fileSlots[idx1].len == len &&
	           EqualCi(g_fileSlots[idx1].path, path, len)) {
		match = &g_fileSlots[idx1];
	}

	if (match && (now - match->time) < kCacheTtlMs) {
		if (match->confirmed) {
			if (match->attrs == INVALID_FILE_ATTRIBUTES)
				__writefsdword(0x34u, match->lastErr);
			return match->attrs;
		}
		const DWORD attrs = g_origGetFileAttr(path);
		const DWORD err   = (attrs == INVALID_FILE_ATTRIBUTES) ? __readfsdword(0x34u) : 0u;
		if (attrs == match->attrs) {
			match->confirmed = true;
		} else {
			match->attrs     = attrs;
			match->lastErr   = err;
			match->confirmed = false;
		}
		match->time = now;
		return attrs;
	}

	const DWORD attrs = g_origGetFileAttr(path);
	const DWORD err   = (attrs == INVALID_FILE_ATTRIBUTES) ? __readfsdword(0x34u) : 0u;

	FileAttrSlot *dst = match;
	if (!dst) {
		if (!g_fileSlots[idx0].used || (now - g_fileSlots[idx0].time) >= kCacheTtlMs)
			dst = &g_fileSlots[idx0];
		else if (!g_fileSlots[idx1].used || (now - g_fileSlots[idx1].time) >= kCacheTtlMs)
			dst = &g_fileSlots[idx1];
		else
			dst = (static_cast<int32_t>(g_fileSlots[idx0].time - g_fileSlots[idx1].time) <= 0) ? &g_fileSlots[idx0] : &g_fileSlots[idx1];
	}

	dst->hash      = hash;
	dst->len       = len;
	dst->used      = true;
	dst->confirmed = false;
	dst->time      = now;
	dst->attrs     = attrs;
	dst->lastErr   = err;
	memcpy(dst->path, path, len);
	dst->path[len] = '\0';
	return attrs;
}

HMODULE WINAPI HkGetModuleHandleW(LPCWSTR name)
{
	if (!name) {
		const auto *peb = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(__readfsdword(0x30u)));
		return *reinterpret_cast<HMODULE const *>(peb + 8);
	}
	if (GetCurrentThreadId() != g_mainThreadId)
		return g_origGetModHandleW(name);

	const DWORD now = GetTickCount();
	if ((now - g_startTick) < kStartupGraceMs)
		return g_origGetModHandleW(name);

	uint32_t hash = 0;
	uint16_t len  = 0;
	if (!HashCiW<kMaxModLen>(name, hash, len))
		return g_origGetModHandleW(name);

	const LONG epoch = g_dllEpoch;
	const int idx0 = static_cast<int>(hash & kModMask);
	const int idx1 = (idx0 + 1) & kModMask;

	ModSlotW *match = nullptr;
	if (g_modSlotsW[idx0].used && g_modSlotsW[idx0].hash == hash && g_modSlotsW[idx0].len == len &&
	    EqualCiW(g_modSlotsW[idx0].name, name, len)) {
		match = &g_modSlotsW[idx0];
	} else if (g_modSlotsW[idx1].used && g_modSlotsW[idx1].hash == hash && g_modSlotsW[idx1].len == len &&
	           EqualCiW(g_modSlotsW[idx1].name, name, len)) {
		match = &g_modSlotsW[idx1];
	}

	if (match && match->epoch == epoch && (now - match->time) < kCacheTtlMs) {
		if (match->confirmed) {
			if (!match->mod)
				__writefsdword(0x34u, match->lastErr);
			return match->mod;
		}
		HMODULE mod = g_origGetModHandleW(name);
		const DWORD err = mod ? 0u : __readfsdword(0x34u);
		if (mod == match->mod) {
			match->confirmed = true;
		} else {
			match->mod       = mod;
			match->lastErr   = err;
			match->confirmed = false;
		}
		match->epoch = g_dllEpoch;
		match->time  = now;
		return mod;
	}

	HMODULE mod = g_origGetModHandleW(name);
	const DWORD err = mod ? 0u : __readfsdword(0x34u);

	ModSlotW *dst = match;
	if (!dst) {
		if (!g_modSlotsW[idx0].used || g_modSlotsW[idx0].epoch != epoch || (now - g_modSlotsW[idx0].time) >= kCacheTtlMs)
			dst = &g_modSlotsW[idx0];
		else if (!g_modSlotsW[idx1].used || g_modSlotsW[idx1].epoch != epoch || (now - g_modSlotsW[idx1].time) >= kCacheTtlMs)
			dst = &g_modSlotsW[idx1];
		else
			dst = (static_cast<int32_t>(g_modSlotsW[idx0].time - g_modSlotsW[idx1].time) <= 0) ? &g_modSlotsW[idx0] : &g_modSlotsW[idx1];
	}

	dst->hash      = hash;
	dst->len       = len;
	dst->used      = true;
	dst->confirmed = false;
	dst->epoch     = g_dllEpoch;
	dst->time      = now;
	dst->mod       = mod;
	dst->lastErr   = err;
	memcpy(dst->name, name, static_cast<size_t>(len) * sizeof(wchar_t));
	dst->name[len] = L'\0';
	return mod;
}

DWORD WINAPI HkGetFileAttributesW(LPCWSTR path)
{
	if (!path || GetCurrentThreadId() != g_mainThreadId)
		return g_origGetFileAttrW(path);

	const DWORD now = GetTickCount();
	if ((now - g_startTick) < kStartupGraceMs)
		return g_origGetFileAttrW(path);

	uint32_t hash = 0;
	uint16_t len  = 0;
	if (!HashCiW<kMaxPathLen>(path, hash, len))
		return g_origGetFileAttrW(path);

	const int idx0 = static_cast<int>(hash & kFileMask);
	const int idx1 = (idx0 + 1) & kFileMask;

	FileAttrSlotW *match = nullptr;
	if (g_fileSlotsW[idx0].used && g_fileSlotsW[idx0].hash == hash && g_fileSlotsW[idx0].len == len &&
	    EqualCiW(g_fileSlotsW[idx0].path, path, len)) {
		match = &g_fileSlotsW[idx0];
	} else if (g_fileSlotsW[idx1].used && g_fileSlotsW[idx1].hash == hash && g_fileSlotsW[idx1].len == len &&
	           EqualCiW(g_fileSlotsW[idx1].path, path, len)) {
		match = &g_fileSlotsW[idx1];
	}

	if (match && (now - match->time) < kCacheTtlMs) {
		if (match->confirmed) {
			if (match->attrs == INVALID_FILE_ATTRIBUTES)
				__writefsdword(0x34u, match->lastErr);
			return match->attrs;
		}
		const DWORD attrs = g_origGetFileAttrW(path);
		const DWORD err   = (attrs == INVALID_FILE_ATTRIBUTES) ? __readfsdword(0x34u) : 0u;
		if (attrs == match->attrs) {
			match->confirmed = true;
		} else {
			match->attrs     = attrs;
			match->lastErr   = err;
			match->confirmed = false;
		}
		match->time = now;
		return attrs;
	}

	const DWORD attrs = g_origGetFileAttrW(path);
	const DWORD err   = (attrs == INVALID_FILE_ATTRIBUTES) ? __readfsdword(0x34u) : 0u;

	FileAttrSlotW *dst = match;
	if (!dst) {
		if (!g_fileSlotsW[idx0].used || (now - g_fileSlotsW[idx0].time) >= kCacheTtlMs)
			dst = &g_fileSlotsW[idx0];
		else if (!g_fileSlotsW[idx1].used || (now - g_fileSlotsW[idx1].time) >= kCacheTtlMs)
			dst = &g_fileSlotsW[idx1];
		else
			dst = (static_cast<int32_t>(g_fileSlotsW[idx0].time - g_fileSlotsW[idx1].time) <= 0) ? &g_fileSlotsW[idx0] : &g_fileSlotsW[idx1];
	}

	dst->hash      = hash;
	dst->len       = len;
	dst->used      = true;
	dst->confirmed = false;
	dst->time      = now;
	dst->attrs     = attrs;
	dst->lastErr   = err;
	memcpy(dst->path, path, static_cast<size_t>(len) * sizeof(wchar_t));
	dst->path[len] = L'\0';
	return attrs;
}

SHORT WINAPI HkGetAsyncKeyState(int vKey)
{
	if (static_cast<uint32_t>(vKey) < 256u && GetCurrentThreadId() == g_mainThreadId) {
		const uint32_t gen = static_cast<uint32_t>(g_keyGen);
		AsyncKeySlot &s = g_asyncKeySlots[vKey];
		if (s.gen == gen)
			return s.val;
		const SHORT v = g_origGetAsyncKey(vKey);
		s.val = static_cast<SHORT>(v & ~1); // First call in frame gets exact bit 0x0001; duplicates see cleared edge bit.
		s.gen = gen;
		return v;
	}
	return g_origGetAsyncKey(vKey);
}

bool InstallHotpatch(uint8_t *fn, const void *hookFn, void **outOrig)
{
	if (!fn || !hookFn || !outOrig || !IsReadableRange(fn - 5, 10))
		return false;
	if (fn[0] != 0x8Bu || fn[1] != 0xFFu || fn[2] != 0x55u || fn[3] != 0x8Bu || fn[4] != 0xECu)
		return false;

	bool hasPad = true;
	for (int i = -5; i < 0; ++i) {
		if (fn[i] != 0xCCu && fn[i] != 0x90u) {
			hasPad = false;
			break;
		}
	}

	__try {
		if (hasPad) {
			*outOrig = fn + 2;
			DWORD oldProt = 0;
			if (!VirtualProtect(fn - 5, 7, PAGE_EXECUTE_READWRITE, &oldProt))
				return false;
			uint8_t jmp5[5] = { 0xE9u, 0, 0, 0, 0 };
			const int32_t rel = Rel32(fn - 5, hookFn);
			memcpy(jmp5 + 1, &rel, 4);
			memcpy(fn - 5, jmp5, 5);
			FlushInstructionCache(GetCurrentProcess(), fn - 5, 5);
			const short prev = _InterlockedCompareExchange16(
				reinterpret_cast<volatile short *>(fn), static_cast<short>(0xF9EB), static_cast<short>(0xFF8B));
			VirtualProtect(fn - 5, 7, oldProt, &oldProt);
			FlushInstructionCache(GetCurrentProcess(), fn - 5, 7);
			return prev == static_cast<short>(0xFF8B);
		}

		auto *tramp = static_cast<uint8_t *>(VirtualAlloc(nullptr, 64, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
		if (!tramp)
			return false;
		memcpy(tramp, fn, 5);
		tramp[5] = 0xE9u;
		const int32_t back = Rel32(tramp + 5, fn + 5);
		memcpy(tramp + 6, &back, 4);
		FlushInstructionCache(GetCurrentProcess(), tramp, 10);
		*outOrig = tramp;

		DWORD oldProt = 0;
		if (!VirtualProtect(fn, 8, PAGE_EXECUTE_READWRITE, &oldProt))
			return false;
		long long curQ = 0;
		long long newQ = 0;
		memcpy(&curQ, fn, 8);
		newQ = curQ;
		uint8_t jmp5[5] = { 0xE9u, 0, 0, 0, 0 };
		const int32_t rel = Rel32(fn, hookFn);
		memcpy(jmp5 + 1, &rel, 4);
		memcpy(&newQ, jmp5, 5);
		const long long prevQ = _InterlockedCompareExchange64(reinterpret_cast<volatile long long *>(fn), newQ, curQ);
		VirtualProtect(fn, 8, oldProt, &oldProt);
		FlushInstructionCache(GetCurrentProcess(), fn, 8);
		return prevQ == curQ;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return false;
	}
}

uint8_t *ResolveKernelApi(const char *exportName)
{
	if (HMODULE kb = GetModuleHandleA("kernelbase.dll")) {
		if (auto *p = reinterpret_cast<uint8_t *>(GetProcAddress(kb, exportName)))
			return p;
	}
	if (HMODULE k32 = GetModuleHandleA("kernel32.dll")) {
		if (auto *p = reinterpret_cast<uint8_t *>(GetProcAddress(k32, exportName)))
			return p;
	}
	return nullptr;
}

} // namespace

void InstallArizonaApiCaches()
{
	if (g_installed)
		return;
	if (!g_cfg.arizonaCpuOpt) {
		LogInfo("ArizonaApiCaches: disabled in ModernCore.ini");
		return;
	}
	if (!IsArizonaLauncherOnly())
		return;

	g_installed    = true;
	g_mainThreadId = GetCurrentThreadId();
	g_startTick    = GetTickCount();

	bool ldrOk = false;
	if (HMODULE ntdll = GetModuleHandleW(L"ntdll.dll")) {
		auto regFn = reinterpret_cast<LdrRegisterDllNotificationFn>(GetProcAddress(ntdll, "LdrRegisterDllNotification"));
		if (regFn && regFn(0, &OnDllNotify, nullptr, &g_ldrCookie) == 0)
			ldrOk = true;
	}

	uint8_t *fnMod = ResolveKernelApi("GetModuleHandleA");
	const bool modOk = fnMod && InstallHotpatch(fnMod, reinterpret_cast<const void *>(&HkGetModuleHandleA),
	                                            reinterpret_cast<void **>(&g_origGetModHandle));
	if (modOk) {
		LogInfo("ArizonaApiCaches: GetModuleHandleA cached on main thread (ttl=%u ms, ldrNotify=%d)",
		        static_cast<unsigned>(kCacheTtlMs), ldrOk ? 1 : 0);
	} else {
		g_origGetModHandle = nullptr;
		LogInfo("ArizonaApiCaches: GetModuleHandleA prologue mismatch - skipped");
	}

	uint8_t *fnAttr = ResolveKernelApi("GetFileAttributesA");
	const bool attrOk = fnAttr && InstallHotpatch(fnAttr, reinterpret_cast<const void *>(&HkGetFileAttributesA),
	                                              reinterpret_cast<void **>(&g_origGetFileAttr));
	if (!attrOk) g_origGetFileAttr = nullptr;

	uint8_t *fnModW = ResolveKernelApi("GetModuleHandleW");
	const bool modWOk = fnModW && InstallHotpatch(fnModW, reinterpret_cast<const void *>(&HkGetModuleHandleW),
	                                              reinterpret_cast<void **>(&g_origGetModHandleW));
	if (!modWOk) g_origGetModHandleW = nullptr;

	uint8_t *fnAttrW = ResolveKernelApi("GetFileAttributesW");
	const bool attrWOk = fnAttrW && InstallHotpatch(fnAttrW, reinterpret_cast<const void *>(&HkGetFileAttributesW),
	                                                reinterpret_cast<void **>(&g_origGetFileAttrW));
	if (!attrWOk) g_origGetFileAttrW = nullptr;

	bool asyncKeyOk = false;
	// Never globally inline-hook user32!GetKeyboardLayout: MSCTF.dll calls it internally during IME/layout
	// switches and enters infinite recursion (0xC00000FD stack overflow) if it observes a stale cached HKL.
	if (HMODULE u32 = GetModuleHandleW(L"user32.dll")) {
		if (auto *fnKey = reinterpret_cast<uint8_t *>(GetProcAddress(u32, "GetAsyncKeyState"))) {
			asyncKeyOk = InstallHotpatch(fnKey, reinterpret_cast<const void *>(&HkGetAsyncKeyState),
			                             reinterpret_cast<void **>(&g_origGetAsyncKey));
			if (!asyncKeyOk) g_origGetAsyncKey = nullptr;
		}
	}

	LogInfo("ArizonaApiCaches: ModA=%d ModW=%d AttrA=%d AttrW=%d AsyncKey=%d (ldrNotify=%d)",
	        modOk ? 1 : 0, modWOk ? 1 : 0, attrOk ? 1 : 0, attrWOk ? 1 : 0,
	        asyncKeyOk ? 1 : 0, ldrOk ? 1 : 0);
}

void NotifyArizonaApiNewFrame()
{
	if (g_origGetAsyncKey)
		InterlockedIncrement(&g_keyGen);
}

void NotifyArizonaApiKeyEvent()
{
	if (g_origGetAsyncKey)
		InterlockedIncrement(&g_keyGen);
}

} // namespace mc::sim
