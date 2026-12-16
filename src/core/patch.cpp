// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "patch.h"
#include "config.h"
#include "gta_addrs.h"
#include "log.h"

#include <atomic>
#include <ctype.h>
#include <stdio.h>
#include <string.h>

namespace mc {

namespace {

constexpr DWORD kMsVcSetThreadName = 0x406D1388u;

using RaiseExceptionFn = void(WINAPI *)(DWORD, DWORD, DWORD, const ULONG_PTR *);
RaiseExceptionFn g_origRaiseException = nullptr;

LONG WINAPI ModloaderExcGuardVeh(EXCEPTION_POINTERS *ep)
{
	if (ep && ep->ExceptionRecord &&
	    ep->ExceptionRecord->ExceptionCode == kMsVcSetThreadName &&
	    !IsDebuggerPresent()) {
		return EXCEPTION_CONTINUE_EXECUTION;
	}
	return EXCEPTION_CONTINUE_SEARCH;
}

void WINAPI hkRaiseException(DWORD code, DWORD flags, DWORD nArgs, const ULONG_PTR *args)
{
	if (code == kMsVcSetThreadName && !IsDebuggerPresent())
		return;
	g_origRaiseException(code, flags, nArgs, args);
}

int32_t Rel32(uintptr_t from, uintptr_t to)
{
	return static_cast<int32_t>(to - (from + 5u));
}

bool HasHotpatchPad(const uint8_t *target)
{
	if (!target || target[0] != 0x8B || target[1] != 0xFF)
		return false;
	if (!IsReadableRange(target - 5, 7))
		return false;
	for (int i = -5; i < 0; ++i) {
		if (target[i] != 0x90 && target[i] != 0xCC)
			return false;
	}
	return true;
}

bool ApplyHotpatch(uint8_t *target, void *hook, void **origTrampoline)
{
	if (origTrampoline)
		*origTrampoline = target + 2;
	uint8_t patch[7];
	patch[0] = 0xE9;
	const int32_t rel = static_cast<int32_t>(
		reinterpret_cast<uintptr_t>(hook) - reinterpret_cast<uintptr_t>(target));
	memcpy(patch + 1, &rel, 4);
	patch[5] = 0xEB;
	patch[6] = 0xF9;
	if (!PatchBytes(reinterpret_cast<uintptr_t>(target - 5), nullptr, patch, 7)) {
		if (origTrampoline) *origTrampoline = nullptr;
		return false;
	}
	return true;
}

size_t MatchInlinePrologueLen(const uint8_t *p)
{
	if (p[0] == 0x8B && p[1] == 0xFF &&
	    ((p[2] == 0x55 && p[3] == 0x8B && p[4] == 0xEC) ||
	     (p[2] == 0x53 && p[3] == 0x8B && p[4] == 0xDC)))
		return 5;
	if (p[0] == 0xB8)
		return 5;
	if (p[0] == 0x6A && (p[2] == 0xB8 || p[2] == 0x68))
		return 7;
	if (p[0] == 0x55 && p[1] == 0x8B && p[2] == 0xEC) {
		if (p[3] == 0x83 && (p[4] == 0xEC || p[4] == 0xE4))
			return 6;
		if (p[3] == 0x6A)
			return 5;
		if (p[3] >= 0x50 && p[3] <= 0x57 && p[4] >= 0x50 && p[4] <= 0x57)
			return 5;
	}
	return 0;
}

bool InstallPrologueTrampoline(uint8_t *target, size_t copyLen, void *hook, void **origTrampoline)
{
	auto *tramp = reinterpret_cast<uint8_t *>(
		VirtualAlloc(nullptr, 32, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
	if (!tramp)
		return false;
	memcpy(tramp, target, copyLen);
	tramp[copyLen] = 0xE9;
	const int32_t backRel = Rel32(reinterpret_cast<uintptr_t>(tramp + copyLen),
	                              reinterpret_cast<uintptr_t>(target + copyLen));
	memcpy(tramp + copyLen + 1, &backRel, 4);
	FlushInstructionCache(GetCurrentProcess(), tramp, copyLen + 5);
	if (origTrampoline)
		*origTrampoline = tramp;

	uint8_t patch[16];
	memset(patch, 0x90, copyLen);
	patch[0] = 0xE9;
	const int32_t rel = Rel32(reinterpret_cast<uintptr_t>(target), reinterpret_cast<uintptr_t>(hook));
	memcpy(patch + 1, &rel, 4);
	if (!PatchBytes(reinterpret_cast<uintptr_t>(target), nullptr, patch, copyLen)) {
		VirtualFree(tramp, 0, MEM_RELEASE);
		if (origTrampoline) *origTrampoline = nullptr;
		return false;
	}
	return true;
}

} // namespace

bool IsReadableRange(const void *addr, size_t size)
{
	if (!addr || !size)
		return false;
	uintptr_t cur = reinterpret_cast<uintptr_t>(addr);
	const uintptr_t end = cur + size;
	if (end < cur)
		return false;
	while (cur < end) {
		MEMORY_BASIC_INFORMATION mbi{};
		if (!VirtualQuery(reinterpret_cast<LPCVOID>(cur), &mbi, sizeof(mbi)))
			return false;
		if (mbi.State != MEM_COMMIT || (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)))
			return false;
		const uintptr_t next = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
		if (next <= cur)
			return false;
		cur = next;
	}
	return true;
}

namespace {

bool SafeReadBytesSeh(const void *src, void *dst, size_t size)
{
	__try {
		memcpy(dst, src, size);
		return true;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return false;
	}
}

} // namespace

bool SafeReadBytes(const void *src, void *dst, size_t size)
{
	if (!src || !dst || !size || !IsReadableRange(src, size))
		return false;
	ScopedSehProbe probe;
	return SafeReadBytesSeh(src, dst, size);
}

bool PatchBytes(uintptr_t addr, const void *expect, const void *data, size_t n)
{
	if (!addr || !data || !n)
		return false;
	__try {
		if (expect && (!IsReadableRange(reinterpret_cast<void *>(addr), n) ||
		               memcmp(reinterpret_cast<void *>(addr), expect, n) != 0)) {
			return false;
		}
		DWORD oldProt = 0;
		if (!VirtualProtect(reinterpret_cast<void *>(addr), n, PAGE_EXECUTE_READWRITE, &oldProt))
			return false;
		if (n == 4 && (addr & 3u) == 0) {
			LONG v = 0;
			memcpy(&v, data, 4);
			InterlockedExchange(reinterpret_cast<volatile LONG *>(addr), v);
		} else {
			memcpy(reinterpret_cast<void *>(addr), data, n);
		}
		VirtualProtect(reinterpret_cast<void *>(addr), n, oldProt, &oldProt);
		FlushInstructionCache(GetCurrentProcess(), reinterpret_cast<void *>(addr), n);
		return true;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return false;
	}
}

bool PatchIat(HMODULE mod, const char *dll, const char *fn, void *hook, void **orig)
{
	if (!mod || !dll || !fn || !hook)
		return false;
	__try {
		auto *base = reinterpret_cast<uint8_t *>(mod);
		auto *dos  = reinterpret_cast<IMAGE_DOS_HEADER *>(base);
		if (!IsReadableRange(dos, sizeof(*dos)) || dos->e_magic != IMAGE_DOS_SIGNATURE)
			return false;
		auto *nt = reinterpret_cast<IMAGE_NT_HEADERS *>(base + dos->e_lfanew);
		if (!IsReadableRange(nt, sizeof(*nt)) || nt->Signature != IMAGE_NT_SIGNATURE)
			return false;
		const auto &dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
		if (!dir.VirtualAddress)
			return false;

		for (auto *imp = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR *>(base + dir.VirtualAddress);
		     IsReadableRange(imp, sizeof(*imp)) && imp->Name; ++imp) {
			const char *modName = reinterpret_cast<const char *>(base + imp->Name);
			if (!IsReadableRange(modName, 1) || _stricmp(modName, dll) != 0)
				continue;
			auto *oft = reinterpret_cast<IMAGE_THUNK_DATA *>(
				base + (imp->OriginalFirstThunk ? imp->OriginalFirstThunk : imp->FirstThunk));
			auto *ft = reinterpret_cast<IMAGE_THUNK_DATA *>(base + imp->FirstThunk);
			for (; IsReadableRange(oft, sizeof(*oft)) && IsReadableRange(ft, sizeof(*ft)) &&
			       oft->u1.AddressOfData; ++oft, ++ft) {
				if (IMAGE_SNAP_BY_ORDINAL(oft->u1.Ordinal))
					continue;
				auto *ibn = reinterpret_cast<IMAGE_IMPORT_BY_NAME *>(base + oft->u1.AddressOfData);
				if (!IsReadableRange(ibn, sizeof(*ibn)) || strcmp(reinterpret_cast<char *>(ibn->Name), fn) != 0)
					continue;
				if (orig)
					*orig = reinterpret_cast<void *>(ft->u1.Function);
				return PatchBytes(reinterpret_cast<uintptr_t>(&ft->u1.Function), nullptr, &hook, sizeof(hook));
			}
		}
		return false;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return false;
	}
}

void *ResolveExportRaw(HMODULE mod, const char *exportName)
{
	if (!mod || !exportName)
		return nullptr;
	// RtlFindExportedRoutineByName bypasses Windows shim GetProcAddress redirections.
	using RtlFindExportFn = void *(NTAPI *)(void *, const char *);
	if (HMODULE ntdll = GetModuleHandleA("ntdll.dll")) {
		auto fn = reinterpret_cast<RtlFindExportFn>(GetProcAddress(ntdll, "RtlFindExportedRoutineByName"));
		if (fn) {
			if (void *p = fn(mod, exportName))
				return p;
		}
	}
	return reinterpret_cast<void *>(GetProcAddress(mod, exportName));
}

bool GetModuleImageRange(HMODULE mod, uintptr_t &startOut, uintptr_t &endOut)
{
	if (!mod)
		return false;
	__try {
		auto *base = reinterpret_cast<const uint8_t *>(mod);
		auto *dos  = reinterpret_cast<const IMAGE_DOS_HEADER *>(base);
		if (!IsReadableRange(dos, sizeof(*dos)) || dos->e_magic != IMAGE_DOS_SIGNATURE)
			return false;
		auto *nt = reinterpret_cast<const IMAGE_NT_HEADERS *>(base + dos->e_lfanew);
		if (!IsReadableRange(nt, sizeof(*nt)) || nt->Signature != IMAGE_NT_SIGNATURE)
			return false;
		startOut = reinterpret_cast<uintptr_t>(base);
		endOut   = startOut + nt->OptionalHeader.SizeOfImage;
		return true;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return false;
	}
}

bool PatchInlineJump5(void *targetFn, void *hook, void **origTrampoline)
{
	auto *target = reinterpret_cast<uint8_t *>(targetFn);
	if (!target || !hook || !IsReadableRange(target, 12))
		return false;

	// Already hotpatched (EB F9 + E9 rel32 at p-5): chain cleanly onto existing detour.
	if (target[0] == 0xEB && target[1] == 0xF9 && IsReadableRange(target - 5, 5) && target[-5] == 0xE9) {
		int32_t oldRel = 0;
		memcpy(&oldRel, target - 4, 4);
		void *oldTarget = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(target) + static_cast<intptr_t>(oldRel));
		if (origTrampoline)
			*origTrampoline = oldTarget;
		const int32_t newRel = static_cast<int32_t>(
			reinterpret_cast<uintptr_t>(hook) - reinterpret_cast<uintptr_t>(target));
		if (!PatchBytes(reinterpret_cast<uintptr_t>(target - 4), nullptr, &newRel, 4)) {
			if (origTrampoline) *origTrampoline = nullptr;
			return false;
		}
		return true;
	}

	// Already detoured (E9 rel32 at p): chain cleanly onto existing detour.
	if (target[0] == 0xE9) {
		int32_t oldRel = 0;
		memcpy(&oldRel, target + 1, 4);
		void *oldTarget = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(target + 5) + static_cast<intptr_t>(oldRel));
		if (origTrampoline)
			*origTrampoline = oldTarget;
		const int32_t rel = Rel32(reinterpret_cast<uintptr_t>(target), reinterpret_cast<uintptr_t>(hook));
		if (!PatchBytes(reinterpret_cast<uintptr_t>(target + 1), nullptr, &rel, 4)) {
			if (origTrampoline) *origTrampoline = nullptr;
			return false;
		}
		return true;
	}

	// Direct jmp [mem32] import thunk.
	if (target[0] == 0xFF && target[1] == 0x25) {
		void **slot = nullptr;
		memcpy(&slot, target + 2, 4);
		if (!slot || !IsReadableRange(slot, sizeof(void *)) || !*slot)
			return false;
		if (origTrampoline)
			*origTrampoline = *slot;
		uint8_t jmp[6] = { 0xE9, 0, 0, 0, 0, 0x90 };
		const int32_t rel = Rel32(reinterpret_cast<uintptr_t>(target), reinterpret_cast<uintptr_t>(hook));
		memcpy(jmp + 1, &rel, 4);
		if (!PatchBytes(reinterpret_cast<uintptr_t>(target), nullptr, jmp, 6)) {
			if (origTrampoline) *origTrampoline = nullptr;
			return false;
		}
		return true;
	}

	// Prefer a 5-byte E9 prologue trampoline jumping to target+5 instead of 2-byte Win32 hotpatch (EB F9 -> target+2):
	// if SAMPFUNCS/MinHook/another ASI later overwrites target[0..4] with E9 rel32, target+2 lands mid-displacement and crashes.
	const size_t copyLen = MatchInlinePrologueLen(target);
	if (copyLen >= 5)
		return InstallPrologueTrampoline(target, copyLen, hook, origTrampoline);
	if (HasHotpatchPad(target))
		return ApplyHotpatch(target, hook, origTrampoline);
	return false;
}

bool PatchBottomInlineJump(void *targetFn, void *hook, void **origTrampoline)
{
	auto *target = reinterpret_cast<uint8_t *>(targetFn);
	if (!target || !hook || !IsReadableRange(target, 12))
		return false;

	// If another mod already installed a Win32 hotpatch (EB F9), its trampoline resumes at target+2.
	// Hooking at target+2 places our bottom handler cleanly below that mod in the call chain.
	if (target[0] == 0xEB && target[1] == 0xF9 && IsReadableRange(target - 5, 5) && target[-5] == 0xE9) {
		target += 2;
	} else if (target[0] == 0xE9 || target[0] == 0xEB) {
		return false;
	}

	// Never emit 2-byte Win32 hotpatch (EB F9) on d3d9!Reset/Present: MinHook, kthook, and memwrapper
	// fail or emit broken trampolines when chaining onto EB F9, whereas a standard 5-byte E9 chains cleanly.
	const size_t copyLen = MatchInlinePrologueLen(target);
	if (copyLen < 5)
		return false;
	return InstallPrologueTrampoline(target, copyLen, hook, origTrampoline);
}

bool IsExecutableCodeAddr(uintptr_t addr)
{
	if (addr < 0x10000u) return false;
	MEMORY_BASIC_INFORMATION mbi{};
	if (VirtualQuery(reinterpret_cast<LPCVOID>(addr), &mbi, sizeof(mbi)) == 0) return false;
	if (mbi.State != MEM_COMMIT) return false;
	const DWORD p = mbi.Protect & 0xFFu;
	return (p == PAGE_EXECUTE || p == PAGE_EXECUTE_READ || p == PAGE_EXECUTE_READWRITE || p == PAGE_EXECUTE_WRITECOPY);
}

bool ValidateJumpChainExecutable(void *entry, uintptr_t *outBadAddr)
{
	uintptr_t cur = reinterpret_cast<uintptr_t>(entry);
	for (int hop = 0; hop < 8 && cur; ++hop) {
		if (!IsExecutableCodeAddr(cur) || !IsReadableRange(reinterpret_cast<const void *>(cur), 6)) {
			if (outBadAddr) *outBadAddr = cur;
			return false;
		}
		const auto *p = reinterpret_cast<const uint8_t *>(cur);
		if (p[0] == 0xEB) {
			cur = static_cast<uintptr_t>(static_cast<intptr_t>(cur + 2) + static_cast<int8_t>(p[1]));
		} else if (p[0] == 0xE9) {
			int32_t rel = 0; memcpy(&rel, p + 1, 4);
			cur = static_cast<uintptr_t>(static_cast<intptr_t>(cur + 5) + rel);
		} else if (p[0] == 0xFF && p[1] == 0x25) {
			uintptr_t ptr = 0; memcpy(&ptr, p + 2, 4);
			if (!IsReadableRange(reinterpret_cast<const void *>(ptr), 4)) {
				if (outBadAddr) *outBadAddr = ptr;
				return false;
			}
			memcpy(&cur, reinterpret_cast<const void *>(ptr), 4);
		} else if (p[0] == 0x68 && p[5] == 0xC3) {
			memcpy(&cur, p + 1, 4);
		} else {
			return true;
		}
	}
	return true;
}

bool PatchTrampoline(uintptr_t addr, size_t copyLen, const uint8_t *expect, void *hook, void **origTrampoline)
{
	if (!addr || copyLen < 5 || copyLen > 16 || !hook)
		return false;
	auto *target = reinterpret_cast<uint8_t *>(addr);
	if (!IsReadableRange(target, copyLen))
		return false;

	// If another mod already placed a detour at addr (E9 rel32, EB F9 hotpatch, push+ret, or jmp [mem32]),
	// chain cleanly onto its target so both mods coexist.
	if (target[0] == 0xE9) {
		int32_t oldRel = 0;
		memcpy(&oldRel, target + 1, 4);
		if (origTrampoline)
			*origTrampoline = reinterpret_cast<void *>(addr + 5u + static_cast<intptr_t>(oldRel));
		uint8_t jmp[5] = { 0xE9 };
		const int32_t rel = Rel32(addr, reinterpret_cast<uintptr_t>(hook));
		memcpy(jmp + 1, &rel, 4);
		return PatchBytes(addr, nullptr, jmp, 5);
	}
	if (target[0] == 0xEB && target[1] == 0xF9 && IsReadableRange(target - 5, 5) && target[-5] == 0xE9) {
		int32_t oldRel = 0;
		memcpy(&oldRel, target - 4, 4);
		const uintptr_t oldTgt = addr + static_cast<intptr_t>(oldRel);
		if (IsExecutableCodeAddr(oldTgt)) {
			if (origTrampoline) *origTrampoline = reinterpret_cast<void *>(oldTgt);
			uint8_t jmp[5] = { 0xE9 };
			const int32_t rel = Rel32(addr - 5u, reinterpret_cast<uintptr_t>(hook));
			memcpy(jmp + 1, &rel, 4);
			return PatchBytes(addr - 5u, nullptr, jmp, 5);
		}
	}
	if (copyLen >= 6 && target[0] == 0x68 && target[5] == 0xC3) {
		uintptr_t oldTgt = 0;
		memcpy(&oldTgt, target + 1, 4);
		if (IsExecutableCodeAddr(oldTgt)) {
			if (origTrampoline) *origTrampoline = reinterpret_cast<void *>(oldTgt);
			uint8_t jmp[6] = { 0xE9, 0, 0, 0, 0, 0x90 };
			const int32_t rel = Rel32(addr, reinterpret_cast<uintptr_t>(hook));
			memcpy(jmp + 1, &rel, 4);
			return PatchBytes(addr, nullptr, jmp, 6);
		}
	}
	if (copyLen >= 6 && target[0] == 0xFF && target[1] == 0x25) {
		uintptr_t slotAddr = 0, oldTgt = 0;
		memcpy(&slotAddr, target + 2, 4);
		if (IsReadableRange(reinterpret_cast<const void *>(slotAddr), 4) &&
		    SafeReadBytes(reinterpret_cast<const void *>(slotAddr), &oldTgt, 4) &&
		    IsExecutableCodeAddr(oldTgt)) {
			if (origTrampoline) *origTrampoline = reinterpret_cast<void *>(oldTgt);
			uint8_t jmp[6] = { 0xE9, 0, 0, 0, 0, 0x90 };
			const int32_t rel = Rel32(addr, reinterpret_cast<uintptr_t>(hook));
			memcpy(jmp + 1, &rel, 4);
			return PatchBytes(addr, nullptr, jmp, 6);
		}
	}

	if (expect && memcmp(target, expect, copyLen) != 0)
		return false;

	auto *tramp = reinterpret_cast<uint8_t *>(
		VirtualAlloc(nullptr, 32, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
	if (!tramp)
		return false;
	memcpy(tramp, target, copyLen);
	tramp[copyLen] = 0xE9;
	const int32_t backRel = Rel32(reinterpret_cast<uintptr_t>(tramp + copyLen), addr + copyLen);
	memcpy(tramp + copyLen + 1, &backRel, 4);
	FlushInstructionCache(GetCurrentProcess(), tramp, copyLen + 5);
	if (origTrampoline)
		*origTrampoline = tramp;

	uint8_t patch[16];
	memset(patch, 0x90, copyLen);
	patch[0] = 0xE9;
	const int32_t rel = Rel32(addr, reinterpret_cast<uintptr_t>(hook));
	memcpy(patch + 1, &rel, 4);
	if (!PatchBytes(addr, expect, patch, copyLen)) {
		VirtualFree(tramp, 0, MEM_RELEASE);
		if (origTrampoline) *origTrampoline = nullptr;
		return false;
	}
	return true;
}

bool PatchExportJump5(HMODULE mod, const char *exportName, void *hook, void **origTrampoline)
{
	return PatchInlineJump5(ResolveExportRaw(mod, exportName), hook, origTrampoline);
}

bool IsGta10US()
{
	static int8_t s_cached = -1;
	if (s_cached >= 0)
		return s_cached != 0;
	uint16_t a = 0, b = 0;
	const bool ok = (SafeReadBytes(reinterpret_cast<const void *>(gta::kExeCheckA), &a, 2) && a == gta::kExeCheckVal) ||
	                (SafeReadBytes(reinterpret_cast<const void *>(gta::kExeCheckB), &b, 2) && b == gta::kExeCheckVal);
	s_cached = ok ? 1 : 0;
	return ok;
}

bool IsProcessLAA()
{
	HMODULE exe = GetModuleHandleA(nullptr);
	if (!exe)
		return false;
	auto *base = reinterpret_cast<const uint8_t *>(exe);
	auto *dos  = reinterpret_cast<const IMAGE_DOS_HEADER *>(base);
	if (!IsReadableRange(dos, sizeof(*dos)) || dos->e_magic != IMAGE_DOS_SIGNATURE)
		return false;
	auto *nt = reinterpret_cast<const IMAGE_NT_HEADERS *>(base + dos->e_lfanew);
	if (!IsReadableRange(nt, sizeof(*nt)) || nt->Signature != IMAGE_NT_SIGNATURE)
		return false;
	return (nt->FileHeader.Characteristics & IMAGE_FILE_LARGE_ADDRESS_AWARE) != 0;
}

bool HasLocalD3D9Dll()
{
	char exePath[MAX_PATH] = {};
	if (GetModuleFileNameA(nullptr, exePath, MAX_PATH) == 0)
		return false;
	if (char *sl = strrchr(exePath, '\\'))
		*sl = '\0';
	char d3dPath[MAX_PATH] = {};
	_snprintf_s(d3dPath, sizeof(d3dPath), _TRUNCATE, "%s\\d3d9.dll", exePath);
	return GetFileAttributesA(d3dPath) != INVALID_FILE_ATTRIBUTES;
}

bool IsSystemModulePath(HMODULE mod)
{
	if (!mod)
		return false;
	wchar_t modPath[MAX_PATH] = {};
	wchar_t sysDir[MAX_PATH]  = {};
	wchar_t wowDir[MAX_PATH]  = {};
	if (GetModuleFileNameW(mod, modPath, MAX_PATH) == 0)
		return false;
	GetSystemDirectoryW(sysDir, MAX_PATH);
	GetSystemWow64DirectoryW(wowDir, MAX_PATH);

	auto startsWithDir = [&](const wchar_t *dir) -> bool {
		const size_t n = wcslen(dir);
		return n > 0 && _wcsnicmp(modPath, dir, n) == 0 &&
		       (modPath[n] == L'\\' || modPath[n] == L'/');
	};
	return startsWithDir(sysDir) || startsWithDir(wowDir);
}

ModelInfoTable ProbeModelInfoTable()
{
	ModelInfoTable t{};
	t.ptrs  = reinterpret_cast<void **>(gta::kModelInfoPtrsDefault);
	t.count = 20000;

	void **livePtrs = nullptr;
	if (SafeReadBytes(reinterpret_cast<const void *>(gta::kModelInfoPtrLoadImm), &livePtrs, 4) &&
	    IsReadableRange(livePtrs, 64)) {
		t.ptrs = livePtrs;
	}
	uint8_t op = 0;
	if (SafeReadBytes(reinterpret_cast<const void *>(gta::kModelInfoMovzxOp), &op, 1))
		t.uint16Index = (op == 0xB7u);

	uint16_t cmpOp = 0;
	int32_t  cnt   = 0;
	if (SafeReadBytes(reinterpret_cast<const void *>(gta::kModelInfoCountCmpOp), &cmpOp, 2) &&
	    cmpOp == 0xF981u &&
	    SafeReadBytes(reinterpret_cast<const void *>(gta::kModelInfoCountImm), &cnt, 4) &&
	    cnt >= 1000 && cnt <= 524288) {
		t.count = cnt;
	} else if (t.ptrs != reinterpret_cast<void **>(gta::kModelInfoPtrsDefault)) {
		t.count = 65535;
	}
	return t;
}

void InstallModloaderExceptionGuard()
{
	AddVectoredExceptionHandler(1, ModloaderExcGuardVeh);
	if (HMODULE kb = GetModuleHandleA("kernelbase.dll")) {
		PatchExportJump5(kb, "RaiseException", reinterpret_cast<void *>(&hkRaiseException),
		                 reinterpret_cast<void **>(&g_origRaiseException));
	}
}

namespace {

constexpr uint8_t kRxPipePrologue[11] = {
	0xA1, 0x24, 0x7B, 0xC9, 0x00,       // mov eax, dword ptr [0x00C97B24] (RwEngineInstance)
	0x8B, 0x0D, 0x60, 0xBC, 0xC9, 0x00  // mov ecx, dword ptr [0x00C9BC60] (RxPipelineGlobalsOffset)
};
uintptr_t g_rxPipeResumeAddr = gta::kRxPipelineCreateResume;
bool      g_rxPipeGuardOn    = false;

__declspec(naked) void HkRxPipelineCreateGuard()
{
	__asm {
		mov  eax, dword ptr ds:[0x00C97B24]
		test eax, eax
		jz   ret_null
		mov  ecx, dword ptr ds:[0x00C9BC60]
		test ecx, ecx
		jz   ret_null
		cmp  dword ptr [ecx + eax], 0
		jz   ret_null
		cmp  dword ptr [eax + 0x144], 0
		jz   ret_null
		jmp  dword ptr [g_rxPipeResumeAddr]
	ret_null:
		xor  eax, eax
		ret
	}
}

} // namespace

void InstallRxPipelineInitGuard()
{
	if (g_rxPipeGuardOn || !IsGta10US()) return;
	uint8_t cur[11]{};
	if (!SafeReadBytes(reinterpret_cast<const void *>(gta::kRxPipelineCreate), cur, sizeof(cur)))
		return;
	if (memcmp(cur, kRxPipePrologue, sizeof(kRxPipePrologue)) != 0)
		return;
	uint8_t jmp[5]{ 0xE9 };
	const int32_t rel = static_cast<int32_t>(
		reinterpret_cast<uintptr_t>(&HkRxPipelineCreateGuard) - (gta::kRxPipelineCreate + 5u));
	memcpy(jmp + 1, &rel, 4);
	if (PatchBytes(gta::kRxPipelineCreate, kRxPipePrologue, jmp, 5))
		g_rxPipeGuardOn = true;
}

void ShutdownRxPipelineInitGuard()
{
	if (!g_rxPipeGuardOn) return;
	uint8_t cur = 0;
	if (SafeReadBytes(reinterpret_cast<const void *>(gta::kRxPipelineCreate), &cur, 1) && cur == 0xE9u)
		PatchBytes(gta::kRxPipelineCreate, nullptr, kRxPipePrologue, 5);
	g_rxPipeGuardOn = false;
}

namespace {

using LoadLibraryExWFn = HMODULE(WINAPI *)(LPCWSTR, HANDLE, DWORD);
LoadLibraryExWFn  g_origLoadLibraryExW = nullptr;
std::atomic<bool> g_supersededGuardOn{ false };

bool IsSupersededPluginFilename(LPCWSTR path, char *outBase, size_t outCap)
{
	if (reinterpret_cast<uintptr_t>(path) < 0x10000u || !path[0]) return false;
	const wchar_t *base = path;
	for (const wchar_t *p = path; *p; ++p) {
		if (*p == L'\\' || *p == L'/') base = p + 1;
	}
	char lower[128]{};
	size_t n = 0;
	for (const wchar_t *p = base; *p && n + 1 < sizeof(lower); ++p) {
		const unsigned ch = static_cast<unsigned>(*p);
		lower[n++] = (ch < 128u) ? static_cast<char>(tolower(static_cast<int>(ch))) : '?';
	}
	lower[n] = '\0';
	const char *dot = strrchr(lower, '.');
	if (dot && strcmp(dot, ".asi") != 0 && strcmp(dot, ".dll") != 0)
		return false;
	if (strstr(lower, "modernfpsboost") == nullptr &&
	    strstr(lower, "moderndisplay") == nullptr &&
	    strstr(lower, "moderntick") == nullptr) {
		return false;
	}
	if (outBase && outCap > 0) {
		size_t k = 0;
		for (const wchar_t *p = base; *p && k + 1 < outCap; ++p) {
			const unsigned ch = static_cast<unsigned>(*p);
			outBase[k++] = (ch >= 0x20u && ch < 127u) ? static_cast<char>(ch) : '?';
		}
		outBase[k] = '\0';
	}
	return true;
}

HMODULE WINAPI hkLoadLibraryExW(LPCWSTR lpLibFileName, HANDLE hFile, DWORD dwFlags)
{
	constexpr DWORD kDataFlags =
		LOAD_LIBRARY_AS_DATAFILE | LOAD_LIBRARY_AS_DATAFILE_EXCLUSIVE | LOAD_LIBRARY_AS_IMAGE_RESOURCE;
	if (g_supersededGuardOn.load(std::memory_order_acquire) && (dwFlags & kDataFlags) == 0u) {
		char baseName[128]{};
		if (IsSupersededPluginFilename(lpLibFileName, baseName, sizeof(baseName))) {
			LogInfo("CompatGuard: skipped '%s' (already built into ModernCore)", baseName);
			SetLastError(ERROR_DLL_INIT_FAILED);
			return nullptr;
		}
	}
	return g_origLoadLibraryExW ? g_origLoadLibraryExW(lpLibFileName, hFile, dwFlags) : nullptr;
}

} // namespace

void InstallSupersededPluginGuard()
{
	if (g_origLoadLibraryExW) {
		g_supersededGuardOn.store(true, std::memory_order_release);
		return;
	}
	if (HMODULE kb = GetModuleHandleA("kernelbase.dll")) {
		if (PatchExportJump5(kb, "LoadLibraryExW", reinterpret_cast<void *>(&hkLoadLibraryExW),
		                     reinterpret_cast<void **>(&g_origLoadLibraryExW))) {
			g_supersededGuardOn.store(true, std::memory_order_release);
		}
	}
}

void ShutdownSupersededPluginGuard()
{
	g_supersededGuardOn.store(false, std::memory_order_release);
}

void InvalidateRwVertexCache(bool includeFvf)
{
	if (!IsGta10US()) return;
	*reinterpret_cast<uint32_t *>(gta::kRwD3D9LastVertexDecl) = 0xFFFFFFFFu;
	if (includeFvf)
		*reinterpret_cast<uint32_t *>(gta::kRwD3D9LastFvf) = 0xFFFFFFFFu;
}

} // namespace mc
