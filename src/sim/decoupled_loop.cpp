// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "decoupled_loop.h"
#include "renderer_opt.h"
#include "subtick_engine.h"
#include "../core/config.h"
#include "../core/debug_session.h"
#include "../core/gta_addrs.h"
#include "../core/log.h"
#include "../core/patch.h"
#include "../core/samp_detect.h"
#include "../core/sentinel.h"
#include "../core/telemetry.h"
#include "../input/camera_1000hz.h"
#include "../input/raw_input_thread.h"

#include <algorithm>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

namespace mc::sim {

namespace {

using TimerUpdateFn = void(__cdecl *)();
TimerUpdateFn      g_origTimerUpdate = nullptr;
bool               g_sampFpsHooked     = false;
bool               g_sampSleepUnlocked = false;

bool MatchMasked(const uint8_t *p, const uint8_t *pat, const uint8_t *mask, size_t len)
{
	for (size_t i = 0; i < len; ++i) {
		if (mask[i] && p[i] != pat[i])
			return false;
	}
	return true;
}

bool UnlockSampSleepLimitersSeh(void *sampMod, int outHits[5])
{
	__try {
		const auto imgBase = reinterpret_cast<uintptr_t>(sampMod);
		const auto *dos = reinterpret_cast<const IMAGE_DOS_HEADER *>(imgBase);
		if (!dos || dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0 || dos->e_lfanew > 0x10000)
			return false;
		const auto *nt = reinterpret_cast<const IMAGE_NT_HEADERS *>(imgBase + static_cast<size_t>(dos->e_lfanew));
		if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.SizeOfImage < 0x1000u)
			return false;
		const uintptr_t imgEnd = imgBase + nt->OptionalHeader.SizeOfImage;

		// Exact machine-code signatures verified identical across SA-MP 0.3.7-R1, R2, R3-1, R4, R5-1, and 0.3.DL-R1.
		// Only the 4-byte IAT slot for Sleep (after FF 15) and short branch disp8 are wildcarded.
		static constexpr uint8_t kPatFl10[19]  = { 0x83,0xFE,0x0B,0x7D,0x00,0xBA,0x0A,0x00,0x00,0x00,0x2B,0xD6,0x52,0xFF,0x15,0,0,0,0 };
		static constexpr uint8_t kMskFl10[19]  = { 1,   1,   1,   1,   0,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   0,0,0,0 };
		static constexpr uint8_t kPatFl21[19]  = { 0x83,0xFE,0x16,0x7D,0x00,0xB9,0x15,0x00,0x00,0x00,0x2B,0xCE,0x51,0xFF,0x15,0,0,0,0 };
		static constexpr uint8_t kMskFl21[19]  = { 1,   1,   1,   1,   0,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   0,0,0,0 };
		static constexpr uint8_t kPatFlCst[22] = { 0xB8,0xE8,0x03,0x00,0x00,0x99,0xF7,0xFF,0x3B,0xF0,0x7D,0x00,0x2B,0xC6,0x48,0x50,0xFF,0x15,0,0,0,0 };
		static constexpr uint8_t kMskFlCst[22] = { 1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   0,   1,   1,   1,   1,   1,   1,   0,0,0,0 };
		static constexpr uint8_t kPatFlHlp[22] = { 0xB8,0xE8,0x03,0x00,0x00,0x99,0xF7,0xFE,0x3B,0xC8,0x7D,0x00,0x2B,0xC1,0x48,0x50,0xFF,0x15,0,0,0,0 };
		static constexpr uint8_t kMskFlHlp[22] = { 1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   1,   0,   1,   1,   1,   1,   1,   1,   0,0,0,0 };
		static constexpr uint8_t kPatWld1[15]  = { 0x6A,0x00,0xFF,0x15,0,0,0,0,0xBA,0x80,0x1A,0x56,0x00,0xFF,0xE2 };
		static constexpr uint8_t kMskWld1[15]  = { 1,   0,   1,   1,   0,0,0,0,1,   1,   1,   1,   1,   1,   1 };

		// Preserve `6A xx` (push imm8) on kPatWld1: crashes.asi / FPSControl / PreciseFrameRateLimiter toggle
		// Sleep(0/1) by writing 0x00/0x01 directly to +1 (imm8). Replacing only `call [Sleep]` (+2..+7) with
		// `lea esp, [esp+4]; nop; nop` balances the stack in 1 cycle without clobbering regs/flags.
		static constexpr uint8_t kNops[8]      = { 0x90,0x90,0x90,0x90,0x90,0x90,0x90,0x90 };
		static constexpr uint8_t kPop4Nop2[6]  = { 0x8D,0x64,0x24,0x04,0x90,0x90 };

		struct Sig { const uint8_t *pat; const uint8_t *msk; size_t len; size_t iatOff; size_t patchOff; const uint8_t *patch; size_t patchLen; };
		static constexpr Sig kSigs[5] = {
			{ kPatFl10,  kMskFl10,  sizeof(kPatFl10),  15u, 12u, kNops,     7u },
			{ kPatFl21,  kMskFl21,  sizeof(kPatFl21),  15u, 12u, kNops,     7u },
			{ kPatFlCst, kMskFlCst, sizeof(kPatFlCst), 18u, 15u, kNops,     7u },
			{ kPatFlHlp, kMskFlHlp, sizeof(kPatFlHlp), 18u, 15u, kNops,     7u },
			{ kPatWld1,  kMskWld1,  sizeof(kPatWld1),   4u,  2u, kPop4Nop2, 6u },
		};

		const IMAGE_SECTION_HEADER *secs = IMAGE_FIRST_SECTION(nt);
		const uint16_t numSecs = nt->FileHeader.NumberOfSections;
		for (uint16_t s = 0; s < numSecs; ++s) {
			if ((secs[s].Characteristics & (IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_CNT_CODE)) == 0u)
				continue;
			const size_t secSize = (secs[s].Misc.VirtualSize > 0u) ? secs[s].Misc.VirtualSize : secs[s].SizeOfRawData;
			if (secs[s].VirtualAddress == 0u || secSize < 32u ||
			    imgBase + secs[s].VirtualAddress + secSize > imgEnd)
				continue;
			const auto *base = reinterpret_cast<const uint8_t *>(imgBase + secs[s].VirtualAddress);
			for (size_t k = 0; k < 5u; ++k) {
				if (outHits[k] > 0 || secSize < kSigs[k].len)
					continue;
				const size_t limit = secSize - kSigs[k].len;
				for (size_t i = 0; i <= limit; ++i) {
					if (base[i] != kSigs[k].pat[0])
						continue;
					if (!MatchMasked(base + i, kSigs[k].pat, kSigs[k].msk, kSigs[k].len))
						continue;
					uint32_t iatSlot = 0u;
					memcpy(&iatSlot, base + i + kSigs[k].iatOff, 4u);
					if (iatSlot < imgBase || iatSlot + 4u > imgEnd)
						continue;
					if (PatchBytes(reinterpret_cast<uintptr_t>(base + i + kSigs[k].patchOff), nullptr,
					               kSigs[k].patch, kSigs[k].patchLen)) {
						outHits[k] = 1;
						break;
					}
				}
			}
		}
		return true;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return false;
	}
}

void UnlockSampSleepLimiters(void *sampMod)
{
	if (g_sampSleepUnlocked || !sampMod)
		return;
	g_sampSleepUnlocked = true;
	int hits[5] = {};
	UnlockSampSleepLimitersSeh(sampMod, hits);
	const int total = hits[0] + hits[1] + hits[2] + hits[3] + hits[4];
	if (total > 0) {
		LogInfo("SampFpsUnlock: unlocked samp.dll Sleep limiters (fl10=%d fl21=%d flCust=%d flHelp=%d wld1=%d)",
		        hits[0], hits[1], hits[2], hits[3], hits[4]);
	}
}
float             *g_sfFpsPtr        = nullptr;
HMODULE            g_sfScannedMod    = nullptr;
HMODULE            g_azVfScannedMod  = nullptr;
bool               g_azVfHooked      = false;
volatile uint32_t  g_azFrameMsBits   = 0;
uint32_t           g_sfProbeTick     = 0;

void __cdecl hkSampCmdFpsLimit(const char *arg)
{
	if (!arg) {
		SendSampChatInfo("-> ModernCore /fpslimit <0 = unlimited | 10-10000>");
		return;
	}
	while (*arg == ' ' || *arg == '\t') ++arg;
	if (*arg == '\0') {
		char buf[128]{};
		const uint32_t cur = GetMaxFps();
		if (cur == 0)
			_snprintf_s(buf, sizeof(buf), _TRUNCATE, "-> ModernCore FPS limit: unlimited (Sim: %u Hz)", g_cfg.simHz);
		else
			_snprintf_s(buf, sizeof(buf), _TRUNCATE, "-> ModernCore FPS limit: %u (Sim: %u Hz)", cur, g_cfg.simHz);
		SendSampChatInfo(buf);
		return;
	}

	char *end = nullptr;
	const unsigned long val = strtoul(arg, &end, 10);
	if (end == arg || (*end != '\0' && *end != ' ' && *end != '\t')) {
		SendSampChatInfo("-> ModernCore /fpslimit: valid amounts are 0 (unlimited) or 10-10000");
		return;
	}
	if (val != 0 && (val < 10ul || val > 10000ul)) {
		SendSampChatInfo("-> ModernCore /fpslimit: valid amounts are 0 (unlimited) or 10-10000");
		return;
	}

	SetMaxFps(static_cast<uint32_t>(val), true);
	char buf[128]{};
	if (val == 0)
		_snprintf_s(buf, sizeof(buf), _TRUNCATE, "-> ModernCore FPS limit: unlimited (Sim: %u Hz)", g_cfg.simHz);
	else
		_snprintf_s(buf, sizeof(buf), _TRUNCATE, "-> ModernCore FPS limit: %lu (Sim: %u Hz)", val, g_cfg.simHz);
	SendSampChatInfo(buf);
	LogInfo("SampFpsLimit: user set MaxFps=%lu (SimHz=%u)", val, g_cfg.simHz);
}

const uint8_t *FindMem(const uint8_t *hay, size_t hayLen, const void *needle, size_t nLen)
{
	if (!hay || !needle || nLen == 0 || hayLen < nLen) return nullptr;
	const auto *n = static_cast<const uint8_t *>(needle);
	for (size_t i = 0; i + nLen <= hayLen; ++i) {
		if (hay[i] == n[0] && memcmp(hay + i, n, nLen) == 0)
			return hay + i;
	}
	return nullptr;
}

using CreateWaitableTimerExWFn = HANDLE(WINAPI *)(LPSECURITY_ATTRIBUTES, LPCWSTR, DWORD, DWORD);
constexpr DWORD kCreateWaitableTimerHighRes = 0x00000002u;

bool IsGetFpsPrologue(const uint8_t *fn)
{
	if (fn[0] == 0xD9u && fn[1] == 0x41u && fn[2] == 0x08u && fn[3] == 0xC3u) return true; // fld dword ptr [ecx+8]; ret
	if (fn[0] == 0xF3u && fn[1] == 0x0Fu && fn[2] == 0x10u && fn[3] == 0x41u && fn[4] == 0x08u && fn[5] == 0xC3u) return true; // movss xmm0, [ecx+8]; ret
	if (fn[0] == 0x8Bu && fn[1] == 0x41u && fn[2] == 0x08u && fn[3] == 0xC3u) return true; // mov eax, [ecx+8]; ret
	return false;
}

bool TryHookSampfuncsFpsSeh(HMODULE hSf)
{
	__try {
		const auto *base = reinterpret_cast<const uint8_t *>(hSf);
		const auto *dos  = reinterpret_cast<const IMAGE_DOS_HEADER *>(base);
		if (!IsReadableRange(dos, sizeof(*dos)) || dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
		const auto *nt = reinterpret_cast<const IMAGE_NT_HEADERS *>(base + dos->e_lfanew);
		if (!IsReadableRange(nt, sizeof(*nt)) || nt->Signature != IMAGE_NT_SIGNATURE) return false;
		const size_t imgSize = nt->OptionalHeader.SizeOfImage;
		const IMAGE_SECTION_HEADER *secs = IMAGE_FIRST_SECTION(nt);
		const WORD nSecs = nt->FileHeader.NumberOfSections;

		const uintptr_t imgStart = reinterpret_cast<uintptr_t>(base);
		const uintptr_t imgEnd   = imgStart + imgSize;

		// Fast path for LTCG SAMPFUNCS builds (e.g. 5.4.1-final on 0.3.7-R1) where SFRender::UpdateFps writes
		// directly to global `&SFRender::m_fps` right after `sub eax, 240` ... `mulss xmmN, [0.25f]`:
		//   2D F0 00 00 00 ... F3 0F 59 <modrm> <va_0.25f> ; F3 0F 11 <modrm> <abs_mfps_va>
		static constexpr uint8_t kSubF0[5]   = { 0x2D, 0xF0, 0x00, 0x00, 0x00 };
		static constexpr uint8_t kNop8[8]    = { 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90 };
		static constexpr uint8_t kFstpPop[6] = { 0xDD, 0xD8, 0x90, 0x90, 0x90, 0x90 }; // fstp st(0); nop...
		for (WORD s = 0; s < nSecs; ++s) {
			if ((secs[s].Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0) continue;
			if (secs[s].VirtualAddress >= imgSize) continue;
			const size_t sz = (std::min)(static_cast<size_t>(secs[s].Misc.VirtualSize),
			                             static_cast<size_t>(imgSize - secs[s].VirtualAddress));
			const uint8_t *secBegin = base + secs[s].VirtualAddress;
			const uint8_t *secEnd   = secBegin + sz;
			if (sz == 0 || !IsReadableRange(secBegin, sz)) continue;
			const uint8_t *cur = secBegin;
			while (const uint8_t *hit = FindMem(cur, static_cast<size_t>(secEnd - cur), kSubF0, 5)) {
				const size_t win = (std::min)(static_cast<size_t>(secEnd - hit), static_cast<size_t>(192u));
				for (size_t off = 5u; off + 16u <= win; ++off) {
					const uint8_t *m = hit + off;
					if (m[0] == 0xF3u && m[1] == 0x0Fu && m[2] == 0x59u && (m[3] & 0xC7u) == 0x05u) {
						uint32_t cVa = 0u; memcpy(&cVa, m + 4, 4);
						if (cVa < imgStart || cVa + 4u > imgEnd) continue;
						float cVal = 0.0f; memcpy(&cVal, reinterpret_cast<const void *>(cVa), 4);
						if (cVal < 0.249f || cVal > 0.251f) continue;
						const uint8_t *w = m + 8;
						if (w[0] == 0xF3u && w[1] == 0x0Fu && w[2] == 0x11u && (w[3] & 0xC7u) == 0x05u) {
							uint32_t absVa = 0u; memcpy(&absVa, w + 4, 4);
							if (absVa >= imgStart && absVa + 4u <= imgEnd) {
								const bool patched = PatchBytes(reinterpret_cast<uintptr_t>(w), nullptr, kNop8, 8);
								g_sfFpsPtr = reinterpret_cast<float *>(static_cast<uintptr_t>(absVa));
								LogInfo("SampfuncsFps: synced global SFRender::m_fps at 0x%08X (nopWrite=%d)",
								        static_cast<unsigned>(absVa), patched ? 1 : 0);
								return true;
							}
						}
					}
				}
				cur = hit + 1;
			}
		}

		// Pass 0 searches non-exec sections (.rdata); Pass 1 also scans RWX packed sections (e.g. UPX0 in SAMPFUNCS 5.3/5.4 R1).
		const uint8_t *strPos = nullptr;
		for (int pass = 0; pass < 2 && !strPos; ++pass) {
			for (WORD s = 0; s < nSecs && !strPos; ++s) {
				const bool isExec = (secs[s].Characteristics & IMAGE_SCN_MEM_EXECUTE) != 0;
				if ((pass == 0 && isExec) || (pass == 1 && !isExec)) continue;
				if (secs[s].VirtualAddress >= imgSize) continue;
				const size_t sz = (std::min)(static_cast<size_t>(secs[s].Misc.VirtualSize),
				                             static_cast<size_t>(imgSize - secs[s].VirtualAddress));
				const uint8_t *p = base + secs[s].VirtualAddress;
				if (sz == 0 || !IsReadableRange(p, sz)) continue;
				strPos = FindMem(p, sz, "FPS \0", 5);
			}
		}
		if (!strPos) return false;

		const uint32_t strVa = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(strPos));
		uint8_t pushStr[5] = { 0x68 };
		memcpy(pushStr + 1, &strVa, 4);

		uintptr_t sfRenderVa = 0;
		for (WORD s = 0; s < nSecs && !sfRenderVa; ++s) {
			if ((secs[s].Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0) continue;
			if (secs[s].VirtualAddress >= imgSize) continue;
			const size_t sz = (std::min)(static_cast<size_t>(secs[s].Misc.VirtualSize),
			                             static_cast<size_t>(imgSize - secs[s].VirtualAddress));
			const uint8_t *secBegin = base + secs[s].VirtualAddress;
			const uint8_t *secEnd   = secBegin + sz;
			if (sz == 0 || !IsReadableRange(secBegin, sz)) continue;
			const uint8_t *cur = secBegin;
			while (const uint8_t *hit = FindMem(cur, static_cast<size_t>(secEnd - cur), pushStr, 5)) {
				for (size_t back = 10u; back <= 128u && hit >= secBegin + back; ++back) {
					const uint8_t *cand = hit - back;
					uintptr_t objVa = 0u, fnVa = 0u;
					if (cand[0] == 0xB9u && cand[5] == 0xE8u) {
						uint32_t va = 0u; int32_t rel = 0;
						memcpy(&va, cand + 1, 4); memcpy(&rel, cand + 6, 4);
						objVa = va;
						fnVa  = reinterpret_cast<uintptr_t>(cand + 10) + static_cast<intptr_t>(rel);
					} else if (back >= 11u && cand[0] == 0x8Bu && cand[1] == 0x0Du && cand[6] == 0xE8u) {
						uint32_t ptrVa = 0u; int32_t rel = 0;
						memcpy(&ptrVa, cand + 2, 4); memcpy(&rel, cand + 7, 4);
						if (ptrVa >= imgStart && ptrVa + 4u <= imgEnd) {
							uint32_t deref = 0u; memcpy(&deref, reinterpret_cast<const void *>(ptrVa), 4);
							if (deref >= 0x10000u && IsReadableRange(reinterpret_cast<const void *>(deref), 12u))
								objVa = deref;
						}
						fnVa = reinterpret_cast<uintptr_t>(cand + 11) + static_cast<intptr_t>(rel);
					} else {
						continue;
					}
					if (objVa < 0x10000u || fnVa < imgStart || fnVa + 6u > imgEnd) continue;
					if (cand[0] == 0xB9u && (objVa < imgStart || objVa + 12u > imgEnd)) continue;
					if (IsGetFpsPrologue(reinterpret_cast<const uint8_t *>(fnVa))) {
						sfRenderVa = objVa;
						break;
					}
				}
				if (sfRenderVa) break;
				cur = hit + 1;
			}
		}
		if (!sfRenderVa) return false;

		// Suppress SFRender::UpdateFps's 240ms Sim-rate overwrite (`sub eax, 0xF0` ... `movss [reg+8], xmmN` or `fstp [reg+8]`).
		bool patchedWrite = false;
		const uint32_t mfpsVa = static_cast<uint32_t>(sfRenderVa + 8u);
		for (WORD s = 0; s < nSecs && !patchedWrite; ++s) {
			if ((secs[s].Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0) continue;
			if (secs[s].VirtualAddress >= imgSize) continue;
			const size_t sz = (std::min)(static_cast<size_t>(secs[s].Misc.VirtualSize),
			                             static_cast<size_t>(imgSize - secs[s].VirtualAddress));
			const uint8_t *secBegin = base + secs[s].VirtualAddress;
			const uint8_t *secEnd   = secBegin + sz;
			if (sz == 0 || !IsReadableRange(secBegin, sz)) continue;
			const uint8_t *cur = secBegin;
			while (const uint8_t *hit = FindMem(cur, static_cast<size_t>(secEnd - cur), kSubF0, 5)) {
				const size_t win = (std::min)(static_cast<size_t>(secEnd - hit), static_cast<size_t>(192u));
				for (size_t off = 5u; off + 3u <= win; ++off) {
					const uint8_t *w = hit + off;
					// movss [eax/ecx/edx/ebx/esi/edi + 8], xmm0..xmm7 (e.g. R1 uses xmm0=0x47, R3-1 uses xmm1=0x4F)
					if (off + 5u <= win && w[0] == 0xF3u && w[1] == 0x0Fu && w[2] == 0x11u && w[4] == 0x08u) {
						const uint8_t rm = w[3] & 0xC7u;
						if (rm == 0x47u || rm == 0x46u || rm == 0x43u || rm == 0x41u || rm == 0x42u || rm == 0x40u) {
							if (PatchBytes(reinterpret_cast<uintptr_t>(w), nullptr, kNop8, 5)) {
								patchedWrite = true; break;
							}
						}
					}
					// movss [sfRenderVa + 8], xmmN
					if (off + 8u <= win && w[0] == 0xF3u && w[1] == 0x0Fu && w[2] == 0x11u && (w[3] & 0xC7u) == 0x05u) {
						uint32_t absVa = 0u; memcpy(&absVa, w + 4, 4);
						if (absVa == mfpsVa && PatchBytes(reinterpret_cast<uintptr_t>(w), nullptr, kNop8, 8)) {
							patchedWrite = true; break;
						}
					}
					// x87 fstp dword ptr [reg + 8] -> replace with `fstp st(0); nop` to preserve x87 stack depth
					if (w[0] == 0xD9u && (w[1] & 0xF8u) == 0x58u && (w[1] & 7u) != 4u && w[2] == 0x08u) {
						if (PatchBytes(reinterpret_cast<uintptr_t>(w), nullptr, kFstpPop, 3)) {
							patchedWrite = true; break;
						}
					}
					// x87 fstp dword ptr [sfRenderVa + 8]
					if (off + 6u <= win && w[0] == 0xD9u && w[1] == 0x1Du) {
						uint32_t absVa = 0u; memcpy(&absVa, w + 2, 4);
						if (absVa == mfpsVa && PatchBytes(reinterpret_cast<uintptr_t>(w), nullptr, kFstpPop, 6)) {
							patchedWrite = true; break;
						}
					}
				}
				if (patchedWrite) break;
				cur = hit + 1;
			}
		}

		g_sfFpsPtr = reinterpret_cast<float *>(sfRenderVa + 8u);
		LogInfo("SampfuncsFps: synced SFRender::m_fps at 0x%08X (nopWrite=%d)",
		        static_cast<unsigned>(sfRenderVa + 8u), patchedWrite ? 1 : 0);
		return true;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return false;
	}
}

bool TryHookArizonaVorbisFpsSeh(HMODULE hVf)
{
	__try {
		if (!GetProcAddress(hVf, "GetShowFps"))
			return false;
		const auto *base = reinterpret_cast<const uint8_t *>(hVf);
		const auto *dos  = reinterpret_cast<const IMAGE_DOS_HEADER *>(base);
		if (!IsReadableRange(dos, sizeof(*dos)) || dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
		const auto *nt = reinterpret_cast<const IMAGE_NT_HEADERS *>(base + dos->e_lfanew);
		if (!IsReadableRange(nt, sizeof(*nt)) || nt->Signature != IMAGE_NT_SIGNATURE) return false;
		const size_t imgSize = nt->OptionalHeader.SizeOfImage;
		const IMAGE_SECTION_HEADER *secs = IMAGE_FIRST_SECTION(nt);
		const WORD nSecs = nt->FileHeader.NumberOfSections;

		// Arizona vorbisFile.dll /fps metric (UPX-unpacked in RAM):
		//   D9 95 <disp32>  fst    dword ptr [ebp+disp32]   ; st(0) = avgDt_ms
		//   D9 05 <va1>     fld    dword ptr [1000.0f]
		//   DE F1           fdivrp st(1), st                ; st(0) = 1000.0f / avgDt_ms
		//   D9 05 <va2>     fld    dword ptr [10000.0f]
		//   DF F1           fcomip st, st(1)
		const uint8_t *hookSite = nullptr;
		for (WORD s = 0; s < nSecs && !hookSite; ++s) {
			if ((secs[s].Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0) continue;
			if (secs[s].VirtualAddress >= imgSize) continue;
			const size_t rawSz = (std::min)(static_cast<size_t>(secs[s].Misc.VirtualSize),
			                                static_cast<size_t>(imgSize - secs[s].VirtualAddress));
			// UPX0 merges .text (~6.5 MB) and .data (~45 MB); cap scan to first 16 MB of code.
			const size_t sz = (std::min)(rawSz, static_cast<size_t>(16u * 1024u * 1024u));
			const uint8_t *secBegin = base + secs[s].VirtualAddress;
			if (sz < 22u || !IsReadableRange(secBegin, sz)) continue;
			const uint8_t *cur = secBegin;
			const uint8_t *end = secBegin + sz - 22u;
			while (cur <= end) {
				const auto *cand = static_cast<const uint8_t *>(
					memchr(cur, 0xD9, static_cast<size_t>(end - cur + 1u)));
				if (!cand) break;
				if (cand[1] == 0x95u && cand[6] == 0xD9u && cand[7] == 0x05u &&
				    cand[12] == 0xDEu && cand[13] == 0xF1u &&
				    cand[14] == 0xD9u && cand[15] == 0x05u &&
				    cand[20] == 0xDFu && cand[21] == 0xF1u) {
					uint32_t va1 = 0u, va2 = 0u;
					memcpy(&va1, cand + 8, 4);
					memcpy(&va2, cand + 16, 4);
					if (IsReadableRange(reinterpret_cast<const void *>(static_cast<uintptr_t>(va1)), 4) &&
					    IsReadableRange(reinterpret_cast<const void *>(static_cast<uintptr_t>(va2)), 4)) {
						float f1 = 0.0f, f2 = 0.0f;
						memcpy(&f1, reinterpret_cast<const void *>(static_cast<uintptr_t>(va1)), 4);
						memcpy(&f2, reinterpret_cast<const void *>(static_cast<uintptr_t>(va2)), 4);
						if (f1 == 1000.0f && f2 == 10000.0f) {
							hookSite = cand;
							break;
						}
					}
				}
				cur = cand + 1;
			}
		}
		if (!hookSite) return false;

		auto *tramp = static_cast<uint8_t *>(
			VirtualAlloc(nullptr, 64u, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
		if (!tramp) return false;

		const uint32_t bitsAddr = static_cast<uint32_t>(
			reinterpret_cast<uintptr_t>(const_cast<uint32_t *>(&g_azFrameMsBits)));
		size_t pos = 0u;
		tramp[pos++] = 0x9Cu;                                 // pushfd
		tramp[pos++] = 0x83u; tramp[pos++] = 0x3Du;           // cmp dword ptr [g_azFrameMsBits], 0
		memcpy(tramp + pos, &bitsAddr, 4); pos += 4u;
		tramp[pos++] = 0x00u;
		tramp[pos++] = 0x74u; tramp[pos++] = 0x08u;           // jz +8 (skip override)
		tramp[pos++] = 0xDDu; tramp[pos++] = 0xD8u;           // fstp st(0)
		tramp[pos++] = 0xD9u; tramp[pos++] = 0x05u;           // fld dword ptr [g_azFrameMsBits]
		memcpy(tramp + pos, &bitsAddr, 4); pos += 4u;
		tramp[pos++] = 0x9Du;                                 // popfd
		memcpy(tramp + pos, hookSite, 6u); pos += 6u;         // fst dword ptr [ebp+disp32]
		tramp[pos++] = 0xE9u;                                 // jmp hookSite + 6
		const int32_t backRel = static_cast<int32_t>(
			reinterpret_cast<uintptr_t>(hookSite + 6u) - reinterpret_cast<uintptr_t>(tramp + pos + 4u));
		memcpy(tramp + pos, &backRel, 4); pos += 4u;

		DWORD oldProt = 0;
		VirtualProtect(tramp, 64u, PAGE_EXECUTE_READ, &oldProt);
		FlushInstructionCache(GetCurrentProcess(), tramp, pos);

		uint8_t patch[6] = { 0xE9u, 0, 0, 0, 0, 0x90u };
		const int32_t jmpRel = static_cast<int32_t>(
			reinterpret_cast<uintptr_t>(tramp) - reinterpret_cast<uintptr_t>(hookSite + 5u));
		memcpy(patch + 1, &jmpRel, 4);
		if (!PatchBytes(reinterpret_cast<uintptr_t>(hookSite), nullptr, patch, 6u)) {
			VirtualFree(tramp, 0, MEM_RELEASE);
			return false;
		}
		g_azVfHooked = true;
		LogInfo("ArizonaFps: synced vorbisFile.dll /fps metric at 0x%08X",
		        static_cast<unsigned>(reinterpret_cast<uintptr_t>(hookSite)));
		return true;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return false;
	}
}

void SyncExternalFpsCounters()
{
	if ((++g_sfProbeTick & 63u) == 1u) {
		if (!g_sfFpsPtr) {
			static uint32_t s_sfRetries = 0u;
			HMODULE hSf = GetModuleHandleA("SAMPFUNCS.asi");
			if (hSf && (hSf != g_sfScannedMod || s_sfRetries < 8u)) {
				if (hSf != g_sfScannedMod) { g_sfScannedMod = hSf; s_sfRetries = 0u; }
				++s_sfRetries;
				TryHookSampfuncsFpsSeh(hSf);
			}
		}
		if (!g_azVfHooked) {
			HMODULE hVf = GetModuleHandleA("vorbisFile.dll");
			if (hVf && hVf != g_azVfScannedMod) {
				g_azVfScannedMod = hVf;
				TryHookArizonaVorbisFpsSeh(hVf);
			}
		}
		if (!g_sampFpsHooked || !g_sampSleepUnlocked)
			DecoupledLoop::Instance().InstallSampFpsLimitHook();
	}
	TelemetrySnapshot ts{};
	TelemetryRead(ts);
	const bool decoupledActive = g_cfg.decoupledTick && SentinelLevel() >= DegradeLevel::kL4UniversalUltra;
	if (ts.renderFps > 0.5f) {
		if (decoupledActive) {
			*reinterpret_cast<float *>(gta::kTimerGameFps) = ts.renderFps;
			const float frameMs = 1000.0f / ts.renderFps;
			uint32_t bits = 0u;
			memcpy(&bits, &frameMs, 4);
			g_azFrameMsBits = bits;
		} else {
			g_azFrameMsBits = 0u;
		}
		if (g_sfFpsPtr)
			*g_sfFpsPtr = ts.renderFps;
	} else {
		g_azFrameMsBits = 0u;
	}
}

void __cdecl hkCTimerUpdate()
{
	if (g_cfg.decoupledTick && SentinelLevel() >= DegradeLevel::kL4UniversalUltra)
		DecoupledLoop::Instance().PaceBeforeTimerUpdate();
	mc::input::Camera1000Hz::Instance().NotifySimTickStarted();
	g_origTimerUpdate();
	SyncExternalFpsCounters();
}

} // namespace

DecoupledLoop &DecoupledLoop::Instance()
{
	static DecoupledLoop s_inst;
	return s_inst;
}

int64_t DecoupledLoop::QpcNow() const
{
	LARGE_INTEGER li{};
	QueryPerformanceCounter(&li);
	return li.QuadPart;
}

bool DecoupledLoop::Install()
{
	if (m_installed || !g_cfg.decoupledTick || !IsGta10US() ||
	    SentinelLevel() < DegradeLevel::kL4UniversalUltra) {
		return false;
	}

	LARGE_INTEGER freq{};
	QueryPerformanceFrequency(&freq);
	m_qpcFreq = (freq.QuadPart > 0) ? freq.QuadPart : 10000000LL;

	uint32_t hz = 0u, presentStride = 0u;
	ComputeSimPacing(g_cfg.simHz, GetMaxFps(), hz, presentStride);
	const uint32_t subRenderHz = GetSubtickRenderHz();
	const uint32_t periodHz    = (subRenderHz > 0u) ? subRenderHz : hz;
	m_targetPeriodQpc = (periodHz > 0u) ? (m_qpcFreq / static_cast<int64_t>(periodHz)) : (m_qpcFreq / 1000LL);
	m_nextTickQpc     = QpcNow();
	m_lastTickQpc     = m_nextTickQpc;
	m_fpsWindowQpc    = m_nextTickQpc;

	// Prefer Win10 1803+ high-resolution waitable timer (~0.5ms accuracy without global timeBeginPeriod jitter).
	if (HMODULE k32 = GetModuleHandleA("kernel32.dll")) {
		auto fn = reinterpret_cast<CreateWaitableTimerExWFn>(GetProcAddress(k32, "CreateWaitableTimerExW"));
		if (fn) {
			m_waitTimer = fn(nullptr, nullptr, kCreateWaitableTimerHighRes, TIMER_ALL_ACCESS);
		}
	}

	static constexpr uint8_t kExpTimerUpd[6] = { 0x8B, 0x0D, 0x28, 0xCB, 0xB7, 0x00 };
	if (!PatchTrampoline(gta::kTimerUpdate, 6, kExpTimerUpd, reinterpret_cast<void *>(&hkCTimerUpdate),
	                     reinterpret_cast<void **>(&g_origTimerUpdate))) {
		LogWarn("DecoupledLoop: CTimer::Update prologue mismatch -> staying coupled (L3)");
		Shutdown();
		return false;
	}

	// Unlock vanilla RsGlobal.maxFPS cap + menu frame limiter so GTA's Idle() sleep never fights our QPC pacer.
	uint32_t maxFps = 1000u;
	PatchBytes(gta::kRsGlobalMaxFps, nullptr, &maxFps, 4);
	uint8_t flOff = 0u;
	PatchBytes(gta::kPrefsFrameLimiter, nullptr, &flOff, 1);

	InstallSampFpsLimitHook();
	InstallSubtickEngine();
	m_installed = true;
	LogInfo("DecoupledLoop: installed (%u Hz Sim / Uncapped 1000+ Hz Render, hiResTimer=%d)",
	        hz, m_waitTimer ? 1 : 0);
	return true;
}

bool DecoupledLoop::InstallSampFpsLimitHook()
{
	if (g_sampFpsHooked && g_sampSleepUnlocked) return true;
	const SampInfo &si = ScanSampModule();
	if (!si.detected) return false;
	UnlockSampSleepLimiters(si.moduleHandle);
	if (g_sampFpsHooked) return true;
	const int hasChat = (si.pChatPtr && si.fnChatAddInfo) ? 1 : 0;
	if (si.fnCmdFpsLimit != 0) {
		uint8_t jmp[5] = { 0xE9 };
		const int32_t rel = static_cast<int32_t>(
			reinterpret_cast<intptr_t>(&hkSampCmdFpsLimit) - static_cast<intptr_t>(si.fnCmdFpsLimit + 5u));
		memcpy(jmp + 1, &rel, 4);
		if (!PatchBytes(si.fnCmdFpsLimit, nullptr, jmp, 5))
			return false;
		g_sampFpsHooked = true;
		LogInfo("SampFpsLimit: hooked /fpslimit at 0x%08X (chat=%d)",
		        static_cast<unsigned>(si.fnCmdFpsLimit), hasChat);
		return true;
	}
	if (RegisterSampCommand("fpslimit", &hkSampCmdFpsLimit)) {
		g_sampFpsHooked = true;
		LogInfo("SampFpsLimit: registered /fpslimit via CInput::AddCommand (chat=%d)", hasChat);
		return true;
	}
	return false;
}

void DecoupledLoop::Shutdown()
{
	ShutdownSubtickEngine();
	m_installed = false;
	if (m_waitTimer) {
		CloseHandle(static_cast<HANDLE>(m_waitTimer));
		m_waitTimer = nullptr;
	}
}

void DecoupledLoop::PaceBeforeTimerUpdate()
{
	// Keep vanilla frame limiter permanently unlocked on SimThread so neither sa-mp.cfg nor GTA Pause Menu
	// can ever throttle simulation below SimHz (even when user runs /fpslimit 30).
	*reinterpret_cast<volatile uint32_t *>(gta::kRsGlobalMaxFps) = 1000u;
	*reinterpret_cast<volatile uint8_t *>(gta::kPrefsFrameLimiter) = 0u;
	// Never count lightweight Cbug / 100Hz-floor RunSimOnlyIdle() subticks toward real world SIM Hz telemetry.
	if (IsInSimOnlyTick()) return;

	const uint32_t capFps = GetMaxFps();
	const uint32_t effCfgSimHz = (g_cfg.cameraInterp || (capFps > 0u && g_cfg.simHz > capFps)) ? g_cfg.simHz : 0u;
	uint32_t hz = 0u, presentStride = 0u;
	ComputeSimPacing(effCfgSimHz, capFps, hz, presentStride);
	// Never throttle ESC Pause Menu, login/fixed-camera screens, or open UI/cursor (chat/inventory/CEF/ImGui)
	// down to low SimHz (e.g. 20 Hz) — keep menus & custom cursors buttery smooth while focused!
	if (hz > 0u && presentStride == 0u && (capFps == 0u || capFps > hz) &&
	    mc::input::RawInputThread::Instance().IsGameFocused()) {
		static POINT   s_prevCurPt{};
		static bool    s_hasCurPt = false;
		static int64_t s_curBoostUntil = 0;
		const int64_t  nowUi = QpcNow();
		const bool     camRot     = mc::input::Camera1000Hz::Instance().LastSimTickRotated();
		const bool     camAllowed = mc::input::Camera1000Hz::Instance().LastSubTickAllowed();
		const bool     camIgnored = mc::input::Camera1000Hz::Instance().LastMouseIgnored();
		POINT curPt{};
		if (GetCursorPos(&curPt)) {
			RECT wr{};
			bool awayFromCenter = false;
			HWND fg = GetForegroundWindow();
			if (fg && GetWindowRect(fg, &wr)) {
				const LONG cx = (wr.left + wr.right) / 2;
				const LONG cy = (wr.top + wr.bottom) / 2;
				awayFromCenter = (abs(curPt.x - cx) > 32) || (abs(curPt.y - cy) > 32);
			}
			if (camRot || !awayFromCenter || (camAllowed && !camIgnored)) {
				s_curBoostUntil = 0;
			} else if (s_hasCurPt) {
				const LONG cdx = curPt.x - s_prevCurPt.x, cdy = curPt.y - s_prevCurPt.y;
				if (cdx * cdx + cdy * cdy >= 9)
					s_curBoostUntil = nowUi + m_qpcFreq / 2LL; // 500 ms SimHz boost while custom CEF/ImGui cursor moves
			}
			s_prevCurPt = curPt; s_hasCurPt = true;
		}
		uint8_t menuActive = 0u, padDisabled = 0u;
		SafeReadBytes(reinterpret_cast<const void *>(gta::kFrontEndMenuActive), &menuActive, 1);
		SafeReadBytes(reinterpret_cast<const void *>(0x00B73458u + 0x10Eu), &padDisabled, 1);
		CURSORINFO ci{}; ci.cbSize = sizeof(ci);
		const bool osCursor = (GetCursorInfo(&ci) != FALSE && (ci.flags & CURSOR_SHOWING) != 0 && ci.hCursor != nullptr);
		const bool cursorOn = osCursor || (nowUi < s_curBoostUntil);
		mc::input::Camera1000Hz::Instance().SetUiCursorActive(osCursor);
		const bool sampUi    = mc::SampIsUiActive();
		const bool replayOff = (menuActive != 0u) || cursorOn || sampUi || (padDisabled != 0u && hz < 100u) ||
		                       (g_cfg.cameraInterp && !camAllowed);
		if (replayOff) {
			const uint32_t monHz = GetDisplayRefreshHz();
			const uint32_t targetUiHz = (monHz >= 100u) ? ((monHz <= 240u) ? monHz : 240u) : 100u;
			const uint32_t uiHz = (capFps > 0u && capFps < targetUiHz) ? capFps : targetUiHz;
			if (uiHz > hz) hz = uiHz;
		}
	} else {
		CURSORINFO ci{}; ci.cbSize = sizeof(ci);
		const bool osCursor = (GetCursorInfo(&ci) != FALSE && (ci.flags & CURSOR_SHOWING) != 0 && ci.hCursor != nullptr);
		mc::input::Camera1000Hz::Instance().SetUiCursorActive(osCursor || mc::IsGtaInputLocked());
	}
	const uint32_t subRenderHz = GetSubtickRenderHz();
	const uint32_t periodHz    = (subRenderHz > 0u) ? subRenderHz : hz;
	m_targetPeriodQpc = (periodHz > 0u) ? (m_qpcFreq / static_cast<int64_t>(periodHz)) : (m_qpcFreq / 1000LL);

	const int64_t now = QpcNow();
	SetRendererOptWidePhase(false);
	const bool    subActive   = IsSubtickEngineActive();
	const int64_t subSleepQpc = ConsumeSubtickPaceSleepQpc();
	if (m_lastTickQpc > 0) {
		const int64_t elapsedQpc = now - m_lastTickQpc;
		const int64_t activeQpc  = (subSleepQpc > 0) ? ((elapsedQpc > subSleepQpc) ? (elapsedQpc - subSleepQpc) : 0LL) : elapsedQpc;
		const float workMs = static_cast<float>(static_cast<double>(activeQpc) * 1000.0 /
		                                        static_cast<double>(m_qpcFreq));
		if (workMs >= 0.0f && workMs < 100.0f) {
			m_simWorkMsAccum += workMs;
			++m_simWorkSamples;
		}
	}
	if (hz == 0u || subActive) {
		m_lastPaceMs  = (subActive && subSleepQpc > 0 && m_qpcFreq > 0)
			? static_cast<float>(static_cast<double>(subSleepQpc) * 1000.0 / static_cast<double>(m_qpcFreq))
			: 0.0f;
		m_lastTickQpc = now;
		m_nextTickQpc = now;
		++m_fpsTicks;
		const int64_t winElapsed = now - m_fpsWindowQpc;
		if (winElapsed >= m_qpcFreq / 2LL) {
			m_measuredSimHz = static_cast<float>(static_cast<double>(m_fpsTicks) * static_cast<double>(m_qpcFreq) /
			                                     static_cast<double>(winElapsed));
			if (m_simWorkSamples > 0) {
				m_measuredSimMs  = m_simWorkMsAccum / static_cast<float>(m_simWorkSamples);
				m_simWorkMsAccum = 0.0f;
				m_simWorkSamples = 0;
			}
			TelemetrySetSimMetrics(m_measuredSimHz, m_measuredSimMs);
			m_fpsWindowQpc = now;
			m_fpsTicks     = 0;
		}
		return;
	}
	if (m_nextTickQpc == 0) {
		m_nextTickQpc = now + m_targetPeriodQpc;
		m_lastTickQpc = now;
		m_lastPaceMs  = 0.0f;
		return;
	}

	// Anti-spiral-of-death: clamp catch-up backlog to 1 tick so spikes never trigger 0-sleep Sim bursts that starve Replays.
	const int64_t maxLag = m_targetPeriodQpc;
	if (now - m_nextTickQpc > maxLag)
		m_nextTickQpc = now;

	const int64_t spinMargin = m_qpcFreq / 6666LL; // ~150 us (cuts idle spin burn on 4-vCPU / ARM64 Prism)
	g_simInPaceSleep.store(true, std::memory_order_relaxed);
	while (true) {
		const int64_t cur = QpcNow();
		const int64_t rem = m_nextTickQpc - cur;
		if (rem <= 0)
			break;
		if (rem > spinMargin) {
			if (m_waitTimer) {
				LARGE_INTEGER due{};
				const int64_t wait100ns = ((rem - spinMargin) * 10000000LL) / m_qpcFreq;
				if (wait100ns > 1000LL) {
					due.QuadPart = -wait100ns;
					HANDLE hTimer = static_cast<HANDLE>(m_waitTimer);
					SetWaitableTimer(hTimer, &due, 0, nullptr, nullptr, FALSE);
					const DWORD wr = MsgWaitForMultipleObjects(1, &hTimer, FALSE, 15, QS_SENDMESSAGE);
					if (wr == WAIT_OBJECT_0 + 1) {
						MSG sm{};
						PeekMessageA(&sm, nullptr, 0, 0, PM_NOREMOVE | PM_QS_SENDMESSAGE);
					}
				} else {
					YieldProcessor();
				}
			} else {
				Sleep(1);
			}
		} else {
			YieldProcessor();
		}
	}

	const int64_t tickNow = QpcNow();
	g_simInPaceSleep.store(false, std::memory_order_relaxed);
	m_lastPaceMs  = (m_qpcFreq > 0 && tickNow > now)
		? static_cast<float>(static_cast<double>(tickNow - now) * 1000.0 / static_cast<double>(m_qpcFreq))
		: 0.0f;
	m_lastTickQpc = tickNow;
	m_nextTickQpc += m_targetPeriodQpc;

	// Bresenham integer-ms tracking (exact 0% drift over 24+ hours for 60/90/100 Hz).
	m_bresAccum = (m_bresAccum + 1000u) % hz;

	++m_fpsTicks;
	const int64_t winElapsed = tickNow - m_fpsWindowQpc;
	if (winElapsed >= m_qpcFreq / 2LL) {
		m_measuredSimHz = static_cast<float>(static_cast<double>(m_fpsTicks) * static_cast<double>(m_qpcFreq) /
		                                     static_cast<double>(winElapsed));
		if (m_simWorkSamples > 0) {
			m_measuredSimMs  = m_simWorkMsAccum / static_cast<float>(m_simWorkSamples);
			m_simWorkMsAccum = 0.0f;
			m_simWorkSamples = 0;
		}
		TelemetrySetSimMetrics(m_measuredSimHz, m_measuredSimMs);
		m_fpsWindowQpc = tickNow;
		m_fpsTicks     = 0;
	}
}

} // namespace mc::sim
