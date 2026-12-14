// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "samp_detect.h"
#include "config.h"
#include "log.h"
#include "patch.h"

#include <algorithm>
#include <atomic>
#include <string.h>
#include <windows.h>

namespace mc {

namespace {

SampInfo g_samp{};
HMODULE  g_scannedMod = nullptr;

struct SampSyncOffsets {
	const char *name;
	DWORD       entryPoint;
	DWORD       netGame;
	DWORD       input;
	DWORD       game;
	DWORD       dialog;
	DWORD       scoreboard;
	DWORD       getPlayerPool;
	DWORD       getLocalPlayer;
	DWORD       localProcess;
	int         netStateOff;
	int         netConnectedVal;
	int         cursorModeOff;
	int         gamePedOff;
};

// Verified SA-MP / azmp.dll offsets (matching ModernTick; Arizona/Rodina/Amazing/Radmir use 0.3.7-R3-1).
constexpr SampSyncOffsets kSyncVersions[] = {
	{ "0.3.7-R1",   0x31DF13u, 0x21A0F8u, 0x21A0E8u, 0x21A10Cu, 0x21A0B8u, 0x21A0B4u, 0x1160u, 0x1A30u, 0x7280u, 0x3BD, 14, 0x55, 0x08 },
	{ "0.3.7-R2",   0x3195DDu, 0x21A100u, 0x21A0F0u, 0x21A114u, 0x21A0C0u, 0x21A0BCu, 0x0000u, 0x0000u, 0x0000u, 0x3B9, 14, 0x55, 0x08 },
	{ "0.3.7-R3-1", 0x0CC4D0u, 0x26E8DCu, 0x26E8CCu, 0x26E8F4u, 0x26E898u, 0x26E894u, 0x1160u, 0x1A30u, 0x7270u, 0x3CD,  5, 0x61, 0x08 },
	{ "0.3.7-R4",   0x0CBCB0u, 0x26EA0Cu, 0x26E9FCu, 0x26EA24u, 0x26E9C8u, 0x26E9C4u, 0x0000u, 0x0000u, 0x0000u, 0x3CD,  5, 0x61, 0x08 },
	{ "0.3.7-R4-2", 0x0CBCD0u, 0x26EA0Cu, 0x26E9FCu, 0x26EA24u, 0x26E9C8u, 0x26E9C4u, 0x0000u, 0x0000u, 0x0000u, 0x3CD,  5, 0x61, 0x08 },
	{ "0.3.7-R5-1", 0x0CBC90u, 0x26EB94u, 0x26EB84u, 0x26EBACu, 0x26EB50u, 0x26EB4Cu, 0x1170u, 0x1A40u, 0x74C0u, 0x3CD,  5, 0x61, 0x08 },
	{ "0.3.DL-R1",  0x0FDB60u, 0x2ACA24u, 0x2ACA14u, 0x2ACA3Cu, 0x2AC9E0u, 0x2AC9DCu, 0x1170u, 0x1A80u, 0x72D0u, 0x3CD,  5, 0x61, 0x08 },
};

HMODULE                g_syncMod      = nullptr;
const uint8_t         *g_syncBase     = nullptr;
const SampSyncOffsets *g_syncVer      = nullptr;
DWORD                  g_syncLastChk  = 0;
uint32_t               g_drunkOff     = 0;
bool                   g_drunkScanned = false;
int32_t                g_lastDrunk    = 0;
double                 g_drunkFrac    = 0.0;
int64_t                g_lastDrunkQpc = 0;
int64_t                g_drunkQpcFreq = 0;

void EnsureSyncVersionResolved()
{
	if (g_syncVer) return;
	const DWORD now = GetTickCount();
	if (g_syncLastChk != 0 && (now - g_syncLastChk) < 500u) return;
	g_syncLastChk = now;

	const char *modName = "samp.dll";
	HMODULE mod = GetModuleHandleA(modName);
	if (!mod) {
		modName = "azmp.dll";
		mod = GetModuleHandleA(modName);
	}
	if (!mod || mod == g_syncMod) return;
	g_syncMod = mod;

	__try {
		const auto *base = reinterpret_cast<const uint8_t *>(mod);
		const auto *dos  = reinterpret_cast<const IMAGE_DOS_HEADER *>(base);
		if (dos->e_magic != IMAGE_DOS_SIGNATURE) return;
		const auto *nt = reinterpret_cast<const IMAGE_NT_HEADERS *>(base + dos->e_lfanew);
		if (nt->Signature != IMAGE_NT_SIGNATURE) return;
		const DWORD ep = nt->OptionalHeader.AddressOfEntryPoint;
		for (const auto &v : kSyncVersions) {
			if (v.entryPoint == ep) {
				g_syncBase = base;
				g_syncVer  = &v;
				LogInfo("SampSync: %s detected via %s (directSync=%d)", v.name, modName, v.localProcess ? 1 : 0);
				return;
			}
		}
	} __except (EXCEPTION_EXECUTE_HANDLER) {
	}
}

struct RegCmdSlot {
	char name[32];
	void (__cdecl *handler)(const char *);
	bool registered;
};
RegCmdSlot g_regCmds[8]{};
int        g_regCmdCount = 0;
void      *g_regInputObj = nullptr;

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

struct PeImage {
	const uint8_t              *base    = nullptr;
	size_t                      imgSize = 0;
	const IMAGE_SECTION_HEADER *secs    = nullptr;
	WORD                        nSecs   = 0;
};

bool ParsePe(HMODULE mod, PeImage &out)
{
	const auto *base = reinterpret_cast<const uint8_t *>(mod);
	const auto *dos  = reinterpret_cast<const IMAGE_DOS_HEADER *>(base);
	if (!IsReadableRange(dos, sizeof(*dos)) || dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
	const auto *nt = reinterpret_cast<const IMAGE_NT_HEADERS *>(base + dos->e_lfanew);
	if (!IsReadableRange(nt, sizeof(*nt)) || nt->Signature != IMAGE_NT_SIGNATURE) return false;
	out.base    = base;
	out.imgSize = nt->OptionalHeader.SizeOfImage;
	out.secs    = IMAGE_FIRST_SECTION(nt);
	out.nSecs   = nt->FileHeader.NumberOfSections;
	return out.imgSize > 0x1000u && out.nSecs > 0;
}

bool InImage(const PeImage &pe, uintptr_t addr)
{
	const uintptr_t b = reinterpret_cast<uintptr_t>(pe.base);
	return addr >= b && addr < b + pe.imgSize;
}

const uint8_t *FindInSections(const PeImage &pe, const void *needle, size_t nLen, bool execOnly)
{
	for (WORD s = 0; s < pe.nSecs; ++s) {
		if (execOnly && (pe.secs[s].Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0) continue;
		if (pe.secs[s].VirtualAddress >= pe.imgSize) continue;
		const size_t sz = (std::min)(static_cast<size_t>(pe.secs[s].Misc.VirtualSize),
		                             static_cast<size_t>(pe.imgSize - pe.secs[s].VirtualAddress));
		const uint8_t *p = pe.base + pe.secs[s].VirtualAddress;
		if (sz == 0 || !IsReadableRange(p, sz)) continue;
		if (const uint8_t *hit = FindMem(p, sz, needle, nLen))
			return hit;
	}
	return nullptr;
}

// Compute safe >=5-byte x86 prologue patch length for common MSVC function starts.
size_t MeasureSimplePrologue(const uint8_t *fn, uint8_t outPrologue[8])
{
	if (!IsReadableRange(fn, 12)) return 0;
	// Pattern A: 83 EC imm8 (3B) + 53 56 57 (3B) = 6B  (CLabel::Draw)
	if (fn[0] == 0x83 && fn[1] == 0xEC && (fn[3] >= 0x50 && fn[3] <= 0x57) &&
	    (fn[4] >= 0x50 && fn[4] <= 0x57) && (fn[5] >= 0x50 && fn[5] <= 0x57)) {
		memcpy(outPrologue, fn, 6);
		return 6;
	}
	// Pattern B: 81 EC imm32 (6B)  (CPlayerTags::DrawLabel)
	if (fn[0] == 0x81 && fn[1] == 0xEC) {
		memcpy(outPrologue, fn, 6);
		return 6;
	}
	// Pattern C: 55 8B EC 83 EC imm8 (6B) or 55 8B EC 81 EC imm32 (9B -> take 6B? no, 83 EC is 3B -> total 6B)
	if (fn[0] == 0x55 && fn[1] == 0x8B && fn[2] == 0xEC && fn[3] == 0x83 && fn[4] == 0xEC) {
		memcpy(outPrologue, fn, 6);
		return 6;
	}
	// Pattern D: 53 55 56 57 8B ?? (6B)
	if ((fn[0] >= 0x50 && fn[0] <= 0x57) && (fn[1] >= 0x50 && fn[1] <= 0x57) &&
	    (fn[2] >= 0x50 && fn[2] <= 0x57) && (fn[3] >= 0x50 && fn[3] <= 0x57) && fn[4] == 0x8B) {
		memcpy(outPrologue, fn, 6);
		return 6;
	}
	return 0;
}

bool ValidateSpriteBegin(const uint8_t *fn, uint8_t expectedOff)
{
	// mov eax, [ecx+off]; test eax, eax; jz +8; mov ecx, [eax]; push 10h; push eax; call [ecx+20h]; ret
	static constexpr uint8_t kTail[11] = { 0x85, 0xC0, 0x74, 0x08, 0x8B, 0x08, 0x6A, 0x10, 0x50, 0xFF, 0x51 };
	if (!IsReadableRange(fn, 16)) return false;
	return fn[0] == 0x8B && fn[1] == 0x41 && fn[2] == expectedOff &&
	       memcmp(fn + 3, kTail, sizeof(kTail)) == 0 && fn[14] == 0x20 && fn[15] == 0xC3;
}

bool ValidateSpriteEnd(const uint8_t *fn, uint8_t expectedOff)
{
	// mov eax, [ecx+off]; test eax, eax; jz +6; mov ecx, [eax]; push eax; call [ecx+2Ch]; ret
	static constexpr uint8_t kTail[9] = { 0x85, 0xC0, 0x74, 0x06, 0x8B, 0x08, 0x50, 0xFF, 0x51 };
	if (!IsReadableRange(fn, 14)) return false;
	return fn[0] == 0x8B && fn[1] == 0x41 && fn[2] == expectedOff &&
	       memcmp(fn + 3, kTail, sizeof(kTail)) == 0 && fn[12] == 0x2C && fn[13] == 0xC3;
}

bool HasRetImm16(const uint8_t *fn, size_t maxScan, uint16_t retBytes)
{
	if (!IsReadableRange(fn, maxScan)) return false;
	const uint8_t pat[3] = { 0xC2, static_cast<uint8_t>(retBytes & 0xFFu), static_cast<uint8_t>(retBytes >> 8) };
	return FindMem(fn, maxScan, pat, 3) != nullptr;
}

void ScanCommandsAndChat(const PeImage &pe, SampInfo &info)
{
	auto scanCmdString = [&](const char *cmdName, size_t cmdLen, bool recordAsFpsLimit) {
		const uint8_t *strPos = FindInSections(pe, cmdName, cmdLen, false);
		if (!strPos) return;
		const uint32_t strVa = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(strPos));
		uint8_t pushStr[5] = { 0x68 };
		memcpy(pushStr + 1, &strVa, 4);

		for (WORD s = 0; s < pe.nSecs && !info.fnInputAddCmd; ++s) {
			if ((pe.secs[s].Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0) continue;
			if (pe.secs[s].VirtualAddress >= pe.imgSize) continue;
			const size_t sz = (std::min)(static_cast<size_t>(pe.secs[s].Misc.VirtualSize),
			                             static_cast<size_t>(pe.imgSize - pe.secs[s].VirtualAddress));
			const uint8_t *secBegin = pe.base + pe.secs[s].VirtualAddress;
			const uint8_t *secEnd   = secBegin + sz;
			if (sz == 0 || !IsReadableRange(secBegin, sz)) continue;
			const uint8_t *cur = secBegin;
			while (const uint8_t *hit = FindMem(cur, static_cast<size_t>(secEnd - cur), pushStr, 5)) {
				// Pattern: mov ecx, [g_pInput] (8B 0D imm32); push handler (68 imm32); push name (68 imm32); call AddCommand (E8 rel32)
				if (hit >= secBegin + 11 && hit[-11] == 0x8B && hit[-10] == 0x0D &&
				    hit[-5] == 0x68 && hit + 10 <= secEnd && hit[5] == 0xE8) {
					uint32_t cand = 0, inpVa = 0;
					memcpy(&cand, hit - 4, 4);
					memcpy(&inpVa, hit - 9, 4);
					int32_t rel = 0;
					memcpy(&rel, hit + 6, 4);
					const uintptr_t addCmd = reinterpret_cast<uintptr_t>(hit + 10) + static_cast<intptr_t>(rel);
					if (InImage(pe, cand) && InImage(pe, inpVa) && InImage(pe, addCmd)) {
						if (recordAsFpsLimit) info.fnCmdFpsLimit = cand;
						info.fnInputAddCmd = addCmd;
						info.pInputPtr     = reinterpret_cast<void **>(static_cast<uintptr_t>(inpVa));
						break;
					}
				}
				cur = hit + 1;
			}
		}
	};

	scanCmdString("fpslimit\0", 9, true);
	if (!info.fnInputAddCmd)
		scanCmdString("pagesize\0", 9, false);

	if (const uint8_t *fmtPos = FindInSections(pe, "-> Frame Limiter: %u", 20, false)) {
		const uint32_t fmtVa = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(fmtPos));
		uint8_t pushFmt[5] = { 0x68 };
		memcpy(pushFmt + 1, &fmtVa, 4);

		auto scanChatInRange = [&](const uint8_t *begin, const uint8_t *end) {
			const uint8_t *cur = begin;
			while (!info.fnChatAddInfo) {
				const uint8_t *fh = FindMem(cur, static_cast<size_t>(end - cur), pushFmt, 5);
				if (!fh) break;
				cur = fh + 1;
				if (fh + 11 > end || fh[5] != 0x50 || fh[6] != 0xE8) continue;
				int32_t rel = 0;
				memcpy(&rel, fh + 7, 4);
				const uintptr_t chatFn = reinterpret_cast<uintptr_t>(fh + 11) + static_cast<intptr_t>(rel);
				if (!InImage(pe, chatFn)) continue;
				// Match mov eax, [g_pChat] (A1 imm32) or mov ecx/eax, [g_pChat] (8B 0D/05 imm32),
				// allowing 0..2 intervening push-arg bytes (e.g. `push esi` in azmp.dll).
				for (size_t back = 0; back <= 2u && !info.pChatPtr; ++back) {
					if (fh >= begin + 6u + back && fh[-6 - static_cast<ptrdiff_t>(back)] == 0xA1) {
						uint32_t chatVa = 0;
						memcpy(&chatVa, fh - 5 - static_cast<ptrdiff_t>(back), 4);
						if (InImage(pe, chatVa)) info.pChatPtr = reinterpret_cast<void **>(static_cast<uintptr_t>(chatVa));
					} else if (fh >= begin + 7u + back && fh[-7 - static_cast<ptrdiff_t>(back)] == 0x8B &&
					           (fh[-6 - static_cast<ptrdiff_t>(back)] == 0x0D || fh[-6 - static_cast<ptrdiff_t>(back)] == 0x05)) {
						uint32_t chatVa = 0;
						memcpy(&chatVa, fh - 5 - static_cast<ptrdiff_t>(back), 4);
						if (InImage(pe, chatVa)) info.pChatPtr = reinterpret_cast<void **>(static_cast<uintptr_t>(chatVa));
					}
				}
				if (info.pChatPtr) info.fnChatAddInfo = chatFn;
			}
		};

		if (info.fnCmdFpsLimit) {
			const auto *fnBytes = reinterpret_cast<const uint8_t *>(info.fnCmdFpsLimit);
			if (IsReadableRange(fnBytes, 256))
				scanChatInRange(fnBytes, fnBytes + 256);
		}
		for (WORD s = 0; s < pe.nSecs && !info.fnChatAddInfo; ++s) {
			if ((pe.secs[s].Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0) continue;
			if (pe.secs[s].VirtualAddress >= pe.imgSize) continue;
			const size_t sz = (std::min)(static_cast<size_t>(pe.secs[s].Misc.VirtualSize),
			                             static_cast<size_t>(pe.imgSize - pe.secs[s].VirtualAddress));
			const uint8_t *secBegin = pe.base + pe.secs[s].VirtualAddress;
			if (sz == 0 || !IsReadableRange(secBegin, sz)) continue;
			scanChatInRange(secBegin, secBegin + sz);
		}
	}
}

void ScanLabelHooks(const PeImage &pe, SampInfo &info)
{
	// Find CLabelPool::Draw by structural signature:
	//   add reg, 0xE800 (2048 * 29 = offset of m_bNotEmpty) followed within 24 bytes by 0x00000800 (2048).
	// Inside CLabelPool::Draw, resolve the E8 call targets to CLabel::Begin, CLabel::Draw, and CLabel::End,
	// and validate every target's exact machine-code structure.
	const uint32_t kNotEmptyOff = 0x0000E800u;
	const uint32_t kMaxLabels   = 0x00000800u;

	for (WORD s = 0; s < pe.nSecs && !info.hasLabelHooks; ++s) {
		if ((pe.secs[s].Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0) continue;
		if (pe.secs[s].VirtualAddress >= pe.imgSize) continue;
		const size_t sz = (std::min)(static_cast<size_t>(pe.secs[s].Misc.VirtualSize),
		                             static_cast<size_t>(pe.imgSize - pe.secs[s].VirtualAddress));
		const uint8_t *secBegin = pe.base + pe.secs[s].VirtualAddress;
		const uint8_t *secEnd   = secBegin + sz;
		if (sz < 0x100 || !IsReadableRange(secBegin, sz)) continue;

		const uint8_t *cur = secBegin;
		while (const uint8_t *hit = FindMem(cur, static_cast<size_t>(secEnd - cur), &kNotEmptyOff, 4)) {
			cur = hit + 4;
			if (hit < secBegin + 32 || hit + 0x260 > secEnd) continue;
			// Confirm add reg, 0xE800 (81 C0..C7 00 E8 00 00) AND 0x800 loop count within +24 bytes.
			if (hit[-2] != 0x81 || (hit[-1] < 0xC0 || hit[-1] > 0xC7)) continue;
			if (!FindMem(hit + 4, 24, &kMaxLabels, 4)) continue;

			uintptr_t foundBegin = 0, foundEnd = 0, foundDraw = 0;
			const uint8_t *scanStart = hit - 32;
			const uint8_t *scanEnd   = hit + 0x250;
			for (const uint8_t *p = scanStart; p + 5 <= scanEnd; ++p) {
				if (*p != 0xE8) continue;
				int32_t rel = 0;
				memcpy(&rel, p + 1, 4);
				const uintptr_t tgt = reinterpret_cast<uintptr_t>(p + 5) + static_cast<intptr_t>(rel);
				if (!InImage(pe, tgt)) continue;
				const auto *fn = reinterpret_cast<const uint8_t *>(tgt);
				if (!foundBegin && ValidateSpriteBegin(fn, 0x04)) {
					foundBegin = tgt;
				} else if (!foundEnd && ValidateSpriteEnd(fn, 0x04)) {
					foundEnd = tgt;
				} else if (!foundDraw && foundBegin && tgt > foundBegin && tgt < foundBegin + 0x40) {
					uint8_t prol[8]{};
					const size_t plen = MeasureSimplePrologue(fn, prol);
					if (plen >= 5 && HasRetImm16(fn, 0x200, 0x0014u)) {
						foundDraw = tgt;
						memcpy(info.labelDrawPrologue, prol, plen);
						info.labelDrawPatchLen = plen;
					}
				}
			}

			if (foundBegin && foundEnd && foundDraw) {
				info.fnLabelBegin  = foundBegin;
				info.fnLabelEnd    = foundEnd;
				info.fnLabelDraw   = foundDraw;
				info.hasLabelHooks = true;
				break;
			}
		}
	}
}

void ScanNameTagHooks(const PeImage &pe, SampInfo &info)
{
	// Find CPlayerTags::DrawLabel via push "%s (%d)" -> following call E8 target -> validated with
	// CPlayerTags::BeginLabel/EndLabel (sprite at [ecx+8]) and ret 0x18 (6 stack args).
	const uint8_t *fmtPos = FindInSections(pe, "%s (%d)\0", 8, false);
	if (!fmtPos) return;
	const uint32_t fmtVa = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(fmtPos));
	uint8_t pushFmt[5] = { 0x68 };
	memcpy(pushFmt + 1, &fmtVa, 4);

	for (WORD s = 0; s < pe.nSecs && !info.hasNameTagHooks; ++s) {
		if ((pe.secs[s].Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0) continue;
		if (pe.secs[s].VirtualAddress >= pe.imgSize) continue;
		const size_t sz = (std::min)(static_cast<size_t>(pe.secs[s].Misc.VirtualSize),
		                             static_cast<size_t>(pe.imgSize - pe.secs[s].VirtualAddress));
		const uint8_t *secBegin = pe.base + pe.secs[s].VirtualAddress;
		const uint8_t *secEnd   = secBegin + sz;
		if (sz < 0x100 || !IsReadableRange(secBegin, sz)) continue;

		const uint8_t *hit = FindMem(secBegin, sz, pushFmt, 5);
		if (!hit || hit + 0xC0 > secEnd) continue;

		uintptr_t foundBegin = 0, foundEnd = 0, foundDraw = 0;
		for (const uint8_t *p = hit; p + 5 <= hit + 0xB0; ++p) {
			if (*p != 0xE8) continue;
			int32_t rel = 0;
			memcpy(&rel, p + 1, 4);
			const uintptr_t tgt = reinterpret_cast<uintptr_t>(p + 5) + static_cast<intptr_t>(rel);
			if (!InImage(pe, tgt)) continue;
			const auto *fn = reinterpret_cast<const uint8_t *>(tgt);
			if (!foundEnd && ValidateSpriteEnd(fn, 0x08)) {
				foundEnd = tgt;
				// BeginLabel sits 0x10 bytes before EndLabel in CPlayerTags; verify strictly!
				if (tgt >= reinterpret_cast<uintptr_t>(pe.base) + 0x10 &&
				    ValidateSpriteBegin(reinterpret_cast<const uint8_t *>(tgt - 0x10), 0x08)) {
					foundBegin = tgt - 0x10;
				}
			} else if (!foundDraw) {
				uint8_t prol[8]{};
				const size_t plen = MeasureSimplePrologue(fn, prol);
				if (plen >= 5 && HasRetImm16(fn, 0x360, 0x0018u)) {
					foundDraw = tgt;
					memcpy(info.tagDrawPrologue, prol, plen);
					info.tagDrawPatchLen = plen;
				}
			}
		}

		if (foundBegin && foundEnd && foundDraw) {
			info.fnTagBegin      = foundBegin;
			info.fnTagEnd        = foundEnd;
			info.fnTagDraw       = foundDraw;
			info.hasNameTagHooks = true;

			// Locate CPlayerTags::DrawHealthBar right after DrawLabel (prologue: sub esp,74h; mov eax,[esp+78h]; ret 10h)
			// and CPlayerTags::EndHealthBar right before BeginLabel (push esi; mov esi,ecx; mov eax,[esi+8]; ...).
			static constexpr uint8_t kHpProl[7]    = { 0x83, 0xEC, 0x74, 0x8B, 0x44, 0x24, 0x78 };
			static constexpr uint8_t kHpEndProl[6] = { 0x56, 0x8B, 0xF1, 0x8B, 0x46, 0x08 };
			uintptr_t foundHp = 0, foundHpEnd = 0;
			const uintptr_t hpLo = foundDraw + 0x200u;
			const uintptr_t hpHi = foundDraw + 0x450u;
			if (InImage(pe, hpLo) && InImage(pe, hpHi + 7u)) {
				for (uintptr_t a = hpLo; a < hpHi; ++a) {
					const auto *fn = reinterpret_cast<const uint8_t *>(a);
					if (IsReadableRange(fn, 16) && memcmp(fn, kHpProl, 7) == 0 && HasRetImm16(fn, 0x600, 0x0010u)) {
						foundHp = a;
						break;
					}
				}
			}
			if (foundBegin >= reinterpret_cast<uintptr_t>(pe.base) + 0x30u) {
				const uintptr_t candEnd = foundBegin - 0x30u;
				const auto *fn = reinterpret_cast<const uint8_t *>(candEnd);
				if (IsReadableRange(fn, 16) && memcmp(fn, kHpEndProl, 6) == 0)
					foundHpEnd = candEnd;
			}
			if (foundHp && foundHpEnd) {
				info.fnTagHealthBar    = foundHp;
				info.fnTagHealthBarEnd = foundHpEnd;
				memcpy(info.hpBarPrologue, kHpProl, 7);
				info.hpBarPatchLen = 7;
				memcpy(info.hpBarEndPrologue, kHpEndProl, 6);
				info.hpBarEndPatchLen = 6;
				info.hasHealthBarHooks = true;
			}
		}
	}
}

void RunScanSeh(HMODULE mod, SampInfo &info)
{
	__try {
		PeImage pe{};
		if (!ParsePe(mod, pe)) return;
		info.moduleHandle = mod;
		info.detected     = true;
		ScanCommandsAndChat(pe, info);
		ScanLabelHooks(pe, info);
		ScanNameTagHooks(pe, info);
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		info = SampInfo{};
	}
}

} // namespace

const SampInfo &ScanSampModule()
{
	const char *modName = "samp.dll";
	HMODULE hSamp = GetModuleHandleA(modName);
	if (!hSamp) {
		modName = "azmp.dll";
		hSamp = GetModuleHandleA(modName);
	}
	if (!hSamp) return g_samp;
	if (hSamp == g_scannedMod) return g_samp;
	g_scannedMod = hSamp;
	g_samp = SampInfo{};
	RunScanSeh(hSamp, g_samp);
	if (g_samp.detected) {
		LogInfo("SampDetect: %s=0x%08X AddCmd=%d Chat=%d LabelHooks=%d NameTagHooks=%d",
		        modName,
		        static_cast<unsigned>(reinterpret_cast<uintptr_t>(hSamp)),
		        (g_samp.pInputPtr && g_samp.fnInputAddCmd) ? 1 : 0,
		        (g_samp.pChatPtr && g_samp.fnChatAddInfo) ? 1 : 0,
		        g_samp.hasLabelHooks ? 1 : 0,
		        g_samp.hasNameTagHooks ? 1 : 0);
	}
	return g_samp;
}

bool RegisterSampCommand(const char *name, void(__cdecl *handler)(const char *))
{
	if (!name || !name[0] || !handler) return false;
	const SampInfo &si = ScanSampModule();
	if (!si.pInputPtr || !si.fnInputAddCmd) return false;
	void *inputObj = nullptr;
	if (!SafeReadBytes(si.pInputPtr, &inputObj, sizeof(inputObj)) || !inputObj)
		return false;

	if (g_regInputObj != inputObj) {
		for (int i = 0; i < g_regCmdCount; ++i)
			g_regCmds[i].registered = false;
		g_regInputObj = inputObj;
	}

	int slotIdx = -1;
	for (int i = 0; i < g_regCmdCount; ++i) {
		if (_stricmp(g_regCmds[i].name, name) == 0) {
			if (g_regCmds[i].registered) return true;
			slotIdx = i;
			break;
		}
	}

	using AddCmdFn = void(__thiscall *)(void *, const char *, void(__cdecl *)(const char *));
	auto fn = reinterpret_cast<AddCmdFn>(si.fnInputAddCmd);
	__try {
		fn(inputObj, name, handler);
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return false;
	}

	if (slotIdx < 0 && g_regCmdCount < 8)
		slotIdx = g_regCmdCount++;
	if (slotIdx >= 0) {
		_snprintf_s(g_regCmds[slotIdx].name, sizeof(g_regCmds[slotIdx].name), _TRUNCATE, "%s", name);
		g_regCmds[slotIdx].handler    = handler;
		g_regCmds[slotIdx].registered = true;
	}
	LogInfo("SampDetect: registered /%s command (input=0x%08X)", name,
	        static_cast<unsigned>(reinterpret_cast<uintptr_t>(inputObj)));
	return true;
}

void EnsureSampCommandsRegistered()
{
	if (g_regCmdCount <= 0) return;
	const SampInfo &si = ScanSampModule();
	if (!si.pInputPtr || !si.fnInputAddCmd) return;
	void *inputObj = nullptr;
	if (!SafeReadBytes(si.pInputPtr, &inputObj, sizeof(inputObj)) || !inputObj)
		return;
	if (inputObj == g_regInputObj)
		return;
	LogInfo("SampDetect: CInput recreated (0x%08X -> 0x%08X) -> re-registering commands",
	        static_cast<unsigned>(reinterpret_cast<uintptr_t>(g_regInputObj)),
	        static_cast<unsigned>(reinterpret_cast<uintptr_t>(inputObj)));
	for (int i = 0; i < g_regCmdCount; ++i) {
		if (g_regCmds[i].name[0] && g_regCmds[i].handler)
			RegisterSampCommand(g_regCmds[i].name, g_regCmds[i].handler);
	}
}

std::atomic<uint32_t> g_simChatTid{ 0u };
SRWLOCK               g_chatQueueLock = SRWLOCK_INIT;
constexpr uint32_t    kChatQueueCap   = 16u;
char                  g_chatQueue[kChatQueueCap][512]{};
uint32_t              g_chatQueueHead = 0u;
uint32_t              g_chatQueueCnt  = 0u;

void EnqueuePendingSampChat(const char *msg)
{
	if (!msg || !msg[0]) return;
	AcquireSRWLockExclusive(&g_chatQueueLock);
	const uint32_t slot = (g_chatQueueHead + g_chatQueueCnt) % kChatQueueCap;
	_snprintf_s(g_chatQueue[slot], sizeof(g_chatQueue[slot]), _TRUNCATE, "%s", msg);
	if (g_chatQueueCnt < kChatQueueCap) ++g_chatQueueCnt;
	else g_chatQueueHead = (g_chatQueueHead + 1u) % kChatQueueCap;
	ReleaseSRWLockExclusive(&g_chatQueueLock);
}

void SendSampChatInfoDirect(const char *msg)
{
	if (!msg || !msg[0]) return;
	const SampInfo &si = ScanSampModule();
	if (!si.pChatPtr || !si.fnChatAddInfo) return;
	void *chatObj = nullptr;
	if (!SafeReadBytes(si.pChatPtr, &chatObj, sizeof(chatObj)) || !chatObj)
		return;
	// Convert UTF-8 string literals (/utf-8 build) to CP1251 for SA-MP's CChat::AddInfoMessage.
	char cp1251[512]{};
	const char *sendPtr = msg;
	bool hasNonAscii = false;
	for (const char *q = msg; *q; ++q) {
		if (static_cast<unsigned char>(*q) >= 0x80u) { hasNonAscii = true; break; }
	}
	if (hasNonAscii) {
		wchar_t wbuf[512]{};
		const int wn = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, msg, -1, wbuf, 512);
		if (wn > 0) {
			const int cn = WideCharToMultiByte(1251u, 0, wbuf, wn, cp1251, sizeof(cp1251), nullptr, nullptr);
			if (cn > 0) sendPtr = cp1251;
		}
	}
	using AddInfoFn = void(__cdecl *)(void *, const char *, ...);
	auto fn = reinterpret_cast<AddInfoFn>(si.fnChatAddInfo);
	__try {
		fn(chatObj, "%s", sendPtr);
	} __except (EXCEPTION_EXECUTE_HANDLER) {
	}
}

void SendSampChatInfo(const char *msg)
{
	if (!msg || !msg[0]) return;
	const uint32_t simTid = g_simChatTid.load(std::memory_order_acquire);
	// Never call CChat::AddInfoMessage off SimThread: Radmir clientside.dll / Arizona / Amazing hook chat
	// into single-threaded Cohtml/V8 or CEF, where concurrent worker calls crash inside v8.dll!
	if (simTid != 0u && GetCurrentThreadId() != simTid) {
		EnqueuePendingSampChat(msg);
		return;
	}
	SendSampChatInfoDirect(msg);
}

void FlushPendingSampChatOnSimThread()
{
	const uint32_t tid = GetCurrentThreadId();
	if (g_simChatTid.load(std::memory_order_relaxed) != tid)
		g_simChatTid.store(tid, std::memory_order_release);
	for (;;) {
		char msg[512]{};
		AcquireSRWLockExclusive(&g_chatQueueLock);
		if (g_chatQueueCnt > 0u) {
			memcpy(msg, g_chatQueue[g_chatQueueHead], sizeof(msg));
			g_chatQueueHead = (g_chatQueueHead + 1u) % kChatQueueCap;
			--g_chatQueueCnt;
		}
		ReleaseSRWLockExclusive(&g_chatQueueLock);
		if (!msg[0]) break;
		SendSampChatInfoDirect(msg);
	}
}

bool SampSyncLocalPlayer()
{
	EnsureSyncVersionResolved();
	if (!g_syncBase || !g_syncVer || !g_syncVer->localProcess || !g_syncVer->getPlayerPool || !g_syncVer->getLocalPlayer)
		return false;
	using GetPtrFn       = void *(__thiscall *)(void *);
	using LocalProcessFn = void (__thiscall *)(void *);
	__try {
		void *netGame = *reinterpret_cast<void *const *>(g_syncBase + g_syncVer->netGame);
		if (!netGame) return false;
		if (*reinterpret_cast<const int *>(static_cast<const uint8_t *>(netGame) + g_syncVer->netStateOff) != g_syncVer->netConnectedVal)
			return false;
		void *playerPool = reinterpret_cast<GetPtrFn>(const_cast<uint8_t *>(g_syncBase + g_syncVer->getPlayerPool))(netGame);
		if (!playerPool) return false;
		void *localPlayer = reinterpret_cast<GetPtrFn>(const_cast<uint8_t *>(g_syncBase + g_syncVer->getLocalPlayer))(playerPool);
		if (!localPlayer) return false;
		reinterpret_cast<LocalProcessFn>(const_cast<uint8_t *>(g_syncBase + g_syncVer->localProcess))(localPlayer);
		return true;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return false;
	}
}

bool SampIsUiActive()
{
	EnsureSyncVersionResolved();
	if (!g_syncBase || !g_syncVer) return false;
	__try {
		if (g_syncVer->game && g_syncVer->cursorModeOff) {
			void *pGame = *reinterpret_cast<void *const *>(g_syncBase + g_syncVer->game);
			if (pGame && *reinterpret_cast<const int *>(static_cast<const uint8_t *>(pGame) + g_syncVer->cursorModeOff) != 0)
				return true;
		}
		if (g_syncVer->input) {
			void *pInput = *reinterpret_cast<void *const *>(g_syncBase + g_syncVer->input);
			if (pInput && *reinterpret_cast<const int *>(static_cast<const uint8_t *>(pInput) + 0x14E0) != 0)
				return true;
		}
		if (g_syncVer->dialog) {
			void *pDialog = *reinterpret_cast<void *const *>(g_syncBase + g_syncVer->dialog);
			if (pDialog && *reinterpret_cast<const int *>(static_cast<const uint8_t *>(pDialog) + 0x28) != 0)
				return true;
		}
		if (g_syncVer->scoreboard) {
			void *pScore = *reinterpret_cast<void *const *>(g_syncBase + g_syncVer->scoreboard);
			if (pScore && *reinterpret_cast<const int *>(pScore) != 0)
				return true;
		}
	} __except (EXCEPTION_EXECUTE_HANDLER) {
	}
	return false;
}

bool IsGtaInputLocked()
{
	__try {
		if (*reinterpret_cast<const uint8_t *>(0x00BA67A4u) != 0u) return true;
		if (*reinterpret_cast<const uint16_t *>(0x00B73458u + 0x10Eu) != 0u) return true;
		if (*reinterpret_cast<const uint8_t *>(0x0053F417u) == 0x90u) return true;
		if (*reinterpret_cast<const uint8_t *>(0x0053F41Fu) == 0x33u) return true;
		if (*reinterpret_cast<const uint8_t *>(0x00541DF5u) == 0x90u) return true;
		if (SampIsUiActive()) return true;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
	}
	return false;
}

void SampTickServerFps(float measuredRenderFps)
{
	const int32_t cfgFps = g_cfg.serverFps;
	if (cfgFps == 0) {
		g_drunkFrac    = 0.0;
		g_lastDrunkQpc = 0;
		return;
	}
	EnsureSyncVersionResolved();
	if (!g_syncMod || !g_syncBase || !g_syncVer || !g_syncVer->game)
		return;
	if (!g_drunkScanned) {
		g_drunkScanned = true;
		g_drunkOff     = 0x2C9u;
		PeImage pe{};
		if (ParsePe(g_syncMod, pe)) {
			// Scan .text for CPlayerPed::SetDrunkLevel clamp: `mov dword ptr [esi+off32], 50000` (C7 86 <off32> 50 C3 00 00).
			static constexpr uint8_t kClamp50k[4] = { 0x50, 0xC3, 0x00, 0x00 };
			for (WORD s = 0; s < pe.nSecs; ++s) {
				if ((pe.secs[s].Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0) continue;
				if (pe.secs[s].VirtualAddress >= pe.imgSize) continue;
				const size_t sz = (std::min)(static_cast<size_t>(pe.secs[s].Misc.VirtualSize),
				                             static_cast<size_t>(pe.imgSize - pe.secs[s].VirtualAddress));
				const uint8_t *p = pe.base + pe.secs[s].VirtualAddress;
				if (sz < 16u || !IsReadableRange(p, sz)) continue;
				for (size_t i = 6u; i + 4u <= sz; ++i) {
					if (p[i - 6u] == 0xC7u && p[i - 5u] == 0x86u && memcmp(p + i, kClamp50k, 4) == 0) {
						uint32_t off = 0u;
						memcpy(&off, p + i - 4u, 4);
						if (off >= 0x200u && off <= 0x450u) {
							g_drunkOff = off;
							LogInfo("SampServerFps: resolved CPlayerPed::m_iDrunkLevel=+0x%X (ServerFps=%d)", off, cfgFps);
							break;
						}
					}
				}
			}
		}
	}
	if (g_drunkQpcFreq == 0) {
		LARGE_INTEGER f{};
		QueryPerformanceFrequency(&f);
		g_drunkQpcFreq = (f.QuadPart > 0) ? f.QuadPart : 10000000LL;
	}
	LARGE_INTEGER nowLi{};
	QueryPerformanceCounter(&nowLi);
	const int64_t nowQpc = nowLi.QuadPart;

	__try {
		void *pGame = *reinterpret_cast<void *const *>(g_syncBase + g_syncVer->game);
		if (!pGame) return;
		auto *pPed = *reinterpret_cast<uint8_t *const *>(static_cast<const uint8_t *>(pGame) + g_syncVer->gamePedOff);
		if (!pPed) return;
		auto *pDrunk = reinterpret_cast<int32_t *>(pPed + g_drunkOff);
		int32_t curDrunk = *pDrunk;
		if (curDrunk <= 0 || curDrunk > 50000) {
			g_drunkFrac    = 0.0;
			g_lastDrunk    = curDrunk;
			g_lastDrunkQpc = nowQpc;
			return;
		}
		static int32_t s_drunkTopUp = 0;
		if (g_lastDrunkQpc == 0 || curDrunk > g_lastDrunk) {
			// Server topped up SetPlayerDrunkLevel -> sync baseline cleanly.
			if (curDrunk > g_lastDrunk && curDrunk >= 500)
				s_drunkTopUp = curDrunk;
			g_drunkFrac    = 0.0;
			g_lastDrunk    = curDrunk;
			g_lastDrunkQpc = nowQpc;
			return;
		}
		const double dtSec = static_cast<double>(nowQpc - g_lastDrunkQpc) / static_cast<double>(g_drunkQpcFreq);
		g_lastDrunkQpc = nowQpc;
		if (dtSec <= 0.0 || dtSec > 0.25) {
			g_lastDrunk = curDrunk;
			return;
		}
		double targetFps = (cfgFps < 0)
			? static_cast<double>((std::clamp)(measuredRenderFps, 1.0f, 250.0f))
			: static_cast<double>(cfgFps);
		// In auto mode (-1), cap at 250 so classic SA-MP server scripts (`if (fps > 0 && fps < 256)`)
		// always accept the delta cleanly and never emit 50-70 remainder dips; explicit ServerFps > 0 sends exact value.
		if (cfgFps > 0 && s_drunkTopUp >= 500 && targetFps > static_cast<double>(s_drunkTopUp - 150))
			targetFps = static_cast<double>(s_drunkTopUp - 150);
		const int32_t naturalDec = (g_lastDrunk > curDrunk) ? (g_lastDrunk - curDrunk) : 0;
		g_drunkFrac += targetFps * dtSec - static_cast<double>(naturalDec);
		if (g_drunkFrac >= 1.0) {
			const int32_t extra = static_cast<int32_t>(g_drunkFrac);
			g_drunkFrac -= static_cast<double>(extra);
			curDrunk = (curDrunk > extra + 1) ? (curDrunk - extra) : 1;
			*pDrunk  = curDrunk;
		} else if (g_drunkFrac <= -1.0) {
			const int32_t back = static_cast<int32_t>(-g_drunkFrac);
			g_drunkFrac += static_cast<double>(back);
			curDrunk = (std::min)(50000, curDrunk + back);
			*pDrunk  = curDrunk;
		}
		g_lastDrunk = curDrunk;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
	}
}

} // namespace mc
