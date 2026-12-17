// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "log.h"
#include "config.h"
#include "issue_reporter.h"

#include <atomic>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <windows.h>

namespace mc {

namespace {

struct RingEntry {
	uint32_t       tickMs;
	uint32_t       tid;
	LifecycleEvent ev;
	uint32_t       d0;
	uint32_t       d1;
};

constexpr uint32_t kRingCap = 64u;
RingEntry              g_ring[kRingCap] = {};
std::atomic<uint32_t>  g_ringHead{0}; // [Atomic: Any->CrashObserver]

SRWLOCK g_logLock = SRWLOCK_INIT; // Lock order #3 (leaf lock)
HANDLE  g_logFile = INVALID_HANDLE_VALUE;
DWORD   g_startMs = 0;

const char *EventName(LifecycleEvent ev)
{
	switch (ev) {
	case LifecycleEvent::Boot:         return "Boot";
	case LifecycleEvent::CreateDevice: return "CreateDevice";
	case LifecycleEvent::Reset:        return "Reset";
	case LifecycleEvent::PresentFirst: return "PresentFirst";
	case LifecycleEvent::AltTabOut:    return "AltTabOut";
	case LifecycleEvent::AltTabIn:     return "AltTabIn";
	case LifecycleEvent::Resize:       return "Resize";
	case LifecycleEvent::TdrRecovered: return "TdrRecovered";
	case LifecycleEvent::Degrade:      return "Degrade";
	case LifecycleEvent::HookFault:    return "HookFault";
	case LifecycleEvent::VaTrim:       return "VaTrim";
	case LifecycleEvent::F8Readback:   return "F8Readback";
	case LifecycleEvent::Shutdown:     return "Shutdown";
	default:                           return "?";
	}
}

void WriteLine(const char *level, const char *fmt, va_list args)
{
	if (!g_cfg.logEnabled)
		return;
	char msg[1024];
	_vsnprintf_s(msg, sizeof(msg), _TRUNCATE, fmt, args);

	SYSTEMTIME st{};
	GetLocalTime(&st);
	char line[1200];
	const int n = _snprintf_s(line, sizeof(line), _TRUNCATE,
	                          "[%02u:%02u:%02u.%03u] [%s] [T:%lu] %s\r\n",
	                          st.wHour, st.wMinute, st.wSecond, st.wMilliseconds,
	                          level, static_cast<unsigned long>(GetCurrentThreadId()), msg);
	if (n <= 0)
		return;

	AcquireSRWLockExclusive(&g_logLock);
	if (g_logFile != INVALID_HANDLE_VALUE) {
		DWORD written = 0;
		WriteFile(g_logFile, line, static_cast<DWORD>(n), &written, nullptr);
		if (level[0] == 'E')
			FlushFileBuffers(g_logFile);
	}
	ReleaseSRWLockExclusive(&g_logLock);
}

void AppendModForAddr(char *buf, size_t cap, uintptr_t addr)
{
	HMODULE hm = nullptr;
	if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
	                        GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
	                        reinterpret_cast<LPCSTR>(addr), &hm) || !hm) {
		_snprintf_s(buf, cap, _TRUNCATE, "0x%08X (?)", static_cast<unsigned>(addr));
		return;
	}
	char mod[MAX_PATH] = {};
	GetModuleFileNameA(hm, mod, MAX_PATH);
	const char *base = strrchr(mod, '\\');
	base = base ? base + 1 : mod;
	_snprintf_s(buf, cap, _TRUNCATE, "0x%08X (%s+0x%X)",
	            static_cast<unsigned>(addr), base,
	            static_cast<unsigned>(addr - reinterpret_cast<uintptr_t>(hm)));
}

bool IsReadableMem(uintptr_t addr, size_t bytes)
{
	if (addr < 0x10000u) return false;
	MEMORY_BASIC_INFORMATION mbi{};
	if (VirtualQuery(reinterpret_cast<const void *>(addr), &mbi, sizeof(mbi)) != sizeof(mbi))
		return false;
	if (mbi.State != MEM_COMMIT || (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0)
		return false;
	const uintptr_t end = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
	return addr + bytes <= end;
}

bool IsExecCodeAddr(uintptr_t addr)
{
	if (addr < 0x10000u) return false;
	MEMORY_BASIC_INFORMATION mbi{};
	if (VirtualQuery(reinterpret_cast<const void *>(addr), &mbi, sizeof(mbi)) != sizeof(mbi))
		return false;
	if (mbi.State != MEM_COMMIT) return false;
	const DWORD p = mbi.Protect & 0xFFu;
	return p == PAGE_EXECUTE || p == PAGE_EXECUTE_READ ||
	       p == PAGE_EXECUTE_READWRITE || p == PAGE_EXECUTE_WRITECOPY;
}

void WriteCrashStr(HANDLE hf, const char *s, int len)
{
	if (len > 0) {
		DWORD w = 0;
		WriteFile(hf, s, static_cast<DWORD>(len), &w, nullptr);
	}
}

bool IsAddrInNamedMod(uintptr_t addr, const char *modName)
{
	HMODULE hm = nullptr;
	if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
	                        GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
	                        reinterpret_cast<LPCSTR>(addr), &hm) || !hm) {
		return false;
	}
	char mod[MAX_PATH] = {};
	GetModuleFileNameA(hm, mod, MAX_PATH);
	const char *base = strrchr(mod, '\\');
	base = base ? base + 1 : mod;
	return _stricmp(base, modName) == 0;
}

// ModLoader's std-asi.dll triggers a handled first-chance AV inside ntdll/KERNELBASE during boot.
// Skip it so we don't upload false [AUTO-CRASH] reports or consume the 1-shot crash logger.
bool IsBenignModLoaderFirstChance(const EXCEPTION_POINTERS *ep)
{
	if (ep->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION)
		return false;
	const uintptr_t eip = ep->ContextRecord->Eip;
	if (!IsAddrInNamedMod(eip, "ntdll.dll") && !IsAddrInNamedMod(eip, "KERNELBASE.dll"))
		return false;
	uintptr_t ebp = ep->ContextRecord->Ebp;
	for (int step = 0; step < 8; ++step) {
		if (!IsReadableMem(ebp, 8u)) break;
		const uintptr_t nextEbp = *reinterpret_cast<const uintptr_t *>(ebp);
		const uintptr_t retAddr = *reinterpret_cast<const uintptr_t *>(ebp + 4u);
		if (!IsExecCodeAddr(retAddr)) break;
		if (IsAddrInNamedMod(retAddr, "modloader.asi") || IsAddrInNamedMod(retAddr, "std-asi.dll"))
			return true;
		if (nextEbp <= ebp || (nextEbp - ebp) > 0x100000u) break;
		ebp = nextEbp;
	}
	return false;
}

void WriteContextStackTrace(HANDLE hf, const CONTEXT &c)
{
	char line[384];
	char loc[320];
	const int hdrLen = _snprintf_s(line, sizeof(line), _TRUNCATE,
	                               "Regs: EAX=0x%08X EBX=0x%08X ECX=0x%08X EDX=0x%08X ESI=0x%08X EDI=0x%08X EBP=0x%08X ESP=0x%08X EFlags=0x%08X\r\n"
	                               "StackTrace (EBP walk):\r\n",
	                               static_cast<unsigned>(c.Eax), static_cast<unsigned>(c.Ebx),
	                               static_cast<unsigned>(c.Ecx), static_cast<unsigned>(c.Edx),
	                               static_cast<unsigned>(c.Esi), static_cast<unsigned>(c.Edi),
	                               static_cast<unsigned>(c.Ebp), static_cast<unsigned>(c.Esp),
	                               static_cast<unsigned>(c.EFlags));
	WriteCrashStr(hf, line, hdrLen);

	uintptr_t ebp = c.Ebp;
	uintptr_t prevRet = 0;
	uint32_t  repeatCnt = 0;
	int       printed = 0;
	for (int step = 0; step < 512 && printed < 24; ++step) {
		if (!IsReadableMem(ebp, 8u)) break;
		const uintptr_t nextEbp = *reinterpret_cast<const uintptr_t *>(ebp);
		const uintptr_t retAddr = *reinterpret_cast<const uintptr_t *>(ebp + 4u);
		if (!IsExecCodeAddr(retAddr)) break;
		if (retAddr == prevRet) {
			++repeatCnt;
		} else {
			if (repeatCnt > 0) {
				WriteCrashStr(hf, line, _snprintf_s(line, sizeof(line), _TRUNCATE,
				                                    "    ... (repeated %ux)\r\n", repeatCnt));
				repeatCnt = 0;
			}
			AppendModForAddr(loc, sizeof(loc), retAddr);
			WriteCrashStr(hf, line, _snprintf_s(line, sizeof(line), _TRUNCATE,
			                                    "  #%02d %s\r\n", printed, loc));
			prevRet = retAddr;
			++printed;
		}
		if (nextEbp <= ebp || (nextEbp - ebp) > 0x100000u) break;
		ebp = nextEbp;
	}
	if (repeatCnt > 0) {
		WriteCrashStr(hf, line, _snprintf_s(line, sizeof(line), _TRUNCATE,
		                                    "    ... (repeated %ux)\r\n", repeatCnt));
	}

	static const char kScanHdr[] = "StackScan (raw ESP return candidates):\r\n";
	WriteCrashStr(hf, kScanHdr, static_cast<int>(sizeof(kScanHdr) - 1u));
	uintptr_t esp = c.Esp & ~3u;
	uintptr_t prevScan = 0;
	uint32_t  scanRep = 0;
	int       scanPrinted = 0;
	for (int i = 0; i < 512 && scanPrinted < 20; ++i) {
		const uintptr_t slot = esp + static_cast<uintptr_t>(i) * 4u;
		if (!IsReadableMem(slot, 4u)) break;
		const uintptr_t val = *reinterpret_cast<const uintptr_t *>(slot);
		if (!IsExecCodeAddr(val)) continue;
		if (val == prevScan) {
			++scanRep;
			continue;
		}
		if (scanRep > 0) {
			WriteCrashStr(hf, line, _snprintf_s(line, sizeof(line), _TRUNCATE,
			                                    "    ... (repeated %ux)\r\n", scanRep));
			scanRep = 0;
		}
		AppendModForAddr(loc, sizeof(loc), val);
		WriteCrashStr(hf, line, _snprintf_s(line, sizeof(line), _TRUNCATE,
		                                    "  [ESP+0x%03X] %s\r\n", static_cast<unsigned>(i * 4), loc));
		prevScan = val;
		++scanPrinted;
	}
	if (scanRep > 0) {
		WriteCrashStr(hf, line, _snprintf_s(line, sizeof(line), _TRUNCATE,
		                                    "    ... (repeated %ux)\r\n", scanRep));
	}
}

void WriteLifecycleRing(HANDLE hf)
{
	static const char kRingHdr[] = "Recent Lifecycle Ring:\r\n";
	WriteCrashStr(hf, kRingHdr, static_cast<int>(sizeof(kRingHdr) - 1u));
	const uint32_t head = g_ringHead.load(std::memory_order_acquire);
	const uint32_t count = head < kRingCap ? head : kRingCap;
	const uint32_t start = head - count;
	char rline[160];
	for (uint32_t i = start; i < head; ++i) {
		const RingEntry &e = g_ring[i & (kRingCap - 1u)];
		const int rl = _snprintf_s(rline, sizeof(rline), _TRUNCATE,
		                           "  +%ums [T:%u] %s (0x%X, 0x%X)\r\n",
		                           e.tickMs, e.tid, EventName(e.ev), e.d0, e.d1);
		WriteCrashStr(hf, rline, rl);
	}
}

thread_local uint32_t g_sehProbeDepth = 0u;

LONG WINAPI PassiveCrashVeh(EXCEPTION_POINTERS *ep)
{
	if (!ep || !ep->ExceptionRecord || !ep->ContextRecord)
		return EXCEPTION_CONTINUE_SEARCH;

	const DWORD code = ep->ExceptionRecord->ExceptionCode;
	if (g_sehProbeDepth > 0u && code == EXCEPTION_ACCESS_VIOLATION)
		return EXCEPTION_CONTINUE_SEARCH;
	if (code != EXCEPTION_ACCESS_VIOLATION && code != EXCEPTION_ILLEGAL_INSTRUCTION &&
	    code != EXCEPTION_PRIV_INSTRUCTION && code != EXCEPTION_INT_DIVIDE_BY_ZERO &&
	    code != EXCEPTION_STACK_OVERFLOW) {
		return EXCEPTION_CONTINUE_SEARCH;
	}
	if (IsBenignModLoaderFirstChance(ep))
		return EXCEPTION_CONTINUE_SEARCH;

	static std::atomic<int> s_logged{0};
	if (s_logged.fetch_add(1, std::memory_order_relaxed) > 0)
		return EXCEPTION_CONTINUE_SEARCH;

	static char s_summary[256];
	s_summary[0] = '\0';

	HANDLE hf = CreateFileA(CrashLogPath(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
	                        OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
	if (hf != INVALID_HANDLE_VALUE) {
		SetFilePointer(hf, 0, nullptr, FILE_END);
		const CONTEXT &c = *ep->ContextRecord;
		static char loc[320];
		AppendModForAddr(loc, sizeof(loc), c.Eip);
		_snprintf_s(s_summary, sizeof(s_summary), _TRUNCATE,
		            "[AUTO-CRASH] Code=0x%08X EIP=%s Addr=0x%08X",
		            static_cast<unsigned>(code), loc,
		            static_cast<unsigned>(ep->ExceptionRecord->ExceptionInformation[1]));

		static char out[1024];
		const int len = _snprintf_s(out, sizeof(out), _TRUNCATE,
		                            "ModernCore 1.3 beta unstable by Softik Inquisitor | tg: @softik_inquisitor - Crash Observer\r\n"
		                            "Build=%s %s\r\n"
		                            "Code=0x%08X EIP=%s Addr=0x%08X TID=%lu\r\n",
		                            __DATE__, __TIME__,
		                            static_cast<unsigned>(code), loc,
		                            static_cast<unsigned>(ep->ExceptionRecord->ExceptionInformation[1]),
		                            static_cast<unsigned long>(GetCurrentThreadId()));
		WriteCrashStr(hf, out, len);
		WriteContextStackTrace(hf, c);
		WriteLifecycleRing(hf);
		CloseHandle(hf);

		// Drop pending marker in %TEMP% so next launch uploads even if immediate upload cannot finish.
		HANDLE hp = CreateFileA(PendingCrashPath(), GENERIC_WRITE, FILE_SHARE_READ, nullptr,
		                        CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
		if (hp != INVALID_HANDLE_VALUE) {
			WriteCrashStr(hp, s_summary, static_cast<int>(strlen(s_summary)));
			CloseHandle(hp);
		}

		// Best-effort immediate upload on a fresh thread (1 MB clean stack, safe even on 0xC00000FD).
		IssueReportNotifyCrashImmediate(s_summary);
	}
	// Always continue so CrashInfo.SA.asi and system handlers run untouched.
	return EXCEPTION_CONTINUE_SEARCH;
}

// Lightweight background Hang Watchdog: detects SimThread freeze/deadlock (>= 8s without Present)
// and captures both SimThread + RenderThread stack traces automatically.
std::atomic<uint64_t> g_simBeatMs{ 0 };
std::atomic<bool>     g_wdStop{ false };
HANDLE                g_wdThread     = nullptr;
HANDLE                g_wdSimThread  = nullptr;
HANDLE                g_wdRenThread  = nullptr;
HWND                  g_wdHwnd       = nullptr;

bool CaptureThreadContextSafe(HANDLE hThread, CONTEXT &outCtx)
{
	if (!hThread) return false;
	if (SuspendThread(hThread) == static_cast<DWORD>(-1))
		return false;
	memset(&outCtx, 0, sizeof(outCtx));
	outCtx.ContextFlags = CONTEXT_FULL;
	const bool ok = GetThreadContext(hThread, &outCtx) != FALSE;
	ResumeThread(hThread);
	return ok;
}

DWORD WINAPI HangWatchdogProc(LPVOID)
{
	bool reportedCurrentHang = false;
	uint64_t lastReportedBeat = 0;

	while (!g_wdStop.load(std::memory_order_acquire)) {
		Sleep(2000);
		if (g_wdStop.load(std::memory_order_acquire))
			break;

		const uint64_t beat = g_simBeatMs.load(std::memory_order_acquire);
		if (beat == 0) continue;
		if (beat != lastReportedBeat)
			reportedCurrentHang = false;
		if (reportedCurrentHang) continue;

		const uint64_t now = GetTickCount64();
		if (now <= beat || (now - beat) < 8000ull)
			continue;
		if (g_wdHwnd && IsIconic(g_wdHwnd))
			continue;

		reportedCurrentHang = true;
		lastReportedBeat = beat;

		CONTEXT simCtx{};
		CONTEXT renCtx{};
		const bool gotSim = CaptureThreadContextSafe(g_wdSimThread, simCtx);
		const bool gotRen = CaptureThreadContextSafe(g_wdRenThread, renCtx);

		char simLoc[320] = "unknown";
		char renLoc[320] = "unknown";
		if (gotSim) AppendModForAddr(simLoc, sizeof(simLoc), simCtx.Eip);
		if (gotRen) AppendModForAddr(renLoc, sizeof(renLoc), renCtx.Eip);

		char summary[320] = {};
		_snprintf_s(summary, sizeof(summary), _TRUNCATE,
		            "[AUTO-HANG] SimThread stalled %.1fs SimEIP=%s RenEIP=%s",
		            static_cast<double>(now - beat) * 0.001, simLoc, renLoc);
		LogWarn("%s", summary);

		HANDLE hf = CreateFileA(CrashLogPath(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
		                        OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
		if (hf != INVALID_HANDLE_VALUE) {
			SetFilePointer(hf, 0, nullptr, FILE_END);
			char hdr[512];
			const int hl = _snprintf_s(hdr, sizeof(hdr), _TRUNCATE,
			                           "ModernCore 1.3 beta unstable by Softik Inquisitor | tg: @softik_inquisitor - Hang Watchdog\r\n"
			                           "Build=%s %s\r\n%s\r\n\r\n=== SimThread (Main) ===\r\n",
			                           __DATE__, __TIME__, summary);
			WriteCrashStr(hf, hdr, hl);
			if (gotSim)
				WriteContextStackTrace(hf, simCtx);
			else
				WriteCrashStr(hf, "(GetThreadContext failed)\r\n", 26);

			WriteCrashStr(hf, "\r\n=== RenderThread ===\r\n", 24);
			if (gotRen)
				WriteContextStackTrace(hf, renCtx);
			else
				WriteCrashStr(hf, "(GetThreadContext failed)\r\n", 26);

			WriteCrashStr(hf, "\r\n", 2);
			WriteLifecycleRing(hf);
			CloseHandle(hf);
		}
		IssueReportNotifyCrashImmediate(summary);
	}
	return 0;
}

} // namespace

void LogInit()
{
	g_startMs = GetTickCount();
	if (!g_cfg.logEnabled)
		return;
	AcquireSRWLockExclusive(&g_logLock);
	// Preserve previous session's log (including any appended crash trace) in %TEMP% before truncating.
	if (GetFileAttributesA(LogPath()) != INVALID_FILE_ATTRIBUTES && PrevLogPath()[0] != '\0')
		CopyFileA(LogPath(), PrevLogPath(), FALSE);
	g_logFile = CreateFileA(LogPath(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
	                        CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
	if (g_logFile != INVALID_HANDLE_VALUE) {
		static const char kBanner[] =
			"========================================================================\r\n"
			"ModernCore 1.3 beta unstable by Softik Inquisitor | tg: @softik_inquisitor (https://t.me/softik_inquisitor)\r\n"
			"========================================================================\r\n";
		DWORD wr = 0;
		WriteFile(g_logFile, kBanner, static_cast<DWORD>(sizeof(kBanner) - 1u), &wr, nullptr);
	}
	ReleaseSRWLockExclusive(&g_logLock);
}

void LogShutdown()
{
	AcquireSRWLockExclusive(&g_logLock);
	if (g_logFile != INVALID_HANDLE_VALUE) {
		CloseHandle(g_logFile);
		g_logFile = INVALID_HANDLE_VALUE;
	}
	ReleaseSRWLockExclusive(&g_logLock);
}

void LogInfo(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	WriteLine("INFO", fmt, ap);
	va_end(ap);
}

void LogWarn(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	WriteLine("WARN", fmt, ap);
	va_end(ap);
}

void LogError(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	WriteLine("ERR ", fmt, ap);
	va_end(ap);
}

void RecordLifecycle(LifecycleEvent ev, uint32_t data0, uint32_t data1)
{
	const uint32_t idx = g_ringHead.fetch_add(1, std::memory_order_acq_rel);
	RingEntry &e = g_ring[idx & (kRingCap - 1u)];
	e.tickMs = GetTickCount() - g_startMs;
	e.tid    = GetCurrentThreadId();
	e.ev     = ev;
	e.d0     = data0;
	e.d1     = data1;
}

void InstallPassiveCrashObserver()
{
	// Registered at tail (First=0) so ModLoader VEH guard runs first and CrashInfo still sees faults.
	AddVectoredExceptionHandler(0, PassiveCrashVeh);
}

void SehProbeEnter() noexcept { ++g_sehProbeDepth; }
void SehProbeLeave() noexcept { if (g_sehProbeDepth > 0u) --g_sehProbeDepth; }

void HangWatchdogStart(void *hwnd, void *renderThread)
{
	if (g_wdThread)
		return;
	g_wdHwnd = static_cast<HWND>(hwnd);
	DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(),
	                &g_wdSimThread, THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, FALSE, 0);
	if (renderThread) {
		DuplicateHandle(GetCurrentProcess(), static_cast<HANDLE>(renderThread), GetCurrentProcess(),
		                &g_wdRenThread, THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, FALSE, 0);
	}
	g_simBeatMs.store(GetTickCount64(), std::memory_order_release);
	g_wdStop.store(false, std::memory_order_release);
	g_wdThread = CreateThread(nullptr, 0, HangWatchdogProc, nullptr, 0, nullptr);
	if (g_wdThread)
		SetThreadPriority(g_wdThread, THREAD_PRIORITY_BELOW_NORMAL);
}

void HangWatchdogBeat()
{
	g_simBeatMs.store(GetTickCount64(), std::memory_order_release);
}

void HangWatchdogStop()
{
	g_wdStop.store(true, std::memory_order_release);
	if (g_wdThread) {
		WaitForSingleObject(g_wdThread, 2500);
		CloseHandle(g_wdThread);
		g_wdThread = nullptr;
	}
	if (g_wdSimThread) { CloseHandle(g_wdSimThread); g_wdSimThread = nullptr; }
	if (g_wdRenThread) { CloseHandle(g_wdRenThread); g_wdRenThread = nullptr; }
	g_wdHwnd = nullptr;
	g_simBeatMs.store(0, std::memory_order_release);
}

} // namespace mc
