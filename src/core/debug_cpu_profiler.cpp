// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "debug_cpu_profiler.h"
#include "debug_session.h"

#include <windows.h>
#include <tlhelp32.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace mc {

std::atomic<uint8_t>  g_simCpuPhase{ kSimPhaseGame };
std::atomic<uint32_t> g_renderThreadId{ 0u };

namespace {

static constexpr uint32_t kMaxProfSamples = 65536u;
static constexpr uint32_t kMaxStackDepth  = 10u;

struct ModuleSpan {
	uintptr_t base     = 0;
	uintptr_t end      = 0;
	uintptr_t execLo   = 0;
	uintptr_t execHi   = 0;
	uint32_t  size     = 0;
	bool      isSystem = false;
	char      name[64]{};
};

struct ProfSample {
	uintptr_t frames[kMaxStackDepth]{};
	uint8_t   depth = 0;
	uint8_t   phase = 0;
};

struct ThreadSnap {
	uint32_t  tid      = 0;
	uint64_t  kern100  = 0;
	uint64_t  user100  = 0;
	uintptr_t startAdr = 0;
};

struct GtaSym {
	uint32_t    va;
	const char *name;
};

// Sorted GTA:SA 1.0 US (gta_sa.exe / amazing.exe) key CPU hotspot addresses.
static const GtaSym kGtaSyms[] = {
	{ 0x004057F0u, "CStreaming::Update" },
	{ 0x0040E170u, "CStreaming::RequestModel" },
	{ 0x00414170u, "CCollision::ProcessColModels" },
	{ 0x00418580u, "CCollision::TestLineBox" },
	{ 0x00419B00u, "CCollision::TestSphereTriangle" },
	{ 0x004A98E0u, "FxManager_c::Update" },
	{ 0x004A9B80u, "FxManager_c::Render" },
	{ 0x004D3AA0u, "CAnimManager::Update" },
	{ 0x004D41C0u, "RpAnimBlendClumpUpdateAnimations" },
	{ 0x004E3140u, "CColStore::LoadCollision" },
	{ 0x005078A0u, "CAudioEngine::Service" },
	{ 0x00534310u, "CEntity::Render" },
	{ 0x00535FA0u, "CEntity::PreRender" },
	{ 0x0053B300u, "CGame::Process" },
	{ 0x0053BE30u, "RenderEffects" },
	{ 0x0053DF40u, "RenderScene" },
	{ 0x0053E230u, "Render2dStuff" },
	{ 0x0053E920u, "Idle" },
	{ 0x005534B0u, "CRenderer::RenderRoads" },
	{ 0x00553540u, "CRenderer::RenderEverythingBarRoads" },
	{ 0x00553600u, "CRenderer::RenderFadingInEntities" },
	{ 0x00553910u, "CRenderer::PreRender" },
	{ 0x00553F60u, "CRenderer::ScanSectorList" },
	{ 0x00554650u, "CRenderer::ScanBigBuildingList" },
	{ 0x00554FE0u, "CRenderer::ScanWorld" },
	{ 0x00563430u, "CWorld::Process" },
	{ 0x00569660u, "CWorld::ProcessLineOfSight" },
	{ 0x0058D490u, "CHud::Draw" },
	{ 0x0058FBB0u, "CRadar::DrawMap" },
	{ 0x005B2E60u, "CTimeCycle::Update" },
	{ 0x005D6850u, "CDarkel/BuildingDnVertCol" },
	{ 0x005E88E0u, "CPed::PreRender" },
	{ 0x005E8C30u, "CPed::Render" },
	{ 0x005E8FF0u, "CPed::ProcessControl" },
	{ 0x006AB980u, "CAutomobile::ProcessControl" },
	{ 0x006B18B0u, "CAutomobile::PreRender" },
	{ 0x006D6480u, "CVehicle::Render" },
	{ 0x006E8600u, "CWaterLevel::RenderWater" },
	{ 0x00706F30u, "CShadows::RenderStaticShadows" },
	{ 0x00707390u, "CShadows::RenderStoredShadows" },
	{ 0x00707930u, "CShadows::StoreStaticShadow" },
	{ 0x00719800u, "CFont::RenderFontBuffer" },
	{ 0x0071A700u, "CClouds::Render" },
	{ 0x00728350u, "CSprite2d::Draw" },
	{ 0x00732260u, "CVisibilityPlugins::RenderEntity" },
	{ 0x00732820u, "CVisibilityPlugins::RenderPedCB" },
	{ 0x00733F10u, "CVisibilityPlugins::RenderAlphaAtomics" },
	{ 0x00749B70u, "RpClumpRender" },
	{ 0x00756DF0u, "RpWorldRender" },
	{ 0x007F09B0u, "RwFrameUpdateObjects" },
	{ 0x007F20B0u, "RwMatrixMultiply" },
	{ 0x007F87B0u, "RwD3D9RenderStateFlush" },
	{ 0x007FA300u, "RwD3D9DrawIndexedPrim" },
};

HANDLE                   g_profThread   = nullptr;
HANDLE                   g_profSimH     = nullptr;
uint32_t                 g_profSimTid   = 0;
uint32_t                 g_profSelfTid  = 0;
std::atomic<bool>        g_profStop{ false };
std::vector<ProfSample>  g_samples;
uint32_t                 g_sleepCnt     = 0;
LARGE_INTEGER            g_startQpc{};
LARGE_INTEGER            g_stopQpc{};
std::vector<ModuleSpan>  g_startMods;
std::vector<ThreadSnap>  g_startThreads;

uint64_t FtToU64(const FILETIME &ft) noexcept
{
	return (static_cast<uint64_t>(ft.dwHighDateTime) << 32u) | static_cast<uint64_t>(ft.dwLowDateTime);
}

std::vector<ModuleSpan> SnapshotModules()
{
	std::vector<ModuleSpan> out;
	char winDir[MAX_PATH]{};
	const UINT winLen = GetWindowsDirectoryA(winDir, MAX_PATH);
	HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, GetCurrentProcessId());
	if (snap == INVALID_HANDLE_VALUE) return out;
	MODULEENTRY32 me{};
	me.dwSize = sizeof(me);
	if (Module32First(snap, &me)) {
		do {
			ModuleSpan ms{};
			ms.base = reinterpret_cast<uintptr_t>(me.modBaseAddr);
			ms.size = static_cast<uint32_t>(me.modBaseSize);
			ms.end  = ms.base + ms.size;
			_snprintf_s(ms.name, sizeof(ms.name), _TRUNCATE, "%s", me.szModule);
			ms.isSystem = (winLen > 0u && _strnicmp(me.szExePath, winDir, winLen) == 0);
			__try {
				const auto *b   = reinterpret_cast<const uint8_t *>(ms.base);
				const auto *dos = reinterpret_cast<const IMAGE_DOS_HEADER *>(b);
				if (dos->e_magic == IMAGE_DOS_SIGNATURE && dos->e_lfanew >= 0 && static_cast<uint32_t>(dos->e_lfanew) + sizeof(IMAGE_NT_HEADERS) <= ms.size) {
					const auto *nt = reinterpret_cast<const IMAGE_NT_HEADERS *>(b + dos->e_lfanew);
					if (nt->Signature == IMAGE_NT_SIGNATURE) {
						const IMAGE_SECTION_HEADER *sec = IMAGE_FIRST_SECTION(nt);
						for (WORD si = 0; si < nt->FileHeader.NumberOfSections; ++si) {
							if ((sec[si].Characteristics & IMAGE_SCN_MEM_EXECUTE) == 0u) continue;
							const uintptr_t lo = ms.base + sec[si].VirtualAddress;
							const uintptr_t hi = lo + (std::max)(sec[si].Misc.VirtualSize, sec[si].SizeOfRawData);
							if (ms.execLo == 0u || lo < ms.execLo) ms.execLo = lo;
							if (hi > ms.execHi) ms.execHi = hi;
						}
					}
				}
			} __except (EXCEPTION_EXECUTE_HANDLER) {}
			out.push_back(ms);
		} while (Module32Next(snap, &me));
	}
	CloseHandle(snap);
	std::sort(out.begin(), out.end(), [](const ModuleSpan &a, const ModuleSpan &b) { return a.base < b.base; });
	return out;
}

const ModuleSpan *FindMod(const std::vector<ModuleSpan> &mods, uintptr_t addr) noexcept
{
	if (mods.empty() || addr == 0) return nullptr;
	auto it = std::upper_bound(mods.begin(), mods.end(), addr,
	                           [](uintptr_t a, const ModuleSpan &m) { return a < m.base; });
	if (it == mods.begin()) return nullptr;
	--it;
	return (addr >= it->base && addr < it->end) ? &(*it) : nullptr;
}

uintptr_t QueryThreadStartAddr(HANDLE hThread)
{
	using NtQueryInfoThreadFn = LONG(NTAPI *)(HANDLE, ULONG, PVOID, ULONG, PULONG);
	static NtQueryInfoThreadFn s_fn = []() -> NtQueryInfoThreadFn {
		HMODULE nt = GetModuleHandleA("ntdll.dll");
		return nt ? reinterpret_cast<NtQueryInfoThreadFn>(GetProcAddress(nt, "NtQueryInformationThread")) : nullptr;
	}();
	if (!s_fn) return 0;
	PVOID addr = nullptr;
	ULONG retLen = 0;
	// ThreadQuerySetWin32StartAddress = 9
	if (s_fn(hThread, 9u, &addr, sizeof(addr), &retLen) == 0)
		return reinterpret_cast<uintptr_t>(addr);
	return 0;
}

std::vector<ThreadSnap> SnapshotThreads()
{
	std::vector<ThreadSnap> out;
	const DWORD pid = GetCurrentProcessId();
	HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
	if (snap == INVALID_HANDLE_VALUE) return out;
	THREADENTRY32 te{};
	te.dwSize = sizeof(te);
	if (Thread32First(snap, &te)) {
		do {
			if (te.th32OwnerProcessID != pid) continue;
			HANDLE h = OpenThread(THREAD_QUERY_INFORMATION, FALSE, te.th32ThreadID);
			if (!h) h = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, te.th32ThreadID);
			if (!h) continue;
			FILETIME ct{}, et{}, kt{}, ut{};
			if (GetThreadTimes(h, &ct, &et, &kt, &ut)) {
				ThreadSnap ts{};
				ts.tid      = te.th32ThreadID;
				ts.kern100  = FtToU64(kt);
				ts.user100  = FtToU64(ut);
				ts.startAdr = QueryThreadStartAddr(h);
				out.push_back(ts);
			}
			CloseHandle(h);
		} while (Thread32Next(snap, &te));
	}
	CloseHandle(snap);
	return out;
}

bool IsGtaMainExe(const char *modName) noexcept
{
	return _stricmp(modName, "gta_sa.exe") == 0 || _stricmp(modName, "amazing.exe") == 0;
}

void ResolveSymbolName(const ModuleSpan &m, uint32_t rva, char *buf, size_t bufSz)
{
	buf[0] = '\0';
	if (IsGtaMainExe(m.name)) {
		const uint32_t va = 0x00400000u + rva;
		const GtaSym *best = nullptr;
		for (const auto &s : kGtaSyms) {
			if (s.va <= va) best = &s;
			else break;
		}
		if (best && (va - best->va) < 0x1800u) {
			_snprintf_s(buf, bufSz, _TRUNCATE, "%s+0x%X", best->name, va - best->va);
			return;
		}
	}
	// Pure in-memory PE Export Table lookup (SEH-protected against wiped headers / unloaded modules).
	__try {
		const uint8_t *base = reinterpret_cast<const uint8_t *>(m.base);
		if (m.size < sizeof(IMAGE_DOS_HEADER) + sizeof(IMAGE_NT_HEADERS32)) return;
		const auto *dos = reinterpret_cast<const IMAGE_DOS_HEADER *>(base);
		if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew < 0) return;
		const uint32_t ntOff = static_cast<uint32_t>(dos->e_lfanew);
		if (ntOff + sizeof(IMAGE_NT_HEADERS32) > m.size) return;
		const auto *nt = reinterpret_cast<const IMAGE_NT_HEADERS32 *>(base + ntOff);
		if (nt->Signature != IMAGE_NT_SIGNATURE) return;
		const auto &expDir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT];
		if (expDir.VirtualAddress == 0u || expDir.Size < sizeof(IMAGE_EXPORT_DIRECTORY)) return;
		if (expDir.VirtualAddress + sizeof(IMAGE_EXPORT_DIRECTORY) > m.size) return;
		const auto *exp = reinterpret_cast<const IMAGE_EXPORT_DIRECTORY *>(base + expDir.VirtualAddress);
		if (exp->NumberOfNames == 0u || exp->NumberOfFunctions == 0u) return;
		if (exp->AddressOfNames + exp->NumberOfNames * 4u > m.size) return;
		if (exp->AddressOfNameOrdinals + exp->NumberOfNames * 2u > m.size) return;
		if (exp->AddressOfFunctions + exp->NumberOfFunctions * 4u > m.size) return;
		const auto *names = reinterpret_cast<const uint32_t *>(base + exp->AddressOfNames);
		const auto *ords  = reinterpret_cast<const uint16_t *>(base + exp->AddressOfNameOrdinals);
		const auto *funcs = reinterpret_cast<const uint32_t *>(base + exp->AddressOfFunctions);
		uint32_t bestDist = 0x4000u;
		const char *bestName = nullptr;
		const uint32_t limit = (exp->NumberOfNames < 16384u) ? exp->NumberOfNames : 16384u;
		for (uint32_t i = 0; i < limit; ++i) {
			const uint16_t ord = ords[i];
			if (ord >= exp->NumberOfFunctions) continue;
			const uint32_t fnRva = funcs[ord];
			if (fnRva == 0u || fnRva > rva) continue;
			const uint32_t dist = rva - fnRva;
			if (dist < bestDist) {
				const uint32_t nRva = names[i];
				if (nRva > 0u && nRva + 4u < m.size) {
					bestDist = dist;
					bestName = reinterpret_cast<const char *>(base + nRva);
				}
			}
		}
		if (bestName && bestName[0])
			_snprintf_s(buf, bufSz, _TRUNCATE, "%s+0x%X", bestName, bestDist);
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		buf[0] = '\0';
	}
}

bool IsTrivialRootFrame(const char *modName) noexcept
{
	return _stricmp(modName, "ntdll.dll") == 0 || _stricmp(modName, "kernel32.dll") == 0;
}

void WalkSuspendedStackSeh(uintptr_t esp, uintptr_t ebp, uintptr_t stackLo, uintptr_t stackHi, ProfSample &s)
{
	__try {
		if (stackHi > stackLo + 8u && esp >= stackLo && esp < stackHi) {
			uintptr_t prevEbp = 0;
			while (s.depth < kMaxStackDepth &&
			       ebp >= esp && ebp > prevEbp &&
			       ebp <= stackHi - 8u && (ebp & 3u) == 0u) {
				const uintptr_t nextEbp = *reinterpret_cast<const uint32_t *>(ebp);
				const uintptr_t retAddr = *reinterpret_cast<const uint32_t *>(ebp + 4u);
				if (retAddr < 0x00400000u || retAddr >= 0x7FFF0000u) break;
				s.frames[s.depth++] = retAddr;
				prevEbp = ebp;
				ebp     = nextEbp;
			}
			if (s.depth == 1u && !g_startMods.empty()) {
				const uintptr_t scanEnd = (esp + 128u < stackHi) ? (esp + 128u) : stackHi;
				for (uintptr_t sp = esp; sp + 4u <= scanEnd && s.depth < 3u; sp += 4u) {
					const uintptr_t cand = *reinterpret_cast<const uint32_t *>(sp);
					if (cand == s.frames[0]) continue;
					const ModuleSpan *m = FindMod(g_startMods, cand);
					if (m && m->execLo != 0u && cand >= m->execLo && cand < m->execHi)
						s.frames[s.depth++] = cand;
				}
			}
		}
	} __except (EXCEPTION_EXECUTE_HANDLER) {}
}

DWORD WINAPI CpuSamplerProc(LPVOID)
{
	g_profSelfTid = GetCurrentThreadId();
	uintptr_t stackLo = 0, stackHi = 0;
	while (!g_profStop.load(std::memory_order_relaxed) && IsDebugSessionActive()) {
		Sleep(2);
		if (g_profStop.load(std::memory_order_relaxed) || !g_profSimH) break;
		if (g_simInPaceSleep.load(std::memory_order_relaxed)) {
			++g_sleepCnt;
			continue;
		}
		if (g_samples.size() >= kMaxProfSamples) continue;

		ProfSample s{};
		s.phase = g_simCpuPhase.load(std::memory_order_relaxed);
		if (s.phase >= kSimPhaseCount) s.phase = kSimPhaseGame;

		if (SuspendThread(g_profSimH) != static_cast<DWORD>(-1)) {
			CONTEXT ctx{};
			ctx.ContextFlags = CONTEXT_CONTROL;
			if (GetThreadContext(g_profSimH, &ctx) && ctx.Eip != 0u) {
				s.frames[0] = static_cast<uintptr_t>(ctx.Eip);
				s.depth     = 1u;
				const uintptr_t esp = static_cast<uintptr_t>(ctx.Esp);
				if (esp < stackLo || esp >= stackHi) {
					MEMORY_BASIC_INFORMATION mbi{};
					if (VirtualQuery(reinterpret_cast<LPCVOID>(esp), &mbi, sizeof(mbi)) &&
					    mbi.State == MEM_COMMIT &&
					    (mbi.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE))) {
						stackLo = reinterpret_cast<uintptr_t>(mbi.BaseAddress);
						stackHi = stackLo + static_cast<uintptr_t>(mbi.RegionSize);
					} else {
						stackLo = 0; stackHi = 0;
					}
				}
				WalkSuspendedStackSeh(esp, static_cast<uintptr_t>(ctx.Ebp), stackLo, stackHi, s);
			}
			ResumeThread(g_profSimH);
		}
		if (s.depth > 0u)
			g_samples.push_back(s);
	}
	return 0;
}

} // namespace

void StartCpuProfiler(uint32_t simTid)
{
	StopCpuProfiler();
	g_samples.clear();
	g_samples.reserve(16384u);
	g_sleepCnt   = 0;
	g_profSimTid = simTid;
	g_startMods  = SnapshotModules();
	g_startThreads = SnapshotThreads();
	QueryPerformanceCounter(&g_startQpc);
	g_profStop.store(false, std::memory_order_release);
	g_profSimH = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, FALSE, simTid);
	if (g_profSimH)
		g_profThread = CreateThread(nullptr, 0, CpuSamplerProc, nullptr, 0, nullptr);
}

void StopCpuProfiler()
{
	g_profStop.store(true, std::memory_order_release);
	if (g_profThread) {
		WaitForSingleObject(g_profThread, 300);
		CloseHandle(g_profThread);
		g_profThread = nullptr;
	}
	if (g_profSimH) {
		CloseHandle(g_profSimH);
		g_profSimH = nullptr;
	}
	QueryPerformanceCounter(&g_stopQpc);
}

void AppendCpuProfilerReport(std::string &out, double avgSimWorkMs)
{
	StopCpuProfiler();
	const auto endMods    = SnapshotModules();
	const auto endThreads = SnapshotThreads();
	const auto &modsRef   = endMods.empty() ? g_startMods : endMods;

	LARGE_INTEGER freq{};
	QueryPerformanceFrequency(&freq);
	const double wallMs = (freq.QuadPart > 0 && g_stopQpc.QuadPart > g_startQpc.QuadPart)
		? (static_cast<double>(g_stopQpc.QuadPart - g_startQpc.QuadPart) * 1000.0 / static_cast<double>(freq.QuadPart))
		: 0.0;

	char line[384]{};

	// --- [7f] Process-wide per-thread & per-plugin CPU usage (exact OS kernel+user times) ---
	if (!endThreads.empty() && wallMs > 100.0) {
		std::unordered_map<uint32_t, ThreadSnap> startMap;
		for (const auto &t : g_startThreads) startMap[t.tid] = t;

		struct ThreadDelta {
			uint32_t    tid    = 0;
			double      userMs = 0.0;
			double      kernMs = 0.0;
			double      totMs  = 0.0;
			std::string mod;
			std::string label;
		};
		std::vector<ThreadDelta> deltas;
		std::unordered_map<std::string, double> modCpuMs;
		double totalProcMs = 0.0, simCpuMs = 0.0, rtCpuMs = 0.0;
		const uint32_t rtTid = g_renderThreadId.load(std::memory_order_relaxed);

		for (const auto &et : endThreads) {
			uint64_t dk = et.kern100, du = et.user100;
			auto it = startMap.find(et.tid);
			if (it != startMap.end()) {
				dk = (et.kern100 >= it->second.kern100) ? (et.kern100 - it->second.kern100) : 0u;
				du = (et.user100 >= it->second.user100) ? (et.user100 - it->second.user100) : 0u;
			}
			const double uMs = static_cast<double>(du) * 0.0001;
			const double kMs = static_cast<double>(dk) * 0.0001;
			const double tMs = uMs + kMs;
			if (tMs < 0.5) continue;
			totalProcMs += tMs;
			if (et.tid == g_profSimTid) simCpuMs = tMs;
			if (et.tid == rtTid)        rtCpuMs  = tMs;

			const ModuleSpan *m = FindMod(modsRef, et.startAdr);
			std::string modName = m ? m->name : "unknown";
			char lbl[96]{};
			if (et.tid == g_profSimTid)
				_snprintf_s(lbl, sizeof(lbl), _TRUNCATE, "SimThread (%s)", modName.c_str());
			else if (et.tid == rtTid)
				_snprintf_s(lbl, sizeof(lbl), _TRUNCATE, "RenderThread (%s)", modName.c_str());
			else if (et.tid == g_profSelfTid)
				_snprintf_s(lbl, sizeof(lbl), _TRUNCATE, "McCpuSampler");
			else if (m)
				_snprintf_s(lbl, sizeof(lbl), _TRUNCATE, "%s+0x%X", m->name, static_cast<uint32_t>(et.startAdr - m->base));
			else
				_snprintf_s(lbl, sizeof(lbl), _TRUNCATE, "0x%08X", static_cast<uint32_t>(et.startAdr));

			modCpuMs[modName] += tMs;
			deltas.push_back({ et.tid, uMs, kMs, tMs, modName, lbl });
		}
		std::sort(deltas.begin(), deltas.end(), [](const auto &a, const auto &b) { return a.totMs > b.totMs; });
		std::vector<std::pair<std::string, double>> modList(modCpuMs.begin(), modCpuMs.end());
		std::sort(modList.begin(), modList.end(), [](const auto &a, const auto &b) { return a.second > b.second; });

		out += "\n[7f. PROCESS CPU BY THREAD & PLUGIN (OS ThreadTimes)]\n";
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  Wall=%.0fms | TotalProcCPU=%.0fms (%.2f cores) | SimThread=%.0fms (%.1f%%) | RenderThread=%.0fms (%.1f%%) | ActiveThreads=%zu/%zu\n  By StartModule:",
		            wallMs, totalProcMs, totalProcMs / wallMs,
		            simCpuMs, 100.0 * simCpuMs / wallMs,
		            rtCpuMs, 100.0 * rtCpuMs / wallMs,
		            deltas.size(), endThreads.size());
		out += line;
		for (size_t i = 0; i < modList.size() && i < 12u; ++i) {
			_snprintf_s(line, sizeof(line), _TRUNCATE, " %s=%.0fms(%.1f%%)",
			            modList[i].first.c_str(), modList[i].second,
			            (totalProcMs > 0.0) ? (100.0 * modList[i].second / totalProcMs) : 0.0);
			out += line;
		}
		out += "\n  Top Busiest Threads:\n";
		for (size_t i = 0; i < deltas.size() && i < 15u; ++i) {
			const auto &d = deltas[i];
			_snprintf_s(line, sizeof(line), _TRUNCATE,
			            "    TID=%-6u %6.0fms (%5.1f%% core) [U=%5.0f K=%4.0f]  %s\n",
			            d.tid, d.totMs, 100.0 * d.totMs / wallMs, d.userMs, d.kernMs, d.label.c_str());
			out += line;
		}
	}

	// --- [7g] & [7h] SimThread EIP + Call-Stack Profiler ---
	if (!g_samples.empty()) {
		struct FnStat {
			uint32_t    selfCnt   = 0;
			uint32_t    inclCnt   = 0;
			uint32_t    phaseCnt[kSimPhaseCount]{};
			uintptr_t   sampleIp  = 0;
			const ModuleSpan *mod = nullptr;
			std::unordered_map<uint64_t, uint32_t> callers;
		};
		std::unordered_map<std::string, uint32_t> modSelf, modIncl;
		std::unordered_map<std::string, uint32_t> phaseMod[kSimPhaseCount];
		uint32_t phaseTot[kSimPhaseCount]{};
		std::unordered_map<uint64_t, FnStat> fnMap;
		uint64_t depthSum = 0;

		auto makeBucketKey = [&](uintptr_t ip, const ModuleSpan *&outMod) -> uint64_t {
			outMod = FindMod(modsRef, ip);
			if (!outMod) return (ip & ~0x3Full);
			const uint32_t rvaB = static_cast<uint32_t>(ip - outMod->base) & ~0x3Fu;
			return (static_cast<uint64_t>(outMod->base) << 32u) | rvaB;
		};

		for (const auto &s : g_samples) {
			depthSum += s.depth;
			const uint8_t ph = (s.phase < kSimPhaseCount) ? s.phase : 0u;
			++phaseTot[ph];

			const ModuleSpan *m0 = nullptr;
			const uint64_t k0 = makeBucketKey(s.frames[0], m0);
			const char *m0Name = m0 ? m0->name : "unknown";
			++modSelf[m0Name];
			++phaseMod[ph][m0Name];

			auto &st0 = fnMap[k0];
			++st0.selfCnt;
			++st0.phaseCnt[ph];
			if (st0.sampleIp == 0) { st0.sampleIp = s.frames[0]; st0.mod = m0; }
			if (s.depth >= 2u) {
				const ModuleSpan *mc1 = nullptr;
				const uint64_t kc1 = makeBucketKey(s.frames[1], mc1);
				++st0.callers[kc1];
			}

			// Inclusive accounting (deduplicate modules & buckets within a single stack sample).
			std::string seenMods[kMaxStackDepth];
			uint32_t seenModCnt = 0;
			uint64_t seenKeys[kMaxStackDepth]{};
			uint32_t seenKeyCnt = 0;
			for (uint8_t d = 0; d < s.depth; ++d) {
				const ModuleSpan *md = nullptr;
				const uint64_t kd = makeBucketKey(s.frames[d], md);
				const char *mdName = md ? md->name : "unknown";
				bool dupM = false;
				for (uint32_t i = 0; i < seenModCnt; ++i)
					if (seenMods[i] == mdName) { dupM = true; break; }
				if (!dupM) {
					seenMods[seenModCnt++] = mdName;
					++modIncl[mdName];
				}
				bool dupK = false;
				for (uint32_t i = 0; i < seenKeyCnt; ++i)
					if (seenKeys[i] == kd) { dupK = true; break; }
				if (!dupK) {
					seenKeys[seenKeyCnt++] = kd;
					auto &std_ = fnMap[kd];
					++std_.inclCnt;
					if (std_.sampleIp == 0) { std_.sampleIp = s.frames[d]; std_.mod = md; }
				}
			}
		}

		const double totS = static_cast<double>(g_samples.size());
		const double busyPct = (g_samples.size() + g_sleepCnt > 0u)
			? (100.0 * totS / static_cast<double>(g_samples.size() + g_sleepCnt)) : 100.0;
		const double sampHz = (wallMs > 100.0)
			? (static_cast<double>(g_samples.size() + g_sleepCnt) * 1000.0 / wallMs) : 0.0;

		out += "\n[7g. SIM THREAD CPU HOTSPOTS (SELF vs INCLUSIVE & PHASES)]\n";
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  Samples: active=%zu paceSleep=%u (SimCPU active=%.1f%%, rate=%.0fHz, avgStack=%.1f)\n  By Module (Self%% / Incl%%):",
		            g_samples.size(), g_sleepCnt, busyPct, sampHz, static_cast<double>(depthSum) / totS);
		out += line;

		std::vector<std::pair<std::string, uint32_t>> modOrder(modSelf.begin(), modSelf.end());
		for (const auto &kv : modIncl)
			if (modSelf.find(kv.first) == modSelf.end()) modOrder.push_back({ kv.first, 0u });
		std::sort(modOrder.begin(), modOrder.end(), [&](const auto &a, const auto &b) {
			if (a.second != b.second) return a.second > b.second;
			return modIncl[a.first] > modIncl[b.first];
		});
		for (size_t i = 0; i < modOrder.size() && i < 14u; ++i) {
			const double sPct = 100.0 * modOrder[i].second / totS;
			const double iPct = 100.0 * modIncl[modOrder[i].first] / totS;
			_snprintf_s(line, sizeof(line), _TRUNCATE, " %s=%.1f%%/%.1f%%", modOrder[i].first.c_str(), sPct, iPct);
			out += line;
		}
		out += "\n  By Sim Phase:\n";
		static const char *kPhaseNames[kSimPhaseCount] = { "Game+List", "Scene3D+HUD", "End->Pres", "Present" };
		for (uint32_t p = 0; p < kSimPhaseCount; ++p) {
			if (phaseTot[p] == 0u) continue;
			_snprintf_s(line, sizeof(line), _TRUNCATE, "    %-11s %5.1f%% (%4u):",
			            kPhaseNames[p], 100.0 * phaseTot[p] / totS, phaseTot[p]);
			out += line;
			std::vector<std::pair<std::string, uint32_t>> pm(phaseMod[p].begin(), phaseMod[p].end());
			std::sort(pm.begin(), pm.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
			for (size_t i = 0; i < pm.size() && i < 6u; ++i) {
				_snprintf_s(line, sizeof(line), _TRUNCATE, " %s=%.1f%%", pm[i].first.c_str(), 100.0 * pm[i].second / phaseTot[p]);
				out += line;
			}
			out += "\n";
		}

		// Top 30 Self-Time Hot Functions (64B buckets + symbol + top caller).
		std::vector<std::pair<uint64_t, const FnStat *>> selfList, inclList;
		selfList.reserve(fnMap.size());
		inclList.reserve(fnMap.size());
		for (const auto &kv : fnMap) {
			if (kv.second.selfCnt > 0u) selfList.push_back({ kv.first, &kv.second });
			if (kv.second.inclCnt > 0u) inclList.push_back({ kv.first, &kv.second });
		}
		std::sort(selfList.begin(), selfList.end(), [](const auto &a, const auto &b) { return a.second->selfCnt > b.second->selfCnt; });
		std::sort(inclList.begin(), inclList.end(), [](const auto &a, const auto &b) { return a.second->inclCnt > b.second->inclCnt; });

		auto fmtFn = [&](const FnStat &st, char *dst, size_t dstSz) {
			if (!st.mod) {
				_snprintf_s(dst, dstSz, _TRUNCATE, "0x%08X", static_cast<uint32_t>(st.sampleIp));
				return;
			}
			const uint32_t rva = static_cast<uint32_t>(st.sampleIp - st.mod->base);
			char sym[80]{};
			ResolveSymbolName(*st.mod, rva, sym, sizeof(sym));
			if (sym[0])
				_snprintf_s(dst, dstSz, _TRUNCATE, "%s+0x%X (%s)", st.mod->name, rva, sym);
			else
				_snprintf_s(dst, dstSz, _TRUNCATE, "%s+0x%X", st.mod->name, rva);
		};

		out += "\n[7h. SIM THREAD TOP HOT FUNCTIONS (64B buckets + callers)]\n";
		out += "  Top 30 Self-Time Functions:\n";
		static const char *kPhaseTag[kSimPhaseCount] = { "GAME", "SCEN", "E2PR", "PRES" };
		for (size_t i = 0; i < selfList.size() && i < 30u; ++i) {
			const FnStat &st = *selfList[i].second;
			uint32_t bestPh = 0u;
			for (uint32_t p = 1u; p < kSimPhaseCount; ++p)
				if (st.phaseCnt[p] > st.phaseCnt[bestPh]) bestPh = p;
			char fnLbl[128]{}, callerLbl[96]{};
			fmtFn(st, fnLbl, sizeof(fnLbl));
			uint64_t topCk = 0; uint32_t topCc = 0;
			for (const auto &ck : st.callers)
				if (ck.second > topCc) { topCc = ck.second; topCk = ck.first; }
			if (topCc > 0u) {
				auto cit = fnMap.find(topCk);
				if (cit != fnMap.end()) fmtFn(cit->second, callerLbl, sizeof(callerLbl));
			}
			const double pct   = 100.0 * st.selfCnt / totS;
			const double estMs = (avgSimWorkMs > 0.0) ? (avgSimWorkMs * st.selfCnt / totS) : 0.0;
			if (callerLbl[0]) {
				_snprintf_s(line, sizeof(line), _TRUNCATE,
				            "    %5.1f%% (%4.2fms) [%s] %-46s (%u) <- %s\n",
				            pct, estMs, kPhaseTag[bestPh], fnLbl, st.selfCnt, callerLbl);
			} else {
				_snprintf_s(line, sizeof(line), _TRUNCATE,
				            "    %5.1f%% (%4.2fms) [%s] %-46s (%u)\n",
				            pct, estMs, kPhaseTag[bestPh], fnLbl, st.selfCnt);
			}
			out += line;
		}

		out += "  Top 15 Inclusive Call-Stack Hotspots (non-OS root):\n";
		uint32_t shownIncl = 0;
		for (size_t i = 0; i < inclList.size() && shownIncl < 15u; ++i) {
			const FnStat &st = *inclList[i].second;
			if (st.mod && IsTrivialRootFrame(st.mod->name)) continue;
			char fnLbl[128]{};
			fmtFn(st, fnLbl, sizeof(fnLbl));
			_snprintf_s(line, sizeof(line), _TRUNCATE,
			            "    Incl=%5.1f%% Self=%4.1f%%  %s (%u)\n",
			            100.0 * st.inclCnt / totS, 100.0 * st.selfCnt / totS, fnLbl, st.inclCnt);
			out += line;
			++shownIncl;
		}
	}

	// --- [7i] Loaded Non-System Plugins & Game Modules (Base + Size) ---
	if (!modsRef.empty()) {
		out += "\n[7i. LOADED PLUGINS & GAME MODULES]\n";
		uint32_t col = 0;
		for (const auto &m : modsRef) {
			if (m.isSystem) continue;
			_snprintf_s(line, sizeof(line), _TRUNCATE, "  %-28s base=0x%08X size=%uKB",
			            m.name, static_cast<uint32_t>(m.base), m.size >> 10u);
			out += line;
			if ((++col & 1u) == 0u) out += "\n";
			else                    out += " |";
		}
		if ((col & 1u) != 0u) out += "\n";
	}

	// Release all profiling memory when session ends (0 bytes idle RAM).
	std::vector<ProfSample>().swap(g_samples);
	std::vector<ModuleSpan>().swap(g_startMods);
	std::vector<ThreadSnap>().swap(g_startThreads);
}

} // namespace mc
