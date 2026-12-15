// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "job_system.h"
#include "log.h"

#include <algorithm>
#include <intrin.h>
#include <process.h>
#include <windows.h>

namespace mc {

namespace {

using WaitOnAddressFn      = BOOL(WINAPI *)(volatile void *, void *, SIZE_T, DWORD);
using WakeByAddressSingleFn = void(WINAPI *)(void *);
using WakeByAddressAllFn    = void(WINAPI *)(void *);

uint32_t DetectWorkerCount()
{
	DWORD len = 0;
	GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
	uint32_t cores = 0;
	if (len > 0 && len < 65536u) {
		auto *buf = static_cast<uint8_t *>(HeapAlloc(GetProcessHeap(), 0, len));
		if (buf) {
			if (GetLogicalProcessorInformationEx(RelationProcessorCore,
			                                     reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf), &len)) {
				DWORD off = 0;
				while (off < len) {
					auto *info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf + off);
					if (info->Relationship == RelationProcessorCore)
						++cores;
					if (info->Size == 0) break;
					off += info->Size;
				}
			}
			HeapFree(GetProcessHeap(), 0, buf);
		}
	}
	if (cores == 0) {
		SYSTEM_INFO si{};
		GetSystemInfo(&si);
		cores = (std::max)(1u, static_cast<uint32_t>(si.dwNumberOfProcessors / 2u));
	}
	// Reserve 2 cores for SimThread + RenderThread (+OS/DWM headroom): on <=4-core VMs/CPUs,
	// spawning a worker causes 5-15ms WaitOnAddress preemption stalls in ParallelFor -> run inline.
	if (cores <= 4u) return 0u;
	return (std::min)(cores - 2u, 4u);
}

DWORD_PTR DetectSimL3AffinityMask()
{
	DWORD_PTR procMask = 0, sysMask = 0;
	if (!GetProcessAffinityMask(GetCurrentProcess(), &procMask, &sysMask) || procMask == 0)
		return 0;
	const DWORD curCpu = GetCurrentProcessorNumber();
	if (curCpu >= sizeof(DWORD_PTR) * 8u) return 0;
	const DWORD_PTR curBit = (static_cast<DWORD_PTR>(1u) << curCpu);
	DWORD len = 0;
	GetLogicalProcessorInformationEx(RelationCache, nullptr, &len);
	DWORD_PTR bestMask = 0;
	if (len > 0 && len < 65536u) {
		auto *buf = static_cast<uint8_t *>(HeapAlloc(GetProcessHeap(), 0, len));
		if (buf) {
			if (GetLogicalProcessorInformationEx(RelationCache,
			                                     reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf), &len)) {
				DWORD off = 0;
				while (off < len) {
					auto *info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf + off);
					if (info->Relationship == RelationCache && info->Cache.Level == 3u) {
						const DWORD_PTR m = static_cast<DWORD_PTR>(info->Cache.GroupMask.Mask) & procMask;
						if ((m & curBit) != 0) { bestMask = m; break; }
					}
					if (info->Size == 0) break;
					off += info->Size;
				}
			}
			HeapFree(GetProcessHeap(), 0, buf);
		}
	}
	// Only pin if the L3 group has >= 6 logical CPUs (keeps workers on the same CCD as SimThread on dual-CCD Ryzen).
	uint32_t bits = 0;
	for (DWORD_PTR x = bestMask; x != 0; x &= (x - 1)) ++bits;
	return (bits >= 6u) ? bestMask : 0;
}

struct WorkerArg {
	JobSystem *self;
	uint32_t   idx;
};

} // namespace

JobSystem &JobSystem::Instance()
{
	static JobSystem s_inst;
	return s_inst;
}

void JobSystem::InitLazy()
{
	if (InterlockedCompareExchange(&m_state, 1, 0) != 0) {
		while (InterlockedCompareExchange(&m_state, 2, 2) == 1)
			YieldProcessor();
		return;
	}

	m_mainMxcsr = _mm_getcsr();
	m_shutdown  = 0;

	HMODULE synch = GetModuleHandleA("api-ms-win-core-synch-l1-2-0.dll");
	if (!synch) synch = LoadLibraryA("api-ms-win-core-synch-l1-2-0.dll");
	m_synchMod = synch;
	if (synch) {
		m_fnWait    = reinterpret_cast<void *>(GetProcAddress(synch, "WaitOnAddress"));
		m_fnWakeOne = reinterpret_cast<void *>(GetProcAddress(synch, "WakeByAddressSingle"));
		m_fnWakeAll = reinterpret_cast<void *>(GetProcAddress(synch, "WakeByAddressAll"));
	}
	if (!m_fnWait || !m_fnWakeAll) {
		m_srwLock = new SRWLOCK(SRWLOCK_INIT);
		m_cvWave  = new CONDITION_VARIABLE(CONDITION_VARIABLE_INIT);
		m_cvDone  = new CONDITION_VARIABLE(CONDITION_VARIABLE_INIT);
	}

	const uint32_t target = DetectWorkerCount();
	const DWORD_PTR l3Mask = DetectSimL3AffinityMask();
	uint32_t spawned = 0;
	for (uint32_t i = 0; i < target; ++i) {
		auto *arg = new WorkerArg{ this, i };
		uintptr_t h = _beginthreadex(nullptr, 512u * 1024u, &WorkerProc, arg,
		                             STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
		if (h) {
			HANDLE th = reinterpret_cast<HANDLE>(h);
			SetThreadPriority(th, THREAD_PRIORITY_ABOVE_NORMAL);
			if (l3Mask != 0) SetThreadAffinityMask(th, l3Mask);
			m_threads[spawned++] = th;
		} else {
			delete arg;
		}
	}
	m_workerCount = spawned;
	InterlockedExchange(&m_state, 2);
	LogInfo("JobSystem: started %u workers (%s, l3Pin=%d)", m_workerCount, m_fnWait ? "WaitOnAddress" : "SRW+CV", l3Mask ? 1 : 0);
}

void JobSystem::Shutdown()
{
	if (InterlockedCompareExchange(&m_state, 3, 2) != 2)
		return;

	InterlockedExchange(&m_shutdown, 1);
	InterlockedIncrement(&m_waveGen);
	if (m_fnWakeAll) {
		reinterpret_cast<WakeByAddressAllFn>(m_fnWakeAll)(const_cast<LONG *>(&m_waveGen));
	} else if (m_cvWave) {
		WakeAllConditionVariable(static_cast<PCONDITION_VARIABLE>(m_cvWave));
	}

	for (uint32_t i = 0; i < m_workerCount; ++i) {
		if (m_threads[i]) {
			WaitForSingleObject(static_cast<HANDLE>(m_threads[i]), 2000);
			CloseHandle(static_cast<HANDLE>(m_threads[i]));
			m_threads[i] = nullptr;
		}
	}
	m_workerCount = 0;
	delete static_cast<SRWLOCK *>(m_srwLock);
	delete static_cast<CONDITION_VARIABLE *>(m_cvWave);
	delete static_cast<CONDITION_VARIABLE *>(m_cvDone);
	m_srwLock = m_cvWave = m_cvDone = nullptr;
}

unsigned __stdcall JobSystem::WorkerProc(void *param)
{
	auto *arg = static_cast<WorkerArg *>(param);
	JobSystem *self = arg->self;
	const uint32_t idx = arg->idx;
	delete arg;
	self->WorkerLoop(idx);
	return 0;
}

void JobSystem::RunChunkSeh(RangeFn fn, uint32_t begin, uint32_t end, void *ctx)
{
	__try {
		fn(begin, end, ctx);
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		InterlockedIncrement(&m_faultCount);
	}
}

void JobSystem::WorkerLoop(uint32_t)
{
	_mm_setcsr(m_mainMxcsr);
	LONG seenGen = 0;

	while (InterlockedCompareExchange(&m_shutdown, 0, 0) == 0) {
		LONG curGen = InterlockedCompareExchange(&m_waveGen, 0, 0);
		if (curGen == seenGen) {
			// Short user-mode spin (~2 us) before kernel WaitOnAddress park cuts fork-join latency from ~30 us to ~1.5 us.
			bool woke = false;
			const int maxSpins = (m_workerCount <= 2u) ? 32 : 256;
			for (int spin = 0; spin < maxSpins; ++spin) {
				YieldProcessor();
				curGen = InterlockedCompareExchange(&m_waveGen, 0, 0);
				if (curGen != seenGen) {
					woke = true;
					break;
				}
			}
			if (woke) {
				// Fall through directly into work execution without kernel sleep.
			} else {
				if (m_fnWait) {
					reinterpret_cast<WaitOnAddressFn>(m_fnWait)(&m_waveGen, &seenGen, sizeof(LONG), INFINITE);
				} else if (m_srwLock && m_cvWave) {
					AcquireSRWLockExclusive(static_cast<PSRWLOCK>(m_srwLock));
					if (InterlockedCompareExchange(&m_waveGen, 0, 0) == seenGen && !m_shutdown)
						SleepConditionVariableSRW(static_cast<PCONDITION_VARIABLE>(m_cvWave),
						                          static_cast<PSRWLOCK>(m_srwLock), INFINITE, 0);
					ReleaseSRWLockExclusive(static_cast<PSRWLOCK>(m_srwLock));
				}
				continue;
			}
		}
		seenGen = curGen;
		if (InterlockedCompareExchange(&m_shutdown, 0, 0) != 0)
			break;

		WaveSlot &slot = m_waves[static_cast<uint32_t>(curGen) & (kWaveRing - 1u)];
		// Fast skip if main thread / earlier workers already drained this wave (zero touch of caller ctx!).
		if (InterlockedCompareExchange(&slot.gen, 0, 0) != curGen ||
		    InterlockedCompareExchange(&slot.chunksLeft, 0, 0) <= 0) {
			continue;
		}
		InterlockedIncrement(&slot.activeRefs);
		if (InterlockedCompareExchange(&slot.gen, 0, 0) == curGen) {
			const uint32_t total = slot.total;
			const uint32_t grain = slot.grain;
			RangeFn fn = slot.fn;
			void *ctx  = slot.ctx;

			for (;;) {
				const uint32_t start = static_cast<uint32_t>(InterlockedExchangeAdd(&slot.nextIdx, static_cast<LONG>(grain)));
				if (start >= total)
					break;
				const uint32_t end = (std::min)(start + grain, total);
				RunChunkSeh(fn, start, end, ctx);
				if (InterlockedDecrement(&slot.chunksLeft) == 0) {
					if (m_fnWakeAll)
						reinterpret_cast<WakeByAddressAllFn>(m_fnWakeAll)(const_cast<LONG *>(&slot.chunksLeft));
					else if (m_cvDone)
						WakeAllConditionVariable(static_cast<PCONDITION_VARIABLE>(m_cvDone));
				}
			}
		}
		InterlockedDecrement(&slot.activeRefs);
	}
}

void JobSystem::ParallelFor(uint32_t count, uint32_t grain, RangeFn fn, void *ctx)
{
	if (!fn || count == 0)
		return;
	if (grain == 0) grain = 1;

	// Single-thread fast path for small workloads or after repeated SEH faults.
	if (count <= grain || InterlockedCompareExchange(&m_faultCount, 0, 0) >= 3) {
		fn(0, count, ctx);
		return;
	}

	if (InterlockedCompareExchange(&m_state, 0, 0) == 0)
		InitLazy();
	if (m_workerCount == 0 || InterlockedCompareExchange(&m_busy, 1, 0) != 0) {
		// Reentrant or concurrent caller (e.g. RenderThread while SimThread runs a wave): run inline safely.
		fn(0, count, ctx);
		return;
	}

	const uint32_t totalChunks = (count + grain - 1u) / grain;
	const LONG nextGen = InterlockedCompareExchange(&m_waveGen, 0, 0) + 1;
	WaveSlot &slot = m_waves[static_cast<uint32_t>(nextGen) & (kWaveRing - 1u)];

	// Invalidate slot.gen BEFORE waiting on activeRefs so no straggler from 16 waves ago can enter while mutating.
	InterlockedExchange(&slot.gen, 0);
	while (InterlockedCompareExchange(&slot.activeRefs, 0, 0) > 0)
		YieldProcessor();

	slot.fn    = fn;
	slot.ctx   = ctx;
	slot.total = count;
	slot.grain = grain;
	InterlockedExchange(&slot.nextIdx, 0);
	InterlockedExchange(&slot.chunksLeft, static_cast<LONG>(totalChunks));
	InterlockedExchange(&slot.gen, nextGen);
	InterlockedExchange(&m_waveGen, nextGen);

	if (totalChunks == 2u && m_fnWakeOne) {
		reinterpret_cast<WakeByAddressSingleFn>(m_fnWakeOne)(const_cast<LONG *>(&m_waveGen));
	} else if (m_fnWakeAll) {
		reinterpret_cast<WakeByAddressAllFn>(m_fnWakeAll)(const_cast<LONG *>(&m_waveGen));
	} else if (m_cvWave) {
		AcquireSRWLockExclusive(static_cast<PSRWLOCK>(m_srwLock));
		ReleaseSRWLockExclusive(static_cast<PSRWLOCK>(m_srwLock));
		WakeAllConditionVariable(static_cast<PCONDITION_VARIABLE>(m_cvWave));
	}

	// Main thread helps drain chunks while workers run.
	for (;;) {
		const uint32_t start = static_cast<uint32_t>(InterlockedExchangeAdd(&slot.nextIdx, static_cast<LONG>(grain)));
		if (start >= count)
			break;
		const uint32_t end = (std::min)(start + grain, count);
		fn(start, end, ctx);
		InterlockedDecrement(&slot.chunksLeft);
	}

	// Wait strictly for all chunks to complete (spin ~40 us before kernel WaitOnAddress to avoid 15ms wake stalls).
	LONG rem = InterlockedCompareExchange(&slot.chunksLeft, 0, 0);
	for (int spin = 0; rem > 0 && spin < 4096; ++spin) {
		YieldProcessor();
		rem = InterlockedCompareExchange(&slot.chunksLeft, 0, 0);
	}
	while (rem > 0) {
		if (m_fnWait) {
			reinterpret_cast<WaitOnAddressFn>(m_fnWait)(&slot.chunksLeft, &rem, sizeof(LONG), 10);
		} else if (m_srwLock && m_cvDone) {
			AcquireSRWLockExclusive(static_cast<PSRWLOCK>(m_srwLock));
			if (InterlockedCompareExchange(&slot.chunksLeft, 0, 0) > 0)
				SleepConditionVariableSRW(static_cast<PCONDITION_VARIABLE>(m_cvDone),
				                          static_cast<PSRWLOCK>(m_srwLock), 10, 0);
			ReleaseSRWLockExclusive(static_cast<PSRWLOCK>(m_srwLock));
		} else {
			YieldProcessor();
		}
		rem = InterlockedCompareExchange(&slot.chunksLeft, 0, 0);
	}
	InterlockedExchange(&m_busy, 0);
}

} // namespace mc
