// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <stdint.h>

namespace mc {

// Lock-free fork-join worker pool (lazy-initialized outside DllMain, 64 KB stacks,
// WaitOnAddress with Win7 SRWLOCK+CV fallback, MXCSR synced, SEH-contained).
class JobSystem {
public:
	using RangeFn = void (*)(uint32_t begin, uint32_t end, void *ctx);

	static JobSystem &Instance();

	void InitLazy();
	void Shutdown();

	uint32_t WorkerCount() const { return m_workerCount; }
	void ParallelFor(uint32_t count, uint32_t grain, RangeFn fn, void *ctx);

private:
	JobSystem() = default;
	~JobSystem() { Shutdown(); }

	static unsigned __stdcall WorkerProc(void *param);
	void WorkerLoop(uint32_t workerIdx);
	void RunChunkSeh(RangeFn fn, uint32_t begin, uint32_t end, void *ctx);

	static constexpr uint32_t kMaxWorkers = 5u;
	static constexpr uint32_t kWaveRing   = 16u;

	struct WaveSlot {
		RangeFn       fn         = nullptr;
		void         *ctx        = nullptr;
		uint32_t      total      = 0;
		uint32_t      grain      = 1;
		volatile long gen        = 0;
		volatile long nextIdx    = 0;
		volatile long chunksLeft = 0;
		volatile long activeRefs = 0;
		uint32_t      pad[8]     = {}; // Pad to 64-byte cache line (avoids false sharing & C4324).
	};

	volatile long      m_state       = 0; // 0=uninit, 1=initing, 2=ready, 3=stopped
	uint32_t           m_workerCount = 0;
	void              *m_threads[kMaxWorkers] = {};
	uint32_t           m_mainMxcsr   = 0x1F80u;
	volatile long      m_faultCount  = 0;

	// Lock-free fork-join wave ring (single producer: SimThread).
	// Completion waits strictly on chunksLeft == 0, never on sleeping/preempted idle workers.
	WaveSlot           m_waves[kWaveRing]{};
	volatile long      m_waveGen     = 0;
	volatile long      m_shutdown    = 0;
	volatile long      m_busy        = 0;

	// Fallback sync primitives for Windows 7 (when WaitOnAddress is absent)
	void              *m_synchMod    = nullptr;
	void              *m_fnWait      = nullptr;
	void              *m_fnWakeOne   = nullptr;
	void              *m_fnWakeAll   = nullptr;
	void              *m_srwLock     = nullptr;
	void              *m_cvWave      = nullptr;
	void              *m_cvDone      = nullptr;
};

} // namespace mc
