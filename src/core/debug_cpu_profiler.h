// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <atomic>
#include <stdint.h>
#include <string>

namespace mc {

enum SimCpuPhase : uint8_t {
	kSimPhaseGame      = 0,
	kSimPhaseScene     = 1,
	kSimPhaseEndToPres = 2,
	kSimPhasePresent   = 3,
	kSimPhaseCount     = 4
};

extern std::atomic<uint8_t>  g_simCpuPhase;
extern std::atomic<uint32_t> g_renderThreadId;

inline void SetSimCpuPhase(SimCpuPhase p) noexcept
{
	g_simCpuPhase.store(static_cast<uint8_t>(p), std::memory_order_relaxed);
}

inline void SetRenderThreadId(uint32_t tid) noexcept
{
	g_renderThreadId.store(tid, std::memory_order_relaxed);
}

void StartCpuProfiler(uint32_t simTid);
void StopCpuProfiler();
void AppendCpuProfilerReport(std::string &out, double avgSimWorkMs);

} // namespace mc
