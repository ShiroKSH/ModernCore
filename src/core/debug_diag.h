// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <atomic>
#include <stdint.h>

namespace mc {

// Lock-free zero-overhead diagnostic counters across SimThread and RenderThread.
struct DiagCounters {
	std::atomic<uint32_t> ilFail{ 0 };
	std::atomic<uint32_t> shaderFail{ 0 };
	std::atomic<uint32_t> texCreateFail{ 0 };
	std::atomic<uint32_t> rtvSrvHazard{ 0 };
	std::atomic<uint32_t> readbackCnt{ 0 };
	std::atomic<uint32_t> arenaFail{ 0 };
	std::atomic<uint32_t> dxgiErr{ 0 };
	std::atomic<uint32_t> fontFast{ 0 };
	std::atomic<uint32_t> fontReal{ 0 };
	std::atomic<uint32_t> fontGdiErr{ 0 };
	std::atomic<uint32_t> fanExpand{ 0 };
	std::atomic<uint32_t> clippedClear{ 0 };
	std::atomic<uint32_t> scaledStretch{ 0 };
	std::atomic<uint32_t> camApplied{ 0 };
	std::atomic<uint32_t> camSnaps{ 0 };
	std::atomic<uint32_t> camMismatch{ 0 };
	std::atomic<uint32_t> dynFullUploads{ 0 };
	std::atomic<uint32_t> dynNoOverwrite{ 0 };
	std::atomic<uint32_t> arenaPeakKB{ 0 };
	std::atomic<uint32_t> retainedDraws{ 0 };
	std::atomic<uint32_t> passthroughDraws{ 0 };
	// Per-SimTick QPC accumulators (written/reset strictly on SimThread for SIM_SPIKE breakdown).
	uint64_t              simTexCrQpc = 0;
	uint64_t              simTexUpQpc = 0;
	uint64_t              simPresQpc  = 0;
	uint32_t              simTexCrCnt = 0;
};

DiagCounters &Diag();

// Extended Debug HUD toggle (shows live counters under F10 HUD).
bool UiIsDebugHud();
void UiSetDebugHud(bool on);

// On-demand 1-frame full trace dumper (F9 or /mc dump) -> ModernCore_dump.log.
// Zero cost when idle (single relaxed atomic check).
void RequestFrameDump();
bool IsSimDumpActive();
bool IsRenderDumpActive();

// Called at start/end of Sim frame (PresentInternal) and RenderThread execution (Execute).
void DebugDumpOnSimFrameStart(uint64_t frameId, uint32_t cmdSeq, bool menuActive, bool focused,
                              bool d3dCursor, uint32_t rtW, uint32_t rtH);
void DebugDumpOnSimFrameEnd(uint64_t frameId);
bool DebugDumpBeginRenderExec(uint32_t cmdSeq, bool isReplay);
void DebugDumpEndRenderExec();

void DebugDumpLine(const char *fmt, ...);
void DebugDumpFormatSummary(char *outBuf, size_t outCap);

// Rate-limited anomaly logger (logs first N occurrences to ModernCore.log so logs never flood).
bool ShouldLogAnomaly(std::atomic<uint32_t> &counter, uint32_t maxLogs = 8u);

} // namespace mc
