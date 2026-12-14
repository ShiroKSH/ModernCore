// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "debug_diag.h"
#include "config.h"
#include "log.h"
#include "sentinel.h"
#include "telemetry.h"

#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <windows.h>

namespace mc {

namespace {

DiagCounters g_diag;
std::atomic<bool>     g_debugHud{ false };
std::atomic<bool>     g_dumpRequested{ false };
std::atomic<bool>     g_simDumpActive{ false };
std::atomic<bool>     g_renderDumpActive{ false };
std::atomic<uint32_t> g_dumpTargetSeq{ 0 };
std::atomic<uint64_t> g_dumpSimFrameId{ 0 };

SRWLOCK g_dumpLock = SRWLOCK_INIT;
FILE   *g_dumpFile = nullptr;
char    g_dumpPath[MAX_PATH] = {};

void BuildDumpPath()
{
	if (g_dumpPath[0] != '\0')
		return;
	char tmpDir[MAX_PATH]{};
	if (GetTempPathA(sizeof(tmpDir), tmpDir) > 0)
		_snprintf_s(g_dumpPath, sizeof(g_dumpPath), _TRUNCATE, "%sModernCore_dump.tmp", tmpDir);
	else
		_snprintf_s(g_dumpPath, sizeof(g_dumpPath), _TRUNCATE, "%s\\ModernCore_dump.tmp", PluginDir());
}

void WriteDumpRaw(const char *line)
{
	AcquireSRWLockExclusive(&g_dumpLock);
	if (g_dumpFile) {
		fputs(line, g_dumpFile);
		fputc('\n', g_dumpFile);
	}
	ReleaseSRWLockExclusive(&g_dumpLock);
}

} // namespace

DiagCounters &Diag()
{
	return g_diag;
}

bool UiIsDebugHud()
{
	return g_debugHud.load(std::memory_order_acquire);
}

void UiSetDebugHud(bool on)
{
	g_debugHud.store(on, std::memory_order_release);
}

void RequestFrameDump()
{
	if (g_simDumpActive.load(std::memory_order_acquire) ||
	    g_renderDumpActive.load(std::memory_order_acquire) ||
	    g_dumpTargetSeq.load(std::memory_order_acquire) != 0u) {
		return;
	}
	g_dumpRequested.store(true, std::memory_order_release);
	LogInfo("DebugDump: armed for next Sim+Render frame -> ModernCore_dump.log");
}

bool IsSimDumpActive()
{
	return g_simDumpActive.load(std::memory_order_relaxed);
}

bool IsRenderDumpActive()
{
	return g_renderDumpActive.load(std::memory_order_relaxed);
}

void DebugDumpOnSimFrameStart(uint64_t frameId, uint32_t cmdSeq, bool menuActive, bool focused,
                              bool d3dCursor, uint32_t rtW, uint32_t rtH)
{
	if (!g_dumpRequested.exchange(false, std::memory_order_acq_rel))
		return;
	BuildDumpPath();

	AcquireSRWLockExclusive(&g_dumpLock);
	if (g_dumpFile) {
		fclose(g_dumpFile);
		g_dumpFile = nullptr;
	}
	fopen_s(&g_dumpFile, g_dumpPath, "wb");
	ReleaseSRWLockExclusive(&g_dumpLock);

	if (!g_dumpFile) {
		LogWarn("DebugDump: failed to open %s", g_dumpPath);
		return;
	}

	g_dumpSimFrameId.store(frameId, std::memory_order_release);
	g_dumpTargetSeq.store(cmdSeq, std::memory_order_release);
	g_simDumpActive.store(true, std::memory_order_release);

	TelemetrySnapshot ts{};
	TelemetryRead(ts);
	char summary[512]{};
	DebugDumpFormatSummary(summary, sizeof(summary));

	DebugDumpLine("========================================================================");
	DebugDumpLine("ModernCore by Softik Inquisitor | tg: @softik_inquisitor — Frame Dump (SimFrame=%llu CmdSeq=%u)",
	              static_cast<unsigned long long>(frameId), cmdSeq);
	DebugDumpLine("Config: L=L%u Tear=%d Async=%d Bdl=%d Font=%d D3dxCopy=%d Ret=%d/%d/%d HiZ=%d Decoupled=%d Raw1000=%d WT=%d SimHz=%u Cap=%u",
	              static_cast<unsigned>(SentinelLevel()),
	              g_cfg.allowTearing ? 1 : 0, g_cfg.asyncPresent ? 1 : 0, g_cfg.borderless ? 1 : 0,
	              g_cfg.fontAtlas ? 1 : 0, g_cfg.d3dxGpuCopy ? 1 : 0,
	              g_cfg.retainedStatic ? 1 : 0, g_cfg.retainedDynamic ? 1 : 0, g_cfg.retainedIm3D ? 1 : 0,
	              g_cfg.hiZCulling ? 1 : 0, g_cfg.decoupledTick ? 1 : 0, g_cfg.rawInput1000Hz ? 1 : 0,
	              g_cfg.worldTextGpu ? 1 : 0, g_cfg.simHz, GetMaxFps());
	DebugDumpLine("State: RT=%ux%u MenuActive=%d Focused=%d D3DCursor=%d FreeVA=%uMB RenderFPS=%.1f(1%%=%.1f) SimHz=%.1f(%.2fms) GpuMs=%.2f",
	              rtW, rtH, menuActive ? 1 : 0, focused ? 1 : 0, d3dCursor ? 1 : 0,
	              ts.freeVaMB, ts.renderFps, ts.fps1PctLow, ts.simHz, ts.simMs, ts.gpuMs);
	DebugDumpLine("Counters: %s", summary);
	DebugDumpLine("--- [SIM THREAD EVENTS: ProxyID3DXFont / Clears / Readbacks / Draws] ---");
}

void DebugDumpOnSimFrameEnd(uint64_t frameId)
{
	if (!g_simDumpActive.load(std::memory_order_relaxed))
		return;
	if (g_dumpSimFrameId.load(std::memory_order_acquire) != frameId)
		return;
	g_simDumpActive.store(false, std::memory_order_release);
	DebugDumpLine("--- [END SIM THREAD CAPTURE -> waiting RenderThread CmdSeq=%u] ---",
	              g_dumpTargetSeq.load(std::memory_order_acquire));
}

bool DebugDumpBeginRenderExec(uint32_t cmdSeq, bool isReplay)
{
	const uint32_t target = g_dumpTargetSeq.load(std::memory_order_acquire);
	if (target == 0u || cmdSeq != target || isReplay)
		return false;
	g_renderDumpActive.store(true, std::memory_order_release);
	DebugDumpLine("--- [RENDER THREAD EXECUTE: CmdSeq=%u isReplay=%d] ---", cmdSeq, isReplay ? 1 : 0);
	return true;
}

void DebugDumpEndRenderExec()
{
	if (!g_renderDumpActive.exchange(false, std::memory_order_acq_rel))
		return;
	DebugDumpLine("========================================================================");
	g_dumpTargetSeq.store(0u, std::memory_order_release);

	AcquireSRWLockExclusive(&g_dumpLock);
	if (g_dumpFile) {
		fflush(g_dumpFile);
		fclose(g_dumpFile);
		g_dumpFile = nullptr;
	}
	ReleaseSRWLockExclusive(&g_dumpLock);
	LogInfo("DebugDump: finished writing %s", g_dumpPath);
}

void DebugDumpLine(const char *fmt, ...)
{
	if (!fmt) return;
	if (!g_simDumpActive.load(std::memory_order_relaxed) &&
	    !g_renderDumpActive.load(std::memory_order_relaxed)) {
		return;
	}
	char buf[1024];
	va_list ap;
	va_start(ap, fmt);
	_vsnprintf_s(buf, sizeof(buf), _TRUNCATE, fmt, ap);
	va_end(ap);
	WriteDumpRaw(buf);
}

void DebugDumpFormatSummary(char *outBuf, size_t outCap)
{
	if (!outBuf || outCap == 0) return;
	const auto &d = g_diag;
	_snprintf_s(outBuf, outCap, _TRUNCATE,
	            "Err(IL=%u Shd=%u Tex=%u Haz=%u RB=%u OOM=%u DXGI=%u) "
	            "Font(fast=%u real=%u gdiErr=%u) "
	            "Cam(app=%u snap=%u mis=%u) "
	            "Buf(full=%u noow=%u fan=%u clr=%u str=%u peak=%uKB)",
	            d.ilFail.load(std::memory_order_relaxed),
	            d.shaderFail.load(std::memory_order_relaxed),
	            d.texCreateFail.load(std::memory_order_relaxed),
	            d.rtvSrvHazard.load(std::memory_order_relaxed),
	            d.readbackCnt.load(std::memory_order_relaxed),
	            d.arenaFail.load(std::memory_order_relaxed),
	            d.dxgiErr.load(std::memory_order_relaxed),
	            d.fontFast.load(std::memory_order_relaxed),
	            d.fontReal.load(std::memory_order_relaxed),
	            d.fontGdiErr.load(std::memory_order_relaxed),
	            d.camApplied.load(std::memory_order_relaxed),
	            d.camSnaps.load(std::memory_order_relaxed),
	            d.camMismatch.load(std::memory_order_relaxed),
	            d.dynFullUploads.load(std::memory_order_relaxed),
	            d.dynNoOverwrite.load(std::memory_order_relaxed),
	            d.fanExpand.load(std::memory_order_relaxed),
	            d.clippedClear.load(std::memory_order_relaxed),
	            d.scaledStretch.load(std::memory_order_relaxed),
	            d.arenaPeakKB.load(std::memory_order_relaxed));
}

bool ShouldLogAnomaly(std::atomic<uint32_t> &counter, uint32_t maxLogs)
{
	const uint32_t prev = counter.fetch_add(1u, std::memory_order_relaxed);
	return prev < maxLogs;
}

} // namespace mc
