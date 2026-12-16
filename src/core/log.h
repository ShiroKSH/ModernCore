// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <stdint.h>

namespace mc {

enum class LifecycleEvent : uint8_t {
	Boot = 1,
	CreateDevice,
	Reset,
	PresentFirst,
	AltTabOut,
	AltTabIn,
	Resize,
	TdrRecovered,
	Degrade,
	HookFault,
	VaTrim,
	F8Readback,
	Shutdown,
};

void LogInit();
void LogShutdown();
void LogInfo(const char *fmt, ...);
void LogWarn(const char *fmt, ...);
void LogError(const char *fmt, ...);

// Lock-free 64-entry lifecycle ring flushed on unhandled exceptions without blocking CrashInfo.
void RecordLifecycle(LifecycleEvent ev, uint32_t data0 = 0, uint32_t data1 = 0);
void InstallPassiveCrashObserver();
void SehProbeEnter() noexcept;
void SehProbeLeave() noexcept;
struct ScopedSehProbe {
	ScopedSehProbe() noexcept { SehProbeEnter(); }
	~ScopedSehProbe() noexcept { SehProbeLeave(); }
};

// Lightweight background hang watchdog: if SimThread stops ticking for >= 8s while not minimized,
// captures SimThread + RenderThread stacks and auto-uploads [AUTO-HANG] report.
void HangWatchdogStart(void *hwnd, void *renderThread);
void HangWatchdogBeat();
void HangWatchdogStop();

} // namespace mc
