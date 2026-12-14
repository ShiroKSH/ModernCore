// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "telemetry.h"

#include <atomic>
#include <string.h>

namespace mc {

namespace {

// Seqlock-protected TelemetrySnapshot (zero locks, wait-free reads on 1000+ Hz RenderThread).
std::atomic<uint32_t> g_telSeq{ 0u };
TelemetrySnapshot     g_telData{};

// Atomic UI state read by RenderThread & Input/Camera threads.
std::atomic<bool>     g_hudVisible{ false };
std::atomic<bool>     g_menuOpen{ false };
std::atomic<int32_t>  g_selectedRow{ 0 };
std::atomic<int32_t>  g_hoverRow{ -1 };
std::atomic<int32_t>  g_mouseX{ 0 };
std::atomic<int32_t>  g_mouseY{ 0 };
std::atomic<uint32_t> g_displayRefreshHz{ 60u };

// Individual atomic channels merged cleanly into TelemetrySnapshot (avoids cross-thread writer races).
std::atomic<float>    g_renderFps{ 0.0f };
std::atomic<float>    g_fps1Pct{ 0.0f };
std::atomic<float>    g_fps01Pct{ 0.0f };
std::atomic<float>    g_renderMs{ 0.0f };
std::atomic<float>    g_gpuMs{ 0.0f };
std::atomic<float>    g_simHz{ 0.0f };
std::atomic<float>    g_simMs{ 0.0f };
std::atomic<float>    g_hiZCullPct{ 0.0f };
std::atomic<uint32_t> g_level{ 1u };
std::atomic<uint32_t> g_freeVaMB{ 0u };
std::atomic<uint32_t> g_dRigid{ 0u };
std::atomic<uint32_t> g_dSkin{ 0u };
std::atomic<uint32_t> g_dIm3D{ 0u };
std::atomic<uint32_t> g_dPass{ 0u };
std::atomic<uint32_t> g_dWorldText{ 0u };

} // namespace

void TelemetrySetRenderMetrics(float fps, float low1, float low01, float renderMs, float gpuMs)
{
	g_renderFps.store(fps, std::memory_order_relaxed);
	g_fps1Pct.store(low1, std::memory_order_relaxed);
	g_fps01Pct.store(low01, std::memory_order_relaxed);
	g_renderMs.store(renderMs, std::memory_order_relaxed);
	if (gpuMs >= 0.0f)
		g_gpuMs.store(gpuMs, std::memory_order_relaxed);
	(void)g_telSeq;
	(void)g_telData;
}

void TelemetrySetSimMetrics(float simHz, float simMs)
{
	g_simHz.store(simHz, std::memory_order_relaxed);
	g_simMs.store(simMs, std::memory_order_relaxed);
}

void TelemetrySetHiZCullPct(float cullPct)
{
	g_hiZCullPct.store(cullPct, std::memory_order_relaxed);
}

void TelemetrySetDrawsAndVa(uint32_t rigid, uint32_t skin, uint32_t im3d, uint32_t pass,
                            uint32_t worldText, uint32_t level, uint32_t freeVaMB)
{
	g_dRigid.store(rigid, std::memory_order_relaxed);
	g_dSkin.store(skin, std::memory_order_relaxed);
	g_dIm3D.store(im3d, std::memory_order_relaxed);
	g_dPass.store(pass, std::memory_order_relaxed);
	g_dWorldText.store(worldText, std::memory_order_relaxed);
	g_level.store(level, std::memory_order_relaxed);
	g_freeVaMB.store(freeVaMB, std::memory_order_relaxed);
}

void TelemetryRead(TelemetrySnapshot &out)
{
	out.renderFps      = g_renderFps.load(std::memory_order_relaxed);
	out.fps1PctLow     = g_fps1Pct.load(std::memory_order_relaxed);
	out.fps01PctLow    = g_fps01Pct.load(std::memory_order_relaxed);
	out.renderMs       = g_renderMs.load(std::memory_order_relaxed);
	out.gpuMs          = g_gpuMs.load(std::memory_order_relaxed);
	out.simHz          = g_simHz.load(std::memory_order_relaxed);
	out.simMs          = g_simMs.load(std::memory_order_relaxed);
	out.hiZCullPct     = g_hiZCullPct.load(std::memory_order_relaxed);
	out.level          = g_level.load(std::memory_order_relaxed);
	out.freeVaMB       = g_freeVaMB.load(std::memory_order_relaxed);
	out.drawsRigid     = g_dRigid.load(std::memory_order_relaxed);
	out.drawsSkin      = g_dSkin.load(std::memory_order_relaxed);
	out.drawsIm3D      = g_dIm3D.load(std::memory_order_relaxed);
	out.drawsPass      = g_dPass.load(std::memory_order_relaxed);
	out.drawsWorldText = g_dWorldText.load(std::memory_order_relaxed);
}

float TelemetryGetSimMs()
{
	return g_simMs.load(std::memory_order_relaxed);
}

void UiSetHudVisible(bool vis)
{
	g_hudVisible.store(vis, std::memory_order_release);
}

bool UiIsHudVisible()
{
	return g_hudVisible.load(std::memory_order_acquire);
}

void UiSetMenuOpen(bool open)
{
	g_menuOpen.store(open, std::memory_order_release);
}

bool UiIsMenuOpen()
{
	return g_menuOpen.load(std::memory_order_acquire);
}

void UiSetMenuSelection(int32_t selectedRow, int32_t hoverRow, int32_t mouseX, int32_t mouseY)
{
	g_selectedRow.store(selectedRow, std::memory_order_relaxed);
	g_hoverRow.store(hoverRow, std::memory_order_relaxed);
	g_mouseX.store(mouseX, std::memory_order_relaxed);
	g_mouseY.store(mouseY, std::memory_order_relaxed);
}

void UiReadState(UiOverlayState &out)
{
	out.hudVisible  = g_hudVisible.load(std::memory_order_acquire);
	out.menuOpen    = g_menuOpen.load(std::memory_order_acquire);
	out.selectedRow = g_selectedRow.load(std::memory_order_relaxed);
	out.hoverRow    = g_hoverRow.load(std::memory_order_relaxed);
	out.mouseX      = g_mouseX.load(std::memory_order_relaxed);
	out.mouseY      = g_mouseY.load(std::memory_order_relaxed);
}

void SetDisplayRefreshHz(uint32_t hz)
{
	if (hz >= 30u && hz <= 1000u)
		g_displayRefreshHz.store(hz, std::memory_order_release);
}

uint32_t GetDisplayRefreshHz()
{
	return g_displayRefreshHz.load(std::memory_order_acquire);
}

} // namespace mc
