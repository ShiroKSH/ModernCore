// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <atomic>
#include <stdint.h>
#include <windows.h>

namespace mc::input {

// Passive zero-conflict Raw Input observer on user32!GetRawInputData (1000-8000 Hz).
// Leaves dinput8.dll / mousefix.asi / SA-MP cursor 100% untouched while feeding sub-tick deltas to Camera1000Hz.
class RawInputThread {
public:
	using CursorVisFn = bool (*)();
	static RawInputThread &Instance();

	bool Start(HWND gameHwnd);
	void Stop();
	void SetD3DCursorChecker(CursorVisFn fn) { m_d3dCursorFn = fn; }

	// [SimThread] Drains 1-tick button latches for CPad::UpdateMouse.
	void     DrainSimMouse(int32_t &dx, int32_t &dy, uint32_t &latchedButtons);
	// [SimThread] Resets legacy render accumulator (kept for compatibility).
	void     ResetRenderAccum();

	// [Any thread] Lock-free tear-free read of monotonic cumulative raw mouse counts (never resets).
	void     ReadTotalRaw(int32_t &outX, int32_t &outY) const;
	// [RenderThread] Sub-packet de-quantized read for <=500Hz USB mice (auto-bypassed at 0.0ms for >=1000Hz & LMB clicks).
	void     ReadTotalRawSmooth(int64_t nowQpc, int64_t rtDtQpc, bool snapNow, float &outX, float &outY) const;
	// [SimThread] Atomically consumes the latest LMB rising-edge click raw watermark (if any).
	bool     ConsumeClickWatermark(int32_t &outClickX, int32_t &outClickY, int64_t *outClickQpc = nullptr);

	// [RenderThread] Non-destructively reads accumulated sub-tick mouse delta since last Sim camera snapshot.
	void     ReadRenderDelta(int32_t &dx, int32_t &dy) const;
	// [RenderThread] Queries live OS + D3D9 hardware cursor visibility (UI Cursor Gate).
	bool     IsOsCursorVisible() const;
	bool     IsAnyCursorVisible() const;
	bool     IsGameFocused() const;
	bool     IsRunning() const { return m_running != 0; }
	uint32_t TakePacketCount() { return static_cast<uint32_t>(InterlockedExchange(&m_packetCount, 0)); }

	void     ObserveRawInputPacket(const RAWINPUT *ri);

	// Latched button bits (survive <10 ms clicks between 100 Hz Sim ticks: +C / LMB / RMB).
	static constexpr uint32_t kBtnLmb = 1u << 0;
	static constexpr uint32_t kBtnRmb = 1u << 1;
	static constexpr uint32_t kBtnMmb = 1u << 2;

private:
	RawInputThread() = default;
	~RawInputThread() { Stop(); }

	HWND          m_gameHwnd     = nullptr;
	CursorVisFn   m_d3dCursorFn  = nullptr;
	volatile long m_running      = 0;
	DWORD         m_startTid     = 0;
	std::atomic<bool> m_boostedInputTid{ false };

	// Lock-free atomic accumulators written by dinput8's RawInput thread, read/drained by [SimThread]/[RenderThread].
	volatile long   m_simDx        = 0;
	volatile long   m_simDy        = 0;
	volatile long   m_renderDx     = 0;
	volatile long   m_renderDy     = 0;
	volatile long   m_latchMask    = 0;
	volatile long   m_packetCount  = 0;
	std::atomic<uint32_t> m_rawSeq{ 0u };
	std::atomic<int32_t>  m_rawX{ 0 };
	std::atomic<int32_t>  m_rawY{ 0 };
	int64_t               m_qpcFreq       = 0;
	int64_t               m_pktQpc        = 0;
	int64_t               m_pktPeriodQpc  = 0;
	int32_t               m_lastDx        = 0;
	int32_t               m_lastDy        = 0;
	volatile LONG64 m_clickRawXY   = 0; // totalRawXY captured on LMB rising edge
	volatile LONG64 m_clickQpc     = 0; // QPC timestamp of LMB rising edge
	volatile long   m_hasClickSnap = 0;
	std::atomic<uint32_t>         m_lastGateMs{ 0u };
	std::atomic<bool>             m_cachedGateOk{ false };
	mutable std::atomic<uint32_t> m_lastCurCheckMs{ 0u };
	mutable std::atomic<bool>     m_cachedOsCursor{ false };
};

} // namespace mc::input
