// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_presenter.h"
#include "d3d11_formats.h"
#include "../core/config.h"
#include "../core/debug_diag.h"
#include "../core/debug_session.h"
#include "../core/debug_session_cam_deep.h"
#include "../core/issue_reporter.h"
#include "../core/log.h"
#include "../core/sentinel.h"
#include "../core/telemetry.h"

#include <algorithm>
#include <string.h>

namespace mc::gfx {

bool D3D11Presenter::ShouldBypassGpuPaceQuery(uint32_t cap, float fps) const
{
	(void)cap; (void)fps;
	// Never bypass GPU pacing on hardware GPUs: DXGI_PRESENT_DO_NOT_WAIT drops Presents AFTER the full
	// Replay frame is submitted, flooding NVIDIA's driver queue with thousands of ghost WSD frames and
	// stalling NEW_SIM for 13-19 ms (50 FPS 0.1% lows + camera jumps) on >=2000 FPS GPUs (#1487/#1520).
	return IsVirtualGpu() && !IsAppleMetal();
}

uint32_t D3D11Presenter::ComputeGpuPaceDepth(uint32_t cap, float fps) const
{
	// Pace Replay off Replay GPU time (rGpu), not max(rGpu, SimGpu): a 1.6 ms Sim frame (Hi-Z + CS pack)
	// runs 10x less often than 0.7 ms Replay frames and must NOT crush Replay into 1-in-flight lockstep!
	const float rGpu = m_gpuBoundNoReplay ? 0.0f : m_repGpuMs.load(std::memory_order_relaxed);
	const float effGpu = (rGpu > 0.0f) ? rGpu : m_lastGpuMs;
	const bool hasCef = SentinelEnv().hasAmazing || SentinelEnv().hasArizona;
	const bool directBb = m_exec.LastSimDirectBb();
	uint32_t maxAllowed = 4u;
	if (cap > 0u && cap < 120u) maxAllowed = 1u;
	else if (cap > 0u && cap < 500u) maxAllowed = 2u;
	else if (cap > 0u && cap < 2000u) maxAllowed = 3u;
	if (IsVirtualGpu() && maxAllowed > 3u) maxAllowed = 3u;
	if (hasCef && maxAllowed > (directBb ? 3u : 2u)) maxAllowed = directBb ? 3u : 2u;

	const bool wsdCool = (m_wsdCooldownFrames > 0u);
	if (wsdCool) --m_wsdCooldownFrames;
	if (m_paceDepthState == 0u) {
		uint32_t init = 1u;
		if (effGpu < 0.65f && (fps <= 0.0f || fps >= 1800.0f)) init = 4u;
		else if (effGpu < 1.50f && (fps <= 0.0f || fps >= 500.0f)) init = 3u;
		else if (effGpu < 12.0f) init = 2u;
		if (hasCef) {
			const uint32_t cefCap = wsdCool ? 1u : ((effGpu > 0.0f && effGpu < 0.70f) ? 3u : ((effGpu > 0.0f && effGpu < 5.00f) ? 2u : 1u));
			if (init > cefCap) init = cefCap;
		}
		m_paceDepthState = (init > maxAllowed) ? maxAllowed : init;
		m_paceHoldFrames = 0u;
		return m_paceDepthState;
	}
	uint32_t cur = m_paceDepthState;
	if (cur > maxAllowed) { m_paceDepthState = maxAllowed; m_paceHoldFrames = 0u; return m_paceDepthState; }

	// Dead-band hysteresis + 16-frame hold prevents queue oscillation.
	// On non-CEF servers keep 2-in-flight up to 10/14ms for weak GPUs; on CEF servers (Amazing/Arizona) keep
	// 2-in-flight up to 5.0/6.0ms (wsdCool already drops immediately to 1-in-flight on any WSD preemption).
	uint32_t want = cur;
	if (cur == 1u) {
		if (!wsdCool && maxAllowed >= 2u && (hasCef ? (effGpu > 0.0f && effGpu < 4.50f) : (effGpu < 10.0f))) want = 2u;
	} else if (cur == 2u) {
		if (wsdCool || (hasCef ? (effGpu <= 0.0f || effGpu > 6.00f) : (effGpu > 14.0f))) want = 1u;
		else if (maxAllowed >= 3u && (hasCef ? (effGpu > 0.0f && effGpu < 0.65f) : (effGpu < 1.35f && (fps <= 0.0f || fps >= 540.0f)))) want = 3u;
	} else if (cur == 3u) {
		if (wsdCool || (hasCef ? (effGpu <= 0.0f || effGpu > 0.80f) : (effGpu > 1.70f || (fps > 0.0f && fps < 450.0f)))) want = 2u;
		else if (!hasCef && maxAllowed >= 4u && effGpu < 0.58f && (fps <= 0.0f || fps >= 1900.0f)) want = 4u;
	} else if (wsdCool || effGpu > 0.75f || (fps > 0.0f && fps < 1650.0f)) {
		want = 3u;
	}
	if (want != cur) { if (++m_paceHoldFrames >= 16u) { m_paceDepthState = want; m_paceHoldFrames = 0u; } }
	else m_paceHoldFrames = 0u;
	return m_paceDepthState;
}

void D3D11Presenter::UpdateDynamicMaxFrameLatency(uint32_t cap, float fps)
{
	if (!m_dxgiDev) return;
	const float rGpu = m_gpuBoundNoReplay ? 0.0f : m_repGpuMs.load(std::memory_order_relaxed);
	const float effGpu = (rGpu > 0.0f) ? rGpu : m_lastGpuMs;
	const bool hasCef = SentinelEnv().hasAmazing || SentinelEnv().hasArizona;
	const bool directBb = m_exec.LastSimDirectBb();
	UINT want = 2u;
	if ((m_replaySlot < 0 && !m_lastCanPinReplay) || IsAppleMetal()) want = 2u;
	else if (IsVirtualGpu()) want = (cap == 0u || cap > 240u) ? 6u : 2u;
	else if (directBb && (cap == 0u || cap >= 500u) && effGpu < 1.6f && fps >= 450.0f) want = 8u;
	else if ((cap == 0u || cap > 240u) && effGpu < (hasCef ? 6.0f : 10.0f)) want = 4u;
	if (hasCef && want > (directBb ? 4u : 3u)) want = directBb ? 4u : 3u;
	const UINT maxSwap = SwapBufferCount();
	if (want > maxSwap) want = maxSwap;
	if (want != m_curMaxLatency) {
		if (SUCCEEDED(m_dxgiDev->SetMaximumFrameLatency(want))) {
			m_curMaxLatency = want;
			DebugSessionRecordSwapMeta(m_swapW, m_swapH, SwapBufferCount(), m_curMaxLatency, m_swapChainHasTearing, m_isExclusiveFs.load(std::memory_order_relaxed), m_hasWaitableLatency, IsVirtualGpu(), !IsVirtualGpu());
		}
	}
}

bool D3D11Presenter::WaitForGpuPaceSlot(uint32_t maxInFlight, bool yieldOnWork)
{
	if (maxInFlight < 1u) maxInFlight = 1u;
	if (maxInFlight > static_cast<uint32_t>(kGpuPaceSlots)) maxInFlight = static_cast<uint32_t>(kGpuPaceSlots);
	if (!m_ctx || m_gpuPaceIssuedSeq <= m_gpuPaceCompletedSeq)
		return true;
	if ((m_gpuPaceIssuedSeq - m_gpuPaceCompletedSeq) < static_cast<uint64_t>(maxInFlight))
		return true;

	const uint64_t waitSeq = m_gpuPaceIssuedSeq - static_cast<uint64_t>(maxInFlight);
	const uint32_t idx = static_cast<uint32_t>(waitSeq % static_cast<uint64_t>(kGpuPaceSlots));
	ID3D11Query *ev = m_gpuPaceEv[idx];
	if (!ev) {
		m_gpuPaceCompletedSeq = waitSeq + 1ull;
		return true;
	}

	// Fast-path: check ONCE before calling QPC (0 QPC on immediate hit!).
	BOOL done = FALSE;
	HRESULT hr = m_ctx->GetData(ev, &done, sizeof(done), D3D11_ASYNC_GETDATA_DONOTFLUSH);
	if ((hr == S_OK && done) || (hr != S_OK && hr != S_FALSE)) {
		m_gpuPaceCompletedSeq = waitSeq + 1ull;
		return true;
	}
	if (m_stop.load(std::memory_order_acquire) || (yieldOnWork && m_hasPendingWork.load(std::memory_order_acquire)))
		return false;

	LARGE_INTEGER t0{}, now{};
	QueryPerformanceCounter(&t0);
	const float rGpu        = m_gpuBoundNoReplay ? 0.0f : m_repGpuMs.load(std::memory_order_relaxed);
	const float effGpu      = (rGpu > 0.0f) ? rGpu : m_lastGpuMs;
	const bool hasCefGpu    = SentinelEnv().hasAmazing || SentinelEnv().hasArizona;
	// 35 ms safety cap on slow/unknown GPUs; on fast discrete GPUs (<4 ms, >=4 swap buffers) bound NEW_SIM wait so
	// a transient WDDM preemption never stalls the screen for 35 ms (#49996).
	const int64_t safetyMs  = (!yieldOnWork && effGpu > 0.0f && effGpu < 4.0f && SwapBufferCount() >= 4u)
		? (std::max)(8LL, static_cast<int64_t>(effGpu * 4.0f + 4.0f)) : 35LL;
	const int64_t safetyLimit = (m_qpcFreq * safetyMs) / 1000LL;
	auto recordSpinWait = [&](bool haveNow) {
		if (!haveNow) QueryPerformanceCounter(&now);
		if (now.QuadPart > t0.QuadPart)
			m_localWaitQpcSum += (now.QuadPart - t0.QuadPart);
	};
	const bool gpuBound     = hasCefGpu || (effGpu <= 0.0f || effGpu >= 1.2f);
	const int64_t parkAfter = (std::max)(1LL, hasCefGpu ? (m_qpcFreq / 4000LL) : ((m_qpcFreq * 4LL) / 10000LL));
	const uint32_t maxParks = (maxInFlight <= 1u && effGpu > 0.0f && effGpu < 1.5f) ? 1u : (hasCefGpu ? 8u : 2u);
	uint32_t parkCount = 0u, staleWakeTries = 0u, spins = 0u;
	bool kickedFlush = false;
	for (;;) {
		// Back off between GetData calls so RenderThread doesn't hammer d3d11/nvwgf2um every 10ns.
		const uint32_t pauses = (spins < 8u) ? 8u : ((spins < 32u) ? 32u : 64u);
		for (uint32_t p = 0; p < pauses; ++p) YieldProcessor();
		done = FALSE;
		hr = m_ctx->GetData(ev, &done, sizeof(done), D3D11_ASYNC_GETDATA_DONOTFLUSH);
		if (hr == S_OK) { if (done) { recordSpinWait(false); m_gpuPaceCompletedSeq = waitSeq + 1ull; return true; } }
		else if (hr != S_FALSE)     { recordSpinWait(false); m_gpuPaceCompletedSeq = waitSeq + 1ull; return true; }
		if (m_stop.load(std::memory_order_acquire) || (yieldOnWork && m_hasPendingWork.load(std::memory_order_acquire))) {
			recordSpinWait(false); return false;
		}
		++spins;
		if (hasCefGpu ? (spins >= 8u && (spins & 7u) == 0u) : (spins >= 32u && (spins & 15u) == 0u)) SwitchToThread();
		if ((spins & 31u) == 0u) {
			QueryPerformanceCounter(&now);
			const int64_t elapsed = now.QuadPart - t0.QuadPart;
			if (elapsed >= safetyLimit) { recordSpinWait(true); return false; }
			const int64_t elapsedUs = (elapsed * 1000000LL) / (std::max)(1LL, m_qpcFreq);
			const int64_t remUs     = (effGpu > 0.0f) ? (static_cast<int64_t>(effGpu * 1000.0f) - elapsedUs) : 1000LL;
			if (gpuBound && parkCount < maxParks && elapsed >= parkAfter && (hasCefGpu || effGpu <= 0.0f || remUs > 450LL)) {
				DWORD wr = WAIT_TIMEOUT;
				if (m_paceTimer) {
					const int64_t capUs = (maxInFlight >= 2u && effGpu > 0.0f && effGpu < 5.0f) ? 250LL : 500LL;
					const int64_t pkUs  = (effGpu <= 0.0f) ? 500LL : (std::min)(capUs, (std::max)(150LL, (remUs > 450LL) ? (remUs - 300LL) : 150LL));
					LARGE_INTEGER due{}; due.QuadPart = -pkUs * 10LL;
					SetWaitableTimer(m_paceTimer, &due, 0, nullptr, nullptr, FALSE);
					if (yieldOnWork && m_evWake) { HANDLE hs[2] = { m_evWake, m_paceTimer }; wr = WaitForMultipleObjects(2, hs, FALSE, 2); }
					else                           { WaitForSingleObject(m_paceTimer, 2); }
				} else if (m_evWake) { wr = WaitForSingleObject(m_evWake, 1); }
				if (wr == WAIT_OBJECT_0) {
					if (m_stop.load(std::memory_order_acquire) || (yieldOnWork && m_hasPendingWork.load(std::memory_order_acquire))) {
						recordSpinWait(false); return false;
					}
					if (++staleWakeTries >= 2u) ++parkCount;
				} else { ++parkCount; }
			} else if (elapsed >= (m_qpcFreq * 2LL) / 1000LL) {
				if (!kickedFlush) { kickedFlush = true; m_ctx->Flush(); }
				// Never busy-spin 100% CPU for 30+ ms when GPU/CEF is stalled: yield cleanly in 1 ms slices.
				if (yieldOnWork && m_evWake) {
					if (WaitForSingleObject(m_evWake, 1) == WAIT_OBJECT_0 &&
					    (m_stop.load(std::memory_order_acquire) || m_hasPendingWork.load(std::memory_order_acquire))) {
						recordSpinWait(false); return false;
					}
				} else {
					Sleep(1);
				}
			}
		}
	}
}

bool D3D11Presenter::ExecuteDecoupledReplay(bool sleepIfIdle)
{
	if (m_replaySlot < 0 || !m_replayColorSrv || !m_replayMainRtv)
		return false;

	const uint32_t cap = GetMaxFps();
	if (cap > 0u) {
		m_presPaceDelayMs = 0.0f;
		if (!WaitForPresentSlot(cap, true))
			return false;
	} else if (sleepIfIdle && m_presPaceDelayMs >= 0.30f && m_lastPresentQpc > 0 && m_paceTimer) {
		// Pre-render Present-cadence sleep on Optimus/Present-bound GPUs: wakes immediately on NEW_SIM,
		// keeps RawInput camera fresh (<0.5ms before Present), and avoids blocking inside Present().
		LARGE_INTEGER nowP{};
		QueryPerformanceCounter(&nowP);
		const int64_t targetQpc = m_lastPresentQpc + static_cast<int64_t>(static_cast<double>(m_presPaceDelayMs) * static_cast<double>(m_qpcFreq) / 1000.0);
		const int64_t remQpc = targetQpc - nowP.QuadPart;
		if (remQpc > (m_qpcFreq * 3LL) / 10000LL) {
			const int64_t wait100ns = (remQpc * 10000000LL) / m_qpcFreq;
			LARGE_INTEGER due{}; due.QuadPart = -wait100ns;
			SetWaitableTimer(m_paceTimer, &due, 0, nullptr, nullptr, FALSE);
			HANDLE hs[2] = { m_evWake, m_paceTimer };
			if (WaitForMultipleObjects(2, hs, FALSE, 8) == WAIT_OBJECT_0 ||
			    m_hasPendingWork.load(std::memory_order_acquire) || m_stop.load(std::memory_order_acquire)) {
				m_presPaceDelayMs *= 0.5f;
				return false;
			}
		}
	}
	// Adaptive GPU pipeline depth: 1-in-flight when GPU-bound (cuts queue lag 50% at 1440p/AO), 3-4 on >=1000-2000 FPS GPUs.
	if (sleepIfIdle) {
		const float fps = m_measuredRenderFps.load(std::memory_order_relaxed);
		if (!ShouldBypassGpuPaceQuery(cap, fps) && !WaitForGpuPaceSlot(ComputeGpuPaceDepth(cap, fps), true))
			return false;
	}
	LARGE_INTEGER now{};
	QueryPerformanceCounter(&now);
	const bool isFirstRep = (m_replayExecForSim == 0u);
	const float steadyTotMs = (m_localEmaRepTotMs > 0.1f) ? m_localEmaRepTotMs : (m_localEmaRepMs + ((m_localEmaPresMs > 0.1f) ? m_localEmaPresMs : 0.80f));
	const float repEmaMs = (isFirstRep && m_localEmaRep1Ms > steadyTotMs)
		? (m_localEmaRepMs + (m_localEmaRep1Ms - steadyTotMs)) : m_localEmaRepMs;
	const int64_t repLeadQpc = (repEmaMs > 0.02f)
		? static_cast<int64_t>(static_cast<double>((std::min)(repEmaMs, 4.0f)) * static_cast<double>(m_qpcFreq) / 1000.0) : 0LL;

	int64_t repEvalQpc = now.QuadPart + repLeadQpc;
	if (m_lastEvalQpc > 0 && repEvalQpc < m_lastEvalQpc && (m_lastEvalQpc - repEvalQpc) < (m_qpcFreq / 20LL))
		repEvalQpc = m_lastEvalQpc;
	m_lastEvalQpc = repEvalQpc;

	D3DMATRIX liveView{};
	float subTickAlpha = 1.0f, projScale = 1.0f, radarDYaw = 0.0f;
	const bool hasLive = g_cfg.cameraInterp && m_liveViewFn &&
	                     m_liveViewFn(liveView, subTickAlpha, projScale, radarDYaw, repEvalQpc, m_replayFrameId);
	if (!hasLive) {
		if (sleepIfIdle) WaitForSingleObject(m_evWake, 8);
		return false;
	}
	const bool doRepDiag = ((++m_repDiagTick & 127u) == 0u);
	bool doRepTs = false;
	if (doRepDiag) {
		PollReplayGpuTimer();
		if (m_ctx && m_swapChain && m_bbRtv && !m_repTsIssued[m_repTsWriteIdx] &&
		    m_repTsDisjoint[m_repTsWriteIdx] && m_repTsStart[m_repTsWriteIdx] && m_repTsEnd[m_repTsWriteIdx]) {
			m_ctx->Begin(m_repTsDisjoint[m_repTsWriteIdx]);
			m_ctx->End(m_repTsStart[m_repTsWriteIdx]);
			doRepTs = true;
		}
	}
	const bool tryDirectBb = !m_gammaActive.load(std::memory_order_acquire) && m_replayMatchSwap && m_bbRtv && m_bbTex;
	if (tryDirectBb && IsVirtualGpu() && m_ctx1)
		m_ctx1->DiscardView(m_bbRtv);
	const bool onBb = m_exec.Execute(m_cmdBufs[m_replaySlot], true, &liveView,
	                                 m_replayMainRtv, tryDirectBb ? m_bbRtv : nullptr,
	                                 tryDirectBb ? m_bbTex : nullptr, subTickAlpha, false, projScale, radarDYaw);
	LARGE_INTEGER tr1{};
	QueryPerformanceCounter(&tr1);
	const float repMs = static_cast<float>(static_cast<double>(tr1.QuadPart - now.QuadPart) * m_qpcToMs);
	m_lastRepExecMs = repMs;
	if (!isFirstRep)
		m_localEmaRepMs  = (m_localEmaRepMs <= 0.0f)  ? repMs : (m_localEmaRepMs  * 0.9f + repMs * 0.1f);
	++m_replayExecForSim;
	++m_localReplayBatch;
	if ((++m_emaFlushCounter & 63u) == 0u) {
		m_replayCount.fetch_add(m_localReplayBatch, std::memory_order_relaxed);
		m_localReplayBatch = 0u;
		m_emaRepExecMs.store(m_localEmaRepMs, std::memory_order_relaxed);
		const float avgWait = static_cast<float>(static_cast<double>(m_localWaitQpcSum) * m_qpcToMs / 64.0);
		m_avgWaitMs.store(avgWait, std::memory_order_relaxed);
		m_localWaitQpcSum = 0LL;
		if (m_localWsdBatch > 0u) {
			m_wsdCount.fetch_add(m_localWsdBatch, std::memory_order_relaxed);
			m_localWsdBatch = 0u;
		}
	}
	const int64_t prevPresQpc = m_lastPresentQpc;
	PresentBackbuffer(onBb ? nullptr : m_replayColorSrv, true, doRepTs);
	if (m_lastPresentQpc != prevPresQpc && m_lastPresentQpc > now.QuadPart) {
		const float totMs = (std::min)(static_cast<float>(static_cast<double>(m_lastPresentQpc - now.QuadPart) * m_qpcToMs), 12.0f);
		if (isFirstRep) m_localEmaRep1Ms   = (m_localEmaRep1Ms   <= 0.0f) ? totMs : (m_localEmaRep1Ms   * 0.8f + totMs * 0.2f);
		else            m_localEmaRepTotMs = (m_localEmaRepTotMs <= 0.0f) ? totMs : (m_localEmaRepTotMs * 0.9f + totMs * 0.1f);
	}
	return true;
}

HRESULT D3D11Presenter::PresentSwapChain(UINT flags, bool fromReplay, bool recordPace, float &outPresMs, int64_t &outEndQpc)
{
	outPresMs = 0.0f;
	outEndQpc = 0;
	if (!m_swapChain)
		return E_FAIL;

	const bool bypassPace = fromReplay &&
	                        ShouldBypassGpuPaceQuery(GetMaxFps(), m_measuredRenderFps.load(std::memory_order_relaxed));
	bool paceRecorded = false;
	if (recordPace && !bypassPace && m_ctx) {
		const uint32_t paceSlot = static_cast<uint32_t>(m_gpuPaceIssuedSeq % static_cast<uint64_t>(kGpuPaceSlots));
		if (m_gpuPaceEv[paceSlot]) {
			// End(EVENT) right before Present() so Present() flushes the fence with zero extra Flush() calls.
			m_ctx->End(m_gpuPaceEv[paceSlot]);
			++m_gpuPaceIssuedSeq;
			paceRecorded = true;
		}
	}

	const bool isFsPres = m_isExclusiveFs.load(std::memory_order_acquire);
	LARGE_INTEGER tp0{}, tp1{};
	QueryPerformanceCounter(&tp0);
	m_inPresent.store(true, std::memory_order_release);
	HRESULT hr = m_swapChain->Present((isFsPres && !g_cfg.allowTearing) ? 1u : 0u, flags);
	if (hr == DXGI_ERROR_INVALID_CALL) {
		const bool isFs = m_isExclusiveFs.load(std::memory_order_acquire);
		if (isFs) m_fseSyncDue.store(true, std::memory_order_release);
		if (flags & DXGI_PRESENT_ALLOW_TEARING) m_noTearFrames.store(3, std::memory_order_release);
		Diag().dxgiErr.fetch_add(1u, std::memory_order_relaxed);
		static uint32_t s_presWarn = 0u;
		if (s_presWarn < 8u) {
			++s_presWarn;
			LogWarn("D3D11Presenter: Present(flags=0x%X) INVALID_CALL%s",
			        flags, (flags != 0u) ? " -> fallback Present(0,0)" : " -> sync FSE");
		}
		if (flags != 0u)
			hr = m_swapChain->Present(0, 0);
	}
	if (m_isExclusiveFs.load(std::memory_order_acquire)) {
		if (hr == DXGI_STATUS_OCCLUDED) {
			m_fseSyncDue.store(true, std::memory_order_release);
		} else if (!m_fseSyncDue.load(std::memory_order_relaxed)) {
			const uint64_t nowMs = GetTickCount64();
			if (nowMs - m_rtFsePollMs >= 500ull) {
				m_rtFsePollMs = nowMs;
				BOOL actualFs = FALSE;
				if (SUCCEEDED(m_swapChain->GetFullscreenState(&actualFs, nullptr)) && !actualFs)
					m_fseSyncDue.store(true, std::memory_order_release);
			}
		}
	}
	m_inPresent.store(false, std::memory_order_release);
	QueryPerformanceCounter(&tp1);
	outEndQpc = tp1.QuadPart;
	outPresMs = static_cast<float>(static_cast<double>(tp1.QuadPart - tp0.QuadPart) * m_qpcToMs);
	const bool hasCefPres = SentinelEnv().hasAmazing || SentinelEnv().hasArizona;
	if (hasCefPres && fromReplay && outPresMs >= 4.0f) {
		m_paceDepthState = 1u; m_paceHoldFrames = 0u; m_wsdCooldownFrames = 128u;
	}
	(void)paceRecorded;
	return hr;
}

void D3D11Presenter::PollGpuTimer()
{
	const uint32_t r = (m_tsWriteIdx + 1u) % kGpuQuerySlots;
	if (!m_tsIssued[r] || !m_tsDisjoint[r] || !m_tsStart[r] || !m_tsEnd[r]) return;
	D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disj{};
	if (m_ctx->GetData(m_tsDisjoint[r], &disj, sizeof(disj), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK)
		return;
	uint64_t t0 = 0, t1 = 0;
	if (m_ctx->GetData(m_tsStart[r], &t0, sizeof(t0), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
	    m_ctx->GetData(m_tsEnd[r],   &t1, sizeof(t1), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK) {
		if (!disj.Disjoint && disj.Frequency > 0 && t1 >= t0) {
			const float ms = static_cast<float>(static_cast<double>(t1 - t0) * 1000.0 /
			                                    static_cast<double>(disj.Frequency));
			m_lastGpuMs = (m_lastGpuMs <= 0.0f) ? ms : (m_lastGpuMs * 0.85f + ms * 0.15f);
			m_exec.UpdateAdaptiveAniso(m_lastGpuMs);
		}
		m_tsIssued[r] = false;
	}
}

void D3D11Presenter::PollReplayGpuTimer()
{
	const uint32_t r = m_repTsWriteIdx ^ 1u;
	if (!m_repTsIssued[r] || !m_repTsDisjoint[r] || !m_repTsStart[r] || !m_repTsEnd[r])
		return;
	D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disj{};
	if (m_ctx->GetData(m_repTsDisjoint[r], &disj, sizeof(disj), D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK)
		return;
	uint64_t t0 = 0, t1 = 0;
	if (m_ctx->GetData(m_repTsStart[r], &t0, sizeof(t0), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK &&
	    m_ctx->GetData(m_repTsEnd[r],   &t1, sizeof(t1), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK) {
		if (!disj.Disjoint && disj.Frequency > 0 && t1 >= t0) {
			const float ms = static_cast<float>(static_cast<double>(t1 - t0) * 1000.0 /
			                                    static_cast<double>(disj.Frequency));
			const float prev = m_repGpuMs.load(std::memory_order_relaxed);
			m_repGpuMs.store((prev <= 0.0f) ? ms : (prev * 0.85f + ms * 0.15f),
			                 std::memory_order_relaxed);
		}
		m_repTsIssued[r] = false;
	}
}

void D3D11Presenter::GetReplayDiagStats(ReplayDiagStats &out)
{
	out = ReplayDiagStats{};
	m_exec.GetLastReplayExecDiag(out);
	out.repGpuMs  = m_repGpuMs.load(std::memory_order_relaxed);
	out.avgWaitMs = m_avgWaitMs.load(std::memory_order_relaxed);
	out.wsdCount  = m_wsdCount.exchange(0u, std::memory_order_relaxed);
}

void D3D11Presenter::UpdateRenderFps(float frameExecMs, float presMs, int64_t nowQpc, bool fromReplay)
{
	if (nowQpc <= 0) {
		LARGE_INTEGER li{};
		QueryPerformanceCounter(&li);
		nowQpc = li.QuadPart;
	}
	const bool windowElapsed = (m_fpsWindowQpc > 0) && ((nowQpc - m_fpsWindowQpc) >= (m_qpcFreq / 2LL));
	if (m_lastPresentQpc > 0) {
		const float dtMs = static_cast<float>(static_cast<double>(nowQpc - m_lastPresentQpc) * m_qpcToMs);
		if (dtMs > 0.01f && dtMs < 500.0f) {
			m_frameDtMs[m_frameDtHead] = dtMs;
			m_frameDtHead = (m_frameDtHead + 1u) % kFpsRingSize;
			if (m_frameDtCount < kFpsRingSize) ++m_frameDtCount;
			if (m_cachedFocused) {
				const uint32_t t = static_cast<uint32_t>(dtMs * 10.0f);
				uint32_t prev = m_maxDtTenthMs.load(std::memory_order_relaxed);
				while (t > prev && !m_maxDtTenthMs.compare_exchange_weak(prev, t, std::memory_order_relaxed)) {}
			}
		}
		if (IsDebugSessionActive()) {
			const float gMs = fromReplay ? m_repGpuMs.load(std::memory_order_relaxed) : m_lastGpuMs;
			DebugSessionRecordRenderFrame(fromReplay, dtMs, frameExecMs, presMs, gMs, false, m_lastCmdBytes);
			DebugDeepRecordPresent({ !fromReplay, m_lastEvalQpc, nowQpc, frameExecMs, presMs, gMs });
		}
		if (!fromReplay || dtMs >= 4.0f || windowElapsed) {
			const auto &dg = Diag();
			const uint32_t curRb   = dg.readbackCnt.load(std::memory_order_relaxed);
			const uint32_t curFull = dg.dynFullUploads.load(std::memory_order_relaxed);
			const uint32_t curNoow = dg.dynNoOverwrite.load(std::memory_order_relaxed);
			const uint32_t curFnt  = dg.fontReal.load(std::memory_order_relaxed);
			const float simMs = TelemetryGetSimMs();
			HitchFrameSample hs{};
			hs.frameId  = m_lastFrameId;
			hs.dtMs     = dtMs;
			hs.execMs   = frameExecMs;
			hs.presMs   = presMs;
			hs.simMs    = simMs;
			hs.cmdBytes = m_lastCmdBytes;
			hs.dRb      = curRb   - m_prevHitchRb;
			hs.dFull    = curFull - m_prevHitchFull;
			hs.dNoow    = curNoow - m_prevHitchNoow;
			hs.dFnt     = curFnt  - m_prevHitchFnt;
			m_prevHitchRb   = curRb;
			m_prevHitchFull = curFull;
			m_prevHitchNoow = curNoow;
			m_prevHitchFnt  = curFnt;
			if (m_cachedFocused && dtMs >= 12.0f && dtMs < 500.0f) {
				const uint64_t nowMs = GetTickCount64();
				if (nowMs - m_lastRtSpikeLogMs >= 250ull) {
					m_lastRtSpikeLogMs = nowMs;
					LogInfo("RT_SPIKE: dt=%.1fms exec=%.1fms pres=%.1fms sim=%.1fms dRB=%u dFull=%u cmd=%uKB",
					        dtMs, frameExecMs, presMs, simMs, hs.dRb, hs.dFull, hs.cmdBytes / 1024u);
				}
			}
			IssueReportRecordFrameTiming(hs, m_cachedFocused);
		}
	}
	m_lastPresentQpc = nowQpc;
	++m_fpsFrames;
	if (m_fpsWindowQpc == 0) {
		m_fpsWindowQpc = nowQpc;
		return;
	}
	if (windowElapsed) {
		const int64_t elapsed = nowQpc - m_fpsWindowQpc;
		const float fps = static_cast<float>(static_cast<double>(m_fpsFrames) * static_cast<double>(m_qpcFreq) /
		                                     static_cast<double>(elapsed));
		m_measuredRenderFps.store(fps, std::memory_order_relaxed);
		if (m_localPresentBatch > 0u) {
			m_presentCount.fetch_add(m_localPresentBatch, std::memory_order_relaxed);
			m_localPresentBatch = 0u;
		}
		if (m_localReplayBatch > 0u) {
			m_replayCount.fetch_add(m_localReplayBatch, std::memory_order_relaxed);
			m_localReplayBatch = 0u;
		}
		if (m_localWsdBatch > 0u) {
			m_wsdCount.fetch_add(m_localWsdBatch, std::memory_order_relaxed);
			m_localWsdBatch = 0u;
		}
		m_emaPresentMs.store(m_localEmaPresMs, std::memory_order_relaxed);
		m_emaRepExecMs.store(m_localEmaRepMs, std::memory_order_relaxed);
		if (m_frameDtCount >= 16u) {
			float sorted[kFpsRingSize];
			memcpy(sorted, m_frameDtMs, m_frameDtCount * sizeof(float));
			std::sort(sorted, sorted + m_frameDtCount);
			const uint32_t idx1  = (std::min)(m_frameDtCount - 1u, (m_frameDtCount * 99u) / 100u);
			const uint32_t idx01 = (std::min)(m_frameDtCount - 1u, (m_frameDtCount * 999u) / 1000u);
			m_fps1PctLow  = (sorted[idx1]  > 0.01f) ? (1000.0f / sorted[idx1])  : fps;
			m_fps01PctLow = (sorted[idx01] > 0.01f) ? (1000.0f / sorted[idx01]) : fps;
		} else {
			m_fps1PctLow  = fps;
			m_fps01PctLow = fps;
		}
		TelemetrySetRenderMetrics(fps, m_fps1PctLow, m_fps01PctLow, frameExecMs, m_lastGpuMs);
		UpdateDynamicMaxFrameLatency(GetMaxFps(), fps);
		m_fpsWindowQpc = nowQpc;
		m_fpsFrames    = 0;
	}
}

bool D3D11Presenter::WaitForPresentSlot(uint32_t cap, bool yieldOnWake)
{
	if (cap == 0u)
		return true;
	if (cap != m_lastCapFps) {
		m_lastCapFps     = cap;
		m_nextPresentQpc = 0;
	}
	const int64_t minPeriod  = m_qpcFreq / static_cast<int64_t>(cap);
	const int64_t spinMargin = m_qpcFreq / 2000LL; // 0.5 ms spin tail for microsecond pacing

	for (;;) {
		LARGE_INTEGER now{};
		QueryPerformanceCounter(&now);
		if (m_nextPresentQpc == 0)
			m_nextPresentQpc = now.QuadPart;
		const int64_t rem = m_nextPresentQpc - now.QuadPart;
		if (rem <= 0) {
			m_nextPresentQpc += minPeriod;
			if (now.QuadPart - m_nextPresentQpc > minPeriod)
				m_nextPresentQpc = now.QuadPart + minPeriod;
			return true;
		}
		if (rem > spinMargin && m_paceTimer) {
			const int64_t wait100ns = ((rem - spinMargin) * 10000000LL) / m_qpcFreq;
			if (wait100ns > 1000LL) {
				LARGE_INTEGER due{};
				due.QuadPart = -wait100ns;
				SetWaitableTimer(m_paceTimer, &due, 0, nullptr, nullptr, FALSE);
				if (yieldOnWake) {
					HANDLE hs[2] = { m_evWake, m_paceTimer };
					if (WaitForMultipleObjects(2, hs, FALSE, 20) == WAIT_OBJECT_0)
						return false; // New Sim frame arrived -> yield Replay slot immediately.
				} else {
					WaitForSingleObject(m_paceTimer, 20);
				}
				continue;
			}
		} else if (rem > spinMargin) {
			const int64_t remMs = (rem * 1000LL) / m_qpcFreq;
			if (remMs >= 2LL) {
				if (yieldOnWake) {
					if (WaitForSingleObject(m_evWake, static_cast<DWORD>(remMs - 1LL)) == WAIT_OBJECT_0)
						return false;
				} else {
					Sleep(static_cast<DWORD>(remMs - 1LL));
				}
				continue;
			}
		}
		if (yieldOnWake && (m_hasPendingWork.load(std::memory_order_acquire) || m_stop.load(std::memory_order_acquire)))
			return false;
		YieldProcessor();
	}
}

bool D3D11Presenter::EnqueueStaticTexUpload(D11Surface9 *owner, ID3D11Texture2D *tex, uint32_t subres,
                                            uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                                            const void *data, uint32_t rowPitch, uint32_t bytes, bool isBC)
{
	constexpr size_t kMaxStaticUpQueueBytes = 48u * 1024u * 1024u;
	if (!m_thread || !owner || !tex || !data || bytes == 0 || bytes > 16u * 1024u * 1024u)
		return false;
	if (m_staticUpBytes.load(std::memory_order_relaxed) + bytes > kMaxStaticUpQueueBytes)
		return false;
	const auto *srcBytes = static_cast<const uint8_t *>(data);
	const auto &cb = owner->CpuBuf();
	uint8_t *bufPtr = nullptr; RawByteBuf::SharedBlock *sharedBlk = nullptr; bool ownsData = true;
	if (!cb.empty() && srcBytes >= cb.data() && srcBytes + bytes <= cb.data() + cb.size()) {
		if ((sharedBlk = owner->CpuBuf().retainShare()) != nullptr) {
			bufPtr = const_cast<uint8_t *>(srcBytes); ownsData = false; owner->AddInflightUpload();
		}
	}
	if (!sharedBlk) {
		bufPtr = new (std::nothrow) uint8_t[bytes];
		if (!bufPtr) return false;
		memcpy(bufPtr, data, bytes);
	}
	owner->AddRefPrivate();
	StaticTexUpload op{ owner, tex, bufPtr, sharedBlk, subres, x, y, w, h, rowPitch, bytes, isBC, ownsData };
	AcquireSRWLockExclusive(&m_staticUpLock);
	m_staticUpQ.push_back(op);
	m_staticUpBytes.fetch_add(bytes, std::memory_order_relaxed);
	m_hasStaticUploads.store(true, std::memory_order_release);
	ReleaseSRWLockExclusive(&m_staticUpLock);
	SetEvent(m_evWake);
	return true;
}

bool D3D11Presenter::EnqueueStaticTexUploadConverted(D11Surface9 *owner, ID3D11Texture2D *tex, uint32_t subres,
                                                     D3DFORMAT srcFmt, uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                                                     const uint8_t *src, int srcPitch)
{
	constexpr size_t kMaxStaticUpQueueBytes = 48u * 1024u * 1024u;
	const uint32_t rowPitch = w * 4u;
	const uint32_t bytes    = rowPitch * h;
	if (!m_thread || !owner || !tex || !src || bytes == 0 || bytes > 16u * 1024u * 1024u)
		return false;
	if (m_staticUpBytes.load(std::memory_order_relaxed) + bytes > kMaxStaticUpQueueBytes)
		return false;
	auto *copy = new (std::nothrow) uint8_t[bytes];
	if (!copy)
		return false;
	ConvertToBgra8(srcFmt, src, srcPitch, copy, static_cast<int>(rowPitch), w, h);
	owner->AddRefPrivate();
	StaticTexUpload op{ owner, tex, copy, nullptr, subres, x, y, w, h, rowPitch, bytes, false, true };
	AcquireSRWLockExclusive(&m_staticUpLock);
	m_staticUpQ.push_back(op);
	m_staticUpBytes.fetch_add(bytes, std::memory_order_relaxed);
	m_hasStaticUploads.store(true, std::memory_order_release);
	ReleaseSRWLockExclusive(&m_staticUpLock);
	SetEvent(m_evWake);
	return true;
}

void D3D11Presenter::DrainStaticTexUploads(int64_t budgetQpc, bool interleaveReplay)
{
	if (!m_hasStaticUploads.load(std::memory_order_acquire))
		return;
	LARGE_INTEGER t0{}, now{};
	if (budgetQpc > 0)
		QueryPerformanceCounter(&t0);

	for (;;) {
		StaticTexUpload op{};
		AcquireSRWLockExclusive(&m_staticUpLock);
		if (m_staticUpQ.empty()) {
			m_hasStaticUploads.store(false, std::memory_order_release);
			ReleaseSRWLockExclusive(&m_staticUpLock);
			return;
		}
		op = m_staticUpQ.front();
		m_staticUpQ.pop_front();
		if (m_staticUpQ.empty())
			m_hasStaticUploads.store(false, std::memory_order_release);
		ReleaseSRWLockExclusive(&m_staticUpLock);

		if (m_ctx && op.tex && op.data && op.w && op.h) {
			if (op.isBC) {
				m_ctx->UpdateSubresource(op.tex, op.subres, nullptr, op.data, op.rowPitch, 0);
			} else {
				D3D11_BOX box{ op.x, op.y, 0, op.x + op.w, op.y + op.h, 1 };
				m_ctx->UpdateSubresource(op.tex, op.subres, &box, op.data, op.rowPitch, 0);
			}
		}
		if (op.ownsData) delete[] op.data;
		else { if (op.sharedBlk) op.sharedBlk->Release(); if (op.owner) op.owner->ReleaseInflightUpload(); }
		m_staticUpBytes.fetch_sub(op.bytes, std::memory_order_relaxed);
		if (op.owner) op.owner->ReleasePrivate();

		if (budgetQpc > 0) {
			if (m_stop.load(std::memory_order_acquire) || m_hasPendingWork.load(std::memory_order_acquire))
				return;
			QueryPerformanceCounter(&now);
			if (now.QuadPart - t0.QuadPart >= budgetQpc)
				return;
		} else if (interleaveReplay && m_replaySlot >= 0 && m_cachedFocused && g_cfg.decoupledTick &&
		           SentinelLevel() >= DegradeLevel::kL4UniversalUltra &&
		           !m_deviceRemoved.load(std::memory_order_acquire) && m_lastPresentQpc > 0) {
			// Even during full pre-frame drain of a large texture burst, keep presenting live Replay frames
			// every ~3 ms so the display never sees a 12-19 ms upload hitch.
			QueryPerformanceCounter(&now);
			if (now.QuadPart - m_lastPresentQpc >= (m_qpcFreq * 3LL) / 1000LL)
				ExecuteDecoupledReplay(false);
		}
	}
}

void D3D11Presenter::DiscardStaticTexUploads()
{
	std::deque<StaticTexUpload> local;
	AcquireSRWLockExclusive(&m_staticUpLock);
	local.swap(m_staticUpQ);
	m_hasStaticUploads.store(false, std::memory_order_release);
	m_staticUpBytes.store(0, std::memory_order_relaxed);
	ReleaseSRWLockExclusive(&m_staticUpLock);
	for (auto &op : local) {
		if (op.ownsData) delete[] op.data;
		else { if (op.sharedBlk) op.sharedBlk->Release(); if (op.owner) op.owner->ReleaseInflightUpload(); }
		if (op.owner) op.owner->ReleasePrivate();
	}
}

void D3D11Presenter::PauseRenderTask(void *user, ID3D11Device *, ID3D11DeviceContext *)
{
	auto *s = static_cast<D3D11Presenter *>(user);
	s->ReleaseBackbuffer();
	SetEvent(s->m_evMainPaused);
	while (WaitForSingleObject(s->m_evMainResume, 250) == WAIT_TIMEOUT) {
		s->m_heartbeatMs.store(GetTickCount64(), std::memory_order_release);
		if (s->m_stop.load(std::memory_order_acquire))
			break;
	}
	s->AcquireBackbuffer();
}

bool D3D11Presenter::PauseForMainThreadSwapOp()
{
	if (!m_thread || !m_evMainPaused || !m_evMainResume || m_inSyncWait || m_inMainSwapOp.load(std::memory_order_acquire))
		return false;
	m_inSyncWait = true; m_inMainSwapOp.store(true, std::memory_order_release);
	ResetEvent(m_evMainPaused); ResetEvent(m_evMainResume); ResetEvent(m_evSyncDone);
	AcquireSRWLockExclusive(&m_queueLock);
	m_syncFn = &D3D11Presenter::PauseRenderTask; m_syncUser = this; m_syncPreserveReplay = false;
	m_hasPendingWork.store(true, std::memory_order_release);
	ReleaseSRWLockExclusive(&m_queueLock);
	SetEvent(m_evWake);
	WaitWithMsgPump(m_evMainPaused);
	if (m_stop.load(std::memory_order_acquire)) {
		SetEvent(m_evMainResume); m_inMainSwapOp.store(false, std::memory_order_release); m_inSyncWait = false;
		return false;
	}
	return true;
}

void D3D11Presenter::ResumeFromMainThreadSwapOp()
{
	SetEvent(m_evMainResume); WaitWithMsgPump(m_evSyncDone);
	m_inMainSwapOp.store(false, std::memory_order_release); m_inSyncWait = false;
}

void D3D11Presenter::ResizeSwapChain(UINT width, UINT height, bool force)
{
	if (!m_swapChain || m_inMainSwapOp.load(std::memory_order_acquire)) return;
	const UINT w = (std::max)(width, 64u), h = (std::max)(height, 64u);
	if (!force && m_isExclusiveFs.load(std::memory_order_acquire)) {
		const UINT gw = m_gameW.load(std::memory_order_relaxed), gh = m_gameH.load(std::memory_order_relaxed);
		if (gw >= 64u && gh >= 64u && (w != gw || h != gh)) return;
	}
	if (!force && w == m_swapW && h == m_swapH) return;
	IssueReportNotifyDeviceReset();
	if (GetCurrentThreadId() == m_hwndThreadId && PauseForMainThreadSwapOp()) {
		const HRESULT hr = m_swapChain->ResizeBuffers(SwapBufferCount(), w, h, DXGI_FORMAT_B8G8R8A8_UNORM, m_swapChainFlags);
		if (SUCCEEDED(hr)) { m_swapW = w; m_swapH = h; m_noTearFrames.store(4, std::memory_order_release); RecordLifecycle(LifecycleEvent::Resize, w, h); }
		else { Diag().dxgiErr.fetch_add(1u, std::memory_order_relaxed); LogWarn("D3D11Presenter: ResizeBuffers(%ux%u) failed (hr=0x%08X) -> recovering backbuffer", w, h, static_cast<unsigned>(hr)); }
		ResumeFromMainThreadSwapOp();
		return;
	}
	struct ResizeCtx { D3D11Presenter *self; UINT w, h; bool force; };
	ResizeCtx rc{ this, w, h, force };
	RunSyncOnRenderThread([](void *u, ID3D11Device *, ID3D11DeviceContext *) {
		auto *c = static_cast<ResizeCtx *>(u); auto *s = c->self;
		if (!s->m_swapChain || (!c->force && c->w == s->m_swapW && c->h == s->m_swapH)) return;
		s->ReleaseBackbuffer();
		const HRESULT hr = s->m_swapChain->ResizeBuffers(s->SwapBufferCount(), c->w, c->h, DXGI_FORMAT_B8G8R8A8_UNORM, s->m_swapChainFlags);
		if (SUCCEEDED(hr)) { s->m_swapW = c->w; s->m_swapH = c->h; s->m_noTearFrames.store(4, std::memory_order_release); RecordLifecycle(LifecycleEvent::Resize, c->w, c->h); }
		else { Diag().dxgiErr.fetch_add(1u, std::memory_order_relaxed); LogWarn("D3D11Presenter: ResizeBuffers(%ux%u) failed (hr=0x%08X) -> recovering backbuffer", c->w, c->h, static_cast<unsigned>(hr)); }
		s->AcquireBackbuffer();
	}, &rc);
}

bool D3D11Presenter::RecreateSwapChainMain()
{
	if (!m_dev || !m_hwnd || !PauseForMainThreadSwapOp()) return false;
	if (m_swapChain) {
		BOOL fs = FALSE;
		if (SUCCEEDED(m_swapChain->GetFullscreenState(&fs, nullptr)) && fs) m_swapChain->SetFullscreenState(FALSE, nullptr);
		m_swapChain->Release(); m_swapChain = nullptr;
	}
	m_isExclusiveFs.store(false, std::memory_order_release);
	IDXGIFactory1 *newFac = nullptr;
	if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&newFac))) && newFac) { if (m_factory) m_factory->Release(); m_factory = newFac; }
	const UINT rw = (std::max)(m_swapW, 64u), rh = (std::max)(m_swapH, 64u);
	const bool ok = CreateSwapChainAndBackbuffer(rw, rh);
	ResumeFromMainThreadSwapOp();
	if (ok) { m_swapRecreateFailCnt = 0u; LogInfo("D3D11Presenter: swapchain recreated after display/MUX switch (%ux%u)", rw, rh); }
	else {
		const uint64_t nowMs = GetTickCount64();
		if (nowMs - m_swapRecreateLastFailMs > 10000ull) m_swapRecreateFailCnt = 0u;
		m_swapRecreateLastFailMs = nowMs;
		if (++m_swapRecreateFailCnt >= 3u) { m_deviceRemoved.store(true, std::memory_order_release); LogError("D3D11Presenter: swapchain recreate failed %u times", m_swapRecreateFailCnt); SentinelOnTdr(); }
		else { m_needSwapRecreate.store(true, std::memory_order_release); m_fseSyncDue.store(true, std::memory_order_release); }
	}
	return ok;
}

void D3D11Presenter::SyncExclusiveFullscreenMain(bool forceCheck, bool forceExit)
{
	if (!m_dev || !m_hwnd || GetCurrentThreadId() != m_hwndThreadId) return;
	if (m_inSyncWait || m_inMainSwapOp.load(std::memory_order_acquire)) { m_fseSyncDue.store(true, std::memory_order_release); return; }
	if (m_needSwapRecreate.exchange(false, std::memory_order_acq_rel)) { if (!RecreateSwapChainMain()) return; forceCheck = true; }
	if (!m_swapChain) return;
	const bool focused = IsWindowVisible(m_hwnd) && !IsIconic(m_hwnd) && (GetForegroundWindow() == m_hwnd);
	const bool want    = !forceExit && g_cfg.exclusiveFullscreen && !g_cfg.borderless && focused &&
	                     !m_userWindowed.load(std::memory_order_acquire);
	const bool curFs0  = m_isExclusiveFs.load(std::memory_order_acquire);
	const bool due     = m_fseSyncDue.load(std::memory_order_acquire);
	const uint64_t nowMs = GetTickCount64();
	if (!forceCheck && !due && want == curFs0)
		return;
	if (want && !curFs0 && !forceCheck && nowMs < m_fseRetryAfterMs)
		return;
	m_fseLastCheckMs = nowMs;
	m_fseSyncDue.store(false, std::memory_order_release);

	// Never touch IDXGISwapChain from MainThread while RenderThread may be inside Present() (DXGI/RTSS/AMD race).
	if (!PauseForMainThreadSwapOp()) {
		m_fseSyncDue.store(true, std::memory_order_release);
		return;
	}

	BOOL curFs = FALSE;
	if (SUCCEEDED(m_swapChain->GetFullscreenState(&curFs, nullptr)))
		m_isExclusiveFs.store(curFs != FALSE, std::memory_order_release);

	bool exitedFse = false, enteredNonNativeFse = false;
	int fseMonX = 0, fseMonY = 0; UINT fseTargetW = 0u, fseTargetH = 0u;
	if (want != m_isExclusiveFs.load(std::memory_order_relaxed)) {
		if (want) {
			RefreshDisplayHz();
			HMONITOR hMon = MonitorFromWindow(m_hwnd, MONITOR_DEFAULTTONEAREST);
			MONITORINFO mi{ sizeof(mi) };
			UINT monW = m_swapW, monH = m_swapH;
			if (hMon && GetMonitorInfoA(hMon, &mi)) { fseMonX = mi.rcMonitor.left; fseMonY = mi.rcMonitor.top; monW = static_cast<UINT>((std::max)(64L, mi.rcMonitor.right - mi.rcMonitor.left)); monH = static_cast<UINT>((std::max)(64L, mi.rcMonitor.bottom - mi.rcMonitor.top)); }
			IDXGIOutput *out = nullptr;
			if (hMon && m_dxgiDev) {
				IDXGIAdapter *ad = nullptr;
				if (SUCCEEDED(m_dxgiDev->GetAdapter(&ad)) && ad) {
					for (UINT i = 0; !out; ++i) {
						IDXGIOutput *cand = nullptr;
						if (FAILED(ad->EnumOutputs(i, &cand)) || !cand) break;
						DXGI_OUTPUT_DESC od{};
						if (SUCCEEDED(cand->GetDesc(&od)) && od.Monitor == hMon) out = cand; else cand->Release();
					}
					ad->Release();
				}
			}
			if (!out) m_swapChain->GetContainingOutput(&out);
			const UINT gw = m_gameW.load(std::memory_order_relaxed), gh = m_gameH.load(std::memory_order_relaxed);
			const UINT wantW = (gw >= 64u && gh >= 64u) ? gw : m_swapW, wantH = (gw >= 64u && gh >= 64u) ? gh : m_swapH;
			const bool isNativeRes = (wantW == monW && wantH == monH);
			UINT targetW = wantW, targetH = wantH;
			if (isNativeRes) {
				// Zero-modeset native FSE: no ALLOW_MODE_SWITCH and no ResizeTarget -> prevents VidPN/DSC blackout on 2nd monitor.
				if ((m_swapChainFlags & DXGI_SWAP_CHAIN_FLAG_ALLOW_MODE_SWITCH) != 0u) {
					const UINT nf = m_swapChainFlags & ~DXGI_SWAP_CHAIN_FLAG_ALLOW_MODE_SWITCH;
					if (SUCCEEDED(m_swapChain->ResizeBuffers(SwapBufferCount(), m_swapW, m_swapH, DXGI_FORMAT_B8G8R8A8_UNORM, nf))) m_swapChainFlags = nf;
				}
			} else {
				DXGI_MODE_DESC wantMd{ wantW, wantH, { m_displayRefreshHz, 1u }, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_MODE_SCANLINE_ORDER_UNSPECIFIED, DXGI_MODE_SCALING_UNSPECIFIED };
				DXGI_MODE_DESC matchedMd = wantMd;
				if (!out || FAILED(out->FindClosestMatchingMode(&wantMd, &matchedMd, m_dev))) matchedMd = wantMd;
				if ((m_swapChainFlags & DXGI_SWAP_CHAIN_FLAG_ALLOW_MODE_SWITCH) == 0u) {
					const UINT tf = m_swapChainFlags | DXGI_SWAP_CHAIN_FLAG_ALLOW_MODE_SWITCH;
					if (SUCCEEDED(m_swapChain->ResizeBuffers(SwapBufferCount(), m_swapW, m_swapH, DXGI_FORMAT_B8G8R8A8_UNORM, tf))) m_swapChainFlags = tf;
				}
				m_swapChain->ResizeTarget(&matchedMd);
				targetW = matchedMd.Width; targetH = matchedMd.Height;
				if (matchedMd.RefreshRate.Denominator > 0u && matchedMd.RefreshRate.Numerator > 0u)
					m_displayRefreshHz = (matchedMd.RefreshRate.Numerator + matchedMd.RefreshRate.Denominator / 2u) / matchedMd.RefreshRate.Denominator;
			}
			const HRESULT hrFs = m_swapChain->SetFullscreenState(TRUE, out);
			if (out) out->Release();
			if (SUCCEEDED(hrFs)) {
				const HRESULT hrRb = m_swapChain->ResizeBuffers(SwapBufferCount(), targetW, targetH, DXGI_FORMAT_B8G8R8A8_UNORM, m_swapChainFlags);
				if (SUCCEEDED(hrRb)) { m_swapW = targetW; m_swapH = targetH; }
				if (!isNativeRes) { enteredNonNativeFse = true; fseTargetW = m_swapW; fseTargetH = m_swapH; }
				m_isExclusiveFs.store(true, std::memory_order_release); m_noTearFrames.store(0, std::memory_order_release);
				DebugSessionRecordSwapMeta(m_swapW, m_swapH, SwapBufferCount(), m_curMaxLatency, m_swapChainHasTearing, true, m_hasWaitableLatency, IsVirtualGpu(), !IsVirtualGpu());
				LogInfo("D3D11Presenter: True Exclusive Fullscreen ACTIVE (%ux%u@%uHz, native=%d, rb=0x%08X)", m_swapW, m_swapH, m_displayRefreshHz, isNativeRes ? 1 : 0, static_cast<unsigned>(hrRb));
			} else {
				m_isExclusiveFs.store(false, std::memory_order_release); m_fseRetryAfterMs = nowMs + 1500ull;
				LogWarn("D3D11Presenter: SetFullscreenState(TRUE) failed (hr=0x%08X) -> staying Borderless", static_cast<unsigned>(hrFs));
			}
		} else {
			m_swapChain->SetFullscreenState(FALSE, nullptr);
			const UINT noModeFlags = m_swapChainFlags & ~DXGI_SWAP_CHAIN_FLAG_ALLOW_MODE_SWITCH;
			if (SUCCEEDED(m_swapChain->ResizeBuffers(SwapBufferCount(), m_swapW, m_swapH, DXGI_FORMAT_B8G8R8A8_UNORM, noModeFlags))) m_swapChainFlags = noModeFlags;
			else m_swapChain->ResizeBuffers(SwapBufferCount(), m_swapW, m_swapH, DXGI_FORMAT_B8G8R8A8_UNORM, m_swapChainFlags);
			RefreshDisplayHz();
			m_isExclusiveFs.store(false, std::memory_order_release); m_noTearFrames.store(4, std::memory_order_release);
			DebugSessionRecordSwapMeta(m_swapW, m_swapH, SwapBufferCount(), m_curMaxLatency, m_swapChainHasTearing, false, m_hasWaitableLatency, IsVirtualGpu(), !IsVirtualGpu());
			m_fseRetryAfterMs = forceExit ? 0ull : (nowMs + 500ull); exitedFse = true;
			LogInfo("D3D11Presenter: exited True Exclusive Fullscreen -> Borderless Flip (MainThread)");
		}
	}

	ResumeFromMainThreadSwapOp();
	if (enteredNonNativeFse && fseTargetW >= 64u && fseTargetH >= 64u)
		SetWindowPos(m_hwnd, HWND_TOPMOST, fseMonX, fseMonY, static_cast<int>(fseTargetW), static_cast<int>(fseTargetH), SWP_NOACTIVATE | SWP_FRAMECHANGED);
	if (exitedFse && !IsIconic(m_hwnd)) {
		const LONG exSt = GetWindowLongA(m_hwnd, GWL_EXSTYLE); if ((exSt & WS_EX_APPWINDOW) == 0 || (exSt & WS_EX_TOOLWINDOW) != 0) SetWindowLongA(m_hwnd, GWL_EXSTYLE, (exSt & ~WS_EX_TOOLWINDOW) | WS_EX_APPWINDOW);
		if ((exSt & WS_EX_TOPMOST) != 0) SetWindowPos(m_hwnd, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE); if (!focused && (GetWindowLongA(m_hwnd, GWL_STYLE) & WS_CAPTION) == 0) ShowWindow(m_hwnd, SW_MINIMIZE);
	}
}

void D3D11Presenter::RefreshDisplayHz()
{
	uint32_t hz = 60u;
	MONITORINFOEXA mi{}; mi.cbSize = sizeof(mi);
	HMONITOR hm = m_hwnd ? MonitorFromWindow(m_hwnd, MONITOR_DEFAULTTONEAREST) : nullptr;
	if (hm && GetMonitorInfoA(hm, &mi)) {
		DEVMODEA dm{}; dm.dmSize = sizeof(dm);
		if (EnumDisplaySettingsA(mi.szDevice, ENUM_CURRENT_SETTINGS, &dm) && dm.dmDisplayFrequency >= 30u && dm.dmDisplayFrequency <= 1000u) hz = dm.dmDisplayFrequency;
	}
	m_displayRefreshHz = hz; SetDisplayRefreshHz(hz);
}

void D3D11Presenter::ExecuteOffscreenCmdSync(FrameCmdBuffer &buf, ID3D11RenderTargetView *mainRtv, SyncTaskFn afterFn, void *afterUser)
{
	if (!m_thread) return;
	struct OffCtx { D3D11Presenter *self; FrameCmdBuffer *buf; ID3D11RenderTargetView *mainRtv; SyncTaskFn afterFn; void *afterUser; } ctx{ this, &buf, mainRtv, afterFn, afterUser };
	RunSyncOnRenderThread([](void *u, ID3D11Device *dev, ID3D11DeviceContext *dctx) {
		auto *c = static_cast<OffCtx *>(u);
		if (c->buf && c->buf->CmdBytes() > 0u) {
			c->self->m_exec.ExecuteIsolatedOffscreen(*c->buf, c->mainRtv);
			c->buf->ReleaseRetained();
		}
		if (c->afterFn)
			c->afterFn(c->afterUser, dev, dctx);
	}, &ctx, /*preserveReplay=*/true);
}

bool D3D11Presenter::RefreshStaleSimPresent(const WorkItem &wi, bool simCanDirectBb, bool endGpuQ)
{
	if (!m_liveViewFn || !wi.mainRtv || !wi.colorSrv)
		return false;
	LARGE_INTEGER tFresh{};
	QueryPerformanceCounter(&tFresh);
	const float repEmaMs = m_localEmaRepMs;
	const int64_t repLeadQpc = (repEmaMs > 0.02f)
		? static_cast<int64_t>(static_cast<double>((std::min)(repEmaMs, 4.0f)) * static_cast<double>(m_qpcFreq) / 1000.0) : 0LL;
	int64_t evalQpc = tFresh.QuadPart + repLeadQpc;
	if (m_lastEvalQpc > 0 && evalQpc < m_lastEvalQpc && (m_lastEvalQpc - evalQpc) < (m_qpcFreq / 20LL))
		evalQpc = m_lastEvalQpc;
	m_lastEvalQpc = evalQpc;
	D3DMATRIX freshView{};
	float freshAlpha = 1.0f, freshProj = 1.0f, freshRadar = 0.0f;
	if (!m_liveViewFn(freshView, freshAlpha, freshProj, freshRadar, evalQpc, wi.frameId))
		return false;
	const bool repDirect = m_exec.Execute(m_cmdBufs[wi.slot], true, &freshView, wi.mainRtv,
	                                      simCanDirectBb ? m_bbRtv : nullptr, simCanDirectBb ? m_bbTex : nullptr,
	                                      freshAlpha, false, freshProj, freshRadar);
	if (endGpuQ) {
		m_ctx->End(m_tsEnd[m_tsWriteIdx]);
		m_ctx->End(m_tsDisjoint[m_tsWriteIdx]);
		m_tsIssued[m_tsWriteIdx] = true;
		m_tsWriteIdx = (m_tsWriteIdx + 1u) % kGpuQuerySlots;
	}
	PresentBackbuffer(repDirect ? nullptr : wi.colorSrv);
	return true;
}

void D3D11Presenter::SetGammaRamp(const D3DGAMMARAMP &ramp)
{
	bool isIdent = true;
	for (uint32_t i = 0u; i < 256u && isIdent; ++i) {
		const int e = static_cast<int>((i << 8u) | i);
		if (abs(static_cast<int>(ramp.red[i]) - e) > 128 || abs(static_cast<int>(ramp.green[i]) - e) > 128 || abs(static_cast<int>(ramp.blue[i]) - e) > 128)
			isIdent = false;
	}
	AcquireSRWLockExclusive(&m_gammaLock);
	if (!m_gammaHasRamp || memcmp(&m_gammaRamp, &ramp, sizeof(ramp)) != 0) {
		m_gammaRamp = ramp; m_gammaHasRamp = true;
		m_gammaActive.store(!isIdent, std::memory_order_release);
		m_gammaGen.fetch_add(1u, std::memory_order_release);
	}
	ReleaseSRWLockExclusive(&m_gammaLock);
}

void D3D11Presenter::SyncGammaLutOnRenderThread()
{
	const uint32_t gen = m_gammaGen.load(std::memory_order_acquire);
	if (gen == m_uploadedGammaGen) return;
	AcquireSRWLockShared(&m_gammaLock);
	const D3DGAMMARAMP tmp = m_gammaRamp;
	ReleaseSRWLockShared(&m_gammaLock);
	m_exec.UpdateGammaLut(tmp);
	m_uploadedGammaGen = gen;
}

} // namespace mc::gfx
