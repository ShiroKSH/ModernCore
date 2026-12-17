// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_presenter.h"
#include "../core/config.h"
#include "../core/debug_diag.h"
#include "../core/debug_cpu_profiler.h"
#include "../core/debug_session.h"
#include "../core/issue_reporter.h"
#include "../core/log.h"
#include "../core/sentinel.h"
#include "../core/telemetry.h"
#include "../sim/subtick_engine.h"
#include <algorithm>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace mc::gfx {

namespace {

constexpr UINT kMaxFrameLatency   = 4u; // Supports adaptive 1-4 in-flight GPU pace with kSwapBufferCount=6.
constexpr uint64_t kStallLimitMs  = 2500ull;
using CreateWaitableTimerExWFn    = HANDLE(WINAPI *)(LPSECURITY_ATTRIBUTES, LPCWSTR, DWORD, DWORD);
constexpr DWORD kHiResTimerFlag   = 0x00000002u;

} // namespace

bool D3D11Presenter::Init(HWND hwnd, UINT width, UINT height)
{
	m_hwnd         = hwnd;
	m_hwndThreadId = m_hwnd ? GetWindowThreadProcessId(m_hwnd, nullptr) : GetCurrentThreadId();
	m_swapW        = (std::max)(width, 64u);
	m_swapH        = (std::max)(height, 64u);

	if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&m_factory))) || !m_factory) {
		LogError("D3D11Presenter: CreateDXGIFactory1 failed");
		return false;
	}

	IDXGIFactory5 *fac5 = nullptr;
	if (SUCCEEDED(m_factory->QueryInterface(IID_PPV_ARGS(&fac5))) && fac5) {
		BOOL tearing = FALSE;
		if (SUCCEEDED(fac5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing, sizeof(tearing))))
			m_tearingSupported = (tearing != FALSE);
		fac5->Release();
	}

	D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
	const UINT flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
	HRESULT hr = CreateHighPerfD3D11Device(m_factory, flags, &m_dev, &m_ctx, &fl);
	if (FAILED(hr) || !m_dev || !m_ctx) {
		if (hr == DXGI_ERROR_UNSUPPORTED || hr == E_INVALIDARG || hr == E_NOINTERFACE) {
			m_unsupportedHw = true;
			LogInfo("D3D11Presenter: GPU lacks D3D11 FL 11.0 (hr=0x%08X)", static_cast<unsigned>(hr));
		} else {
			LogError("D3D11Presenter: D3D11CreateDevice failed (hr=0x%08X)", static_cast<unsigned>(hr));
		}
		return false;
	}

	if (!m_exec.Init(m_dev, m_ctx))
		return false;

	m_ctx->QueryInterface(IID_PPV_ARGS(&m_ctx1));
	if (SUCCEEDED(m_dev->QueryInterface(IID_PPV_ARGS(&m_dxgiDev))) && m_dxgiDev) {
		m_curMaxLatency = SwapBufferCount();
		m_dxgiDev->SetMaximumFrameLatency(m_curMaxLatency);
		if (m_exec.IsDiscreteGpu() && (SentinelEnv().hasAmazing || SentinelEnv().hasArizona))
			m_dxgiDev->SetGPUThreadPriority(-1); // Let out-of-process Chromium CEF GPU process preempt cleanly under WDDM.
	}

	if (!CreateSwapChainAndBackbuffer(m_swapW, m_swapH))
		return false;

	if (!IsVirtualGpu() || IsAppleMetal()) {
		D3D11_QUERY_DESC qdDis{ D3D11_QUERY_TIMESTAMP_DISJOINT, 0 };
		D3D11_QUERY_DESC qdTs{ D3D11_QUERY_TIMESTAMP, 0 };
		D3D11_QUERY_DESC qdEv{ D3D11_QUERY_EVENT, 0 };
		for (int i = 0; i < kGpuQuerySlots; ++i) {
			m_dev->CreateQuery(&qdDis, &m_tsDisjoint[i]); m_dev->CreateQuery(&qdTs, &m_tsStart[i]); m_dev->CreateQuery(&qdTs, &m_tsEnd[i]);
			m_tsIssued[i] = false;
		}
		for (int i = 0; i < 2; ++i) {
			m_dev->CreateQuery(&qdDis, &m_repTsDisjoint[i]); m_dev->CreateQuery(&qdTs, &m_repTsStart[i]); m_dev->CreateQuery(&qdTs, &m_repTsEnd[i]);
			m_repTsIssued[i] = false;
		}
		for (int i = 0; i < kGpuPaceSlots; ++i) m_dev->CreateQuery(&qdEv, &m_gpuPaceEv[i]);
	}
	m_repTsWriteIdx = 0u; m_repDiagTick = 0u; m_localWaitQpcSum = 0LL; m_localWsdBatch = 0u;
	m_gpuPaceIssuedSeq = 0; m_gpuPaceCompletedSeq = 0;

	m_evWake       = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	m_evSyncDone   = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	m_evMainPaused = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	m_evMainResume = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	if (HMODULE k32 = GetModuleHandleA("kernel32.dll")) {
		auto fn = reinterpret_cast<CreateWaitableTimerExWFn>(GetProcAddress(k32, "CreateWaitableTimerExW"));
		if (fn) m_paceTimer = fn(nullptr, nullptr, kHiResTimerFlag, TIMER_ALL_ACCESS);
	}
	for (int i = 0; i < kNumSlots; ++i) {
		m_evSlotFree[i] = CreateEventW(nullptr, TRUE, TRUE, nullptr);
		m_slotFree[i].store(true, std::memory_order_relaxed);
	}

	m_heartbeatMs.store(GetTickCount64(), std::memory_order_release);
	m_stop.store(false, std::memory_order_release);
	// 512 KB stack reservation: NVIDIA/AMD D3D11 user-mode drivers (nvwgf2um.dll) exceed 64 KB on Present/Draw.
	m_thread = CreateThread(nullptr, 524288u, ThreadEntry, this, STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
	if (!m_thread) {
		LogError("D3D11Presenter: CreateThread failed");
		return false;
	}
	// Keep RenderThread at NORMAL (BELOW_NORMAL causes macOS Parallels E-core demotion & AcquireWriteSlot priority inversion);
	// boost SimThread to ABOVE_NORMAL on VirtGpu so 100 Hz simulation never starves under mouse/Replay load.
	if (IsVirtualGpu()) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
	HangWatchdogStart(m_hwnd, m_thread); SetRenderThreadId(GetThreadId(m_thread));

	LogInfo("D3D11Presenter ready (%ux%u, FL=0x%X, tearing=%d, waitable=%d, buffers=%u, gpuPace=%d)",
	        m_swapW, m_swapH, static_cast<unsigned>(fl), m_tearingSupported ? 1 : 0,
	        m_hasWaitableLatency ? 1 : 0, SwapBufferCount(), m_gpuPaceEv[0] ? 1 : 0);
	return true;
}

void D3D11Presenter::Shutdown()
{
	HangWatchdogStop();
	if (m_thread) {
		Drain();
		m_stop.store(true, std::memory_order_release);
		SetEvent(m_evWake);
		if (m_evMainResume) SetEvent(m_evMainResume);
		const uint64_t tEnd = GetTickCount64() + 3000ull;
		while (GetTickCount64() < tEnd) {
			const DWORD wr = MsgWaitForMultipleObjects(1, &m_thread, FALSE, 50, QS_SENDMESSAGE);
			if (wr == WAIT_OBJECT_0) break;
			MSG msg{};
			PeekMessageA(&msg, nullptr, 0, 0, PM_NOREMOVE | PM_QS_SENDMESSAGE);
		}
		CloseHandle(m_thread);
		m_thread = nullptr;
	}
	DiscardStaticTexUploads();
	if (m_overlayShutFn) m_overlayShutFn();
	for (int i = 0; i < kGpuQuerySlots; ++i) {
		if (m_tsDisjoint[i]) { m_tsDisjoint[i]->Release(); m_tsDisjoint[i] = nullptr; }
		if (m_tsStart[i])    { m_tsStart[i]->Release();    m_tsStart[i]    = nullptr; }
		if (m_tsEnd[i])      { m_tsEnd[i]->Release();      m_tsEnd[i]      = nullptr; }
	}
	for (int i = 0; i < 2; ++i) {
		if (m_repTsDisjoint[i]) { m_repTsDisjoint[i]->Release(); m_repTsDisjoint[i] = nullptr; }
		if (m_repTsStart[i])    { m_repTsStart[i]->Release();    m_repTsStart[i]    = nullptr; }
		if (m_repTsEnd[i])      { m_repTsEnd[i]->Release();      m_repTsEnd[i]      = nullptr; }
		m_repTsIssued[i] = false;
	}
	m_repTsWriteIdx = 0u; m_repDiagTick = 0u; m_localWaitQpcSum = 0LL; m_localWsdBatch = 0u;
	for (int i = 0; i < kGpuPaceSlots; ++i) if (m_gpuPaceEv[i]) { m_gpuPaceEv[i]->Release(); m_gpuPaceEv[i] = nullptr; }
	m_gpuPaceIssuedSeq = 0; m_gpuPaceCompletedSeq = 0; m_localPresentBatch = 0; m_localReplayBatch = 0;
	m_localEmaRepMs = 0.0f; m_localEmaRep1Ms = 0.0f; m_localEmaRepTotMs = 0.0f; m_replayExecForSim = 0u; m_localEmaPresMs = 0.0f; m_emaFlushCounter = 0; m_hbCounter = 0; m_lastFocusCheckQpc = 0;
	m_exec.Shutdown();
	AcquireSRWLockExclusive(&m_cursorLock);
	if (m_cursorSrv) { m_cursorSrv->Release(); m_cursorSrv = nullptr; }
	ReleaseSRWLockExclusive(&m_cursorLock);
	ReleaseBackbuffer();
	if (m_rbStaging)    { m_rbStaging->Release(); m_rbStaging = nullptr; }
	if (m_swapChain) {
		BOOL fs = FALSE;
		if (SUCCEEDED(m_swapChain->GetFullscreenState(&fs, nullptr)) && fs) m_swapChain->SetFullscreenState(FALSE, nullptr);
		m_swapChain->Release(); m_swapChain = nullptr;
	}
	if (m_ctx1)      { m_ctx1->Release();      m_ctx1      = nullptr; }
	if (m_dxgiDev)   { m_dxgiDev->Release();   m_dxgiDev   = nullptr; }
	m_curMaxLatency = 0u; m_uploadedGammaGen = 0u;
	if (m_ctx)       { m_ctx->Release();       m_ctx       = nullptr; }
	if (m_dev)       { m_dev->Release();       m_dev       = nullptr; }
	if (m_factory)   { m_factory->Release();   m_factory   = nullptr; }
	if (m_evWake)       { CloseHandle(m_evWake);       m_evWake       = nullptr; }
	if (m_paceTimer)    { CloseHandle(m_paceTimer);    m_paceTimer    = nullptr; }
	if (m_evSyncDone)   { CloseHandle(m_evSyncDone);   m_evSyncDone   = nullptr; }
	if (m_evMainPaused) { CloseHandle(m_evMainPaused); m_evMainPaused = nullptr; }
	if (m_evMainResume) { CloseHandle(m_evMainResume); m_evMainResume = nullptr; }
	for (int i = 0; i < kNumSlots; ++i) {
		if (m_evSlotFree[i]) { CloseHandle(m_evSlotFree[i]); m_evSlotFree[i] = nullptr; }
	}
}

bool D3D11Presenter::CreateSwapChainAndBackbuffer(UINT w, UINT h)
{
	RefreshDisplayHz();
	m_legacySwapChain = false;
	UINT scFlags = 0u;
	HRESULT hr = E_FAIL;
	IDXGIFactory2 *fac2 = nullptr;
	if (SUCCEEDED(m_factory->QueryInterface(IID_PPV_ARGS(&fac2))) && fac2) {
		DXGI_SWAP_CHAIN_DESC1 scd{};
		scd.Width = w; scd.Height = h; scd.Format = DXGI_FORMAT_B8G8R8A8_UNORM; scd.SampleDesc = { 1, 0 };
		scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT; scd.BufferCount = SwapBufferCount();
		scd.Scaling = DXGI_SCALING_STRETCH; scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD; scd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
		const UINT tearFlag = (m_tearingSupported && g_cfg.allowTearing) ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u;
		scd.Flags = tearFlag; // Zero-modeset FSE on native res; ALLOW_MODE_SWITCH is added only for non-native FSE.
		IDXGISwapChain1 *sc1 = nullptr;
		hr = fac2->CreateSwapChainForHwnd(m_dev, m_hwnd, &scd, nullptr, nullptr, &sc1);
		if (FAILED(hr) && (scd.Flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING)) { scd.Flags = 0u; m_tearingSupported = false; hr = fac2->CreateSwapChainForHwnd(m_dev, m_hwnd, &scd, nullptr, nullptr, &sc1); }
		if (FAILED(hr)) { scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL; scd.Flags = 0u; m_tearingSupported = false; hr = fac2->CreateSwapChainForHwnd(m_dev, m_hwnd, &scd, nullptr, nullptr, &sc1); }
		if (SUCCEEDED(hr) && sc1) { m_swapChain = sc1; scFlags = scd.Flags; }
		fac2->Release();
	}
	if (!m_swapChain) {
		DXGI_SWAP_CHAIN_DESC sd0{};
		sd0.BufferCount = 2u; sd0.BufferDesc.Width = w; sd0.BufferDesc.Height = h; sd0.BufferDesc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
		sd0.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT; sd0.OutputWindow = m_hwnd; sd0.SampleDesc = { 1, 0 };
		sd0.Windowed = TRUE; sd0.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;
		m_tearingSupported = false;
		hr = m_factory->CreateSwapChain(m_dev, &sd0, &m_swapChain);
		if (SUCCEEDED(hr) && m_swapChain) m_legacySwapChain = true;
	}
	m_swapChainFlags = scFlags;
	if (FAILED(hr) || !m_swapChain) {
		LogError("D3D11Presenter: CreateSwapChain failed (hr=0x%08X)", static_cast<unsigned>(hr));
		return false;
	}
	m_swapChainHasTearing = (scFlags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING) != 0;
	m_hasWaitableLatency  = false;

	// Must be called AFTER CreateSwapChainForHwnd on both factories to block DXGI Alt+Enter hijack.
	m_factory->MakeWindowAssociation(m_hwnd, DXGI_MWA_NO_ALT_ENTER | DXGI_MWA_NO_WINDOW_CHANGES);
	IDXGIFactory *parentFac = nullptr;
	if (SUCCEEDED(m_swapChain->GetParent(IID_PPV_ARGS(&parentFac))) && parentFac) {
		parentFac->MakeWindowAssociation(m_hwnd, DXGI_MWA_NO_ALT_ENTER | DXGI_MWA_NO_WINDOW_CHANGES);
		parentFac->Release();
	}

	m_noTearFrames.store(3, std::memory_order_release);

	hr = m_swapChain->GetBuffer(0, IID_PPV_ARGS(&m_bbTex));
	if (FAILED(hr) || !m_bbTex)
		return false;
	hr = m_dev->CreateRenderTargetView(m_bbTex, nullptr, &m_bbRtv);
	IssueReportRecordGpuInfo(m_dev);
	DebugSessionRecordSwapMeta(w, h, SwapBufferCount(), m_curMaxLatency, m_swapChainHasTearing,
	                           m_isExclusiveFs.load(std::memory_order_relaxed), m_hasWaitableLatency, IsVirtualGpu(), !IsVirtualGpu());
	return SUCCEEDED(hr) && m_bbRtv != nullptr;
}

void D3D11Presenter::ReleaseBackbuffer()
{
	m_exec.InvalidateReplayCl();
	if (m_msaaResolveSrv) { m_msaaResolveSrv->Release(); m_msaaResolveSrv = nullptr; }
	if (m_msaaResolveTex) { m_msaaResolveTex->Release(); m_msaaResolveTex = nullptr; }
	m_msaaResolveW = m_msaaResolveH = 0;
	if (m_overlayFn) m_overlayFn(m_dev, m_ctx, nullptr, 0u, 0u);
	if (m_ctx) m_ctx->OMSetRenderTargets(0, nullptr, nullptr);
	if (m_bbRtv) { m_bbRtv->Release(); m_bbRtv = nullptr; }
	if (m_bbTex) { m_bbTex->Release(); m_bbTex = nullptr; }
	if (m_ctx) m_ctx->Flush();
}

void D3D11Presenter::WaitWithMsgPump(HANDLE ev)
{
	if (!ev) return;
	const uint64_t t0 = GetTickCount64();
	bool warned = false;
	for (;;) {
		// Pump QS_SENDMESSAGE so DWM/DXGI cross-thread SendMessage during Present never deadlocks.
		const DWORD r = MsgWaitForMultipleObjects(1, &ev, FALSE, 50, QS_SENDMESSAGE);
		if (r == WAIT_OBJECT_0)
			return;
		if (!warned && (GetTickCount64() - t0) > 1500ull) {
			warned = true;
			const uint64_t hbAge = GetTickCount64() - m_heartbeatMs.load(std::memory_order_acquire);
			LogWarn("WaitWithMsgPump stalled >1.5s (isSync=%d nextSlot=%d qCount=%d replaySlot=%d inPresent=%d hasSync=%d hbAge=%llu)",
			        (ev == m_evSyncDone) ? 1 : 0, m_nextSlot, m_qCount, m_replaySlot,
			        m_inPresent.load(std::memory_order_acquire) ? 1 : 0,
			        m_syncFn ? 1 : 0, static_cast<unsigned long long>(hbAge));
		}
		// PeekMessage with PM_NOREMOVE dispatches cross-thread sent messages without dequeuing WM_QUIT/posted input.
		MSG msg{};
		PeekMessageA(&msg, nullptr, 0, 0, PM_NOREMOVE | PM_QS_SENDMESSAGE);
		if (m_stop.load(std::memory_order_acquire))
			return;
	}
}

FrameCmdBuffer &D3D11Presenter::AcquireWriteSlot(int &outSlot)
{
	// Scan for an already-free slot first so SimThread never stalls on a pinned m_replaySlot during offscreen flushes.
	int slot = -1;
	for (int i = 0; i < kNumSlots; ++i) {
		const int cand = (m_nextSlot + i) % kNumSlots;
		if (m_slotFree[cand].load(std::memory_order_acquire)) {
			slot = cand;
			break;
		}
	}
	if (slot < 0) {
		// Wait on ALL kNumSlots free-events simultaneously (bWaitAll=FALSE): even if RenderThread pins
		// any slot as m_replaySlot concurrently, the other 3 slots still complete and wake us immediately
		// (mathematically eliminates ABBA deadlock on a newly-pinned replaySlot).
		const uint64_t t0 = GetTickCount64();
		bool warned = false;
		for (;;) {
			const DWORD r = MsgWaitForMultipleObjects(kNumSlots, m_evSlotFree, FALSE, 50, QS_SENDMESSAGE);
			if (r >= WAIT_OBJECT_0 && r < WAIT_OBJECT_0 + static_cast<DWORD>(kNumSlots)) {
				slot = static_cast<int>(r - WAIT_OBJECT_0);
				break;
			}
			if (!warned && (GetTickCount64() - t0) > 1500ull) {
				warned = true;
				const uint64_t hbAge = GetTickCount64() - m_heartbeatMs.load(std::memory_order_acquire);
				LogWarn("AcquireWriteSlot stalled >1.5s (nextSlot=%d qCount=%d replaySlot=%d inPresent=%d hasSync=%d hbAge=%llu)",
				        m_nextSlot, m_qCount, m_replaySlot,
				        m_inPresent.load(std::memory_order_acquire) ? 1 : 0,
				        m_syncFn ? 1 : 0, static_cast<unsigned long long>(hbAge));
			}
			MSG msg{};
			PeekMessageA(&msg, nullptr, 0, 0, PM_NOREMOVE | PM_QS_SENDMESSAGE);
			if (m_stop.load(std::memory_order_acquire)) {
				slot = m_nextSlot;
				break;
			}
		}
	}
	m_nextSlot = (slot + 1) % kNumSlots;
	m_cmdBufs[slot].Reset(++m_seq);
	outSlot = slot;
	return m_cmdBufs[slot];
}

void D3D11Presenter::SubmitSlot(int slot, ID3D11ShaderResourceView *colorSrv, ID3D11RenderTargetView *mainRtv,
                                bool isMinimized, DeferredReleaseQueue *releaseQueue, uint64_t frameId,
                                bool allowReplay, bool preserveReplay)
{
	if (slot < 0 || slot >= kNumSlots)
		return;
	if (colorSrv) colorSrv->AddRef();
	if (mainRtv)  mainRtv->AddRef();
	m_slotFree[slot].store(false, std::memory_order_release);
	ResetEvent(m_evSlotFree[slot]);

	AcquireSRWLockExclusive(&m_queueLock);
	m_pendingWork[m_qTail] = { slot, colorSrv, mainRtv, releaseQueue, frameId, isMinimized, allowReplay, preserveReplay };
	m_qTail = (m_qTail + 1) % kNumSlots;
	++m_qCount;
	m_hasPendingWork.store(true, std::memory_order_release);
	ReleaseSRWLockExclusive(&m_queueLock);
	SetEvent(m_evWake);

	if (!g_cfg.asyncPresent)
		WaitWithMsgPump(m_evSlotFree[slot]);
}

void D3D11Presenter::RunSyncOnRenderThread(SyncTaskFn fn, void *user, bool preserveReplay)
{
	if (!fn || !m_thread || m_inSyncWait)
		return;
	m_inSyncWait = true;
	ResetEvent(m_evSyncDone);
	AcquireSRWLockExclusive(&m_queueLock);
	m_syncFn             = fn;
	m_syncUser           = user;
	m_syncPreserveReplay = preserveReplay;
	m_hasPendingWork.store(true, std::memory_order_release);
	ReleaseSRWLockExclusive(&m_queueLock);
	SetEvent(m_evWake);
	WaitWithMsgPump(m_evSyncDone);
	m_inSyncWait = false;
}

void D3D11Presenter::BeginSubmitSlotWithSync(int slot, ID3D11RenderTargetView *mainRtv,
                                             DeferredReleaseQueue *releaseQueue, uint64_t frameId,
                                             bool preserveReplay, SyncTaskFn fn, void *user)
{
	if (!fn || !m_thread || m_inSyncWait)
		return;
	if (slot >= 0 && slot < kNumSlots) {
		if (mainRtv) mainRtv->AddRef();
		m_slotFree[slot].store(false, std::memory_order_release);
		ResetEvent(m_evSlotFree[slot]);
	}
	m_inSyncWait = true;
	ResetEvent(m_evSyncDone);
	// Enqueue flush WorkItem AND sync readback atomically under one lock so RenderThread never sneaks a
	// 1080p Replay + Present frame between the offscreen flush and CopySubresourceRegion/Map(READ).
	AcquireSRWLockExclusive(&m_queueLock);
	if (slot >= 0 && slot < kNumSlots) {
		m_pendingWork[m_qTail] = { slot, nullptr, mainRtv, releaseQueue, frameId, true, false, preserveReplay };
		m_qTail = (m_qTail + 1) % kNumSlots;
		++m_qCount;
	}
	m_syncFn             = fn;
	m_syncUser           = user;
	m_syncPreserveReplay = preserveReplay;
	m_hasPendingWork.store(true, std::memory_order_release);
	ReleaseSRWLockExclusive(&m_queueLock);
	SetEvent(m_evWake);
}

void D3D11Presenter::WaitSyncDone()
{
	if (!m_inSyncWait)
		return;
	WaitWithMsgPump(m_evSyncDone);
	m_inSyncWait = false;
}

void D3D11Presenter::AcquireBackbuffer()
{
	if (m_bbRtv) { m_bbRtv->Release(); m_bbRtv = nullptr; }
	if (m_bbTex) { m_bbTex->Release(); m_bbTex = nullptr; }
	if (!m_swapChain || !m_dev) return;
	if (SUCCEEDED(m_swapChain->GetBuffer(0, IID_PPV_ARGS(&m_bbTex))) && m_bbTex)
		m_dev->CreateRenderTargetView(m_bbTex, nullptr, &m_bbRtv);
	m_replayMatchSwap     = false;
	m_presPaceDelayMs     = 0.0f;
	m_gpuPaceCompletedSeq = m_gpuPaceIssuedSeq;
}

void D3D11Presenter::Drain()
{
	if (!m_thread)
		return;
	RunSyncOnRenderThread([](void *, ID3D11Device *, ID3D11DeviceContext *ctx) {
		if (ctx) ctx->Flush();
	}, nullptr);
}

bool D3D11Presenter::ExecuteReadbackNow(ID3D11Device *dev, ID3D11DeviceContext *dctx,
                                        ID3D11Texture2D *tex, uint32_t subres, uint32_t w, uint32_t h,
                                        uint8_t *dst, uint32_t dstPitch)
{
	if (!dev || !dctx || !tex || !dst || w == 0 || h == 0)
		return false;
	D3D11_TEXTURE2D_DESC td{};
	tex->GetDesc(&td);
	if (!m_rbStaging || m_rbW != w || m_rbH != h || m_rbFmt != td.Format) {
		if (m_rbStaging) { m_rbStaging->Release(); m_rbStaging = nullptr; }
		D3D11_TEXTURE2D_DESC sd{ w, h, 1, 1, td.Format, { 1, 0 }, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0 };
		if (FAILED(dev->CreateTexture2D(&sd, nullptr, &m_rbStaging)) || !m_rbStaging) return false;
		m_rbW = w; m_rbH = h; m_rbFmt = td.Format;
	}
	if (td.SampleDesc.Count > 1u) {
		D3D11_TEXTURE2D_DESC rtd{ td.Width, td.Height, 1, 1, td.Format, { 1, 0 }, D3D11_USAGE_DEFAULT, 0, 0, 0 };
		ID3D11Texture2D *tmp1x = nullptr;
		if (SUCCEEDED(dev->CreateTexture2D(&rtd, nullptr, &tmp1x)) && tmp1x) {
			dctx->ResolveSubresource(tmp1x, 0, tex, subres, td.Format);
			dctx->CopySubresourceRegion(m_rbStaging, 0, 0, 0, 0, tmp1x, 0, nullptr);
			tmp1x->Release();
		} else return false;
	} else {
		dctx->CopySubresourceRegion(m_rbStaging, 0, 0, 0, 0, tex, subres, nullptr);
	}
	const bool canInterleave = (m_replaySlot >= 0) && m_cachedFocused && g_cfg.decoupledTick &&
	                           g_cfg.cameraInterp && (GetMaxFps() == 0u || GetMaxFps() > g_cfg.simHz) &&
	                           SentinelLevel() >= DegradeLevel::kL4UniversalUltra &&
	                           !m_deviceRemoved.load(std::memory_order_acquire);
	D3D11_MAPPED_SUBRESOURCE ms{};
	HRESULT hr = E_FAIL;
	if (canInterleave) {
		dctx->Flush();
		LARGE_INTEGER rbT0{}, rbNow{};
		QueryPerformanceCounter(&rbT0);
		const int64_t fastPollLimit = (m_qpcFreq * 2LL) / 1000LL; // 2.0 ms fast-poll before interleaving a live Replay frame
		int64_t nextReplayQpc = rbT0.QuadPart + fastPollLimit;
		for (;;) {
			hr = dctx->Map(m_rbStaging, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &ms);
			if (hr != DXGI_ERROR_WAS_STILL_DRAWING) break;
			QueryPerformanceCounter(&rbNow);
			if (rbNow.QuadPart < nextReplayQpc) {
				YieldProcessor();
				continue;
			}
			m_heartbeatMs.store(GetTickCount64(), std::memory_order_release);
			if (m_stop.load(std::memory_order_acquire) || !ExecuteDecoupledReplay(false)) {
				hr = dctx->Map(m_rbStaging, 0, D3D11_MAP_READ, 0, &ms);
				break;
			}
			QueryPerformanceCounter(&rbNow);
			nextReplayQpc = rbNow.QuadPart + fastPollLimit;
		}
	} else {
		hr = dctx->Map(m_rbStaging, 0, D3D11_MAP_READ, 0, &ms);
	}
	if (FAILED(hr))
		return false;
	const bool isBC = (td.Format == DXGI_FORMAT_BC1_UNORM || td.Format == DXGI_FORMAT_BC1_TYPELESS || td.Format == DXGI_FORMAT_BC2_UNORM ||
	                   td.Format == DXGI_FORMAT_BC2_TYPELESS || td.Format == DXGI_FORMAT_BC3_UNORM || td.Format == DXGI_FORMAT_BC3_TYPELESS ||
	                   td.Format == DXGI_FORMAT_BC4_UNORM || td.Format == DXGI_FORMAT_BC4_TYPELESS || td.Format == DXGI_FORMAT_BC5_UNORM || td.Format == DXGI_FORMAT_BC5_TYPELESS);
	const uint32_t rows    = isBC ? ((h + 3u) / 4u) : h;
	const uint32_t copyRow = (std::min)(dstPitch, static_cast<uint32_t>(ms.RowPitch));
	for (uint32_t y = 0; y < rows; ++y) {
		memcpy(dst + static_cast<size_t>(y) * dstPitch,
		       static_cast<const uint8_t *>(ms.pData) + static_cast<size_t>(y) * ms.RowPitch,
		       copyRow);
	}
	dctx->Unmap(m_rbStaging, 0);
	LARGE_INTEGER rbDone{};
	QueryPerformanceCounter(&rbDone);
	m_lastReadbackDoneQpc = rbDone.QuadPart;
	return true;
}

bool D3D11Presenter::ReadbackTexToCpu(ID3D11Texture2D *tex, uint32_t subres, uint32_t w, uint32_t h,
                                      uint8_t *dst, uint32_t dstPitch, bool preserveReplay, bool resolveMain)
{
	if (!tex || !dst || w == 0 || h == 0)
		return false;
	struct RbCtx {
		D3D11Presenter  *self;
		ID3D11Texture2D *tex;
		uint32_t         subres, w, h, dstPitch;
		uint8_t         *dst;
		bool             resolveMain, ok;
	} ctx{ this, tex, subres, w, h, dstPitch, dst, resolveMain, false };
	RunSyncOnRenderThread([](void *u, ID3D11Device *dev, ID3D11DeviceContext *dctx) {
		auto *c = static_cast<RbCtx *>(u);
		ID3D11Texture2D *src = c->resolveMain ? c->self->ResolveMainReadbackTex(c->tex, c->w, c->h) : c->tex;
		c->ok = c->self->ExecuteReadbackNow(dev, dctx, src, (src != c->tex) ? 0u : c->subres, c->w, c->h, c->dst, c->dstPitch);
	}, &ctx, preserveReplay);
	return ctx.ok;
}

bool D3D11Presenter::CheckHeartbeatStalled() const
{
	if (!m_inPresent.load(std::memory_order_acquire))
		return false;
	const uint64_t hb = m_heartbeatMs.load(std::memory_order_acquire);
	return (GetTickCount64() - hb) > kStallLimitMs;
}

DWORD WINAPI D3D11Presenter::ThreadEntry(LPVOID param)
{
	static_cast<D3D11Presenter *>(param)->ThreadLoop();
	return 0;
}

void D3D11Presenter::SetCursorImage(ID3D11ShaderResourceView *srv, UINT w, UINT h, int hotX, int hotY)
{
	if (srv) srv->AddRef();
	ID3D11ShaderResourceView *old = nullptr;
	AcquireSRWLockExclusive(&m_cursorLock);
	old = m_cursorSrv; m_cursorSrv = srv; m_cursorW = w; m_cursorH = h; m_cursorHotX = hotX; m_cursorHotY = hotY;
	ReleaseSRWLockExclusive(&m_cursorLock);
	if (old) old->Release();
}
void D3D11Presenter::SetCursorPos(int x, int y) { m_cursorX.store(x, std::memory_order_relaxed); m_cursorY.store(y, std::memory_order_relaxed); }
void D3D11Presenter::SetCursorVisible(bool vis) { m_cursorVis.store(vis, std::memory_order_release); }

void D3D11Presenter::PresentBackbuffer(ID3D11ShaderResourceView *colorSrv, bool fromReplay, bool endRepTs)
{
	if (!m_swapChain || !m_bbRtv || m_deviceRemoved.load(std::memory_order_acquire)) {
		if (endRepTs && m_ctx && m_repTsEnd[m_repTsWriteIdx] && m_repTsDisjoint[m_repTsWriteIdx]) {
			m_ctx->End(m_repTsEnd[m_repTsWriteIdx]);
			m_ctx->End(m_repTsDisjoint[m_repTsWriteIdx]);
			m_repTsIssued[m_repTsWriteIdx] = true;
			m_repTsWriteIdx ^= 1u;
		}
		return;
	}

	m_lastPresentDirectBb = (colorSrv == nullptr);
	// When colorSrv == nullptr, Execute() already rendered directly into m_bbRtv (zero 1080p CopyResource!).
	if (colorSrv) {
		if (ID3D11ShaderResourceView *resSrv = m_exec.LastResolvedMainSrv()) colorSrv = resSrv;
		const bool gammaActive = m_gammaActive.load(std::memory_order_acquire);
		if (gammaActive) SyncGammaLutOnRenderThread();
		bool copied = false;
		if (m_bbTex && colorSrv == m_replayColorSrv && m_replayColorTex && m_replayMatchSwap) {
			if (gammaActive) m_exec.BlitToBackbuffer(m_bbRtv, m_swapW, m_swapH, colorSrv, true, true);
			else             m_ctx->CopyResource(m_bbTex, m_replayColorTex);
			copied = true;
		} else if (m_bbTex) {
			ID3D11Resource *srcRes = nullptr;
			colorSrv->GetResource(&srcRes);
			if (srcRes) {
				ID3D11Texture2D *srcTex = nullptr;
				if (SUCCEEDED(srcRes->QueryInterface(IID_PPV_ARGS(&srcTex))) && srcTex) {
					D3D11_TEXTURE2D_DESC td{};
					srcTex->GetDesc(&td);
					const bool exact1to1 = (td.Width == m_swapW && td.Height == m_swapH && td.Format == DXGI_FORMAT_B8G8R8A8_UNORM && td.MipLevels == 1u && td.ArraySize == 1u);
					if (!gammaActive && exact1to1) {
						if (td.SampleDesc.Count > 1u) m_ctx->ResolveSubresource(m_bbTex, 0, srcTex, 0, DXGI_FORMAT_B8G8R8A8_UNORM);
						else                          m_ctx->CopyResource(m_bbTex, srcTex);
						copied = true;
					} else if (td.SampleDesc.Count > 1u && td.Format == DXGI_FORMAT_B8G8R8A8_UNORM) {
						if (!m_msaaResolveTex || m_msaaResolveW != td.Width || m_msaaResolveH != td.Height) {
							if (m_msaaResolveSrv) { m_msaaResolveSrv->Release(); m_msaaResolveSrv = nullptr; }
							if (m_msaaResolveTex) { m_msaaResolveTex->Release(); m_msaaResolveTex = nullptr; }
							D3D11_TEXTURE2D_DESC rtd{ td.Width, td.Height, 1, 1, DXGI_FORMAT_B8G8R8A8_UNORM, { 1, 0 }, D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE, 0, 0 };
							if (SUCCEEDED(m_dev->CreateTexture2D(&rtd, nullptr, &m_msaaResolveTex)) && m_msaaResolveTex) {
								m_dev->CreateShaderResourceView(m_msaaResolveTex, nullptr, &m_msaaResolveSrv);
								m_msaaResolveW = td.Width; m_msaaResolveH = td.Height;
							}
						}
						if (m_msaaResolveTex && m_msaaResolveSrv) {
							m_ctx->ResolveSubresource(m_msaaResolveTex, 0, srcTex, 0, DXGI_FORMAT_B8G8R8A8_UNORM);
							m_exec.BlitToBackbuffer(m_bbRtv, m_swapW, m_swapH, m_msaaResolveSrv, gammaActive, td.Width == m_swapW && td.Height == m_swapH);
							copied = true;
						}
					} else if (gammaActive && exact1to1 && td.SampleDesc.Count == 1u) {
						m_exec.BlitToBackbuffer(m_bbRtv, m_swapW, m_swapH, colorSrv, true, true);
						copied = true;
					}
					srcTex->Release();
				}
				srcRes->Release();
			}
		}
		if (!copied)
			m_exec.BlitToBackbuffer(m_bbRtv, m_swapW, m_swapH, colorSrv, gammaActive, false);
	}
	if (m_overlayFn && (UiIsHudVisible() || UiIsMenuOpen() || UiIsDebugHud()))
		m_overlayFn(m_dev, m_ctx, m_bbRtv, m_swapW, m_swapH);
	if (m_cursorVis.load(std::memory_order_acquire)) {
		// In windowed/borderless Flip-Model, Windows already draws the native hardware OS cursor when
		// CURSOR_SHOWING is set; throttle GetCursorInfo Win32 syscall to ~60 Hz on 1000 Hz RenderThread.
		const uint64_t nowMs = GetTickCount64();
		if (nowMs - m_lastCursorCheckMs >= 16ull) {
			m_lastCursorCheckMs = nowMs;
			CURSORINFO ci{};
			ci.cbSize = sizeof(ci);
			m_cachedOsCursor = GetCursorInfo(&ci) && ((ci.flags & CURSOR_SHOWING) != 0) && (ci.hCursor != nullptr);
		}
		if (!m_cachedOsCursor) {
			ID3D11ShaderResourceView *cSrv = nullptr;
			UINT cw = 0, ch = 0;
			int hx = 0, hy = 0;
			AcquireSRWLockShared(&m_cursorLock);
			cSrv = m_cursorSrv;
			if (cSrv) cSrv->AddRef();
			cw = m_cursorW; ch = m_cursorH;
			hx = m_cursorHotX; hy = m_cursorHotY;
			ReleaseSRWLockShared(&m_cursorLock);
			if (cSrv && cw > 0 && ch > 0) {
				int cx = m_cursorX.load(std::memory_order_relaxed);
				int cy = m_cursorY.load(std::memory_order_relaxed);
				POINT pt{};
				if (m_hwnd && GetCursorPos(&pt) && ScreenToClient(m_hwnd, &pt)) {
					cx = pt.x;
					cy = pt.y;
				}
				m_exec.BlitCursorOverlay(m_bbRtv, m_swapW, m_swapH, cSrv, cx - hx, cy - hy, cw, ch);
			}
			if (cSrv) cSrv->Release();
		}
	}
	if (endRepTs && m_ctx && m_repTsEnd[m_repTsWriteIdx] && m_repTsDisjoint[m_repTsWriteIdx]) {
		m_ctx->End(m_repTsEnd[m_repTsWriteIdx]);
		m_ctx->End(m_repTsDisjoint[m_repTsWriteIdx]);
		m_repTsIssued[m_repTsWriteIdx] = true;
		m_repTsWriteIdx ^= 1u;
	}
	UINT flags = 0;
	const int noTear = m_noTearFrames.load(std::memory_order_acquire);
	const uint32_t curCap = GetMaxFps();
	const bool needTear = (curCap == 0u || curCap > m_displayRefreshHz);
	if (noTear > 0)
		m_noTearFrames.store(noTear - 1, std::memory_order_release);
	else if (!m_isExclusiveFs.load(std::memory_order_acquire) && m_swapChainHasTearing && g_cfg.allowTearing &&
	         m_cachedFocused && !m_focusInvalidated.load(std::memory_order_acquire) && needTear)
		flags = DXGI_PRESENT_ALLOW_TEARING;

	float presMs = 0.0f;
	int64_t endQpc = 0;
	if (m_needSwapRecreate.load(std::memory_order_acquire)) { UpdateRenderFps(fromReplay ? m_lastRepExecMs : m_lastRenderMs, 0.0f, endQpc, fromReplay); return; }
	const HRESULT hr = PresentSwapChain(flags, fromReplay && (noTear == 0), true, presMs, endQpc);
	if (curCap != 0u || !IsHybridGpu() || m_isExclusiveFs.load(std::memory_order_relaxed)) {
		m_presPaceDelayMs = 0.0f;
	} else if (fromReplay && noTear == 0) {
		if (presMs > 0.85f)
			m_presPaceDelayMs = (std::min)(4.0f, m_presPaceDelayMs + (std::min)(1.0f, (presMs - 0.55f) * 0.35f));
		else if (presMs < 0.28f && m_presPaceDelayMs > 0.0f)
			m_presPaceDelayMs = (m_presPaceDelayMs > 0.20f) ? (m_presPaceDelayMs * 0.85f - 0.05f) : 0.0f;
	}
	m_localEmaPresMs = (m_localEmaPresMs <= 0.0f) ? presMs : (m_localEmaPresMs * 0.9f + presMs * 0.1f);
	++m_localPresentBatch;
	if (!fromReplay || m_localPresentBatch >= 64u) {
		m_presentCount.fetch_add(m_localPresentBatch, std::memory_order_relaxed);
		m_localPresentBatch = 0u;
		m_emaPresentMs.store(m_localEmaPresMs, std::memory_order_relaxed);
	}

	if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) {
		const HRESULT reason = m_dev ? m_dev->GetDeviceRemovedReason() : hr;
		if (reason == S_OK && !m_deviceRemoved.load(std::memory_order_acquire)) {
			if (!m_needSwapRecreate.exchange(true, std::memory_order_acq_rel)) {
				m_fseSyncDue.store(true, std::memory_order_release);
				LogWarn("D3D11Presenter: display/MUX switch invalidated swapchain (hr=0x%08X, reason=0x00000000) -> auto-recreating", static_cast<unsigned>(hr));
			}
		} else if (!m_deviceRemoved.exchange(true, std::memory_order_acq_rel)) {
			Diag().dxgiErr.fetch_add(1u, std::memory_order_relaxed);
			m_gpuPaceCompletedSeq = m_gpuPaceIssuedSeq;
			LogError("D3D11Presenter: Present device lost (hr=0x%08X, reason=0x%08X)", static_cast<unsigned>(hr), static_cast<unsigned>(reason));
			SentinelOnTdr();
		}
	}
	UpdateRenderFps(fromReplay ? m_lastRepExecMs : m_lastRenderMs, presMs, endQpc, fromReplay);
}

void D3D11Presenter::ReleaseReplaySlot()
{
	if (m_replaySlot < 0) return;
	// Clear cached replay SRV/buffer pointers BEFORE releasing retained COM refs (zero UAF).
	m_exec.InvalidateReplayCache();
	if (m_replayColorSrv) { m_replayColorSrv->Release(); m_replayColorSrv = nullptr; }
	if (m_replayColorTex) { m_replayColorTex->Release(); m_replayColorTex = nullptr; }
	if (m_replayMainRtv)  { m_replayMainRtv->Release();  m_replayMainRtv  = nullptr; }
	m_cmdBufs[m_replaySlot].ReleaseRetained();
	m_slotFree[m_replaySlot].store(true, std::memory_order_release);
	SetEvent(m_evSlotFree[m_replaySlot]);
	m_replaySlot = -1; m_lastCanPinReplay = false; m_replayFrameId = 0; m_replayMatchSwap = false;
	m_replaySlotAtomic.store(-1, std::memory_order_release);
}

void D3D11Presenter::ExecutePresent(const WorkItem &wi)
{
	// Fast non-destructive offscreen flush path: executes offscreen RT/upload commands WITHOUT destroying
	// the pinned m_replaySlot so RenderThread keeps presenting 1000+ FPS during streaming & readback bursts!
	if (wi.preserveReplay) {
		m_exec.Execute(m_cmdBufs[wi.slot], false, nullptr, wi.mainRtv, nullptr, nullptr, 1.0f, true);
		if (wi.colorSrv) wi.colorSrv->Release();
		if (wi.mainRtv)  wi.mainRtv->Release();
		m_cmdBufs[wi.slot].ReleaseRetained();
		m_slotFree[wi.slot].store(true, std::memory_order_release);
		SetEvent(m_evSlotFree[wi.slot]);
		return;
	}

	// Keep m_lastFocused accurate in both SimHz=0 (no replay) and SimHz>0 modes (16 ms throttle).
	{
		const uint64_t nowMs = GetTickCount64();
		if (m_focusInvalidated.exchange(false, std::memory_order_acq_rel) || nowMs - m_lastFocusCheckMs >= 16ull) {
			m_lastFocusCheckMs = nowMs;
			m_cachedFocused = m_hwnd && IsWindowVisible(m_hwnd) && !IsIconic(m_hwnd) &&
			                  (GetForegroundWindow() == m_hwnd);
			m_lastFocused.store(m_cachedFocused, std::memory_order_relaxed);
		}
	}
	// Release previous pinned replay slot before executing the fresh Sim frame.
	ReleaseReplaySlot();

	const uint32_t cap = GetMaxFps();
	const bool subtickDownsample = mc::sim::IsSubtickDownsampleActive();
	const uint32_t effCfgSimHz = (g_cfg.cameraInterp || (cap > 0u && g_cfg.simHz > cap)) ? g_cfg.simHz : 0u;
	uint32_t effSimHz = 0u, presentStride = 0u;
	ComputeSimPacing(effCfgSimHz, cap, effSimHz, presentStride);
	const bool lockStepDownsample = !subtickDownsample && (presentStride > 1u);

	if (cap != m_lastCapFps) {
		m_lastCapFps        = cap;
		m_nextPresentQpc    = 0;
		m_downsampleCounter = 0;
	}

	// Enable sub-tick interpolation only when True-3D Replay has headroom (skip when GPU-bound below SimHz to avoid alpha=1.35 snapbacks).
	const float curFps = m_measuredRenderFps.load(std::memory_order_relaxed);
	const bool wantInterp = g_cfg.cameraInterp && !subtickDownsample && !lockStepDownsample &&
	                        (effCfgSimHz > 0u) && (cap == 0u || cap > effCfgSimHz) && !UpdateGpuBoundNoReplay(effCfgSimHz, cap, curFps);
	const bool paceWithCap = !wi.isMinimized && (wi.colorSrv != nullptr) &&
	                         wantInterp && wi.allowReplay && (cap > 0u) && (effCfgSimHz == 0u || cap != effCfgSimHz);
	if (wi.isMinimized) { WaitForGpuPaceSlot(1u, false); Sleep(16); }
	else if ((wantInterp ? (wi.allowReplay || m_gpuPaceIssuedSeq > m_gpuPaceCompletedSeq) : m_gpuBoundNoReplay) &&
	         g_cfg.decoupledTick && !ShouldBypassGpuPaceQuery(cap, curFps))
		WaitForGpuPaceSlot(wantInterp ? (wi.allowReplay ? ComputeGpuPaceDepth(cap, curFps) : 1u) : 2u, false);
	LARGE_INTEGER t0{}, t1{}; QueryPerformanceCounter(&t0);
	const float presCapMs = (m_localEmaPresMs > 0.1f) ? (m_localEmaPresMs + 0.5f) : 2.5f;
	const float simLeadMs = (std::min)((std::max)(m_localEmaSimLeadMs, 0.25f), (std::max)(0.8f, presCapMs));
	const int64_t simLeadQpc = static_cast<int64_t>(static_cast<double>(simLeadMs) * static_cast<double>(m_qpcFreq) / 1000.0);
	// Sim frame takes simEmaMs (1-4 ms) to execute before Present, unlike Replay (0.02 ms):
	// always lead Sim evalQpc by simLeadQpc so Sim Present lands smoothly in time with Replay #1 (zero 60 Hz sawtooth jump!).
	int64_t evalQpc = t0.QuadPart + simLeadQpc;
	if (paceWithCap && m_nextPresentQpc > 0) {
		const int64_t wakeAt = m_nextPresentQpc - simLeadQpc;
		if (wakeAt > t0.QuadPart) {
			const int64_t spinMargin = m_qpcFreq / 2000LL;
			for (;;) {
				QueryPerformanceCounter(&t0);
				const int64_t rem = wakeAt - t0.QuadPart;
				if (rem <= 0) break;
				if (rem > spinMargin && m_paceTimer) {
					const int64_t wait100ns = ((rem - spinMargin) * 10000000LL) / m_qpcFreq;
					if (wait100ns > 1000LL) {
						LARGE_INTEGER due{};
						due.QuadPart = -wait100ns;
						SetWaitableTimer(m_paceTimer, &due, 0, nullptr, nullptr, FALSE);
						WaitForSingleObject(m_paceTimer, 16);
						continue;
					}
				}
				YieldProcessor();
			}
		}
		evalQpc = (m_nextPresentQpc > t0.QuadPart + simLeadQpc) ? m_nextPresentQpc : (t0.QuadPart + simLeadQpc);
	}
	if (m_lastEvalQpc > 0 && evalQpc < m_lastEvalQpc && (m_lastEvalQpc - evalQpc) < (m_qpcFreq / 20LL))
		evalQpc = m_lastEvalQpc;
	const bool hudActive = UiIsHudVisible() || UiIsMenuOpen() || UiIsDebugHud();
	static uint32_t s_hiddenGpuQ = 0u;
	const bool periodicGpuQ = !hudActive && ((++s_hiddenGpuQ & (s_hiddenGpuQ < 256u ? 7u : 31u)) == 0u);
	const bool doGpuQ = !m_exec.WantsGpuProfNextSim() &&
	                    (hudActive || periodicGpuQ) &&
	                    m_tsDisjoint[m_tsWriteIdx] && m_tsStart[m_tsWriteIdx] && m_tsEnd[m_tsWriteIdx];
	if (doGpuQ) { PollGpuTimer(); m_ctx->Begin(m_tsDisjoint[m_tsWriteIdx]); m_ctx->End(m_tsStart[m_tsWriteIdx]); }

	const bool canPinReplay = wantInterp && wi.allowReplay && g_cfg.decoupledTick && (g_cfg.simHz > 0u) && (cap == 0u || cap > g_cfg.simHz) &&
	                          (m_lastGpuMs <= 0.0f || m_lastGpuMs < (1000.0f / static_cast<float>(g_cfg.simHz)) + 1.5f) && SentinelLevel() >= DegradeLevel::kL4UniversalUltra && !wi.isMinimized && wi.colorSrv != nullptr && wi.mainRtv != nullptr;
	m_lastCanPinReplay = canPinReplay;
	ID3D11Texture2D *simColorTex = nullptr;
	bool simMatchSwap = false;
	if (!wi.isMinimized && m_bbTex && m_bbRtv && wi.colorSrv) {
		ID3D11Resource *srcRes = nullptr;
		wi.colorSrv->GetResource(&srcRes);
		if (srcRes) {
			if (SUCCEEDED(srcRes->QueryInterface(IID_PPV_ARGS(&simColorTex))) && simColorTex) {
				D3D11_TEXTURE2D_DESC td{};
				simColorTex->GetDesc(&td);
				simMatchSwap = (td.Width == m_swapW && td.Height == m_swapH && td.Format == DXGI_FORMAT_B8G8R8A8_UNORM &&
				                td.SampleDesc.Count == 1u && td.MipLevels == 1u && td.ArraySize == 1u);
			}
			srcRes->Release();
		}
	}
	const bool simCanDirectBb = !wi.isMinimized && !lockStepDownsample && !m_gammaActive.load(std::memory_order_acquire) && simMatchSwap && m_bbRtv && m_bbTex;
	m_lastFrameId  = wi.frameId;
	m_lastCmdBytes = static_cast<uint32_t>(m_cmdBufs[wi.slot].CmdBytes());
	const bool willRefreshSim = canPinReplay && wantInterp && m_liveViewFn && !m_exec.IsVirtualGpu() && (m_lastGpuMs < 6.0f) &&
	                            simCanDirectBb && m_exec.LastSimDirectBb() && (m_lastCmdBytes >= 65536u || m_localEmaSimLeadMs >= 1.2f);
	if (!willRefreshSim) m_lastEvalQpc = evalQpc;
	D3DMATRIX liveView{};
	float subTickAlpha = 1.0f, projScale = 1.0f, radarDYaw = 0.0f;
	const bool hasLive = !willRefreshSim && wantInterp && wi.allowReplay && g_cfg.decoupledTick && m_liveViewFn &&
	                     m_liveViewFn(liveView, subTickAlpha, projScale, radarDYaw, evalQpc, wi.frameId);
	const bool simDirectBb = m_exec.Execute(m_cmdBufs[wi.slot], false, hasLive ? &liveView : nullptr, wi.mainRtv,
	               simCanDirectBb ? m_bbRtv : nullptr, simCanDirectBb ? m_bbTex : nullptr,
	               hasLive ? subTickAlpha : 1.0f, false,
	               hasLive ? projScale : 1.0f, hasLive ? radarDYaw : 0.0f, willRefreshSim, canPinReplay);
	const bool prepSkipped = m_exec.LastPrepSkippedDraw();
	if (doGpuQ && !prepSkipped) {
		m_ctx->End(m_tsEnd[m_tsWriteIdx]); m_ctx->End(m_tsDisjoint[m_tsWriteIdx]);
		m_tsIssued[m_tsWriteIdx] = true; m_tsWriteIdx = (m_tsWriteIdx + 1u) % kGpuQuerySlots;
	}
	QueryPerformanceCounter(&t1);
	m_lastRenderMs = static_cast<float>(static_cast<double>(t1.QuadPart - t0.QuadPart) * m_qpcToMs);
	const float prevS = m_emaSimExecMs.load(std::memory_order_relaxed);
	m_emaSimExecMs.store((prevS <= 0.0f) ? m_lastRenderMs : (prevS * 0.9f + m_lastRenderMs * 0.1f), std::memory_order_relaxed);
	const float leadSample = (std::clamp)(m_lastRenderMs, 0.2f, 3.5f);
	m_localEmaSimLeadMs = (leadSample < m_localEmaSimLeadMs) ? (m_localEmaSimLeadMs * 0.75f + leadSample * 0.25f) : (m_localEmaSimLeadMs * 0.9f + leadSample * 0.1f);
	if (wi.releaseQueue && wi.frameId >= 3u)
		wi.releaseQueue->FlushUpTo(wi.frameId - 3u);
	bool gpuQEnded = !(doGpuQ && prepSkipped);
	if (!wi.isMinimized && wi.colorSrv) {
		bool allowPresent = true;
		if (subtickDownsample || presentStride == 1u) allowPresent = true;
		else if (lockStepDownsample) { allowPresent = (++m_downsampleCounter >= presentStride); if (allowPresent) m_downsampleCounter = 0; }
		else if (cap > 0 && (effCfgSimHz == 0u || cap != effCfgSimHz)) allowPresent = WaitForPresentSlot(cap, false);
		if (allowPresent) {
			const bool wantRef = prepSkipped || ((m_lastGpuMs < 6.0f) && ((willRefreshSim && simDirectBb) || (canPinReplay && hasLive && simDirectBb && !m_exec.IsVirtualGpu() && m_lastRenderMs >= 1.2f)));
			if (wantRef && RefreshStaleSimPresent(wi, simCanDirectBb, !gpuQEnded)) {
				gpuQEnded = true;
			} else {
				bool fbDirect = simDirectBb;
				if (prepSkipped)
					fbDirect = m_exec.Execute(m_cmdBufs[wi.slot], true, nullptr, wi.mainRtv, simCanDirectBb ? m_bbRtv : nullptr, simCanDirectBb ? m_bbTex : nullptr, 1.0f, false, 1.0f, 0.0f);
				if (!gpuQEnded) {
					m_ctx->End(m_tsEnd[m_tsWriteIdx]); m_ctx->End(m_tsDisjoint[m_tsWriteIdx]);
					m_tsIssued[m_tsWriteIdx] = true; m_tsWriteIdx = (m_tsWriteIdx + 1u) % kGpuQuerySlots; gpuQEnded = true;
				}
				PresentBackbuffer(fbDirect ? nullptr : wi.colorSrv);
			}
		}
	}
	if (!gpuQEnded) {
		m_ctx->End(m_tsEnd[m_tsWriteIdx]); m_ctx->End(m_tsDisjoint[m_tsWriteIdx]);
		m_tsIssued[m_tsWriteIdx] = true; m_tsWriteIdx = (m_tsWriteIdx + 1u) % kGpuQuerySlots;
	}
	if (canPinReplay) {
		m_replaySlot = wi.slot; m_replaySlotAtomic.store(wi.slot, std::memory_order_release);
		m_replayFrameId = wi.frameId; m_replayExecForSim = 0u; m_replayColorSrv = wi.colorSrv; m_replayMainRtv = wi.mainRtv;
		m_replayMatchSwap = simMatchSwap; m_replayColorTex = simColorTex;
	} else {
		if (simColorTex) simColorTex->Release(); if (wi.colorSrv) wi.colorSrv->Release(); if (wi.mainRtv) wi.mainRtv->Release();
		m_cmdBufs[wi.slot].ReleaseRetained(); m_slotFree[wi.slot].store(true, std::memory_order_release); SetEvent(m_evSlotFree[wi.slot]);
	}
}

void D3D11Presenter::ThreadLoop()
{
	LARGE_INTEGER freq{};
	QueryPerformanceFrequency(&freq);
	if (freq.QuadPart > 0) m_qpcFreq = freq.QuadPart;
	m_qpcToMs = 1000.0 / static_cast<double>(m_qpcFreq);

	for (;;) {
		if ((++m_hbCounter & 63u) == 0u)
			m_heartbeatMs.store(GetTickCount64(), std::memory_order_release);

		WorkItem wi{};
		bool hasWork = false, sPreserveReplay = false, syncWaiting = false;
		SyncTaskFn sFn = nullptr;
		void *sUser = nullptr;

		if (m_hasPendingWork.load(std::memory_order_acquire)) {
			AcquireSRWLockExclusive(&m_queueLock);
			if (m_qCount > 0) {
				wi = m_pendingWork[m_qHead];
				m_qHead = (m_qHead + 1) % kNumSlots;
				--m_qCount;
				hasWork = true;
				syncWaiting = (m_syncFn != nullptr);
			} else if (m_syncFn) {
				sFn = m_syncFn; sUser = m_syncUser; sPreserveReplay = m_syncPreserveReplay;
				m_syncFn = nullptr; m_syncUser = nullptr; m_syncPreserveReplay = false;
			}
			if (m_qCount == 0 && !m_syncFn)
				m_hasPendingWork.store(false, std::memory_order_release);
			ReleaseSRWLockExclusive(&m_queueLock);
		}

		if (hasWork) {
			m_heartbeatMs.store(GetTickCount64(), std::memory_order_release);
			DrainStaticTexUploads(0, !syncWaiting);
			ExecutePresent(wi);
			// During heavy streaming bursts (preserveReplay), interleave a live Replay frame
			// whenever >=2 ms elapsed since last Present (unless SimThread is waiting on a sync readback).
			if (wi.preserveReplay && !syncWaiting && m_replaySlot >= 0 && m_cachedFocused && g_cfg.decoupledTick &&
			    SentinelLevel() >= DegradeLevel::kL4UniversalUltra &&
			    !m_deviceRemoved.load(std::memory_order_acquire) && m_lastPresentQpc > 0) {
				LARGE_INTEGER nowQ{};
				QueryPerformanceCounter(&nowQ);
				if (nowQ.QuadPart - m_lastPresentQpc >= (m_qpcFreq * 2LL) / 1000LL)
					ExecuteDecoupledReplay(false);
			}
			continue;
		}
		if (sFn) {
			DrainStaticTexUploads(0);
			if (!sPreserveReplay) ReleaseReplaySlot();
			sFn(sUser, m_dev, m_ctx);
			SetEvent(m_evSyncDone);
			continue;
		}
		if (m_trimRequested.exchange(false, std::memory_order_acq_rel) && m_dxgiDev && !m_deviceRemoved.load(std::memory_order_relaxed)) {
			IDXGIDevice3 *d3 = nullptr;
			if (SUCCEEDED(m_dxgiDev->QueryInterface(IID_PPV_ARGS(&d3))) && d3) { d3->Trim(); d3->Release(); }
		}
		if (m_stop.load(std::memory_order_acquire)) { ReleaseReplaySlot(); break; }

		if (m_replaySlot >= 0 && g_cfg.decoupledTick &&
		    SentinelLevel() >= DegradeLevel::kL4UniversalUltra && !m_deviceRemoved.load(std::memory_order_acquire)) {
			if (m_focusInvalidated.exchange(false, std::memory_order_acq_rel) || !m_cachedFocused || m_lastPresentQpc == 0 ||
			    (m_lastPresentQpc - m_lastFocusCheckQpc) >= (m_qpcFreq >> 6)) {
				m_lastFocusCheckQpc = m_lastPresentQpc;
				m_cachedFocused = m_hwnd && IsWindowVisible(m_hwnd) && !IsIconic(m_hwnd) && (GetForegroundWindow() == m_hwnd);
				m_lastFocused.store(m_cachedFocused, std::memory_order_relaxed);
			}
			if (m_cachedFocused) {
				// Drain first-time streaming texture uploads in <=1.5 ms slices between live Replay frames
				// so even 64 MB mid-frame texture loads stay butter-smooth without killing m_replaySlot!
				if (m_hasStaticUploads.load(std::memory_order_acquire))
					DrainStaticTexUploads((m_qpcFreq * 3LL) / 2000LL);
				// Coalesce back-to-back Readback bursts (e.g. Arizona 6x 512x512 RwRasterLock): hold off starting
				// a heavy 1080p Replay for up to 1.5 ms after a readback so subsequent readbacks hit an empty GPU
				// queue (~0.2 ms instead of 4-5 ms), while guaranteeing >=250 FPS on screen (<4 ms since Present).
				if (m_lastReadbackDoneQpc > 0 && m_lastPresentQpc > 0) {
					LARGE_INTEGER nowQ{};
					QueryPerformanceCounter(&nowQ);
					const int64_t sinceRb   = nowQ.QuadPart - m_lastReadbackDoneQpc;
					const int64_t sincePres = nowQ.QuadPart - m_lastPresentQpc;
					if (sinceRb < (m_qpcFreq * 3LL) / 2000LL && sincePres < (m_qpcFreq * 4LL) / 1000LL) {
						if (IsVirtualGpu()) SwitchToThread();
						else                YieldProcessor();
						continue;
					}
					m_lastReadbackDoneQpc = 0;
				}
				ExecuteDecoupledReplay();
				continue;
			}
			if (m_hasStaticUploads.load(std::memory_order_acquire)) {
				DrainStaticTexUploads(0);
				continue;
			}
			if (m_hasPendingWork.load(std::memory_order_acquire) || m_stop.load(std::memory_order_acquire))
				continue;
			m_heartbeatMs.store(GetTickCount64(), std::memory_order_release);
			WaitForSingleObject(m_evWake, 33);
			continue;
		}
		if (m_hasStaticUploads.load(std::memory_order_acquire)) {
			DrainStaticTexUploads(0);
			continue;
		}
		if (m_hasPendingWork.load(std::memory_order_acquire) || m_stop.load(std::memory_order_acquire))
			continue;
		m_heartbeatMs.store(GetTickCount64(), std::memory_order_release);
		WaitForSingleObject(m_evWake, 16);
	}
}

} // namespace mc::gfx
