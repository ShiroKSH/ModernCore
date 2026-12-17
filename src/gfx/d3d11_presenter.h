// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include "d3d11_cmd_stream.h"

#include <atomic>
#include <d3d11.h>
#include <deque>
#include <dxgi1_5.h>
#include <stdint.h>
#include <windows.h>

namespace mc::gfx {

HRESULT CreateHighPerfD3D11Device(IDXGIFactory1 *factory, UINT flags, ID3D11Device **outDev,
                                  ID3D11DeviceContext **outCtx, D3D_FEATURE_LEVEL *outFl);

// Dedicated [RenderThread] owning ID3D11DeviceContext, IDXGISwapChain1, and D3D11Executor.
class D3D11Presenter {
public:
	static constexpr int kNumSlots = 4; // Quad-buffered: 1 pinned replay, 1 queued Sim, 1 Sim write, 1 offscreen flush
	static constexpr UINT kSwapBufferCount = 8u; // Aligned with dynamic MaxFrameLatency(8): eliminates WAS_STILL_DRAWING
	static constexpr int kGpuQuerySlots = 3;
	static constexpr int kGpuPaceSlots  = 4; // Adaptive 1-4 in-flight GPU pace fence slots (< kSwapBufferCount=8)
	static constexpr int kFpsRingSize   = 512;
	using SyncTaskFn      = void (*)(void *user, ID3D11Device *dev, ID3D11DeviceContext *ctx);
	using LiveViewFn      = bool (*)(D3DMATRIX &outView, float &outSubTickAlpha, float &outProjScale, float &outRadarDYaw, int64_t nowQpc, uint64_t frameId);
	using OverlayRenderFn = void (*)(ID3D11Device *dev, ID3D11DeviceContext *ctx,
	                                 ID3D11RenderTargetView *bbRtv, UINT w, UINT h);
	using OverlayShutFn   = void (*)();

	bool Init(HWND hwnd, UINT width, UINT height);
	void Shutdown();

	void          SetLiveViewProvider(LiveViewFn fn) { m_liveViewFn = fn; }
	void          SetOverlayCallbacks(OverlayRenderFn renderFn, OverlayShutFn shutFn) {
		m_overlayFn = renderFn;
		m_overlayShutFn = shutFn;
	}
	float         MeasuredRenderFps() const { return m_measuredRenderFps.load(std::memory_order_relaxed); }
	float         TakeMaxFrameDtMs() {
		return static_cast<float>(m_maxDtTenthMs.exchange(0u, std::memory_order_relaxed)) * 0.1f;
	}
	uint32_t      TakeReplayCount() { return m_replayCount.exchange(0, std::memory_order_relaxed); }
	uint32_t      TakePresentCount() { return m_presentCount.exchange(0, std::memory_order_relaxed); }
	bool          LastFocused() const { return m_lastFocused.load(std::memory_order_relaxed); }
	void          GetRenderTimingMs(float &outSimMs, float &outRepMs, float &outPresMs) const {
		outSimMs  = m_emaSimExecMs.load(std::memory_order_relaxed);
		outRepMs  = m_emaRepExecMs.load(std::memory_order_relaxed);
		outPresMs = m_emaPresentMs.load(std::memory_order_relaxed);
	}
	ID3D11Device *Device() const { return m_dev; }
	UINT          SwapWidth() const { return m_swapW; }
	UINT          SwapHeight() const { return m_swapH; }
	bool          IsDeviceRemoved() const { return m_deviceRemoved.load(std::memory_order_acquire); }

	FrameCmdBuffer &AcquireWriteSlot(int &outSlot);
	void            SubmitSlot(int slot, ID3D11ShaderResourceView *colorSrv, ID3D11RenderTargetView *mainRtv,
	                           bool isMinimized, DeferredReleaseQueue *releaseQueue, uint64_t frameId,
	                           bool allowReplay = true, bool preserveReplay = false);
	void            RunSyncOnRenderThread(SyncTaskFn fn, void *user, bool preserveReplay = false);
	void            BeginSubmitSlotWithSync(int slot, ID3D11RenderTargetView *mainRtv,
	                                        DeferredReleaseQueue *releaseQueue, uint64_t frameId,
	                                        bool preserveReplay, SyncTaskFn fn, void *user);
	void            WaitSyncDone();
	void            ResizeSwapChain(UINT width, UINT height, bool force = false);
	void            SetGameResolution(UINT width, UINT height) { m_gameW.store(width, std::memory_order_relaxed); m_gameH.store(height, std::memory_order_relaxed); }
	void            SyncExclusiveFullscreenMain(bool forceCheck, bool forceExit = false);
	void            SetUserWindowed(bool windowed) { m_userWindowed.store(windowed, std::memory_order_release); }
	bool            IsUserWindowed() const { return m_userWindowed.load(std::memory_order_acquire); }
	bool            IsExclusiveFullscreen() const { return m_isExclusiveFs.load(std::memory_order_acquire); }
	bool            IsInMainSwapOp() const { return m_inMainSwapOp.load(std::memory_order_acquire); }
	void            Drain();
	void            NotifyDeactivated() { m_noTearFrames.store(4, std::memory_order_release); m_focusInvalidated.store(true, std::memory_order_release); m_lastFocused.store(false, std::memory_order_release); m_trimRequested.store(true, std::memory_order_release); if (m_evWake) SetEvent(m_evWake); }
	void            NotifyRestored()    { m_noTearFrames.store(4, std::memory_order_release); m_focusInvalidated.store(true, std::memory_order_release); }
	bool            ReadbackTexToCpu(ID3D11Texture2D *tex, uint32_t subres, uint32_t w, uint32_t h,
	                                 uint8_t *dst, uint32_t dstPitch, bool preserveReplay = false, bool resolveMain = false);
	bool            ReadbackFrontBufferToCpu(ID3D11Texture2D *mainColorTex, uint32_t subres, uint32_t w, uint32_t h,
	                                         uint8_t *dst, uint32_t dstPitch);
	ID3D11Texture2D *ResolveMainReadbackTex(ID3D11Texture2D *fallbackTex, uint32_t w, uint32_t h) const;
	bool            EnqueueStaticTexUpload(D11Surface9 *owner, ID3D11Texture2D *tex, uint32_t subres,
	                                       uint32_t x, uint32_t y, uint32_t w, uint32_t h,
	                                       const void *data, uint32_t rowPitch, uint32_t bytes, bool isBC);
	bool            EnqueueStaticTexUploadConverted(D11Surface9 *owner, ID3D11Texture2D *tex, uint32_t subres,
	                                                D3DFORMAT srcFmt, uint32_t x, uint32_t y, uint32_t w, uint32_t h,
	                                                const uint8_t *src, int srcPitch);
	bool            ExecuteReadbackNow(ID3D11Device *dev, ID3D11DeviceContext *dctx,
	                                   ID3D11Texture2D *tex, uint32_t subres, uint32_t w, uint32_t h,
	                                   uint8_t *dst, uint32_t dstPitch);
	bool            CheckHeartbeatStalled() const;
	void            ExecuteOffscreenCmdSync(FrameCmdBuffer &buf, ID3D11RenderTargetView *mainRtv,
	                                        SyncTaskFn afterFn = nullptr, void *afterUser = nullptr);
	void            SetCursorImage(ID3D11ShaderResourceView *srv, UINT w, UINT h, int hotX, int hotY);
	void            SetCursorPos(int x, int y);
	void            SetCursorVisible(bool vis);
	void            SetGammaRamp(const D3DGAMMARAMP &ramp);
	void            GetGpuBreakdownMs(float outMs[5]) const { m_exec.GetGpuBreakdownMs(outMs); }
	void            GetReplayDiagStats(ReplayDiagStats &out);
	bool            IsVirtualGpu() const { return m_exec.IsVirtualGpu(); }
	bool            IsHybridGpu() const { return m_exec.IsHybridGpu(); }
	bool            IsAppleMetal() const { return m_exec.IsAppleMetal(); }
	bool            IsUnsupportedHardware() const { return m_unsupportedHw; }
	UINT            SwapBufferCount() const {
		if (m_legacySwapChain) return 2u;
		if (IsAppleMetal()) return 3u;
		if (IsVirtualGpu()) return 6u;
		if (m_dev && m_dev->GetFeatureLevel() < D3D_FEATURE_LEVEL_11_1) return 3u;
		const uint32_t vid = m_exec.AdapterVendorId(), vram = m_exec.AdapterVramMb();
		if (vid == 0x8086u || (vram > 0u && vram < 1024u)) return 3u;
		if (vid == 0x1002u || IsHybridGpu() || (vram > 0u && vram <= 2048u)) return 4u;
		return kSwapBufferCount;
	}
	bool            IsRetainedReady() const { return m_exec.IsRetainedReady(); }

private:
	struct WorkItem {
		int                       slot           = -1;
		ID3D11ShaderResourceView *colorSrv       = nullptr;
		ID3D11RenderTargetView   *mainRtv        = nullptr;
		DeferredReleaseQueue     *releaseQueue   = nullptr;
		uint64_t                  frameId        = 0;
		bool                      isMinimized    = false;
		bool                      allowReplay    = true;
		bool                      preserveReplay = false;
	};

	static DWORD WINAPI ThreadEntry(LPVOID param);
	void ThreadLoop();
	bool CreateSwapChainAndBackbuffer(UINT w, UINT h);
	void ReleaseBackbuffer();
	void AcquireBackbuffer();
	bool PauseForMainThreadSwapOp();
	void ResumeFromMainThreadSwapOp();
	static void PauseRenderTask(void *user, ID3D11Device *dev, ID3D11DeviceContext *ctx);
	void PresentBackbuffer(ID3D11ShaderResourceView *colorSrv, bool fromReplay = false, bool endRepTs = false);
	void SyncGammaLutOnRenderThread();
	HRESULT PresentSwapChain(UINT flags, bool fromReplay, bool recordPace, float &outPresMs, int64_t &outEndQpc);
	bool ShouldBypassGpuPaceQuery(uint32_t cap, float fps) const;
	uint32_t ComputeGpuPaceDepth(uint32_t cap, float fps) const;
	bool WaitForGpuPaceSlot(uint32_t maxInFlight, bool yieldOnWork = true);
	void DrainStaticTexUploads(int64_t budgetQpc, bool interleaveReplay = false);
	void DiscardStaticTexUploads();
	void ReleaseReplaySlot();
	void ExecutePresent(const WorkItem &wi);
	bool RefreshStaleSimPresent(const WorkItem &wi, bool simCanDirectBb, bool endGpuQ);
	bool ExecuteDecoupledReplay(bool sleepIfIdle = true);
	bool WaitForPresentSlot(uint32_t cap, bool yieldOnWake);
	void UpdateRenderFps(float frameExecMs, float presMs, int64_t nowQpc, bool fromReplay);
	void PollGpuTimer();
	void PollReplayGpuTimer();
	void WaitWithMsgPump(HANDLE ev);

	HWND                    m_hwnd = nullptr;
	DWORD                   m_hwndThreadId = 0;
	ID3D11Device           *m_dev  = nullptr;
	ID3D11DeviceContext    *m_ctx  = nullptr; // [RenderThread]
	IDXGIFactory1          *m_factory = nullptr;
	IDXGISwapChain         *m_swapChain = nullptr;
	ID3D11Texture2D        *m_bbTex = nullptr;
	ID3D11RenderTargetView *m_bbRtv = nullptr;
	D3D11Executor           m_exec;           // [RenderThread]

	UINT                    m_swapW = 0;
	UINT                    m_swapH = 0;
	bool                    m_tearingSupported    = false;
	bool                    m_swapChainHasTearing = false;
	bool                    m_legacySwapChain     = false;
	bool                    m_unsupportedHw       = false;
	bool                    m_hasWaitableLatency  = false;
	bool                    m_lastPresentDirectBb = false;
	float                   m_presPaceDelayMs     = 0.0f;
	ID3D11Texture2D        *m_rbStaging           = nullptr;
	UINT                    m_rbW                 = 0;
	UINT                    m_rbH                 = 0;
	DXGI_FORMAT             m_rbFmt               = DXGI_FORMAT_UNKNOWN;
	ID3D11Texture2D        *m_msaaResolveTex      = nullptr;
	ID3D11ShaderResourceView *m_msaaResolveSrv    = nullptr;
	UINT                    m_msaaResolveW        = 0;
	UINT                    m_msaaResolveH        = 0;
	std::atomic<int>        m_noTearFrames{3};      // [Atomic: Main->Render]
	std::atomic<bool>       m_focusInvalidated{false}; // [Atomic: Main->Render] immediate Alt+Tab invalidation
	std::atomic<bool>       m_deviceRemoved{false}; // [Atomic: Render->Main]
	std::atomic<uint64_t>   m_heartbeatMs{0};       // [Atomic: Render->Main]
	std::atomic<bool>       m_inPresent{false};     // [Atomic: Render->Main]

	FrameCmdBuffer          m_cmdBufs[kNumSlots];
	int                     m_nextSlot = 0;
	uint32_t                m_seq      = 1;

	HANDLE                  m_thread = nullptr;
	HANDLE                  m_evWake = nullptr;
	HANDLE                  m_paceTimer = nullptr;
	HANDLE                  m_evSlotFree[kNumSlots] = {};
	std::atomic<bool>       m_slotFree[kNumSlots];
	HANDLE                  m_evSyncDone   = nullptr;
	HANDLE                  m_evMainPaused = nullptr;
	HANDLE                  m_evMainResume = nullptr;
	std::atomic<bool>       m_inMainSwapOp{false};
	std::atomic<bool>       m_hasPendingWork{false}; // [Atomic: Sim->Render] lock-free wake check for GPU pace spin
	std::atomic<bool>       m_stop{false};

	SRWLOCK                 m_queueLock = SRWLOCK_INIT;
	WorkItem                m_pendingWork[kNumSlots]{};
	int                     m_qHead = 0;
	int                     m_qTail = 0;
	int                     m_qCount = 0;

	SyncTaskFn              m_syncFn             = nullptr;
	void                   *m_syncUser           = nullptr;
	bool                    m_syncPreserveReplay = false;
	bool                    m_inSyncWait         = false;

	// Dedicated out-of-band queue for first-time static texture streaming uploads (never bloats FrameCmdBuffer
	// arena or kills m_replaySlot during 64 MB mid-frame streaming bursts; drained in <=1.5 ms slices between Replays).
	struct StaticTexUpload {
		D11Surface9             *owner     = nullptr;
		ID3D11Texture2D         *tex       = nullptr;
		uint8_t                 *data      = nullptr;
		RawByteBuf::SharedBlock *sharedBlk = nullptr;
		uint32_t                 subres    = 0;
		uint32_t         x        = 0;
		uint32_t         y        = 0;
		uint32_t         w        = 0;
		uint32_t         h        = 0;
		uint32_t         rowPitch = 0;
		uint32_t         bytes    = 0;
		bool             isBC     = false;
		bool             ownsData = true;
	};
	SRWLOCK                     m_staticUpLock = SRWLOCK_INIT;
	std::deque<StaticTexUpload> m_staticUpQ;
	std::atomic<bool>           m_hasStaticUploads{false};
	std::atomic<size_t>         m_staticUpBytes{0};

	// D3D9 hardware cursor overlay (SA-MP renders its own cursor via SetCursorProperties/SetCursorPosition/ShowCursor).
	SRWLOCK                   m_cursorLock = SRWLOCK_INIT;
	ID3D11ShaderResourceView *m_cursorSrv  = nullptr;
	UINT                      m_cursorW    = 0;
	UINT                      m_cursorH    = 0;
	int                       m_cursorHotX = 0;
	int                       m_cursorHotY = 0;
	std::atomic<int>          m_cursorX{ 0 };
	std::atomic<int>          m_cursorY{ 0 };
	std::atomic<bool>         m_cursorVis{ false };

	SRWLOCK                   m_gammaLock = SRWLOCK_INIT;
	D3DGAMMARAMP              m_gammaRamp{};
	bool                      m_gammaHasRamp = false;
	std::atomic<bool>         m_gammaActive{ false };
	std::atomic<uint32_t>     m_gammaGen{ 0u };
	std::atomic<UINT>         m_gameW{ 0u }, m_gameH{ 0u };
	uint32_t                  m_uploadedGammaGen = 0u;

	// Decoupled 1000+ Hz RenderThread replay state (owned strictly by [RenderThread])
	LiveViewFn                m_liveViewFn     = nullptr;
	OverlayRenderFn           m_overlayFn      = nullptr;
	OverlayShutFn             m_overlayShutFn  = nullptr;
	int                       m_replaySlot     = -1;
	std::atomic<int>          m_replaySlotAtomic{ -1 };
	uint64_t                  m_replayFrameId  = 0;
	ID3D11ShaderResourceView *m_replayColorSrv  = nullptr;
	ID3D11Texture2D          *m_replayColorTex  = nullptr;
	ID3D11RenderTargetView   *m_replayMainRtv   = nullptr;
	bool                      m_replayMatchSwap  = false;
	bool                      m_lastCanPinReplay = false;
	int64_t                   m_qpcFreq        = 10000000LL;
	double                    m_qpcToMs        = 1000.0 / 10000000.0;
	int64_t                   m_fpsWindowQpc        = 0;
	int64_t                   m_lastPresentQpc      = 0;
	int64_t                   m_lastReadbackDoneQpc = 0;
	int64_t                   m_nextPresentQpc    = 0;
	int64_t                   m_lastEvalQpc       = 0;
	int64_t                   m_lastFocusCheckQpc = 0;
	uint32_t                  m_lastCapFps        = 0;
	uint32_t                  m_downsampleCounter = 0;
	uint32_t                  m_fpsFrames      = 0;
	uint32_t                  m_hbCounter         = 0;
	uint32_t                  m_localPresentBatch = 0;
	uint32_t                  m_localReplayBatch  = 0;
	float                     m_localEmaRepMs     = 0.0f;
	float                     m_localEmaRep1Ms    = 0.0f;
	float                     m_localEmaRepTotMs  = 0.0f;
	uint32_t                  m_replayExecForSim  = 0u;
	uint32_t                  m_noReplaySimStreak = 0u;
	uint32_t                  m_gpuRecoverStreak  = 0u;
	bool                      m_gpuBoundNoReplay  = false;
	bool UpdateGpuBoundNoReplay(uint32_t effCfgSimHz, uint32_t cap, float curFps) {
		if (effCfgSimHz == 0u || (cap > 0u && cap <= effCfgSimHz)) {
			m_noReplaySimStreak = 0u; m_gpuRecoverStreak = 0u; m_gpuBoundNoReplay = false;
			return false;
		}
		if (!m_gpuBoundNoReplay) {
			if (m_replayExecForSim == 0u && curFps > 1.0f && curFps < static_cast<float>(effCfgSimHz) * 0.94f) {
				if (++m_noReplaySimStreak >= 12u) { m_gpuBoundNoReplay = true; m_gpuRecoverStreak = 0u; m_repGpuMs.store(0.0f, std::memory_order_relaxed); }
			} else { m_noReplaySimStreak = 0u; }
		} else {
			const float simBudgetMs = 1000.0f / static_cast<float>(effCfgSimHz);
			const float rtFrameMs   = m_emaSimExecMs.load(std::memory_order_relaxed) + m_localEmaPresMs;
			const bool  rtHeadroom  = (rtFrameMs > 0.0f && rtFrameMs < simBudgetMs * 0.78f);
			const bool  gpuFast     = rtHeadroom && (m_lastGpuMs > 0.0f && m_lastGpuMs < simBudgetMs * 0.78f);
			const bool  fpsUp       = (curFps >= static_cast<float>(effCfgSimHz) * 0.98f) && (rtFrameMs <= 0.0f || rtFrameMs < simBudgetMs * 0.88f);
			if (gpuFast || fpsUp) {
				if (++m_gpuRecoverStreak >= 12u) { m_gpuBoundNoReplay = false; m_noReplaySimStreak = 0u; m_gpuRecoverStreak = 0u; }
			} else { m_gpuRecoverStreak = 0u; }
		}
		return m_gpuBoundNoReplay;
	}
	float                     m_localEmaPresMs    = 0.0f;
	float                     m_localEmaSimLeadMs = 1.0f;
	uint32_t                  m_emaFlushCounter   = 0;
	std::atomic<float>        m_measuredRenderFps{0.0f};
	std::atomic<uint32_t>     m_replayCount{0};
	std::atomic<uint32_t>     m_presentCount{0};
	std::atomic<bool>         m_lastFocused{false};
	std::atomic<float>        m_emaSimExecMs{0.0f};
	std::atomic<float>        m_emaRepExecMs{0.0f};
	std::atomic<float>        m_emaPresentMs{0.0f};
	std::atomic<uint32_t>     m_maxDtTenthMs{0u};
	uint64_t                  m_lastRtSpikeLogMs = 0;
	uint64_t                  m_lastFocusCheckMs = 0;
	bool                      m_cachedFocused    = false;
	UINT                      m_swapChainFlags   = 0u;
	std::atomic<bool>         m_isExclusiveFs{false};
	std::atomic<bool>         m_userWindowed{false};
	std::atomic<bool>         m_fseSyncDue{false};
	std::atomic<bool>         m_needSwapRecreate{false};
	std::atomic<bool>         m_trimRequested{false};
	uint32_t                  m_swapRecreateFailCnt = 0u;
	uint64_t                  m_swapRecreateLastFailMs = 0ull;
	bool            RecreateSwapChainMain();
	uint64_t                  m_fseRetryAfterMs  = 0ull;
	uint64_t                  m_fseLastCheckMs   = 0ull;
	uint64_t                  m_rtFsePollMs      = 0ull;
	uint64_t                  m_lastCursorCheckMs = 0;
	void            UpdateDynamicMaxFrameLatency(uint32_t cap, float fps);
	void            RefreshDisplayHz();
	uint32_t        m_displayRefreshHz = 60u;
	ID3D11DeviceContext1     *m_ctx1             = nullptr;
	IDXGIDevice1             *m_dxgiDev          = nullptr;
	UINT                      m_curMaxLatency    = 0u;
	bool                      m_cachedOsCursor   = false;

	// Async non-blocking D3D11 GPU timestamp query ring + 4-in-flight GPU pace fence + 1%/0.1% low ring ([RenderThread])
	ID3D11Query              *m_tsDisjoint[kGpuQuerySlots] = {};
	ID3D11Query              *m_tsStart[kGpuQuerySlots]    = {};
	ID3D11Query              *m_tsEnd[kGpuQuerySlots]      = {};
	bool                      m_tsIssued[kGpuQuerySlots]   = {};
	uint32_t                  m_tsWriteIdx                 = 0;
	ID3D11Query              *m_repTsDisjoint[2]           = {};
	ID3D11Query              *m_repTsStart[2]              = {};
	ID3D11Query              *m_repTsEnd[2]                = {};
	bool                      m_repTsIssued[2]             = {};
	uint32_t                  m_repTsWriteIdx              = 0;
	uint32_t                  m_repDiagTick                = 0;
	int64_t                   m_localWaitQpcSum            = 0;
	uint32_t                  m_localWsdBatch              = 0;
	std::atomic<uint32_t>     m_wsdCount{ 0u };
	std::atomic<float>        m_repGpuMs{ 0.0f };
	std::atomic<float>        m_avgWaitMs{ 0.0f };
	mutable uint32_t          m_paceDepthState             = 0u;
	mutable uint32_t          m_paceHoldFrames             = 0u;
	mutable uint32_t          m_wsdCooldownFrames          = 0u;
	ID3D11Query              *m_gpuPaceEv[kGpuPaceSlots]   = {};
	uint64_t                  m_gpuPaceIssuedSeq           = 0;
	uint64_t                  m_gpuPaceCompletedSeq        = 0;
	float                     m_lastGpuMs                  = 0.0f;
	float                     m_lastRenderMs               = 0.0f;
	float                     m_lastRepExecMs              = 0.0f;
	uint64_t                  m_lastFrameId                = 0;
	uint32_t                  m_lastCmdBytes               = 0;
	uint32_t                  m_prevHitchRb                = 0;
	uint32_t                  m_prevHitchFull              = 0;
	uint32_t                  m_prevHitchNoow              = 0;
	uint32_t                  m_prevHitchFnt               = 0;
	float                     m_frameDtMs[kFpsRingSize]    = {};
	uint32_t                  m_frameDtHead                = 0;
	uint32_t                  m_frameDtCount               = 0;
	float                     m_fps1PctLow                 = 0.0f;
	float                     m_fps01PctLow                = 0.0f;
};

} // namespace mc::gfx
