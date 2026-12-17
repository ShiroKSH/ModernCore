// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "core/config.h"
#include "core/debug_diag.h"
#include "core/debug_session.h"
#include "core/gta_addrs.h"
#include "core/issue_reporter.h"
#include "core/job_system.h"
#include "core/log.h"
#include "core/patch.h"
#include "core/samp_detect.h"
#include "core/sentinel.h"
#include "core/telemetry.h"
#include "gfx/d3d11_device9.h"
#include "gfx/d3d9_bridge.h"
#include "input/camera_1000hz.h"
#include "input/raw_input_thread.h"
#include "retained/leaf_capture.h"
#include "retained/local_live_pose.h"
#include "retained/motion_tracker.h"
#include "retained/ped_attach_lock.h"
#include "retained/ped_skin_batch.h"
#include "retained/world2d_anchors.h"
#include "retained/world_text_bridge.h"
#include "sim/arizona_api_cache.h"
#include "sim/arizona_sjlj_fast.h"
#include "sim/cpu_opt_gta.h"
#include "sim/decoupled_loop.h"
#include "sim/math_sse2.h"
#include "sim/ref_pool_fix.h"
#include "sim/renderer_opt.h"
#include "sim/rw_math_opt.h"
#include "sim/subtick_engine.h"
#include "sim/world_priority_budget.h"
#include "ui/overlay_controller.h"
#include "ui/overlay_renderer.h"

#include <stdio.h>
#include <windows.h>

namespace {

HANDLE                      g_instMutex          = nullptr;
bool                        g_isDuplicateInst    = false;
mc::gfx::ProxyD3D11Device9 *g_activeDev  = nullptr;
DWORD                       g_lastStatMs = 0;
DWORD                       g_lastTelMs  = 0;

bool ProvideLiveView1000Hz(D3DMATRIX &outView, float &outSubTickAlpha, float &outProjScale, float &outRadarDYaw, int64_t nowQpc, uint64_t frameId)
{
	return mc::input::Camera1000Hz::Instance().BuildLiveView(outView, outSubTickAlpha, outProjScale, outRadarDYaw, nowQpc, frameId);
}

bool IsMenuActiveBridge()
{
	uint8_t m = 0;
	mc::SafeReadBytes(reinterpret_cast<const void *>(mc::gta::kFrontEndMenuActive), &m, 1);
	// Only suppress decoupled Replay in GTA's real 2D ESC pause menu; chat/dialogs/TAB/CEF/mimgui keep
	// full RenderFPS while Camera1000Hz freezes mouse-look and World2D skips UI anchors.
	return m != 0;
}

void PublishSimViewToCamera(const D3DMATRIX &simView, const D3DMATRIX &simProj, uint64_t frameId, bool has3DView)
{
	auto &loop = mc::sim::DecoupledLoop::Instance();
	auto &cam  = mc::input::Camera1000Hz::Instance();
	if (has3DView) {
		cam.SetFrameHasMovingEntities(mc::retained::MotionTracker::Instance().HasMovingEntities());
		cam.PublishSimView(simView, simProj, frameId, loop.SimPeriodQpc());
		if (g_activeDev) {
			const int64_t simPubQpc = cam.LastSimPublishQpc();
			const int64_t subPerQpc = cam.LastSubPeriodQpc();
			if (mc::sim::ConsumeSubtickExit()) {
				// Atomic Subtick -> origIdle exit handoff (e.g. opening SA-MP chat at 250 km/h):
				// seed MotionTracker with the exact displayed 100+Hz pose BEFORE PatchHandoffUPrev & SubmitSlot!
				mc::retained::HandoffLocalLivePoseOnExit(simPubQpc);
				mc::retained::PedSkinBatcher::Instance().ClearLocalPedExitCarry(g_activeDev);
				mc::sim::FinishSubtickExit();
			} else {
				mc::retained::SyncLocalLivePoseFrameSeq(g_activeDev->CurrentFrameSeq(), simPubQpc, subPerQpc, cam.LastSimSnapped());
			}
			const float simDtMs = mc::TelemetryGetSimMs();
			const float rawUPrev = cam.LastHandoffUPrev();
			const bool isSimSpike = (simDtMs > 40.0f);
			// World entities never extrapolate past alpha=1.0 (u=0.0): clamp uPrev to [0, 0.98] and clear carry (-1.0f)
			// on SIM_SPIKEs (>40ms) so multi-frame stall jumps never whip peds/cars back-and-forth (#49077).
			const float uPrevClamped = (isSimSpike || rawUPrev <= 0.0f) ? 0.0f : ((rawUPrev > 0.98f) ? 0.98f : rawUPrev);
			const float uPrevEnt     = isSimSpike ? -1.0f : uPrevClamped;
			mc::retained::MotionTracker::Instance().PatchHandoffUPrev(g_activeDev, uPrevEnt);
			mc::retained::PedSkinBatcher::Instance().PatchHandoffUPrev(g_activeDev, uPrevEnt);
			mc::retained::PedAttachLock::Instance().PatchHandoffUPrev(uPrevEnt);
			mc::retained::PatchWorldTextHandoffUPrev(g_activeDev, uPrevClamped);
			if (mc::IsSubTickInterpActive() && !mc::SampIsUiActive() &&
			    !mc::input::RawInputThread::Instance().IsAnyCursorVisible()) {
				mc::retained::World2DAnchorCollector::Instance().FinalizeAndSubmit(
					g_activeDev, simView, simProj,
					g_activeDev->BackBufferWidth(), g_activeDev->BackBufferHeight(), uPrevClamped);
			} else {
				mc::retained::World2DAnchorCollector::Instance().ResetFrame();
			}
		}
	} else {
		mc::retained::World2DAnchorCollector::Instance().ResetFrame();
	}
	loop.InstallSampFpsLimitHook();
	if (g_activeDev) mc::retained::TryActivateWorldTextL5(g_activeDev);
	mc::sim::TickArizonaSjljFast();
	if ((frameId & 0x3Fu) == 1u) mc::sim::InstallDsoundAplCache();
	mc::SampTickServerFps(g_activeDev ? g_activeDev->MeasuredRenderFps() : 0.0f);
	mc::ui::TickOverlayController();

	static LARGE_INTEGER s_qpcFreq{}, s_lastSimQpc{};
	static float s_maxSimGapMs = 0.0f;
	static uint32_t s_prevSimRb = 0, s_prevSimFnt = 0;
	static DWORD s_lastSimSpikeLogMs = 0;
	if (s_qpcFreq.QuadPart == 0) QueryPerformanceFrequency(&s_qpcFreq);
	LARGE_INTEGER curSimQpc{};
	QueryPerformanceCounter(&curSimQpc);
	const DWORD now = GetTickCount();
	if (s_lastSimQpc.QuadPart > 0 && s_qpcFreq.QuadPart > 0 && g_activeDev && g_activeDev->LastFocused()) {
		const float simGapMs = static_cast<float>(static_cast<double>(curSimQpc.QuadPart - s_lastSimQpc.QuadPart) * 1000.0 /
		                                          static_cast<double>(s_qpcFreq.QuadPart));
		if (simGapMs < 500.0f) {
			if (simGapMs > s_maxSimGapMs) s_maxSimGapMs = simGapMs;
			auto &dg = mc::Diag();
			const uint32_t curRb  = dg.readbackCnt.load(std::memory_order_relaxed);
			const uint32_t curFnt = dg.fontReal.load(std::memory_order_relaxed);
			const float simSpikeThresh = (mc::g_cfg.simHz > 0u)
				? ((1500.0f / static_cast<float>(mc::g_cfg.simHz)) > 18.0f ? (1500.0f / static_cast<float>(mc::g_cfg.simHz)) : 18.0f)
				: 18.0f;
			if (mc::IsDebugSessionActive()) {
				const double inv = 1000.0 / static_cast<double>(s_qpcFreq.QuadPart);
				const float fCr = static_cast<float>(dg.simTexCrQpc * inv);
				const float fUp = static_cast<float>(dg.simTexUpQpc * inv);
				const float fPr = static_cast<float>(dg.simPresQpc * inv);
				mc::DebugSessionRecordSimTick(static_cast<float>(simGapMs), fCr, fUp, fPr,
				                              dg.simTexCrCnt, curRb - s_prevSimRb, curFnt - s_prevSimFnt);
				int64_t qPrevEnd = 0, qBeg = 0, qEnd = 0; float wSlotMs = 0.0f;
				g_activeDev->GetDebugSimPhaseQpc(qPrevEnd, qBeg, qEnd, wSlotMs);
				const float paceMs = loop.LastPaceMs();
				mc::DebugSimCpuSample cs{};
				cs.frameId    = frameId;
				cs.paceMs     = paceMs;
				cs.workMs     = (simGapMs > paceMs) ? (simGapMs - paceMs) : 0.0f;
				cs.waitSlotMs = wSlotMs;
				cs.presentMs  = (fPr > wSlotMs) ? (fPr - wSlotMs) : fPr;
				cs.texCrMs    = fCr;
				cs.texUpMs    = fUp;
				if (qPrevEnd > 0 && qBeg > qPrevEnd) {
					const float rawPre = static_cast<float>(static_cast<double>(qBeg - qPrevEnd) * inv);
					cs.gameMs = (rawPre > paceMs) ? (rawPre - paceMs) : 0.0f;
				}
				if (qBeg > 0 && qEnd >= qBeg)
					cs.sceneMs = static_cast<float>(static_cast<double>(qEnd - qBeg) * inv);
				if (qEnd > 0 && curSimQpc.QuadPart >= qEnd)
					cs.endToPreMs = static_cast<float>(static_cast<double>(curSimQpc.QuadPart - qEnd) * inv);
				const auto ds = g_activeDev->LastFrameDrawStats();
				cs.rigid = ds.rigid;
				cs.pass  = ds.passthrough;
				mc::DebugSessionRecordSimCpu(cs);
			}
			if (simGapMs >= simSpikeThresh && (now - s_lastSimSpikeLogMs) >= 250u) {
				s_lastSimSpikeLogMs = now;
				const double inv = 1000.0 / static_cast<double>(s_qpcFreq.QuadPart);
				const double mCr = static_cast<double>(dg.simTexCrQpc) * inv;
				const double mUp = static_cast<double>(dg.simTexUpQpc) * inv;
				const double mPr = static_cast<double>(dg.simPresQpc)  * inv;
				mc::LogInfo("SIM_SPIKE: simDt=%.1fms [texCr=%.1fms(%u) texUp=%.1fms pres=%.1fms gta=%.1fms] dRB=%u dFnt=%u",
				            simGapMs, mCr, dg.simTexCrCnt, mUp, mPr, simGapMs - (mCr + mUp + mPr),
				            curRb - s_prevSimRb, curFnt - s_prevSimFnt);
			}
			s_prevSimRb    = curRb;
			s_prevSimFnt   = curFnt;
			dg.simTexCrQpc = 0;
			dg.simTexUpQpc = 0;
			dg.simPresQpc  = 0;
			dg.simTexCrCnt = 0;
		}
	}
	s_lastSimQpc = curSimQpc;
	if (g_activeDev && (g_lastTelMs == 0 || (now - g_lastTelMs) >= 1000u)) {
		g_lastTelMs = now;
		const auto ds = g_activeDev->LastFrameDrawStats();
		uint32_t freeVaMB = 0;
		mc::SentinelCheckVaPressure(freeVaMB);
		mc::TelemetrySetDrawsAndVa(ds.rigid, ds.skinned, ds.im3d, ds.passthrough, ds.worldText,
		                           static_cast<uint32_t>(mc::SentinelLevel()), freeVaMB);
	}
	if (g_lastStatMs == 0) {
		g_lastStatMs = now;
		return;
	}
	const DWORD dtMs = now - g_lastStatMs;
	if (dtMs >= 5000u && g_activeDev) {
		g_lastStatMs = now;
		const double secs = static_cast<double>(dtMs) / 1000.0;
		const uint32_t replays  = g_activeDev->TakeReplayCount();
		const uint32_t presents = g_activeDev->TakePresentCount();
		const float    maxRtDt  = g_activeDev->TakeMaxFrameDtMs();
		const float    maxSimDt = s_maxSimGapMs;
		s_maxSimGapMs = 0.0f;
		const uint32_t rawPkts  = mc::input::RawInputThread::Instance().TakePacketCount();
		const auto ds = g_activeDev->LastFrameDrawStats();
		uint32_t freeVaMB = 0;
		mc::SentinelCheckVaPressure(freeVaMB);
		const auto &dg = mc::Diag();
		float simExMs = 0.0f, repExMs = 0.0f, presMs = 0.0f;
		g_activeDev->GetRenderTimingMs(simExMs, repExMs, presMs);
		float gpuBrk[5] = {};
		g_activeDev->GetGpuBreakdownMs(gpuBrk);
		mc::TelemetrySnapshot tel{};
		mc::TelemetryRead(tel);
		mc::gfx::ReplayDiagStats rd{};
		g_activeDev->GetReplayDiagStats(rd);
		mc::LogInfo("STAT L=L%u Sim=%.1fHz(max=%.1fms) Render=%.1fFPS(avg=%.1f,1%%=%.0f,0.1%%=%.0f,max=%.1fms,cap=%u) Replay/s=%.0f RTms=%.2f/%.2f/%.2f Gpu=%.2fms(R:%.2f S:%.2f C:%.2f F:%.2f O:%.2f) Focus=%d VA=%uMB | "
		            "Draws/f: Rigid=%u Skin=%u Im3D=%u Pass=%u WT=%u | Cam: ok=%d mode=%d rawPkt/s=%.0f | "
		            "Diag: il=%u shd=%u tex=%u haz=%u rb=%u oom=%u peak=%uKB dxgi=%u fnt=%u/%u/%u cam=%u/%u/%u | "
		            "Rep: gpu=%.2fms dc=%u(map=%u) dBb=%u cf=%u hud=%u(%u) cl=%u wsd=%u wait=%.2fms",
		            static_cast<unsigned>(mc::SentinelLevel()),
		            loop.MeasuredSimHz(),
		            maxSimDt,
		            g_activeDev->MeasuredRenderFps(),
		            static_cast<double>(presents) / secs,
		            tel.fps1PctLow,
		            tel.fps01PctLow,
		            maxRtDt,
		            mc::GetMaxFps(),
		            static_cast<double>(replays) / secs,
		            simExMs, repExMs, presMs, tel.gpuMs,
		            gpuBrk[0], gpuBrk[1], gpuBrk[2], gpuBrk[3], gpuBrk[4],
		            g_activeDev->LastFocused() ? 1 : 0,
		            freeVaMB,
		            ds.rigid, ds.skinned, ds.im3d, ds.passthrough, ds.worldText,
		            cam.LastSubTickAllowed() ? 1 : 0,
		            static_cast<int>(cam.LastMode()),
		            static_cast<double>(rawPkts) / secs,
		            dg.ilFail.load(std::memory_order_relaxed),
		            dg.shaderFail.load(std::memory_order_relaxed),
		            dg.texCreateFail.load(std::memory_order_relaxed),
		            dg.rtvSrvHazard.load(std::memory_order_relaxed),
		            dg.readbackCnt.load(std::memory_order_relaxed),
		            dg.arenaFail.load(std::memory_order_relaxed),
		            dg.arenaPeakKB.load(std::memory_order_relaxed),
		            dg.dxgiErr.load(std::memory_order_relaxed),
		            dg.fontFast.load(std::memory_order_relaxed),
		            dg.fontReal.load(std::memory_order_relaxed),
		            dg.fontGdiErr.load(std::memory_order_relaxed),
		            dg.camApplied.load(std::memory_order_relaxed),
		            dg.camSnaps.load(std::memory_order_relaxed),
		            dg.camMismatch.load(std::memory_order_relaxed),
		            static_cast<double>(rd.repGpuMs),
		            rd.repDrawCalls, rd.repMapCalls,
		            static_cast<unsigned>(rd.directToBb),
		            static_cast<unsigned>(rd.cfFolded),
		            static_cast<unsigned>(rd.hudCached),
		            rd.hudSavedDraws,
		            static_cast<unsigned>(rd.clActive),
		            rd.wsdCount,
		            static_cast<double>(rd.avgWaitMs));
	}
}

bool IsExternalD3DCursorVisibleBridge()
{
	return g_activeDev && g_activeDev->IsD3DCursorVisible();
}

bool IsD3DCursorVisibleBridge()
{
	return IsExternalD3DCursorVisibleBridge() || mc::UiIsMenuOpen();
}

void OnMainDeviceReady(mc::gfx::ProxyD3D11Device9 *dev)
{
	g_activeDev  = dev;
	g_lastStatMs = GetTickCount();
	g_lastTelMs  = 0;
	mc::IssueReportUploadPendingCrashAsync();
	if (mc::SentinelHadPrevBootFail())
		mc::IssueReportNotifyBootOrDegradeAsync("[AUTO-BOOT-FAIL]", "Previous session failed during boot (Sentinel demoted)");
	mc::JobSystem::Instance().InitLazy();
	mc::ui::InitOverlayController();
	mc::ui::SetOverlayCursorContext(dev->GameHwnd(), &IsExternalD3DCursorVisibleBridge);
	dev->SetOverlayCallbacks(&mc::ui::RenderOverlayOnRenderThread, &mc::ui::ShutdownOverlayOnRenderThread);
	mc::gfx::SetWndProcFilter(&mc::ui::HandleOverlayWndProc);
	mc::sim::InstallRefPoolFix();
	mc::sim::InstallStaticShadowCache();
	mc::sim::InstallOcclusionOff();
	mc::sim::InstallBuildingDnVertColOpt(dev->IsRetainedReady());
	mc::sim::InstallModelInfoHashOpt();
	mc::sim::InstallDsoundAplCache();
	mc::sim::InstallVehEnvMapCoeffCache();
	mc::sim::InstallBeatInfoAndFxOpt();
	mc::sim::InstallMathSse2();
	mc::sim::InstallRendererOpt(dev->IsRetainedReady() && !dev->IsVirtualGpu());
	mc::sim::InstallRwMathOpt();
	mc::sim::InstallArizonaSjljFast();
	mc::sim::InstallArizonaApiCaches();
	mc::sim::DecoupledLoop::Instance().InstallSampFpsLimitHook();
	mc::retained::InstallLeafCapture(dev);
	mc::retained::World2DAnchorCollector::Instance().Install();
	mc::retained::TryActivateWorldTextL5(dev);
	if (mc::g_cfg.decoupledTick && mc::SentinelLevel() >= mc::DegradeLevel::kL4UniversalUltra) {
		if (mc::g_cfg.rawInput1000Hz) {
			mc::input::RawInputThread::Instance().SetD3DCursorChecker(&IsD3DCursorVisibleBridge);
			mc::input::RawInputThread::Instance().Start(dev->GameHwnd());
			mc::input::Camera1000Hz::Instance().Install();
		}
		if (mc::sim::DecoupledLoop::Instance().Install())
			dev->SetDecoupledCallbacks(&ProvideLiveView1000Hz, &PublishSimViewToCamera, &IsMenuActiveBridge);
	} else {
		dev->SetDecoupledCallbacks(nullptr, &PublishSimViewToCamera, &IsMenuActiveBridge);
	}
	// Always install SubtickEngine on 1.0 US so /mc cbug works even with DecoupledTick=0, CameraInterp=0, or SimHz=0.
	mc::sim::InstallWorldPriorityBudget();
	mc::sim::InstallSubtickEngine();
}

} // namespace

BOOL WINAPI DllMain(HINSTANCE hInst, DWORD reason, LPVOID)
{
	if (reason == DLL_PROCESS_ATTACH) {
		DisableThreadLibraryCalls(hInst);
		// Single-instance process guard: if a duplicate ModernCore copy (e.g. "ModernCore (2).asi")
		// is sitting in the same game folder, stay completely inert so double-hooking never happens.
		char mtxName[64]{};
		_snprintf_s(mtxName, sizeof(mtxName), _TRUNCATE, "Local\\ModernCore_Inst_%lu",
		            static_cast<unsigned long>(GetCurrentProcessId()));
		g_instMutex = CreateMutexA(nullptr, FALSE, mtxName);
		if (g_instMutex && GetLastError() == ERROR_ALREADY_EXISTS) {
			CloseHandle(g_instMutex);
			g_instMutex       = nullptr;
			g_isDuplicateInst = true;
			return TRUE;
		}
		mc::InitPaths(hInst);
		mc::LoadConfig();
		mc::LogInit();
		mc::LogInfo("Config: En=%d Tear=%d Async=%d Bdl=%d Font=%d D3dxCopy=%d Ret=%d/%d/%d HiZ=%d Decoupled=%d Raw1000=%d SimHz=%u PedTick=%u MaxFps=%u",
		            mc::g_cfg.enabled ? 1 : 0, mc::g_cfg.allowTearing ? 1 : 0, mc::g_cfg.asyncPresent ? 1 : 0,
		            mc::g_cfg.borderless ? 1 : 0, mc::g_cfg.fontAtlas ? 1 : 0, mc::g_cfg.d3dxGpuCopy ? 1 : 0,
		            mc::g_cfg.retainedStatic ? 1 : 0, mc::g_cfg.retainedDynamic ? 1 : 0, mc::g_cfg.retainedIm3D ? 1 : 0,
		            mc::g_cfg.hiZCulling ? 1 : 0, mc::g_cfg.decoupledTick ? 1 : 0, mc::g_cfg.rawInput1000Hz ? 1 : 0,
		            mc::g_cfg.simHz, mc::g_cfg.pedTickHz, mc::g_cfg.maxFps);
		mc::InstallModloaderExceptionGuard();
		if (mc::g_cfg.enabled) mc::InstallRxPipelineInitGuard();
		mc::InstallPassiveCrashObserver();
		mc::RecordLifecycle(mc::LifecycleEvent::Boot);
		mc::SentinelBootBegin();

		if (mc::SentinelLevel() == mc::DegradeLevel::kL1PassiveSafe) {
			mc::IssueReportUploadPendingCrashAsync();
			if (mc::g_cfg.enabled)
				mc::IssueReportNotifyBootOrDegradeAsync("[AUTO-BOOT-L1]", "Entered L1 Passive Safe-Mode (local d3d9 or repeated boot fail)");
		} else {
			mc::InstallSupersededPluginGuard();
			mc::gfx::SetDeviceReadyCallback(&OnMainDeviceReady);
			mc::gfx::InstallD3D9Bridge();
		}
	} else if (reason == DLL_PROCESS_DETACH) {
		if (g_isDuplicateInst)
			return TRUE;
		mc::LogInfo("DLL_PROCESS_DETACH: shutting down");
		mc::RecordLifecycle(mc::LifecycleEvent::Shutdown);
		mc::sim::ShutdownSubtickEngine();
		mc::sim::ShutdownWorldPriorityBudget();
		mc::sim::DecoupledLoop::Instance().Shutdown();
		mc::input::Camera1000Hz::Instance().Shutdown();
		mc::input::RawInputThread::Instance().Stop();
		mc::ui::ShutdownOverlayController();
		mc::retained::ShutdownWorldTextL5();
		mc::retained::World2DAnchorCollector::Instance().Shutdown();
		mc::retained::ShutdownLeafCapture();
		mc::gfx::ShutdownD3D9Bridge();
		mc::ShutdownSupersededPluginGuard();
		mc::ShutdownRxPipelineInitGuard();
		mc::JobSystem::Instance().Shutdown();
		mc::SentinelShutdown();
		mc::LogShutdown();
		if (g_instMutex) {
			CloseHandle(g_instMutex);
			g_instMutex = nullptr;
		}
	}
	return TRUE;
}
