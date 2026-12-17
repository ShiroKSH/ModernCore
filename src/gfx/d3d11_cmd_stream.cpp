// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_cmd_stream.h"
#include "../core/config.h"
#include "../core/debug_diag.h"
#include "../core/debug_session.h"
#include "../core/debug_session_cam_deep.h"
#include "../core/log.h"
#include "../core/render_debug.h"
#include "../retained/local_live_pose.h"
#include <algorithm>
#include <math.h>
#include <stdlib.h>
#include <string.h>

namespace mc::gfx {

namespace {
constexpr uint32_t kMaxFanTris = 16384u;
void ColorToFloat4(D3DCOLOR c, float out[4]) {
	out[0] = ((c >> 16) & 0xFFu) / 255.0f; out[1] = ((c >> 8) & 0xFFu) / 255.0f;
	out[2] = (c & 0xFFu) / 255.0f;         out[3] = ((c >> 24) & 0xFFu) / 255.0f;
}
D3D11_PRIMITIVE_TOPOLOGY MapTopology(D3DPRIMITIVETYPE pt) {
	switch (pt) {
	case D3DPT_POINTLIST:     return D3D11_PRIMITIVE_TOPOLOGY_POINTLIST;
	case D3DPT_LINELIST:      return D3D11_PRIMITIVE_TOPOLOGY_LINELIST;
	case D3DPT_LINESTRIP:     return D3D11_PRIMITIVE_TOPOLOGY_LINESTRIP;
	case D3DPT_TRIANGLESTRIP: return D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP;
	default:                  return D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
	}
}
} // namespace

// -----------------------------------------------------------------------------
// D3D11Executor Execute
// -----------------------------------------------------------------------------

void D3D11Executor::ExecuteIsolatedOffscreen(const FrameCmdBuffer &buf, ID3D11RenderTargetView *mainRtv)
{
	const PodExecState savedEnd = m_simEndPod;
	const bool savedHas = m_hasSimPod;
	Execute(buf, false, nullptr, mainRtv, nullptr, nullptr, 1.0f, true);
	m_simEndPod = savedEnd;
	m_hasSimPod = savedHas;
	if (m_hasSimPod) RestorePodState(m_simEndPod);
	m_needBindReset = true;
}

bool D3D11Executor::Execute(const FrameCmdBuffer &buf, bool isReplay,
                            const D3DMATRIX *liveViewOverride, ID3D11RenderTargetView *mainRtv,
                            ID3D11RenderTargetView *overrideMainRtv, ID3D11Texture2D *overrideMainTex,
                            float subTickAlpha, bool preserveReplay, float projScale, float radarDYaw, bool prepareOnly, bool willPinReplay)
{
	const bool dumping = DebugDumpBeginRenderExec(buf.FrameSeq(), isReplay);
	bool clDirectBb = false;
	if (TryExecuteReplayCl(buf, isReplay, dumping, liveViewOverride, mainRtv, overrideMainRtv, subTickAlpha, projScale, radarDYaw, clDirectBb))
		return clDirectBb;
	const bool keepReplay = (!isReplay && preserveReplay);
	m_preserveReplayActive = keepReplay; m_inReplayExec = isReplay;
	m_curRepMapCnt = 0u; m_curRepExtraDraws = 0u;
	m_replayLiveView = liveViewOverride; m_replayProjScale = projScale; m_replayRadarDYaw = radarDYaw;
	m_subTickBackAlpha = (subTickAlpha < 0.0f) ? 1.0f : ((subTickAlpha > 1.35f) ? -0.35f : (1.0f - subTickAlpha));
	m_curPassthroughMotionId = 0; m_passBoundFlags = 0; m_radarMode = 0; m_radarScissorActive = false; m_w2dSuppress = false;
	if (!keepReplay) { m_curFrameSeq = buf.FrameSeq(); m_lastResolvedMainSrv = nullptr; }
	m_simFrustumDirty = m_liveFrustumDirty = m_vsFrame3dDirty = m_vsFrameRhwDirty = true;
	if (!isReplay || !m_hasSimPod || m_needBindReset) { InvalidateBindCache(); m_needBindReset = false; }
	if (m_retainedReady && !keepReplay)
		m_retained.BeginFrame(buf.FrameSeq(), isReplay, subTickAlpha, liveViewOverride != nullptr);
	if (!keepReplay) BeginGpuProfFrame(isReplay);
	if (!isReplay && !keepReplay) {
		for (auto &e : m_dynBufStats)
			if (!e.shadowCpu.empty() && m_shadowCpuPool.size() < 16u) { e.shadowCpu.clear(); m_shadowCpuPool.push_back(std::move(e.shadowCpu)); }
		m_dynBufStats.clear(); m_upCache.clear(); m_dynPrimCache.clear(); m_dynIdxCache.clear(); m_simBatchCpu.clear();
		m_upCacheValid = true; m_upVbOff = 0; m_upIbOff = 0; m_upVbNeedDiscard = true; m_upIbNeedDiscard = true;
		m_lastCoalesceIdx = SIZE_MAX; m_canCoalesceDynPrim = false; m_simBatchActive = false; m_simBatchStride = 0; m_simBatchVerts = 0;
		if (m_cbRingOverflowConsts > 0u && !m_cbRingCpuShadow && m_cbRing && m_dev && m_cbRingGpuConsts < m_cbRingMaxConsts) {
			const uint64_t need64 = static_cast<uint64_t>(m_cbRingOff) + static_cast<uint64_t>(m_cbRingOverflowConsts);
			const uint32_t needConsts = (need64 < m_cbRingMaxConsts) ? static_cast<uint32_t>(need64) : m_cbRingMaxConsts;
			uint32_t newConsts = m_cbRingGpuConsts;
			while (newConsts < needConsts && newConsts < m_cbRingMaxConsts) newConsts <<= 1u;
			if (newConsts == m_cbRingGpuConsts && newConsts < m_cbRingMaxConsts) newConsts <<= 1u;
			if (newConsts > m_cbRingMaxConsts) newConsts = m_cbRingMaxConsts;
			D3D11_BUFFER_DESC cbd{ newConsts * 16u, D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0 };
			ID3D11Buffer *nb = nullptr;
			if (SUCCEEDED(m_dev->CreateBuffer(&cbd, nullptr, &nb)) && nb) { m_cbRing->Release(); m_cbRing = nb; m_cbRingGpuConsts = newConsts; InvalidateReplayCl(); }
		}
		m_cbRingOverflowConsts = 0u;
		m_cbReplayCache.clear(); m_cbReplayValid = (m_ctx1 != nullptr && m_cbRing != nullptr); m_cbRingOff = 0; m_cbRingNeedDiscard = true; ++m_repFrameGen;
		m_curFfpVsRingFirst = m_curFfpPsRingFirst = m_curCustVsRingFirst = m_curCustPsRingFirst = m_curFfpTexRingFirst = m_curPsFogRingFirst = 0xFFFFFFFFu;
		m_curFfpVsRingCount = m_curFfpPsRingCount = m_curCustVsRingCount = m_curCustPsRingCount = m_curCustVsUb4Mask = 0u;
		m_hudLayers[0].valid = false; m_hudLayers[1].valid = false; m_hudCapturing = false;
		m_cfFoldCbSeq = 0u; m_cfMulCbSeq = 0u; m_replayClFailedSeq = 0u; m_replayClSeqCount = 0u; m_smallOffEvCnt = 0u; m_smallOffSnapUsed = 0u;
	} else if (isReplay) {
		m_upReplayCursor = 0; m_dynPrimReplayCursor = 0; m_dynIdxReplayCursor = 0; m_cbReplayCursor = 0;
		++m_repFrameGen;
		if (m_replayClSeqTracked != buf.FrameSeq()) { m_replayClSeqTracked = buf.FrameSeq(); m_replayClSeqCount = 0u; }
	} else {
		// Non-destructive offscreen flush: keep all Replay caches intact!
		m_canCoalesceDynPrim = false; m_simBatchActive = false;
	}
	const bool profExec = !isReplay && !keepReplay;
	LARGE_INTEGER exT0{}, exOp0{}, exOp1{};
	uint64_t qUpBuf = 0, qUpTex = 0, qRetUp = 0, qRetR = 0, qRetS = 0, qRetI = 0, qRetW = 0;
	uint32_t cUpBuf = 0, cUpTex = 0, cRetUp = 0;
	if (profExec) QueryPerformanceCounter(&exT0);
	ID3D11Resource *mainColorRes = nullptr;
	MainTargetInfo mtInfo{};
	bool mtHit = false;
	if (keepReplay) {
		// Offscreen flush never renders to mainRtv and must not overwrite m_cachedMtInfo for the pinned Replay slot.
	} else if (isReplay && m_cachedMtSeq == buf.FrameSeq() && m_cachedMtRtv == mainRtv) {
		mtInfo = m_cachedMtInfo;
		mtHit  = true;
	}
	const bool effReusesOff0 = mtInfo.reusesOffscreenRt && !(isReplay && mtInfo.smallOffReuseOk);
	const bool effBindsMain = (isReplay && !effReusesOff0) ? mtInfo.replayBindsMainAsSrv : mtInfo.bindsMainAsSrv;
	const bool canSkipMainRes = mtHit && isReplay && mainRtv && overrideMainRtv && overrideMainTex &&
	                            mtInfo.overwritesMainFirst && !effBindsMain &&
	                            !effReusesOff0 && mtInfo.liveStretchCount == 0u;
	if (mainRtv && !canSkipMainRes)
		mainRtv->GetResource(&mainColorRes);
	if (!keepReplay && !mtHit) {
		mtInfo = AnalyzeMainTarget(buf, mainRtv, mainColorRes, !isReplay);
		if (!isReplay) { m_cachedMtInfo = mtInfo; m_cachedMtSeq = buf.FrameSeq(); m_cachedMtRtv = mainRtv; }
	}
	const bool effReusesOff = mtInfo.reusesOffscreenRt && !(isReplay && mtInfo.smallOffReuseOk);
	const bool effBindsMain2 = (isReplay && !effReusesOff) ? mtInfo.replayBindsMainAsSrv : mtInfo.bindsMainAsSrv;
	// Direct-to-Backbuffer on Sim & Replay: when the frame overwrites 100% of mainRT first (color clear or Z-clear + opaque skybox)
	// and never binds mainColorRes as an SRV, render directly into the swapchain backbuffer (0x 1080p CopyResource!).
	const bool directToBb = !keepReplay && mainRtv && overrideMainRtv && overrideMainTex &&
	                        (mainColorRes != nullptr || canSkipMainRes) &&
	                        mtInfo.overwritesMainFirst && !effBindsMain2 &&
	                        (isReplay || !mtInfo.reusesOffscreenRt);
	ID3D11RenderTargetView *const effectiveMainRtv = directToBb ? overrideMainRtv : mainRtv;
	ID3D11RenderTargetView *activeMainRtv = effectiveMainRtv;
	m_execMainRtv = activeMainRtv;
	const bool useInShaderCf = !keepReplay && mtInfo.cfFold.valid && mtInfo.cfFold.inShaderOk &&
	                           (isReplay || !mtInfo.bindsMainAsSrv) && (m_cbCfMulActive != nullptr) && (m_cbCfMulIdent != nullptr);
	const bool prepSkip = prepareOnly && !isReplay && !keepReplay && directToBb &&
	                      !mtInfo.reusesOffscreenRt && !effBindsMain2 && !dumping &&
	                      !m_gpuProfActive && m_cbReplayValid && (!mtInfo.cfFold.valid || useInShaderCf);
	m_hasHudSpans = (mtInfo.hudSpanCount > 0u);
	m_prepSkipDraw = prepSkip;
	const bool snapsOk = !keepReplay && !directToBb && mainColorRes && (isReplay || (willPinReplay && !mtInfo.overwritesMainFirst)) && EnsureSimColorSnapshots(mainColorRes);
	const bool wantMsaa2d = !keepReplay && !directToBb && !m_prepSkipDraw && mtInfo.mainIsMsaa &&
	                        mtInfo.msaa2dStartOff != UINT32_MAX && mainColorRes && EnsureMsaa2dTarget(mainColorRes);
	bool msaa2dActive = false; m_curRtIsMsaa = false; if (m_retainedReady) m_retained.SetRtIsMsaa(false);
	if (!isReplay && !keepReplay) { m_lastPrepSkippedDraw = prepSkip; m_lastSimDirectBb = directToBb && !mtInfo.reusesOffscreenRt && !effBindsMain2; }
	if (m_retainedReady && prepSkip) m_retained.SetPrepSkipDraw(true);
	if (m_retainedReady && !keepReplay && !isReplay && !buf.MotionDeltas().empty())
		m_retained.UploadMotionDeltas(buf.MotionDeltas().data(), static_cast<uint32_t>(buf.MotionDeltas().size()));
	bool didDirectColorClear = false;
	if (dumping) {
		uint32_t totHudDc = 0u;
		for (uint32_t hi = 0; hi < mtInfo.hudSpanCount; ++hi) totHudDc += mtInfo.hudSpans[hi].drawCount;
		DebugDumpLine("  EXEC cmdBytes=%zu mainRtv=%p liveCam=%d dBb=%d cf=%d msaa2d=%d hud=%u(%u)",
		              buf.CmdBytes(), static_cast<void *>(mainRtv), liveViewOverride ? 1 : 0,
		              directToBb ? 1 : 0, mtInfo.cfFold.valid ? (useInShaderCf ? 2 : 1) : 0,
		              wantMsaa2d ? 1 : 0, mtInfo.hudSpanCount, totHudDc);
	}

	// Isolate Replay mainColor & pure-POD D3D9 state from Sim (ZERO COM pointers -> zero UAF).
	// When Replay renders directToBb, mainColorRes is untouched -> ZERO 1080p VRAM snapshot copies on BOTH Sim and Replay!
	if (keepReplay) {
		if (m_hasSimPod && m_replayedSinceSim) { RestorePodState(m_simEndPod); m_replayedSinceSim = false; }
	} else if (!isReplay) {
		if (m_hasSimPod && m_replayedSinceSim) RestorePodState(m_simEndPod);
		CapturePodState(m_simStartPod);
		if (!mtInfo.overwritesMainFirst && mainColorRes) {
			if (m_hasSimSnaps && m_replayedSinceSim && m_simEndColor)
				m_ctx->CopyResource(mainColorRes, m_simEndColor);
			if (snapsOk)
				m_ctx->CopyResource(m_simStartColor, mainColorRes);
		}
		m_replayedSinceSim = false;
		m_hasSimSnaps      = false;
	} else {
		if (m_hasSimPod) RestorePodState(m_simStartPod, m_cbReplayValid);
		m_replayedSinceSim = true;
		if (!directToBb) {
			if (snapsOk && !m_hasSimSnaps) {
				m_ctx->CopyResource(m_simEndColor, mainColorRes);
				m_hasSimSnaps = true;
			}
			if (snapsOk && !mtInfo.overwritesMainFirst)
				m_ctx->CopyResource(mainColorRes, m_simStartColor);
		}
		if (m_curRtRes) { m_curRtRes->Release(); m_curRtRes = nullptr; }
		m_curRtv = nullptr; m_curDsv = nullptr; m_curDsSrv = nullptr;
		if (!directToBb) m_ctx->OMSetRenderTargets(0, nullptr, nullptr);
	}

	uint32_t passDrawCnt = 0;
	uint32_t fanExpCnt   = 0;

	const uint8_t *cmdStart = buf.CmdData();
	const uint8_t *p   = cmdStart;
	const uint8_t *end = p + buf.CmdBytes();

	auto profPassthrough = [&](bool isStrip = false) {
		const bool onOff  = (m_execMainRtv && m_curRtv != m_execMainRtv);
		const bool isCust = (m_vs && m_vs->Compiled().vs) || (m_ps && m_ps->Compiled().ps);
		if (m_gpuProfActive) SwitchGpuProfBucket(onOff ? GpuProfBucket::Off : (isCust ? GpuProfBucket::Cust : GpuProfBucket::Ffp));
		if (!isReplay && !keepReplay && IsDebugSessionActive()) DebugSessionRecordPassthrough(IsRhwPosAtZero(m_vdecl, m_fvf), isCust, (m_tex[1] != nullptr && m_tss[1][D3DTSS_COLOROP] > D3DTOP_DISABLE), isStrip, onOff);
	};

	auto flushSimDynPrimBatch = [&]() { FlushSimDynPrimBatch(passDrawCnt); };

	const uint32_t hudCnt = mtInfo.hudSpanCount;
	const bool wantSimHudCap = (!isReplay && !keepReplay && !m_prepSkipDraw && effectiveMainRtv != nullptr && hudCnt > 0u && g_cfg.decoupledTick && g_cfg.cameraInterp);
	const bool simHudSplit = (!isReplay && !keepReplay && !wantSimHudCap && hudCnt > 0u);
	bool spanCached[2] = {}, spanCapture[2] = {};
	bool anyRepHudCache = false, anyRepHudCapture = false;
	uint32_t hudSavedDraws = 0u;
	if ((isReplay || wantSimHudCap) && effectiveMainRtv) {
		for (uint32_t i = 0; i < hudCnt; ++i) {
			spanCached[i]  = isReplay && mtInfo.hudSpans[i].valid && m_hudLayers[i].valid && m_hudLayers[i].seq == buf.FrameSeq();
			spanCapture[i] = mtInfo.hudSpans[i].valid && !spanCached[i];
			if (spanCapture[i]) anyRepHudCapture = true;
			if (spanCached[i])  { anyRepHudCache = true; hudSavedDraws += mtInfo.hudSpans[i].drawCount; }
		}
	}
	if (m_driverCmdLists && NvMapFaultTripped()) { m_driverCmdLists = false; InvalidateReplayCl(); }
	const bool wantRecordCl = isReplay && m_driverCmdLists && m_defCtx && !m_replayCl &&
	                          (m_replayClSeqCount >= 1u || hudCnt == 0u) && (m_replayClFailedSeq != buf.FrameSeq()) &&
	                          (effectiveMainRtv != nullptr) && !dumping &&
	                          !mc::IsRenderDebugRecording() && !anyRepHudCapture &&
	                          (!liveViewOverride || !m_retainedReady || m_retained.IsReplayViewInWideGuard(*liveViewOverride, projScale));
	ID3D11DeviceContext  *savedImmCtx  = nullptr;
	ID3D11DeviceContext1 *savedImmCtx1 = nullptr;
	if (wantRecordCl) {
		PreUploadUnsafeSingleGenBufs(buf);
		BeginReplayClRecordCtx(buf, mtInfo, liveViewOverride, radarDYaw, savedImmCtx, savedImmCtx1);
	} else {
		if (isReplay && !m_replayCl && IsDebugSessionActive()) {
			const uint8_t r = (!m_driverCmdLists || !m_defCtx) ? 0u : ((m_replayClSeqCount < 1u) ? 1u : ((m_replayClFailedSeq == buf.FrameSeq()) ? 2u : ((!effectiveMainRtv) ? 3u : ((dumping || mc::IsRenderDebugRecording()) ? 4u : (anyRepHudCapture ? 5u : 6u)))));
			DebugDeepRecordClSkip(r);
		}
		if (useInShaderCf) PreUploadCfMulCb(m_ctx, mtInfo.cfFold, buf.FrameSeq(), true);
	}
	ApplyActiveCfMul(useInShaderCf, mtInfo.cfFold);
	if (isReplay && !wantRecordCl && m_world2d.HasFrameTags() && liveViewOverride)
		m_world2d.UploadDeltaCb(m_ctx, *liveViewOverride, projScale, m_subTickBackAlpha, &m_curRepMapCnt, m_curFrameSeq);

	uint32_t simHudIdx = 0u, activeHudIdx = 0u, smallOffMapCnt = 0u, smallOffEvCur = 0u;
	bool hudSkipping = false, simHudInside = false, mainCopiedToSrc = false, smallOffDirty[8]{}, smallOffSnapOk[8]{};
	SmallOffMapEnt smallOffMap[8]{};
	auto disableSmallOff = [&]() { mtInfo.smallOffReuseOk = false; if (!isReplay && !keepReplay) m_cachedMtInfo.smallOffReuseOk = false; };

	while (p + sizeof(CmdHeader) <= end) {
		const auto *hdr = reinterpret_cast<const CmdHeader *>(p);
		if (hdr->size < sizeof(CmdHeader) || p + hdr->size > end)
			break;
		const void *pay = hdr + 1;
		const uint32_t cmdOff = static_cast<uint32_t>(p - cmdStart);
		if (isReplay && mtInfo.smallOffReuseOk && smallOffEvCur < m_smallOffEvCnt && m_smallOffEvs[smallOffEvCur].cmdOff <= cmdOff)
			AdvanceSmallOffRemap(cmdOff, smallOffEvCur, smallOffMap, smallOffMapCnt);
		if (!keepReplay && mtInfo.cfFold.valid) {
			if (cmdOff == mtInfo.cfFold.stretchOff) {
				flushSimDynPrimBatch();
				if (useInShaderCf) {
					ApplyActiveCfMul(false, mtInfo.cfFold);
				} else {
					SwitchGpuProfBucket(GpuProfBucket::Off); mainCopiedToSrc = false;
					ExecuteFoldedColourFilter(mtInfo.cfFold, effectiveMainRtv, mtInfo.cfFold.rtW, mtInfo.cfFold.rtH);
					if (m_recordingReplayCl && m_clAbort) break;
				}
				p += hdr->size;
				continue;
			}
			if ((mtInfo.cfFold.quadCount >= 1u && cmdOff == mtInfo.cfFold.quadOffs[0]) ||
			    (mtInfo.cfFold.quadCount >= 2u && cmdOff == mtInfo.cfFold.quadOffs[1])) {
				p += hdr->size; continue;
			}
		}
		if (wantMsaa2d && !msaa2dActive && cmdOff == mtInfo.msaa2dStartOff &&
		    EnsureMsaa2dTarget(mainColorRes) && m_msaa2dTex && m_msaa2dRtv && m_msaa2dSrv) {
			flushSimDynPrimBatch(); m_canCoalesceDynPrim = false;
			m_ctx->ResolveSubresource(m_msaa2dTex, 0u, mainColorRes, 0u, DXGI_FORMAT_B8G8R8A8_UNORM);
			msaa2dActive = true; activeMainRtv = m_msaa2dRtv; m_execMainRtv = m_msaa2dRtv;
			m_curRtIsMsaa = false; if (m_retainedReady) m_retained.SetRtIsMsaa(false);
			if (m_curRtv == effectiveMainRtv) {
				if (m_curRtRes) m_curRtRes->Release();
				m_curRtRes = m_msaa2dTex; m_curRtRes->AddRef();
				m_curRtv = m_msaa2dRtv; m_curDsv = nullptr; m_curRoDsv = nullptr; m_curDsSrv = nullptr; m_dsvBoundRo = false;
				m_ctx->OMSetRenderTargets(1u, &m_curRtv, nullptr);
			}
		}
		if (simHudSplit) {
			while (simHudIdx < hudCnt) {
				if (!simHudInside && cmdOff == mtInfo.hudSpans[simHudIdx].firstCmdOff) { flushSimDynPrimBatch(); m_canCoalesceDynPrim = false; simHudInside = true; break; }
				if (simHudInside && cmdOff >= mtInfo.hudSpans[simHudIdx].endCmdOff) { flushSimDynPrimBatch(); m_canCoalesceDynPrim = false; simHudInside = false; ++simHudIdx; continue; }
				break;
			}
		} else if ((isReplay || wantSimHudCap) && activeMainRtv && hudCnt > 0u) {
			while (activeHudIdx < hudCnt && (m_hudCapturing || hudSkipping) && cmdOff >= mtInfo.hudSpans[activeHudIdx].endCmdOff) {
				if (wantSimHudCap) { flushSimDynPrimBatch(); m_canCoalesceDynPrim = false; }
				if (m_hudCapturing) EndHudCaptureAndComposite(activeHudIdx, activeMainRtv, false);
				else { hudSkipping = false; RestoreVpScissor(); }
				++activeHudIdx;
			}
			if (activeHudIdx < hudCnt && !m_hudCapturing && !hudSkipping && cmdOff == mtInfo.hudSpans[activeHudIdx].firstCmdOff) {
				if (spanCapture[activeHudIdx]) {
					if (wantSimHudCap) { flushSimDynPrimBatch(); m_canCoalesceDynPrim = false; }
					BeginHudCapture(activeHudIdx, m_curRtW, m_curRtH);
				} else if (spanCached[activeHudIdx]) {
					CompositeHudLayer(activeHudIdx, activeMainRtv, m_curRtW, m_curRtH, mtInfo.hudSpans[activeHudIdx].isTailOfFrame);
					if (mtInfo.hudSpans[activeHudIdx].isTailOfFrame) break;
					hudSkipping = true;
				}
			}
		}
		const bool skipOffscreen = !effReusesOff && isReplay && mainRtv && (m_curRtv != activeMainRtv);
		const bool skipDraw      = skipOffscreen || hudSkipping;

		switch (hdr->op) {
		case CmdOp::UploadBuffer: {
			const auto &c = *static_cast<const CmdUploadBuffer *>(pay);
			HandleUploadBuffer(buf, c, isReplay, keepReplay, profExec, qUpBuf, cUpBuf);
			break;
		}
		case CmdOp::UploadTex2D: {
			if (isReplay) break;
			flushSimDynPrimBatch();
			const auto &c = *static_cast<const CmdUploadTex2D *>(pay);
			const uint8_t *src = c.extData ? c.extData : buf.ArenaPtr(c.arenaOff);
			if (c.tex && src && c.w && c.h) {
				if (profExec) { QueryPerformanceCounter(&exOp0); ++cUpTex; }
				UploadTex2DZeroStall(c, src);
				if (profExec) { QueryPerformanceCounter(&exOp1); qUpTex += static_cast<uint64_t>(exOp1.QuadPart - exOp0.QuadPart); }
			}
			if (c.retainIdx != UINT32_MAX) buf.ReleaseRetainedSlot(c.retainIdx);
			break;
		}
		case CmdOp::GenerateMips: {
			if (isReplay) break;
			flushSimDynPrimBatch();
			const auto &c = *static_cast<const CmdGenerateMips *>(pay);
			if (c.srv) {
				if (profExec) { QueryPerformanceCounter(&exOp0); ++cUpTex; }
				m_ctx->GenerateMips(c.srv);
				if (profExec) { QueryPerformanceCounter(&exOp1); qUpTex += static_cast<uint64_t>(exOp1.QuadPart - exOp0.QuadPart); }
			}
			break;
		}
		case CmdOp::ResetState: {
			flushSimDynPrimBatch();
			m_canCoalesceDynPrim = false;
			if (!isReplay) {
				ResetDefaultState();
				InvalidateReplayCache();
				m_hasSimSnaps = false; m_hasSimPod = false; m_deadStretchCnt = 0u; m_smallOffEvCnt = 0u;
			}
			break;
		}
		case CmdOp::SyncPodState: {
			flushSimDynPrimBatch();
			m_canCoalesceDynPrim = false;
			const auto &c = *static_cast<const CmdSyncPodState *>(pay);
			if (const uint8_t *src = buf.ArenaPtr(c.arenaOff))
				RestorePodState(*reinterpret_cast<const PodExecState *>(src), isReplay && m_cbReplayValid);
			break;
		}
		case CmdOp::SetTargets: {
			const auto &c = *static_cast<const CmdSetTargets *>(pay);
			flushSimDynPrimBatch();
			m_canCoalesceDynPrim = false;
			if (dumping) {
				DebugDumpLine("  SetTargets rtv=%p(%s) dsv=%p %ux%u",
				              static_cast<void *>(c.rtv),
				              (c.rtv == mainRtv) ? "MAIN" : "OFF",
				              static_cast<void *>(c.dsv), c.rtW, c.rtH);
			}
			const bool isMainTarget    = (mainRtv && c.rtv == mainRtv);
			const bool replayOffTarget = !effReusesOff && isReplay && mainRtv && !isMainTarget;
			ID3D11RenderTargetView *const boundRtv = ((directToBb || msaa2dActive) && isMainTarget) ? activeMainRtv : c.rtv;
			ID3D11DepthStencilView *const boundDsv = (isMainTarget && msaa2dActive) ? nullptr : c.dsv;
			if (m_curRtv != boundRtv) {
				if (m_curRtRes) { m_curRtRes->Release(); m_curRtRes = nullptr; }
				if (!replayOffTarget && boundRtv) boundRtv->GetResource(&m_curRtRes);
			}
			if (boundDsv != m_curDsv && m_retainedReady) m_retained.InvalidateHiZ();
			m_curRtv = boundRtv; m_curDsv = boundDsv; m_curRoDsv = (isMainTarget && msaa2dActive) ? nullptr : c.roDsv;
			m_curRtIsMsaa = isMainTarget && mtInfo.mainIsMsaa && !msaa2dActive && !directToBb; if (m_retainedReady) m_retained.SetRtIsMsaa(m_curRtIsMsaa && !m_isVirtualGpu);
			m_curDsSrv = (isMainTarget && msaa2dActive) ? nullptr : c.dsSrv; m_dsvBoundRo = false;
			m_curRtW = c.rtW; m_curRtH = c.rtH;
			// Force CB/SRV re-bind on RT switch so Sim records CbReplayEntry for Replay (both MAIN and reused OFF).
			m_dirtyFlags |= 0x016Fu;
			if (replayOffTarget || (m_prepSkipDraw && isMainTarget))
				break;
			ID3D11ShaderResourceView *nullSrvs[8] = {};
			m_ctx->PSSetShaderResources(0, 8, nullSrvs);
			memset(m_boundTex, 0, sizeof(m_boundTex));
			m_ctx->OMSetRenderTargets(m_curRtv ? 1u : 0u, m_curRtv ? &m_curRtv : nullptr, m_curDsv);
			if (m_activeCfMulOn && m_cbCfMulActive && m_cbCfMulIdent) {
				ID3D11Buffer *cfCb = isMainTarget ? m_cbCfMulActive : m_cbCfMulIdent;
				m_ctx->PSSetConstantBuffers(2, 1, &cfCb);
				if (m_retainedReady) m_retained.SetReplayCfMul(isMainTarget ? m_activeCfMul[0] : 1.0f, isMainTarget ? m_activeCfMul[1] : 1.0f, isMainTarget ? m_activeCfMul[2] : 1.0f);
			}
			if (isReplay)
				RestoreVpScissor();
			if (!isReplay && !keepReplay && mtInfo.smallOffReuseOk) {
				if (!isMainTarget && m_curRtRes) { for (uint32_t k = 0; k < mtInfo.smallOffCount; ++k) if (mtInfo.smallOffRes[k] == m_curRtRes) smallOffDirty[k] = true; }
				else if (isMainTarget) { for (uint32_t k = 0; k < mtInfo.smallOffCount; ++k) if (smallOffDirty[k]) { if (RecordSmallOffSnap(cmdOff, mtInfo.smallOffRes[k])) { smallOffDirty[k] = false; smallOffSnapOk[k] = true; } else { disableSmallOff(); break; } } }
			}
			break;
		}
		case CmdOp::SetViewport: {
			const auto &c = *static_cast<const CmdSetViewport *>(pay);
			if (memcmp(&m_vp, &c.vp, sizeof(m_vp)) != 0) {
				flushSimDynPrimBatch();
				m_vp = c.vp;
				m_dirtyFlags |= 0x01u;
				m_vsFrame3dDirty  = true;
				m_vsFrameRhwDirty = true;
				m_canCoalesceDynPrim = false;
			}
			if (skipDraw || (m_prepSkipDraw && m_curRtv == activeMainRtv)) break;
			if (!m_boundVpValid || memcmp(&m_boundVp, &c.vp, sizeof(m_vp)) != 0) {
				D3D11_VIEWPORT dv{ static_cast<float>(c.vp.X), static_cast<float>(c.vp.Y), static_cast<float>(c.vp.Width), static_cast<float>(c.vp.Height), 1.0f - c.vp.MaxZ, 1.0f - c.vp.MinZ };
				m_ctx->RSSetViewports(1, &dv); m_boundVp = c.vp; m_boundVpValid = true;
			}
			break;
		}
		case CmdOp::SetScissor: {
			const auto &c = *static_cast<const CmdSetScissor *>(pay);
			if (memcmp(&m_scissor, &c.rc, sizeof(m_scissor)) != 0) { flushSimDynPrimBatch(); m_scissor = c.rc; m_canCoalesceDynPrim = false; }
			if (skipDraw || (m_prepSkipDraw && m_curRtv == activeMainRtv)) break;
			if (!m_radarScissorActive && (!m_boundScissorValid || memcmp(&m_boundScissor, &c.rc, sizeof(m_scissor)) != 0)) {
				D3D11_RECT dr{ c.rc.left, c.rc.top, c.rc.right, c.rc.bottom };
				m_ctx->RSSetScissorRects(1, &dr); m_boundScissor = c.rc; m_boundScissorValid = true;
			}
			break;
		}
		case CmdOp::Clear: {
			const auto &c = *static_cast<const CmdClear *>(pay);
			flushSimDynPrimBatch(); m_canCoalesceDynPrim = false;
			const bool targetsMain = c.rtv ? (c.rtv == mainRtv) : (m_curRtv == activeMainRtv);
			if (!effReusesOff && isReplay && mainRtv && !targetsMain) break;
			if (targetsMain) mainCopiedToSrc = false;
			if (m_prepSkipDraw && targetsMain) {
				if ((c.flags & D3DCLEAR_TARGET) || ((directToBb || (isReplay && mtInfo.overwritesMainFirst)) && !mtInfo.clearsColorFirst)) didDirectColorClear = true;
				if ((c.flags & D3DCLEAR_ZBUFFER) && m_retainedReady) m_retained.InvalidateHiZ();
				break;
			}
			ID3D11RenderTargetView *const clearRtv = ((directToBb || msaa2dActive) && targetsMain && c.rtv) ? activeMainRtv : c.rtv;
			if (dumping) {
				DebugDumpLine("  Clear flags=0x%X col=0x%08X z=%.3f st=%u hasRect=%u rc=(%ld,%ld,%ld,%ld) rtv=%p",
				              static_cast<unsigned>(c.flags), static_cast<unsigned>(c.color), c.z,
				              static_cast<unsigned>(c.stencil), static_cast<unsigned>(c.hasRect),
				              c.rect.left, c.rect.top, c.rect.right, c.rect.bottom, static_cast<void *>(clearRtv));
			}
			if (c.hasRect) {
				if (m_recordingReplayCl) { AbortReplayCl("clipClr"); break; }
				CmdClear cc = c; cc.rtv = clearRtv; ExecuteClippedClear(cc);
				if ((c.flags & D3DCLEAR_ZBUFFER) && m_retainedReady) m_retained.InvalidateHiZ();
				break;
			}
			if ((c.flags & D3DCLEAR_TARGET) && clearRtv) {
				float col[4]; ColorToFloat4(c.color, col);
				if (targetsMain && m_activeCfMulOn) {
					col[0] = (std::min)(1.0f, col[0] * m_activeCfMul[0]);
					col[1] = (std::min)(1.0f, col[1] * m_activeCfMul[1]);
					col[2] = (std::min)(1.0f, col[2] * m_activeCfMul[2]);
				}
				m_ctx->ClearRenderTargetView(clearRtv, col);
				if (targetsMain) didDirectColorClear = true;
			} else if ((directToBb || (isReplay && mtInfo.overwritesMainFirst)) && targetsMain && !mtInfo.clearsColorFirst && !didDirectColorClear && activeMainRtv) {
				static constexpr float kBlack[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
				m_ctx->ClearRenderTargetView(activeMainRtv, kBlack);
				didDirectColorClear = true;
			}
			UINT df = ((c.flags & D3DCLEAR_ZBUFFER) ? D3D11_CLEAR_DEPTH : 0u) |
			          (((c.flags & D3DCLEAR_STENCIL) && !m_isVirtualGpu) ? D3D11_CLEAR_STENCIL : 0u);
			if (df && c.dsv) {
				m_ctx->ClearDepthStencilView(c.dsv, df, 1.0f - c.z, static_cast<UINT8>(c.stencil));
				if ((df & D3D11_CLEAR_DEPTH) && m_retainedReady) m_retained.InvalidateHiZ();
			}
			break;
		}
		case CmdOp::StretchRect: {
			// Allow copying THIS Replay frame's mainColor -> offscreen frontbuffer (CPostEffects::ColourFilter)
			// so post-FX always filters the live frame without stale ghosting; skip dead StretchRects on Replay!
			const auto &c = *static_cast<const CmdStretchRect *>(pay);
			flushSimDynPrimBatch();
			m_canCoalesceDynPrim = false;
			if (!effReusesOff && isReplay) {
				if (mtInfo.liveStretchCount <= 16u) {
					bool isLive = false;
					for (uint32_t si = 0; si < mtInfo.liveStretchCount; ++si) {
						if (mtInfo.liveStretchOffs[si] == cmdOff) { isLive = true; break; }
					}
					if (!isLive) break;
				}
				if (!mainColorRes || c.srcTex != mainColorRes) break;
			}
			if (!isReplay && !keepReplay) {
				if (c.srcTex) NoteDeadStretchSrvRead(c.srcTex);
				if (ShouldSkipDeadSimStretch(mtInfo, cmdOff, c.dstTex)) { if (dumping) DebugDumpLine("  StretchRect [DEAD_SKIP] src=%ux%u -> dst=%ux%u", c.srcW, c.srcH, c.dstW, c.dstH); break; }
			}
			SwitchGpuProfBucket(GpuProfBucket::Off);
			const bool srcIsMsaa2d = msaa2dActive && mainColorRes && c.srcTex == mainColorRes && m_msaa2dTex && m_msaa2dSrv;
			ID3D11Texture2D *const srcTex = srcIsMsaa2d ? m_msaa2dTex : ((directToBb && c.srcTex == mainColorRes) ? overrideMainTex : c.srcTex);
			const UINT srcSubres = srcIsMsaa2d ? 0u : c.srcSubres;
			if (!srcTex || !c.dstTex) break;
			const LONG sw = c.hasSrcRect ? (c.srcRect.right - c.srcRect.left) : static_cast<LONG>(c.srcW), sh = c.hasSrcRect ? (c.srcRect.bottom - c.srcRect.top) : static_cast<LONG>(c.srcH);
			const LONG dw = c.hasDstRect ? (c.dstRect.right - c.dstRect.left) : static_cast<LONG>(c.dstW), dh = c.hasDstRect ? (c.dstRect.bottom - c.dstRect.top) : static_cast<LONG>(c.dstH);
			if (dumping)
				DebugDumpLine("  StretchRect src=%ux%u(%ldx%ld) -> dst=%ux%u(%ldx%ld) lin=%u scaled=%d", c.srcW, c.srcH, sw, sh, c.dstW, c.dstH, dw, dh, static_cast<unsigned>(c.linearFilter), (sw != dw || sh != dh) ? 1 : 0);
			bool handledMsaa = false;
			if (!srcIsMsaa2d && srcTex == mainColorRes) {
				D3D11_TEXTURE2D_DESC sd{}, dd{}; srcTex->GetDesc(&sd); c.dstTex->GetDesc(&dd);
				if (sd.SampleDesc.Count > 1u && dd.SampleDesc.Count == 1u) {
					handledMsaa = true;
					if (sw == dw && sh == dh && !c.hasSrcRect && !c.hasDstRect && !c.forceBlit && sd.Width == dd.Width && sd.Height == dd.Height)
						m_ctx->ResolveSubresource(c.dstTex, c.dstSubres, srcTex, c.srcSubres, dd.Format);
					else if (ID3D11ShaderResourceView *rSrv = ResolveMsaaStretch(srcTex, c.srcSubres, sd.Format, sd.Width, sd.Height)) {
						CmdStretchRect cc = c; cc.srcSrv = rSrv; ExecuteScaledStretch(cc);
					}
				}
			}
			if (handledMsaa) break;
			if (sw != dw || sh != dh || c.forceBlit) {
				if (srcIsMsaa2d) { CmdStretchRect cc = c; cc.srcTex = m_msaa2dTex; cc.srcSrv = m_msaa2dSrv; cc.srcSubres = 0u; ExecuteScaledStretch(cc); }
				else { if (directToBb && c.srcTex == mainColorRes && overrideMainTex && !mainCopiedToSrc) { m_ctx->CopyResource(c.srcTex, overrideMainTex); mainCopiedToSrc = true; } ExecuteScaledStretch(c); }
			} else if (!c.hasSrcRect && !c.hasDstRect) {
				m_ctx->CopySubresourceRegion(c.dstTex, c.dstSubres, 0, 0, 0, srcTex, srcSubres, nullptr);
			} else {
				D3D11_BOX box{ static_cast<UINT>(c.srcRect.left), static_cast<UINT>(c.srcRect.top), 0, static_cast<UINT>(c.srcRect.right), static_cast<UINT>(c.srcRect.bottom), 1 };
				m_ctx->CopySubresourceRegion(c.dstTex, c.dstSubres, c.hasDstRect ? static_cast<UINT>(c.dstRect.left) : 0u, c.hasDstRect ? static_cast<UINT>(c.dstRect.top) : 0u, 0, srcTex, srcSubres, c.hasSrcRect ? &box : nullptr);
			}
			if (c.dstTex == mainColorRes) mainCopiedToSrc = false;
			if (!isReplay && !keepReplay && mtInfo.smallOffReuseOk) {
				for (uint32_t k = 0; k < mtInfo.smallOffCount; ++k) if (mtInfo.smallOffRes[k] == c.dstTex) {
					if (m_curRtv == activeMainRtv) { if (RecordSmallOffSnap(cmdOff, c.dstTex)) { smallOffDirty[k] = false; smallOffSnapOk[k] = true; } else disableSmallOff(); }
					else smallOffDirty[k] = true;
				}
			}
			break;
		}
		case CmdOp::SetRS: {
			const auto &c = *static_cast<const CmdSetU32 *>(pay);
			if (c.index < 256u && m_rs[c.index] != c.value) {
				const uint32_t db = RsDirtyBits(c.index);
				if (db) { m_dirtyFlags |= db; if (db & 0x0001u) m_vsFrame3dDirty = true; }
				if (RsBumpsNonRhwEpoch(c.index)) ++m_nonRhwStateEpoch;
				m_rs[c.index] = c.value;
			}
			break;
		}
		case CmdOp::SetTSS: {
			const auto &c = *static_cast<const CmdSetStageU32 *>(pay);
			if (c.stage < 4u && c.type < 33u && m_tss[c.stage][c.type] != c.value) {
				m_tss[c.stage][c.type] = c.value;
				if (c.stage >= 2u || c.type == D3DTSS_CONSTANT) ++m_nonRhwStateEpoch;
				if (c.type == D3DTSS_TEXCOORDINDEX)              m_dirtyFlags |= 0x0002u;
				else if (c.type == D3DTSS_TEXTURETRANSFORMFLAGS) m_dirtyFlags |= 0x000Au;
				else if (c.type == D3DTSS_COLOROP)               m_dirtyFlags |= 0x0108u;
				else                                             m_dirtyFlags |= 0x0008u;
			}
			break;
		}
		case CmdOp::SetSampler: {
			const auto &c = *static_cast<const CmdSetStageU32 *>(pay);
			if (c.stage < 8u && c.type < 16u && m_smp[c.stage][c.type] != c.value) {
				m_smp[c.stage][c.type] = c.value;
				if (c.stage >= 2u) ++m_nonRhwStateEpoch;
				m_dirtySmpMask |= static_cast<uint8_t>(1u << c.stage);
			}
			break;
		}
		case CmdOp::SetTexture: {
			const auto &c = *static_cast<const CmdSetTexture *>(pay);
			if (!isReplay && c.res) {
				NoteDeadStretchSrvRead(c.res);
				if (!keepReplay && mtInfo.smallOffReuseOk && m_curRtv == activeMainRtv)
					for (uint32_t k = 0; k < mtInfo.smallOffCount; ++k) if (mtInfo.smallOffRes[k] == c.res && !smallOffSnapOk[k]) { disableSmallOff(); break; }
			}
			ID3D11ShaderResourceView *const effSrv = (isReplay && mtInfo.smallOffReuseOk && c.res) ? LookupSmallOffSrv(c.res, c.srv, smallOffMap, smallOffMapCnt) : c.srv;
			if (c.stage < 8u && (m_tex[c.stage] != effSrv || m_texRes[c.stage] != c.res || m_texIsDepth[c.stage] != c.isDepth)) {
				const bool nullChanged = (c.stage < 4u) && ((m_tex[c.stage] != nullptr) != (effSrv != nullptr));
				m_tex[c.stage] = effSrv; m_texRes[c.stage] = c.res; m_texIsDepth[c.stage] = c.isDepth; m_dirtyFlags |= nullChanged ? 0x0108u : 0x0100u;
			}
			break;
		}
		case CmdOp::SetTransform: {
			const auto &c = *static_cast<const CmdSetTransform *>(pay);
			++m_nonRhwStateEpoch;
			if (c.state == D3DTS_VIEW)            { m_view  = c.mat; m_dirtyFlags |= 0x0001u; m_vsFrame3dDirty = true; m_simFrustumDirty = true; m_cachedSimCamValid = false; }
			else if (c.state == D3DTS_PROJECTION) { m_proj  = c.mat; m_dirtyFlags |= 0x0009u; m_vsFrame3dDirty = true; m_simFrustumDirty = true; m_liveFrustumDirty = true; }
			else if (c.state == D3DTS_WORLD)      { m_world = c.mat; m_dirtyFlags |= 0x0002u; }
			else if (c.state >= D3DTS_TEXTURE0 && c.state <= D3DTS_TEXTURE3) {
				const uint32_t ti = c.state - D3DTS_TEXTURE0;
				if (memcmp(&m_texMat[ti], &c.mat, sizeof(D3DMATRIX)) != 0) {
					m_texMat[ti] = c.mat;
					m_dirtyFlags |= 0x0004u;
					m_vsTexContentDirty = true;
				}
			}
			break;
		}
		case CmdOp::SetMaterial:
			m_material = static_cast<const CmdSetMaterial *>(pay)->mat;
			m_dirtyFlags |= 0x0002u;
			++m_nonRhwStateEpoch;
			break;
		case CmdOp::SetLight: {
			const auto &c = *static_cast<const CmdSetLight *>(pay);
			if (c.index < 8u) { m_lights[c.index] = c.light; m_dirtyFlags |= 0x0001u; m_vsFrame3dDirty = true; ++m_nonRhwStateEpoch; }
			break;
		}
		case CmdOp::LightEnable: {
			const auto &c = *static_cast<const CmdSetU32 *>(pay);
			if (c.index < 8u) { m_lightEn[c.index] = (c.value != 0); m_dirtyFlags |= 0x0003u; m_vsFrame3dDirty = true; ++m_nonRhwStateEpoch; }
			break;
		}
		case CmdOp::SetVS: {
			D11VertexShader9 *nv = static_cast<const CmdSetVS *>(pay)->vs;
			if (m_vs != nv) { m_vs = nv; m_dirtyFlags |= 0x0027u; }
			break;
		}
		case CmdOp::SetPS: {
			D11PixelShader9 *np = static_cast<const CmdSetPS *>(pay)->ps;
			if (m_ps != np) { m_ps = np; m_dirtyFlags |= 0x0148u; }
			break;
		}
		case CmdOp::SetVSConstF: {
			const auto &c = *static_cast<const CmdSetConstF *>(pay);
			if (!(isReplay && m_cbReplayValid)) if (const uint8_t *src = buf.ArenaPtr(c.arenaOff)) if (c.startReg < 256u) memcpy(&m_vsConstF[c.startReg * 4u], src, (std::min)(c.count, 256u - c.startReg) * 16u);
			m_dirtyFlags |= 0x0020u; ++m_nonRhwStateEpoch; break;
		}
		case CmdOp::SetPSConstF: {
			const auto &c = *static_cast<const CmdSetConstF *>(pay);
			if (!(isReplay && m_cbReplayValid)) if (const uint8_t *src = buf.ArenaPtr(c.arenaOff)) if (c.startReg < 256u) memcpy(&m_psConstF[c.startReg * 4u], src, (std::min)(c.count, 256u - c.startReg) * 16u);
			m_dirtyFlags |= 0x0040u; ++m_nonRhwStateEpoch; break;
		}
		case CmdOp::SetVSConstB: m_vsConstB = static_cast<const CmdSetU32 *>(pay)->value; m_dirtyFlags |= 0x0020u; ++m_nonRhwStateEpoch; break;
		case CmdOp::SetPSConstB: m_psConstB = static_cast<const CmdSetU32 *>(pay)->value; m_dirtyFlags |= 0x0040u; ++m_nonRhwStateEpoch; break;
		case CmdOp::SetStream: {
			const auto &c = *static_cast<const CmdSetStream *>(pay);
			if (c.stream < 4u && (m_streams[c.stream] != c.buf || m_streamOff[c.stream] != c.offset || m_streamStr[c.stream] != c.stride)) { m_streams[c.stream] = c.buf; m_streamOff[c.stream] = c.offset; m_streamStr[c.stream] = c.stride; }
			break;
		}
		case CmdOp::SetIndices: { const auto &c = *static_cast<const CmdSetIndices *>(pay); m_ib = c.buf; m_ibFmt = c.fmt; break; }
		case CmdOp::SetVDecl: { D11VertexDecl9 *nd = static_cast<const CmdSetVDecl *>(pay)->decl; if (m_vdecl != nd) { m_vdecl = nd; m_fvf = m_vdecl ? m_vdecl->Fvf() : 0u; m_dirtyFlags |= 0x2Au; } break; }
		case CmdOp::SetFvf: { const DWORD nf = static_cast<const CmdSetU32 *>(pay)->value; if (m_fvf != nf || m_vdecl != nullptr) { m_fvf = nf; m_vdecl = nullptr; m_dirtyFlags |= 0x2Au; } break; }
		case CmdOp::DrawPrim: {
			if (skipDraw) break;
			if (m_curRtv == activeMainRtv) mainCopiedToSrc = false;
			const auto &c = *static_cast<const CmdDrawPrim *>(pay);
			// Replay fast path: draw coalesced multi-discard 2D/text batches directly from m_upVb (0 Map/0 discard!).
			if (isReplay) {
				if (const DynPrimSpan *dp = FindDynPrimSpan(cmdOff)) {
					if (dp->vertCount == 0u) break;
					if (m_hudCapturing) m_hudLayers[m_hudCaptureIdx].tileMask |= dp->tileMask;
					++passDrawCnt;
					BindPipelineForDraw(true, cmdOff, static_cast<D3DPRIMITIVETYPE>(dp->primType), dp->primCount);
					if (m_recordingReplayCl && m_clAbort) break;
					const bool w2d = (dp->tagBaseIdx != UINT32_MAX);
					UINT str = dp->stride, off = w2d ? (dp->baseVert * dp->stride) : 0u;
					if (dp->primType == D3DPT_TRIANGLEFAN && dp->primCount > 0u && m_fanIb) {
						BindIaDrawState(&m_upVb, &str, &off, 1u, m_fanIb, DXGI_FORMAT_R16_UINT, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
						if (w2d) BindW2dTagVb(dp->tagBaseIdx);
						m_ctx->DrawIndexed(static_cast<uint32_t>(dp->primCount) * 3u, 0u, w2d ? 0 : static_cast<INT>(dp->baseVert));
						if (w2d) UnbindW2dTagVb();
					} else {
						BindIaDrawState(&m_upVb, &str, &off, 1u, nullptr, DXGI_FORMAT_UNKNOWN, MapTopology(static_cast<D3DPRIMITIVETYPE>(dp->primType)));
						if (w2d) BindW2dTagVb(dp->tagBaseIdx);
						m_ctx->Draw(dp->vertCount, w2d ? 0u : dp->baseVert);
						if (w2d) UnbindW2dTagVb();
					}
					break;
				}
			}
			if (!isReplay && !keepReplay && m_streams[0]) {
				const bool repExecPrim = (m_curRtv == activeMainRtv) || mtInfo.reusesOffscreenRt;
				if (TryPromoteSimDrawPrim(buf, cmdOff, c, activeMainRtv, repExecPrim, dumping, passDrawCnt))
					break;
			} else if (!isReplay) {
				flushSimDynPrimBatch();
				m_canCoalesceDynPrim = false;
			}
			if (m_hudCapturing) m_hudLayers[m_hudCaptureIdx].tileMask = 0xFFFFFFFFu;
			++passDrawCnt;
			profPassthrough();
			BindPipelineForDraw(isReplay, cmdOff, c.primType, c.primCount);
			if (m_recordingReplayCl && m_clAbort) break;
			if (dumping) DumpDrawState("DrawPrim", c.primType, c.primCount, static_cast<int32_t>(c.startVertex), 0u, liveViewOverride != nullptr);
			if (m_prepSkipDraw && m_curRtv == activeMainRtv) break;
			if (c.primType == D3DPT_TRIANGLEFAN && m_fanIb) {
				++fanExpCnt;
				const uint32_t tris = (std::min)(c.primCount, kMaxFanTris);
				BindIaDrawState(m_streams, m_streamStr, m_streamOff, 4u, m_fanIb, DXGI_FORMAT_R16_UINT, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
				m_ctx->DrawIndexed(tris * 3u, 0, static_cast<INT>(c.startVertex));
			} else {
				BindIaDrawState(m_streams, m_streamStr, m_streamOff, 4u, nullptr, DXGI_FORMAT_UNKNOWN, MapTopology(c.primType));
				m_ctx->Draw(PrimToVertCountHelper(c.primType, c.primCount), c.startVertex);
			}
			break;
		}
		case CmdOp::DrawIndexed: {
			flushSimDynPrimBatch();
			m_canCoalesceDynPrim = false;
			const auto &c = *static_cast<const CmdDrawIndexed *>(pay);
			if (skipDraw) break;
			if (m_curRtv == activeMainRtv) mainCopiedToSrc = false;
			const bool repExecIdx = (m_curRtv == activeMainRtv) || mtInfo.reusesOffscreenRt;
			if (IsPassthroughDrawCulled(isReplay)) {
				if (m_recordingReplayCl) m_clCulledAnyPass = true;
				if (!isReplay && !keepReplay) {
					DynIdxSpan cullSpan{};
					if (m_dynBufStats.empty() || !TryPromoteDynIndexedDraw(buf, cmdOff, c, repExecIdx, cullSpan))
						MarkIndexedBuffersNotPromoted(buf, c, repExecIdx);
				}
				break;
			}
			if (c.primType == D3DPT_TRIANGLEFAN && c.fanArenaOff != FrameCmdBuffer::kInvalidArenaOff && c.fanIdxBytes > 0) {
				if (m_hudCapturing) m_hudLayers[m_hudCaptureIdx].tileMask = 0xFFFFFFFFu;
				++passDrawCnt;
				++fanExpCnt;
				uint32_t fanBaseV = 0u, startI = 0u, fanVbStr = 0u;
				uint8_t fanUseUpVb = 0u;
				if (!isReplay || !FindUpSpan(cmdOff, fanBaseV, startI, nullptr, nullptr, &fanUseUpVb, &fanVbStr)) {
					if (m_recordingReplayCl) { AbortReplayCl("fanIdx"); break; }
					UploadUpIndices(buf.ArenaPtr(c.fanArenaOff), c.fanIdxBytes, m_ibFmt, startI);
					if (!isReplay && !keepReplay) {
						if (TryPromoteIndexedFanVb(buf, c, repExecIdx, fanBaseV, fanVbStr)) fanUseUpVb = 1u;
						if (m_upCacheValid) m_upCache.push_back({ cmdOff, fanBaseV, startI, 0xFFFFFFFFu, UINT32_MAX, fanVbStr, fanUseUpVb });
					}
				}
				profPassthrough();
				BindPipelineForDraw(isReplay, cmdOff, c.primType, c.primCount);
				if (m_recordingReplayCl && m_clAbort) break;
				const INT drawBv = fanUseUpVb ? static_cast<INT>(fanBaseV) : c.baseVertex;
				if (dumping) DumpDrawState("DrawIdxFan", c.primType, c.primCount, drawBv, startI, liveViewOverride != nullptr);
				if (m_prepSkipDraw && m_curRtv == effectiveMainRtv) break;
				if (fanUseUpVb) {
					const UINT off0 = 0u;
					BindIaDrawState(&m_upVb, &fanVbStr, &off0, 1u, m_upIb, m_ibFmt, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
				} else {
					BindIaDrawState(m_streams, m_streamStr, m_streamOff, 4u, m_upIb, m_ibFmt, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
				}
				m_ctx->DrawIndexed(c.primCount * 3u, startI, drawBv);
				break;
			}
			if (!m_ib) break;
			if (isReplay) {
				if (const DynIdxSpan *di = FindDynIdxSpan(cmdOff)) {
					if (m_hudCapturing) m_hudLayers[m_hudCaptureIdx].tileMask |= di->tileMask;
					++passDrawCnt;
					profPassthrough();
					BindPipelineForDraw(true, cmdOff, c.primType, c.primCount);
					if (m_recordingReplayCl && m_clAbort) break;
					if (dumping) DumpDrawState("DrawIdxProm", c.primType, c.primCount, di->drawBaseV, di->startIdx, liveViewOverride != nullptr);
					if (di->tagBaseIdx != UINT32_MAX && di->useUpVb) {
						const UINT str = di->stride, off = static_cast<UINT>(di->drawBaseV + static_cast<INT>(c.minVertex)) * di->stride;
						BindIaDrawState(&m_upVb, &str, &off, 1u, di->useUpIb ? m_upIb : m_ib, di->useUpIb ? di->ibFmt : m_ibFmt, MapTopology(c.primType));
						BindW2dTagVb(di->tagBaseIdx); m_ctx->DrawIndexed(PrimToVertCountHelper(c.primType, c.primCount), di->startIdx, -static_cast<INT>(c.minVertex)); UnbindW2dTagVb();
					} else { BindPromotedIndexedIa(*di, MapTopology(c.primType)); m_ctx->DrawIndexed(PrimToVertCountHelper(c.primType, c.primCount), di->startIdx, di->drawBaseV); }
					break;
				}
			} else if (!keepReplay && !m_dynBufStats.empty()) {
				DynIdxSpan span{};
				if (TryPromoteDynIndexedDraw(buf, cmdOff, c, repExecIdx, span)) {
					++passDrawCnt;
					profPassthrough();
					BindPipelineForDraw(false, cmdOff, c.primType, c.primCount);
					if (dumping) DumpDrawState("DrawIdxProm", c.primType, c.primCount, span.drawBaseV, span.startIdx, liveViewOverride != nullptr);
					if (m_prepSkipDraw && m_curRtv == effectiveMainRtv) break;
					if (span.tagBaseIdx != UINT32_MAX && span.useUpVb && liveViewOverride) {
						const UINT str = span.stride, off = static_cast<UINT>(span.drawBaseV + static_cast<INT>(c.minVertex)) * span.stride;
						BindIaDrawState(&m_upVb, &str, &off, 1u, span.useUpIb ? m_upIb : m_ib, span.useUpIb ? span.ibFmt : m_ibFmt, MapTopology(c.primType));
						BindW2dTagVb(span.tagBaseIdx); m_ctx->DrawIndexed(PrimToVertCountHelper(c.primType, c.primCount), span.startIdx, -static_cast<INT>(c.minVertex)); UnbindW2dTagVb();
					} else { BindPromotedIndexedIa(span, MapTopology(c.primType)); m_ctx->DrawIndexed(PrimToVertCountHelper(c.primType, c.primCount), span.startIdx, span.drawBaseV); }
					break;
				}
			}
			if (m_hudCapturing) m_hudLayers[m_hudCaptureIdx].tileMask = 0xFFFFFFFFu;
			++passDrawCnt;
			profPassthrough(c.primType == D3DPT_TRIANGLESTRIP);
			BindPipelineForDraw(isReplay, cmdOff, c.primType, c.primCount);
			if (m_recordingReplayCl && m_clAbort) break;
			if (dumping) DumpDrawState("DrawIndexed", c.primType, c.primCount, c.baseVertex, c.startIndex, liveViewOverride != nullptr);
			if (m_prepSkipDraw && m_curRtv == effectiveMainRtv) break;
			BindIaDrawState(m_streams, m_streamStr, m_streamOff, 4u, m_ib, m_ibFmt, MapTopology(c.primType));
			m_ctx->DrawIndexed(PrimToVertCountHelper(c.primType, c.primCount), c.startIndex, c.baseVertex);
			break;
		}
		case CmdOp::DrawUP: {
			flushSimDynPrimBatch();
			m_canCoalesceDynPrim = false;
			if (skipDraw) break;
			if (m_curRtv == activeMainRtv) mainCopiedToSrc = false;
			const auto &c = *static_cast<const CmdDrawUP *>(pay);
			++passDrawCnt;
			const uint8_t *vsrc = buf.ArenaPtr(c.arenaOff);
			uint32_t baseV = 0, dummyI = 0, tileMask = 0xFFFFFFFFu, tagBase = UINT32_MAX;
			if (!isReplay || !FindUpSpan(cmdOff, baseV, dummyI, &tileMask, &tagBase)) {
				if (m_recordingReplayCl) { AbortReplayCl("drawUP"); break; }
				UploadUpVerts(vsrc, c.vertBytes, c.stride, baseV);
				tileMask = m_hasHudSpans
					? ComputeRhwTileMask(vsrc, PrimToVertCountHelper(c.primType, c.primCount), c.stride, c.primType, IsRhwPosAtZero(m_vdecl, m_fvf), m_curRtW, m_curRtH)
					: 0xFFFFFFFFu;
				if (!isReplay && !keepReplay && m_upCacheValid) {
					TryTagW2dNonIndexed(vsrc, c.vertBytes, c.stride, c.primType, c.primCount, 0u, tagBase);
					m_upCache.push_back({ cmdOff, baseV, 0u, tileMask, tagBase });
				}
			}
			if (m_hudCapturing) m_hudLayers[m_hudCaptureIdx].tileMask |= tileMask;
			profPassthrough(); BindPipelineForDraw(isReplay, cmdOff, c.primType, c.primCount);
			if (m_recordingReplayCl && m_clAbort) break;
			if (dumping) DumpDrawState("DrawUP", c.primType, c.primCount, static_cast<int32_t>(baseV), 0u, liveViewOverride != nullptr);
			if (m_prepSkipDraw && m_curRtv == effectiveMainRtv) break;
			const bool w2d = (liveViewOverride != nullptr && tagBase != UINT32_MAX);
			UINT str = c.stride, off = w2d ? (baseV * c.stride) : 0u;
			if (w2d) BindW2dTagVb(tagBase);
			if (c.primType == D3DPT_TRIANGLEFAN && m_fanIb) {
				++fanExpCnt; const uint32_t tris = (std::min)(c.primCount, kMaxFanTris);
				BindIaDrawState(&m_upVb, &str, &off, 1u, m_fanIb, DXGI_FORMAT_R16_UINT, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
				m_ctx->DrawIndexed(tris * 3u, 0, w2d ? 0 : static_cast<INT>(baseV));
			} else {
				BindIaDrawState(&m_upVb, &str, &off, 1u, nullptr, DXGI_FORMAT_UNKNOWN, MapTopology(c.primType));
				m_ctx->Draw(PrimToVertCountHelper(c.primType, c.primCount), w2d ? 0u : baseV);
			}
			if (w2d) UnbindW2dTagVb();
			break;
		}
		case CmdOp::DrawIndexedUP: {
			flushSimDynPrimBatch();
			m_canCoalesceDynPrim = false;
			if (skipDraw) break;
			if (m_curRtv == activeMainRtv) mainCopiedToSrc = false;
			const auto &c = *static_cast<const CmdDrawIndexedUP *>(pay);
			++passDrawCnt;
			uint32_t baseV = 0, startI = 0, tileMask = 0xFFFFFFFFu, tagBase = UINT32_MAX;
			const bool cachedUp = isReplay && FindUpSpan(cmdOff, baseV, startI, &tileMask, &tagBase);
			const uint8_t *vSrc = buf.ArenaPtr(c.vertArenaOff);
			const uint8_t *iSrc = buf.ArenaPtr(c.idxArenaOff);
			if (!cachedUp) {
				if (m_recordingReplayCl) { AbortReplayCl("drawIdxUP"); break; }
				UploadUpVerts(vSrc, c.vertBytes, c.stride, baseV);
				tileMask = m_hasHudSpans
					? ComputeRhwIndexedTileMask(vSrc, c.vertBytes, c.stride, c.minVertexIndex, c.numVertices, iSrc, c.idxBytes, c.idxFmt, c.primType, c.primCount, IsRhwPosAtZero(m_vdecl, m_fvf), m_curRtW, m_curRtH)
					: 0xFFFFFFFFu;
				if (!isReplay && !keepReplay && m_upCacheValid)
					TryTagW2dIndexed(vSrc, c.vertBytes, c.stride, iSrc, c.idxBytes, c.idxFmt, c.primType, c.primCount, 0, c.minVertexIndex, c.numVertices, 0u, tagBase);
			}
			if (m_hudCapturing) m_hudLayers[m_hudCaptureIdx].tileMask |= tileMask;
			const uint32_t rebaseSub = (m_isVirtualGpu && c.minVertexIndex > 0u) ? c.minVertexIndex : 0u;
			const bool w2d = (liveViewOverride != nullptr && tagBase != UINT32_MAX);
			const INT drawBaseV = w2d ? (rebaseSub ? 0 : -static_cast<INT>(c.minVertexIndex))
			                          : (rebaseSub ? static_cast<INT>(baseV) : (static_cast<INT>(baseV) - static_cast<INT>(c.minVertexIndex)));
			UINT str = c.stride, off = w2d ? (baseV * c.stride) : 0u;
			if (c.primType == D3DPT_TRIANGLEFAN && iSrc && c.primCount > 0) {
				++fanExpCnt; const uint32_t tris = (std::min)(c.primCount, kMaxFanTris);
				if (!cachedUp) { UploadIndexedFanIndices(iSrc, tris, c.idxFmt, startI, rebaseSub); if (!isReplay && !keepReplay && m_upCacheValid) m_upCache.push_back({ cmdOff, baseV, startI, tileMask, tagBase }); }
				profPassthrough(); BindPipelineForDraw(isReplay, cmdOff, c.primType, c.primCount);
				if (m_recordingReplayCl && m_clAbort) break;
				if (dumping) DumpDrawState("DrawIdxUPFan", c.primType, c.primCount, drawBaseV, startI, liveViewOverride != nullptr);
				if (m_prepSkipDraw && m_curRtv == effectiveMainRtv) break;
				BindIaDrawState(&m_upVb, &str, &off, 1u, m_upIb, c.idxFmt, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
				if (w2d) BindW2dTagVb(tagBase); m_ctx->DrawIndexed(tris * 3u, startI, drawBaseV); if (w2d) UnbindW2dTagVb();
			} else {
				if (!cachedUp) { UploadUpIndices(iSrc, c.idxBytes, c.idxFmt, startI, rebaseSub); if (!isReplay && !keepReplay && m_upCacheValid) m_upCache.push_back({ cmdOff, baseV, startI, tileMask, tagBase }); }
				profPassthrough(); BindPipelineForDraw(isReplay, cmdOff, c.primType, c.primCount);
				if (m_recordingReplayCl && m_clAbort) break;
				if (dumping) DumpDrawState("DrawIndexedUP", c.primType, c.primCount, drawBaseV, startI, liveViewOverride != nullptr);
				if (m_prepSkipDraw && m_curRtv == effectiveMainRtv) break;
				BindIaDrawState(&m_upVb, &str, &off, 1u, m_upIb, c.idxFmt, MapTopology(c.primType));
				if (w2d) BindW2dTagVb(tagBase); m_ctx->DrawIndexed(PrimToVertCountHelper(c.primType, c.primCount), startI, drawBaseV); if (w2d) UnbindW2dTagVb();
			}
			break;
		}
		case CmdOp::World2DAnchors: break;
		case CmdOp::SetPassthroughMotion:
			++m_nonRhwStateEpoch; m_dirtyFlags |= 0x0002u;
			ExecuteRetainedOp(hdr->op, pay, buf, isReplay, skipOffscreen, dumping, liveViewOverride, cmdOff);
			break;
		case CmdOp::RetainedUploadVerts: case CmdOp::RetainedUploadIndices:
		case CmdOp::RetainedUploadSkinnedVerts: case CmdOp::RetainedUploadSkinnedIndices:
		case CmdOp::RetainedUploadMotion: case CmdOp::SetPassthroughBounds:
		case CmdOp::RetainedEvictTex: case CmdOp::RetainedTrimPools:
			if (profExec) { QueryPerformanceCounter(&exOp0); ++cRetUp; }
			ExecuteRetainedOp(hdr->op, pay, buf, isReplay, skipOffscreen, dumping, liveViewOverride, cmdOff);
			if (profExec) { QueryPerformanceCounter(&exOp1); qRetUp += static_cast<uint64_t>(exOp1.QuadPart - exOp0.QuadPart); }
			break;
		case CmdOp::SetRadarTransform:
			m_vsFrameRhwDirty = true;
			[[fallthrough]];
		case CmdOp::RetainedBatch: case CmdOp::RetainedSkinnedBatch:
		case CmdOp::RetainedIm3DBatch: case CmdOp::WorldTextBatch:
			flushSimDynPrimBatch(); m_canCoalesceDynPrim = false; if (m_curRtv == activeMainRtv) mainCopiedToSrc = false;
			if (m_dsvBoundRo) {
				ID3D11ShaderResourceView *nullSrvs[8] = {}; m_ctx->PSSetShaderResources(0, 8, nullSrvs); memset(m_boundTex, 0, sizeof(m_boundTex));
				m_ctx->OMSetRenderTargets(m_curRtv ? 1u : 0u, m_curRtv ? &m_curRtv : nullptr, m_curDsv); m_dsvBoundRo = false; m_dirtyFlags |= 0x0100u;
			}
			if (m_gpuProfActive)
				SwitchGpuProfBucket(hdr->op == CmdOp::RetainedSkinnedBatch ? GpuProfBucket::Skin : GpuProfBucket::Ret);
			if (profExec) QueryPerformanceCounter(&exOp0);
			ExecuteRetainedOp(hdr->op, pay, buf, isReplay, skipOffscreen, dumping, liveViewOverride, cmdOff);
			if (profExec) {
				QueryPerformanceCounter(&exOp1);
				const uint64_t dq = static_cast<uint64_t>(exOp1.QuadPart - exOp0.QuadPart);
				if (hdr->op == CmdOp::RetainedBatch) qRetR += dq;
				else if (hdr->op == CmdOp::RetainedSkinnedBatch) qRetS += dq;
				else if (hdr->op == CmdOp::RetainedIm3DBatch) qRetI += dq;
				else qRetW += dq;
			}
			break;
		}
		if (m_recordingReplayCl && m_clAbort) break;
		if (!m_prepSkipDraw && g_cfg.ambientOcclusion > 0u && mtInfo.has3dAoWorld && cmdOff == mtInfo.last3dAoCmdOff && m_curRtv == effectiveMainRtv && m_curDsSrv) {
			flushSimDynPrimBatch(); mainCopiedToSrc = false;
			if (m_gpuProfActive) SwitchGpuProfBucket(GpuProfBucket::Off);
			bool hbaoUsed = false, hbaoAbort = false;
			m_hbao.Apply(m_ctx, m_curRtv, m_curDsv, m_curDsSrv, m_vp, m_curRtW, m_curRtH, mtInfo.last3dProj,
			             liveViewOverride ? m_replayProjScale : 1.0f, g_cfg.ambientOcclusion, mtInfo.last3dFogEnd,
			             m_recordingReplayCl, m_recordingReplayCl ? &hbaoUsed : nullptr,
			             m_recordingReplayCl ? &hbaoAbort : nullptr, dumping && !isReplay);
			if (m_recordingReplayCl) {
				if (hbaoAbort) { AbortReplayCl("hbao"); break; }
				if (hbaoUsed)  m_clUsesHbao = true;
			}
			InvalidateBindCache();
		}
		p += hdr->size;
	}
	if (wantRecordCl) {
		const bool clOk = FinishReplayClRecordCtx(buf, mtInfo, savedImmCtx, savedImmCtx1, effectiveMainRtv, directToBb,
		                                          msaa2dActive, liveViewOverride, projScale, radarDYaw, passDrawCnt,
		                                          hudSavedDraws, anyRepHudCache);
		if (m_curRtRes) { m_curRtRes->Release(); m_curRtRes = nullptr; }
		m_curRtv = nullptr;
		if (mainColorRes) mainColorRes->Release();
		if (IsDebugSessionActive())
			DebugSessionRecordExecInfo({ buf.FrameSeq(), mtInfo.hudSpanCount, passDrawCnt, m_curRtW, m_curRtH, { mtInfo.cfFold.kRgb[0], mtInfo.cfFold.kRgb[1], mtInfo.cfFold.kRgb[2] }, mtInfo.cfFold.valid ? (useInShaderCf ? 2u : 1u) : 0u, true, mtInfo.cfFold.valid, mtInfo.cfFold.inShaderOk, useInShaderCf, directToBb, effReusesOff, effBindsMain2, mtInfo.overwritesMainFirst, true, clOk, !clOk, m_clAbortReason });
		if (m_activeCfMulOn) ApplyActiveCfMul(false, mtInfo.cfFold);
		m_preserveReplayActive = false; m_inReplayExec = false;
		m_replayLiveView = nullptr; m_execMainRtv = nullptr;
		if (clOk) return directToBb;
		return Execute(buf, true, liveViewOverride, mainRtv, overrideMainRtv, overrideMainTex,
		               subTickAlpha, preserveReplay, projScale, radarDYaw, false, willPinReplay);
	}
	flushSimDynPrimBatch(); if (!isReplay && !keepReplay) FlushShadowCbRing();
	if (m_prepSkipDraw) { if (m_retainedReady) { m_retained.FlushPrepSkipUploads(); m_retained.SetPrepSkipDraw(false); } InvalidateBindCache(); m_prepSkipDraw = false; }
	if (m_hudCapturing) EndHudCaptureAndComposite(m_hudCaptureIdx, activeMainRtv, mtInfo.hudSpans[m_hudCaptureIdx].isTailOfFrame);
	if (!keepReplay) EndGpuProfFrame();
	if (!isReplay) {
		if (passDrawCnt) Diag().passthroughDraws.fetch_add(passDrawCnt, std::memory_order_relaxed);
		if (fanExpCnt)   Diag().fanExpand.fetch_add(fanExpCnt, std::memory_order_relaxed);
	} else {
		++m_replayClSeqCount;
		if (!anyRepHudCapture && ((m_repDiagCounter++ & 127u) == 0u)) {
			const uint8_t cfMode = mtInfo.cfFold.valid ? (useInShaderCf ? 2u : 1u) : 0u;
			PublishReplayExecDiag(passDrawCnt, hudSavedDraws, directToBb, cfMode, anyRepHudCache, false);
		}
	}
	if (keepReplay) {
		CapturePodState(m_simEndPod); m_needBindReset = true;
	} else if (!isReplay) {
		if (m_cachedMtInfo.smallOffReuseOk && m_smallOffEvCnt == 0u) m_cachedMtInfo.smallOffReuseOk = false;
		CapturePodState(m_simEndPod); m_hasSimPod = true;
	}
	if (msaa2dActive) m_lastResolvedMainSrv = m_msaa2dSrv;
	if (directToBb || msaa2dActive) {
		if (m_curRtRes) { m_curRtRes->Release(); m_curRtRes = nullptr; }
		m_curRtv = nullptr;
	}
	if (mainColorRes) mainColorRes->Release();
	if (IsDebugSessionActive() && !keepReplay)
		DebugSessionRecordExecInfo({ buf.FrameSeq(), mtInfo.hudSpanCount, passDrawCnt, m_curRtW, m_curRtH, { mtInfo.cfFold.kRgb[0], mtInfo.cfFold.kRgb[1], mtInfo.cfFold.kRgb[2] }, mtInfo.cfFold.valid ? (useInShaderCf ? 2u : 1u) : 0u, isReplay, mtInfo.cfFold.valid, mtInfo.cfFold.inShaderOk, useInShaderCf, directToBb, effReusesOff, effBindsMain2, mtInfo.overwritesMainFirst, false, false, false });
	if (m_activeCfMulOn) ApplyActiveCfMul(false, mtInfo.cfFold);
	m_preserveReplayActive = false; m_inReplayExec = false;
	m_replayLiveView = nullptr; m_execMainRtv = nullptr;
	if (dumping) DebugDumpEndRenderExec();
	if (profExec) {
		LARGE_INTEGER exT1{}, fq{};
		QueryPerformanceCounter(&exT1);
		QueryPerformanceFrequency(&fq);
		if (fq.QuadPart > 0) {
			const double inv = 1000.0 / static_cast<double>(fq.QuadPart), tot = static_cast<double>(exT1.QuadPart - exT0.QuadPart) * inv;
			if (tot >= 5.0) {
				const double mUb = static_cast<double>(qUpBuf) * inv, mUt = static_cast<double>(qUpTex) * inv;
				const double mRu = static_cast<double>(qRetUp) * inv, mRd = static_cast<double>(qRetR + qRetS + qRetI + qRetW) * inv;
				if (IsDebugSessionActive()) DebugSessionRecordExecSlow(buf.FrameSeq(), isReplay, static_cast<float>(tot), static_cast<float>(mUb), cUpBuf, static_cast<float>(mUt), cUpTex, static_cast<float>(mRu), cRetUp, static_cast<float>(qRetR * inv), static_cast<float>(qRetS * inv), static_cast<float>(qRetI * inv), static_cast<float>(qRetW * inv), passDrawCnt, static_cast<uint32_t>(buf.ArenaBytes() / 1024u));
				static DWORD s_lastSlowLogMs = 0; const DWORD nowMs = GetTickCount();
				if (tot >= 8.0 && nowMs - s_lastSlowLogMs >= 1000u) {
					s_lastSlowLogMs = nowMs;
					LogInfo("EXEC_SLOW: total=%.1fms upBuf=%.1fms(%u) upTex=%.1fms(%u) retUp=%.1fms(%u) retDr=%.1fms(r=%.1f s=%.1f i=%.1f w=%.1f) other=%.1fms arena=%zuKB",
					        tot, mUb, cUpBuf, mUt, cUpTex, mRu, cRetUp, mRd, qRetR * inv, qRetS * inv, qRetI * inv, qRetW * inv, tot - (mUb + mUt + mRu + mRd), buf.ArenaBytes() / 1024u);
				}
			}
		}
	}
	return directToBb;
}

} // namespace mc::gfx
