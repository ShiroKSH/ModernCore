// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_cmd_stream.h"
#include "../core/config.h"
#include "../core/debug_diag.h"
#include "../core/debug_session.h"

#include <algorithm>
#include <math.h>
#include <string.h>

namespace mc::gfx {

namespace {

bool IsPerspective3DProjLocal(const D3DMATRIX &p)
{
	return fabsf(p._34) > 0.5f && fabsf(p._44) < 0.5f;
}

void PatchEnvView(RetainedFrameEnv &env, const D3DMATRIX *liveViewOverride, float projScale)
{
	if (!liveViewOverride || !IsPerspective3DProjLocal(env.proj)) return;
	env.view = *liveViewOverride;
	if (fabsf(projScale - 1.0f) > 1e-4f) {
		env.proj._11 *= projScale;
		env.proj._22 *= projScale;
	}
	const D3DMATRIX &v = *liveViewOverride;
	env.camPos[0] = -(v._41 * v._11 + v._42 * v._12 + v._43 * v._13);
	env.camPos[1] = -(v._41 * v._21 + v._42 * v._22 + v._43 * v._23);
	env.camPos[2] = -(v._41 * v._31 + v._42 * v._32 + v._43 * v._33);
}

} // namespace

bool D3D11Executor::ExecuteRetainedOp(CmdOp op, const void *pay, const FrameCmdBuffer &buf,
                                      bool isReplay, bool skipOffscreen, bool dumping,
                                      const D3DMATRIX *liveViewOverride, uint32_t cmdOff)
{
	switch (op) {
	case CmdOp::RetainedUploadVerts: {
		if (isReplay) return true;
		const auto &c = *static_cast<const CmdRetainedUploadVerts *>(pay);
		if (m_retainedReady) {
			m_retained.UploadMeshVerts(c.baseVert,
				reinterpret_cast<const CanonicalRigidVertex *>(buf.ArenaPtr(c.arenaOff)), c.vertCount);
		}
		return true;
	}
	case CmdOp::RetainedUploadIndices: {
		if (isReplay) return true;
		const auto &c = *static_cast<const CmdRetainedUploadIndices *>(pay);
		if (m_retainedReady) {
			m_retained.UploadMeshIndices(c.startIdx,
				reinterpret_cast<const uint32_t *>(buf.ArenaPtr(c.arenaOff)), c.indexCount);
		}
		return true;
	}
	case CmdOp::RetainedUploadSkinnedVerts: {
		if (isReplay) return true;
		const auto &c = *static_cast<const CmdRetainedUploadVerts *>(pay);
		if (m_retainedReady) {
			m_retained.UploadSkinnedVerts(c.baseVert,
				reinterpret_cast<const CanonicalSkinnedVertex *>(buf.ArenaPtr(c.arenaOff)), c.vertCount);
		}
		return true;
	}
	case CmdOp::RetainedUploadSkinnedIndices: {
		if (isReplay) return true;
		const auto &c = *static_cast<const CmdRetainedUploadIndices *>(pay);
		if (m_retainedReady) {
			m_retained.UploadSkinnedIndices(c.startIdx,
				reinterpret_cast<const uint32_t *>(buf.ArenaPtr(c.arenaOff)), c.indexCount);
		}
		return true;
	}
	case CmdOp::RetainedUploadMotion: {
		if (isReplay || m_preserveReplayActive) return true;
		const auto &c = *static_cast<const CmdRetainedUploadMotion *>(pay);
		if (m_retainedReady && c.count > 0) {
			m_retained.UploadMotionDeltas(
				reinterpret_cast<const GpuMotionDelta *>(buf.ArenaPtr(c.deltaArenaOff)), c.count);
		}
		return true;
	}
	case CmdOp::SetPassthroughMotion: {
		const auto &c = *static_cast<const CmdSetPassthroughMotion *>(pay);
		if (m_curPassthroughMotionId != c.motionId) {
			m_curPassthroughMotionId = c.motionId;
			m_dirtyFlags |= 0x0002u;
		}
		return true;
	}
	case CmdOp::SetPassthroughBounds: {
		const auto &c = *static_cast<const CmdSetPassthroughBounds *>(pay);
		m_passBoundFlags = c.valid;
		if ((m_passBoundFlags & kPassBoundValid) != 0u)
			memcpy(m_passBoundSphere, c.sphere, sizeof(m_passBoundSphere));
		return true;
	}
	case CmdOp::RetainedBatch: {
		if (skipOffscreen) return true;
		const auto &c = *static_cast<const CmdRetainedBatch *>(pay);
		if (m_retainedReady && c.itemCount > 0) {
			if (m_preserveReplayActive) InvalidateReplayCl();
			if (!isReplay) Diag().retainedDraws.fetch_add(c.itemCount, std::memory_order_relaxed);
			if (dumping) DebugDumpLine("  RetainedBatch items=%u liveCam=%d fog=(%.2f,%.2f,%.2f %.1f..%.1f)",
				c.itemCount, liveViewOverride ? 1 : 0, c.env.fogColor[0], c.env.fogColor[1], c.env.fogColor[2], c.env.fogStart, c.env.fogEnd);
			RetainedFrameEnv env = c.env;
			m_retained.SetNextBatchRawEnv(c.env, liveViewOverride != nullptr);
			if (liveViewOverride) PatchEnvView(env, liveViewOverride, m_replayProjScale);
			m_retained.ExecuteBatch(env,
				buf.RetainedDrawsAt(c.itemArenaOff),
				c.itemCount, m_curRtv, m_curDsv, m_curDsSrv, isReplay, cmdOff);
			if (!m_prepSkipDraw) InvalidateAfterRetained();
		}
		return true;
	}
	case CmdOp::RetainedSkinnedBatch: {
		if (skipOffscreen) return true;
		const auto &c = *static_cast<const CmdRetainedSkinnedBatch *>(pay);
		if (m_retainedReady && c.itemCount > 0 && c.boneFloat4Count > 0) {
			if (m_preserveReplayActive) InvalidateReplayCl();
			if (!isReplay) Diag().retainedDraws.fetch_add(c.itemCount, std::memory_order_relaxed);
			if (dumping) DebugDumpLine("  RetainedSkinned items=%u bones4=%u liveCam=%d", c.itemCount, c.boneFloat4Count, liveViewOverride ? 1 : 0);
			RetainedFrameEnv env = c.env;
			m_retained.SetNextBatchRawEnv(c.env, liveViewOverride != nullptr);
			if (liveViewOverride) PatchEnvView(env, liveViewOverride, m_replayProjScale);
			m_retained.ExecuteSkinnedBatch(env,
				reinterpret_cast<const SkinnedDrawSubmit *>(buf.ArenaPtr(c.itemArenaOff)),
				c.itemCount,
				reinterpret_cast<const float *>(buf.ArenaPtr(c.boneArenaOff)),
				c.boneFloat4Count, isReplay, cmdOff);
			if (!m_prepSkipDraw) InvalidateAfterRetained();
		}
		return true;
	}
	case CmdOp::RetainedIm3DBatch: {
		if (skipOffscreen) return true;
		const auto &c = *static_cast<const CmdRetainedIm3DBatch *>(pay);
		if (m_retainedReady && c.drawCount > 0) {
			if (m_preserveReplayActive) InvalidateReplayCl();
			if (!isReplay) Diag().retainedDraws.fetch_add(c.drawCount, std::memory_order_relaxed);
			const auto *imVerts = reinterpret_cast<const WorldIm3DVertex *>(buf.ArenaPtr(c.vertArenaOff));
			const auto *imIdx   = reinterpret_cast<const uint32_t *>(buf.ArenaPtr(c.idxArenaOff));
			const auto *imDraws = reinterpret_cast<const Im3DDrawSubmit *>(buf.ArenaPtr(c.drawArenaOff));
			if (dumping) {
				DebugDumpLine("  RetainedIm3D draws=%u verts=%u idx=%u fog=(%.2f,%.2f,%.2f %.1f..%.1f)",
				              c.drawCount, c.vertCount, c.idxCount,
				              c.env.fogColor[0], c.env.fogColor[1], c.env.fogColor[2], c.env.fogStart, c.env.fogEnd);
				for (uint32_t di = 0; di < c.drawCount && di < 16u && imDraws; ++di) {
					const auto &d = imDraws[di];
					uint32_t col0 = 0;
					if (imVerts && imIdx && d.startIndex < c.idxCount && imIdx[d.startIndex] < c.vertCount)
						col0 = imVerts[imIdx[d.startIndex]].bgra;
					DebugDumpLine("    Im3D[%u] idx=%u+%u fl=0x%X AB=(%u:%u,%u) Z=(%u,%u,%u) cull=%u srv=%p col0=0x%08X",
					              di, d.startIndex, d.indexCount, d.flags, d.alphaBlend, d.srcBlend, d.dstBlend,
					              d.zEnable, d.zWrite, d.zFunc, d.cullMode, static_cast<void *>(d.srv), col0);
				}
			}
			const Im3DDrawSubmit *effDraws = imDraws;
			std::vector<Im3DDrawSubmit> patchedImDraws;
			if (!isReplay && m_smallOffEvCnt > 0u && imDraws) {
				for (uint32_t di = 0; di < c.drawCount; ++di) {
					if (!imDraws[di].srv) continue;
					ID3D11Resource *sRes = nullptr;
					imDraws[di].srv->GetResource(&sRes);
					if (!sRes) continue;
					ID3D11ShaderResourceView *repSrv = nullptr;
					for (int ei = static_cast<int>(m_smallOffEvCnt) - 1; ei >= 0; --ei) {
						if (m_smallOffEvs[ei].cmdOff <= cmdOff && m_smallOffEvs[ei].origRes == sRes) {
							repSrv = m_smallOffEvs[ei].snapSrv;
							break;
						}
					}
					sRes->Release();
					if (repSrv && repSrv != imDraws[di].srv) {
						if (patchedImDraws.empty()) patchedImDraws.assign(imDraws, imDraws + c.drawCount);
						patchedImDraws[di].srv = repSrv;
					}
				}
				if (!patchedImDraws.empty()) effDraws = patchedImDraws.data();
			}
			RetainedFrameEnv env = c.env;
			m_retained.SetNextBatchRawEnv(c.env, liveViewOverride != nullptr);
			if (liveViewOverride) PatchEnvView(env, liveViewOverride, m_replayProjScale);
			m_retained.ExecuteIm3DBatch(env, imVerts, c.vertCount, imIdx, c.idxCount, effDraws, c.drawCount, isReplay, cmdOff);
			if (!m_prepSkipDraw) InvalidateAfterRetained();
		}
		return true;
	}
	case CmdOp::RetainedEvictTex: {
		if (isReplay) return true;
		const auto &c = *static_cast<const CmdRetainedEvictTex *>(pay);
		if (m_retainedReady) {
			if (m_preserveReplayActive) {
				m_retained.DeferEvictTexture(c.texKey);
			} else {
				const uint32_t ep0 = m_retained.PoolEpoch();
				m_retained.EvictTexture(c.texKey);
				if (m_retained.PoolEpoch() != ep0) InvalidateReplayCl();
			}
		}
		return true;
	}
	case CmdOp::RetainedTrimPools: {
		if (!isReplay) {
			if (m_preserveReplayActive) {
				if (m_retainedReady) m_retained.DeferTrimPools();
			} else {
				if (m_retainedReady) {
					const uint32_t ep0 = m_retained.PoolEpoch();
					m_retained.TrimPools();
					if (m_retained.PoolEpoch() != ep0) InvalidateReplayCl();
				}
				if (g_cfg.ambientOcclusion == 0u) m_hbao.ReleaseRuntimeTargets();
				ReleaseSimColorSnapshots();
				if (m_ctx) m_ctx->Flush();
			}
		}
		return true;
	}
	case CmdOp::WorldTextBatch: {
		if (skipOffscreen || (m_prepSkipDraw && m_curRtv == m_execMainRtv)) return true;
		const auto &c = *static_cast<const CmdWorldTextBatch *>(pay);
		if (c.anchorCount > 0 && m_curRtv && m_vp.Width > 0 && m_vp.Height > 0) {
			if (m_preserveReplayActive) InvalidateReplayCl();
			if (dumping) DebugDumpLine("  WorldTextBatch anchors=%u liveCam=%d", c.anchorCount, m_replayLiveView ? 1 : 0);
			const D3DMATRIX &useView = m_replayLiveView ? *m_replayLiveView : c.view;
			D3DMATRIX useProj = c.proj;
			if (m_replayLiveView && fabsf(m_replayProjScale - 1.0f) > 1e-4f) {
				useProj._11 *= m_replayProjScale;
				useProj._22 *= m_replayProjScale;
			}
			m_ctx->OMSetRenderTargets(1, &m_curRtv, m_curDsv);
			D3D11_VIEWPORT dvp{ static_cast<float>(m_vp.X), static_cast<float>(m_vp.Y),
			                    static_cast<float>(m_vp.Width), static_cast<float>(m_vp.Height), 0.0f, 1.0f };
			m_ctx->RSSetViewports(1, &dvp);
			bool wtUsed = false, wtAbort = false;
			m_worldText.Draw(m_ctx, useView, useProj, m_vp.Width, m_vp.Height,
				reinterpret_cast<const WorldTextAnchor *>(buf.ArenaPtr(c.anchorArenaOff)), c.anchorCount,
				m_subTickBackAlpha, static_cast<uint64_t>(buf.FrameSeq()),
				m_recordingReplayCl, m_recordingReplayCl ? &wtUsed : nullptr,
				m_recordingReplayCl ? &wtAbort : nullptr);
			if (m_recordingReplayCl) {
				if (wtAbort) {
					AbortReplayCl("wtAbort");
				} else if (wtUsed) {
					if (m_clUsesWorldText && (m_clWtVpW != m_vp.Width || m_clWtVpH != m_vp.Height ||
					    m_clWtLiveView != (m_replayLiveView != nullptr) ||
					    memcmp(&m_clWtProj, &c.proj, sizeof(D3DMATRIX)) != 0 ||
					    (!m_clWtLiveView && memcmp(&m_clWtFallbackView, &c.view, sizeof(D3DMATRIX)) != 0))) {
						AbortReplayCl("wtMulti");
					} else {
						m_clUsesWorldText  = true;
						m_clWtProj         = c.proj;
						m_clWtFallbackView = c.view;
						m_clWtVpW          = m_vp.Width;
						m_clWtVpH          = m_vp.Height;
						m_clWtLiveView     = (m_replayLiveView != nullptr);
					}
				}
			}
			D3D11_VIEWPORT rvp{ static_cast<float>(m_vp.X), static_cast<float>(m_vp.Y),
			                    static_cast<float>(m_vp.Width), static_cast<float>(m_vp.Height), 1.0f - m_vp.MaxZ, 1.0f - m_vp.MinZ };
			m_ctx->RSSetViewports(1, &rvp);
			InvalidateBindCache();
		}
		return true;
	}
	case CmdOp::SetRadarTransform: {
		const auto &c = *static_cast<const CmdSetRadarTransform *>(pay);
		if (c.mode == 0x10u || c.mode == 0x11u) {
			m_w2dSuppress = (c.mode == 0x10u);
			return true;
		}
		m_radarCx   = c.cx;
		m_radarCy   = c.cy;
		m_radarRx   = (c.rx > 1.0f) ? c.rx : 1.0f;
		m_radarRy   = (c.ry > 1.0f) ? c.ry : 1.0f;
		m_radarMode = c.mode;
		if (m_recordingReplayCl && c.mode != 0u) {
			m_clHasRadar     = true;
			m_clRadarRotated = (m_replayLiveView != nullptr) && (fabsf(m_replayRadarDYaw) > 1e-4f);
		}
		m_dirtyFlags |= 0x0001u | 0x0400u; // 0x0001 = VS CB (radar transform), 0x0400 = RasterizerState (ScissorEnable)
		// Clip rotated map tiles (mode == 1) to exact radar bounds (always scissor during CL record so radar never invalidates CL).
		const bool wantScissor = (m_radarMode == 1u) && m_replayLiveView && (m_recordingReplayCl || fabsf(m_replayRadarDYaw) > 1e-4f);
		if (wantScissor) {
			LONG l = static_cast<LONG>(ceilf(m_radarCx - m_radarRx));
			LONG t = static_cast<LONG>(ceilf(m_radarCy - m_radarRy));
			LONG r = static_cast<LONG>(floorf(m_radarCx + m_radarRx));
			LONG b = static_cast<LONG>(floorf(m_radarCy + m_radarRy));
			const LONG vpL = static_cast<LONG>(m_vp.X);
			const LONG vpT = static_cast<LONG>(m_vp.Y);
			const LONG vpR = static_cast<LONG>(m_vp.X + m_vp.Width);
			const LONG vpB = static_cast<LONG>(m_vp.Y + m_vp.Height);
			if (l < vpL) l = vpL;
			if (t < vpT) t = vpT;
			if (r > vpR) r = vpR;
			if (b > vpB) b = vpB;
			if (m_rs[D3DRS_SCISSORTESTENABLE]) {
				if (l < m_scissor.left)   l = m_scissor.left;
				if (t < m_scissor.top)    t = m_scissor.top;
				if (r > m_scissor.right)  r = m_scissor.right;
				if (b > m_scissor.bottom) b = m_scissor.bottom;
			}
			D3D11_RECT rr{ l, t, (r > l) ? r : l, (b > t) ? b : t };
			m_ctx->RSSetScissorRects(1, &rr);
			m_radarScissorActive = true;
			m_boundScissorValid  = false;
		} else if (m_radarScissorActive) {
			D3D11_RECT dr{ m_scissor.left, m_scissor.top, m_scissor.right, m_scissor.bottom };
			m_ctx->RSSetScissorRects(1, &dr);
			m_radarScissorActive = false;
			m_boundScissorValid  = false;
		}
		return true;
	}
	default:
		return false;
	}
}

void D3D11Executor::FillRadarCb(float &outMode, float outCenter[4], float outTrig[4]) const
{
	if (m_radarMode != 0u && m_replayLiveView && fabsf(m_replayRadarDYaw) > 1e-4f) {
		outMode      = 1.0f;
		outCenter[0] = m_radarCx;
		outCenter[1] = m_radarCy;
		outCenter[2] = m_radarRx;
		outCenter[3] = m_radarRy;
		outTrig[0]   = cosf(m_replayRadarDYaw);
		outTrig[1]   = sinf(m_replayRadarDYaw);
		outTrig[2]   = 1.0f / m_radarRx;
		outTrig[3]   = 1.0f / m_radarRy;
	} else {
		outMode = 0.0f;
		outCenter[0] = outCenter[1] = outCenter[2] = outCenter[3] = 0.0f;
		outTrig[0]   = 1.0f; outTrig[1] = 0.0f; outTrig[2] = 1.0f; outTrig[3] = 1.0f;
	}
}

// Never Replay-cull passthrough draws using DFF morphTarget[0].boundingSphere / RwFrameGetLtm: custom CRMP/mod
// buildings & weapons routinely have offset/uncalibrated DFF spheres that disagree with .col / D3DTS_WORLD and
// trigger Sim-on/Replay-off strobing (GTA CRenderer already frustum-culls every entity on Sim via .col bounds).
bool D3D11Executor::IsPassthroughDrawCulled(bool)
{
	return false;
}

void D3D11Executor::InitGpuProfiler()
{
	if (!m_dev || m_isVirtualGpu) return;
	D3D11_QUERY_DESC dq{ D3D11_QUERY_TIMESTAMP_DISJOINT, 0 };
	D3D11_QUERY_DESC tq{ D3D11_QUERY_TIMESTAMP, 0 };
	for (uint32_t s = 0; s < kGpuProfSlots; ++s) {
		m_dev->CreateQuery(&dq, &m_gpuProf[s].disjoint);
		for (uint32_t k = 0; k <= kGpuProfMaxSpans; ++k)
			m_dev->CreateQuery(&tq, &m_gpuProf[s].ts[k]);
		m_gpuProf[s].spanCount = 0;
		m_gpuProf[s].pollAge   = 0;
		m_gpuProf[s].issued    = false;
	}
	for (int b = 0; b < 5; ++b)
		m_gpuProfMs[b].store(0.0f, std::memory_order_relaxed);
}

void D3D11Executor::ShutdownGpuProfiler()
{
	for (uint32_t s = 0; s < kGpuProfSlots; ++s) {
		if (m_gpuProf[s].disjoint) { m_gpuProf[s].disjoint->Release(); m_gpuProf[s].disjoint = nullptr; }
		for (uint32_t k = 0; k <= kGpuProfMaxSpans; ++k) {
			if (m_gpuProf[s].ts[k]) { m_gpuProf[s].ts[k]->Release(); m_gpuProf[s].ts[k] = nullptr; }
		}
		m_gpuProf[s].spanCount = 0;
		m_gpuProf[s].pollAge   = 0;
		m_gpuProf[s].issued    = false;
	}
}

void D3D11Executor::BeginGpuProfFrame(bool isReplay)
{
	m_gpuProfActive    = false;
	m_gpuProfCurBucket = static_cast<uint8_t>(GpuProfBucket::Count);
	if (isReplay || !m_ctx || m_isVirtualGpu) return;

	// Non-blocking poll of ALL issued slots oldest-first (retires 0-span / stale slots, retries S_FALSE).
	for (uint32_t off = 0; off < kGpuProfSlots; ++off) {
		auto &rs = m_gpuProf[(m_gpuProfWrite + off) % kGpuProfSlots];
		if (!rs.issued) continue;
		if (!rs.disjoint || rs.spanCount == 0u) {
			rs.issued  = false;
			rs.pollAge = 0;
			continue;
		}
		D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disj{};
		const HRESULT hrD = m_ctx->GetData(rs.disjoint, &disj, sizeof(disj), D3D11_ASYNC_GETDATA_DONOTFLUSH);
		if (hrD == S_FALSE) {
			if (++rs.pollAge > 60u) { rs.issued = false; rs.pollAge = 0; }
			continue;
		}
		if (FAILED(hrD) || disj.Disjoint || disj.Frequency == 0) {
			rs.issued  = false;
			rs.pollAge = 0;
			continue;
		}
		uint64_t tsVal[kGpuProfMaxSpans + 1u] = {};
		bool stillPending = false;
		bool failed = false;
		for (uint32_t k = 0; k <= rs.spanCount; ++k) {
			if (!rs.ts[k]) { failed = true; break; }
			const HRESULT hrT = m_ctx->GetData(rs.ts[k], &tsVal[k], sizeof(uint64_t), D3D11_ASYNC_GETDATA_DONOTFLUSH);
			if (hrT == S_FALSE) { stillPending = true; break; }
			if (FAILED(hrT))    { failed = true; break; }
		}
		if (stillPending) {
			if (++rs.pollAge > 60u) { rs.issued = false; rs.pollAge = 0; }
			continue;
		}
		if (!failed) {
			double sum[5] = {};
			const double scale = 1000.0 / static_cast<double>(disj.Frequency);
			for (uint32_t i = 0; i < rs.spanCount; ++i) {
				const uint8_t b = rs.bucket[i];
				if (b < 5u && tsVal[i + 1u] >= tsVal[i])
					sum[b] += static_cast<double>(tsVal[i + 1u] - tsVal[i]) * scale;
			}
			for (int b = 0; b < 5; ++b) {
				const float prev = m_gpuProfMs[b].load(std::memory_order_relaxed);
				const float cur  = static_cast<float>(sum[b]);
				m_gpuProfMs[b].store((prev <= 0.0f) ? cur : (prev * 0.8f + cur * 0.2f), std::memory_order_relaxed);
			}
		}
		rs.issued  = false;
		rs.pollAge = 0;
	}

	if (!(UiIsDebugHud() || IsDebugSessionActive()) || (++m_gpuProfTick % 60u) != 0u) return;
	auto &ws = m_gpuProf[m_gpuProfWrite];
	if (ws.issued || !ws.disjoint || !ws.ts[0]) return;
	ws.spanCount    = 0;
	ws.pollAge      = 0;
	m_gpuProfActive = true;
	m_ctx->Begin(ws.disjoint);
}

bool D3D11Executor::WantsGpuProfNextSim() const
{
	return (UiIsDebugHud() || IsDebugSessionActive()) && (((m_gpuProfTick + 1u) % 60u) == 0u);
}

void D3D11Executor::SwitchGpuProfBucket(GpuProfBucket next)
{
	if (!m_gpuProfActive) return;
	const uint8_t nb = static_cast<uint8_t>(next);
	if (nb == m_gpuProfCurBucket) return;
	auto &ws = m_gpuProf[m_gpuProfWrite];
	if (m_gpuProfCurBucket < 5u && ws.spanCount < kGpuProfMaxSpans && ws.ts[ws.spanCount + 1u]) {
		ws.bucket[ws.spanCount] = m_gpuProfCurBucket;
		++ws.spanCount;
		m_ctx->End(ws.ts[ws.spanCount]);
	} else if (m_gpuProfCurBucket >= 5u && ws.spanCount == 0u && ws.ts[0]) {
		m_ctx->End(ws.ts[0]);
	}
	m_gpuProfCurBucket = nb;
}

void D3D11Executor::EndGpuProfFrame()
{
	if (!m_gpuProfActive) return;
	auto &ws = m_gpuProf[m_gpuProfWrite];
	if (m_gpuProfCurBucket < 5u && ws.spanCount < kGpuProfMaxSpans && ws.ts[ws.spanCount + 1u]) {
		ws.bucket[ws.spanCount] = m_gpuProfCurBucket;
		++ws.spanCount;
		m_ctx->End(ws.ts[ws.spanCount]);
	}
	m_ctx->End(ws.disjoint);
	ws.issued          = (ws.spanCount > 0u);
	ws.pollAge         = 0;
	if (ws.issued)
		m_gpuProfWrite = (m_gpuProfWrite + 1u) % kGpuProfSlots;
	m_gpuProfActive    = false;
	m_gpuProfCurBucket = static_cast<uint8_t>(GpuProfBucket::Count);
}

void D3D11Executor::GetGpuBreakdownMs(float outMs[5]) const
{
	for (int b = 0; b < 5; ++b)
		outMs[b] = m_gpuProfMs[b].load(std::memory_order_relaxed);
}

void D3D11Executor::FlushShadowCbRing()
{
	if (!m_ctx) return;
	if (m_prepSkipDraw) {
		auto growUp = [&](ID3D11Buffer *&buf, uint32_t &gpuCap, uint32_t maxCap, uint32_t need, UINT bindFlag) -> bool {
			if (need <= gpuCap) return true;
			uint32_t nc = gpuCap ? gpuCap : 131072u;
			while (nc < need && nc < maxCap) nc <<= 1u;
			if (nc > maxCap) nc = maxCap;
			if (need > nc || !m_dev) return false;
			D3D11_BUFFER_DESC bd{ nc, D3D11_USAGE_DYNAMIC, bindFlag, D3D11_CPU_ACCESS_WRITE, 0, 0 };
			ID3D11Buffer *nb = nullptr;
			if (FAILED(m_dev->CreateBuffer(&bd, nullptr, &nb)) || !nb) return false;
			if (bindFlag == D3D11_BIND_VERTEX_BUFFER) { for (int i = 0; i < 4; ++i) if (m_boundVbs[i] == buf) m_boundVbs[i] = nullptr; }
			else if (bindFlag == D3D11_BIND_INDEX_BUFFER && m_boundIb == buf) m_boundIb = nullptr;
			if (buf) buf->Release();
			buf = nb; gpuCap = nc; InvalidateReplayCl();
			return true;
		};
		if (m_upVb && m_upVbOff > 0u && m_upVbOff <= m_upVbCpu.size() &&
		    growUp(m_upVb, m_upVbGpuCap, m_upVbCap, m_upVbOff, D3D11_BIND_VERTEX_BUFFER)) {
			SafeMapWriteBuf(m_ctx, m_upVb, D3D11_MAP_WRITE_DISCARD, 0u, m_upVbCpu.data(), m_upVbOff, "FlushUpVb");
		}
		if (m_upIb && m_upIbOff > 0u && m_upIbOff <= m_upIbCpu.size() &&
		    growUp(m_upIb, m_upIbGpuCap, m_upIbCap, m_upIbOff, D3D11_BIND_INDEX_BUFFER)) {
			SafeMapWriteBuf(m_ctx, m_upIb, D3D11_MAP_WRITE_DISCARD, 0u, m_upIbCpu.data(), m_upIbOff, "FlushUpIb");
		}
	}
	if ((!m_cbRingCpuShadow && !m_prepSkipDraw) || !m_cbReplayValid || !m_cbRing || m_cbRingOff == 0u)
		return;
	if ((m_cbRingCpuShadow || m_prepSkipDraw) && m_cbRingOff > m_cbRingGpuConsts) {
		uint32_t newConsts = m_cbRingGpuConsts ? m_cbRingGpuConsts : 16384u;
		while (newConsts < m_cbRingOff && newConsts < m_cbRingMaxConsts) newConsts <<= 1u;
		if (newConsts > m_cbRingMaxConsts) newConsts = m_cbRingMaxConsts;
		if (m_cbRingOff > newConsts || !m_dev) { m_cbReplayValid = false; return; }
		D3D11_BUFFER_DESC bd{ newConsts * 16u, D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0 };
		ID3D11Buffer *nb = nullptr;
		if (FAILED(m_dev->CreateBuffer(&bd, nullptr, &nb)) || !nb) { m_cbReplayValid = false; return; }
		m_cbRing->Release();
		m_cbRing = nb;
		m_cbRingGpuConsts = newConsts;
		InvalidateReplayCl();
	}
	if (!SafeMapWriteBuf(m_ctx, m_cbRing, D3D11_MAP_WRITE_DISCARD, 0u, m_cbRingCpu.data(), static_cast<size_t>(m_cbRingOff) * 16u, "FlushCbRing"))
		m_cbReplayValid = false;
}

void D3D11Executor::UploadUpVerts(const uint8_t *data, uint32_t bytes, uint32_t stride, uint32_t &outBaseVert)
{
	if (m_recordingReplayCl) { AbortReplayCl("upVb"); outBaseVert = 0; return; }
	if (!m_upVb || !data || bytes == 0 || stride == 0 || bytes > m_upVbCap) { outBaseVert = 0; return; }
	const bool shadowOnly = m_prepSkipDraw && (m_curRtv == m_execMainRtv);
	const uint32_t effCap = shadowOnly ? m_upVbCap : m_upVbGpuCap;
	uint32_t off = ((m_upVbOff + stride - 1u) / stride) * stride;
	D3D11_MAP mapType = D3D11_MAP_WRITE_NO_OVERWRITE;
	if (m_upVbNeedDiscard) { off = 0; mapType = D3D11_MAP_WRITE_DISCARD; m_upVbNeedDiscard = false; }
	if (off + bytes > effCap) {
		off = 0; mapType = D3D11_MAP_WRITE_DISCARD; m_upCacheValid = false; InvalidateReplayCl();
		if (!shadowOnly && m_upVbGpuCap < m_upVbCap && m_dev) {
			uint32_t nc = m_upVbGpuCap; while (nc < bytes && nc < m_upVbCap) nc <<= 1u;
			if (nc == m_upVbGpuCap && nc < m_upVbCap) nc <<= 1u;
			if (nc > m_upVbCap) nc = m_upVbCap;
			D3D11_BUFFER_DESC vbd{ nc, D3D11_USAGE_DYNAMIC, D3D11_BIND_VERTEX_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0 };
			ID3D11Buffer *nb = nullptr;
			if (SUCCEEDED(m_dev->CreateBuffer(&vbd, nullptr, &nb)) && nb) {
				for (int i = 0; i < 4; ++i) if (m_boundVbs[i] == m_upVb) m_boundVbs[i] = nullptr;
				m_upVb->Release(); m_upVb = nb; m_upVbGpuCap = nc;
			}
		}
	}
	if (m_prepSkipDraw) {
		if (m_upVbCpu.size() < off + bytes) m_upVbCpu.resize(off + bytes);
		memcpy(m_upVbCpu.data() + off, data, bytes);
	}
	if (!shadowOnly && off + bytes <= m_upVbGpuCap) {
		if (SafeMapWriteBuf(m_ctx, m_upVb, mapType, off, data, bytes, "UploadUpVerts") && m_inReplayExec)
			++m_curRepMapCnt;
	}
	outBaseVert = off / stride;
	m_upVbOff   = off + bytes;
}

void D3D11Executor::UploadUpIndices(const uint8_t *data, uint32_t bytes, DXGI_FORMAT fmt, uint32_t &outStartIdx, uint32_t rebaseSub)
{
	if (m_recordingReplayCl) { AbortReplayCl("upIb"); outStartIdx = 0; return; }
	if (!m_upIb || !data || bytes == 0 || bytes > m_upIbCap) { outStartIdx = 0; return; }
	const uint32_t elemSz = (fmt == DXGI_FORMAT_R32_UINT) ? 4u : 2u;
	const bool shadowOnly = m_prepSkipDraw && (m_curRtv == m_execMainRtv);
	const uint32_t effCap = shadowOnly ? m_upIbCap : m_upIbGpuCap;
	uint32_t off = (m_upIbOff + elemSz - 1u) & ~(elemSz - 1u);
	D3D11_MAP mapType = D3D11_MAP_WRITE_NO_OVERWRITE;
	if (m_upIbNeedDiscard) { off = 0; mapType = D3D11_MAP_WRITE_DISCARD; m_upIbNeedDiscard = false; }
	if (off + bytes > effCap) {
		off = 0; mapType = D3D11_MAP_WRITE_DISCARD; m_upCacheValid = false; InvalidateReplayCl();
		if (!shadowOnly && m_upIbGpuCap < m_upIbCap && m_dev) {
			uint32_t nc = m_upIbGpuCap; while (nc < bytes && nc < m_upIbCap) nc <<= 1u;
			if (nc == m_upIbGpuCap && nc < m_upIbCap) nc <<= 1u;
			if (nc > m_upIbCap) nc = m_upIbCap;
			D3D11_BUFFER_DESC ibd{ nc, D3D11_USAGE_DYNAMIC, D3D11_BIND_INDEX_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0 };
			ID3D11Buffer *nb = nullptr;
			if (SUCCEEDED(m_dev->CreateBuffer(&ibd, nullptr, &nb)) && nb) {
				if (m_boundIb == m_upIb) m_boundIb = nullptr;
				m_upIb->Release(); m_upIb = nb; m_upIbGpuCap = nc;
			}
		}
	}
	auto copyIdx = [&](uint8_t *dst) {
		if (rebaseSub == 0u) { memcpy(dst, data, bytes); }
		else if (elemSz == 2u) { const auto *s = reinterpret_cast<const uint16_t *>(data); auto *d = reinterpret_cast<uint16_t *>(dst); for (uint32_t i = 0, n = bytes / 2u; i < n; ++i) d[i] = static_cast<uint16_t>(s[i] - rebaseSub); }
		else { const auto *s = reinterpret_cast<const uint32_t *>(data); auto *d = reinterpret_cast<uint32_t *>(dst); for (uint32_t i = 0, n = bytes / 4u; i < n; ++i) d[i] = s[i] - rebaseSub; }
	};
	if (m_prepSkipDraw) {
		if (m_upIbCpu.size() < off + bytes) m_upIbCpu.resize(off + bytes);
		copyIdx(m_upIbCpu.data() + off);
	}
	if (!shadowOnly && off + bytes <= m_upIbGpuCap) {
		if (rebaseSub == 0u) {
			if (SafeMapWriteBuf(m_ctx, m_upIb, mapType, off, data, bytes, "UploadUpIndices") && m_inReplayExec)
				++m_curRepMapCnt;
		} else {
			if (m_upIbCpu.size() < off + bytes) m_upIbCpu.resize(off + bytes);
			if (!m_prepSkipDraw) copyIdx(m_upIbCpu.data() + off);
			if (SafeMapWriteBuf(m_ctx, m_upIb, mapType, off, m_upIbCpu.data() + off, bytes, "UploadUpIndicesR") && m_inReplayExec)
				++m_curRepMapCnt;
		}
	}
	outStartIdx = off / elemSz;
	m_upIbOff   = off + bytes;
}

void D3D11Executor::ReleaseTexUploadStaging()
{
	for (uint32_t i = 0; i < kTexUpStgSlots; ++i) {
		if (m_texUpStg[i]) { m_texUpStg[i]->Release(); m_texUpStg[i] = nullptr; }
	}
	m_texUpStgW = m_texUpStgH = m_texUpStgCursor = 0u;
}

void D3D11Executor::UploadTex2DZeroStall(const CmdUploadTex2D &c, const uint8_t *src)
{
	const bool isBC       = (c.isBlockCompressed & 1u) != 0u;
	const bool isFullRect = (c.isBlockCompressed & 2u) != 0u;
	const bool isBgra8    = (c.isBlockCompressed & 4u) != 0u;
	const uint64_t bytes  = static_cast<uint64_t>(c.rowPitch) * static_cast<uint64_t>(c.h);
	// Zero-stall lazy 6-slot STAGING ring for large BGRA8 textures (e.g. 2x1920x1080 CEF layers & partial OnPaint rects):
	// grows on demand (only 1-2 slots on vanilla SA-MP; up to 6 on Amazing CEF bursts) so Map(DO_NOT_WAIT) never falls back to 5 ms stalls.
	if (!isBC && isBgra8 && !m_isVirtualGpu && m_dev && bytes >= 256ull * 1024ull && c.w <= 4096u && c.h <= 4096u) {
		if (c.w > m_texUpStgW || c.h > m_texUpStgH) {
			const uint32_t nw = (c.w > m_texUpStgW) ? c.w : m_texUpStgW;
			const uint32_t nh = (c.h > m_texUpStgH) ? c.h : m_texUpStgH;
			ReleaseTexUploadStaging();
			m_texUpStgW = nw;
			m_texUpStgH = nh;
		}
		if (c.w <= m_texUpStgW && c.h <= m_texUpStgH) {
			auto copyToStaging = [&](uint32_t idx, DWORD mapFlags) -> bool {
				D3D11_MAPPED_SUBRESOURCE ms{};
				if (FAILED(m_ctx->Map(m_texUpStg[idx], 0u, D3D11_MAP_WRITE, mapFlags, &ms))) return false;
				if (!ms.pData) { m_ctx->Unmap(m_texUpStg[idx], 0u); return false; }
				const uint32_t rowBytes = c.w * 4u;
				auto *dst = static_cast<uint8_t *>(ms.pData);
				if (ms.RowPitch == c.rowPitch && c.rowPitch == rowBytes) {
					memcpy(dst, src, static_cast<size_t>(rowBytes) * c.h);
				} else {
					for (uint32_t y = 0; y < c.h; ++y)
						memcpy(dst + static_cast<size_t>(y) * ms.RowPitch, src + static_cast<size_t>(y) * c.rowPitch, rowBytes);
				}
				m_ctx->Unmap(m_texUpStg[idx], 0u);
				const D3D11_BOX srcBox{ 0u, 0u, 0u, c.w, c.h, 1u };
				m_ctx->CopySubresourceRegion(c.tex, c.subres, c.x, c.y, 0u, m_texUpStg[idx], 0u, &srcBox);
				m_texUpStgCursor = (idx + 1u) % kTexUpStgSlots;
				return true;
			};
			for (uint32_t k = 0; k < kTexUpStgSlots; ++k) {
				const uint32_t idx = (m_texUpStgCursor + k) % kTexUpStgSlots;
				if (m_texUpStg[idx] && copyToStaging(idx, D3D11_MAP_FLAG_DO_NOT_WAIT))
					return;
			}
			for (uint32_t i = 0; i < kTexUpStgSlots; ++i) {
				if (m_texUpStg[i]) continue;
				D3D11_TEXTURE2D_DESC sd{};
				sd.Width = m_texUpStgW; sd.Height = m_texUpStgH; sd.MipLevels = 1u; sd.ArraySize = 1u;
				sd.Format = DXGI_FORMAT_B8G8R8A8_UNORM; sd.SampleDesc = { 1u, 0u };
				sd.Usage = D3D11_USAGE_STAGING; sd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
				if (SUCCEEDED(m_dev->CreateTexture2D(&sd, nullptr, &m_texUpStg[i])) && m_texUpStg[i] && copyToStaging(i, 0u))
					return;
				break;
			}
		}
	}
	if (isFullRect && m_ctx1 && m_hasCopyDiscard) {
		m_ctx1->UpdateSubresource1(c.tex, c.subres, nullptr, src, c.rowPitch, 0u, D3D11_COPY_DISCARD);
	} else if (isBC || isFullRect) {
		m_ctx->UpdateSubresource(c.tex, c.subres, nullptr, src, c.rowPitch, 0u);
	} else {
		const D3D11_BOX box{ c.x, c.y, 0u, c.x + c.w, c.y + c.h, 1u };
		m_ctx->UpdateSubresource(c.tex, c.subres, &box, src, c.rowPitch, 0u);
	}
}

void D3D11Executor::FinalizeSmallOffTargets(MainTargetInfo &info, ID3D11RenderTargetView *const *rtvs,
                                            const uint32_t *ws, const uint32_t *hs, uint32_t cnt,
                                            uint32_t mainW, uint32_t mainH)
{
	info.smallOffReuseOk = false;
	info.smallOffCount   = 0u;
	if (!rtvs || cnt == 0u || mainW < 128u || mainH < 128u) return;
	for (uint32_t i = 0; i < cnt; ++i) {
		if (!rtvs[i] || ws[i] == 0u || hs[i] == 0u || ws[i] * 2u > mainW || hs[i] * 2u > mainH)
			return;
		ID3D11Resource *res = nullptr;
		rtvs[i]->GetResource(&res);
		if (!res) return;
		ID3D11Texture2D *t2d = nullptr;
		const bool okQi = SUCCEEDED(res->QueryInterface(IID_PPV_ARGS(&t2d))) && t2d != nullptr;
		bool texOk = false;
		if (okQi) {
			D3D11_TEXTURE2D_DESC td{}; t2d->GetDesc(&td);
			texOk = (td.SampleDesc.Count == 1u && td.MipLevels == 1u && td.ArraySize == 1u &&
			         td.Width > 0u && td.Height > 0u && td.Width * 2u <= mainW && td.Height * 2u <= mainH);
			t2d->Release();
		}
		res->Release();
		if (!texOk) return;
		bool dup = false;
		for (uint32_t k = 0; k < info.smallOffCount; ++k) {
			if (info.smallOffRes[k] == res) { dup = true; break; }
		}
		if (!dup) {
			if (info.smallOffCount >= 8u) return;
			info.smallOffRes[info.smallOffCount++] = res;
		}
	}
	info.smallOffReuseOk = (info.smallOffCount > 0u);
}

bool D3D11Executor::RecordSmallOffSnap(uint32_t cmdOff, ID3D11Resource *origRes)
{
	if (!m_dev || !m_ctx || !origRes || m_smallOffSnapUsed >= kMaxSmallOffSnaps || m_smallOffEvCnt >= kMaxSmallOffSnaps)
		return false;
	ID3D11Texture2D *srcT = nullptr;
	if (FAILED(origRes->QueryInterface(IID_PPV_ARGS(&srcT))) || !srcT) return false;
	D3D11_TEXTURE2D_DESC td{}; srcT->GetDesc(&td); srcT->Release();
	if (td.Width == 0u || td.Height == 0u || td.SampleDesc.Count != 1u || td.MipLevels != 1u || td.ArraySize != 1u)
		return false;
	auto &slot = m_smallOffSnaps[m_smallOffSnapUsed];
	if (!slot.tex || !slot.srv || slot.w != td.Width || slot.h != td.Height || slot.fmt != td.Format) {
		if (slot.srv) { slot.srv->Release(); slot.srv = nullptr; }
		if (slot.tex) { slot.tex->Release(); slot.tex = nullptr; }
		slot.w = slot.h = 0u; slot.fmt = DXGI_FORMAT_UNKNOWN;
		InvalidateReplayCl();
		D3D11_TEXTURE2D_DESC nd{};
		nd.Width = td.Width; nd.Height = td.Height; nd.MipLevels = 1u; nd.ArraySize = 1u;
		nd.Format = td.Format; nd.SampleDesc = { 1u, 0u };
		nd.Usage = D3D11_USAGE_DEFAULT; nd.BindFlags = D3D11_BIND_SHADER_RESOURCE;
		if (FAILED(m_dev->CreateTexture2D(&nd, nullptr, &slot.tex)) || !slot.tex ||
		    FAILED(m_dev->CreateShaderResourceView(slot.tex, nullptr, &slot.srv)) || !slot.srv) {
			if (slot.srv) { slot.srv->Release(); slot.srv = nullptr; }
			if (slot.tex) { slot.tex->Release(); slot.tex = nullptr; }
			return false;
		}
		slot.w = td.Width; slot.h = td.Height; slot.fmt = td.Format;
	}
	m_ctx->CopyResource(slot.tex, origRes);
	m_smallOffEvs[m_smallOffEvCnt++] = { cmdOff, origRes, slot.srv };
	++m_smallOffSnapUsed;
	return true;
}

void D3D11Executor::ReleaseSmallOffSnaps()
{
	for (uint32_t i = 0; i < kMaxSmallOffSnaps; ++i) {
		if (m_smallOffSnaps[i].srv) { m_smallOffSnaps[i].srv->Release(); m_smallOffSnaps[i].srv = nullptr; }
		if (m_smallOffSnaps[i].tex) { m_smallOffSnaps[i].tex->Release(); m_smallOffSnaps[i].tex = nullptr; }
		m_smallOffSnaps[i].w = m_smallOffSnaps[i].h = 0u;
		m_smallOffSnaps[i].fmt = DXGI_FORMAT_UNKNOWN;
	}
	m_smallOffEvCnt = m_smallOffSnapUsed = 0u;
	m_deadStretchCnt = 0u;
}

void D3D11Executor::AdvanceSmallOffRemap(uint32_t cmdOff, uint32_t &evCur, SmallOffMapEnt map[8], uint32_t &mapCnt)
{
	while (evCur < m_smallOffEvCnt && m_smallOffEvs[evCur].cmdOff <= cmdOff) {
		const auto &ev = m_smallOffEvs[evCur++];
		bool found = false;
		for (uint32_t i = 0; i < mapCnt; ++i) {
			if (map[i].origRes == ev.origRes) { map[i].snapSrv = ev.snapSrv; found = true; break; }
		}
		if (!found && mapCnt < 8u) map[mapCnt++] = { ev.origRes, ev.snapSrv };
		for (int s = 0; s < 8; ++s) {
			if (m_texRes[s] == ev.origRes && m_tex[s] != ev.snapSrv) {
				m_tex[s] = ev.snapSrv;
				m_dirtyFlags |= 0x0100u;
			}
		}
	}
}

ID3D11ShaderResourceView *D3D11Executor::LookupSmallOffSrv(ID3D11Resource *res, ID3D11ShaderResourceView *origSrv,
                                                           const SmallOffMapEnt map[8], uint32_t mapCnt)
{
	if (!res) return origSrv;
	for (uint32_t i = 0; i < mapCnt; ++i)
		if (map[i].origRes == res) return map[i].snapSrv;
	return origSrv;
}

void D3D11Executor::NoteDeadStretchSrvRead(ID3D11Resource *res)
{
	if (!res) return;
	for (uint32_t i = 0; i < m_deadStretchCnt; ++i)
		if (m_deadStretch[i].dst == res) { m_deadStretch[i].unusedSim = 0u; return; }
}

bool D3D11Executor::ShouldSkipDeadSimStretch(const MainTargetInfo &mtInfo, uint32_t cmdOff, ID3D11Texture2D *dstTex)
{
	const uint32_t rbNow = Diag().readbackCnt.load(std::memory_order_relaxed);
	if (rbNow != m_lastSeenRbCnt) { m_lastSeenRbCnt = rbNow; m_deadStretchCnt = 0u; return false; }
	if (!dstTex || mtInfo.deadStretchCount == 0u || mtInfo.liveStretchCount == 0xFFFFFFFFu) return false;
	bool isDead = false;
	for (uint32_t i = 0; i < mtInfo.deadStretchCount; ++i)
		if (mtInfo.deadStretchOffs[i] == cmdOff) { isDead = true; break; }
	if (!isDead) return false;
	for (uint32_t i = 0; i < m_deadStretchCnt; ++i) {
		if (m_deadStretch[i].dst == dstTex) {
			if (m_deadStretch[i].unusedSim < 1000u) ++m_deadStretch[i].unusedSim;
			return m_deadStretch[i].unusedSim >= 8u;
		}
	}
	if (m_deadStretchCnt < 16u) m_deadStretch[m_deadStretchCnt++] = { dstTex, 1u };
	return false;
}

} // namespace mc::gfx
