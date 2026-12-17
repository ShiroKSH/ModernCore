// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_cmd_stream.h"
#include "../retained/local_live_pose.h"
#include "../input/camera_1000hz.h"
#include "../core/config.h"
#include "../core/debug_session.h"
#include "../core/log.h"
#include "../core/render_debug.h"
#include <algorithm>
#include <math.h>
#include <stddef.h>
#include <string.h>

namespace mc::gfx {

namespace {

bool IsOrthoProjCl(const D3DMATRIX &p)
{
	return fabsf(p._34) < 0.5f && fabsf(p._44) > 0.5f;
}

void ColorToFloat4Cl(D3DCOLOR c, float out[4])
{
	out[0] = ((c >> 16) & 0xFFu) / 255.0f;
	out[1] = ((c >>  8) & 0xFFu) / 255.0f;
	out[2] = ((c >>  0) & 0xFFu) / 255.0f;
	out[3] = ((c >> 24) & 0xFFu) / 255.0f;
}

ID3D11Buffer *CreateDynCbCl(ID3D11Device *dev, UINT bytes)
{
	D3D11_BUFFER_DESC bd{};
	bd.ByteWidth      = (bytes + 15u) & ~15u;
	bd.Usage          = D3D11_USAGE_DYNAMIC;
	bd.BindFlags      = D3D11_BIND_CONSTANT_BUFFER;
	bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
	ID3D11Buffer *b   = nullptr;
	dev->CreateBuffer(&bd, nullptr, &b);
	return b;
}

bool MapWriteDiscardCl(ID3D11DeviceContext *ctx, ID3D11Buffer *cb, const void *src, size_t bytes, uint32_t *mapCnt)
{
	if (!ctx || !cb) return false;
	D3D11_MAPPED_SUBRESOURCE ms{};
	if (SUCCEEDED(ctx->Map(cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
		const bool ok = (ms.pData != nullptr);
		if (ok) { if (mapCnt) ++(*mapCnt); memcpy(ms.pData, src, bytes); }
		ctx->Unmap(cb, 0);
		return ok;
	}
	return false;
}

} // namespace

uint32_t D3D11Executor::PrimToVertCountHelper(D3DPRIMITIVETYPE pt, uint32_t n)
{
	switch (pt) {
	case D3DPT_POINTLIST:     return n;
	case D3DPT_LINELIST:      return n * 2u;
	case D3DPT_LINESTRIP:     return n + 1u;
	case D3DPT_TRIANGLELIST:  return n * 3u;
	case D3DPT_TRIANGLESTRIP: case D3DPT_TRIANGLEFAN: return n + 2u;
	default:                  return 0u;
	}
}

D3DMATRIX D3D11Executor::ApplyMotionToWorldMat(const D3DMATRIX &w, const GpuMotionDelta &md, float u)
{
	float qx = md.backQuat[0] * u, qy = md.backQuat[1] * u, qz = md.backQuat[2] * u, qw = (1.0f - u) + md.backQuat[3] * u;
	const float len = sqrtf(qx * qx + qy * qy + qz * qz + qw * qw);
	if (len > 1e-6f) { const float inv = 1.0f / len; qx *= inv; qy *= inv; qz *= inv; qw *= inv; }
	else { qx = qy = qz = 0.0f; qw = 1.0f; }
	auto rotVec = [&](float vx, float vy, float vz, float &ox, float &oy, float &oz) {
		const float tx = 2.0f * (qy * vz - qz * vy), ty = 2.0f * (qz * vx - qx * vz), tz = 2.0f * (qx * vy - qy * vx);
		ox = vx + qw * tx + (qy * tz - qz * ty); oy = vy + qw * ty + (qz * tx - qx * tz); oz = vz + qw * tz + (qx * ty - qy * tx);
	};
	D3DMATRIX out = w; float rx = 0.0f, ry = 0.0f, rz = 0.0f;
	rotVec(w._11, w._12, w._13, out._11, out._12, out._13); rotVec(w._21, w._22, w._23, out._21, out._22, out._23);
	rotVec(w._31, w._32, w._33, out._31, out._32, out._33); rotVec(w._41 - md.pivot[0], w._42 - md.pivot[1], w._43 - md.pivot[2], rx, ry, rz);
	out._41 = md.pivot[0] + rx + md.negDeltaPos[0] * u; out._42 = md.pivot[1] + ry + md.negDeltaPos[1] * u; out._43 = md.pivot[2] + rz + md.negDeltaPos[2] * u;
	if (md.negDeltaPos[3] > 0.5f) {
		float la[4]{}; mc::input::Camera1000Hz::Instance().ReadRtLocalAim(la);
		if (fabsf(la[2]) > 1e-5f) {
			const float s = la[2], c = la[3];
			auto rZ = [&](float &x, float &y) { const float nx = x * c - y * s, ny = x * s + y * c; x = nx; y = ny; };
			rZ(out._11, out._12); rZ(out._21, out._22); rZ(out._31, out._32);
			float tx = out._41 - la[0], ty = out._42 - la[1]; rZ(tx, ty); out._41 = la[0] + tx; out._42 = la[1] + ty;
		}
	}
	return out;
}

void D3D11Executor::InitReplayCl()
{
	if (!m_dev) return;
	for (uint32_t i = 0; i < 128u; ++i)
		m_cbVsFrameSlots[i] = CreateDynCbCl(m_dev, 1024u);
	for (uint32_t i = 0; i < 256u; ++i)
		m_cbPassMotionSlots[i] = CreateDynCbCl(m_dev, 256u);
	m_cbCfFold      = CreateDynCbCl(m_dev, 32u);
	m_cbCfMulActive = CreateDynCbCl(m_dev, 16u);
	static constexpr float kCfIdent[4] = { 1.0f, 1.0f, 1.0f, 0.0f };
	D3D11_BUFFER_DESC cfid{};
	cfid.ByteWidth = sizeof(kCfIdent);
	cfid.Usage     = D3D11_USAGE_IMMUTABLE;
	cfid.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
	D3D11_SUBRESOURCE_DATA cfisd{ kCfIdent, 0, 0 };
	m_dev->CreateBuffer(&cfid, &cfisd, &m_cbCfMulIdent);

	D3DMATRIX idTex[4]{};
	for (uint32_t i = 0; i < 4u; ++i)
		idTex[i]._11 = idTex[i]._22 = idTex[i]._33 = idTex[i]._44 = 1.0f;
	D3D11_BUFFER_DESC ibd{};
	ibd.ByteWidth = sizeof(idTex);
	ibd.Usage     = D3D11_USAGE_IMMUTABLE;
	ibd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
	D3D11_SUBRESOURCE_DATA isd{ idTex, 0, 0 };
	m_dev->CreateBuffer(&ibd, &isd, &m_cbVsTexIdent);

	m_cbVsReprojLive = CreateDynCbCl(m_dev, 80u);
	static constexpr float kReprojIdent[20] = {
		1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1, 0,0,0,0
	};
	D3D11_BUFFER_DESC rbd{ sizeof(kReprojIdent), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0 };
	D3D11_SUBRESOURCE_DATA rsd{ kReprojIdent, 0, 0 };
	m_dev->CreateBuffer(&rbd, &rsd, &m_cbVsReprojIdent);

	m_dynIdxCache.reserve(128);
	m_driverCmdLists = false;
	D3D11_FEATURE_DATA_THREADING td{};
	if (SUCCEEDED(m_dev->CheckFeatureSupport(D3D11_FEATURE_THREADING, &td, sizeof(td))) && td.DriverCommandLists != FALSE) {
		if (SUCCEEDED(m_dev->CreateDeferredContext(0, &m_defCtx)) && m_defCtx) {
			if (m_ctx1) {
				if (FAILED(m_defCtx->QueryInterface(IID_PPV_ARGS(&m_defCtx1))) || !m_defCtx1) {
					m_defCtx->Release();
					m_defCtx = nullptr;
				}
			}
			if (m_defCtx) {
				m_driverCmdLists = true;
				LogInfo("ReplayCL: native DriverCommandLists=1 (defCtx1=%d)", m_defCtx1 ? 1 : 0);
			}
		}
	}
	if (!m_driverCmdLists)
		LogInfo("ReplayCL: native DriverCommandLists=0");
}

void D3D11Executor::ShutdownReplayCl()
{
	InvalidateReplayCl();
	auto rel = [](auto *&p) { if (p) { p->Release(); p = nullptr; } };
	rel(m_defCtx1);
	rel(m_defCtx);
	for (uint32_t i = 0; i < 128u; ++i) rel(m_cbVsFrameSlots[i]);
	for (uint32_t i = 0; i < 1024u; ++i) rel(m_cbPassMotionSlots[i]);
	for (uint32_t i = 0; i < kMaxClReprojCams; ++i) rel(m_cbVsReprojClSlots[i]);
	rel(m_cbVsTexIdent); rel(m_cbVsReprojLive); rel(m_cbVsReprojIdent);
	m_boundVsReprojCb = nullptr; m_vsReprojUploadedGen = 0u; m_vsReprojMotionId = 0u; m_clReprojCamCount = 0u;
	rel(m_cbCfFold); rel(m_cbCfMulIdent); rel(m_cbCfMulActive);
	m_driverCmdLists = false; m_cfFoldCbSeq = 0u; m_cfMulCbSeq = 0u; m_uploadedTexMatValid = false;
}

void D3D11Executor::Shutdown()
{
	ShutdownReplayCl();
	ReleaseTexUploadStaging();
	ReleaseSmallOffSnaps();
	for (auto &kv : m_blendCache)  if (kv.second) kv.second->Release();
	for (auto &kv : m_dsCache)     if (kv.second) kv.second->Release();
	for (auto &kv : m_rastCache)   if (kv.second) kv.second->Release();
	for (auto &kv : m_smpCache)    if (kv.second) kv.second->Release();
	for (auto &kv : m_ilCache)     if (kv.second) kv.second->Release();
	for (auto &kv : m_metaCbCache) if (kv.second) kv.second->Release();
	for (auto &kv : m_stretchCbCache) if (kv.second) kv.second->Release();
	m_blendCache.clear(); m_dsCache.clear(); m_rastCache.clear();
	m_smpCache.clear();   m_ilCache.clear(); m_metaCbCache.clear(); m_stretchCbCache.clear();
	m_lastBsKey = UINT64_MAX; m_lastBsObj = nullptr;
	m_lastDsKey = UINT64_MAX; m_lastDsObj = nullptr;
	m_lastRsKey = UINT64_MAX; m_lastRsObj = nullptr;
	for (int s = 0; s < 8; ++s) { m_lastSmpKey[s] = UINT64_MAX; m_lastSmpObj[s] = nullptr; }

	auto rel = [](auto *&p) { if (p) { p->Release(); p = nullptr; } };
	rel(m_cbVsFrame); rel(m_cbVsDraw); rel(m_cbVsTex); rel(m_cbPsFfp);
	rel(m_cbShaderVs); rel(m_cbShaderPs); rel(m_cbVsMeta); rel(m_cbPsMeta); rel(m_cbPsFog); rel(m_cbPsFogOff); rel(m_cbRing); rel(m_cbBlitRect); rel(m_cbBlitFullUv);
	rel(m_upVb); rel(m_upIb); rel(m_fanIb); rel(m_dummyVb);
	rel(m_blitSmp); rel(m_blitPointSmp); rel(m_blitBlend); rel(m_clearNoColor); rel(m_cursorBlend);
	rel(m_hudCompBlend); rel(m_cfFoldBlend);
	rel(m_blitDs); rel(m_clearDsZ); rel(m_clearDsS); rel(m_clearDsZS); rel(m_blitRast); rel(m_unboundTexSrv);
	rel(m_curRtRes); rel(m_ctx1); rel(m_gammaLutSrv); rel(m_gammaLutTex);
	ReleaseHudLayers();
	ReleaseSimColorSnapshots();
	if (m_retainedReady) { m_retained.Shutdown(); m_retainedReady = false; }
	m_hbao.Shutdown(); m_world2d.Shutdown();
	m_worldText.Shutdown();
	ShutdownGpuProfiler();
	m_shaders.Shutdown();
}

void D3D11Executor::InvalidateReplayCl()
{
	if (m_replayCl) {
		m_replayCl->Release();
		m_replayCl = nullptr;
	}
	m_replayClSeq            = 0u;
	m_replayClRtv            = nullptr;
	m_replayClUsedMsaa2d     = false;
	m_replayClPoolEpoch      = 0u;
	m_clVsFrameSlotCount     = 0u;
	m_clPassMotionSlotCount  = 0u;
	m_clHasTrans             = false;
	m_clHasRadar             = false;
	m_clRadarRotated         = false;
	m_clUsesWorldText        = false;
	m_clUsesHbao             = false;
	m_clReprojCamCount       = 0u;
	m_clWtLiveView           = false;
	m_clRecordedWithLiveView = false;
	m_repVsFrameSlotCount    = 0u;
	m_repVsFrameSeq          = 0u;
	m_lastRepVsFrameValid    = false;
	m_lastRepVsFrameCb       = nullptr;
}

void D3D11Executor::InvalidateReplayCache()
{
	InvalidateReplayCl();
	if (m_retainedReady) m_retained.InvalidateCache();
	m_dynBufStats.clear();
	m_upCache.clear();
	m_dynPrimCache.clear();
	m_dynIdxCache.clear();
	m_upCacheValid        = false;
	m_upReplayCursor      = 0;
	m_dynPrimReplayCursor = 0;
	m_dynIdxReplayCursor  = 0;
	m_lastCoalesceIdx     = SIZE_MAX;
	m_canCoalesceDynPrim  = false;
	m_cbReplayCache.clear(); m_vsReprojUploadedGen = 0u; m_vsReprojMotionId = 0u;
	m_cbReplayValid       = false;
	m_cbReplayCursor      = 0;
	m_cachedMtSeq         = UINT64_MAX;
	m_cachedMtRtv         = nullptr;
	m_hudLayers[0].valid  = false;
	m_hudLayers[1].valid  = false;
	m_hudCapturing        = false;
	m_cfFoldCbSeq         = 0u;
	m_cfMulCbSeq          = 0u;
	m_replayClFailedSeq   = 0u;
	m_replayClSeqCount    = 0u;
}

ID3D11Buffer *D3D11Executor::GetImmutableMetaCb(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
	if (!m_dev) return nullptr;
	const uint64_t key = static_cast<uint64_t>(a) |
	                     ((static_cast<uint64_t>(b) & 0xFFFFu) << 32u) |
	                     ((static_cast<uint64_t>(c) & 0xFFu) << 48u) |
	                     ((static_cast<uint64_t>(d) & 0xFFu) << 56u);
	auto it = m_metaCbCache.find(key);
	if (it != m_metaCbCache.end())
		return it->second;
	if (m_metaCbCache.size() >= 256u)
		return nullptr;
	const uint32_t initData[4] = { a, b, c, d };
	D3D11_BUFFER_DESC bd{};
	bd.ByteWidth = 16u;
	bd.Usage     = D3D11_USAGE_IMMUTABLE;
	bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
	D3D11_SUBRESOURCE_DATA sd{ initData, 0, 0 };
	ID3D11Buffer *buf = nullptr;
	if (FAILED(m_dev->CreateBuffer(&bd, &sd, &buf)) || !buf)
		return nullptr;
	m_metaCbCache[key] = buf;
	return buf;
}

void D3D11Executor::UploadVsReprojCb(ID3D11DeviceContext *ctx, ID3D11Buffer *dstCb, const D3DMATRIX &simView, const D3DMATRIX &simProj,
                                     const D3DMATRIX &liveView, float projScale, const D3DMATRIX *motionMat, uint32_t *outMaps)
{
	if (!ctx || !dstCb) return;
	// RenderThread-only cache of (simVPInv, liveVP) so moving-entity draws reuse Gauss-Jordan inversion!
	static D3DMATRIX s_cSimV{}, s_cSimP{}, s_cLiveV{}; static float s_cScale = -1.0f;
	static double s_cInv[4][4]{}, s_cLiveVP[4][4]{}; static bool s_cValid = false, s_cInvOk = false;
	const bool hit = s_cValid && fabsf(projScale - s_cScale) < 1e-6f &&
	                 memcmp(&s_cSimV, &simView, sizeof(D3DMATRIX)) == 0 && memcmp(&s_cSimP, &simProj, sizeof(D3DMATRIX)) == 0 &&
	                 memcmp(&s_cLiveV, &liveView, sizeof(D3DMATRIX)) == 0;
	if (!hit) {
		D3DMATRIX liveProj = simProj;
		if (fabsf(projScale - 1.0f) > 1e-4f) { liveProj._11 *= projScale; liveProj._22 *= projScale; }
		double aug[4][8]{}, liveVP[4][4]{};
		const float *fsv = &simView._11, *fsp = &simProj._11, *flv = &liveView._11, *flp = &liveProj._11;
		for (int r = 0; r < 4; ++r) {
			aug[r][4 + r] = 1.0;
			for (int c = 0; c < 4; ++c) for (int k = 0; k < 4; ++k) {
				aug[r][c]    += static_cast<double>(fsv[r * 4 + k]) * static_cast<double>(fsp[k * 4 + c]);
				liveVP[r][c] += static_cast<double>(flv[r * 4 + k]) * static_cast<double>(flp[k * 4 + c]);
			}
		}
		bool invOk = true;
		for (int i = 0; i < 4; ++i) {
			int piv = i; double best = fabs(aug[i][i]);
			for (int r = i + 1; r < 4; ++r) if (fabs(aug[r][i]) > best) { best = fabs(aug[r][i]); piv = r; }
			if (best < 1e-12) { invOk = false; break; }
			if (piv != i) for (int c = 0; c < 8; ++c) std::swap(aug[i][c], aug[piv][c]);
			const double d = 1.0 / aug[i][i];
			for (int c = 0; c < 8; ++c) aug[i][c] *= d;
			for (int r = 0; r < 4; ++r) if (r != i) { const double f = aug[r][i]; for (int c = 0; c < 8; ++c) aug[r][c] -= f * aug[i][c]; }
		}
		s_cSimV = simView; s_cSimP = simProj; s_cLiveV = liveView; s_cScale = projScale; s_cValid = true; s_cInvOk = invOk;
		memcpy(s_cLiveVP, liveVP, sizeof(liveVP));
		if (invOk) for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) s_cInv[r][c] = aug[r][4 + c];
	}
	float cb[20] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1, 0,0,0,0 };
	if (s_cInvOk) {
		double effVP[4][4]{};
		if (motionMat) {
			const float *fmm = &motionMat->_11;
			for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) for (int k = 0; k < 4; ++k) effVP[r][c] += static_cast<double>(fmm[r * 4 + k]) * s_cLiveVP[k][c];
		} else { memcpy(effVP, s_cLiveVP, sizeof(effVP)); }
		bool finiteCb = isfinite(simProj._33) && isfinite(simProj._43);
		for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) {
			double v = 0.0; for (int k = 0; k < 4; ++k) v += s_cInv[r][k] * effVP[k][c];
			const float fv = static_cast<float>(v);
			cb[c * 4 + r] = fv;
			if (!isfinite(fv)) finiteCb = false;
		}
		if (finiteCb) { cb[16] = 1.0f; cb[17] = simProj._33; cb[18] = simProj._43; }
		else { const float id[20] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1, 0,0,0,0 }; memcpy(cb, id, sizeof(cb)); }
	}
	MapWriteDiscardCl(ctx, dstCb, cb, sizeof(cb), outMaps);
}

void D3D11Executor::BindCustomVsReproj(bool /*isReplay*/, bool forRhw, uint32_t primCount)
{
	if (!m_replayLiveView) {
		if (m_cbVsReprojIdent && m_boundVsReprojCb != m_cbVsReprojIdent) { m_ctx->VSSetConstantBuffers(3, 1, &m_cbVsReprojIdent); m_boundVsReprojCb = m_cbVsReprojIdent; }
		return;
	}
	const bool isPersp = fabsf(m_proj._34) > 0.5f && fabsf(m_proj._44) < 0.5f;
	const bool isIdV   = fabsf(m_view._11 - 1.0f) < 1e-4f && fabsf(m_view._22 - 1.0f) < 1e-4f &&
	                     fabsf(m_view._33 - 1.0f) < 1e-4f && fabsf(m_view._41) < 1e-4f && fabsf(m_view._42) < 1e-4f && fabsf(m_view._43) < 1e-4f;
	const bool isRealZTest = (m_rs[D3DRS_ZENABLE] != 0u) && (m_rs[D3DRS_ZWRITEENABLE] != 0u || m_rs[D3DRS_ZFUNC] != D3DCMP_ALWAYS);
	// Only reproject genuine 3D skybox domes (>32 tris); never rotate flat simView-aligned sky gradient billboards (e.g. skygrad 6-tri quad)!
	const bool isSky3d = (!m_rs[D3DRS_ZENABLE] && !m_rs[D3DRS_ZWRITEENABLE] && primCount > 32u &&
	                      (m_fvf == 0x142u || m_fvf == 0x102u) && (!m_curRtRes || m_texRes[0] != m_curRtRes));
	const bool onMainRt = (!m_execMainRtv || m_curRtv == m_execMainRtv);
	const bool onMainCamOff = !onMainRt && m_world2d.MatchesMain3DCam(m_curRtW, m_curRtH, m_view, m_proj);
	const bool want = (m_replayLiveView != nullptr) && (onMainRt || onMainCamOff) && isPersp && !isIdV &&
	                  (forRhw ? (!m_w2dSuppress && m_radarMode == 0u && ((m_rs[D3DRS_ZENABLE] != 0u && m_rs[D3DRS_ZFUNC] != D3DCMP_ALWAYS) || (m_rs[D3DRS_ALPHABLENDENABLE] != 0u && m_rs[D3DRS_DESTBLEND] == D3DBLEND_ONE))) : (m_curDsv != nullptr && (isRealZTest || isSky3d || onMainCamOff)));
	ID3D11Buffer *target = want ? m_cbVsReprojLive : m_cbVsReprojIdent;
	if (want) {
		const bool hasMot = (!forRhw && m_curPassthroughMotionId != 0u && m_retainedReady);
		if (m_recordingReplayCl) {
			if (hasMot) {
				FfpVsDrawCB dummy{}; dummy.mWorld = m_proj;
				target = ResolveReplayClPassMotionSlot(m_curPassthroughMotionId, m_view, dummy, 1u);
				if (!target) return;
			} else {
				uint32_t camIdx = kMaxClReprojCams;
				for (uint32_t i = 0u; i < m_clReprojCamCount; ++i) {
					if (memcmp(&m_clReprojSimView[i], &m_view, sizeof(D3DMATRIX)) == 0 &&
					    memcmp(&m_clReprojSimProj[i], &m_proj, sizeof(D3DMATRIX)) == 0) {
						camIdx = i; break;
					}
				}
				if (camIdx == kMaxClReprojCams) {
					if (m_clReprojCamCount >= kMaxClReprojCams) { AbortReplayCl("reprojCam"); return; }
					camIdx = m_clReprojCamCount++;
					m_clReprojSimView[camIdx] = m_view; m_clReprojSimProj[camIdx] = m_proj;
					if (camIdx > 0u && !m_cbVsReprojClSlots[camIdx])
						m_cbVsReprojClSlots[camIdx] = CreateDynCbCl(m_dev, 80u);
				}
				target = (camIdx == 0u) ? m_cbVsReprojLive : m_cbVsReprojClSlots[camIdx];
				if (!target) { AbortReplayCl("reprojCam"); return; }
			}
		} else {
			const uint32_t effMid = hasMot ? m_curPassthroughMotionId : 0u;
			if (m_vsReprojUploadedGen != m_repFrameGen || m_vsReprojMotionId != effMid ||
			    memcmp(&m_vsReprojSimView, &m_view, sizeof(D3DMATRIX)) != 0 || memcmp(&m_vsReprojSimProj, &m_proj, sizeof(D3DMATRIX)) != 0) {
				GpuMotionDelta md{}; D3DMATRIX mm{}; bool useMm = false;
				if (effMid != 0u && m_retained.GetMotionDelta(effMid, md)) {
					const float effU = (md.pivot[3] < 0.0f) ? 1.0f : m_subTickBackAlpha;
					if (fabsf(effU) > 1e-4f || md.negDeltaPos[3] > 0.5f) {
						D3DMATRIX id{}; id._11 = id._22 = id._33 = id._44 = 1.0f;
						mm = ApplyMotionToWorldMat(id, md, effU); useMm = true;
					}
				}
				UploadVsReprojCb(m_ctx, m_cbVsReprojLive, m_view, m_proj, *m_replayLiveView, m_replayProjScale, useMm ? &mm : nullptr, &m_curRepMapCnt);
				m_vsReprojUploadedGen = m_repFrameGen; m_vsReprojMotionId = effMid; m_vsReprojSimView = m_view; m_vsReprojSimProj = m_proj;
			}
		}
	}
	if (target && target != m_boundVsReprojCb) { m_ctx->VSSetConstantBuffers(3, 1, &target); m_boundVsReprojCb = target; }
}

void D3D11Executor::SetAnisoTier(uint8_t tier)
{
	if (m_anisoTier == tier) return;
	m_anisoTier = tier;
	if (m_retainedReady)
		m_retained.SetAnisoTier(tier);
	InvalidateReplayCl();
}

void D3D11Executor::UpdateAdaptiveAniso(float gpuMs)
{
	if (gpuMs <= 0.0f || m_isVirtualGpu) return;
	// Heavy EMA + 64-sample streak hysteresis: never flicker Aniso on 1-frame GPU spikes (rail/road blur flash).
	// Fast discrete GPUs (<2.8ms) stay at 8x AF; bandwidth-limited GPUs (GT 730, R7 350X, GTX 750 Ti) step down 8x->4x->1x.
	static float s_ema = 0.0f; static uint32_t s_streak = 0u; static uint8_t s_pending = 2u;
	s_ema = (s_ema <= 0.0f) ? gpuMs : (s_ema * 0.96f + gpuMs * 0.04f);
	uint8_t want = m_anisoTier;
	if (m_isDiscreteGpu) {
		if (m_anisoTier == 2u && s_ema > 4.0f)      want = 1u;
		else if (m_anisoTier == 1u && s_ema > 7.5f) want = 0u;
		else if (m_anisoTier == 0u && s_ema < 5.5f) want = 1u;
		else if (m_anisoTier == 1u && s_ema < 2.8f) want = 2u;
	} else {
		if (s_ema > 5.0f) want = 0u;
		else if (m_anisoTier == 2u && s_ema > 3.5f) want = 1u;
		else if (m_anisoTier == 0u && s_ema < 3.5f) want = 1u;
		else if (m_anisoTier == 1u && s_ema < 2.0f) want = 2u;
	}
	if (want == m_anisoTier) { s_streak = 0u; s_pending = want; return; }
	if (want != s_pending)   { s_pending = want; s_streak = 1u; return; }
	if (++s_streak >= 64u)   { SetAnisoTier(want); s_streak = 0u; }
}

void D3D11Executor::FillVsFrameCb(FfpVsFrameCB &fcb, const D3DMATRIX &activeView, const D3DMATRIX &proj,
                                  const D3DVIEWPORT9 &vp, bool useLiveView, float projScale,
                                  bool radarActive, float radarCx, float radarCy, float radarRx, float radarRy,
                                  float radarDYaw, uint32_t ambient, uint32_t fogStart, uint32_t fogEnd,
                                  uint32_t fogDensity, const D3DLIGHT9 lights[8], const bool lightEn[8],
                                  float subTickBackAlpha, const float *localAimRot) const
{
	memset(&fcb, 0, sizeof(fcb));
	mc::input::ExtractViewCamPos(activeView, fcb.camPosWorld);
	fcb.camPosWorld[3] = subTickBackAlpha;
	if (localAimRot) memcpy(fcb.localAimRot, localAimRot, 16);
	else { fcb.localAimRot[3] = 1.0f; }
	fcb.mView = BuildCamRelViewDouble(activeView, fcb.camPosWorld);
	D3DMATRIX projAdj = proj;
	if (useLiveView && fabsf(projScale - 1.0f) > 1e-4f) {
		projAdj._11 *= projScale;
		projAdj._22 *= projScale;
	}
	fcb.mProj = BuildRevZProjDouble(projAdj);
	fcb.viewport[0]  = static_cast<float>(vp.X);
	fcb.viewport[1]  = static_cast<float>(vp.Y);
	fcb.viewport[2]  = vp.Width  ? (1.0f / static_cast<float>(vp.Width))  : 1.0f;
	fcb.viewport[3]  = vp.Height ? (1.0f / static_cast<float>(vp.Height)) : 1.0f;
	fcb.viewportZ[0] = vp.MinZ;
	fcb.viewportZ[1] = vp.MaxZ;
	fcb.viewportZ[2] = IsOrthoProjCl(proj) ? 1.0f : 0.0f;
	if (radarActive && fabsf(radarDYaw) > 1e-4f) {
		fcb.viewportZ[3]   = 1.0f;
		fcb.radarCenter[0] = radarCx;
		fcb.radarCenter[1] = radarCy;
		fcb.radarCenter[2] = radarRx;
		fcb.radarCenter[3] = radarRy;
		fcb.radarTrig[0]   = cosf(radarDYaw);
		fcb.radarTrig[1]   = sinf(radarDYaw);
		fcb.radarTrig[2]   = 1.0f / radarRx;
		fcb.radarTrig[3]   = 1.0f / radarRy;
	} else {
		fcb.viewportZ[3] = 0.0f;
		fcb.radarTrig[0] = 1.0f; fcb.radarTrig[1] = 0.0f;
		fcb.radarTrig[2] = 1.0f; fcb.radarTrig[3] = 1.0f;
	}
	ColorToFloat4Cl(ambient, fcb.globalAmbient);
	float fStart = 0.0f, fEnd = 1000.0f, fDens = 0.0f;
	memcpy(&fStart, &fogStart,   4);
	memcpy(&fEnd,   &fogEnd,     4);
	memcpy(&fDens,  &fogDensity, 4);
	const float fSpan = fEnd - fStart;
	fcb.fogParams[0] = fStart; fcb.fogParams[1] = fEnd; fcb.fogParams[2] = fDens;
	fcb.fogParams[3] = (fSpan > 1e-4f) ? (1.0f / fSpan) : ((fEnd > 5.0f) ? -1.0f : 0.0f);
	uint32_t activeLights = 0;
	for (int i = 0; i < 8; ++i) {
		if (!lightEn[i]) continue;
		auto &gl = fcb.lights[activeLights++];
		gl.posType[0]  = lights[i].Position.x;  gl.posType[1]  = lights[i].Position.y;
		gl.posType[2]  = lights[i].Position.z;  gl.posType[3]  = static_cast<float>(lights[i].Type);
		gl.dirRange[0] = lights[i].Direction.x; gl.dirRange[1] = lights[i].Direction.y;
		gl.dirRange[2] = lights[i].Direction.z; gl.dirRange[3] = lights[i].Range;
		memcpy(gl.diffuse,  &lights[i].Diffuse,  16);
		memcpy(gl.ambient,  &lights[i].Ambient,  16);
		memcpy(gl.specular, &lights[i].Specular, 16);
		gl.attenSpot[0] = lights[i].Attenuation0;
		gl.attenSpot[1] = lights[i].Attenuation1;
		gl.attenSpot[2] = lights[i].Attenuation2;
		gl.attenSpot[3] = cosf(lights[i].Phi * 0.5f);
	}
}

ID3D11Buffer *D3D11Executor::ResolveReplayClVsFrameSlot(bool isRhw, bool useLiveView)
{
	const bool wantRadar = isRhw && (m_radarMode != 0u) && (m_replayLiveView != nullptr);
	for (uint32_t i = 0; i < m_clVsFrameSlotCount; ++i) {
		const auto &s = m_clVsFrameSlots[i];
		if (s.isRhw != isRhw) continue;
		if (memcmp(&s.vp, &m_vp, sizeof(m_vp)) != 0) continue;
		if (isRhw) {
			if (s.radarActive != wantRadar) continue;
			if (wantRadar && (s.radarCx != m_radarCx || s.radarCy != m_radarCy ||
			                  s.radarRx != m_radarRx || s.radarRy != m_radarRy))
				continue;
			return m_cbVsFrameSlots[i];
		}
		if (s.useLiveView != useLiveView) continue;
		if (!useLiveView && memcmp(&s.rawView, &m_view, sizeof(D3DMATRIX)) != 0) continue;
		if (memcmp(&s.rawProj, &m_proj, sizeof(D3DMATRIX)) != 0) continue;
		if (m_rs[D3DRS_FOGENABLE] && (s.fogStart != m_rs[D3DRS_FOGSTART] || s.fogEnd != m_rs[D3DRS_FOGEND] || s.fogDensity != m_rs[D3DRS_FOGDENSITY])) continue;
		if (m_rs[D3DRS_LIGHTING]) {
			if (s.ambient != m_rs[D3DRS_AMBIENT] || memcmp(s.lightEn, m_lightEn, sizeof(m_lightEn)) != 0) continue;
			bool lightsEq = true;
			for (int l = 0; l < 8; ++l) { if (m_lightEn[l] && memcmp(&s.lights[l], &m_lights[l], sizeof(D3DLIGHT9)) != 0) { lightsEq = false; break; } }
			if (!lightsEq) continue;
		}
		return m_cbVsFrameSlots[i];
	}
	if (m_clVsFrameSlotCount >= 128u || !m_cbVsFrameSlots[m_clVsFrameSlotCount]) {
		AbortReplayCl("vsFrameSlots"); return nullptr;
	}
	const uint32_t idx = m_clVsFrameSlotCount++;
	auto &s = m_clVsFrameSlots[idx];
	s = VsFrameSlotDesc{};
	s.isRhw = isRhw; s.useLiveView = useLiveView; s.radarActive = wantRadar; s.vp = m_vp;
	s.radarCx = m_radarCx; s.radarCy = m_radarCy; s.radarRx = m_radarRx; s.radarRy = m_radarRy;
	s.rawView = m_view; s.rawProj = m_proj;
	s.ambient = m_rs[D3DRS_AMBIENT]; s.fogStart = m_rs[D3DRS_FOGSTART]; s.fogEnd = m_rs[D3DRS_FOGEND]; s.fogDensity = m_rs[D3DRS_FOGDENSITY];
	memcpy(s.lightEn, m_lightEn, sizeof(m_lightEn)); memcpy(s.lights, m_lights, sizeof(m_lights));
	return m_cbVsFrameSlots[idx];
}

ID3D11Buffer *D3D11Executor::ResolveReplayVsFrameSlot(bool isRhw, bool useLiveView)
{
	if (m_repVsFrameSeq != m_curFrameSeq) {
		m_repVsFrameSlotCount = 0u;
		m_repVsFrameSeq       = m_curFrameSeq;
		m_lastRepVsFrameValid = false;
	}
	const bool stateDirty = isRhw ? m_vsFrameRhwDirty : m_vsFrame3dDirty;
	if (!stateDirty && m_lastRepVsFrameValid && m_lastRepVsFrameCb &&
	    m_lastRepVsFrameGen == m_repFrameGen && m_lastRepVsFrameIsRhw == isRhw &&
	    m_lastRepVsFrameUseLive == useLiveView) {
		return m_lastRepVsFrameCb;
	}
	const bool wantRadar = isRhw && (m_radarMode != 0u) && (m_replayLiveView != nullptr);
	uint64_t h = 14695981039346656037ull;
	auto hashBytes = [&](const void *p, size_t n) {
		const auto *b = static_cast<const uint8_t *>(p);
		for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
	};
	const uint8_t hdrB[3] = { isRhw ? 1u : 0u, useLiveView ? 1u : 0u, wantRadar ? 1u : 0u };
	hashBytes(hdrB, 3u);
	hashBytes(&m_vp, sizeof(m_vp));
	if (isRhw) {
		if (wantRadar) { const float rp[4] = { m_radarCx, m_radarCy, m_radarRx, m_radarRy }; hashBytes(rp, sizeof(rp)); }
	} else {
		if (!useLiveView) hashBytes(&m_view, sizeof(m_view));
		hashBytes(&m_proj, sizeof(m_proj));
		const uint32_t rs4[4] = { m_rs[D3DRS_AMBIENT], m_rs[D3DRS_FOGSTART], m_rs[D3DRS_FOGEND], m_rs[D3DRS_FOGDENSITY] };
		hashBytes(rs4, sizeof(rs4));
		hashBytes(m_lightEn, sizeof(m_lightEn));
		for (int l = 0; l < 8; ++l) if (m_lightEn[l]) hashBytes(&m_lights[l], sizeof(D3DLIGHT9));
	}
	uint32_t idx = 128u;
	for (uint32_t i = 0; i < m_repVsFrameSlotCount; ++i) {
		const auto &s = m_repVsFrameSlots[i];
		if (s.keyHash != h || s.isRhw != isRhw) continue;
		if (memcmp(&s.vp, &m_vp, sizeof(m_vp)) != 0) continue;
		if (isRhw) {
			if (s.radarActive != wantRadar) continue;
			if (wantRadar && (s.radarCx != m_radarCx || s.radarCy != m_radarCy ||
			                  s.radarRx != m_radarRx || s.radarRy != m_radarRy))
				continue;
			idx = i; break;
		}
		if (s.useLiveView != useLiveView) continue;
		if (!useLiveView && memcmp(&s.rawView, &m_view, sizeof(D3DMATRIX)) != 0) continue;
		if (memcmp(&s.rawProj, &m_proj, sizeof(D3DMATRIX)) != 0) continue;
		if (s.ambient != m_rs[D3DRS_AMBIENT] || s.fogStart != m_rs[D3DRS_FOGSTART] ||
		    s.fogEnd != m_rs[D3DRS_FOGEND] || s.fogDensity != m_rs[D3DRS_FOGDENSITY])
			continue;
		if (memcmp(s.lightEn, m_lightEn, sizeof(m_lightEn)) != 0) continue;
		bool lightsEq = true;
		for (int l = 0; l < 8; ++l) {
			if (m_lightEn[l] && memcmp(&s.lights[l], &m_lights[l], sizeof(D3DLIGHT9)) != 0) { lightsEq = false; break; }
		}
		if (lightsEq) { idx = i; break; }
	}

	float curAim[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
	if (!isRhw) mc::input::Camera1000Hz::Instance().ReadRtLocalAim(curAim);
	bool needUpload = false;
	if (idx == 128u) {
		if (m_repVsFrameSlotCount >= 128u || !m_cbVsFrameSlots[m_repVsFrameSlotCount]) return nullptr;
		idx = m_repVsFrameSlotCount++;
		auto &s = m_repVsFrameSlots[idx];
		s = VsFrameSlotDesc{};
		s.keyHash = h; s.isRhw = isRhw; s.useLiveView = useLiveView; s.radarActive = wantRadar; s.vp = m_vp;
		s.radarCx = m_radarCx; s.radarCy = m_radarCy; s.radarRx = m_radarRx; s.radarRy = m_radarRy;
		s.rawView = m_view; s.rawProj = m_proj;
		s.ambient = m_rs[D3DRS_AMBIENT]; s.fogStart = m_rs[D3DRS_FOGSTART]; s.fogEnd = m_rs[D3DRS_FOGEND]; s.fogDensity = m_rs[D3DRS_FOGDENSITY];
		memcpy(s.lightEn, m_lightEn, sizeof(m_lightEn)); memcpy(s.lights, m_lights, sizeof(m_lights));
		needUpload = true;
	} else {
		const auto &s = m_repVsFrameSlots[idx];
		if (!isRhw && useLiveView) {
			needUpload = !s.hasUploadedLive || !m_replayLiveView ||
			             fabsf(s.uploadedProjScale - m_replayProjScale) > 1e-6f ||
			             fabsf(s.uploadedBackAlpha - m_subTickBackAlpha) > 1e-5f ||
			             memcmp(s.uploadedLocalAim, curAim, 16) != 0 ||
			             memcmp(&s.uploadedLiveView, m_replayLiveView, sizeof(D3DMATRIX)) != 0;
		} else if (isRhw && wantRadar) {
			needUpload = (fabsf(m_replayRadarDYaw - s.uploadedRadarDYaw) > 1e-6f);
		}
	}

	if (needUpload) {
		auto &s = m_repVsFrameSlots[idx];
		FfpVsFrameCB fcb{};
		const D3DMATRIX &activeView = (useLiveView && m_replayLiveView) ? *m_replayLiveView : s.rawView;
		FillVsFrameCb(fcb, activeView, s.rawProj, s.vp, useLiveView, m_replayProjScale,
		              s.radarActive, s.radarCx, s.radarCy, s.radarRx, s.radarRy, m_replayRadarDYaw,
		              s.ambient, s.fogStart, s.fogEnd, s.fogDensity, s.lights, s.lightEn,
		              (!isRhw && useLiveView) ? m_subTickBackAlpha : 0.0f, (!isRhw && useLiveView) ? curAim : nullptr);
		MapWriteDiscardCl(m_ctx, m_cbVsFrameSlots[idx], &fcb, sizeof(fcb), &m_curRepMapCnt);
		s.uploadedRepGen    = m_repFrameGen;
		s.uploadedRadarDYaw = wantRadar ? m_replayRadarDYaw : 0.0f;
		if (!isRhw && useLiveView && m_replayLiveView) {
			s.uploadedLiveView  = *m_replayLiveView;
			s.uploadedProjScale = m_replayProjScale;
			s.uploadedBackAlpha = m_subTickBackAlpha;
			memcpy(s.uploadedLocalAim, curAim, 16);
			s.hasUploadedLive   = true;
		}
	}
	if (isRhw) m_vsFrameRhwDirty = false;
	else       { m_vsFrame3dDirty = false; m_vsFrameRhwDirty = false; }
	m_lastRepVsFrameCb      = m_cbVsFrameSlots[idx];
	m_lastRepVsFrameGen     = m_repFrameGen;
	m_lastRepVsFrameIsRhw   = isRhw;
	m_lastRepVsFrameUseLive = useLiveView;
	m_lastRepVsFrameValid   = true;
	return m_lastRepVsFrameCb;
}

ID3D11Buffer *D3D11Executor::ResolveReplayClPassMotionSlot(uint32_t motionId, const D3DMATRIX &rawWorld,
                                                           const FfpVsDrawCB &baseDcb, uint8_t kind, const float *simCamPos)
{
	const size_t tailOff = offsetof(FfpVsDrawCB, matDiffuse), tailSz = sizeof(FfpVsDrawCB) - tailOff;
	for (uint32_t i = 0; i < m_clPassMotionSlotCount; ++i) {
		const auto &s = m_clPassMotionSlots[i];
		if (s.kind != kind || s.motionId != motionId || memcmp(&s.rawWorld, &rawWorld, sizeof(D3DMATRIX)) != 0) continue;
		if (kind == 1u) { if (memcmp(&s.baseDcb.mWorld, &baseDcb.mWorld, sizeof(D3DMATRIX)) == 0) return m_cbPassMotionSlots[i]; continue; }
		if (kind == 2u && simCamPos && memcmp(s.simCamPos, simCamPos, 12) != 0) continue;
		if (memcmp(reinterpret_cast<const uint8_t *>(&s.baseDcb) + tailOff, reinterpret_cast<const uint8_t *>(&baseDcb) + tailOff, tailSz) == 0)
			return m_cbPassMotionSlots[i];
	}
	if (m_clPassMotionSlotCount >= 1024u) { AbortReplayCl("passMotionSlots"); return nullptr; }
	if (!m_cbPassMotionSlots[m_clPassMotionSlotCount]) m_cbPassMotionSlots[m_clPassMotionSlotCount] = CreateDynCbCl(m_dev, 256u);
	if (!m_cbPassMotionSlots[m_clPassMotionSlotCount]) { AbortReplayCl("passMotionSlots"); return nullptr; }
	const uint32_t idx = m_clPassMotionSlotCount++;
	auto &dst = m_clPassMotionSlots[idx];
	dst.rawWorld = rawWorld; dst.baseDcb = baseDcb; dst.motionId = motionId; dst.kind = kind;
	if (simCamPos) memcpy(dst.simCamPos, simCamPos, 12);
	return m_cbPassMotionSlots[idx];
}

void D3D11Executor::UploadReplayClCbs(const D3DMATRIX *liveViewOverride, float projScale, float radarDYaw,
                                      float subTickBackAlpha, bool firstUpload, uint32_t frameSeq, uint32_t &outMaps)
{
	if (m_retainedReady)
		m_retained.UpdateReplayClFrameCbs(m_ctx, liveViewOverride, projScale, subTickBackAlpha, firstUpload, frameSeq, &outMaps);
	if (m_clUsesWorldText) {
		const D3DMATRIX &wtView = (m_clWtLiveView && liveViewOverride) ? *liveViewOverride : m_clWtFallbackView;
		D3DMATRIX wtProj = m_clWtProj;
		if (m_clWtLiveView && liveViewOverride && fabsf(projScale - 1.0f) > 1e-4f) {
			wtProj._11 *= projScale;
			wtProj._22 *= projScale;
		}
		m_worldText.UpdateReplayClCb(m_ctx, wtView, wtProj, m_clWtVpW, m_clWtVpH, subTickBackAlpha, &outMaps);
	}
	if (m_clUsesHbao)
		m_hbao.UpdateReplayClCbs(m_ctx, liveViewOverride ? projScale : 1.0f, firstUpload, &outMaps);
	if (m_clReprojCamCount > 0u && liveViewOverride) {
		for (uint32_t i = 0u; i < m_clReprojCamCount; ++i) {
			ID3D11Buffer *dstCb = (i == 0u) ? m_cbVsReprojLive : m_cbVsReprojClSlots[i];
			if (dstCb) UploadVsReprojCb(m_ctx, dstCb, m_clReprojSimView[i], m_clReprojSimProj[i], *liveViewOverride, projScale, nullptr, &outMaps);
		}
	}
	if (m_world2d.HasFrameTags() && liveViewOverride)
		m_world2d.UploadDeltaCb(m_ctx, *liveViewOverride, projScale, subTickBackAlpha, &outMaps, (frameSeq != 0u) ? frameSeq : m_curFrameSeq);

	float clAim[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
	mc::input::Camera1000Hz::Instance().ReadRtLocalAim(clAim);
	for (uint32_t i = 0; i < m_clVsFrameSlotCount; ++i) {
		auto &s = m_clVsFrameSlots[i];
		const bool isDyn = (!s.isRhw && s.useLiveView) || (s.isRhw && s.radarActive);
		if (!firstUpload && !isDyn) continue;
		if (!firstUpload && s.isRhw && s.radarActive && fabsf(radarDYaw - s.uploadedRadarDYaw) < 1e-6f) continue;
		FfpVsFrameCB fcb{};
		const D3DMATRIX &activeView = (!s.isRhw && s.useLiveView && liveViewOverride) ? *liveViewOverride : s.rawView;
		FillVsFrameCb(fcb, activeView, s.rawProj, s.vp, s.useLiveView, projScale,
		              s.radarActive, s.radarCx, s.radarCy, s.radarRx, s.radarRy, radarDYaw,
		              s.ambient, s.fogStart, s.fogEnd, s.fogDensity, s.lights, s.lightEn,
		              (!s.isRhw && s.useLiveView) ? subTickBackAlpha : 0.0f, (!s.isRhw && s.useLiveView) ? clAim : nullptr);
		MapWriteDiscardCl(m_ctx, m_cbVsFrameSlots[i], &fcb, sizeof(fcb), &outMaps);
		s.uploadedRadarDYaw = s.radarActive ? radarDYaw : 0.0f;
	}

	for (uint32_t i = 0; i < m_clPassMotionSlotCount; ++i) {
		const auto &s = m_clPassMotionSlots[i];
		if (s.kind == 1u) {
			if (!liveViewOverride) continue;
			GpuMotionDelta md{}; D3DMATRIX mm{}; bool useMm = false;
			if (m_retainedReady && m_retained.GetMotionDelta(s.motionId, md)) {
				const float effU = (md.pivot[3] < 0.0f) ? 1.0f : subTickBackAlpha;
				if (fabsf(effU) > 1e-4f || md.negDeltaPos[3] > 0.5f) {
					D3DMATRIX id{}; id._11 = id._22 = id._33 = id._44 = 1.0f;
					mm = ApplyMotionToWorldMat(id, md, effU); useMm = true;
				}
			}
			UploadVsReprojCb(m_ctx, m_cbPassMotionSlots[i], s.rawWorld, s.baseDcb.mWorld, *liveViewOverride, projScale, useMm ? &mm : nullptr, &outMaps);
			continue;
		}
		D3DMATRIX effWorld = s.rawWorld;
		if (s.kind == 2u) {
			if (liveViewOverride) {
				float liveCam[3]{};
				mc::input::ExtractViewCamPos(*liveViewOverride, liveCam);
				effWorld._41 += liveCam[0] - s.simCamPos[0];
				effWorld._42 += liveCam[1] - s.simCamPos[1];
				effWorld._43 += liveCam[2] - s.simCamPos[2];
			}
		} else {
			GpuMotionDelta md{};
			if (m_retainedReady && m_retained.GetMotionDelta(s.motionId, md)) {
				const float effU = (md.pivot[3] < 0.0f) ? 1.0f : subTickBackAlpha;
				if (fabsf(effU) > 1e-4f || md.negDeltaPos[3] > 0.5f)
					effWorld = ApplyMotionToWorldMat(s.rawWorld, md, effU);
			}
		}
		FfpVsDrawCB dcb = s.baseDcb; dcb.mWorld = effWorld;
		dcb.mWorldInvT0[0] = effWorld._11; dcb.mWorldInvT0[1] = effWorld._21; dcb.mWorldInvT0[2] = effWorld._31;
		dcb.mWorldInvT1[0] = effWorld._12; dcb.mWorldInvT1[1] = effWorld._22; dcb.mWorldInvT1[2] = effWorld._32;
		dcb.mWorldInvT2[0] = effWorld._13; dcb.mWorldInvT2[1] = effWorld._23; dcb.mWorldInvT2[2] = effWorld._33;
		MapWriteDiscardCl(m_ctx, m_cbPassMotionSlots[i], &dcb, sizeof(dcb), &outMaps);
	}
	m_repVsFrameSlotCount = 0u;
	m_repVsFrameSeq       = 0u;
}

bool D3D11Executor::EnsureMsaa2dTarget(ID3D11Resource *mainColorRes)
{
	if (!m_dev || !mainColorRes) return false;
	ID3D11Texture2D *tex = nullptr;
	if (FAILED(mainColorRes->QueryInterface(IID_PPV_ARGS(&tex))) || !tex) return false;
	D3D11_TEXTURE2D_DESC td{}; tex->GetDesc(&td); tex->Release();
	if (td.Width == 0u || td.Height == 0u || td.SampleDesc.Count <= 1u || td.Format != DXGI_FORMAT_B8G8R8A8_UNORM)
		return false;
	if (m_msaa2dTex && m_msaa2dRtv && m_msaa2dSrv && m_msaa2dW == td.Width && m_msaa2dH == td.Height)
		return true;
	if (m_msaa2dSrv) { m_msaa2dSrv->Release(); m_msaa2dSrv = nullptr; }
	if (m_msaa2dRtv) { m_msaa2dRtv->Release(); m_msaa2dRtv = nullptr; }
	if (m_msaa2dTex) { m_msaa2dTex->Release(); m_msaa2dTex = nullptr; }
	m_msaa2dW = m_msaa2dH = 0u;
	D3D11_TEXTURE2D_DESC rtd{ td.Width, td.Height, 1u, 1u, DXGI_FORMAT_B8G8R8A8_UNORM, { 1u, 0u },
	                          D3D11_USAGE_DEFAULT, D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE, 0u, 0u };
	if (FAILED(m_dev->CreateTexture2D(&rtd, nullptr, &m_msaa2dTex)) || !m_msaa2dTex ||
	    FAILED(m_dev->CreateRenderTargetView(m_msaa2dTex, nullptr, &m_msaa2dRtv)) || !m_msaa2dRtv ||
	    FAILED(m_dev->CreateShaderResourceView(m_msaa2dTex, nullptr, &m_msaa2dSrv)) || !m_msaa2dSrv) {
		if (m_msaa2dSrv) { m_msaa2dSrv->Release(); m_msaa2dSrv = nullptr; }
		if (m_msaa2dRtv) { m_msaa2dRtv->Release(); m_msaa2dRtv = nullptr; }
		if (m_msaa2dTex) { m_msaa2dTex->Release(); m_msaa2dTex = nullptr; }
		return false;
	}
	m_msaa2dW = td.Width; m_msaa2dH = td.Height;
	return true;
}

bool D3D11Executor::TryExecuteReplayCl(const FrameCmdBuffer &buf, bool isReplay, bool dumping,
                                       const D3DMATRIX *liveViewOverride, ID3D11RenderTargetView *mainRtv,
                                       ID3D11RenderTargetView *overrideMainRtv, float subTickAlpha, float projScale,
                                       float radarDYaw, bool &outDirectToBb)
{
	outDirectToBb = false;
	if (!isReplay || !m_replayCl || dumping || mc::IsRenderDebugRecording())
		return false;
	ID3D11RenderTargetView *wantRtv = m_replayClDirectBb ? overrideMainRtv : mainRtv;
	const bool curLivePose = mc::retained::HasLocalLivePose();
	if (m_replayClSeq != buf.FrameSeq() || m_replayClRtv != wantRtv || !wantRtv || (m_replayClUsedMsaa2d && !m_msaa2dSrv) || (liveViewOverride != nullptr) != m_clRecordedWithLiveView || curLivePose != m_clRecordedWithLivePose || m_clHbaoQuality != g_cfg.ambientOcclusion) {
		if (IsDebugSessionActive()) DebugSessionRecordClInvalidation(buf.FrameSeq(), (m_clHbaoQuality != g_cfg.ambientOcclusion) ? "hbao" : ((curLivePose != m_clRecordedWithLivePose) ? "livePose" : ((m_replayClSeq != buf.FrameSeq()) ? "seq" : ((m_replayClRtv != wantRtv) ? "rtv" : "liveView"))));
		InvalidateReplayCl(); return false;
	}
	if (m_clRecordedWithLiveView && m_clCulledAnyPass && liveViewOverride) {
		const D3DMATRIX &v = *liveViewOverride;
		const float fwdDot   = m_clGuardView._13 * v._13 + m_clGuardView._23 * v._23 + m_clGuardView._33 * v._33;
		const float rightDot = m_clGuardView._11 * v._11 + m_clGuardView._21 * v._21 + m_clGuardView._31 * v._31;
		float cam[3]{}; mc::input::ExtractViewCamPos(v, cam);
		const float dx = cam[0] - m_clGuardCamPos[0], dy = cam[1] - m_clGuardCamPos[1], dz = cam[2] - m_clGuardCamPos[2];
		if (fwdDot < 0.986f || rightDot < 0.986f || (dx * dx + dy * dy + dz * dz) > 3.5f * 3.5f || projScale < m_clRecordProjScale * 0.99f) {
			if (IsDebugSessionActive()) DebugSessionRecordClInvalidation(buf.FrameSeq(), (fwdDot < 0.986f || rightDot < 0.986f) ? "guardRot" : ((projScale < m_clRecordProjScale * 0.99f) ? "projScale" : "guardPos"));
			InvalidateReplayCl(); return false;
		}
	}
	if (m_retainedReady && (m_retained.PoolEpoch() != m_replayClPoolEpoch || (liveViewOverride && !m_retained.IsReplayViewInWideGuard(*liveViewOverride, projScale)))) {
		if (IsDebugSessionActive()) DebugSessionRecordClInvalidation(buf.FrameSeq(), (m_retained.PoolEpoch() != m_replayClPoolEpoch) ? "poolEpoch" : "wideGuard");
		InvalidateReplayCl(); return false;
	}
	if (m_clHasTrans && liveViewOverride) {
		float cam[3]{}; mc::input::ExtractViewCamPos(*liveViewOverride, cam);
		const float dx = cam[0] - m_clTransCamPos[0], dy = cam[1] - m_clTransCamPos[1], dz = cam[2] - m_clTransCamPos[2];
		if (dx * dx + dy * dy + dz * dz > 12.25f) {
			if (IsDebugSessionActive()) DebugSessionRecordClInvalidation(buf.FrameSeq(), "transPos");
			InvalidateReplayCl(); return false;
		}
	}

	const float backAlpha = (subTickAlpha < 0.0f) ? 1.0f : ((subTickAlpha > 1.35f) ? -0.35f : (1.0f - subTickAlpha));
	if (!m_replayClDirectBb && !m_replayClOverwritesMain && m_hasSimSnaps && m_simStartColor && mainRtv) {
		ID3D11Resource *mr = nullptr;
		mainRtv->GetResource(&mr);
		if (mr) { m_ctx->CopyResource(mr, m_simStartColor); mr->Release(); }
	}
	uint32_t mapCnt = 0u;
	UploadReplayClCbs(liveViewOverride, projScale, radarDYaw, backAlpha, false, buf.FrameSeq(), mapCnt);
	m_ctx->ExecuteCommandList(m_replayCl, FALSE);
	m_lastResolvedMainSrv = m_replayClUsedMsaa2d ? m_msaa2dSrv : nullptr;
	if (IsDebugSessionActive())
		DebugSessionRecordExecInfo({ buf.FrameSeq(), m_replayClHudCached ? 1u : 0u, m_replayClDrawCalls, m_curRtW, m_curRtH, { m_replayClCfK[0], m_replayClCfK[1], m_replayClCfK[2] }, m_replayClCfFolded, true, m_replayClCfFolded != 0u, m_replayClCfFolded == 2u, m_replayClCfFolded == 2u, m_replayClDirectBb, m_replayClReusesOffRt, m_replayClBindsMain, m_replayClOverwritesMain, false, true, false });
	m_needBindReset    = true;
	m_replayedSinceSim = true;
	if ((m_repDiagCounter++ & 127u) == 0u) {
		const uint32_t flags = (m_replayClDirectBb ? 1u : 0u) | ((static_cast<uint32_t>(m_replayClCfFolded) & 3u) << 1u) |
		                       (m_replayClHudCached ? 8u : 0u) | 16u;
		m_repDiagDrawCalls.store(m_replayClDrawCalls, std::memory_order_relaxed);
		m_repDiagMapCalls.store(mapCnt, std::memory_order_relaxed);
		m_repDiagHudSaved.store(m_replayClHudSaved, std::memory_order_relaxed);
		m_repDiagFlags.store(flags, std::memory_order_relaxed);
	}
	outDirectToBb = m_replayClDirectBb;
	return true;
}

void D3D11Executor::BeginReplayClRecordCtx(const FrameCmdBuffer &buf, const MainTargetInfo &mtInfo,
                                           const D3DMATRIX *liveViewOverride, float radarDYaw,
                                           ID3D11DeviceContext *&outImmCtx, ID3D11DeviceContext1 *&outImmCtx1)
{
	outImmCtx  = m_ctx;
	outImmCtx1 = m_ctx1;
	if (mtInfo.cfFold.valid) {
		if (mtInfo.cfFold.inShaderOk) PreUploadCfMulCb(outImmCtx, mtInfo.cfFold, buf.FrameSeq(), false);
		else                          PreUploadCfFoldCb(outImmCtx, mtInfo.cfFold, buf.FrameSeq(), false);
	}
	m_ctx  = m_defCtx;
	m_ctx1 = m_defCtx1;
	if (m_retainedReady) {
		m_retained.SetContext(m_defCtx);
		m_retained.BeginReplayClRecord();
	}
	m_recordingReplayCl = true; m_clAbort = false; m_clAbortReason = nullptr;
	m_clVsFrameSlotCount = 0u; m_clPassMotionSlotCount = 0u;
	m_clHasTrans = false; m_clHasRadar = false; m_clCulledAnyPass = false;
	m_clRadarRotated = (liveViewOverride != nullptr) && (fabsf(radarDYaw) > 1e-4f);
	m_clUsesWorldText = false; m_clUsesHbao = false; m_clReprojCamCount = 0u; m_clWtLiveView = false; m_clHbaoQuality = g_cfg.ambientOcclusion;
	m_clRecordedWithLiveView = (liveViewOverride != nullptr); m_clRecordedWithLivePose = mc::retained::HasLocalLivePose(); m_clRecordProjScale = m_replayProjScale;
	if (liveViewOverride) {
		m_clGuardView = *liveViewOverride;
		mc::input::ExtractViewCamPos(*liveViewOverride, m_clGuardCamPos);
	}
	InvalidateBindCache();
}

bool D3D11Executor::FinishReplayClRecordCtx(const FrameCmdBuffer &buf, const MainTargetInfo &mtInfo,
                                            ID3D11DeviceContext *immCtx, ID3D11DeviceContext1 *immCtx1,
                                            ID3D11RenderTargetView *effectiveMainRtv, bool directToBb, bool usedMsaa2d,
                                            const D3DMATRIX *liveViewOverride, float projScale, float radarDYaw,
                                            uint32_t passDrawCnt, uint32_t hudSavedDraws, bool anyRepHudCache)
{
	m_ctx  = immCtx;
	m_ctx1 = immCtx1;
	if (m_retainedReady) m_retained.SetContext(immCtx);
	m_recordingReplayCl = false;

	const bool retOk = !m_retainedReady || m_retained.EndReplayClRecord(m_clHasTrans, m_clTransCamPos);
	if (!retOk) AbortReplayCl(m_retained.LastClAbortReason() ? m_retained.LastClAbortReason() : "retEnd");
	ID3D11CommandList *cl = nullptr;
	const HRESULT hr = m_defCtx->FinishCommandList(FALSE, &cl);
	if (!m_clAbort && retOk && SUCCEEDED(hr) && cl) {
		m_replayCl          = cl; m_replayClSeq = buf.FrameSeq();
		m_replayClRtv       = effectiveMainRtv; m_replayClDirectBb = directToBb; m_replayClUsedMsaa2d = usedMsaa2d;
		m_replayClOverwritesMain = mtInfo.overwritesMainFirst;
		m_replayClReusesOffRt = mtInfo.reusesOffscreenRt && !mtInfo.smallOffReuseOk;
		m_replayClBindsMain   = mtInfo.smallOffReuseOk ? mtInfo.replayBindsMainAsSrv : mtInfo.bindsMainAsSrv;
		m_replayClPoolEpoch = m_retainedReady ? m_retained.PoolEpoch() : 0u;
		m_replayClDrawCalls = passDrawCnt + (m_retainedReady ? m_retained.FrameDrawCalls() : 0u) + m_curRepExtraDraws;
		m_replayClHudSaved  = hudSavedDraws; m_replayClHudCached = anyRepHudCache;
		m_replayClCfFolded  = mtInfo.cfFold.valid ? (mtInfo.cfFold.inShaderOk ? 2u : 1u) : 0u;
		m_replayClCfK[0] = mtInfo.cfFold.kRgb[0]; m_replayClCfK[1] = mtInfo.cfFold.kRgb[1]; m_replayClCfK[2] = mtInfo.cfFold.kRgb[2];
		uint32_t mapCnt = 0u;
		UploadReplayClCbs(liveViewOverride, projScale, radarDYaw, m_subTickBackAlpha, true, buf.FrameSeq(), mapCnt);
		m_ctx->ExecuteCommandList(m_replayCl, FALSE);
		m_lastResolvedMainSrv = m_replayClUsedMsaa2d ? m_msaa2dSrv : nullptr;
		m_needBindReset = true; m_replayedSinceSim = true;
		const uint32_t flags = (directToBb ? 1u : 0u) | ((static_cast<uint32_t>(m_replayClCfFolded) & 3u) << 1u) | (m_replayClHudCached ? 8u : 0u) | 16u;
		m_repDiagDrawCalls.store(m_replayClDrawCalls, std::memory_order_relaxed); m_repDiagMapCalls.store(mapCnt, std::memory_order_relaxed);
		m_repDiagHudSaved.store(m_replayClHudSaved, std::memory_order_relaxed);   m_repDiagFlags.store(flags, std::memory_order_relaxed);
		++m_replayClSeqCount; m_clAbort = false;
		return true;
	}
	if (cl) cl->Release();
	m_clAbort = false; m_clVsFrameSlotCount = 0u;
	m_clPassMotionSlotCount = 0u;
	m_replayClFailedSeq     = buf.FrameSeq();
	InvalidateBindCache();
	return false;
}

bool D3D11Executor::FindUpSpan(uint32_t off, uint32_t &outV, uint32_t &outI, uint32_t *outTileMask,
                               uint32_t *outTagBase, uint8_t *outUseUpVb, uint32_t *outVbStride)
{
	if (!m_upCacheValid) return false;
	auto emit = [&](const UpDrawSpan &sp) {
		outV = sp.baseVert; outI = sp.startIdx;
		if (outTileMask) *outTileMask = sp.tileMask;
		if (outTagBase)  *outTagBase  = sp.tagBaseIdx;
		if (outUseUpVb)  *outUseUpVb  = sp.useUpVb;
		if (outVbStride) *outVbStride = sp.vbStride;
	};
	if (m_upReplayCursor < m_upCache.size() && m_upCache[m_upReplayCursor].cmdOff == off) {
		emit(m_upCache[m_upReplayCursor++]);
		return true;
	}
	for (size_t i = m_upReplayCursor; i < m_upCache.size(); ++i) {
		if (m_upCache[i].cmdOff == off) {
			emit(m_upCache[i]);
			m_upReplayCursor = i + 1;
			return true;
		}
		if (m_upCache[i].cmdOff > off)
			break;
	}
	return false;
}

const DynPrimSpan *D3D11Executor::FindDynPrimSpan(uint32_t off)
{
	if (!m_upCacheValid) return nullptr;
	if (m_dynPrimReplayCursor < m_dynPrimCache.size() && m_dynPrimCache[m_dynPrimReplayCursor].cmdOff == off)
		return &m_dynPrimCache[m_dynPrimReplayCursor++];
	for (size_t i = m_dynPrimReplayCursor; i < m_dynPrimCache.size(); ++i) {
		if (m_dynPrimCache[i].cmdOff == off) {
			m_dynPrimReplayCursor = i + 1;
			return &m_dynPrimCache[i];
		}
		if (m_dynPrimCache[i].cmdOff > off)
			break;
	}
	return nullptr;
}

const DynIdxSpan *D3D11Executor::FindDynIdxSpan(uint32_t cmdOff)
{
	if (!m_upCacheValid) return nullptr;
	if (m_dynIdxReplayCursor < m_dynIdxCache.size() && m_dynIdxCache[m_dynIdxReplayCursor].cmdOff == cmdOff)
		return &m_dynIdxCache[m_dynIdxReplayCursor++];
	for (size_t i = m_dynIdxReplayCursor; i < m_dynIdxCache.size(); ++i) {
		if (m_dynIdxCache[i].cmdOff == cmdOff) {
			m_dynIdxReplayCursor = i + 1;
			return &m_dynIdxCache[i];
		}
		if (m_dynIdxCache[i].cmdOff > cmdOff)
			break;
	}
	return nullptr;
}

} // namespace mc::gfx
