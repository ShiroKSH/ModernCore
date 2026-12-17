// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "retained_gpu.h"
#include "../input/camera_1000hz.h"
#include "d3d11_shaders.h"
#include "../core/config.h"
#include "../core/debug_session.h"
#include "../retained/local_live_pose.h"

#include <algorithm>
#include <math.h>
#include <stddef.h>
#include <string.h>

namespace mc::gfx {

namespace {

D3DMATRIX MulMat4Static(const D3DMATRIX &a, const D3DMATRIX &b)
{
	D3DMATRIX r{};
	for (int i = 0; i < 4; ++i)
		for (int j = 0; j < 4; ++j)
			r.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j] +
			            a.m[i][2] * b.m[2][j] + a.m[i][3] * b.m[3][j];
	return r;
}

void ExtractFrustumPlanesStatic(const D3DMATRIX &vp, float planes[6][4])
{
	auto setPlane = [&](int idx, float a, float b, float c, float d) {
		const float len = sqrtf(a * a + b * b + c * c);
		const float inv = (len > 1e-6f) ? (1.0f / len) : 1.0f;
		planes[idx][0] = a * inv;
		planes[idx][1] = b * inv;
		planes[idx][2] = c * inv;
		planes[idx][3] = d * inv;
	};
	setPlane(0, vp._14 + vp._11, vp._24 + vp._21, vp._34 + vp._31, vp._44 + vp._41);
	setPlane(1, vp._14 - vp._11, vp._24 - vp._21, vp._34 - vp._31, vp._44 - vp._41);
	setPlane(2, vp._14 + vp._12, vp._24 + vp._22, vp._34 + vp._32, vp._44 + vp._42);
	setPlane(3, vp._14 - vp._12, vp._24 - vp._22, vp._34 - vp._32, vp._44 - vp._42);
	setPlane(4, vp._13,          vp._23,          vp._33,          vp._43);
	setPlane(5, vp._14 - vp._13, vp._24 - vp._23, vp._34 - vp._33, vp._44 - vp._43);
}

void MergeBoundSpheresStatic(float dst[4], const float src[4])
{
	if (dst[3] <= 0.0f) {
		memcpy(dst, src, 16);
		return;
	}
	if (src[3] <= 0.0f) return;
	const float dx = src[0] - dst[0];
	const float dy = src[1] - dst[1];
	const float dz = src[2] - dst[2];
	const float d  = sqrtf(dx * dx + dy * dy + dz * dz);
	if (d + src[3] <= dst[3]) return;
	if (d + dst[3] <= src[3]) {
		memcpy(dst, src, 16);
		return;
	}
	const float newR = 0.5f * (d + dst[3] + src[3]);
	const float t    = (d > 1e-5f) ? ((newR - dst[3]) / d) : 0.0f;
	dst[0] += dx * t;
	dst[1] += dy * t;
	dst[2] += dz * t;
	dst[3]  = newR;
}

bool SmallSphereInFrustumStatic(const float s[4], const float planes[6][4])
{
	const float r = s[3] + 0.5f;
	for (int i = 0; i < 6; ++i) {
		if (planes[i][0] * s[0] + planes[i][1] * s[1] + planes[i][2] * s[2] + planes[i][3] < -r)
			return false;
	}
	return true;
}

bool IsPersp3DStatic(const D3DMATRIX &p)
{
	return fabsf(p._34) > 0.5f && fabsf(p._44) < 0.5f;
}

template <typename FrameCbT>
void FillFrameCbNoFrustum(const RetainedFrameEnv &env, float subTickBackAlpha, const float cfMul[3], FrameCbT &cb)
{
	cb.mView           = env.view;
	cb.mViewProj       = BuildCamRelRevZViewProj(env.view, env.proj, env.camPos);
	cb.camPosDn[0]     = env.camPos[0];
	cb.camPosDn[1]     = env.camPos[1];
	cb.camPosDn[2]     = env.camPos[2];
	cb.camPosDn[3]     = env.dnBalance;
	cb.sunDirFlags[0]  = env.sunDir[0];
	cb.sunDirFlags[1]  = env.sunDir[1];
	cb.sunDirFlags[2]  = env.sunDir[2];
	cb.sunColor[0]     = env.sunColor[0];
	cb.sunColor[1]     = env.sunColor[1];
	cb.sunColor[2]     = env.sunColor[2];
	cb.ambientColor[0] = env.ambientColor[0];
	cb.ambientColor[1] = env.ambientColor[1];
	cb.ambientColor[2] = env.ambientColor[2];
	cb.fogColor[0]     = env.fogColor[0];
	cb.fogColor[1]     = env.fogColor[1];
	cb.fogColor[2]     = env.fogColor[2];
	cb.fogColor[3]     = env.fogStart;
	const float fogSpan = env.fogEnd - env.fogStart;
	cb.fogParams[0]    = env.fogEnd;
	cb.fogParams[1]    = (fogSpan > 1e-4f) ? (1.0f / fogSpan) : ((env.fogEnd > 5.0f) ? -1.0f : 0.0f);
	cb.motionParams[0] = subTickBackAlpha;
	cb.motionParams[1] = cfMul[0];
	cb.motionParams[2] = cfMul[1];
	cb.motionParams[3] = cfMul[2];
	mc::input::Camera1000Hz::Instance().ReadRtLocalAim(cb.localAimRot);
}

} // namespace

void RetainedGpuRenderer::SetNextBatchRawEnv(const RetainedFrameEnv &rawEnv, bool useLiveView)
{
	m_pendingRawEnv      = rawEnv;
	m_pendingUseLiveView = useLiveView;
	m_hasPendingRawEnv   = true;
}

void RetainedGpuRenderer::BeginReplayClRecord()
{
	m_recordingReplayCl = true;
	m_clAborted         = false;
	m_clAbortReason     = nullptr;
	m_clHasTrans        = false;
	m_clTransCamPos[0]  = 0.0f;
	m_clTransCamPos[1]  = 0.0f;
	m_clTransCamPos[2]  = 0.0f;
	m_clSlotCount         = 0u;
	m_clLocalPedDrawCount = 0u;
	m_clLastSubTick       = -99.0f;
	m_clHasLiveGuard    = false;
	m_clRecordProjScale = 1.0f;
	m_hasPendingRawEnv  = false;
	m_curFrameCb        = m_frameCbSlots[0];
}

bool RetainedGpuRenderer::EndReplayClRecord(bool &outHasTrans, float outTransCamPos[3])
{
	m_recordingReplayCl = false;
	m_hasPendingRawEnv  = false;
	outHasTrans         = m_clHasTrans;
	if (outTransCamPos) {
		outTransCamPos[0] = m_clTransCamPos[0];
		outTransCamPos[1] = m_clTransCamPos[1];
		outTransCamPos[2] = m_clTransCamPos[2];
	}
	return !m_clAborted;
}

void RetainedGpuRenderer::UpdateReplayClFrameCbs(ID3D11DeviceContext *immCtx,
                                                 const D3DMATRIX *liveViewOverride,
                                                 float projScale, float subTickBackAlpha,
                                                 bool firstUpload, uint32_t frameSeq,
                                                 uint32_t *outMaps)
{
	if (!immCtx)
		return;
	mc::retained::BeginRtLocalLivePoseFrame(mc::input::Camera1000Hz::Instance().LastRtEvalQpc());
	if (liveViewOverride && mc::retained::HasLocalLivePose()) {
		ApplyLiveLocalMotionOverrides(immCtx, (frameSeq != 0u) ? frameSeq : m_curFrameSeq);
		if (m_clLocalPedDrawCount > 0u && m_localPedDrawBuf && m_localPedBoneBuf) {
			if (firstUpload && m_clLocalPedDraws.size() >= m_clLocalPedDrawCount) {
				D3D11_MAPPED_SUBRESOURCE dms{};
				if (SUCCEEDED(immCtx->Map(m_localPedDrawBuf, 0, D3D11_MAP_WRITE_DISCARD, 0, &dms))) {
					if (dms.pData) memcpy(dms.pData, m_clLocalPedDraws.data(), m_clLocalPedDrawCount * sizeof(GpuDrawItem));
					immCtx->Unmap(m_localPedDrawBuf, 0);
					if (outMaps) ++(*outMaps);
				}
			}
			float liveBones[mc::retained::kMaxLocalLiveBones * 12u];
			uint32_t liveCnt = 0u;
			int64_t evalQpc = mc::input::Camera1000Hz::Instance().LastRtEvalQpc();
			if (evalQpc <= 0) {
				LARGE_INTEGER nowLi{};
				QueryPerformanceCounter(&nowLi);
				evalQpc = nowLi.QuadPart;
			}
			if (mc::retained::ReadLocalPedLivePose(liveBones, liveCnt, evalQpc) && liveCnt > 0u) {
				D3D11_MAPPED_SUBRESOURCE lms{};
				if (SUCCEEDED(immCtx->Map(m_localPedBoneBuf, 0, D3D11_MAP_WRITE_DISCARD, 0, &lms))) {
					if (lms.pData) memcpy(lms.pData, liveBones, liveCnt * 12u * sizeof(float));
					immCtx->Unmap(m_localPedBoneBuf, 0);
					if (outMaps) ++(*outMaps);
				}
			}
		}
	}
	if (m_clSlotCount == 0u)
		return;
	const bool subTickSame = !firstUpload && (fabsf(subTickBackAlpha - m_clLastSubTick) < 1e-6f);
	for (uint32_t s = 0; s < m_clSlotCount; ++s) {
		const ClFrameSlot &slot = m_clSlots[s];
		if (!firstUpload && !slot.useLiveView && subTickSame)
			continue;
		ID3D11Buffer *buf = m_frameCbSlots[s];
		if (!buf)
			continue;

		RetainedFrameEnv e = slot.rawEnv;
		if (slot.useLiveView && liveViewOverride && IsPersp3DStatic(e.proj)) {
			e.view = *liveViewOverride;
			if (fabsf(projScale - 1.0f) > 1e-5f) {
				e.proj._11 *= projScale;
				e.proj._22 *= projScale;
			}
			const D3DMATRIX &v = *liveViewOverride;
			e.camPos[0] = -(v._41 * v._11 + v._42 * v._12 + v._43 * v._13);
			e.camPos[1] = -(v._41 * v._21 + v._42 * v._22 + v._43 * v._23);
			e.camPos[2] = -(v._41 * v._31 + v._42 * v._32 + v._43 * v._33);
		}

		FrameCB cb{};
		FillFrameCbNoFrustum(e, subTickBackAlpha, slot.cfMul, cb);
		D3D11_MAPPED_SUBRESOURCE ms{};
		if (SUCCEEDED(immCtx->Map(buf, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
			if (ms.pData) memcpy(ms.pData, &cb, sizeof(cb));
			immCtx->Unmap(buf, 0);
			if (outMaps) ++(*outMaps);
		}
	}
	m_clLastSubTick = subTickBackAlpha;
	m_frameCbUsed   = 0u;
}

bool RetainedGpuRenderer::IsReplayViewInWideGuard(const D3DMATRIX &liveView, float projScale) const
{
	if (!m_frameCacheValid)
		return false;

	const float camX = -(liveView._41 * liveView._11 + liveView._42 * liveView._12 + liveView._43 * liveView._13);
	const float camY = -(liveView._41 * liveView._21 + liveView._42 * liveView._22 + liveView._43 * liveView._23);
	const float camZ = -(liveView._41 * liveView._31 + liveView._42 * liveView._32 + liveView._43 * liveView._33);

	auto withinViewGuard = [&](const D3DMATRIX &refView, const float refCam[3], float minDot, float maxDist) -> bool {
		const float fwdDot   = refView._13 * liveView._13 + refView._23 * liveView._23 + refView._33 * liveView._33;
		const float rightDot = refView._11 * liveView._11 + refView._21 * liveView._21 + refView._31 * liveView._31;
		const float dx = camX - refCam[0];
		const float dy = camY - refCam[1];
		const float dz = camZ - refCam[2];
		return (fwdDot >= minDot) && (rightDot >= minDot) &&
		       ((dx * dx + dy * dy + dz * dz) <= maxDist * maxDist);
	};

	bool anyHiZBaked = false;
	for (size_t i = 0; i < m_cachedRigidCount; ++i) {
		const CompiledRigidBatch &b = m_cachedRigid[i];
		if (!b.useSuperBuckets)
			continue;
		if (!b.sbSimValid && !b.sbCutStatic)
			continue;
		if (!IsPersp3DStatic(b.sbCullProj))
			continue;
		if (b.sbHiZBaked) anyHiZBaked = true;
		const float minDot  = (b.sbWideScale <= 0.55f) ? 0.955f : ((b.sbWideScale > 0.85f) ? 0.9990f : 0.984f);
		const float maxDist = b.sbHiZBaked ? 0.35f : 3.5f;
		if (!withinViewGuard(b.sbCullView, b.sbCullCamPos, minDot, maxDist))
			return false;
		if (b.sbRawProj11 > 1e-4f) {
			if (b.sbRawProj11 * projScale < b.sbCullProj._11 * 0.99f)
				return false;
		} else if (projScale < 0.99f) {
			return false;
		}
	}
	if (m_clHasLiveGuard) {
		const float clMinDot = (ActiveWideScale() <= 0.55f) ? 0.955f : 0.984f;
		if (!withinViewGuard(m_clGuardView, m_clGuardCamPos, clMinDot, anyHiZBaked ? 0.35f : 3.5f))
			return false;
		if (projScale < m_clRecordProjScale * 0.99f)
			return false;
	}
	return true;
}

void RetainedGpuRenderer::EnsureFrameCbUploaded(const RetainedFrameEnv &env, FrameCB &outCb, bool wideGpuFrustum)
{
	static_assert(offsetof(RetainedFrameEnv, rtWidth) == 200, "RetainedFrameEnv must have no padding before rtWidth");
	const bool usePending = m_hasPendingRawEnv;
	m_hasPendingRawEnv    = false;

	if (m_recordingReplayCl) {
		const RetainedFrameEnv &rawKey = usePending ? m_pendingRawEnv : env;
		const bool useLive             = usePending ? m_pendingUseLiveView : false;
		uint32_t found                 = kFrameCbSlots;
		for (uint32_t s = 0; s < m_clSlotCount; ++s) {
			if (m_clSlots[s].useLiveView == useLive &&
			    m_clSlots[s].cfMul[0] == m_cfMul[0] &&
			    m_clSlots[s].cfMul[1] == m_cfMul[1] &&
			    m_clSlots[s].cfMul[2] == m_cfMul[2] &&
			    memcmp(&m_clSlots[s].rawEnv, &rawKey, offsetof(RetainedFrameEnv, rtWidth)) == 0) {
				found = s;
				break;
			}
		}
		if (found == kFrameCbSlots) {
			if (m_clSlotCount >= kFrameCbSlots) {
				AbortCl("retCbSlots");
				m_curFrameCb = m_frameCbSlots[0];
			} else {
				found                        = m_clSlotCount++;
				m_clSlots[found].rawEnv      = rawKey;
				memcpy(m_clSlots[found].cfMul, m_cfMul, sizeof(m_cfMul));
				m_clSlots[found].useLiveView = useLive;
				m_curFrameCb                 = m_frameCbSlots[found];
			}
		} else {
			m_curFrameCb = m_frameCbSlots[found];
		}

		if (useLive && !m_clHasLiveGuard && IsPersp3DStatic(rawKey.proj)) {
			m_clHasLiveGuard = true;
			m_clGuardView    = env.view;
			memcpy(m_clGuardCamPos, env.camPos, 12);
			m_clRecordProjScale = (fabsf(rawKey.proj._11) > 1e-4f) ? (env.proj._11 / rawKey.proj._11) : 1.0f;
		}

		// Compute CPU-only FrameCB with WIDE frustum planes (ZERO Map() calls on deferred context!).
		FrameCB cb{};
		FillFrameCbNoFrustum(env, m_subTickBackAlpha, m_cfMul, cb);
		const float ws = ActiveWideScale();
		D3DMATRIX wideProj = env.proj;
		wideProj._11 *= ws;
		wideProj._22 *= ws;
		ExtractFrustumPlanesStatic(MulMat4Static(env.view, wideProj), cb.frustumPlanes);
		outCb = cb;
		return;
	}

	// Multi-slot lookup on normal Sim / non-CL Replay: 0 Map() calls on slot hit!
	for (uint32_t s = 0; s < m_frameCbUsed; ++s) {
		if (m_slotSubTick[s] == m_subTickBackAlpha &&
		    (!wideGpuFrustum || m_slotWide[s]) &&
		    m_slotCfMul[s][0] == m_cfMul[0] &&
		    m_slotCfMul[s][1] == m_cfMul[1] &&
		    m_slotCfMul[s][2] == m_cfMul[2] &&
		    memcmp(&m_slotEnvs[s], &env, offsetof(RetainedFrameEnv, rtWidth)) == 0) {
			m_curFrameCb = m_frameCbSlots[s];
			outCb        = m_slotBaseCb[s];
			return;
		}
	}

	FrameCB cb{};
	FillFrameCbNoFrustum(env, m_subTickBackAlpha, m_cfMul, cb);
	ExtractFrustumPlanesStatic(MulMat4Static(env.view, env.proj), cb.frustumPlanes);

	FrameCB gpuCb = cb;
	if (wideGpuFrustum) {
		if (m_useDefaultSrvRing && !m_curIsReplay && IsPersp3DStatic(env.proj)) {
			bool moved = !m_virtHasPrevSim;
			if (!moved) {
				const float dx = env.camPos[0] - m_virtPrevSimCam[0];
				const float dy = env.camPos[1] - m_virtPrevSimCam[1];
				const float dz = env.camPos[2] - m_virtPrevSimCam[2];
				const float fd = env.view._13 * m_virtPrevSimView._13 + env.view._23 * m_virtPrevSimView._23 + env.view._33 * m_virtPrevSimView._33;
				const float rd = env.view._11 * m_virtPrevSimView._11 + env.view._21 * m_virtPrevSimView._21 + env.view._31 * m_virtPrevSimView._31;
				moved = (dx * dx + dy * dy + dz * dz > 0.0025f) || (fd < 0.99985f) || (rd < 0.99985f);
			}
			if (moved) m_virtCamMoveTicks = 25u;
			else if (m_virtCamMoveTicks > 0u) --m_virtCamMoveTicks;
			m_virtPrevSimView = env.view;
			memcpy(m_virtPrevSimCam, env.camPos, 12);
			m_virtHasPrevSim = true;
			m_virtWideScale  = (m_virtCamMoveTicks > 0u) ? 0.68f : 0.96f;
		}
		const float ws = ActiveWideScale();
		D3DMATRIX wideProj = env.proj;
		wideProj._11 *= ws;
		wideProj._22 *= ws;
		ExtractFrustumPlanesStatic(MulMat4Static(env.view, wideProj), gpuCb.frustumPlanes);
	}

	const uint32_t slotIdx = (m_frameCbUsed < kFrameCbSlots) ? m_frameCbUsed++ : (m_frameCbNext++ % kFrameCbSlots);
	ID3D11Buffer *buf      = m_frameCbSlots[slotIdx];
	if (m_ctx && buf) {
		D3D11_MAPPED_SUBRESOURCE ms{};
		if (SUCCEEDED(m_ctx->Map(buf, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
			if (ms.pData) memcpy(ms.pData, &gpuCb, sizeof(gpuCb));
			m_ctx->Unmap(buf, 0);
			++m_frameMapCalls;
		}
	}

	m_slotEnvs[slotIdx]    = env;
	m_slotSubTick[slotIdx] = m_subTickBackAlpha;
	memcpy(m_slotCfMul[slotIdx], m_cfMul, sizeof(m_cfMul));
	m_slotWide[slotIdx]    = wideGpuFrustum;
	m_slotBaseCb[slotIdx]  = cb;
	m_curFrameCb           = buf;
	outCb                  = cb;
}

void RetainedGpuRenderer::UploadCsCb(const RetainedCsCB &csCb)
{
	if (m_recordingReplayCl) { AbortCl("retStaticSb"); return; }
	if (!m_ctx || !m_csCb) return;
	D3D11_MAPPED_SUBRESOURCE ms{};
	if (SUCCEEDED(m_ctx->Map(m_csCb, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
		if (ms.pData) memcpy(ms.pData, &csCb, sizeof(csCb));
		m_ctx->Unmap(m_csCb, 0);
		++m_frameMapCalls;
	}
}

bool RetainedGpuRenderer::IsCpuHiZUsableFor(const RetainedFrameEnv &env, float &outDCam) const
{
	outDCam = 0.0f;
	const auto &hz = m_cpuHiZ;
	if (!hz.valid || hz.w == 0 || hz.h == 0)
		return false;
	if (hz.rtW != env.rtWidth || hz.rtH != env.rtHeight)
		return false;
	if (m_curFrameSeq < hz.frameSeq || (m_curFrameSeq - hz.frameSeq) > 4u)
		return false;
	const float *pa = &env.proj._11;
	const float *pb = &hz.proj._11;
	for (int i = 0; i < 16; ++i) {
		if (fabsf(pa[i] - pb[i]) > 1e-4f)
			return false;
	}
	const float dx = env.camPos[0] - hz.camPos[0];
	const float dy = env.camPos[1] - hz.camPos[1];
	const float dz = env.camPos[2] - hz.camPos[2];
	const float d2 = dx * dx + dy * dy + dz * dz;
	if (d2 > 0.25f * 0.25f)
		return false;
	auto dotNorm = [](float ax, float ay, float az, const float b[3]) -> float {
		const float l = sqrtf(ax * ax + ay * ay + az * az);
		const float inv = (l > 1e-6f) ? (1.0f / l) : 1.0f;
		return (ax * b[0] + ay * b[1] + az * b[2]) * inv;
	};
	if (dotNorm(env.view._13, env.view._23, env.view._33, hz.camFwd) < 0.985f)
		return false;
	if (dotNorm(env.view._11, env.view._21, env.view._31, hz.camRight) < 0.985f)
		return false;
	outDCam = sqrtf(d2);
	return true;
}

bool RetainedGpuRenderer::TestCpuHiZSphereCut(const float sph[4], float dCam) const
{
	const auto &hz = m_cpuHiZ;
	const float r = sph[3];
	if (!(r > 0.0f && r < 16.0f))
		return false;
	const float rPad = r + dCam + 1.25f;
	const D3DMATRIX &v = hz.view;
	const float vx = sph[0] * v._11 + sph[1] * v._21 + sph[2] * v._31 + v._41;
	const float vy = sph[0] * v._12 + sph[1] * v._22 + sph[2] * v._32 + v._42;
	const float vz = sph[0] * v._13 + sph[1] * v._23 + sph[2] * v._33 + v._43;
	const float vzMin = vz - rPad;
	if (vzMin <= 1.5f)
		return false;

	const D3DMATRIX &p = hz.proj;
	const float invVz    = 1.0f / vz;
	const float invVzMin = 1.0f / vzMin;
	const float ndcX = (vx * p._11 + vz * p._31) * invVz;
	const float ndcY = (vy * p._22 + vz * p._32) * invVz;
	const float ax   = (std::max)(fabsf(p._11), 0.1f);
	const float ay   = (std::max)(fabsf(p._22), 0.1f);
	const float hx   = rPad * invVzMin * ax * sqrtf(1.0f + (ndcX * ndcX) / (ax * ax));
	const float hy   = rPad * invVzMin * ay * sqrtf(1.0f + (ndcY * ndcY) / (ay * ay));

	const float uMin = 0.5f * (ndcX - hx) + 0.5f;
	const float uMax = 0.5f * (ndcX + hx) + 0.5f;
	const float vMin = 0.5f - 0.5f * (ndcY + hy);
	const float vMax = 0.5f - 0.5f * (ndcY - hy);
	if (uMin < 0.02f || uMax > 0.98f || vMin < 0.02f || vMax > 0.98f)
		return false;

	const float maxRevZ = 1.0f - (vzMin * p._33 + p._43) * invVzMin;
	if (maxRevZ <= 0.0f || maxRevZ >= 1.0f)
		return false;

	const float spanW = (uMax - uMin) * static_cast<float>(hz.w);
	const float spanH = (vMax - vMin) * static_cast<float>(hz.h);
	const float maxSpan = (spanW > spanH) ? spanW : spanH;

	const float *mip = hz.mip0;
	uint32_t mw = hz.w, mh = hz.h;
	if (maxSpan > 4.0f && hz.w2 > 0 && hz.h2 > 0) {
		mip = hz.mip2; mw = hz.w2; mh = hz.h2;
	} else if (maxSpan > 2.0f && hz.w1 > 0 && hz.h1 > 0) {
		mip = hz.mip1; mw = hz.w1; mh = hz.h1;
	}

	const int x0 = (std::max)(0, static_cast<int>(floorf(uMin * static_cast<float>(mw))));
	const int y0 = (std::max)(0, static_cast<int>(floorf(vMin * static_cast<float>(mh))));
	const int x1 = (std::min)(static_cast<int>(mw) - 1, static_cast<int>(floorf(uMax * static_cast<float>(mw))));
	const int y1 = (std::min)(static_cast<int>(mh) - 1, static_cast<int>(floorf(vMax * static_cast<float>(mh))));

	float minD = 1.0f;
	for (int y = y0; y <= y1; ++y) {
		const float *row = mip + static_cast<size_t>(y) * mw;
		for (int x = x0; x <= x1; ++x) {
			if (row[x] < minD) minD = row[x];
		}
	}
	const float bias = 0.004f + dCam * 0.01f;
	return (maxRevZ + bias) < minD;
}

void RetainedGpuRenderer::SortCutoutBackToFront(std::vector<TransDrawRef> &refs, const float camPos[3])
{
	const size_t n = refs.size();
	if (n <= 1u) return;
	struct SortKey { float distSq; uint32_t idx; };
	static thread_local std::vector<SortKey> keys;
	static thread_local std::vector<TransDrawRef> tmp;
	keys.resize(n);
	for (size_t i = 0; i < n; ++i) {
		const float dx = refs[i].boundSphere[0] - camPos[0], dy = refs[i].boundSphere[1] - camPos[1], dz = refs[i].boundSphere[2] - camPos[2];
		keys[i] = { dx * dx + dy * dy + dz * dz, static_cast<uint32_t>(i) };
	}
	std::sort(keys.begin(), keys.end(), [&](const SortKey &a, const SortKey &b) {
		if (a.distSq != b.distSq) return a.distSq > b.distSq;
		return refs[a.idx].sortOrder < refs[b.idx].sortOrder;
	});
	tmp.resize(n);
	for (size_t i = 0; i < n; ++i) tmp[i] = refs[keys[i].idx];
	refs.swap(tmp);
}

bool RetainedGpuRenderer::BuildCutoutStaticChunks(CompiledRigidBatch &b, const RetainedFrameEnv &env,
                                                  uint32_t maxAvailRefs, uint32_t &outCutTotalIdx)
{
	b.sbCutChunks.clear();
	b.superBuckets[1].clear();
	outCutTotalIdx = 0u;

	const uint32_t n1 = static_cast<uint32_t>(m_passDraws[1].size());
	if (n1 == 0u || b.directRefs[1].size() != n1)
		return false;

	const float ws = ActiveWideScale();
	D3DMATRIX wideProj = env.proj;
	wideProj._11 *= ws;
	wideProj._22 *= ws;
	float widePlanes[6][4]{};
	ExtractFrustumPlanesStatic(MulMat4Static(env.view, wideProj), widePlanes);

	float hiZDCam = 0.0f;
	const bool useCpuHiZ = g_cfg.hiZCulling && IsCpuHiZUsableFor(env, hiZDCam);

	// Preserve back-to-front order (already sorted in b.directRefs[1] with sortOrder tie-break)
	// so semi-transparent foliage edges blend over background trees instead of carving blue sky halos.
	const auto &refs = b.directRefs[1];

	auto &sbs = b.superBuckets[1];
	uint32_t cursor = 0u;
	uint32_t chunkDraws = 0u;
	SbChunk  curChunk{};
	curChunk.sbIdx = 0xFFFFu;

	uint32_t cpuHiZCutCulled = 0u;
	for (uint32_t k = 0u; k < n1; ++k) {
		const TransDrawRef &dr = refs[k];
		const uint32_t i = dr.sortOrder;
		GpuDrawItem &d = m_passDraws[1][i];
		const bool frustOut = (dr.indexCount == 0u || !SmallSphereInFrustumStatic(dr.boundSphere, widePlanes));
		const bool hiZCut   = !frustOut && useCpuHiZ && d.motionId == 0u && TestCpuHiZSphereCut(dr.boundSphere, hiZDCam);
		if (frustOut || hiZCut) {
			if (hiZCut) ++cpuHiZCutCulled;
			d.indexCount = 0u;
			d.groupBase  = 0u;
			continue;
		}
		if (cursor + dr.indexCount > maxAvailRefs) {
			b.sbCutChunks.clear();
			b.superBuckets[1].clear();
			outCutTotalIdx = 0u;
			return false;
		}

		// Identical SuperBuckets are contiguous after state sort -> O(1) match against sbs.back().
		uint32_t sbIdx = static_cast<uint32_t>(sbs.size());
		if (!sbs.empty()) {
			const SuperBucket &last = sbs.back();
			if (last.cullMode == dr.cullMode && last.carShader == dr.carShader &&
			    last.envSrv == dr.envSrv && last.bucketId == dr.bucketId && last.singleSrv == dr.singleSrv) {
				sbIdx = static_cast<uint32_t>(sbs.size() - 1u);
			}
		}
		if (sbIdx == sbs.size()) {
			if (sbs.size() >= 65534u) {
				b.sbCutChunks.clear();
				b.superBuckets[1].clear();
				outCutTotalIdx = 0u;
				return false;
			}
			SuperBucket sb{};
			sb.bucketId  = dr.bucketId;
			sb.cullMode  = dr.cullMode;
			sb.carShader = dr.carShader;
			sb.singleSrv = dr.singleSrv;
			sb.envSrv    = dr.envSrv;
			sbs.push_back(sb);
		}

		const bool needSplit = (chunkDraws == 0u) ||
		                       (sbIdx != static_cast<uint32_t>(curChunk.sbIdx)) ||
		                       (chunkDraws >= 256u) ||
		                       (curChunk.vertexCount + dr.indexCount > 131072u);
		if (needSplit) {
			if (chunkDraws > 0u) b.sbCutChunks.push_back(curChunk);
			curChunk = SbChunk{};
			curChunk.startVertex = cursor;
			curChunk.vertexCount = 0u;
			curChunk.sbIdx       = static_cast<uint16_t>(sbIdx);
			chunkDraws = 0u;
		}
		d.groupId   = sbIdx;
		d.groupBase = cursor;
		cursor += dr.indexCount;
		curChunk.vertexCount += dr.indexCount;
		MergeBoundSpheresStatic(curChunk.boundSphere, dr.boundSphere);
		++chunkDraws;
	}
	if (chunkDraws > 0u)
		b.sbCutChunks.push_back(curChunk);

	if (cpuHiZCutCulled > 0u)
		mc::DebugSessionRecordSbExec(255u, false, false, false, cpuHiZCutCulled);
	outCutTotalIdx = cursor;
	return true;
}

bool RetainedGpuRenderer::BuildTransStaticChunks(CompiledRigidBatch &b, const RetainedFrameEnv &env,
                                                 uint32_t maxAvailRefs, uint32_t &outTransTotalIdx)
{
	b.sbTransChunks.clear();
	b.superBuckets[2].clear();
	outTransTotalIdx = 0u;

	const uint32_t n2 = static_cast<uint32_t>(m_passDraws[2].size());
	if (n2 == 0u || b.transRefs.size() != n2)
		return false;

	const float ws = ActiveWideScale();
	D3DMATRIX wideProj = env.proj;
	wideProj._11 *= ws;
	wideProj._22 *= ws;
	float widePlanes[6][4]{};
	ExtractFrustumPlanesStatic(MulMat4Static(env.view, wideProj), widePlanes);

	const auto &refs = b.transRefs;
	struct SortKey { float distSq; uint32_t idx; };
	static thread_local std::vector<SortKey> tKeys;
	tKeys.resize(n2);
	for (uint32_t i = 0u; i < n2; ++i) {
		const float dx = refs[i].boundSphere[0] - env.camPos[0], dy = refs[i].boundSphere[1] - env.camPos[1], dz = refs[i].boundSphere[2] - env.camPos[2];
		tKeys[i] = { dx * dx + dy * dy + dz * dz, i };
	}
	// Exact back-to-front distance sort matching RunTransparentPass (preserves 100% alpha blending order).
	std::sort(tKeys.begin(), tKeys.end(), [&](const SortKey &a, const SortKey &b2) {
		if (a.distSq != b2.distSq) return a.distSq > b2.distSq;
		return refs[a.idx].sortOrder < refs[b2.idx].sortOrder;
	});
	b.transOrder.resize(n2);
	for (uint32_t i = 0u; i < n2; ++i) b.transOrder[i] = tKeys[i].idx;
	b.lastSortCam[0] = env.camPos[0];
	b.lastSortCam[1] = env.camPos[1];
	b.lastSortCam[2] = env.camPos[2];
	b.hasSortCam     = true;

	auto &sbs = b.superBuckets[2];
	uint32_t cursor = 0u;
	uint32_t chunkDraws = 0u;
	SbChunk  curChunk{};
	curChunk.sbIdx = 0xFFFFu;

	for (uint32_t k = 0u; k < n2; ++k) {
		const uint32_t i = b.transOrder[k];
		const TransDrawRef &tr = refs[i];
		GpuDrawItem &d = m_passDraws[2][i];
		if (tr.indexCount == 0u || !SmallSphereInFrustumStatic(tr.boundSphere, widePlanes)) {
			d.indexCount = 0u;
			d.groupBase  = 0u;
			continue;
		}
		if (cursor + tr.indexCount > maxAvailRefs) {
			b.sbTransChunks.clear();
			b.superBuckets[2].clear();
			outTransTotalIdx = 0u;
			return false;
		}
		uint32_t sbIdx = static_cast<uint32_t>(sbs.size());
		if (!sbs.empty()) {
			const SuperBucket &last = sbs.back();
			if (last.cullMode == tr.cullMode && last.carShader == tr.carShader &&
			    last.envSrv == tr.envSrv && last.bucketId == tr.bucketId && last.singleSrv == tr.singleSrv) {
				sbIdx = static_cast<uint32_t>(sbs.size() - 1u);
			}
		}
		if (sbIdx == sbs.size()) {
			if (sbs.size() >= 65534u) {
				b.sbTransChunks.clear();
				b.superBuckets[2].clear();
				outTransTotalIdx = 0u;
				return false;
			}
			SuperBucket sb{};
			sb.bucketId  = tr.bucketId;
			sb.cullMode  = tr.cullMode;
			sb.carShader = tr.carShader;
			sb.singleSrv = tr.singleSrv;
			sb.envSrv    = tr.envSrv;
			sbs.push_back(sb);
		}
		const bool needSplit = (chunkDraws == 0u) ||
		                       (sbIdx != static_cast<uint32_t>(curChunk.sbIdx)) ||
		                       (chunkDraws >= 64u) ||
		                       (curChunk.vertexCount + tr.indexCount > 32768u);
		if (needSplit) {
			if (chunkDraws > 0u) b.sbTransChunks.push_back(curChunk);
			curChunk = SbChunk{};
			curChunk.startVertex = cursor;
			curChunk.vertexCount = 0u;
			curChunk.sbIdx       = static_cast<uint16_t>(sbIdx);
			chunkDraws = 0u;
		}
		d.groupId   = sbIdx;
		d.groupBase = cursor;
		cursor += tr.indexCount;
		curChunk.vertexCount += tr.indexCount;
		MergeBoundSpheresStatic(curChunk.boundSphere, tr.boundSphere);
		++chunkDraws;
	}
	if (chunkDraws > 0u)
		b.sbTransChunks.push_back(curChunk);

	outTransTotalIdx = cursor;
	return true;
}

void RetainedGpuRenderer::DrawStaticSuperBuckets(const FrameCB &baseCb, const std::vector<SbChunk> &chunks,
                                                 const std::vector<SuperBucket> &sbs,
                                                 ID3D11BlendState *bs, ID3D11DepthStencilState *ds,
                                                 bool opaqueEarlyZ, RigidBindState &st, bool bindPipeline)
{
	if (chunks.empty() || sbs.empty())
		return;

	if (bindPipeline) {
		const UINT stride = 8u;
		const UINT offset = 0u;
		m_ctx->IASetInputLayout(m_shaders.ilMerged);
		m_ctx->IASetVertexBuffers(0, 1, &m_mergedRefBuf[MergedSlot()], &stride, &offset);
		m_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

		m_ctx->VSSetConstantBuffers(0, 1, &m_curFrameCb);
		m_ctx->VSSetShaderResources(0, 1, &m_drawSrv[m_ringIdx]);
		m_ctx->VSSetShaderResources(4, 1, &m_megaVbSrv);
		if (m_motionSrv[m_ringIdx]) m_ctx->VSSetShaderResources(7, 1, &m_motionSrv[m_ringIdx]);
		m_ctx->PSSetConstantBuffers(0, 1, &m_curFrameCb);
	}
	ID3D11SamplerState *wantSmp = (!opaqueEarlyZ && ds == m_dsWrite) ? ActiveCutoutSampler() : ActiveWorldSampler();
	if (st.curSmp != wantSmp) {
		st.curSmp = wantSmp;
		m_ctx->PSSetSamplers(0, 1, &wantSmp);
	}

	if (st.curBs != bs) {
		st.curBs = bs;
		float bf[4] = {};
		m_ctx->OMSetBlendState(bs, bf, 0xFFFFFFFFu);
	}
	if (st.curDs != ds) {
		st.curDs = ds;
		m_ctx->OMSetDepthStencilState(ds, 0);
	}

	const bool allowSlim = opaqueEarlyZ && (m_shaders.vsMergedOpaque != nullptr) &&
	                       (m_shaders.psArrayMergedOpaque != nullptr);
	const bool msaaCut = m_rtIsMsaa && !opaqueEarlyZ && (ds == m_dsWrite);
	ID3D11PixelShader *const cutPs = (msaaCut && m_shaders.psArrayMergedCutoutMsaa) ? m_shaders.psArrayMergedCutoutMsaa : m_shaders.psArrayMergedCutout;
	const bool allowSlimCut = !opaqueEarlyZ && (m_shaders.vsMergedCutout != nullptr) && (cutPs != nullptr);

	auto flushRun = [&](uint16_t sbIdx, uint32_t startV, uint32_t vertCnt) {
		if (vertCnt == 0u) return;
		const SuperBucket &sb = sbs[sbIdx];
		const bool isArrNonCar = (sb.carShader == 0u) && (sb.bucketId != TexArrayHandle::kInvalidBucket);
		const bool useSlimOp   = allowSlim && isArrNonCar;
		const bool useSlimCut  = allowSlimCut && isArrNonCar;
		if (useSlimOp || useSlimCut) {
			ID3D11VertexShader *wantVs = useSlimOp ? m_shaders.vsMergedOpaque : m_shaders.vsMergedCutout;
			ID3D11PixelShader  *wantPs = useSlimOp ? m_shaders.psArrayMergedOpaque : cutPs;
			if (st.curVs != wantVs) {
				st.curVs = wantVs;
				m_ctx->VSSetShader(st.curVs, nullptr, 0);
			}
			if (sb.cullMode != st.curCull) {
				st.curCull = sb.cullMode;
				m_ctx->RSSetState((sb.cullMode == 1u) ? m_rsCullNone : ((sb.cullMode == 2u) ? m_rsCullCw : m_rsCullCcw));
			}
			if (st.curPs != wantPs) {
				st.curPs = wantPs;
				m_ctx->PSSetShader(st.curPs, nullptr, 0);
			}
			if (st.curIsSingle || sb.bucketId != st.curBucket) {
				st.curIsSingle = false;
				st.curBucket   = sb.bucketId;
				ID3D11ShaderResourceView *srv = m_texPool.BucketSrv(sb.bucketId);
				m_ctx->PSSetShaderResources(2, 1, &srv);
			}
		} else {
			if (st.curVs != m_shaders.vsMerged) {
				st.curVs = m_shaders.vsMerged;
				m_ctx->VSSetShader(st.curVs, nullptr, 0);
			}
			BindRigidMaterialState(st, sb.cullMode, sb.bucketId, sb.singleSrv, sb.envSrv, sb.carShader, opaqueEarlyZ);
		}
		m_ctx->Draw(vertCnt, startV);
		++m_lastDrawCalls;
		++m_frameDrawCalls;
	};

	uint16_t runSb    = 0xFFFFu;
	uint32_t runStart = 0u;
	uint32_t runCount = 0u;
	for (const SbChunk &ch : chunks) {
		if (ch.vertexCount == 0u) continue;
		if (!SmallSphereInFrustumStatic(ch.boundSphere, baseCb.frustumPlanes))
			continue;
		if (runCount > 0u && ch.sbIdx == runSb && (runStart + runCount) == ch.startVertex) {
			runCount += ch.vertexCount;
		} else {
			if (runCount > 0u) flushRun(runSb, runStart, runCount);
			runSb    = ch.sbIdx;
			runStart = ch.startVertex;
			runCount = ch.vertexCount;
		}
	}
	if (runCount > 0u) flushRun(runSb, runStart, runCount);
}

} // namespace mc::gfx
