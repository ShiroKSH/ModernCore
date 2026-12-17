// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "retained_gpu.h"
#include "../core/debug_session.h"
#include "../core/log.h"
#include "../core/render_debug.h"
#include "../core/telemetry.h"

#include <algorithm>
#include <math.h>
#include <string.h>

namespace mc::gfx {

namespace {

bool IsReplayViewInWideGuardEnv(const D3DMATRIX &cullView, const D3DMATRIX &cullProj,
                             const float cullCamPos[3], float sbWideScale, bool hiZBaked, const RetainedFrameEnv &env)
{
	const float fwdDot   = cullView._13 * env.view._13 + cullView._23 * env.view._23 + cullView._33 * env.view._33;
	const float rightDot = cullView._11 * env.view._11 + cullView._21 * env.view._21 + cullView._31 * env.view._31;
	const float dx = env.camPos[0] - cullCamPos[0];
	const float dy = env.camPos[1] - cullCamPos[1];
	const float dz = env.camPos[2] - cullCamPos[2];
	const float minDot  = (sbWideScale <= 0.55f) ? 0.955f : ((sbWideScale > 0.85f) ? 0.9990f : 0.984f);
	const float maxDist = hiZBaked ? 0.35f : 3.5f;
	return (fwdDot >= minDot) && (rightDot >= minDot) &&
	       ((dx * dx + dy * dy + dz * dz) <= maxDist * maxDist) &&
	       (env.proj._11 >= cullProj._11 * 0.99f) && (env.proj._22 >= cullProj._22 * 0.99f);
}

uint32_t FloatToU32Bits(float f)
{
	uint32_t u = 0u;
	memcpy(&u, &f, sizeof(u));
	return u;
}

uint32_t PrecomputeRevZHashFlags(const RetainedDrawSubmit &in)
{
	if (in.motionId != 0u || (in.flags & 64u) != 0u) return 0u;
	uint32_t h = in.baseVertex ^ in.indexStart ^ FloatToU32Bits(in.worldRow0[3]) ^
	             FloatToU32Bits(in.worldRow1[3]) ^ FloatToU32Bits(in.worldRow2[3]) ^
	             FloatToU32Bits(in.worldRow0[0]) ^ FloatToU32Bits(in.worldRow1[1]);
	h = (h ^ (h >> 16u)) * 0x45d9f3bu;
	h = h ^ (h >> 16u);
	return ((h & 31u) << 10u) | 32768u;
}

float BitCastU32ToFloat(uint32_t u)
{
	float f = 0.0f;
	memcpy(&f, &u, sizeof(f));
	return f;
}

bool SmallSphereInFrustum(const float s[4], const float planes[6][4])
{
	const float r = s[3] + 0.5f;
	for (int i = 0; i < 6; ++i) {
		if (planes[i][0] * s[0] + planes[i][1] * s[1] + planes[i][2] * s[2] + planes[i][3] < -r)
			return false;
	}
	return true;
}

} // namespace

bool RetainedGpuRenderer::InitMegaDrawResources()
{
	m_megaDrawReady = false;
	if (!m_dev || !m_megaVb || !m_megaIb || !m_shaders.vsMerged || !m_shaders.ilMerged ||
	    !m_shaders.csCullSB || !m_shaders.csPackRefs) {
		return false;
	}

	// Raw ByteAddressBuffer SRVs over the existing Mega-VB (32 MB) and Mega-IB (16 MB): 0 extra VRAM!
	D3D11_SHADER_RESOURCE_VIEW_DESC vbSrv{};
	vbSrv.Format               = DXGI_FORMAT_R32_TYPELESS;
	vbSrv.ViewDimension        = D3D11_SRV_DIMENSION_BUFFEREX;
	vbSrv.BufferEx.FirstElement = 0;
	vbSrv.BufferEx.NumElements = kMegaVbMaxVerts * (sizeof(CanonicalRigidVertex) / 4u);
	vbSrv.BufferEx.Flags       = D3D11_BUFFEREX_SRV_FLAG_RAW;
	if (FAILED(m_dev->CreateShaderResourceView(m_megaVb, &vbSrv, &m_megaVbSrv))) {
		ShutdownMegaDrawResources();
		return false;
	}

	D3D11_SHADER_RESOURCE_VIEW_DESC ibSrv{};
	ibSrv.Format               = DXGI_FORMAT_R32_TYPELESS;
	ibSrv.ViewDimension        = D3D11_SRV_DIMENSION_BUFFEREX;
	ibSrv.BufferEx.FirstElement = 0;
	ibSrv.BufferEx.NumElements = kMegaIbMaxIndices;
	ibSrv.BufferEx.Flags       = D3D11_BUFFEREX_SRV_FLAG_RAW;
	if (FAILED(m_dev->CreateShaderResourceView(m_megaIb, &ibSrv, &m_megaIbSrv))) {
		ShutdownMegaDrawResources();
		return false;
	}

	// Compacted vertex-ref VB (IA slot 0 R32G32_UINT + raw UAV): 16 MB total (1x16MB real GPU, 4x4MB ring on VirtGpu).
	const uint32_t nRingSlots = m_useDefaultSrvRing ? m_ringCount : 1u;
	const uint32_t maxRefs    = MaxMergedRefs();
	D3D11_BUFFER_DESC mrd{};
	mrd.ByteWidth = maxRefs * 8u;
	mrd.Usage     = D3D11_USAGE_DEFAULT;
	mrd.BindFlags = D3D11_BIND_VERTEX_BUFFER | D3D11_BIND_UNORDERED_ACCESS;
	mrd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
	D3D11_UNORDERED_ACCESS_VIEW_DESC mru{};
	mru.Format             = DXGI_FORMAT_R32_TYPELESS;
	mru.ViewDimension      = D3D11_UAV_DIMENSION_BUFFER;
	mru.Buffer.NumElements = maxRefs * 2u;
	mru.Buffer.Flags       = D3D11_BUFFER_UAV_FLAG_RAW;
	for (uint32_t r = 0; r < nRingSlots; ++r) {
		if (FAILED(m_dev->CreateBuffer(&mrd, nullptr, &m_mergedRefBuf[r])) ||
		    FAILED(m_dev->CreateUnorderedAccessView(m_mergedRefBuf[r], &mru, &m_mergedRefUav[r]))) {
			ShutdownMegaDrawResources();
			return false;
		}
	}

	// Intermediate visible-draw list (20B/draw, raw SRV + UAV).
	D3D11_BUFFER_DESC vdd{};
	vdd.ByteWidth = kMaxDrawsPerBatch * 20u;
	vdd.Usage     = D3D11_USAGE_DEFAULT;
	vdd.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
	vdd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
	D3D11_SHADER_RESOURCE_VIEW_DESC vds{};
	vds.Format               = DXGI_FORMAT_R32_TYPELESS;
	vds.ViewDimension        = D3D11_SRV_DIMENSION_BUFFEREX;
	vds.BufferEx.NumElements = kMaxDrawsPerBatch * 5u;
	vds.BufferEx.Flags       = D3D11_BUFFEREX_SRV_FLAG_RAW;
	D3D11_UNORDERED_ACCESS_VIEW_DESC vdu{};
	vdu.Format             = DXGI_FORMAT_R32_TYPELESS;
	vdu.ViewDimension      = D3D11_UAV_DIMENSION_BUFFER;
	vdu.Buffer.NumElements = kMaxDrawsPerBatch * 5u;
	vdu.Buffer.Flags       = D3D11_BUFFER_UAV_FLAG_RAW;
	if (FAILED(m_dev->CreateBuffer(&vdd, nullptr, &m_visDrawBuf)) ||
	    FAILED(m_dev->CreateShaderResourceView(m_visDrawBuf, &vds, &m_visDrawSrv)) ||
	    FAILED(m_dev->CreateUnorderedAccessView(m_visDrawBuf, &vdu, &m_visDrawUav))) {
		ShutdownMegaDrawResources();
		return false;
	}

	// Super-bucket DrawInstancedIndirect args buffer (16B/super-bucket, DRAWINDIRECT_ARGS + typed R32_UINT UAV).
	D3D11_BUFFER_DESC sbd{};
	sbd.ByteWidth = kMaxSuperBuckets * sizeof(SbIndirectArgs);
	sbd.Usage     = D3D11_USAGE_DEFAULT;
	sbd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
	sbd.MiscFlags = D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS;
	D3D11_UNORDERED_ACCESS_VIEW_DESC sbu{};
	sbu.Format             = DXGI_FORMAT_R32_UINT;
	sbu.ViewDimension      = D3D11_UAV_DIMENSION_BUFFER;
	sbu.Buffer.NumElements = kMaxSuperBuckets * 4u;
	for (uint32_t r = 0; r < nRingSlots; ++r) {
		if (FAILED(m_dev->CreateBuffer(&sbd, nullptr, &m_sbIndirectBuf[r])) ||
		    FAILED(m_dev->CreateUnorderedAccessView(m_sbIndirectBuf[r], &sbu, &m_sbIndirectUav[r]))) {
			ShutdownMegaDrawResources();
			return false;
		}
	}

	D3D11_BUFFER_DESC sbi{};
	sbi.ByteWidth      = kMaxSuperBuckets * sizeof(SbIndirectArgs);
	sbi.Usage          = m_useDefaultSrvRing ? D3D11_USAGE_DEFAULT : D3D11_USAGE_DYNAMIC;
	sbi.BindFlags      = D3D11_BIND_SHADER_RESOURCE;
	sbi.CPUAccessFlags = m_useDefaultSrvRing ? 0u : D3D11_CPU_ACCESS_WRITE;
	for (uint32_t r = 0; r < m_ringCount; ++r) {
		if (FAILED(m_dev->CreateBuffer(&sbi, nullptr, &m_sbInitArgsBuf[r]))) {
			ShutdownMegaDrawResources();
			return false;
		}
	}

	// DispatchIndirect buffer for CsPackMergedRefs { visDrawCount, 1, 1 } + immutable zero-reset source.
	D3D11_BUFFER_DESC pdd{};
	pdd.ByteWidth = 16u;
	pdd.Usage     = D3D11_USAGE_DEFAULT;
	pdd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
	pdd.MiscFlags = D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS;
	D3D11_UNORDERED_ACCESS_VIEW_DESC pdu{};
	pdu.Format             = DXGI_FORMAT_R32_UINT;
	pdu.ViewDimension      = D3D11_UAV_DIMENSION_BUFFER;
	pdu.Buffer.NumElements = 4u;
	static constexpr uint32_t kInitDispatch[4] = { 0u, 1u, 1u, 0u };
	D3D11_BUFFER_DESC pid{};
	pid.ByteWidth = 16u;
	pid.Usage     = D3D11_USAGE_IMMUTABLE;
	pid.BindFlags = D3D11_BIND_SHADER_RESOURCE;
	D3D11_SUBRESOURCE_DATA pisd{ kInitDispatch, 0, 0 };
	if (FAILED(m_dev->CreateBuffer(&pdd, nullptr, &m_packDispatchBuf)) ||
	    FAILED(m_dev->CreateUnorderedAccessView(m_packDispatchBuf, &pdu, &m_packDispatchUav)) ||
	    FAILED(m_dev->CreateBuffer(&pid, &pisd, &m_packDispatchInitBuf))) {
		ShutdownMegaDrawResources();
		return false;
	}

	m_sbInitScratch.reserve(128);
	m_megaDrawReady = true;
	LogInfo("RetainedGpu: Super-Bucket Mega-Draw ready (maxRefs=%u x%u, maxSB=%u)", maxRefs, nRingSlots, kMaxSuperBuckets);
	return true;
}

void RetainedGpuRenderer::ShutdownMegaDrawResources()
{
	auto rel = [](auto *&p) { if (p) { p->Release(); p = nullptr; } };
	rel(m_packDispatchInitBuf);
	rel(m_packDispatchUav);
	rel(m_packDispatchBuf);
	for (uint32_t r = 0; r < kRingCount; ++r) {
		rel(m_sbInitArgsBuf[r]);
		rel(m_sbIndirectUav[r]);
		rel(m_sbIndirectBuf[r]);
		rel(m_mergedRefUav[r]);
		rel(m_mergedRefBuf[r]);
	}
	rel(m_visDrawUav);
	rel(m_visDrawSrv);
	rel(m_visDrawBuf);
	rel(m_megaIbSrv);
	rel(m_megaVbSrv);
	m_megaDrawReady = false;
}

bool RetainedGpuRenderer::TryCompileSuperBuckets(CompiledRigidBatch &b, const RetainedDrawSubmit *items,
                                                 uint32_t count, bool canCache, const RetainedFrameEnv &env)
{
	if (!m_megaDrawReady || !canCache)
		return false;

	b.useSuperBuckets  = false;
	b.useDirectPass[0] = false;
	b.useDirectPass[1] = false;
	b.sbSimValid       = false;
	b.sbHiZBaked       = false;
	b.sbCutStatic      = false;
	b.sbTransStatic    = false;
	b.superBuckets[0].clear();
	b.superBuckets[1].clear();
	b.superBuckets[2].clear();
	b.sbCutChunks.clear();
	b.sbTransChunks.clear();
	b.directRefs[0].clear();
	b.directRefs[1].clear();
	b.transRefs.clear();
	for (int i = 0; i < 3; ++i) { m_passDraws[i].clear(); b.drawBase[i] = 0; b.drawCount[i] = 0; b.sbTotalIdx[i] = 0; }

	// Per-pass threshold: keep tiny Pass 0 batches (<= 16 draws) and tiny Pass 1 batches (<= 12 draws) on indexed
	// Graphics queue (0 CS barriers, 100% HW post-transform vertex cache); promote larger passes to Hi-Z Super-Buckets / ordered cutout chunks.
	uint32_t passCnt[2] = { 0u, 0u };
	for (uint32_t i = 0; i < count; ++i) {
		if (items[i].pass == RetainedPass::SolidOpaque)      ++passCnt[0];
		else if (items[i].pass == RetainedPass::AlphaCutout) ++passCnt[1];
	}
	const uint32_t directCap0 = m_isLowEndIgpu ? 1024u : 16u;
	const uint32_t directCap1 = m_isLowEndIgpu ? 512u  : 12u;
	bool directP[2] = {
		(m_identIdsVb != nullptr) && (passCnt[0] <= directCap0),
		(m_identIdsVb != nullptr) && ((passCnt[1] <= directCap1) || !m_shaders.csPackStatic || !m_csCb)
	};

	auto inflateMovingSphere = [&](float sph[4], uint32_t motionId) {
		if (motionId == 0u) return;
		GpuMotionDelta md{};
		if (GetMotionDelta(motionId, md)) {
			const float dpLen = sqrtf(md.negDeltaPos[0] * md.negDeltaPos[0] +
			                          md.negDeltaPos[1] * md.negDeltaPos[1] +
			                          md.negDeltaPos[2] * md.negDeltaPos[2]);
			const float disp = (md.pivot[3] > dpLen) ? md.pivot[3] : dpLen;
			sph[3] += disp * 1.25f + 1.5f;
		} else {
			sph[3] += 8.0f;
		}
	};

	int16_t sbFast[3 * 2 * 64]; memset(sbFast, -1, sizeof(sbFast));
	uint32_t totalIdx0 = 0u;
	for (uint32_t i = 0; i < count; ++i) {
		const RetainedDrawSubmit &in = items[i];
		TexArrayHandle th{};
		if (in.srcTex && (in.flags & 1u))
			th = m_texPool.ResolveOrUpload(in.srcTex, in.texKey, in.texRev, in.texValidMips);

		GpuDrawItem gd{};
		memcpy(gd.worldRow0,   in.worldRow0,   16);
		memcpy(gd.worldRow1,   in.worldRow1,   16);
		memcpy(gd.worldRow2,   in.worldRow2,   16);
		memcpy(gd.boundSphere, in.boundSphere, 16);
		inflateMovingSphere(gd.boundSphere, in.motionId);
		gd.texSlice    = th.Valid() ? th.sliceIdx : 0xFFFFu;
		gd.matColor    = in.matColor;
		gd.flags       = in.flags | PrecomputeRevZHashFlags(in);
		gd.alphaRef    = in.alphaRef;
		gd.sortOrder   = (in.flags & 262144u) ? in.packedLight : in.sortOrder;
		gd.persistSlot = in.persistSlot;
		gd.indexStart  = in.indexStart;
		gd.indexCount  = in.indexCount;
		gd.baseVertex  = in.baseVertex;
		gd.motionId    = in.motionId;
		gd.envPack[0]  = in.envScaleUv;
		gd.envPack[1]  = in.envOffUv;
		gd.envPack[2]  = in.envSpecPack;
		gd.envPack[3]  = in.surfPropPack;
		const uint8_t isCarSh = ((in.flags & (128u | 256u | 65536u | 131072u)) != 0u) ? 1u : 0u;

		if (in.pass == RetainedPass::Transparent) {
			m_passDraws[2].push_back(gd);
			TransDrawRef tr{};
			memcpy(tr.boundSphere, gd.boundSphere, 16);
			tr.indexStart = in.indexStart;
			tr.indexCount = in.indexCount;
			tr.baseVertex = in.baseVertex;
			tr.sortOrder  = in.sortOrder;
			tr.bucketId   = th.bucketId;
			tr.cullMode   = in.cullMode;
			tr.carShader  = isCarSh;
			tr.singleSrv  = th.Valid() ? nullptr : in.srcSrv;
			tr.envSrv     = in.envSrv;
			b.transRefs.push_back(tr);
		} else {
			const int p = (in.pass == RetainedPass::SolidOpaque) ? 0 : 1;
			const uint16_t bid = th.bucketId;
			ID3D11ShaderResourceView *ssrv = th.Valid() ? nullptr : in.srcSrv;

			// Pass 1 (AlphaCutout): ALWAYS populate directRefs[1] in exact submission sortOrder
			// (used directly when <= 12 draws, and as fast-flick fallback when > 12 draws!).
			if (p == 1 || directP[0]) {
				TransDrawRef dr{};
				memcpy(dr.boundSphere, gd.boundSphere, 16);
				dr.indexStart = in.indexStart;
				dr.indexCount = in.indexCount;
				dr.baseVertex = in.baseVertex;
				dr.sortOrder  = static_cast<uint32_t>(m_passDraws[p].size());
				dr.bucketId   = bid;
				dr.cullMode   = in.cullMode;
				dr.carShader  = isCarSh;
				dr.singleSrv  = ssrv;
				dr.envSrv     = in.envSrv;
				b.directRefs[p].push_back(dr);
				m_passDraws[p].push_back(gd);
				continue;
			}

			// Pass 0 Super-bucket keyed by (cullMode, carShader, bucketId, singleSrv, envSrv).
			auto &sbs = b.superBuckets[0];
			const int fastIdx = (!ssrv && !in.envSrv && in.cullMode < 3u && bid < 64u) ? static_cast<int>((in.cullMode * 2u + isCarSh) * 64u + bid) : -1;
			uint32_t sbIdx = static_cast<uint32_t>(sbs.size());
			if (fastIdx >= 0 && sbFast[fastIdx] >= 0) {
				sbIdx = static_cast<uint32_t>(sbFast[fastIdx]);
			} else if (fastIdx < 0) {
				for (uint32_t s = 0; s < sbs.size(); ++s)
					if (sbs[s].cullMode == in.cullMode && sbs[s].carShader == isCarSh && sbs[s].bucketId == bid && sbs[s].singleSrv == ssrv && sbs[s].envSrv == in.envSrv) { sbIdx = s; break; }
			}
			if (sbIdx == sbs.size()) {
				SuperBucket sb{}; sb.bucketId = bid; sb.cullMode = in.cullMode; sb.carShader = isCarSh; sb.singleSrv = ssrv; sb.envSrv = in.envSrv;
				if (fastIdx >= 0 && sbIdx < 32767u) sbFast[fastIdx] = static_cast<int16_t>(sbIdx);
				sbs.push_back(sb);
			}
			sbs[sbIdx].indexCap += in.indexCount;
			totalIdx0 += in.indexCount;
			gd.groupId = sbIdx;
			m_passDraws[0].push_back(gd);
		}
	}

	if (m_passDraws[0].size() > kMaxDrawsPerBatch ||
	    m_passDraws[1].size() > kMaxDrawsPerBatch ||
	    m_passDraws[2].size() > kMaxDrawsPerBatch) {
		return false;
	}
	const uint32_t n0   = static_cast<uint32_t>(m_passDraws[0].size());
	const uint32_t n1   = static_cast<uint32_t>(m_passDraws[1].size());
	const uint32_t n2   = static_cast<uint32_t>(m_passDraws[2].size());
	const uint32_t nSb0 = static_cast<uint32_t>(b.superBuckets[0].size());

	uint32_t effSb0     = directP[0] ? 0u : nSb0;
	uint32_t effIdx0    = directP[0] ? 0u : totalIdx0;
	const uint32_t needDraws = n0 + n1 + n2;
	if (m_frameDrawCursor + needDraws > FrameMaxDraws())
		return false;
	// If Pass 0 exceeds the per-frame Super-Bucket / Merged-Ref budget (e.g. crowded Central Market),
	// fall back cleanly to ReplayCL-compatible Direct Pass 0 instead of aborting ReplayCL with retNoSb!
	if (!directP[0] && (m_frameSbCursor + effSb0 * 2u > kMaxSuperBuckets || m_frameMergedCursor + effIdx0 > MaxMergedRefs())) {
		if (!m_identIdsVb)
			return false;
		directP[0] = true;
		b.directRefs[0].reserve(n0);
		for (uint32_t di = 0; di < n0; ++di) {
			const GpuDrawItem &gd = m_passDraws[0][di];
			const SuperBucket &sb = b.superBuckets[0][gd.groupId];
			TransDrawRef dr{};
			dr.indexStart = gd.indexStart; dr.indexCount = gd.indexCount; dr.baseVertex = gd.baseVertex;
			dr.bucketId   = sb.bucketId;   dr.cullMode   = sb.cullMode;   dr.carShader  = sb.carShader;
			dr.singleSrv  = sb.singleSrv;  dr.envSrv     = sb.envSrv;     dr.sortOrder  = di;
			memcpy(dr.boundSphere, gd.boundSphere, 16);
			b.directRefs[0].push_back(dr);
		}
		b.superBuckets[0].clear();
		effSb0  = 0u;
		effIdx0 = 0u;
	}
	const uint32_t needSbArgs = effSb0 * 2u;
	const uint32_t needRefs0  = effIdx0;
	if (m_frameSbCursor + needSbArgs > kMaxSuperBuckets || m_frameMergedCursor + needRefs0 > MaxMergedRefs())
		return false;

	if (directP[0] && !b.directRefs[0].empty()) {
		std::sort(b.directRefs[0].begin(), b.directRefs[0].end(), [](const TransDrawRef &a, const TransDrawRef &x) {
			if (a.cullMode   != x.cullMode)   return a.cullMode   < x.cullMode;
			if (a.carShader  != x.carShader)  return a.carShader  < x.carShader;
			if (a.envSrv     != x.envSrv)     return a.envSrv     < x.envSrv;
			if (a.bucketId   != x.bucketId)   return a.bucketId   < x.bucketId;
			if (a.singleSrv  != x.singleSrv)  return a.singleSrv  < x.singleSrv;
			if (a.baseVertex != x.baseVertex) return a.baseVertex < x.baseVertex;
			if (a.indexStart != x.indexStart) return a.indexStart < x.indexStart;
			if (a.indexCount != x.indexCount) return a.indexCount < x.indexCount;
			return a.sortOrder < x.sortOrder;
		});
		if (b.directRefs[0].size() == m_passDraws[0].size()) {
			m_drawUploadScratch.resize(n0);
			for (uint32_t i = 0; i < n0; ++i) { m_drawUploadScratch[i] = m_passDraws[0][b.directRefs[0][i].sortOrder]; b.directRefs[0][i].sortOrder = i; }
			memcpy(m_passDraws[0].data(), m_drawUploadScratch.data(), n0 * sizeof(GpuDrawItem));
		}
	}

	// Sort Pass 0 super-buckets by state and assign contiguous mergedBase offsets.
	if (!directP[0] && !b.superBuckets[0].empty()) {
		auto &sbs = b.superBuckets[0];
		const size_t ns = sbs.size();
		m_sortOrder.resize(ns);
		m_sortRemap.resize(ns);
		for (uint32_t i = 0; i < ns; ++i) m_sortOrder[i] = i;
		std::sort(m_sortOrder.begin(), m_sortOrder.end(), [&](uint32_t a, uint32_t idxB) {
			if (sbs[a].cullMode  != sbs[idxB].cullMode)  return sbs[a].cullMode  < sbs[idxB].cullMode;
			if (sbs[a].carShader != sbs[idxB].carShader) return sbs[a].carShader < sbs[idxB].carShader;
			if (sbs[a].envSrv    != sbs[idxB].envSrv)    return sbs[a].envSrv    < sbs[idxB].envSrv;
			if (sbs[a].bucketId  != sbs[idxB].bucketId)  return sbs[a].bucketId  < sbs[idxB].bucketId;
			return sbs[a].singleSrv < sbs[idxB].singleSrv;
		});
		m_sbSortedScratch.resize(ns);
		uint32_t cursor = 0;
		for (uint32_t i = 0; i < ns; ++i) {
			m_sbSortedScratch[i] = sbs[m_sortOrder[i]];
			m_sbSortedScratch[i].mergedBase = cursor;
			cursor += m_sbSortedScratch[i].indexCap;
			m_sortRemap[m_sortOrder[i]] = i;
		}
		sbs.swap(m_sbSortedScratch);
		b.sbTotalIdx[0] = cursor;
		for (auto &d : m_passDraws[0]) {
			d.groupId   = m_sortRemap[d.groupId];
			d.groupBase = sbs[d.groupId].mergedBase;
		}
	}

	// Pass 1 (AlphaCutout): back-to-front distance sort preserves blending of semi-transparent foliage fringes
	// over background trees (zero blue sky halos!) across both SbChunks and fast-flick Direct fallback.
	if (n1 > 1u) SortCutoutBackToFront(b.directRefs[1], env.camPos);
	uint32_t cutTotalIdx = 0u;
	if (!directP[1] && n1 > 0u) {
		const uint32_t availCutRefs = MaxMergedRefs() - (m_frameMergedCursor + needRefs0);
		if (!BuildCutoutStaticChunks(b, env, availCutRefs, cutTotalIdx)) {
			directP[1]  = true;
			cutTotalIdx = 0u;
		}
	}
	uint32_t transTotalIdx = 0u;
	bool packTransStatic = false;
	if (n2 > 4u && m_shaders.csPackStatic && m_csCb) {
		const uint32_t usedRefs = m_frameMergedCursor + needRefs0 + cutTotalIdx;
		if (usedRefs < MaxMergedRefs()) {
			packTransStatic = BuildTransStaticChunks(b, env, MaxMergedRefs() - usedRefs, transTotalIdx);
			if (!packTransStatic) transTotalIdx = 0u;
		}
	}
	b.useDirectPass[0] = directP[0];
	b.useDirectPass[1] = directP[1];

	uint32_t drawCursor = m_frameDrawCursor;
	m_frameDrawCursor += needDraws;

	const uint32_t passN[3] = { n0, n1, n2 };
	if (m_useDefaultSrvRing && needDraws > 0u) {
		m_drawUploadScratch.resize(needDraws);
		const uint32_t baseDraw = drawCursor;
		uint32_t off = 0u;
		for (int p = 0; p < 3; ++p) {
			b.drawBase[p]  = drawCursor;
			b.drawCount[p] = passN[p];
			if (passN[p] > 0) {
				memcpy(m_drawUploadScratch.data() + off, m_passDraws[p].data(), passN[p] * sizeof(GpuDrawItem));
				off += passN[p];
				drawCursor += passN[p];
			}
		}
		UploadDrawItems(baseDraw, m_drawUploadScratch.data(), needDraws);
	} else {
		for (int p = 0; p < 3; ++p) {
			b.drawBase[p]  = drawCursor;
			b.drawCount[p] = passN[p];
			if (passN[p] > 0) {
				UploadDrawItems(drawCursor, m_passDraws[p].data(), passN[p]);
				drawCursor += passN[p];
			}
		}
	}

	// Sub-allocate non-overlapping per-frame SuperBucket indirect slots & merged ref spans (0 collision on Replay!).
	b.sbArgBaseP0     = m_frameSbCursor;
	b.sbArgBaseP1     = m_frameSbCursor + effSb0;
	m_frameSbCursor  += needSbArgs;

	b.sbMergedBaseP0    = m_frameMergedCursor;
	b.sbMergedBaseCut   = m_frameMergedCursor + needRefs0;
	b.sbMergedBaseTrans = m_frameMergedCursor + needRefs0 + cutTotalIdx;
	m_frameMergedCursor += needRefs0 + cutTotalIdx + transTotalIdx;

	if (needSbArgs > 0) {
		m_sbInitScratch.resize(needSbArgs);
		for (uint32_t s = 0; s < effSb0; ++s) {
			const uint32_t sbStart = b.sbMergedBaseP0 + b.superBuckets[0][s].mergedBase;
			m_sbInitScratch[s]          = { 0u, 1u, sbStart, 0u };
			m_sbInitScratch[effSb0 + s] = { 0u, 1u, sbStart, 0u };
		}
		UploadSbInitArgs(b.sbArgBaseP0, m_sbInitScratch.data(), needSbArgs);
	}

	const bool doPackCut   = (!directP[1] && n1 > 0u && cutTotalIdx > 0u);
	const bool doPackTrans = (packTransStatic && n2 > 0u && transTotalIdx > 0u);
	if (!directP[1] && n1 > 0u) {
		for (SbChunk &ch : b.sbCutChunks) ch.startVertex += b.sbMergedBaseCut;
		b.sbCutStatic   = true;
		b.sbTotalIdx[1] = cutTotalIdx;
	}
	if (packTransStatic && n2 > 0u) {
		for (SbChunk &ch : b.sbTransChunks) ch.startVertex += b.sbMergedBaseTrans;
		b.sbTransStatic = true;
		b.sbTotalIdx[2] = transTotalIdx;
	}
	if ((doPackCut || doPackTrans) && m_prepSkipDraw && !m_useDefaultSrvRing) {
		if (doPackCut)   m_pendingPackJobs.push_back({ n1, b.sbMergedBaseCut, b.drawBase[1] });
		if (doPackTrans) m_pendingPackJobs.push_back({ n2, b.sbMergedBaseTrans, b.drawBase[2] });
	} else if (doPackCut || doPackTrans) {
		ID3D11Buffer *nullVb = nullptr;
		UINT z = 0u;
		m_ctx->IASetVertexBuffers(0, 1, &nullVb, &z, &z);
		m_ctx->CSSetShader(m_shaders.csPackStatic, nullptr, 0);
		m_ctx->CSSetConstantBuffers(1, 1, &m_csCb);
		m_ctx->CSSetShaderResources(0, 1, &m_drawSrv[m_ringIdx]);
		m_ctx->CSSetShaderResources(5, 1, &m_megaIbSrv);
		m_ctx->CSSetUnorderedAccessViews(6, 1, &m_mergedRefUav[MergedSlot()], nullptr);
		if (doPackCut) {
			RetainedCsCB csCb{};
			csCb.csCounts[0] = n1; csCb.csCounts[1] = b.sbMergedBaseCut; csCb.csCounts[3] = b.drawBase[1];
			UploadCsCb(csCb);
			m_ctx->Dispatch(n1, 1u, 1u);
		}
		if (doPackTrans) {
			RetainedCsCB csCb{};
			csCb.csCounts[0] = n2; csCb.csCounts[1] = b.sbMergedBaseTrans; csCb.csCounts[3] = b.drawBase[2];
			UploadCsCb(csCb);
			m_ctx->Dispatch(n2, 1u, 1u);
		}
		ID3D11ShaderResourceView *nullSrv = nullptr;
		ID3D11UnorderedAccessView *nullUav = nullptr;
		m_ctx->CSSetShaderResources(0, 1, &nullSrv);
		m_ctx->CSSetShaderResources(5, 1, &nullSrv);
		m_ctx->CSSetUnorderedAccessViews(6, 1, &nullUav, nullptr);
	}

	b.sbCullView  = env.view;
	b.sbCullProj  = env.proj;
	b.sbRawProj11 = env.proj._11;
	b.sbWideScale = ActiveWideScale();
	memcpy(b.sbCullCamPos, env.camPos, 12);
	b.useSuperBuckets = true;
	if (m_texPool.Epoch() != m_cachedPoolEpoch)
		m_frameCacheValid = false;
	return true;
}

void RetainedGpuRenderer::BindRigidMaterialState(RigidBindState &st, uint8_t cullMode, uint16_t bucketId,
                                                 ID3D11ShaderResourceView *singleSrv, ID3D11ShaderResourceView *envSrv,
                                                 uint8_t carShader, bool opaqueEarlyZ)
{
	if (cullMode != st.curCull) {
		st.curCull = cullMode;
		m_ctx->RSSetState((cullMode == 1u) ? m_rsCullNone : ((cullMode == 2u) ? m_rsCullCw : m_rsCullCcw));
	}
	if (carShader != 0u && envSrv != st.curEnv) {
		st.curEnv = envSrv;
		m_ctx->PSSetShaderResources(5, 1, &envSrv);
	}
	const bool msaaCut = m_rtIsMsaa && !opaqueEarlyZ && (st.curDs == m_dsWrite);
	if (bucketId != TexArrayHandle::kInvalidBucket) {
		ID3D11PixelShader *wantPs = (carShader != 0u && m_shaders.psArrayCar)
			? m_shaders.psArrayCar
			: ((opaqueEarlyZ && m_shaders.psArrayOpaque) ? m_shaders.psArrayOpaque
			   : ((msaaCut && m_shaders.psArrayMsaa) ? m_shaders.psArrayMsaa : m_shaders.psArray));
		if (st.curPs != wantPs) {
			st.curPs = wantPs;
			m_ctx->PSSetShader(wantPs, nullptr, 0);
		}
		if (st.curIsSingle || bucketId != st.curBucket) {
			st.curIsSingle = false;
			st.curBucket   = bucketId;
			ID3D11ShaderResourceView *srv = m_texPool.BucketSrv(bucketId);
			m_ctx->PSSetShaderResources(2, 1, &srv);
		}
	} else {
		ID3D11PixelShader *wantPs = (carShader != 0u && m_shaders.psSingleCar)
			? m_shaders.psSingleCar
			: ((opaqueEarlyZ && m_shaders.psSingleOpaque) ? m_shaders.psSingleOpaque
			   : ((msaaCut && m_shaders.psSingleMsaa) ? m_shaders.psSingleMsaa : m_shaders.psSingle));
		if (st.curPs != wantPs) {
			st.curPs = wantPs;
			m_ctx->PSSetShader(wantPs, nullptr, 0);
		}
		if (!st.curIsSingle || singleSrv != st.curSingle) {
			st.curIsSingle = true;
			st.curSingle   = singleSrv;
			m_ctx->PSSetShaderResources(3, 1, &singleSrv);
		}
	}
}

void RetainedGpuRenderer::DrawSuperBucketsOnly(const std::vector<SuperBucket> &sbs, uint32_t sbArgBase,
                                               ID3D11BlendState *bs, ID3D11DepthStencilState *ds,
                                               bool opaqueEarlyZ, RigidBindState &st, bool bindPipeline)
{
	if (sbs.empty())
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
	if (st.curSmp != wantSmp) { st.curSmp = wantSmp; m_ctx->PSSetSamplers(0, 1, &wantSmp); }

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
	const uint32_t nSb = static_cast<uint32_t>(sbs.size());
	for (uint32_t s = 0; s < nSb; ++s) {
		const SuperBucket &sb = sbs[s];
		const bool useSlim = allowSlim && (sb.carShader == 0u) &&
		                     (sb.bucketId != TexArrayHandle::kInvalidBucket);
		if (useSlim) {
			if (st.curVs != m_shaders.vsMergedOpaque) {
				st.curVs = m_shaders.vsMergedOpaque;
				m_ctx->VSSetShader(st.curVs, nullptr, 0);
			}
			if (sb.cullMode != st.curCull) {
				st.curCull = sb.cullMode;
				m_ctx->RSSetState((sb.cullMode == 1u) ? m_rsCullNone : ((sb.cullMode == 2u) ? m_rsCullCw : m_rsCullCcw));
			}
			if (st.curPs != m_shaders.psArrayMergedOpaque) {
				st.curPs = m_shaders.psArrayMergedOpaque;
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
		m_ctx->DrawInstancedIndirect(m_sbIndirectBuf[MergedSlot()], (sbArgBase + s) * static_cast<uint32_t>(sizeof(SbIndirectArgs)));
		++m_lastDrawCalls;
		++m_frameDrawCalls;
	}
}

void RetainedGpuRenderer::RunSuperBucketCullAndDraw(uint32_t phase, uint32_t drawBase, uint32_t drawCount,
                                                    uint32_t sbArgBase, uint32_t p0ArgBase, uint32_t mergedPassBase,
                                                    const std::vector<SuperBucket> &sbs,
                                                    ID3D11BlendState *bs, ID3D11DepthStencilState *ds,
                                                    bool useHiZ, bool opaqueEarlyZ,
                                                    bool snapStats, uint32_t snapSlot)
{
	if (m_recordingReplayCl) { AbortCl("retSbCull"); return; }
	if (drawCount == 0 || sbs.empty())
		return;

	const uint32_t nDraws = (std::min)(drawCount, kMaxDrawsPerBatch);
	const uint32_t nSb    = static_cast<uint32_t>(sbs.size());

	const uint32_t ms = MergedSlot();
	// 1) GPU-local reset of this pass's super-bucket indirect args + 16-byte DispatchIndirect counter.
	const uint32_t argByteOff = sbArgBase * static_cast<uint32_t>(sizeof(SbIndirectArgs));
	D3D11_BOX srcBox{ argByteOff, 0, 0, argByteOff + nSb * static_cast<uint32_t>(sizeof(SbIndirectArgs)), 1, 1 };
	m_ctx->CopySubresourceRegion(m_sbIndirectBuf[ms], 0, argByteOff, 0, 0, m_sbInitArgsBuf[m_ringIdx], 0, &srcBox);
	m_ctx->CopyResource(m_packDispatchBuf, m_packDispatchInitBuf);

	RetainedCsCB csCb{};
	csCb.csCounts[0] = nDraws;
	csCb.csCounts[1] = phase;
	csCb.csCounts[2] = kHiZMips;
	csCb.csCounts[3] = drawBase;
	csCb.csParams[0] = (useHiZ && m_hiZValid) ? 1.0f : 0.0f;
	csCb.csParams[1] = BitCastU32ToFloat(p0ArgBase);
	csCb.csParams[2] = BitCastU32ToFloat(MaxMergedRefs());
	csCb.csDims[0]   = static_cast<float>(m_hiZW ? m_hiZW : 1u);
	csCb.csDims[1]   = static_cast<float>(m_hiZH ? m_hiZH : 1u);
	csCb.csDims[2]   = BitCastU32ToFloat(sbArgBase);
	csCb.csDims[3]   = BitCastU32ToFloat(mergedPassBase);
	UploadCsCb(csCb);

	// Ensure m_mergedRefBuf is unbound from IA before CS writes it.
	ID3D11Buffer *nullVb = nullptr;
	UINT z = 0;
	m_ctx->IASetVertexBuffers(0, 1, &nullVb, &z, &z);

	// 2) Dispatch 1: Frustum + Hi-Z cull all draws -> build visible-draw list + super-bucket vertex counts.
	ID3D11Buffer *csCbs[2] = { m_curFrameCb, m_csCb };
	ID3D11ShaderResourceView *cullSrvs[2] = { m_drawSrv[m_ringIdx], (useHiZ && m_hiZValid) ? m_hiZFullSrv : nullptr };
	ID3D11UnorderedAccessView *cullUavs[6] = {
		m_visPrevUav, nullptr, m_sbIndirectUav[ms], m_drawnP0Uav, m_visDrawUav, m_packDispatchUav
	};
	m_ctx->CSSetShader(m_shaders.csCullSB, nullptr, 0);
	m_ctx->CSSetConstantBuffers(0, 2, csCbs);
	m_ctx->CSSetShaderResources(0, 2, cullSrvs);
	m_ctx->CSSetUnorderedAccessViews(0, 6, cullUavs, nullptr);
	m_ctx->Dispatch((nDraws + 63u) / 64u, 1u, 1u);
	ID3D11ShaderResourceView *nullSrvs7[7] = {}; ID3D11UnorderedAccessView *nullUavs7[7] = {};
	m_ctx->CSSetShaderResources(0, 2, nullSrvs7); m_ctx->CSSetUnorderedAccessViews(0, 6, nullUavs7, nullptr);
	if (snapStats && snapSlot < 2u && m_cullStage[snapSlot]) {
		D3D11_BOX bx{ 0, 0, 0, 4u, 1, 1 };
		m_ctx->CopySubresourceRegion(m_cullStage[snapSlot], 0, 0, 0, 0, m_packDispatchBuf, 0, &bx);
	}
	ID3D11ShaderResourceView *packSrvs[2] = { m_megaIbSrv, m_visDrawSrv };
	m_ctx->CSSetShader(m_shaders.csPackRefs, nullptr, 0);
	m_ctx->CSSetShaderResources(5, 2, packSrvs);
	m_ctx->CSSetUnorderedAccessViews(6, 1, &m_mergedRefUav[ms], nullptr);
	m_ctx->DispatchIndirect(m_packDispatchBuf, 0u);
	m_ctx->CSSetShaderResources(5, 2, nullSrvs7); m_ctx->CSSetUnorderedAccessViews(6, 1, nullUavs7, nullptr);
	RigidBindState st{};
	DrawSuperBucketsOnly(sbs, sbArgBase, bs, ds, opaqueEarlyZ, st, true);
	ID3D11ShaderResourceView *nullSrvs[4] = {};
	m_ctx->PSSetShaderResources(2, 4, nullSrvs); m_ctx->VSSetShaderResources(0, 1, nullSrvs); m_ctx->VSSetShaderResources(7, 1, nullSrvs);
}

void RetainedGpuRenderer::MergeSuperBucketP1IntoP0(uint32_t sbArgBaseP0, uint32_t sbArgBaseP1, uint32_t nSb)
{
	const uint32_t ms = MergedSlot();
	if (m_recordingReplayCl || !m_ctx || !m_shaders.csPackRefs || !m_sbIndirectUav[ms] || nSb == 0u) return;
	RetainedCsCB csCb{};
	csCb.csCounts[0] = nSb; csCb.csCounts[3] = 0xFFFFFFFFu;
	csCb.csParams[1] = BitCastU32ToFloat(sbArgBaseP1); csCb.csDims[2] = BitCastU32ToFloat(sbArgBaseP0);
	UploadCsCb(csCb);
	m_ctx->CSSetShader(m_shaders.csPackRefs, nullptr, 0);
	m_ctx->CSSetConstantBuffers(1, 1, &m_csCb);
	m_ctx->CSSetUnorderedAccessViews(2, 1, &m_sbIndirectUav[ms], nullptr);
	m_ctx->Dispatch((nSb + 63u) / 64u, 1u, 1u);
	ID3D11UnorderedAccessView *nullUav = nullptr; m_ctx->CSSetUnorderedAccessViews(2, 1, &nullUav, nullptr);
}

void RetainedGpuRenderer::DrawDirectSmallPass(const FrameCB &baseCb, const std::vector<TransDrawRef> &refs,
                                              uint32_t drawBase, ID3D11BlendState *bs,
                                              ID3D11DepthStencilState *ds, bool opaqueEarlyZ, bool uploadCb)
{
	if (refs.empty() || !m_identIdsVb)
		return;

	if (uploadCb) {
		if (m_recordingReplayCl) { AbortCl("retSmallCb"); return; }
		D3D11_MAPPED_SUBRESOURCE ms{};
		if (m_curFrameCb && SUCCEEDED(m_ctx->Map(m_curFrameCb, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
			if (ms.pData) memcpy(ms.pData, &baseCb, sizeof(baseCb));
			m_ctx->Unmap(m_curFrameCb, 0);
			++m_frameMapCalls;
		}
	}

	ID3D11Buffer *vbs[2] = { m_megaVb, m_identIdsVb };
	UINT strides[2]      = { sizeof(CanonicalRigidVertex), sizeof(uint32_t) };
	UINT offsets[2]      = { 0, 0 };
	m_ctx->IASetInputLayout(m_shaders.ilRigid);
	m_ctx->IASetVertexBuffers(0, 2, vbs, strides, offsets);
	m_ctx->IASetIndexBuffer(m_megaIb, DXGI_FORMAT_R32_UINT, 0);
	m_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

	m_ctx->VSSetShader(m_shaders.vsRigid, nullptr, 0);
	m_ctx->VSSetConstantBuffers(0, 1, &m_curFrameCb);
	m_ctx->VSSetShaderResources(0, 1, &m_drawSrv[m_ringIdx]);
	if (m_motionSrv[m_ringIdx]) m_ctx->VSSetShaderResources(7, 1, &m_motionSrv[m_ringIdx]);
	m_ctx->PSSetConstantBuffers(0, 1, &m_curFrameCb);
	ID3D11SamplerState *smp = (!opaqueEarlyZ && ds == m_dsWrite) ? ActiveCutoutSampler() : ActiveWorldSampler();
	m_ctx->PSSetSamplers(0, 1, &smp);

	float bf[4] = {};
	m_ctx->OMSetBlendState(bs, bf, 0xFFFFFFFFu);
	m_ctx->OMSetDepthStencilState(ds, 0);

	RigidBindState st{}; st.curDs = ds;
	const size_t nRefs = refs.size();
	for (size_t i = 0; i < nRefs; ) {
		const TransDrawRef &r = refs[i];
		if (!m_recordingReplayCl && !SmallSphereInFrustum(r.boundSphere, baseCb.frustumPlanes)) { ++i; continue; }
		uint32_t run = 1u;
		while (i + run < nRefs) {
			const TransDrawRef &nx = refs[i + run];
			if (nx.sortOrder != r.sortOrder + run || nx.baseVertex != r.baseVertex || nx.indexStart != r.indexStart || nx.indexCount != r.indexCount ||
			    nx.cullMode != r.cullMode || nx.bucketId != r.bucketId || nx.singleSrv != r.singleSrv || nx.envSrv != r.envSrv || nx.carShader != r.carShader) break;
			if (!m_recordingReplayCl && !SmallSphereInFrustum(nx.boundSphere, baseCb.frustumPlanes)) break;
			++run;
		}
		BindRigidMaterialState(st, r.cullMode, r.bucketId, r.singleSrv, r.envSrv, r.carShader, opaqueEarlyZ);
		m_ctx->DrawIndexedInstanced(r.indexCount, run, r.indexStart, static_cast<INT>(r.baseVertex), drawBase + r.sortOrder);
		++m_lastDrawCalls; ++m_frameDrawCalls; i += run;
	}

	ID3D11ShaderResourceView *nullSrvs[4] = {};
	m_ctx->PSSetShaderResources(2, 4, nullSrvs);
	m_ctx->VSSetShaderResources(0, 1, nullSrvs);
	m_ctx->VSSetShaderResources(7, 1, nullSrvs);
}

bool RetainedGpuRenderer::ExecuteSuperBucketBatch(const FrameCB &baseCb, const RetainedFrameEnv &env,
                                                  CompiledRigidBatch &b, ID3D11RenderTargetView *curRtv,
                                                  ID3D11DepthStencilView *curDsv,
                                                  ID3D11ShaderResourceView *depthSrv, bool isReplay, bool doHiZ)
{
	const bool inWideGuard    = isReplay && IsReplayViewInWideGuardEnv(b.sbCullView, b.sbCullProj, b.sbCullCamPos, b.sbWideScale, b.sbHiZBaked, env);
	const bool canReuseSb     = b.sbSimValid && inWideGuard;
	const bool hiZBuiltBefore = m_hiZBuiltThisFrame;
	uint8_t hiZPath = 0u; // 0=Direct, 1=WideGuardReuseSB, 2=ReplayFlickCull, 3=TwoPhaseHiZ, 4=SinglePhaseHiZ
	RigidBindState st{};
	bool sbPipeBound = false;

	// Pass 0 (SolidOpaque): <= 16 draws stay indexed; > 16 draws use Wide-Frustum Sim-Baked 2-Phase Hi-Z
	// Super-Buckets with Zero-Barrier Replay Reuse (0 CS, 0 BuildHiZ, 0 barriers within +-9.6 deg & <= 0.35m!).
	if (b.drawCount[0] > 0) {
		if (b.useDirectPass[0]) {
			hiZPath = 0u;
			DrawDirectSmallPass(baseCb, b.directRefs[0], b.drawBase[0], m_bsOpaque, m_dsWrite, true, false);
		} else if (canReuseSb) {
			hiZPath = 1u;
			DrawSuperBucketsOnly(b.superBuckets[0], b.sbArgBaseP0, m_bsOpaque, m_dsWrite, true, st, true);
			sbPipeBound = true;
			m_hiZBuiltThisFrame = true;
		} else if (isReplay) {
			if (m_recordingReplayCl) {
				AbortCl("retWideGuard");
				return false;
			}
			// Fast mouse flick (> 9.6 deg or > 0.35m within 1 Sim tick): 1-pass frustum-only re-cull centered on
			// live view (0 BuildHiZ on Replay) and re-arm zero-barrier reuse for remaining Replays of this tick.
			hiZPath = 2u;
			RunSuperBucketCullAndDraw(2u, b.drawBase[0], b.drawCount[0],
			                          b.sbArgBaseP0, b.sbArgBaseP0, b.sbMergedBaseP0, b.superBuckets[0],
			                          m_bsOpaque, m_dsWrite, false, true, false, 0u);
			b.sbCullView = env.view;
			b.sbCullProj = env.proj;
			b.sbWideScale = ActiveWideScale();
			memcpy(b.sbCullCamPos, env.camPos, 12);
			b.sbSimValid    = true;
			b.sbHiZBaked    = false;
			if (!inWideGuard) { b.sbCutStatic = false; b.sbTransStatic = false; }
		} else {
			if (m_recordingReplayCl) {
				AbortCl("retSimPath");
				return false;
			}
			if (!m_useDefaultSrvRing) PollHiZCullStats();
			const bool wantStats = !m_useDefaultSrvRing && (UiIsHudVisible() || UiIsMenuOpen() || IsDebugSessionActive());
			const uint32_t snapEvery = IsDebugSessionActive() ? 10u : (wantStats ? 45u : 60u);
			bool snapNow = !m_useDefaultSrvRing && !m_cullPending && m_cullStage[0] && m_cullStage[1] && (m_cullFrameCnt >= snapEvery);

			if (doHiZ && !m_hiZBuiltThisFrame && ShouldRunTwoPhaseHiZ(b.drawCount[0], snapNow)) {
				hiZPath = 3u;
				RunSuperBucketCullAndDraw(0u, b.drawBase[0], b.drawCount[0],
				                          b.sbArgBaseP0, b.sbArgBaseP0, b.sbMergedBaseP0, b.superBuckets[0],
				                          m_bsOpaque, m_dsWrite, false, true, snapNow, 0u);
				m_ctx->OMSetRenderTargets(1, &curRtv, nullptr);
				BuildHiZ(depthSrv, env.rtWidth, env.rtHeight, env);
				m_hiZBuiltThisFrame = true;
				m_ctx->OMSetRenderTargets(1, &curRtv, curDsv);
				RunSuperBucketCullAndDraw(1u, b.drawBase[0], b.drawCount[0],
				                          b.sbArgBaseP1, b.sbArgBaseP0, b.sbMergedBaseP0, b.superBuckets[0],
				                          m_bsOpaque, m_dsWrite, true, true, snapNow, 1u);
				MergeSuperBucketP1IntoP0(b.sbArgBaseP0, b.sbArgBaseP1, static_cast<uint32_t>(b.superBuckets[0].size()));
				b.sbSimValid = true;
				b.sbHiZBaked = true;
				if (snapNow) {
					m_cullUsedSbStats = true;
					m_cullGroups[0]   = 1u;
					m_cullGroups[1]   = 1u;
					m_cullSubmitted   = b.drawCount[0];
					m_cullFrameCnt    = 0;
					m_cullPending     = true;
				}
			} else {
				hiZPath = 4u;
				const bool sameHiZ = doHiZ && IsSameHiZView(env, depthSrv);
				RunSuperBucketCullAndDraw(2u, b.drawBase[0], b.drawCount[0],
				                          b.sbArgBaseP0, b.sbArgBaseP0, b.sbMergedBaseP0, b.superBuckets[0],
				                          m_bsOpaque, m_dsWrite, sameHiZ, true, snapNow && sameHiZ && b.drawCount[0] >= 16u, 0u);
				b.sbSimValid = true;
				b.sbHiZBaked = sameHiZ;
				if (snapNow && sameHiZ && b.drawCount[0] >= 16u) {
					m_cullUsedSbStats = true;
					m_cullGroups[0]   = 1u;
					m_cullGroups[1]   = 0u;
					m_cullSubmitted   = b.drawCount[0];
					m_cullFrameCnt    = 0;
					m_cullPending     = true;
				}
			}
			b.sbCullView = env.view;
			b.sbCullProj = env.proj;
			b.sbWideScale = ActiveWideScale();
			memcpy(b.sbCullCamPos, env.camPos, 12);
		}
	}

	// Pass 1 (AlphaCutout): ordered Sim-baked static chunks (0 CS, 0 foliage flicker); exact-order direct fallback on small batches / fast flicks.
	const bool useStaticCut = b.sbCutStatic && (!isReplay || inWideGuard);
	if (b.drawCount[1] > 0) {
		if (useStaticCut) {
			DrawStaticSuperBuckets(baseCb, b.sbCutChunks, b.superBuckets[1], m_bsAlpha, m_dsWrite, false, st, !sbPipeBound);
			sbPipeBound = true;
		} else {
			DrawDirectSmallPass(baseCb, b.directRefs[1], b.drawBase[1], m_bsAlpha, m_dsWrite, false, false);
			sbPipeBound = false;
			st = RigidBindState{};
		}
	}

	// Pass 2 (Transparent): back-to-front Sim-baked static chunks (0 extra VB/SRV binds when camera moved <= 0.5m).
	bool transHandled = false;
	if (b.drawCount[2] > 0 && b.sbTransStatic && (!isReplay || inWideGuard)) {
		const float tdx = baseCb.camPosDn[0] - b.lastSortCam[0];
		const float tdy = baseCb.camPosDn[1] - b.lastSortCam[1];
		const float tdz = baseCb.camPosDn[2] - b.lastSortCam[2];
		if ((tdx * tdx + tdy * tdy + tdz * tdz) <= 12.25f) {
			if (m_recordingReplayCl) {
				m_clHasTrans       = true;
				m_clTransCamPos[0] = baseCb.camPosDn[0];
				m_clTransCamPos[1] = baseCb.camPosDn[1];
				m_clTransCamPos[2] = baseCb.camPosDn[2];
			}
			DrawStaticSuperBuckets(baseCb, b.sbTransChunks, b.superBuckets[2], m_bsAlpha, m_dsReadOnly, false, st, !sbPipeBound);
			transHandled = true;
		}
	}

	// Unbind PS t2..t5 (Texture2DArray/single/env) & VS t0/t7 before next Map(NO_OVERWRITE) or PsFfp!
	ID3D11ShaderResourceView *nullSrvs[4] = {};
	m_ctx->PSSetShaderResources(2, 4, nullSrvs);
	m_ctx->VSSetShaderResources(0, 1, nullSrvs);
	m_ctx->VSSetShaderResources(7, 1, nullSrvs);

	mc::DebugSessionRecordSbExec(hiZPath, isReplay, false, false, 0u);
	if (mc::IsRenderDebugRecording()) { LARGE_INTEGER qNow{}; QueryPerformanceCounter(&qNow);
		mc::RndDbgBatchExec ev{};
		ev.qpc = qNow.QuadPart; ev.frameSeq = m_curFrameSeq; ev.cmdOff = b.cmdOff;
		ev.drawCount[0] = b.drawCount[0]; ev.drawCount[1] = b.drawCount[1]; ev.drawCount[2] = b.drawCount[2];
		ev.sbCount[0] = static_cast<uint32_t>(b.superBuckets[0].size()); ev.sbCount[1] = static_cast<uint32_t>(b.superBuckets[1].size());
		ev.sbTotalIdx[0] = b.sbTotalIdx[0]; ev.sbTotalIdx[1] = b.sbTotalIdx[1];
		ev.lastDrawCalls = m_lastDrawCalls; ev.texPoolEpoch = m_texPool.Epoch();
		ev.isReplay = isReplay ? 1u : 0u; ev.hiZPath = hiZPath;
		ev.directP0 = b.useDirectPass[0] ? 1u : 0u; ev.directP1 = useStaticCut ? 0u : 1u;
		ev.sameView = canReuseSb ? 1u : 0u; ev.hiZValid = m_hiZValid ? 1u : 0u; ev.hiZBuiltBefore = hiZBuiltBefore ? 1u : 0u;
		ev.ringIdx = static_cast<uint8_t>(m_ringIdx); ev.dnBalance = env.dnBalance; ev.subTickBack = m_subTickBackAlpha;
		ev.fogStart = env.fogStart; ev.fogEnd = env.fogEnd;
		ev.proj11 = env.proj._11; ev.proj33 = env.proj._33; ev.proj43 = env.proj._43;
		memcpy(ev.camPos, env.camPos, 12);
		ev.camFwd[0] = env.view._13; ev.camFwd[1] = env.view._23; ev.camFwd[2] = env.view._33;
		mc::RenderDebugRecordBatchExec(ev);
	}
	return transHandled;
}

} // namespace mc::gfx
