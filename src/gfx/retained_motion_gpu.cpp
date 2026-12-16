// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "retained_gpu.h"
#include "../core/log.h"
#include "../input/camera_1000hz.h"
#include "../retained/local_live_pose.h"

#include <algorithm>
#include <string.h>

namespace mc::gfx {

bool RetainedGpuRenderer::InitMotionResources()
{
	if (!m_dev) return false;
	D3D11_BUFFER_DESC bd{};
	bd.ByteWidth           = kMaxMotionEntities * sizeof(GpuMotionDelta);
	bd.Usage               = m_useDefaultSrvRing ? D3D11_USAGE_DEFAULT : D3D11_USAGE_DYNAMIC;
	bd.BindFlags           = D3D11_BIND_SHADER_RESOURCE;
	bd.CPUAccessFlags      = m_useDefaultSrvRing ? 0u : D3D11_CPU_ACCESS_WRITE;
	bd.MiscFlags           = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
	bd.StructureByteStride = sizeof(GpuMotionDelta);

	D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
	sd.Format              = DXGI_FORMAT_UNKNOWN;
	sd.ViewDimension       = D3D11_SRV_DIMENSION_BUFFER;
	sd.Buffer.FirstElement = 0;
	sd.Buffer.NumElements  = kMaxMotionEntities;

	GpuMotionDelta ident{};
	ident.backQuat[3] = 1.0f;
	m_motionCpuBase.assign(1u, ident);
	m_motionCpuCache.assign(1u, ident);

	for (uint32_t i = 0; i < m_ringCount; ++i) {
		if (FAILED(m_dev->CreateBuffer(&bd, nullptr, &m_motionBuf[i])) || !m_motionBuf[i] ||
		    FAILED(m_dev->CreateShaderResourceView(m_motionBuf[i], &sd, &m_motionSrv[i])) || !m_motionSrv[i]) {
			LogWarn("RetainedGpu: MotionDelta buffer creation failed (slot=%u)", i);
			ShutdownMotionResources();
			return false;
		}
		if (m_ctx) {
			if (m_useDefaultSrvRing) {
				const D3D11_BOX bx{ 0u, 0u, 0u, static_cast<UINT>(sizeof(ident)), 1u, 1u };
				m_ctx->UpdateSubresource(m_motionBuf[i], 0, &bx, &ident, 0, 0);
			} else {
				D3D11_MAPPED_SUBRESOURCE ms{};
				if (SUCCEEDED(m_ctx->Map(m_motionBuf[i], 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
					if (ms.pData) memcpy(ms.pData, &ident, sizeof(ident));
					m_ctx->Unmap(m_motionBuf[i], 0);
				}
			}
		}
	}
	return true;
}

void RetainedGpuRenderer::ShutdownMotionResources()
{
	for (uint32_t i = 0; i < kRingCount; ++i) {
		if (m_motionSrv[i]) { m_motionSrv[i]->Release(); m_motionSrv[i] = nullptr; }
		if (m_motionBuf[i]) { m_motionBuf[i]->Release(); m_motionBuf[i] = nullptr; }
	}
	m_motionCpuBase.clear();
	m_motionCpuCache.clear();
}

void RetainedGpuRenderer::UploadMotionDeltas(const GpuMotionDelta *deltas, uint32_t count)
{
	if (!m_ctx || !deltas || count == 0) return;
	const uint32_t clamped = (std::min)(count, kMaxMotionEntities);
	m_motionCpuBase.assign(deltas, deltas + clamped);
	m_motionCpuCache = m_motionCpuBase;
	ID3D11Buffer *buf = m_motionBuf[m_ringIdx];
	if (!buf) return;
	if (m_useDefaultSrvRing) {
		const D3D11_BOX bx{ 0u, 0u, 0u, clamped * static_cast<UINT>(sizeof(GpuMotionDelta)), 1u, 1u };
		m_ctx->UpdateSubresource(buf, 0, &bx, deltas, 0, 0);
		m_motionBufDiscarded = true;
	} else {
		D3D11_MAPPED_SUBRESOURCE ms{};
		if (SUCCEEDED(m_ctx->Map(buf, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
			if (ms.pData) memcpy(ms.pData, deltas, static_cast<size_t>(clamped) * sizeof(GpuMotionDelta));
			m_ctx->Unmap(buf, 0);
			m_motionBufDiscarded = true;
		}
	}
	// On origIdle() (isReplay==false), patch local weapon/vehicle slots ONLY when Camera is also on the live timeline!
	// When liveViewOverride==nullptr (e.g. MaxFps <= SimHz / downsample), camera+world+ped+weapon are already 1:1 synced.
	if (!m_prepSkipDraw && m_curHasLiveView && mc::retained::HasLocalLivePose())
		ApplyLiveLocalMotionOverrides();
}

bool RetainedGpuRenderer::GetMotionDelta(uint32_t motionId, GpuMotionDelta &out) const
{
	if (motionId == 0u || motionId >= m_motionCpuCache.size())
		return false;
	out = m_motionCpuCache[motionId];
	return true;
}

void RetainedGpuRenderer::ApplyLiveLocalMotionOverrides(ID3D11DeviceContext *ctxOverride, uint32_t frameSeqOverride)
{
	ID3D11DeviceContext *ctx = ctxOverride ? ctxOverride : m_ctx;
	if (!ctx || m_motionCpuBase.size() <= 1u || !mc::retained::HasLocalLivePose())
		return;
	ID3D11Buffer *buf = m_motionBuf[m_ringIdx];
	if (!buf) return;
	const uint32_t fSeq = (frameSeqOverride != 0u) ? frameSeqOverride : m_curFrameSeq;

	int64_t evalQpc = mc::input::Camera1000Hz::Instance().LastRtEvalQpc();
	if (evalQpc <= 0) {
		LARGE_INTEGER nowLi{};
		QueryPerformanceCounter(&nowLi);
		evalQpc = nowLi.QuadPart;
	}

	mc::retained::LiveAttachBatch att{};
	const bool hasA = mc::retained::ReadLocalAttachLiveDeltas(fSeq, att, evalQpc);

	uint32_t vehIds[mc::retained::kMaxLocalMotionSlots]{};
	uint32_t vehCnt = 0u;
	mc::retained::LiveRigidDelta vehD{};
	const bool hasV = mc::retained::ReadLocalVehicleLiveDelta(fSeq, vehIds, vehCnt, vehD, evalQpc);

	if (!hasA && !hasV) return;

	m_motionCpuCache = m_motionCpuBase;
	bool patched = false;
	auto patchOne = [&](uint32_t mid, const mc::retained::LiveRigidDelta &d, bool isAttach) {
		if (mid == 0u || mid >= m_motionCpuCache.size()) return;
		GpuMotionDelta &dst = m_motionCpuCache[mid];
		dst.pivot[0]       = d.pivot[0];
		dst.pivot[1]       = d.pivot[1];
		dst.pivot[2]       = d.pivot[2];
		dst.pivot[3]       = -1.0f; // sentinel: shader applies exact effU = 1.0f live rigid override
		dst.negDeltaPos[0] = d.deltaPos[0];
		dst.negDeltaPos[1] = d.deltaPos[1];
		dst.negDeltaPos[2] = d.deltaPos[2];
		dst.negDeltaPos[3] = isAttach ? 1.0f : 0.0f; // Weapons & accessories track 0ms localAimRot in lockstep with ped skeleton
		dst.backQuat[0]    = d.deltaQuat[0];
		dst.backQuat[1]    = d.deltaQuat[1];
		dst.backQuat[2]    = d.deltaQuat[2];
		dst.backQuat[3]    = d.deltaQuat[3];
		patched = true;
	};
	if (hasA) {
		for (uint32_t i = 0; i < att.idCount; ++i) {
			const uint32_t g = att.groupOfId[i];
			if (g < att.boneCount) patchOne(att.ids[i], att.deltas[g], true);
		}
	}
	if (hasV) {
		for (uint32_t i = 0; i < vehCnt; ++i) patchOne(vehIds[i], vehD, false);
	}
	if (!patched) return;

	const uint32_t count = static_cast<uint32_t>(m_motionCpuCache.size());
	if (m_useDefaultSrvRing) {
		const D3D11_BOX bx{ 0u, 0u, 0u, count * static_cast<UINT>(sizeof(GpuMotionDelta)), 1u, 1u };
		ctx->UpdateSubresource(buf, 0, &bx, m_motionCpuCache.data(), 0, 0);
		return;
	}
	D3D11_MAPPED_SUBRESOURCE ms{};
	if (SUCCEEDED(ctx->Map(buf, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
		if (ms.pData) memcpy(ms.pData, m_motionCpuCache.data(), static_cast<size_t>(count) * sizeof(GpuMotionDelta));
		ctx->Unmap(buf, 0);
	}
}

} // namespace mc::gfx
