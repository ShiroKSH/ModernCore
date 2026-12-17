// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "retained_gpu.h"
#include "d3d11_shaders.h"
#include "../core/config.h"
#include "../core/debug_session.h"
#include "../core/log.h"
#include "../core/telemetry.h"
#include "../input/camera_1000hz.h"
#include "../retained/local_live_pose.h"
#include <algorithm>
#include <math.h>
#include <string.h>
#include <unordered_map>

namespace mc::gfx {
namespace {

void MergeBoundSpheres(float dst[4], const float src[4])
{
	if (dst[3] <= 0.0f) {
		memcpy(dst, src, 16);
		return;
	}
	const float dx = src[0] - dst[0];
	const float dy = src[1] - dst[1];
	const float dz = src[2] - dst[2];
	const float d  = sqrtf(dx * dx + dy * dy + dz * dz);
	if (d + src[3] <= dst[3])
		return;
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

bool GroupSphereInFrustum(const float s[4], const float planes[6][4])
{
	const float r = s[3] + 0.5f; // +0.5m conservative margin
	for (int i = 0; i < 6; ++i) {
		if (planes[i][0] * s[0] + planes[i][1] * s[1] + planes[i][2] * s[2] + planes[i][3] < -r)
			return false;
	}
	return true;
}

} // namespace

bool RetainedGpuRenderer::Init(ID3D11Device *dev, ID3D11DeviceContext *ctx, bool isVirtualGpu)
{
	m_dev = dev; m_ctx = ctx;
	if (!m_dev || !m_ctx || !m_shaders.Init(m_dev)) return false;
	D3D11_FEATURE_DATA_D3D11_OPTIONS opts{};
	m_mapNoOverwriteSrv = SUCCEEDED(m_dev->CheckFeatureSupport(D3D11_FEATURE_D3D11_OPTIONS, &opts, sizeof(opts))) &&
	                      (opts.MapNoOverwriteOnDynamicBufferSRV != FALSE);
	m_useDefaultSrvRing = isVirtualGpu || !m_mapNoOverwriteSrv;
	m_ringCount         = m_useDefaultSrvRing ? 4u : kRingCount;
	if (isVirtualGpu) m_anisoTier = 0u;
	m_texPool.Init(m_dev, m_ctx, isVirtualGpu);

	// Default-pool Mega-VB (32 MB) + Mega-IB (16 MB): zero persistent CPU VA.
	// BindFlags + ALLOW_RAW_VIEWS enable ByteAddressBuffer vertex/index pulling for GPU Super-Bucket Mega-Draw.
	D3D11_BUFFER_DESC vbd{};
	vbd.ByteWidth = kMegaVbMaxVerts * sizeof(CanonicalRigidVertex);
	vbd.Usage     = D3D11_USAGE_DEFAULT;
	vbd.BindFlags = D3D11_BIND_VERTEX_BUFFER | D3D11_BIND_SHADER_RESOURCE;
	vbd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
	if (FAILED(m_dev->CreateBuffer(&vbd, nullptr, &m_megaVb))) { Shutdown(); return false; }

	D3D11_BUFFER_DESC ibd{};
	ibd.ByteWidth = kMegaIbMaxIndices * sizeof(uint32_t);
	ibd.Usage     = D3D11_USAGE_DEFAULT;
	ibd.BindFlags = D3D11_BIND_INDEX_BUFFER | D3D11_BIND_SHADER_RESOURCE;
	ibd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
	if (FAILED(m_dev->CreateBuffer(&ibd, nullptr, &m_megaIb))) { Shutdown(); return false; }

	D3D11_BUFFER_DESC cbd{};
	cbd.ByteWidth      = (sizeof(FrameCB) + 15u) & ~15u;
	cbd.Usage          = D3D11_USAGE_DYNAMIC;
	cbd.BindFlags      = D3D11_BIND_CONSTANT_BUFFER;
	cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
	for (uint32_t s = 0; s < kFrameCbSlots; ++s) {
		if (FAILED(m_dev->CreateBuffer(&cbd, nullptr, &m_frameCbSlots[s]))) { Shutdown(); return false; }
	}
	m_curFrameCb = m_frameCbSlots[0];

	D3D11_BUFFER_DESC cscbd{};
	cscbd.ByteWidth      = (sizeof(RetainedCsCB) + 15u) & ~15u;
	cscbd.Usage          = D3D11_USAGE_DYNAMIC;
	cscbd.BindFlags      = D3D11_BIND_CONSTANT_BUFFER;
	cscbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
	if (FAILED(m_dev->CreateBuffer(&cscbd, nullptr, &m_csCb))) { Shutdown(); return false; }

	// 6-slot ring DYNAMIC GpuDrawItem StructuredBuffers (DISCARD on first write of frame, NO_OVERWRITE after).
	const uint32_t maxFrameDraws = FrameMaxDraws();
	D3D11_BUFFER_DESC dbd{};
	dbd.ByteWidth           = maxFrameDraws * sizeof(GpuDrawItem);
	dbd.Usage               = m_useDefaultSrvRing ? D3D11_USAGE_DEFAULT : D3D11_USAGE_DYNAMIC;
	dbd.BindFlags           = D3D11_BIND_SHADER_RESOURCE;
	dbd.CPUAccessFlags      = m_useDefaultSrvRing ? 0u : D3D11_CPU_ACCESS_WRITE;
	dbd.MiscFlags           = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
	dbd.StructureByteStride = sizeof(GpuDrawItem);
	D3D11_SHADER_RESOURCE_VIEW_DESC dsrv{};
	dsrv.Format               = DXGI_FORMAT_UNKNOWN;
	dsrv.ViewDimension        = D3D11_SRV_DIMENSION_BUFFER;
	dsrv.Buffer.NumElements   = maxFrameDraws;
	for (uint32_t r = 0; r < m_ringCount; ++r) {
		if (FAILED(m_dev->CreateBuffer(&dbd, nullptr, &m_drawBuf[r]))) { Shutdown(); return false; }
		if (FAILED(m_dev->CreateShaderResourceView(m_drawBuf[r], &dsrv, &m_drawSrv[r]))) { Shutdown(); return false; }
	}

	// Persistent temporal visibility buffer (typed R32_UINT so ClearUnorderedAccessViewUint is 100% D3D11-spec valid).
	std::vector<uint32_t> initVis(kPersistSlots, 1u);
	D3D11_BUFFER_DESC pbd{};
	pbd.ByteWidth = kPersistSlots * sizeof(uint32_t);
	pbd.Usage     = D3D11_USAGE_DEFAULT;
	pbd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
	D3D11_SUBRESOURCE_DATA psd{ initVis.data(), 0, 0 };
	if (FAILED(m_dev->CreateBuffer(&pbd, &psd, &m_visPrevBuf))) { Shutdown(); return false; }
	D3D11_UNORDERED_ACCESS_VIEW_DESC puav{};
	puav.Format             = DXGI_FORMAT_R32_UINT;
	puav.ViewDimension      = D3D11_UAV_DIMENSION_BUFFER;
	puav.Buffer.NumElements = kPersistSlots;
	if (FAILED(m_dev->CreateUnorderedAccessView(m_visPrevBuf, &puav, &m_visPrevUav))) { Shutdown(); return false; }

	// Per-localIdx Phase-0 emitted buffer (typed R32_UINT).
	D3D11_BUFFER_DESC p0d{};
	p0d.ByteWidth = kMaxDrawsPerBatch * sizeof(uint32_t);
	p0d.Usage     = D3D11_USAGE_DEFAULT;
	p0d.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
	if (FAILED(m_dev->CreateBuffer(&p0d, nullptr, &m_drawnP0Buf))) { Shutdown(); return false; }
	D3D11_UNORDERED_ACCESS_VIEW_DESC p0uav{};
	p0uav.Format             = DXGI_FORMAT_R32_UINT;
	p0uav.ViewDimension      = D3D11_UAV_DIMENSION_BUFFER;
	p0uav.Buffer.NumElements = kMaxDrawsPerBatch;
	if (FAILED(m_dev->CreateUnorderedAccessView(m_drawnP0Buf, &p0uav, &m_drawnP0Uav))) { Shutdown(); return false; }

	// Compacted visible draw IDs (VB slot 1 + raw UAV)
	D3D11_BUFFER_DESC vid{};
	vid.ByteWidth = kMaxDrawsPerBatch * sizeof(uint32_t);
	vid.Usage     = D3D11_USAGE_DEFAULT;
	vid.BindFlags = D3D11_BIND_VERTEX_BUFFER | D3D11_BIND_UNORDERED_ACCESS;
	vid.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
	if (FAILED(m_dev->CreateBuffer(&vid, nullptr, &m_visIdsBuf))) { Shutdown(); return false; }
	D3D11_UNORDERED_ACCESS_VIEW_DESC viuav{};
	viuav.Format             = DXGI_FORMAT_R32_TYPELESS;
	viuav.ViewDimension      = D3D11_UAV_DIMENSION_BUFFER;
	viuav.Buffer.NumElements = kMaxDrawsPerBatch;
	viuav.Buffer.Flags       = D3D11_BUFFER_UAV_FLAG_RAW;
	if (FAILED(m_dev->CreateUnorderedAccessView(m_visIdsBuf, &viuav, &m_visIdsUav))) { Shutdown(); return false; }

	// Immutable identity draw-ID VB {0..maxFrameDraws-1} for transparent, instanced skinned, and Im3D draws.
	{
		std::vector<uint32_t> ids(maxFrameDraws);
		for (uint32_t i = 0; i < maxFrameDraws; ++i) ids[i] = i;
		D3D11_BUFFER_DESC idd{};
		idd.ByteWidth = maxFrameDraws * sizeof(uint32_t);
		idd.Usage     = D3D11_USAGE_IMMUTABLE;
		idd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
		D3D11_SUBRESOURCE_DATA isd{ ids.data(), 0, 0 };
		if (FAILED(m_dev->CreateBuffer(&idd, &isd, &m_identIdsVb))) { Shutdown(); return false; }
	}

	// Indirect args buffer (DrawIndexedInstancedIndirect + typed R32_UINT UAV for Windows & Wine/vkd3d-shader)
	D3D11_BUFFER_DESC iad{};
	iad.ByteWidth = kMaxGroups * sizeof(IndirectArgs);
	iad.Usage     = D3D11_USAGE_DEFAULT;
	iad.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
	iad.MiscFlags = D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS;
	if (FAILED(m_dev->CreateBuffer(&iad, nullptr, &m_indirectBuf))) { Shutdown(); return false; }
	D3D11_UNORDERED_ACCESS_VIEW_DESC iauav{};
	iauav.Format             = DXGI_FORMAT_R32_UINT;
	iauav.ViewDimension      = D3D11_UAV_DIMENSION_BUFFER;
	iauav.Buffer.NumElements = kMaxGroups * 5u;
	if (FAILED(m_dev->CreateUnorderedAccessView(m_indirectBuf, &iauav, &m_indirectUav))) { Shutdown(); return false; }

	// Prebuilt zero-count IndirectArgs 6-slot DYNAMIC ring (CopySubresourceRegion resets m_indirectBuf).
	D3D11_BUFFER_DESC initAd{};
	initAd.ByteWidth      = kFrameMaxInitArgs * sizeof(IndirectArgs);
	initAd.Usage          = m_useDefaultSrvRing ? D3D11_USAGE_DEFAULT : D3D11_USAGE_DYNAMIC;
	initAd.BindFlags      = D3D11_BIND_SHADER_RESOURCE;
	initAd.CPUAccessFlags = m_useDefaultSrvRing ? 0u : D3D11_CPU_ACCESS_WRITE;
	for (uint32_t r = 0; r < m_ringCount; ++r) {
		if (FAILED(m_dev->CreateBuffer(&initAd, nullptr, &m_initArgsBuf[r]))) { Shutdown(); return false; }
	}

	// Static pipeline states
	D3D11_SAMPLER_DESC sd{};
	sd.Filter        = D3D11_FILTER_ANISOTROPIC;
	sd.MaxAnisotropy = 16;
	sd.AddressU      = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
	sd.MaxLOD        = D3D11_FLOAT32_MAX;
	m_dev->CreateSamplerState(&sd, &m_smpLinear);

	D3D11_SAMPLER_DESC sd4 = sd;
	sd4.MaxAnisotropy = 4;
	m_dev->CreateSamplerState(&sd4, &m_smpAniso4);

	D3D11_SAMPLER_DESC sdt{};
	sdt.Filter   = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
	sdt.AddressU = sdt.AddressV = sdt.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
	sdt.MaxLOD   = D3D11_FLOAT32_MAX;
	m_dev->CreateSamplerState(&sdt, &m_smpTrilinear);

	D3D11_BLEND_DESC bdo{};
	bdo.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
	m_dev->CreateBlendState(&bdo, &m_bsOpaque);

	D3D11_BLEND_DESC bda{};
	bda.RenderTarget[0].BlendEnable           = TRUE;
	bda.RenderTarget[0].SrcBlend              = D3D11_BLEND_SRC_ALPHA;
	bda.RenderTarget[0].DestBlend             = D3D11_BLEND_INV_SRC_ALPHA;
	bda.RenderTarget[0].BlendOp               = D3D11_BLEND_OP_ADD;
	bda.RenderTarget[0].SrcBlendAlpha         = D3D11_BLEND_ONE;
	bda.RenderTarget[0].DestBlendAlpha        = D3D11_BLEND_INV_SRC_ALPHA;
	bda.RenderTarget[0].BlendOpAlpha          = D3D11_BLEND_OP_ADD;
	bda.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
	m_dev->CreateBlendState(&bda, &m_bsAlpha);

	D3D11_DEPTH_STENCIL_DESC dsw{};
	dsw.DepthEnable    = TRUE;
	dsw.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
	dsw.DepthFunc      = D3D11_COMPARISON_GREATER_EQUAL; // Reversed-Z (near=1.0, far=0.0)
	m_dev->CreateDepthStencilState(&dsw, &m_dsWrite);

	D3D11_DEPTH_STENCIL_DESC dsr = dsw;
	dsr.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
	m_dev->CreateDepthStencilState(&dsr, &m_dsReadOnly);

	D3D11_RASTERIZER_DESC rsc{};
	rsc.FillMode = D3D11_FILL_SOLID; rsc.CullMode = D3D11_CULL_BACK; rsc.DepthClipEnable = TRUE; rsc.MultisampleEnable = TRUE;
	m_dev->CreateRasterizerState(&rsc, &m_rsCullCcw);
	D3D11_RASTERIZER_DESC rscw = rsc; rscw.FrontCounterClockwise = TRUE;
	m_dev->CreateRasterizerState(&rscw, &m_rsCullCw);
	D3D11_RASTERIZER_DESC rsn = rsc; rsn.CullMode = D3D11_CULL_NONE;
	m_dev->CreateRasterizerState(&rsn, &m_rsCullNone);

	if (!InitSkinnedAndIm3DResources()) { Shutdown(); return false; }
	InitMotionResources();
	InitMegaDrawResources(); // Optional fast path; automatically falls back to MeshGroup path if unavailable.

	if (!m_useDefaultSrvRing) {
		D3D11_BUFFER_DESC csd{ kMaxGroups * sizeof(IndirectArgs), D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0, 0 };
		m_dev->CreateBuffer(&csd, nullptr, &m_cullStage[0]);
		m_dev->CreateBuffer(&csd, nullptr, &m_cullStage[1]);
	}

	m_passDraws[0].reserve(16384);
	m_passDraws[1].reserve(2048);
	m_passDraws[2].reserve(2048);
	m_initArgs.reserve(512);
	m_cachedRigid.reserve(16);
	m_cachedSkinned.reserve(8);
	m_cachedIm3D.reserve(16);
	return true;
}

void RetainedGpuRenderer::Shutdown()
{
	InvalidateCache();
	auto rel = [](auto *&p) { if (p) { p->Release(); p = nullptr; } };
	ShutdownMegaDrawResources();
	ShutdownMotionResources();
	ShutdownSkinnedAndIm3DResources();
	ShutdownCpuHiZ();
	for (uint32_t m = 0; m < kHiZMips; ++m) {
		rel(m_hiZMipSrv[m]);
		rel(m_hiZMipUav[m]);
	}
	rel(m_hiZMip3CopySrv); rel(m_hiZMip3Copy); rel(m_hiZFullSrv); rel(m_hiZTex);
	rel(m_smpTrilinear); rel(m_smpAniso4); rel(m_smpLinear); rel(m_bsOpaque); rel(m_bsAlpha);
	rel(m_dsWrite); rel(m_dsReadOnly); rel(m_rsCullCcw); rel(m_rsCullCw); rel(m_rsCullNone);
	for (uint32_t r = 0; r < kRingCount; ++r) {
		rel(m_initArgsBuf[r]);
		rel(m_drawSrv[r]);
		rel(m_drawBuf[r]);
	}
	rel(m_indirectUav); rel(m_indirectBuf);
	rel(m_cullStage[0]); rel(m_cullStage[1]);
	rel(m_identIdsVb);
	rel(m_visIdsUav); rel(m_visIdsBuf);
	rel(m_drawnP0Uav); rel(m_drawnP0Buf);
	rel(m_visPrevUav); rel(m_visPrevBuf);
	rel(m_csCb);
	for (uint32_t s = 0; s < kFrameCbSlots; ++s) rel(m_frameCbSlots[s]);
	m_curFrameCb        = nullptr;
	m_frameCbUsed       = 0u;
	m_clSlotCount       = 0u;
	m_recordingReplayCl = false;
	m_clAborted         = false;
	m_clHasLiveGuard    = false;
	m_hasPendingRawEnv  = false;
	m_deferredEvicts.clear(); m_deferredTrim = false;
	rel(m_megaIb); rel(m_megaVb);
	m_texPool.Shutdown();
	m_shaders.Shutdown();
	m_dev = nullptr;
	m_ctx = nullptr;
}

void RetainedGpuRenderer::UploadMeshVerts(uint32_t baseVert, const CanonicalRigidVertex *verts, uint32_t vertCount)
{
	if (!m_megaVb || !m_ctx || !verts || vertCount == 0 || baseVert + vertCount > kMegaVbMaxVerts) return;
	StageCopyToDefaultBuf(m_megaVb, baseVert * sizeof(CanonicalRigidVertex), verts, vertCount * static_cast<uint32_t>(sizeof(CanonicalRigidVertex)));
}

void RetainedGpuRenderer::UploadMeshIndices(uint32_t startIdx, const uint32_t *indices, uint32_t indexCount)
{
	if (!m_megaIb || !m_ctx || !indices || indexCount == 0 || startIdx + indexCount > kMegaIbMaxIndices) return;
	StageCopyToDefaultBuf(m_megaIb, startIdx * sizeof(uint32_t), indices, indexCount * static_cast<uint32_t>(sizeof(uint32_t)));
}

void RetainedGpuRenderer::EvictTexture(uint64_t texKey)
{
	const uint32_t prevEpoch = m_texPool.Epoch();
	m_texPool.Evict(texKey);
	if (m_texPool.Epoch() == prevEpoch) return;
	if (m_cachedRigidCount == 0u && m_cachedSkinCount == 0u && m_cachedIm3DCount == 0u) m_cachedPoolEpoch = m_texPool.Epoch();
	else InvalidateCache();
}

void RetainedGpuRenderer::TrimPools()
{
	const uint32_t prevEpoch = m_texPool.Epoch();
	m_texPool.TrimUnused();
	if (m_texPool.Epoch() == prevEpoch) return;
	if (m_cachedRigidCount == 0u && m_cachedSkinCount == 0u && m_cachedIm3DCount == 0u) m_cachedPoolEpoch = m_texPool.Epoch();
	else InvalidateCache();
}

void RetainedGpuRenderer::InvalidateCache()
{
	m_frameCacheValid   = false;
	m_cachedRigidCount  = 0;
	m_cachedSkinCount   = 0;
	m_cachedIm3DCount   = 0;
	m_replayRigidCursor = 0;
	m_replaySkinCursor  = 0;
	m_replayIm3DCursor  = 0;
	m_hiZValid          = false;
	m_hiZBuiltThisFrame = false; m_hiZCamCheckedThisFrame = false; m_fastCamThisFrame = false;
	m_hiZDepthSrv       = nullptr;
	m_frameCbUsed         = 0u;
	m_frameCbNext         = 0u;
	m_clSlotCount         = 0u;
	m_clHasLiveGuard      = false;
	m_hasPendingRawEnv    = false;
	m_cfMul[0] = m_cfMul[1] = m_cfMul[2] = 1.0f;
}

void RetainedGpuRenderer::UploadDrawItems(uint32_t drawBase, const GpuDrawItem *src, uint32_t count)
{
	if (m_recordingReplayCl) { AbortCl("retUp"); return; }
	if (!m_ctx || !m_drawBuf[m_ringIdx] || !src || count == 0 || drawBase + count > FrameMaxDraws()) return;
	if (m_useDefaultSrvRing) {
		const UINT b0 = drawBase * static_cast<UINT>(sizeof(GpuDrawItem));
		const D3D11_BOX bx{ b0, 0u, 0u, b0 + count * static_cast<UINT>(sizeof(GpuDrawItem)), 1u, 1u };
		m_ctx->UpdateSubresource(m_drawBuf[m_ringIdx], 0, &bx, src, 0, 0);
		return;
	}
	if (m_prepSkipDraw && !m_useDefaultSrvRing) {
		if (m_drawCpu.size() < drawBase + count) m_drawCpu.resize(drawBase + count);
		memcpy(m_drawCpu.data() + drawBase, src, count * sizeof(GpuDrawItem));
		if (drawBase + count > m_drawCpuEnd) m_drawCpuEnd = drawBase + count;
		return;
	}
	const bool doDiscard = !m_mapNoOverwriteSrv || !m_drawBufDiscarded || drawBase == 0u;
	D3D11_MAPPED_SUBRESOURCE ms{};
	if (SUCCEEDED(m_ctx->Map(m_drawBuf[m_ringIdx], 0, doDiscard ? D3D11_MAP_WRITE_DISCARD : D3D11_MAP_WRITE_NO_OVERWRITE, 0, &ms))) {
		if (ms.pData) memcpy(static_cast<uint8_t *>(ms.pData) + drawBase * sizeof(GpuDrawItem), src, count * sizeof(GpuDrawItem));
		m_ctx->Unmap(m_drawBuf[m_ringIdx], 0); m_drawBufDiscarded = true; ++m_frameMapCalls;
	}
}

void RetainedGpuRenderer::UploadInitArgs(uint32_t argsBase, const IndirectArgs *src, uint32_t count)
{
	if (m_recordingReplayCl) { AbortCl("retUp"); return; }
	if (!m_ctx || !m_initArgsBuf[m_ringIdx] || !src || count == 0 || argsBase + count > kFrameMaxInitArgs) return;
	if (m_useDefaultSrvRing) {
		const UINT b0 = argsBase * static_cast<UINT>(sizeof(IndirectArgs));
		const D3D11_BOX bx{ b0, 0u, 0u, b0 + count * static_cast<UINT>(sizeof(IndirectArgs)), 1u, 1u };
		m_ctx->UpdateSubresource(m_initArgsBuf[m_ringIdx], 0, &bx, src, 0, 0);
		return;
	}
	const bool doDiscard = !m_mapNoOverwriteSrv || !m_initArgsDiscarded || argsBase == 0u;
	D3D11_MAPPED_SUBRESOURCE ms{};
	if (SUCCEEDED(m_ctx->Map(m_initArgsBuf[m_ringIdx], 0, doDiscard ? D3D11_MAP_WRITE_DISCARD : D3D11_MAP_WRITE_NO_OVERWRITE, 0, &ms))) {
		if (ms.pData) memcpy(static_cast<uint8_t *>(ms.pData) + argsBase * sizeof(IndirectArgs), src, count * sizeof(IndirectArgs));
		m_ctx->Unmap(m_initArgsBuf[m_ringIdx], 0); m_initArgsDiscarded = true; ++m_frameMapCalls;
	}
}

void RetainedGpuRenderer::UploadSbInitArgs(uint32_t sbBase, const SbIndirectArgs *src, uint32_t count)
{
	if (m_recordingReplayCl) { AbortCl("retUp"); return; }
	if (!m_ctx || !m_sbInitArgsBuf[m_ringIdx] || !src || count == 0 || sbBase + count > kMaxSuperBuckets) return;
	if (m_useDefaultSrvRing) {
		const UINT b0 = sbBase * static_cast<UINT>(sizeof(SbIndirectArgs));
		const D3D11_BOX bx{ b0, 0u, 0u, b0 + count * static_cast<UINT>(sizeof(SbIndirectArgs)), 1u, 1u };
		m_ctx->UpdateSubresource(m_sbInitArgsBuf[m_ringIdx], 0, &bx, src, 0, 0);
		return;
	}
	if (m_prepSkipDraw && !m_useDefaultSrvRing) {
		if (m_sbInitCpu.size() < sbBase + count) m_sbInitCpu.resize(sbBase + count);
		memcpy(m_sbInitCpu.data() + sbBase, src, count * sizeof(SbIndirectArgs));
		if (sbBase + count > m_sbInitCpuEnd) m_sbInitCpuEnd = sbBase + count;
		return;
	}
	const bool doDiscard = !m_mapNoOverwriteSrv || !m_sbInitArgsDiscarded || sbBase == 0u;
	D3D11_MAPPED_SUBRESOURCE ms{};
	if (SUCCEEDED(m_ctx->Map(m_sbInitArgsBuf[m_ringIdx], 0, doDiscard ? D3D11_MAP_WRITE_DISCARD : D3D11_MAP_WRITE_NO_OVERWRITE, 0, &ms))) {
		if (ms.pData) memcpy(static_cast<uint8_t *>(ms.pData) + sbBase * sizeof(SbIndirectArgs), src, count * sizeof(SbIndirectArgs));
		m_ctx->Unmap(m_sbInitArgsBuf[m_ringIdx], 0); m_sbInitArgsDiscarded = true; ++m_frameMapCalls;
	}
}

void RetainedGpuRenderer::BeginFrame(uint32_t frameSeq, bool isReplay, float subTickAlpha, bool hasLiveView)
{
	m_curFrameSeq       = frameSeq;
	m_curIsReplay       = isReplay; m_curHasLiveView = hasLiveView; mc::retained::BeginRtLocalLivePoseFrame(mc::input::Camera1000Hz::Instance().LastRtEvalQpc());
	m_frameDrawCalls    = 0u;
	m_frameMapCalls     = 0u;
	if (!isReplay) { m_frameCbUsed = 0u; m_frameCbNext = 0u; }
	m_hasPendingRawEnv  = false;
	m_cfMul[0] = m_cfMul[1] = m_cfMul[2] = 1.0f;
	m_subTickBackAlpha  = (subTickAlpha < 0.0f) ? 1.0f : ((subTickAlpha > 1.35f) ? -0.35f : (1.0f - subTickAlpha));
	m_hiZBuiltThisFrame = false; m_hiZCamCheckedThisFrame = false; m_fastCamThisFrame = false;
	if (isReplay && m_curHasLiveView && !m_recordingReplayCl) ApplyLiveLocalMotionOverrides();
	if (!isReplay) {
		++m_cullFrameCnt;
		m_ringIdx = (m_ringIdx + 1u) % m_ringCount;
		if (!m_deferredEvicts.empty()) { for (uint64_t k : m_deferredEvicts) m_texPool.Evict(k); m_deferredEvicts.clear(); }
		if (m_deferredTrim) { m_texPool.TrimUnused(); m_deferredTrim = false; }
		m_texPool.BeginFrame();
		if (!m_useDefaultSrvRing) PollCpuHiZ();
		m_drawBufDiscarded = m_boneBufDiscarded = m_motionBufDiscarded = m_initArgsDiscarded = m_sbInitArgsDiscarded = false;
		m_hiZValid = false; m_cachedFrameSeq = frameSeq; m_cachedPoolEpoch = m_texPool.Epoch(); m_frameCacheValid = true;
		m_frameDrawCursor = m_frameArgsCursor = m_frameSbCursor = m_frameMergedCursor = m_frameBoneCursor = 0;
		m_drawCpuEnd = m_sbInitCpuEnd = m_boneCpuEndF4 = m_im3dVbCpuEnd = m_im3dIbCpuEnd = 0; m_pendingPackJobs.clear();
		m_im3dVertCursor = m_im3dIdxCursor = 0; m_im3dVbNeedDiscard = m_im3dIbNeedDiscard = true;
		if (!m_useDefaultSrvRing && m_megaStageOff >= kMegaStageBytes / 2u) { m_megaStageOff = 0u; m_megaStageNeedDiscard = true; }
		m_cachedRigidCount = m_cachedSkinCount = m_cachedIm3DCount = 0; m_clHasLiveGuard = false;
	} else {
		if (m_hiZFrameSeq != frameSeq)
			m_hiZValid = false;
		if (m_cachedFrameSeq != frameSeq || m_cachedPoolEpoch != m_texPool.Epoch())
			m_frameCacheValid = false;
		m_replayRigidCursor = 0;
		m_replaySkinCursor  = 0;
		m_replayIm3DCursor  = 0;
	}
}

void RetainedGpuRenderer::RunCullAndDrawPass(const FrameCB &baseCb, uint32_t phase,
                                             uint32_t drawBase, uint32_t drawCount, uint32_t argsBase,
                                             const std::vector<MeshGroup> &groups,
                                             ID3D11BlendState *bs, ID3D11DepthStencilState *ds,
                                             bool useHiZ, bool opaqueEarlyZ)
{
	if (m_recordingReplayCl) { AbortCl("retUp"); return; }
	if (drawCount == 0 || groups.empty())
		return;

	const uint32_t nDraws  = (std::min)(drawCount, kMaxDrawsPerBatch);
	const uint32_t nGroups = (std::min)(static_cast<uint32_t>(groups.size()), kMaxGroups);

	// GPU-local copy resets indirect instance counts to 0 (0 CPU loop / 0 PCIe upload on Replay).
	const uint32_t srcByteOff = argsBase * static_cast<uint32_t>(sizeof(IndirectArgs));
	const uint32_t copyBytes  = nGroups  * static_cast<uint32_t>(sizeof(IndirectArgs));
	D3D11_BOX srcBox{ srcByteOff, 0, 0, srcByteOff + copyBytes, 1, 1 };
	m_ctx->CopySubresourceRegion(m_indirectBuf, 0, 0, 0, 0, m_initArgsBuf[m_ringIdx], 0, &srcBox);

	RetainedCsCB csCb{};
	csCb.csCounts[0] = nDraws;
	csCb.csCounts[1] = phase;
	csCb.csCounts[2] = kHiZMips;
	csCb.csCounts[3] = drawBase;
	csCb.csParams[0] = (useHiZ && m_hiZValid) ? 1.0f : 0.0f;
	csCb.csDims[0]   = static_cast<float>(m_hiZW ? m_hiZW : 1u);
	csCb.csDims[1]   = static_cast<float>(m_hiZH ? m_hiZH : 1u);
	UploadCsCb(csCb);

	// Unbind m_visIdsBuf from IA slot 1 before CS writes to it as UAV.
	ID3D11Buffer *nullVb = nullptr;
	UINT z = 0;
	m_ctx->IASetVertexBuffers(1, 1, &nullVb, &z, &z);

	ID3D11Buffer *csCbs[2] = { m_curFrameCb, m_csCb };
	ID3D11ShaderResourceView *csSrvs[2] = { m_drawSrv[m_ringIdx], (useHiZ && m_hiZValid) ? m_hiZFullSrv : nullptr };
	ID3D11UnorderedAccessView *csUavs[4] = { m_visPrevUav, m_visIdsUav, m_indirectUav, m_drawnP0Uav };
	m_ctx->CSSetShader(m_shaders.csCull, nullptr, 0);
	m_ctx->CSSetConstantBuffers(0, 2, csCbs);
	m_ctx->CSSetShaderResources(0, 2, csSrvs);
	m_ctx->CSSetUnorderedAccessViews(0, 4, csUavs, nullptr);
	m_ctx->Dispatch((nDraws + 63u) / 64u, 1u, 1u);

	ID3D11ShaderResourceView *nullSrvs[2] = {};
	ID3D11UnorderedAccessView *nullUavs[4] = {};
	m_ctx->CSSetShaderResources(0, 2, nullSrvs);
	m_ctx->CSSetUnorderedAccessViews(0, 4, nullUavs, nullptr);

	// Bind Retained Graphics Pipeline once, then fire indirect draws grouped by Texture2DArray bucket.
	ID3D11Buffer *vbs[2] = { m_megaVb, m_visIdsBuf };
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

	RigidBindState st{};
	for (uint32_t g = 0; g < nGroups; ++g) {
		const MeshGroup &mg = groups[g];
		// CPU conservative frustum pre-cull: skip driver DrawIndexedInstancedIndirect for groups 100% outside frustum.
		if (!GroupSphereInFrustum(mg.groupSphere, baseCb.frustumPlanes))
			continue;
		BindRigidMaterialState(st, mg.cullNone, mg.bucketId, mg.singleSrv, mg.envSrv, mg.carShader, opaqueEarlyZ);
		m_ctx->DrawIndexedInstancedIndirect(m_indirectBuf, g * sizeof(IndirectArgs));
		++m_lastDrawCalls;
		++m_frameDrawCalls;
	}

	ID3D11ShaderResourceView *nullSrv = nullptr;
	const auto *sentinel = reinterpret_cast<ID3D11ShaderResourceView *>(1);
	if (st.curSingle && st.curSingle != sentinel)
		m_ctx->PSSetShaderResources(3, 1, &nullSrv);
	if (st.curEnv && st.curEnv != sentinel)
		m_ctx->PSSetShaderResources(5, 1, &nullSrv);
}

void RetainedGpuRenderer::RunTransparentPass(const FrameCB &baseCb, CompiledRigidBatch &batch)
{
	const uint32_t count = batch.drawCount[2];
	if (count == 0 || !m_identIdsVb) return;
	if (m_recordingReplayCl) {
		m_clHasTrans       = true;
		m_clTransCamPos[0] = baseCb.camPosDn[0];
		m_clTransCamPos[1] = baseCb.camPosDn[1];
		m_clTransCamPos[2] = baseCb.camPosDn[2];
	}

	// Re-sort back-to-front only on Sim or when camera translated noticeably (> 0.5m) during Replay.
	bool needSort = !batch.hasSortCam;
	if (!needSort) {
		const float dx = baseCb.camPosDn[0] - batch.lastSortCam[0];
		const float dy = baseCb.camPosDn[1] - batch.lastSortCam[1];
		const float dz = baseCb.camPosDn[2] - batch.lastSortCam[2];
		needSort = (dx * dx + dy * dy + dz * dz) > 0.25f;
	}
	if (needSort) {
		batch.transOrder.resize(count);
		for (uint32_t i = 0; i < count; ++i) batch.transOrder[i] = i;
		const auto &refs = batch.transRefs;
		std::sort(batch.transOrder.begin(), batch.transOrder.end(), [&](uint32_t a, uint32_t b) {
			auto distSq = [&](uint32_t idx) {
				const float dx = refs[idx].boundSphere[0] - baseCb.camPosDn[0];
				const float dy = refs[idx].boundSphere[1] - baseCb.camPosDn[1];
				const float dz = refs[idx].boundSphere[2] - baseCb.camPosDn[2];
				return dx * dx + dy * dy + dz * dz;
			};
			const float da = distSq(a);
			const float db = distSq(b);
			if (da != db) return da > db;
			return refs[a].sortOrder < refs[b].sortOrder;
		});
		batch.lastSortCam[0] = baseCb.camPosDn[0];
		batch.lastSortCam[1] = baseCb.camPosDn[1];
		batch.lastSortCam[2] = baseCb.camPosDn[2];
		batch.hasSortCam     = true;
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
	ID3D11SamplerState *smp = ActiveWorldSampler();
	m_ctx->PSSetSamplers(0, 1, &smp);

	float bf[4] = {};
	m_ctx->OMSetBlendState(m_bsAlpha, bf, 0xFFFFFFFFu);
	m_ctx->OMSetDepthStencilState(m_dsReadOnly, 0);

	RigidBindState st{};
	const uint32_t drawBase = batch.drawBase[2];
	uint32_t runFirst = 0u;
	uint32_t runLen   = 0u;
	TransDrawRef runRef{};

	auto flushRun = [&]() {
		if (runLen == 0u) return;
		BindRigidMaterialState(st, runRef.cullMode, runRef.bucketId, runRef.singleSrv, runRef.envSrv, runRef.carShader, false);
		// Direct index into sub-allocated m_drawBuf span: ZERO m_drawBuf re-upload on Sim or Replay!
		m_ctx->DrawIndexedInstanced(runRef.indexCount, runLen, runRef.indexStart, static_cast<INT>(runRef.baseVertex), drawBase + runFirst);
		++m_lastDrawCalls;
		++m_frameDrawCalls;
		runLen = 0u;
	};

	for (uint32_t i = 0; i < count; ++i) {
		const uint32_t orig = batch.transOrder[i];
		const TransDrawRef &tr = batch.transRefs[orig];
		if (!GroupSphereInFrustum(tr.boundSphere, baseCb.frustumPlanes))
			continue;
		const bool canMerge = (runLen > 0u) && (orig == runFirst + runLen) &&
		                      (tr.indexStart == runRef.indexStart) && (tr.indexCount == runRef.indexCount) &&
		                      (tr.baseVertex == runRef.baseVertex) && (tr.bucketId == runRef.bucketId) &&
		                      (tr.cullMode == runRef.cullMode) && (tr.carShader == runRef.carShader) &&
		                      (tr.singleSrv == runRef.singleSrv) && (tr.envSrv == runRef.envSrv);
		if (canMerge) {
			++runLen;
		} else {
			flushRun();
			runFirst = orig;
			runLen   = 1u;
			runRef   = tr;
		}
	}
	flushRun();

	ID3D11ShaderResourceView *nullSrv = nullptr;
	const auto *sentinel = reinterpret_cast<ID3D11ShaderResourceView *>(1);
	if (st.curSingle && st.curSingle != sentinel)
		m_ctx->PSSetShaderResources(3, 1, &nullSrv);
	if (st.curEnv && st.curEnv != sentinel)
		m_ctx->PSSetShaderResources(5, 1, &nullSrv);
}

void RetainedGpuRenderer::ExecuteBatch(const RetainedFrameEnv &env, const RetainedDrawSubmit *items, uint32_t count,
                                       ID3D11RenderTargetView *curRtv, ID3D11DepthStencilView *curDsv,
                                       ID3D11ShaderResourceView *depthSrv, bool isReplay, uint32_t cmdOff)
{
	if (!m_dev || !m_ctx || !m_megaVb || !m_megaIb || !m_frameCbSlots[0] || !m_drawBuf[m_ringIdx] || !m_indirectBuf || !m_initArgsBuf[m_ringIdx] ||
	    !items || count == 0) {
		m_hasPendingRawEnv = false;
		return;
	}

	m_lastDrawCalls = 0;
	m_lastSubmitted = count;

	// Fast path [Replay]: reuse Sim's compiled MeshGroups, GPU m_drawBuf span, and m_initArgsBuf span!
	CompiledRigidBatch *batchPtr = nullptr;
	if (isReplay && m_frameCacheValid && m_cachedPoolEpoch == m_texPool.Epoch()) {
		if (m_replayRigidCursor < m_cachedRigidCount && m_cachedRigid[m_replayRigidCursor].cmdOff == cmdOff) {
			batchPtr = &m_cachedRigid[m_replayRigidCursor++];
		} else {
			for (size_t i = m_replayRigidCursor; i < m_cachedRigidCount; ++i) {
				if (m_cachedRigid[i].cmdOff == cmdOff) {
					batchPtr = &m_cachedRigid[i];
					m_replayRigidCursor = i + 1;
					break;
				}
			}
		}
	}

	if (!batchPtr) {
		if (m_recordingReplayCl) {
			AbortCl("retNoBatch");
			m_hasPendingRawEnv = false;
			return;
		}
		const bool canCache = !isReplay && m_frameCacheValid;
		if (canCache) {
			if (m_cachedRigidCount >= m_cachedRigid.size())
				m_cachedRigid.resize(m_cachedRigidCount + 1);
			batchPtr = &m_cachedRigid[m_cachedRigidCount++];
		} else {
			batchPtr = &m_scratchRigid;
		}
		CompiledRigidBatch &b = *batchPtr;
		b.cmdOff = cmdOff;
		b.hasSortCam = false;
		if (!TryCompileSuperBuckets(b, items, count, canCache, env)) {
		b.sbCutStatic     = false;
		b.useSuperBuckets = false;
		b.groups[0].clear(); b.groups[1].clear();
		b.transRefs.clear();
		for (int i = 0; i < 3; ++i) { m_passDraws[i].clear(); b.drawBase[i] = 0; b.drawCount[i] = 0; }
		for (int i = 0; i < 2; ++i) { m_groupMap[i].Reset(); b.argsBase[i] = 0; }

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
			gd.texSlice    = th.Valid() ? th.sliceIdx : 0xFFFFu;
			gd.matColor    = in.matColor;
			gd.flags       = in.flags;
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

			auto pushTrans = [&]() {
				m_passDraws[2].push_back(gd);
				TransDrawRef tr{};
				memcpy(tr.boundSphere, in.boundSphere, 16);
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
			};

			if (in.pass == RetainedPass::Transparent) {
				pushTrans();
			} else {
				const int p = (in.pass == RetainedPass::SolidOpaque) ? 0 : 1;
				const GroupKey gk{
					in.indexStart, in.indexCount, in.baseVertex,
					th.bucketId, in.cullMode, isCarSh,
					th.Valid() ? 0 : reinterpret_cast<uintptr_t>(in.srcSrv),
					reinterpret_cast<uintptr_t>(in.envSrv)
				};
				uint32_t *foundGid = m_groupMap[p].Find(gk);
				uint32_t gid = 0;
				if (!foundGid) {
					if (b.groups[p].size() >= kMaxGroups) {
						pushTrans();
						continue;
					}
					gid = static_cast<uint32_t>(b.groups[p].size());
					m_groupMap[p].Insert(gk, gid);
					MeshGroup mg{};
					mg.indexStart = in.indexStart;
					mg.indexCount = in.indexCount;
					mg.baseVertex = in.baseVertex;
					mg.bucketId   = th.bucketId;
					mg.cullNone   = in.cullMode;
					mg.carShader  = isCarSh;
					mg.singleSrv  = th.Valid() ? nullptr : in.srcSrv;
					mg.envSrv     = in.envSrv;
					memcpy(mg.groupSphere, in.boundSphere, 16);
					b.groups[p].push_back(mg);
				} else {
					gid = *foundGid;
					MergeBoundSpheres(b.groups[p][gid].groupSphere, in.boundSphere);
				}
				++b.groups[p][gid].capacity;
				gd.groupId = gid;
				m_passDraws[p].push_back(gd);
			}
		}

		// Sort groups by (cullNone, bucketId, singleSrv) to minimize Texture2DArray binds, then assign visIds spans.
		for (int p = 0; p < 2; ++p) {
			auto &grps = b.groups[p];
			const size_t ng = grps.size();
			if (ng == 0) continue;
			m_sortOrder.resize(ng);
			m_sortRemap.resize(ng);
			for (uint32_t i = 0; i < ng; ++i) m_sortOrder[i] = i;
			std::sort(m_sortOrder.begin(), m_sortOrder.end(), [&](uint32_t a, uint32_t idxB) {
				if (grps[a].cullNone  != grps[idxB].cullNone)  return grps[a].cullNone  < grps[idxB].cullNone;
				if (grps[a].carShader != grps[idxB].carShader) return grps[a].carShader < grps[idxB].carShader;
				if (grps[a].envSrv    != grps[idxB].envSrv)    return grps[a].envSrv    < grps[idxB].envSrv;
				if (grps[a].bucketId  != grps[idxB].bucketId)  return grps[a].bucketId  < grps[idxB].bucketId;
				return grps[a].singleSrv < grps[idxB].singleSrv;
			});
			m_sortGroups.resize(ng);
			uint32_t cursor = 0;
			for (uint32_t i = 0; i < ng; ++i) {
				m_sortGroups[i] = grps[m_sortOrder[i]];
				m_sortGroups[i].firstSlot = cursor;
				cursor += m_sortGroups[i].capacity;
				m_sortRemap[m_sortOrder[i]] = i;
			}
			grps.swap(m_sortGroups);
			for (auto &d : m_passDraws[p]) {
				d.groupId   = m_sortRemap[d.groupId];
				d.groupBase = grps[d.groupId].firstSlot;
			}
		}

		// Sub-allocate non-overlapping spans in m_drawBuf and m_initArgsBuf (upload ONCE on Sim; 0 upload on Replay).
		const uint32_t n0 = (std::min)(static_cast<uint32_t>(m_passDraws[0].size()), kMaxDrawsPerBatch);
		const uint32_t n1 = (std::min)(static_cast<uint32_t>(m_passDraws[1].size()), kMaxDrawsPerBatch);
		const uint32_t n2 = (std::min)(static_cast<uint32_t>(m_passDraws[2].size()), kMaxDrawsPerBatch);
		const uint32_t g0 = (std::min)(static_cast<uint32_t>(b.groups[0].size()), kMaxGroups);
		const uint32_t g1 = (std::min)(static_cast<uint32_t>(b.groups[1].size()), kMaxGroups);
		const uint32_t needDraws = n0 + n1 + n2;
		const uint32_t needArgs  = g0 + g1;

		uint32_t drawCursor = 0;
		uint32_t argsCursor = 0;
		if (!isReplay && m_frameDrawCursor + needDraws <= FrameMaxDraws() &&
		    m_frameArgsCursor + needArgs <= kFrameMaxInitArgs) {
			drawCursor = m_frameDrawCursor;
			argsCursor = m_frameArgsCursor;
			m_frameDrawCursor += needDraws;
			m_frameArgsCursor += needArgs;
		} else {
			m_frameCacheValid = false; // Arena overflow fallback: safe offset-0 upload
		}

		const uint32_t passN[3] = { n0, n1, n2 };
		for (int p = 0; p < 3; ++p) {
			b.drawBase[p]  = drawCursor;
			b.drawCount[p] = passN[p];
			if (passN[p] > 0) {
				UploadDrawItems(drawCursor, m_passDraws[p].data(), passN[p]);
				drawCursor += passN[p];
			}
		}
		const uint32_t passG[2] = { g0, g1 };
		for (int p = 0; p < 2; ++p) {
			b.argsBase[p] = argsCursor;
			if (passG[p] > 0) {
				m_initArgs.resize(passG[p]);
				for (uint32_t g = 0; g < passG[p]; ++g) {
					m_initArgs[g] = { b.groups[p][g].indexCount, 0u, b.groups[p][g].indexStart,
					                  static_cast<int32_t>(b.groups[p][g].baseVertex), b.groups[p][g].firstSlot };
				}
				UploadInitArgs(argsCursor, m_initArgs.data(), passG[p]);
				argsCursor += passG[p];
			}
		}
		if (!isReplay && m_texPool.Epoch() != m_cachedPoolEpoch)
			m_frameCacheValid = false;
		} // end !TryCompileSuperBuckets fallback
	}

	CompiledRigidBatch &b = *batchPtr;
	if (m_prepSkipDraw) { m_hasPendingRawEnv = false; return; }

	FrameCB baseCb{};
	EnsureFrameCbUploaded(env, baseCb, true);
	if (m_recordingReplayCl && m_clAborted)
		return;

	bool depthSingleSample = false;
	if (depthSrv) { D3D11_SHADER_RESOURCE_VIEW_DESC dsd{}; depthSrv->GetDesc(&dsd); depthSingleSample = (dsd.ViewDimension == D3D11_SRV_DIMENSION_TEXTURE2D); }
	const bool doHiZBase = !m_useDefaultSrvRing && g_cfg.hiZCulling && depthSingleSample && curDsv && env.rtWidth >= 128u && env.rtHeight >= 128u;
	if (!isReplay && !m_hiZCamCheckedThisFrame) {
		const float dx = env.camPos[0] - m_lastHiZCamPos[0], dy = env.camPos[1] - m_lastHiZCamPos[1], dz = env.camPos[2] - m_lastHiZCamPos[2];
		const float stepSq = dx * dx + dy * dy + dz * dz;
		const float fx = env.view._13, fy = env.view._23, fz = env.view._33;
		const float fwdDot = fx * m_lastHiZCamFwd[0] + fy * m_lastHiZCamFwd[1] + fz * m_lastHiZCamFwd[2];
		m_fastCamThisFrame = g_cfg.decoupledTick && g_cfg.cameraInterp && (g_cfg.simHz > 0u) && m_hasLastHiZCam &&
		                     (stepSq > 0.15f * 0.15f || fwdDot < 0.96f);
		m_hiZCamCheckedThisFrame = true;
		if (m_fastCamThisFrame) m_hiZValid = false;
		if (doHiZBase && m_visPrevUav && (!m_hasLastHiZCam || m_fastCamThisFrame || stepSq > 25.0f * 25.0f || fwdDot < 0.90f)) {
			const UINT ones[4] = { 1u, 1u, 1u, 1u }; m_ctx->ClearUnorderedAccessViewUint(m_visPrevUav, ones); mc::DebugSessionRecordSbExec(255u, false, m_fastCamThisFrame, true, 0u);
		} else if (m_fastCamThisFrame) { mc::DebugSessionRecordSbExec(255u, false, true, false, 0u); }
		m_lastHiZCamPos[0] = env.camPos[0]; m_lastHiZCamPos[1] = env.camPos[1]; m_lastHiZCamPos[2] = env.camPos[2];
		m_lastHiZCamFwd[0] = fx; m_lastHiZCamFwd[1] = fy; m_lastHiZCamFwd[2] = fz; m_hasLastHiZCam = true;
	}
	const bool doHiZ = doHiZBase && !m_fastCamThisFrame;

	// Fast path: GPU Super-Bucket Mega-Draw (~8-14 DrawInstancedIndirect calls instead of ~900, and 0 compute on stationary Replay!).
	if (b.useSuperBuckets) {
		const bool transDone = ExecuteSuperBucketBatch(baseCb, env, b, curRtv, curDsv, depthSrv, isReplay, doHiZ);
		if (m_recordingReplayCl && m_clAborted)
			return;
		if (!transDone)
			RunTransparentPass(baseCb, b);
		return;
	}

	if (b.drawCount[0] == 0 && b.drawCount[1] == 0) {
		RunTransparentPass(baseCb, b);
		return;
	}
	if (m_recordingReplayCl) {
		AbortCl("retNoSb");
		return;
	}

	// Fallback: per-mesh-group indirect path (only if a frame exceeds 2M indices or 2048 super-buckets).
	if (b.drawCount[0] > 0) {
		const bool wantStats = !isReplay && (UiIsHudVisible() || UiIsMenuOpen());
		if (wantStats) PollHiZCullStats();
		const bool snapNow = wantStats && !m_cullPending && m_cullStage[0] && m_cullStage[1] &&
		                     (++m_cullFrameCnt >= 45u);
		const bool reuseHiZ = isReplay && doHiZ && !m_hiZBuiltThisFrame && IsSameHiZView(env, depthSrv);

		if (reuseHiZ) {
			RunCullAndDrawPass(baseCb, 2u, b.drawBase[0], b.drawCount[0], b.argsBase[0], b.groups[0],
			                   m_bsOpaque, m_dsWrite, true, true);
			m_hiZBuiltThisFrame = true;
			if (snapNow) {
				const uint32_t ng = (std::min)(static_cast<uint32_t>(b.groups[0].size()), kMaxGroups);
				D3D11_BOX bx{ 0, 0, 0, ng * static_cast<uint32_t>(sizeof(IndirectArgs)), 1, 1 };
				m_ctx->CopySubresourceRegion(m_cullStage[0], 0, 0, 0, 0, m_indirectBuf, 0, &bx);
				m_cullUsedSbStats = false;
				m_cullGroups[0] = ng;
				m_cullGroups[1] = 0;
				m_cullSubmitted = b.drawCount[0];
				m_cullFrameCnt  = 0;
				m_cullPending   = true;
			}
		} else if (doHiZ && !m_hiZBuiltThisFrame && b.drawCount[0] >= 384u) {
			RunCullAndDrawPass(baseCb, 0u, b.drawBase[0], b.drawCount[0], b.argsBase[0], b.groups[0],
			                   m_bsOpaque, m_dsWrite, false, true);
			if (snapNow) {
				const uint32_t ng = (std::min)(static_cast<uint32_t>(b.groups[0].size()), kMaxGroups);
				D3D11_BOX bx{ 0, 0, 0, ng * static_cast<uint32_t>(sizeof(IndirectArgs)), 1, 1 };
				m_ctx->CopySubresourceRegion(m_cullStage[0], 0, 0, 0, 0, m_indirectBuf, 0, &bx);
				m_cullUsedSbStats = false;
				m_cullGroups[0] = ng;
			}
			// Unbind DSV before reading hardware depth as SRV for 2-pass LDS Hi-Z pyramid (zero D3D11 hazard).
			m_ctx->OMSetRenderTargets(1, &curRtv, nullptr);
			BuildHiZ(depthSrv, env.rtWidth, env.rtHeight, env);
			m_hiZBuiltThisFrame = true;
			m_ctx->OMSetRenderTargets(1, &curRtv, curDsv);
			RunCullAndDrawPass(baseCb, 1u, b.drawBase[0], b.drawCount[0], b.argsBase[0], b.groups[0],
			                   m_bsOpaque, m_dsWrite, true, true);
			if (snapNow) {
				const uint32_t ng = (std::min)(static_cast<uint32_t>(b.groups[0].size()), kMaxGroups);
				D3D11_BOX bx{ 0, 0, 0, ng * static_cast<uint32_t>(sizeof(IndirectArgs)), 1, 1 };
				m_ctx->CopySubresourceRegion(m_cullStage[1], 0, 0, 0, 0, m_indirectBuf, 0, &bx);
				m_cullGroups[1] = ng;
				m_cullSubmitted = b.drawCount[0];
				m_cullFrameCnt  = 0;
				m_cullPending   = true;
			}
		} else {
			RunCullAndDrawPass(baseCb, 2u, b.drawBase[0], b.drawCount[0], b.argsBase[0], b.groups[0],
			                   m_bsOpaque, m_dsWrite, doHiZ && m_hiZValid, true);
			if (snapNow && b.drawCount[0] >= 16u) {
				const uint32_t ng = (std::min)(static_cast<uint32_t>(b.groups[0].size()), kMaxGroups);
				D3D11_BOX bx{ 0, 0, 0, ng * static_cast<uint32_t>(sizeof(IndirectArgs)), 1, 1 };
				m_ctx->CopySubresourceRegion(m_cullStage[0], 0, 0, 0, 0, m_indirectBuf, 0, &bx);
				m_cullUsedSbStats = false;
				m_cullGroups[0] = ng;
				m_cullGroups[1] = 0;
				m_cullSubmitted = b.drawCount[0];
				m_cullFrameCnt  = 0;
				m_cullPending   = true;
			}
		}
	}

	// Pass 2: Alpha-Cutout (ZWrite ON, exact ALPHAREF, AlphaBlend ON for smooth foliage/fence edges).
	if (b.drawCount[1] > 0) {
		RunCullAndDrawPass(baseCb, 2u, b.drawBase[1], b.drawCount[1], b.argsBase[1], b.groups[1],
		                   m_bsAlpha, m_dsWrite, doHiZ && m_hiZValid, false);
	}

	// Pass 3: Transparent (ZWrite OFF, AlphaBlend, back-to-front sorted).
	if (b.drawCount[2] > 0) {
		RunTransparentPass(baseCb, b);
	}
}

} // namespace mc::gfx
