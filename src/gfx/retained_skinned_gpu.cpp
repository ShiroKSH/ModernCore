// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "retained_gpu.h"
#include "d3d11_shaders.h"
#include "../input/camera_1000hz.h"
#include "../retained/local_live_pose.h"

#include <algorithm>
#include <math.h>
#include <string.h>

namespace mc::gfx {

namespace {

void MergeBoundSpheresSk(float dst[4], const float src[4])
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

bool SphereInFrustumSk(const float s[4], const float planes[6][4])
{
	if (s[3] <= 0.0f) return true;
	const float r = s[3] + 0.5f;
	for (int i = 0; i < 6; ++i) {
		if (planes[i][0] * s[0] + planes[i][1] * s[1] + planes[i][2] * s[2] + planes[i][3] < -r)
			return false;
	}
	return true;
}

} // namespace

bool RetainedGpuRenderer::InitSkinnedAndIm3DResources()
{
	D3D11_BUFFER_DESC svd{};
	svd.ByteWidth = kSkinVbMaxVerts * sizeof(CanonicalSkinnedVertex);
	svd.Usage     = D3D11_USAGE_DEFAULT;
	svd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
	if (FAILED(m_dev->CreateBuffer(&svd, nullptr, &m_skinVb))) return false;

	D3D11_BUFFER_DESC sid{};
	sid.ByteWidth = kSkinIbMaxIndices * sizeof(uint32_t);
	sid.Usage     = D3D11_USAGE_DEFAULT;
	sid.BindFlags = D3D11_BIND_INDEX_BUFFER;
	if (FAILED(m_dev->CreateBuffer(&sid, nullptr, &m_skinIb))) return false;

	// 6-slot ring of DYNAMIC bone palettes (DISCARD on first batch of frame, NO_OVERWRITE on subsequent batches:
	// eliminates Intel UHD partial-box UpdateSubresource hazards and avoids staging copies on UMA iGPUs).
	D3D11_BUFFER_DESC bbd{};
	bbd.ByteWidth           = kMaxBoneFloat4s * 16u;
	bbd.Usage               = m_useDefaultSrvRing ? D3D11_USAGE_DEFAULT : D3D11_USAGE_DYNAMIC;
	bbd.BindFlags           = D3D11_BIND_SHADER_RESOURCE;
	bbd.CPUAccessFlags      = m_useDefaultSrvRing ? 0u : D3D11_CPU_ACCESS_WRITE;
	bbd.MiscFlags           = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
	bbd.StructureByteStride = 16u;
	D3D11_SHADER_RESOURCE_VIEW_DESC bsrv{};
	bsrv.Format             = DXGI_FORMAT_UNKNOWN;
	bsrv.ViewDimension      = D3D11_SRV_DIMENSION_BUFFER;
	bsrv.Buffer.NumElements = kMaxBoneFloat4s;
	for (uint32_t s = 0; s < m_ringCount; ++s) {
		if (FAILED(m_dev->CreateBuffer(&bbd, nullptr, &m_boneBuf[s]))) return false;
		if (FAILED(m_dev->CreateShaderResourceView(m_boneBuf[s], &bsrv, &m_boneSrv[s]))) return false;
	}

	// Dedicated 3 KB local-ped live-pose buffers (MAP_WRITE_DISCARD touches ONLY the local ped, never other peds).
	{
		D3D11_BUFFER_DESC lbd{};
		lbd.ByteWidth           = mc::retained::kMaxLocalLiveBones * 3u * 16u;
		lbd.Usage               = D3D11_USAGE_DYNAMIC;
		lbd.BindFlags           = D3D11_BIND_SHADER_RESOURCE;
		lbd.CPUAccessFlags      = D3D11_CPU_ACCESS_WRITE;
		lbd.MiscFlags           = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
		lbd.StructureByteStride = 16u;
		D3D11_SHADER_RESOURCE_VIEW_DESC lsrv{};
		lsrv.Format             = DXGI_FORMAT_UNKNOWN;
		lsrv.ViewDimension      = D3D11_SRV_DIMENSION_BUFFER;
		lsrv.Buffer.NumElements = mc::retained::kMaxLocalLiveBones * 3u;
		if (SUCCEEDED(m_dev->CreateBuffer(&lbd, nullptr, &m_localPedBoneBuf)))
			m_dev->CreateShaderResourceView(m_localPedBoneBuf, &lsrv, &m_localPedBoneSrv);

		D3D11_BUFFER_DESC ldd{};
		ldd.ByteWidth           = kMaxLocalPedSubmeshes * sizeof(GpuDrawItem);
		ldd.Usage               = D3D11_USAGE_DYNAMIC;
		ldd.BindFlags           = D3D11_BIND_SHADER_RESOURCE;
		ldd.CPUAccessFlags      = D3D11_CPU_ACCESS_WRITE;
		ldd.MiscFlags           = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
		ldd.StructureByteStride = sizeof(GpuDrawItem);
		D3D11_SHADER_RESOURCE_VIEW_DESC ldsrv{};
		ldsrv.Format             = DXGI_FORMAT_UNKNOWN;
		ldsrv.ViewDimension      = D3D11_SRV_DIMENSION_BUFFER;
		ldsrv.Buffer.NumElements = kMaxLocalPedSubmeshes;
		if (SUCCEEDED(m_dev->CreateBuffer(&ldd, nullptr, &m_localPedDrawBuf)))
			m_dev->CreateShaderResourceView(m_localPedDrawBuf, &ldsrv, &m_localPedDrawSrv);
	}

	const uint32_t nImSlots = m_ringCount;
	D3D11_BUFFER_DESC ivd{};
	ivd.ByteWidth      = Im3DVbMaxVerts() * sizeof(WorldIm3DVertex);
	ivd.Usage          = m_useDefaultSrvRing ? D3D11_USAGE_DEFAULT : D3D11_USAGE_DYNAMIC;
	ivd.BindFlags      = D3D11_BIND_VERTEX_BUFFER;
	ivd.CPUAccessFlags = m_useDefaultSrvRing ? 0u : D3D11_CPU_ACCESS_WRITE;
	D3D11_BUFFER_DESC iid{};
	iid.ByteWidth      = Im3DIbMaxIndices() * sizeof(uint32_t);
	iid.Usage          = m_useDefaultSrvRing ? D3D11_USAGE_DEFAULT : D3D11_USAGE_DYNAMIC;
	iid.BindFlags      = D3D11_BIND_INDEX_BUFFER;
	iid.CPUAccessFlags = m_useDefaultSrvRing ? 0u : D3D11_CPU_ACCESS_WRITE;
	for (uint32_t s = 0; s < nImSlots; ++s) {
		if (FAILED(m_dev->CreateBuffer(&ivd, nullptr, &m_im3dVb[s]))) return false;
		if (FAILED(m_dev->CreateBuffer(&iid, nullptr, &m_im3dIb[s]))) return false;
	}

	D3D11_BLEND_DESC badd{};
	badd.RenderTarget[0].BlendEnable           = TRUE;
	badd.RenderTarget[0].SrcBlend              = D3D11_BLEND_SRC_ALPHA;
	badd.RenderTarget[0].DestBlend             = D3D11_BLEND_ONE;
	badd.RenderTarget[0].BlendOp               = D3D11_BLEND_OP_ADD;
	badd.RenderTarget[0].SrcBlendAlpha         = D3D11_BLEND_ONE;
	badd.RenderTarget[0].DestBlendAlpha        = D3D11_BLEND_ONE;
	badd.RenderTarget[0].BlendOpAlpha          = D3D11_BLEND_OP_ADD;
	badd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
	m_dev->CreateBlendState(&badd, &m_bsAdditive);

	D3D11_BLEND_DESC b11 = badd;
	b11.RenderTarget[0].SrcBlend  = D3D11_BLEND_ONE;
	b11.RenderTarget[0].DestBlend = D3D11_BLEND_ONE;
	m_dev->CreateBlendState(&b11, &m_bsAddOne);

	D3D11_BLEND_DESC bnc{};
	bnc.RenderTarget[0].BlendEnable           = TRUE;
	bnc.RenderTarget[0].SrcBlend              = D3D11_BLEND_ZERO;
	bnc.RenderTarget[0].DestBlend             = D3D11_BLEND_ONE;
	bnc.RenderTarget[0].BlendOp               = D3D11_BLEND_OP_ADD;
	bnc.RenderTarget[0].SrcBlendAlpha         = D3D11_BLEND_ZERO;
	bnc.RenderTarget[0].DestBlendAlpha        = D3D11_BLEND_ONE;
	bnc.RenderTarget[0].BlendOpAlpha          = D3D11_BLEND_OP_ADD;
	bnc.RenderTarget[0].RenderTargetWriteMask = 0;
	m_dev->CreateBlendState(&bnc, &m_bsNoColor);

	D3D11_DEPTH_STENCIL_DESC dsoff{};
	dsoff.DepthEnable    = FALSE;
	dsoff.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
	dsoff.DepthFunc      = D3D11_COMPARISON_ALWAYS;
	m_dev->CreateDepthStencilState(&dsoff, &m_dsOff);

	D3D11_DEPTH_STENCIL_DESC dsaw{};
	dsaw.DepthEnable    = TRUE;
	dsaw.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
	dsaw.DepthFunc      = D3D11_COMPARISON_ALWAYS;
	m_dev->CreateDepthStencilState(&dsaw, &m_dsAlwaysWrite);

	D3D11_SAMPLER_DESC sc{};
	sc.Filter         = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
	sc.AddressU       = D3D11_TEXTURE_ADDRESS_CLAMP;
	sc.AddressV       = D3D11_TEXTURE_ADDRESS_CLAMP;
	sc.AddressW       = D3D11_TEXTURE_ADDRESS_CLAMP;
	sc.ComparisonFunc = D3D11_COMPARISON_NEVER;
	sc.MaxLOD         = D3D11_FLOAT32_MAX;
	m_dev->CreateSamplerState(&sc, &m_smpClamp);

	// Biased rasterizer states for Z-tested non-Z-writing Im3D overlays (car/static shadows on sloped roads in Reversed-Z).
	D3D11_RASTERIZER_DESC rsb{};
	rsb.FillMode = D3D11_FILL_SOLID; rsb.CullMode = D3D11_CULL_BACK; rsb.DepthClipEnable = TRUE; rsb.MultisampleEnable = TRUE;
	rsb.DepthBias = 64; rsb.SlopeScaledDepthBias = 1.5f;
	m_dev->CreateRasterizerState(&rsb, &m_rsIm3dBiasCcw);
	D3D11_RASTERIZER_DESC rsbCw = rsb; rsbCw.FrontCounterClockwise = TRUE;
	m_dev->CreateRasterizerState(&rsbCw, &m_rsIm3dBiasCw);
	D3D11_RASTERIZER_DESC rsbNone = rsb; rsbNone.CullMode = D3D11_CULL_NONE;
	m_dev->CreateRasterizerState(&rsbNone, &m_rsIm3dBiasNone);

	if (!m_useDefaultSrvRing) {
		D3D11_BUFFER_DESC stg{ kMegaStageBytes, D3D11_USAGE_DYNAMIC, D3D11_BIND_VERTEX_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0 };
		m_dev->CreateBuffer(&stg, nullptr, &m_megaStageBuf);
		m_megaStageOff = 0u; m_megaStageNeedDiscard = true;
	}
	m_skinOpaque.reserve(512);
	m_skinAlpha.reserve(128);
	return true;
}

void RetainedGpuRenderer::ShutdownSkinnedAndIm3DResources()
{
	auto rel = [](auto *&p) { if (p) { p->Release(); p = nullptr; } };
	rel(m_rsIm3dBiasNone); rel(m_rsIm3dBiasCw); rel(m_rsIm3dBiasCcw);
	rel(m_smpClamp); rel(m_dsAlwaysWrite); rel(m_dsOff); rel(m_bsNoColor); rel(m_bsAddOne); rel(m_bsAdditive);
	for (uint32_t s = 0; s < kRingCount; ++s) {
		rel(m_im3dIb[s]);
		rel(m_im3dVb[s]);
	}
	m_im3dVertCursor = 0; m_im3dIdxCursor = 0;
	m_im3dVbNeedDiscard = true; m_im3dIbNeedDiscard = true;
	for (uint32_t s = 0; s < kRingCount; ++s) {
		rel(m_boneSrv[s]);
		rel(m_boneBuf[s]);
	}
	rel(m_localPedDrawSrv); rel(m_localPedDrawBuf);
	rel(m_localPedBoneSrv); rel(m_localPedBoneBuf);
	rel(m_megaStageBuf); m_megaStageOff = 0u; m_megaStageNeedDiscard = true;
	rel(m_skinIb); rel(m_skinVb);
}

void RetainedGpuRenderer::StageCopyToDefaultBuf(ID3D11Buffer *dst, uint32_t dstOff, const void *src, uint32_t bytes)
{
	if (!dst || !m_ctx || !src || bytes == 0u) return;
	if (!m_megaStageBuf || m_useDefaultSrvRing || bytes > kMegaStageBytes) {
		const D3D11_BOX box{ dstOff, 0u, 0u, dstOff + bytes, 1u, 1u };
		m_ctx->UpdateSubresource(dst, 0, &box, src, 0, 0);
		return;
	}
	const uint32_t alignedOff = (m_megaStageOff + 15u) & ~15u;
	const bool doDiscard = m_megaStageNeedDiscard || (alignedOff + bytes > kMegaStageBytes);
	const uint32_t srcOff = doDiscard ? 0u : alignedOff;
	D3D11_MAPPED_SUBRESOURCE ms{};
	if (SUCCEEDED(m_ctx->Map(m_megaStageBuf, 0, doDiscard ? D3D11_MAP_WRITE_DISCARD : D3D11_MAP_WRITE_NO_OVERWRITE, 0, &ms))) {
		const bool ok = (ms.pData != nullptr);
		if (ok) memcpy(static_cast<uint8_t *>(ms.pData) + srcOff, src, bytes);
		m_ctx->Unmap(m_megaStageBuf, 0);
		if (!ok) return;
		const D3D11_BOX sbox{ srcOff, 0u, 0u, srcOff + bytes, 1u, 1u };
		m_ctx->CopySubresourceRegion(dst, 0, dstOff, 0, 0, m_megaStageBuf, 0, &sbox);
		m_megaStageOff = srcOff + bytes;
		m_megaStageNeedDiscard = false;
	} else {
		const D3D11_BOX box{ dstOff, 0u, 0u, dstOff + bytes, 1u, 1u };
		m_ctx->UpdateSubresource(dst, 0, &box, src, 0, 0);
	}
}

void RetainedGpuRenderer::UploadSkinnedVerts(uint32_t baseVert, const CanonicalSkinnedVertex *verts, uint32_t vertCount)
{
	if (!m_skinVb || !m_ctx || !verts || vertCount == 0 || baseVert + vertCount > kSkinVbMaxVerts) return;
	StageCopyToDefaultBuf(m_skinVb, baseVert * sizeof(CanonicalSkinnedVertex), verts, vertCount * static_cast<uint32_t>(sizeof(CanonicalSkinnedVertex)));
}

void RetainedGpuRenderer::UploadSkinnedIndices(uint32_t startIdx, const uint32_t *indices, uint32_t indexCount)
{
	if (!m_skinIb || !m_ctx || !indices || indexCount == 0 || startIdx + indexCount > kSkinIbMaxIndices) return;
	StageCopyToDefaultBuf(m_skinIb, startIdx * sizeof(uint32_t), indices, indexCount * static_cast<uint32_t>(sizeof(uint32_t)));
}

void RetainedGpuRenderer::DrawSkinnedRuns(const RetainedFrameEnv &env, const std::vector<SkinnedInstRun> &runs)
{
	if (runs.empty() || !m_identIdsVb) {
		m_hasPendingRawEnv = false;
		return;
	}

	FrameCB cb{};
	EnsureFrameCbUploaded(env, cb);
	if (m_recordingReplayCl && m_clAborted)
		return;

	ID3D11Buffer *vbs[2] = { m_skinVb, m_identIdsVb };
	UINT strides[2]      = { sizeof(CanonicalSkinnedVertex), sizeof(uint32_t) };
	UINT offsets[2]      = { 0, 0 };
	m_ctx->IASetInputLayout(m_shaders.ilSkinned);
	m_ctx->IASetVertexBuffers(0, 2, vbs, strides, offsets);
	m_ctx->IASetIndexBuffer(m_skinIb, DXGI_FORMAT_R32_UINT, 0);
	m_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

	ID3D11ShaderResourceView *vsSrvs[2] = { m_drawSrv[m_ringIdx], m_boneSrv[m_ringIdx] };
	m_ctx->VSSetShader(m_shaders.vsSkinned, nullptr, 0);
	m_ctx->VSSetConstantBuffers(0, 1, &m_curFrameCb);
	m_ctx->VSSetShaderResources(0, 2, vsSrvs);
	if (m_motionSrv[m_ringIdx]) m_ctx->VSSetShaderResources(7, 1, &m_motionSrv[m_ringIdx]);
	m_ctx->PSSetConstantBuffers(0, 1, &m_curFrameCb);
	ID3D11SamplerState *smp = ActiveWorldSampler();
	m_ctx->PSSetSamplers(0, 1, &smp);

	bool anyLocalPedRun = false;
	for (const SkinnedInstRun &r : runs) {
		if (r.indexCount != 0 && r.instanceCount != 0 && r.isLocalPed != 0u) { anyLocalPedRun = true; break; }
	}
	bool hasLiveLocalPed = false;
	if (anyLocalPedRun && (m_curHasLiveView || m_recordingReplayCl) &&
	    m_localPedBoneBuf && m_localPedBoneSrv && m_localPedDrawBuf && m_localPedDrawSrv &&
	    mc::retained::HasLocalLivePose()) {
		if (m_recordingReplayCl) {
			// ReplayCL recording: never Map() dynamic buffers on deferred context; UpdateReplayClFrameCbs uploads on immCtx!
			hasLiveLocalPed = true;
		} else {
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
				if (SUCCEEDED(m_ctx->Map(m_localPedBoneBuf, 0, D3D11_MAP_WRITE_DISCARD, 0, &lms))) {
					if (lms.pData) { memcpy(lms.pData, liveBones, liveCnt * 12u * sizeof(float)); hasLiveLocalPed = true; }
					m_ctx->Unmap(m_localPedBoneBuf, 0);
				}
			}
		}
	}

	uint8_t  curAlphaBlend = 0xFFu;
	uint8_t  curZWrite     = 0xFFu;
	uint8_t  curCull       = 0xFFu;
	uint16_t curBucket     = 0xFFFEu;
	ID3D11PixelShader *curPs = nullptr;
	ID3D11ShaderResourceView *curSingle = reinterpret_cast<ID3D11ShaderResourceView *>(1);
	bool curIsSingle = false;
	float bf[4] = {};

	for (const SkinnedInstRun &r : runs) {
		if (r.indexCount == 0 || r.instanceCount == 0)
			continue;
		const bool useLocalLive = hasLiveLocalPed && (r.isLocalPed != 0u);
		if (!useLocalLive && !SphereInFrustumSk(r.boundSphere, cb.frustumPlanes))
			continue;
		if (r.alphaBlend != curAlphaBlend) {
			curAlphaBlend = r.alphaBlend;
			m_ctx->OMSetBlendState(curAlphaBlend ? m_bsAlpha : m_bsOpaque, bf, 0xFFFFFFFFu);
		}
		if (r.zWrite != curZWrite) {
			curZWrite = r.zWrite;
			m_ctx->OMSetDepthStencilState(curZWrite ? m_dsWrite : m_dsReadOnly, 0);
		}
		if (r.cullMode != curCull) {
			curCull = r.cullMode;
			m_ctx->RSSetState((curCull == 1u) ? m_rsCullNone : ((curCull == 2u) ? m_rsCullCw : m_rsCullCcw));
		}
		const bool earlyZ = (r.hasAlphaTest == 0u && r.alphaBlend == 0u && r.zWrite != 0u);
		if (r.bucketId != TexArrayHandle::kInvalidBucket) {
			ID3D11PixelShader *wantPs = (earlyZ && m_shaders.psArrayOpaque) ? m_shaders.psArrayOpaque : m_shaders.psArray;
			if (curPs != wantPs) {
				curPs = wantPs;
				m_ctx->PSSetShader(curPs, nullptr, 0);
			}
			if (curIsSingle || r.bucketId != curBucket) {
				curIsSingle = false;
				curBucket   = r.bucketId;
				ID3D11ShaderResourceView *srv = m_texPool.BucketSrv(curBucket);
				m_ctx->PSSetShaderResources(2, 1, &srv);
			}
		} else {
			ID3D11PixelShader *wantPs = (earlyZ && m_shaders.psSingleOpaque) ? m_shaders.psSingleOpaque : m_shaders.psSingle;
			if (curPs != wantPs) {
				curPs = wantPs;
				m_ctx->PSSetShader(curPs, nullptr, 0);
			}
			if (!curIsSingle || r.singleSrv != curSingle) {
				curIsSingle = true;
				curSingle   = r.singleSrv;
				m_ctx->PSSetShaderResources(3, 1, &curSingle);
			}
		}
		if (useLocalLive) {
			GpuDrawItem ld = r.localDraw;
			ld.persistSlot = 0u;
			ld.motionId    = 0u;
			ld.flags      |= 65536u; // aimLock keeps exact tick aim yaw; GPU localAimRot adds 0ms live mouse yaw delta (gated on |sin|>1e-5)
			if (m_recordingReplayCl) {
				if (m_clLocalPedDrawCount >= kMaxLocalPedSubmeshes) { AbortCl("locPedSlots"); break; }
				const uint32_t slot = m_clLocalPedDrawCount++;
				if (m_clLocalPedDraws.size() <= slot) m_clLocalPedDraws.resize(kMaxLocalPedSubmeshes);
				m_clLocalPedDraws[slot] = ld;
				ID3D11ShaderResourceView *locSrvs[2] = { m_localPedDrawSrv, m_localPedBoneSrv };
				m_ctx->VSSetShaderResources(0, 2, locSrvs);
				m_ctx->DrawIndexedInstanced(r.indexCount, 1u, r.indexStart, static_cast<INT>(r.baseVertex), slot);
				m_ctx->VSSetShaderResources(0, 2, vsSrvs);
			} else {
				D3D11_MAPPED_SUBRESOURCE dms{};
				if (SUCCEEDED(m_ctx->Map(m_localPedDrawBuf, 0, D3D11_MAP_WRITE_DISCARD, 0, &dms))) {
					if (dms.pData) memcpy(dms.pData, &ld, sizeof(ld));
					m_ctx->Unmap(m_localPedDrawBuf, 0);
					ID3D11ShaderResourceView *locSrvs[2] = { m_localPedDrawSrv, m_localPedBoneSrv };
					m_ctx->VSSetShaderResources(0, 2, locSrvs);
					m_ctx->DrawIndexedInstanced(r.indexCount, 1u, r.indexStart, static_cast<INT>(r.baseVertex), 0u);
					m_ctx->VSSetShaderResources(0, 2, vsSrvs);
				} else {
					m_ctx->DrawIndexedInstanced(r.indexCount, r.instanceCount, r.indexStart,
					                            static_cast<INT>(r.baseVertex), r.startInstance);
				}
			}
		} else {
			m_ctx->DrawIndexedInstanced(r.indexCount, r.instanceCount, r.indexStart,
			                            static_cast<INT>(r.baseVertex), r.startInstance);
		}
		++m_lastDrawCalls;
		++m_frameDrawCalls;
	}

	ID3D11ShaderResourceView *nullSrvs[2] = {};
	m_ctx->PSSetShaderResources(2, 2, nullSrvs);
	m_ctx->VSSetShaderResources(0, 2, nullSrvs);
}

void RetainedGpuRenderer::ExecuteSkinnedBatch(const RetainedFrameEnv &env, const SkinnedDrawSubmit *items, uint32_t count,
                                              const float *boneFloat4s, uint32_t float4Count, bool isReplay, uint32_t cmdOff)
{
	if (!m_dev || !m_ctx || !m_skinVb || !m_skinIb || !m_boneBuf[m_ringIdx] || !m_drawBuf[m_ringIdx] || !m_frameCbSlots[0] || !m_identIdsVb ||
	    !items || count == 0 || !boneFloat4s || float4Count == 0) {
		m_hasPendingRawEnv = false;
		return;
	}

	// Fast path [Replay]: 0 TexArrayPool lookups, 0 bone uploads, 0 GpuDrawItem uploads, 0 sorting!
	if (isReplay && m_frameCacheValid && m_cachedPoolEpoch == m_texPool.Epoch()) {
		CompiledSkinnedBatch *cached = nullptr;
		if (m_replaySkinCursor < m_cachedSkinCount && m_cachedSkinned[m_replaySkinCursor].cmdOff == cmdOff) {
			cached = &m_cachedSkinned[m_replaySkinCursor++];
		} else {
			for (size_t i = m_replaySkinCursor; i < m_cachedSkinCount; ++i) {
				if (m_cachedSkinned[i].cmdOff == cmdOff) {
					cached = &m_cachedSkinned[i];
					m_replaySkinCursor = i + 1;
					break;
				}
			}
		}
		if (cached) {
			DrawSkinnedRuns(env, cached->runs);
			return;
		}
	}

	if (m_recordingReplayCl) {
		AbortCl("retSkinMiss");
		m_hasPendingRawEnv = false;
		return;
	}

	const uint32_t nItems = (std::min)(count, kMaxDrawsPerBatch);
	const uint32_t nF4    = (std::min)(float4Count, kMaxBoneFloat4s);
	const bool canCache   = !isReplay && m_frameCacheValid;

	// Sub-allocate bone float4s aligned to 3 float4s (1 bone) + GpuDrawItem span.
	uint32_t boneF4Base = 0;
	uint32_t drawBase   = 0;
	const uint32_t alignedBoneCursor = ((m_frameBoneCursor + 2u) / 3u) * 3u;
	if (!isReplay && alignedBoneCursor + nF4 <= kMaxBoneFloat4s && m_frameDrawCursor + nItems <= FrameMaxDraws()) {
		boneF4Base = alignedBoneCursor;
		drawBase   = m_frameDrawCursor;
		m_frameBoneCursor = alignedBoneCursor + nF4;
		m_frameDrawCursor += nItems;
	} else {
		m_frameCacheValid = false;
	}
	const uint32_t boneIdxBase = boneF4Base / 3u;

	if (m_useDefaultSrvRing) {
		const UINT b0 = boneF4Base * 16u;
		const D3D11_BOX bx{ b0, 0u, 0u, b0 + nF4 * 16u, 1u, 1u };
		m_ctx->UpdateSubresource(m_boneBuf[m_ringIdx], 0, &bx, boneFloat4s, 0, 0);
	} else if (m_prepSkipDraw) {
		const uint32_t endF4 = boneF4Base + nF4;
		if (m_boneCpu.size() < endF4 * 4u) m_boneCpu.resize(endF4 * 4u);
		memcpy(m_boneCpu.data() + boneF4Base * 4u, boneFloat4s, nF4 * 16u);
		if (endF4 > m_boneCpuEndF4) m_boneCpuEndF4 = endF4;
	} else {
		const bool doDiscard = !m_mapNoOverwriteSrv || !m_boneBufDiscarded || boneF4Base == 0u;
		D3D11_MAPPED_SUBRESOURCE bms{};
		if (SUCCEEDED(m_ctx->Map(m_boneBuf[m_ringIdx], 0,
		                         doDiscard ? D3D11_MAP_WRITE_DISCARD : D3D11_MAP_WRITE_NO_OVERWRITE, 0, &bms))) {
			if (bms.pData) memcpy(static_cast<uint8_t *>(bms.pData) + boneF4Base * 16u, boneFloat4s, nF4 * 16u);
			m_ctx->Unmap(m_boneBuf[m_ringIdx], 0);
			m_boneBufDiscarded = true;
			++m_frameMapCalls;
		}
	}

	// Partition A (opaque zWrite=1): globally sort for maximum GPU instancing & minimum state binds.
	// Partition B (alphaBlend=1 or zWrite=0): strictly preserve submission order (hair/glasses/fading peds).
	m_skinOpaque.clear();
	m_skinAlpha.clear();
	for (uint32_t i = 0; i < nItems; ++i) {
		const SkinnedDrawSubmit &in = items[i];
		TexArrayHandle th{};
		if (in.srcTex && (in.flags & 1u))
			th = m_texPool.ResolveOrUpload(in.srcTex, in.texKey, in.texRev, in.texValidMips);

		SkinnedSortRec rec{};
		rec.srcIdx     = i;
		rec.indexStart = in.indexStart;
		rec.indexCount = in.indexCount;
		rec.baseVertex = in.baseVertex;
		rec.bucketId   = th.bucketId;
		rec.texSlice   = th.Valid() ? th.sliceIdx : 0xFFFFu;
		rec.alphaBlend   = in.alphaBlend;
		rec.zWrite       = in.zWrite;
		rec.cullMode     = in.cullMode;
		rec.hasAlphaTest = (in.flags & 8u) ? 1u : 0u;
		rec.isLocalPed   = (in.flags & 0x00100000u) ? 1u : 0u;
		rec.singleSrv    = th.Valid() ? nullptr : in.srcSrv;

		if (in.alphaBlend == 0u && in.zWrite != 0u)
			m_skinOpaque.push_back(rec);
		else
			m_skinAlpha.push_back(rec);
	}

	std::sort(m_skinOpaque.begin(), m_skinOpaque.end(), [](const SkinnedSortRec &a, const SkinnedSortRec &b) {
		if (a.hasAlphaTest != b.hasAlphaTest) return a.hasAlphaTest < b.hasAlphaTest;
		if (a.cullMode     != b.cullMode)     return a.cullMode     < b.cullMode;
		if (a.bucketId     != b.bucketId)     return a.bucketId     < b.bucketId;
		if (a.singleSrv    != b.singleSrv)    return a.singleSrv    < b.singleSrv;
		if (a.baseVertex   != b.baseVertex)   return a.baseVertex   < b.baseVertex;
		if (a.indexStart   != b.indexStart)   return a.indexStart   < b.indexStart;
		return a.indexCount < b.indexCount;
	});

	CompiledSkinnedBatch *batchPtr = nullptr;
	if (canCache && m_frameCacheValid) {
		if (m_cachedSkinCount >= m_cachedSkinned.size())
			m_cachedSkinned.resize(m_cachedSkinCount + 1);
		batchPtr = &m_cachedSkinned[m_cachedSkinCount++];
	} else {
		batchPtr = &m_scratchSkinned;
	}
	batchPtr->cmdOff = cmdOff;
	batchPtr->runs.clear();

	m_passDraws[0].clear();
	m_passDraws[0].reserve(nItems);

	auto emitPartition = [&](const std::vector<SkinnedSortRec> &part) {
		size_t pos = 0;
		while (pos < part.size()) {
			const SkinnedSortRec &first = part[pos];
			const uint32_t runStart = drawBase + static_cast<uint32_t>(m_passDraws[0].size());
			size_t runEnd = pos;
			float runSphere[4] = {};
			while (runEnd < part.size()) {
				const SkinnedSortRec &r = part[runEnd];
				if (r.indexStart != first.indexStart || r.indexCount != first.indexCount ||
				    r.baseVertex != first.baseVertex || r.alphaBlend != first.alphaBlend ||
				    r.zWrite     != first.zWrite     || r.cullMode   != first.cullMode   ||
				    r.hasAlphaTest != first.hasAlphaTest || r.isLocalPed != first.isLocalPed ||
				    (first.isLocalPed != 0u && runEnd > pos) ||
				    r.bucketId   != first.bucketId   || r.singleSrv  != first.singleSrv)
					break;
				const SkinnedDrawSubmit &in = items[r.srcIdx];
				MergeBoundSpheresSk(runSphere, in.boundSphere);
				GpuDrawItem gd{};
				gd.worldRow0[0] = in.ambientRgb[0];  gd.worldRow0[1] = in.ambientRgb[1];  gd.worldRow0[2] = in.ambientRgb[2];
				gd.worldRow1[0] = in.sunColorRgb[0]; gd.worldRow1[1] = in.sunColorRgb[1]; gd.worldRow1[2] = in.sunColorRgb[2];
				gd.worldRow2[0] = in.sunDir[0];      gd.worldRow2[1] = in.sunDir[1];      gd.worldRow2[2] = in.sunDir[2];
				gd.texSlice    = r.texSlice;
				gd.matColor    = in.matColor;
				gd.flags       = in.flags & ~0x00100000u;
				gd.alphaRef    = in.alphaRef;
				gd.persistSlot = boneIdxBase + in.boneOffset;
				gd.indexStart  = in.indexStart;
				gd.indexCount  = in.indexCount;
				gd.baseVertex  = in.baseVertex;
				gd.motionId    = boneIdxBase + in.prevBoneOffset;
				gd.groupId     = in.motionId;
				m_passDraws[0].push_back(gd);
				++runEnd;
			}
			SkinnedInstRun run{};
			memcpy(run.boundSphere, runSphere, 16);
			run.indexStart    = first.indexStart;
			run.indexCount    = first.indexCount;
			run.baseVertex    = first.baseVertex;
			run.startInstance = runStart;
			run.instanceCount = static_cast<uint32_t>(runEnd - pos);
			run.bucketId      = first.bucketId;
			run.alphaBlend    = first.alphaBlend;
			run.zWrite        = first.zWrite;
			run.cullMode      = first.cullMode;
			run.hasAlphaTest  = first.hasAlphaTest;
			run.isLocalPed    = first.isLocalPed;
			run.singleSrv     = first.singleSrv;
			if (first.isLocalPed != 0u && !m_passDraws[0].empty())
				run.localDraw = m_passDraws[0].back();
			batchPtr->runs.push_back(run);
			pos = runEnd;
		}
	};

	emitPartition(m_skinOpaque);
	emitPartition(m_skinAlpha);

	if (!m_passDraws[0].empty())
		UploadDrawItems(drawBase, m_passDraws[0].data(), static_cast<uint32_t>(m_passDraws[0].size()));
	if (!isReplay && m_texPool.Epoch() != m_cachedPoolEpoch)
		m_frameCacheValid = false;

	if (m_prepSkipDraw) { m_hasPendingRawEnv = false; return; }
	DrawSkinnedRuns(env, batchPtr->runs);
}

void RetainedGpuRenderer::DrawIm3DRuns(const RetainedFrameEnv &env, const CompiledIm3DBatch &batch)
{
	if (batch.runs.empty() || !m_identIdsVb) {
		m_hasPendingRawEnv = false;
		return;
	}

	FrameCB cb{};
	EnsureFrameCbUploaded(env, cb);
	if (m_recordingReplayCl && m_clAborted)
		return;

	const uint32_t ms = Im3dSlot();
	ID3D11Buffer *vbs[2] = { m_im3dVb[ms], m_identIdsVb };
	UINT strides[2]      = { sizeof(WorldIm3DVertex), sizeof(uint32_t) };
	UINT offsets[2]      = { 0, 0 };
	m_ctx->IASetInputLayout(m_shaders.ilIm3D);
	m_ctx->IASetVertexBuffers(0, 2, vbs, strides, offsets);
	m_ctx->IASetIndexBuffer(m_im3dIb[ms], DXGI_FORMAT_R32_UINT, 0);
	m_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

	m_ctx->VSSetShader(m_shaders.vsIm3D, nullptr, 0);
	m_ctx->VSSetConstantBuffers(0, 1, &m_curFrameCb);
	m_ctx->VSSetShaderResources(0, 1, &m_drawSrv[m_ringIdx]);
	if (m_motionSrv[m_ringIdx]) m_ctx->VSSetShaderResources(7, 1, &m_motionSrv[m_ringIdx]);
	m_ctx->PSSetConstantBuffers(0, 1, &m_curFrameCb);
	ID3D11SamplerState *worldSmp = ActiveWorldSampler();
	ID3D11SamplerState *curSmp   = nullptr;

	ID3D11PixelShader       *curPs  = nullptr;
	ID3D11BlendState        *curBs  = nullptr;
	ID3D11DepthStencilState *curDs  = nullptr;
	ID3D11RasterizerState   *curRs  = nullptr;
	ID3D11ShaderResourceView *curSrv = reinterpret_cast<ID3D11ShaderResourceView *>(1);
	float bf[4] = {};

	const uint32_t nRuns = static_cast<uint32_t>(batch.runs.size());
	for (uint32_t i = 0; i < nRuns; ++i) {
		const Im3DMergedRun &r = batch.runs[i];
		ID3D11PixelShader *wantPs = ((r.flags & 8u) == 0u && m_shaders.psIm3DOpaque)
			? m_shaders.psIm3DOpaque : m_shaders.psIm3D;
		if (wantPs != curPs) { curPs = wantPs; m_ctx->PSSetShader(curPs, nullptr, 0); }
		if (r.bs != curBs) { curBs = r.bs; m_ctx->OMSetBlendState(curBs, bf, 0xFFFFFFFFu); }
		if (r.ds != curDs) { curDs = r.ds; m_ctx->OMSetDepthStencilState(curDs, 0); }
		if (r.rs != curRs) { curRs = r.rs; m_ctx->RSSetState(curRs); }
		ID3D11SamplerState *wantSmp = ((r.flags & 32u) && m_smpClamp) ? m_smpClamp : worldSmp;
		if (wantSmp != curSmp) { curSmp = wantSmp; m_ctx->PSSetSamplers(0, 1, &curSmp); }
		if ((r.flags & 1u) && r.srv != curSrv) {
			curSrv = r.srv;
			m_ctx->PSSetShaderResources(3, 1, &curSrv);
		}
		m_ctx->DrawIndexedInstanced(r.indexCount, 1u, batch.baseIdx + r.startIndex,
		                            static_cast<INT>(batch.baseVert), batch.drawBase + i);
		++m_lastDrawCalls;
		++m_frameDrawCalls;
	}

	ID3D11ShaderResourceView *nullSrv = nullptr;
	m_ctx->PSSetShaderResources(3, 1, &nullSrv);
	m_ctx->VSSetShaderResources(0, 1, &nullSrv);
	m_ctx->VSSetShaderResources(7, 1, &nullSrv);
}

void RetainedGpuRenderer::ExecuteIm3DBatch(const RetainedFrameEnv &env, const WorldIm3DVertex *verts, uint32_t vertCount,
                                           const uint32_t *indices, uint32_t indexCount,
                                           const Im3DDrawSubmit *draws, uint32_t drawCount, bool isReplay, uint32_t cmdOff)
{
	const uint32_t ms = Im3dSlot();
	if (!m_dev || !m_ctx || !m_im3dVb[ms] || !m_im3dIb[ms] || !m_frameCbSlots[0] || !m_drawBuf[m_ringIdx] || !m_drawSrv[m_ringIdx] || !m_identIdsVb ||
	    !verts || vertCount == 0 || !indices || indexCount == 0 || !draws || drawCount == 0) {
		m_hasPendingRawEnv = false;
		return;
	}

	// Fast path [Replay]: 0 VB/IB Map+memcpy, 0 draw metadata upload, 0 merge work!
	if (isReplay && m_frameCacheValid) {
		CompiledIm3DBatch *cached = nullptr;
		if (m_replayIm3DCursor < m_cachedIm3DCount && m_cachedIm3D[m_replayIm3DCursor].cmdOff == cmdOff) {
			cached = &m_cachedIm3D[m_replayIm3DCursor++];
		} else {
			for (size_t i = m_replayIm3DCursor; i < m_cachedIm3DCount; ++i) {
				if (m_cachedIm3D[i].cmdOff == cmdOff) {
					cached = &m_cachedIm3D[i];
					m_replayIm3DCursor = i + 1;
					break;
				}
			}
		}
		if (cached) {
			DrawIm3DRuns(env, *cached);
			return;
		}
	}

	if (m_recordingReplayCl) {
		AbortCl("retIm3DMiss");
		m_hasPendingRawEnv = false;
		return;
	}

	const uint32_t maxV = Im3DVbMaxVerts();
	const uint32_t maxI = Im3DIbMaxIndices();
	const uint32_t nV = (std::min)(vertCount, maxV);
	const uint32_t nI = (std::min)(indexCount, maxI);
	const bool canCache = !isReplay && m_frameCacheValid;

	CompiledIm3DBatch *batchPtr = nullptr;
	if (canCache) {
		if (m_cachedIm3DCount >= m_cachedIm3D.size())
			m_cachedIm3D.resize(m_cachedIm3DCount + 1);
		batchPtr = &m_cachedIm3D[m_cachedIm3DCount++];
	} else {
		batchPtr = &m_scratchIm3D;
	}
	CompiledIm3DBatch &b = *batchPtr;
	b.cmdOff = cmdOff;
	b.runs.clear();

	// Resolve states and merge consecutive runs with identical pipeline state + contiguous IB span.
	for (uint32_t i = 0; i < drawCount; ++i) {
		const Im3DDrawSubmit &d = draws[i];
		if (d.indexCount == 0 || d.startIndex + d.indexCount > nI)
			continue;

		// Skip zero-contribution additive Im3D draws (black/zero-alpha coronas, faded vehicle lights, etc.).
		if (d.alphaBlend != 0u && d.zWrite == 0u && d.dstBlend == D3DBLEND_ONE &&
		    (d.srcBlend == D3DBLEND_ONE || d.srcBlend == D3DBLEND_SRCALPHA)) {
			const bool needAlpha = (d.srcBlend == D3DBLEND_SRCALPHA);
			bool anyRgb          = ((d.flags & 16u) != 0u) && ((d.flags & 512u) == 0u);
			bool anyAlpha        = !needAlpha;
			bool anyContrib      = false;
			const uint32_t iEnd  = d.startIndex + d.indexCount;
			for (uint32_t k = d.startIndex; k < iEnd; ++k) {
				const uint32_t vi = indices[k];
				if (vi >= nV) continue;
				const uint32_t c = verts[vi].bgra; // D3DCOLOR 0xAARRGGBB
				if ((c & 0x00FFFFFFu) != 0u) anyRgb   = true;
				if ((c >> 24) != 0u)         anyAlpha = true;
				if (anyRgb && anyAlpha) {
					anyContrib = true;
					break;
				}
			}
			if (!anyContrib)
				continue;
		}

		ID3D11BlendState *bs = m_bsOpaque;
		if (d.alphaBlend) {
			if (d.srcBlend == D3DBLEND_ZERO && d.dstBlend == D3DBLEND_ONE)
				bs = m_bsNoColor;
			else if (d.srcBlend == D3DBLEND_ONE && d.dstBlend == D3DBLEND_ONE)
				bs = m_bsAddOne;
			else if (d.dstBlend == D3DBLEND_ONE)
				bs = m_bsAdditive;
			else
				bs = m_bsAlpha;
		}
		ID3D11DepthStencilState *ds = m_dsOff;
		if (!d.zEnable)
			ds = m_dsOff;
		else if (d.zFunc == D3DCMP_ALWAYS)
			ds = d.zWrite ? m_dsAlwaysWrite : m_dsOff;
		else
			ds = d.zWrite ? m_dsWrite : m_dsReadOnly;
		const bool useShadowBias = (d.zEnable != 0u && d.zWrite == 0u && d.zFunc != D3DCMP_ALWAYS && (d.flags & 64u) == 0u);
		ID3D11RasterizerState *rs = useShadowBias
			? ((d.cullMode == 1u) ? m_rsIm3dBiasNone : ((d.cullMode == 2u) ? m_rsIm3dBiasCw : m_rsIm3dBiasCcw))
			: ((d.cullMode == 1u) ? m_rsCullNone     : ((d.cullMode == 2u) ? m_rsCullCw     : m_rsCullCcw));
		ID3D11ShaderResourceView *effSrv = (d.flags & 1u) ? d.srv : nullptr;
		const float effAlphaRef = (d.flags & 8u) ? d.alphaRef : 0.0f;

		if (!b.runs.empty()) {
			Im3DMergedRun &prev = b.runs.back();
			if (prev.startIndex + prev.indexCount == d.startIndex &&
			    prev.bs == bs && prev.ds == ds && prev.rs == rs &&
			    prev.srv == effSrv && prev.flags == d.flags && prev.alphaRef == effAlphaRef) {
				prev.indexCount += d.indexCount;
				continue;
			}
		}
		b.runs.push_back({ d.startIndex, d.indexCount, d.flags, effAlphaRef, bs, ds, rs, effSrv });
	}
	if (b.runs.empty()) {
		m_hasPendingRawEnv = false;
		return;
	}

	const uint32_t nRuns = (std::min)(static_cast<uint32_t>(b.runs.size()), kMaxDrawsPerBatch);
	if (b.runs.size() > nRuns) b.runs.resize(nRuns);

	// Streaming NO_OVERWRITE append across Sim frames (DISCARD only on half-buffer wrap in BeginFrame or overflow).
	uint32_t baseV = 0, baseI = 0, drawBase = 0;
	bool discardV = true, discardI = true;
	if (!isReplay && m_im3dVertCursor + nV <= maxV &&
	    m_im3dIdxCursor + nI <= maxI &&
	    m_frameDrawCursor + nRuns <= FrameMaxDraws()) {
		baseV    = m_im3dVertCursor;
		baseI    = m_im3dIdxCursor;
		drawBase = m_frameDrawCursor;
		discardV = m_im3dVbNeedDiscard;
		discardI = m_im3dIbNeedDiscard;
		m_im3dVbNeedDiscard = false;
		m_im3dIbNeedDiscard = false;
		m_im3dVertCursor  += nV;
		m_im3dIdxCursor   += nI;
		m_frameDrawCursor += nRuns;
	} else {
		m_im3dVertCursor    = nV;
		m_im3dIdxCursor     = nI;
		m_im3dVbNeedDiscard = false;
		m_im3dIbNeedDiscard = false;
		m_frameCacheValid   = false;
	}
	b.baseVert = baseV;
	b.baseIdx  = baseI;
	b.drawBase = drawBase;

	if (m_useDefaultSrvRing) {
		const UINT vb0 = baseV * static_cast<UINT>(sizeof(WorldIm3DVertex));
		const D3D11_BOX vbx{ vb0, 0u, 0u, vb0 + nV * static_cast<UINT>(sizeof(WorldIm3DVertex)), 1u, 1u };
		m_ctx->UpdateSubresource(m_im3dVb[ms], 0, &vbx, verts, 0, 0);
		const UINT ib0 = baseI * static_cast<UINT>(sizeof(uint32_t));
		const D3D11_BOX ibx{ ib0, 0u, 0u, ib0 + nI * static_cast<UINT>(sizeof(uint32_t)), 1u, 1u };
		m_ctx->UpdateSubresource(m_im3dIb[ms], 0, &ibx, indices, 0, 0);
	} else if (m_prepSkipDraw) {
		if (m_im3dVbCpu.size() < baseV + nV) m_im3dVbCpu.resize(baseV + nV);
		memcpy(m_im3dVbCpu.data() + baseV, verts, nV * sizeof(WorldIm3DVertex));
		if (baseV + nV > m_im3dVbCpuEnd) m_im3dVbCpuEnd = baseV + nV;
		if (m_im3dIbCpu.size() < baseI + nI) m_im3dIbCpu.resize(baseI + nI);
		memcpy(m_im3dIbCpu.data() + baseI, indices, nI * sizeof(uint32_t));
		if (baseI + nI > m_im3dIbCpuEnd) m_im3dIbCpuEnd = baseI + nI;
	} else {
		D3D11_MAPPED_SUBRESOURCE msMap{};
		if (SUCCEEDED(m_ctx->Map(m_im3dVb[ms], 0, discardV ? D3D11_MAP_WRITE_DISCARD : D3D11_MAP_WRITE_NO_OVERWRITE, 0, &msMap))) {
			if (msMap.pData) memcpy(static_cast<uint8_t *>(msMap.pData) + baseV * sizeof(WorldIm3DVertex), verts, nV * sizeof(WorldIm3DVertex));
			m_ctx->Unmap(m_im3dVb[ms], 0);
			++m_frameMapCalls;
		}
		if (SUCCEEDED(m_ctx->Map(m_im3dIb[ms], 0, discardI ? D3D11_MAP_WRITE_DISCARD : D3D11_MAP_WRITE_NO_OVERWRITE, 0, &msMap))) {
			if (msMap.pData) memcpy(static_cast<uint8_t *>(msMap.pData) + baseI * sizeof(uint32_t), indices, nI * sizeof(uint32_t));
			m_ctx->Unmap(m_im3dIb[ms], 0);
			++m_frameMapCalls;
		}
	}

	m_passDraws[0].resize(nRuns);
	for (uint32_t i = 0; i < nRuns; ++i) {
		GpuDrawItem gd{};
		gd.flags    = b.runs[i].flags;
		gd.alphaRef = b.runs[i].alphaRef;
		m_passDraws[0][i] = gd;
	}
	UploadDrawItems(drawBase, m_passDraws[0].data(), nRuns);

	if (m_prepSkipDraw) { m_hasPendingRawEnv = false; return; }
	DrawIm3DRuns(env, b);
}

void RetainedGpuRenderer::FlushPrepSkipUploads()
{
	if (!m_ctx || m_useDefaultSrvRing) return;
	D3D11_MAPPED_SUBRESOURCE ms{};
	if (m_drawCpuEnd > 0u && m_drawBuf[m_ringIdx] && SUCCEEDED(m_ctx->Map(m_drawBuf[m_ringIdx], 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
		if (ms.pData) memcpy(ms.pData, m_drawCpu.data(), m_drawCpuEnd * sizeof(GpuDrawItem));
		m_ctx->Unmap(m_drawBuf[m_ringIdx], 0); m_drawBufDiscarded = true; ++m_frameMapCalls;
	}
	if (m_sbInitCpuEnd > 0u && m_sbInitArgsBuf[m_ringIdx] && SUCCEEDED(m_ctx->Map(m_sbInitArgsBuf[m_ringIdx], 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
		if (ms.pData) memcpy(ms.pData, m_sbInitCpu.data(), m_sbInitCpuEnd * sizeof(SbIndirectArgs));
		m_ctx->Unmap(m_sbInitArgsBuf[m_ringIdx], 0); m_sbInitArgsDiscarded = true; ++m_frameMapCalls;
	}
	if (m_boneCpuEndF4 > 0u && m_boneBuf[m_ringIdx] && SUCCEEDED(m_ctx->Map(m_boneBuf[m_ringIdx], 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
		if (ms.pData) memcpy(ms.pData, m_boneCpu.data(), m_boneCpuEndF4 * 16u);
		m_ctx->Unmap(m_boneBuf[m_ringIdx], 0); m_boneBufDiscarded = true; ++m_frameMapCalls;
	}
	const uint32_t ims = Im3dSlot();
	if (m_im3dVbCpuEnd > 0u && m_im3dVb[ims] && SUCCEEDED(m_ctx->Map(m_im3dVb[ims], 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
		if (ms.pData) memcpy(ms.pData, m_im3dVbCpu.data(), m_im3dVbCpuEnd * sizeof(WorldIm3DVertex));
		m_ctx->Unmap(m_im3dVb[ims], 0); m_im3dVbNeedDiscard = false; ++m_frameMapCalls;
	}
	if (m_im3dIbCpuEnd > 0u && m_im3dIb[ims] && SUCCEEDED(m_ctx->Map(m_im3dIb[ims], 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
		if (ms.pData) memcpy(ms.pData, m_im3dIbCpu.data(), m_im3dIbCpuEnd * sizeof(uint32_t));
		m_ctx->Unmap(m_im3dIb[ims], 0); m_im3dIbNeedDiscard = false; ++m_frameMapCalls;
	}
	if (!m_pendingPackJobs.empty() && m_shaders.csPackStatic && m_csCb && m_drawSrv[m_ringIdx] && m_megaIbSrv && m_mergedRefUav[MergedSlot()]) {
		ID3D11Buffer *nullVb = nullptr; UINT z = 0u;
		m_ctx->IASetVertexBuffers(0, 1, &nullVb, &z, &z);
		m_ctx->CSSetShader(m_shaders.csPackStatic, nullptr, 0);
		m_ctx->CSSetConstantBuffers(1, 1, &m_csCb);
		m_ctx->CSSetShaderResources(0, 1, &m_drawSrv[m_ringIdx]);
		m_ctx->CSSetShaderResources(5, 1, &m_megaIbSrv);
		m_ctx->CSSetUnorderedAccessViews(6, 1, &m_mergedRefUav[MergedSlot()], nullptr);
		for (const auto &j : m_pendingPackJobs) {
			RetainedCsCB csCb{};
			csCb.csCounts[0] = j.count; csCb.csCounts[1] = j.mergedBase; csCb.csCounts[3] = j.drawBase;
			UploadCsCb(csCb);
			m_ctx->Dispatch(j.count, 1u, 1u);
		}
		ID3D11ShaderResourceView *nullSrv = nullptr; ID3D11UnorderedAccessView *nullUav = nullptr;
		m_ctx->CSSetShaderResources(0, 1, &nullSrv); m_ctx->CSSetShaderResources(5, 1, &nullSrv);
		m_ctx->CSSetUnorderedAccessViews(6, 1, &nullUav, nullptr);
	}
	m_drawCpuEnd = m_sbInitCpuEnd = m_boneCpuEndF4 = m_im3dVbCpuEnd = m_im3dIbCpuEnd = 0;
	m_pendingPackJobs.clear();
}

} // namespace mc::gfx
