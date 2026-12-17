// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "retained_gpu.h"
#include "../core/debug_session.h"
#include "../core/telemetry.h"

#include <algorithm>
#include <math.h>
#include <string.h>

namespace mc::gfx {

namespace {

uint32_t AlignDown64HiZ(uint32_t v)
{
	return (v >= 64u) ? (v & ~63u) : 64u;
}

float MaxMatrixDiff(const D3DMATRIX &a, const D3DMATRIX &b)
{
	const float *fa = &a._11;
	const float *fb = &b._11;
	float m = 0.0f;
	for (int i = 0; i < 16; ++i) {
		const float d = fabsf(fa[i] - fb[i]);
		if (d > m) m = d;
	}
	return m;
}

} // namespace

bool RetainedGpuRenderer::EnsureHiZResources(uint32_t rtW, uint32_t rtH)
{
	// Exact multiple-of-64 half-res (e.g. 960x512 for 1080p, 1280x704 for 1440p):
	// cuts CsHiZInit4Mips depth loads 3.2x (avg 4.2 vs 13.5 loads/thread) while keeping all 7 mips exact /2!
	const uint32_t w = AlignDown64HiZ(rtW / 2u);
	const uint32_t h = AlignDown64HiZ(rtH / 2u);
	if (m_hiZTex && m_hiZW == w && m_hiZH == h)
		return true;

	auto rel = [](auto *&p) { if (p) { p->Release(); p = nullptr; } };
	for (uint32_t m = 0; m < kHiZMips; ++m) { rel(m_hiZMipSrv[m]); rel(m_hiZMipUav[m]); }
	rel(m_hiZMip3CopySrv); rel(m_hiZMip3Copy);
	rel(m_hiZFullSrv); rel(m_hiZTex);

	D3D11_TEXTURE2D_DESC td{};
	td.Width      = w;
	td.Height     = h;
	td.MipLevels  = kHiZMips;
	td.ArraySize  = 1;
	td.Format     = DXGI_FORMAT_R32_FLOAT;
	td.SampleDesc = { 1, 0 };
	td.Usage      = D3D11_USAGE_DEFAULT;
	td.BindFlags  = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
	if (FAILED(m_dev->CreateTexture2D(&td, nullptr, &m_hiZTex)) || !m_hiZTex)
		return false;

	D3D11_SHADER_RESOURCE_VIEW_DESC fsrv{};
	fsrv.Format              = DXGI_FORMAT_R32_FLOAT;
	fsrv.ViewDimension       = D3D11_SRV_DIMENSION_TEXTURE2D;
	fsrv.Texture2D.MipLevels = kHiZMips;
	if (FAILED(m_dev->CreateShaderResourceView(m_hiZTex, &fsrv, &m_hiZFullSrv)))
		return false;

	for (uint32_t m = 0; m < kHiZMips; ++m) {
		D3D11_SHADER_RESOURCE_VIEW_DESC ms{};
		ms.Format                    = DXGI_FORMAT_R32_FLOAT;
		ms.ViewDimension             = D3D11_SRV_DIMENSION_TEXTURE2D;
		ms.Texture2D.MostDetailedMip = m;
		ms.Texture2D.MipLevels       = 1;
		m_dev->CreateShaderResourceView(m_hiZTex, &ms, &m_hiZMipSrv[m]);

		D3D11_UNORDERED_ACCESS_VIEW_DESC mu{};
		mu.Format             = DXGI_FORMAT_R32_FLOAT;
		mu.ViewDimension      = D3D11_UAV_DIMENSION_TEXTURE2D;
		mu.Texture2D.MipSlice = m;
		m_dev->CreateUnorderedAccessView(m_hiZTex, &mu, &m_hiZMipUav[m]);
	}
	D3D11_TEXTURE2D_DESC ctd{};
	ctd.Width      = (std::max)(1u, w >> 3u);
	ctd.Height     = (std::max)(1u, h >> 3u);
	ctd.MipLevels  = 1;
	ctd.ArraySize  = 1;
	ctd.Format     = DXGI_FORMAT_R32_FLOAT;
	ctd.SampleDesc = { 1, 0 };
	ctd.Usage      = D3D11_USAGE_DEFAULT;
	ctd.BindFlags  = D3D11_BIND_SHADER_RESOURCE;
	if (SUCCEEDED(m_dev->CreateTexture2D(&ctd, nullptr, &m_hiZMip3Copy)) && m_hiZMip3Copy) {
		D3D11_SHADER_RESOURCE_VIEW_DESC csrv{};
		csrv.Format              = DXGI_FORMAT_R32_FLOAT;
		csrv.ViewDimension       = D3D11_SRV_DIMENSION_TEXTURE2D;
		csrv.Texture2D.MipLevels = 1;
		m_dev->CreateShaderResourceView(m_hiZMip3Copy, &csrv, &m_hiZMip3CopySrv);
	}
	m_hiZW     = w;
	m_hiZH     = h;
	m_hiZValid = false;
	return true;
}

bool RetainedGpuRenderer::IsSameHiZView(const RetainedFrameEnv &env, ID3D11ShaderResourceView *depthSrv) const
{
	if (!m_hiZValid || m_hiZFrameSeq != m_curFrameSeq)
		return false;
	if (depthSrv != m_hiZDepthSrv || env.rtWidth != m_hiZRtW || env.rtHeight != m_hiZRtH)
		return false;
	if (memcmp(&env.proj, &m_hiZProj, sizeof(D3DMATRIX)) != 0)
		return false;
	return MaxMatrixDiff(env.view, m_hiZView) < 1e-5f;
}

void RetainedGpuRenderer::BuildHiZ(ID3D11ShaderResourceView *depthSrv, uint32_t rtW, uint32_t rtH,
                                   const RetainedFrameEnv &env)
{
	if (!depthSrv || !m_csCb || !m_shaders.csHiZInit4 || !m_shaders.csHiZDown3 || !EnsureHiZResources(rtW, rtH))
		return;
	D3D11_SHADER_RESOURCE_VIEW_DESC dsd{};
	depthSrv->GetDesc(&dsd);
	if (dsd.ViewDimension == D3D11_SRV_DIMENSION_TEXTURE2DMS) {
		m_hiZValid = false;
		return;
	}

	ID3D11ShaderResourceView *nullSrv = nullptr;
	ID3D11UnorderedAccessView *nullUavs[4] = {};

	auto uploadDims = [&](uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH) {
		RetainedCsCB cb{};
		cb.csCounts[0] = srcW;
		cb.csCounts[3] = srcH;
		cb.csParams[0] = static_cast<float>(srcW) / static_cast<float>(dstW ? dstW : 1u);
		cb.csParams[1] = static_cast<float>(srcH) / static_cast<float>(dstH ? dstH : 1u);
		cb.csParams[2] = 1.0f / static_cast<float>(dstW ? dstW : 1u);
		cb.csParams[3] = 1.0f / static_cast<float>(dstH ? dstH : 1u);
		cb.csDims[0]   = static_cast<float>(dstW);
		cb.csDims[1]   = static_cast<float>(dstH);
		UploadCsCb(cb);
		m_ctx->CSSetConstantBuffers(1, 1, &m_csCb);
	};

	// Pass 1 (LDS): Hardware depth -> Mips 0, 1, 2, 3 in 1 dispatch (zero SRV/UAV overlap).
	uploadDims(rtW, rtH, m_hiZW, m_hiZH);
	ID3D11UnorderedAccessView *uavsP1[4] = {
		m_hiZMipUav[0], m_hiZMipUav[1], m_hiZMipUav[2], m_hiZMipUav[3]
	};
	m_ctx->CSSetShader(m_shaders.csHiZInit4, nullptr, 0);
	m_ctx->CSSetShaderResources(0, 1, &depthSrv);
	m_ctx->CSSetUnorderedAccessViews(0, 4, uavsP1, nullptr);
	m_ctx->Dispatch((m_hiZW + 7u) / 8u, (m_hiZH + 7u) / 8u, 1u);
	m_ctx->CSSetShaderResources(0, 1, &nullSrv);
	m_ctx->CSSetUnorderedAccessViews(0, 4, nullUavs, nullptr);

	// Pass 2 (LDS): Copy Mip 3 -> scratch SRV so m_hiZTex is never bound as SRV+UAV simultaneously (Intel UHD hazard).
	const uint32_t w3 = (std::max)(1u, m_hiZW >> 3u);
	const uint32_t h3 = (std::max)(1u, m_hiZH >> 3u);
	ID3D11ShaderResourceView *p2Srv = m_hiZMipSrv[3];
	if (m_hiZMip3Copy && m_hiZMip3CopySrv) {
		m_ctx->CopySubresourceRegion(m_hiZMip3Copy, 0, 0, 0, 0, m_hiZTex, 3, nullptr);
		p2Srv = m_hiZMip3CopySrv;
	}
	uploadDims(w3, h3, (std::max)(1u, w3 >> 1u), (std::max)(1u, h3 >> 1u));
	ID3D11UnorderedAccessView *uavsP2[3] = {
		m_hiZMipUav[4], m_hiZMipUav[5], m_hiZMipUav[6]
	};
	m_ctx->CSSetShader(m_shaders.csHiZDown3, nullptr, 0);
	m_ctx->CSSetShaderResources(0, 1, &p2Srv);
	m_ctx->CSSetUnorderedAccessViews(0, 3, uavsP2, nullptr);
	m_ctx->Dispatch((w3 + 7u) / 8u, (h3 + 7u) / 8u, 1u);
	m_ctx->CSSetShaderResources(0, 1, &nullSrv);
	m_ctx->CSSetUnorderedAccessViews(0, 3, nullUavs, nullptr);

	m_hiZValid    = true;
	m_hiZFrameSeq = m_curFrameSeq;
	m_hiZView     = env.view;
	m_hiZProj     = env.proj;
	m_hiZRtW      = rtW;
	m_hiZRtH      = rtH;
	m_hiZDepthSrv = depthSrv;
	if (!m_curIsReplay && !m_useDefaultSrvRing)
		EnqueueCpuHiZReadback(env);
}

bool RetainedGpuRenderer::EnsureCpuHiZStage(uint32_t mipW, uint32_t mipH)
{
	if (!m_dev || mipW == 0 || mipH == 0 || mipW > 64u || mipH > 64u)
		return false;
	if (m_cpuHiZRing[0].stage && m_cpuHiZStageW == mipW && m_cpuHiZStageH == mipH)
		return true;
	ShutdownCpuHiZ();
	D3D11_TEXTURE2D_DESC sd{};
	sd.Width          = mipW;
	sd.Height         = mipH;
	sd.MipLevels      = 1;
	sd.ArraySize      = 1;
	sd.Format         = DXGI_FORMAT_R32_FLOAT;
	sd.SampleDesc     = { 1, 0 };
	sd.Usage          = D3D11_USAGE_STAGING;
	sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
	for (uint32_t i = 0; i < kCpuHiZRing; ++i) {
		if (FAILED(m_dev->CreateTexture2D(&sd, nullptr, &m_cpuHiZRing[i].stage)) || !m_cpuHiZRing[i].stage) {
			ShutdownCpuHiZ();
			return false;
		}
		m_cpuHiZRing[i].pending = false;
	}
	m_cpuHiZStageW = mipW;
	m_cpuHiZStageH = mipH;
	m_cpuHiZWrite  = 0;
	return true;
}

void RetainedGpuRenderer::ShutdownCpuHiZ()
{
	for (uint32_t i = 0; i < kCpuHiZRing; ++i) {
		if (m_cpuHiZRing[i].stage) {
			m_cpuHiZRing[i].stage->Release();
			m_cpuHiZRing[i].stage = nullptr;
		}
		m_cpuHiZRing[i].pending = false;
	}
	m_cpuHiZStageW = 0;
	m_cpuHiZStageH = 0;
	m_cpuHiZWrite  = 0;
	m_cpuHiZ       = CpuHiZSnapshot{};
	m_hiZCullEmaPct = 50.0f; m_hiZCullSamples = 0u; m_hiZSkipRem = 0u; m_hiZLastProbeDr = 0u; m_hiZProbePending = false;
}

void RetainedGpuRenderer::EnqueueCpuHiZReadback(const RetainedFrameEnv &env)
{
	if (!m_ctx || !m_hiZTex || m_hiZW < 32u || m_hiZH < 32u)
		return;
	uint32_t pickMip = kHiZMips - 1u;
	for (uint32_t m = 0; m < kHiZMips; ++m) {
		const uint32_t mw = (std::max)(1u, m_hiZW >> m);
		const uint32_t mh = (std::max)(1u, m_hiZH >> m);
		if (mw <= 32u && mh <= 32u) {
			pickMip = m;
			break;
		}
	}
	const uint32_t mipW = (std::max)(1u, m_hiZW >> pickMip);
	const uint32_t mipH = (std::max)(1u, m_hiZH >> pickMip);
	if (mipW < 8u || mipH < 8u || !EnsureCpuHiZStage(mipW, mipH))
		return;
	auto &slot = m_cpuHiZRing[m_cpuHiZWrite];
	if (slot.pending || !slot.stage)
		return;
	m_ctx->CopySubresourceRegion(slot.stage, 0, 0, 0, 0, m_hiZTex, pickMip, nullptr);
	slot.frameSeq = m_curFrameSeq;
	slot.rtW      = env.rtWidth;
	slot.rtH      = env.rtHeight;
	slot.view     = env.view;
	slot.proj     = env.proj;
	memcpy(slot.camPos, env.camPos, sizeof(slot.camPos));
	slot.pending  = true;
	m_cpuHiZWrite = (m_cpuHiZWrite + 1u) % kCpuHiZRing;
}

void RetainedGpuRenderer::PollCpuHiZ()
{
	if (!m_ctx || m_cpuHiZStageW == 0 || m_cpuHiZStageH == 0)
		return;
	for (uint32_t off = 0; off < kCpuHiZRing; ++off) {
		auto &slot = m_cpuHiZRing[(m_cpuHiZWrite + off) % kCpuHiZRing];
		if (!slot.pending || !slot.stage)
			continue;
		D3D11_MAPPED_SUBRESOURCE ms{};
		const HRESULT hr = m_ctx->Map(slot.stage, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &ms);
		if (hr == DXGI_ERROR_WAS_STILL_DRAWING)
			continue;
		slot.pending = false;
		if (FAILED(hr) || !ms.pData)
			continue;
		const bool newer = !m_cpuHiZ.valid || (slot.frameSeq >= m_cpuHiZ.frameSeq);
		if (newer) {
			const uint32_t w = m_cpuHiZStageW;
			const uint32_t h = m_cpuHiZStageH;
			for (uint32_t y = 0; y < h; ++y) {
				memcpy(&m_cpuHiZ.mip0[y * w],
				       static_cast<const uint8_t *>(ms.pData) + static_cast<size_t>(y) * ms.RowPitch,
				       static_cast<size_t>(w) * sizeof(float));
			}
			auto downsampleMin = [](const float *src, uint32_t sw, uint32_t sh,
			                        float *dst, uint32_t dw, uint32_t dh) {
				for (uint32_t y = 0; y < dh; ++y) {
					const uint32_t sy0   = y * 2u;
					const uint32_t syEnd = (y + 1u == dh) ? sh : (std::min)(sh, sy0 + 2u);
					for (uint32_t x = 0; x < dw; ++x) {
						const uint32_t sx0   = x * 2u;
						const uint32_t sxEnd = (x + 1u == dw) ? sw : (std::min)(sw, sx0 + 2u);
						float m = src[sy0 * sw + sx0];
						for (uint32_t sy = sy0; sy < syEnd; ++sy) {
							const float *row = src + sy * sw;
							for (uint32_t sx = sx0; sx < sxEnd; ++sx)
								m = (std::min)(m, row[sx]);
						}
						dst[y * dw + x] = m;
					}
				}
			};
			const uint32_t w1 = (std::max)(1u, w >> 1u);
			const uint32_t h1 = (std::max)(1u, h >> 1u);
			downsampleMin(m_cpuHiZ.mip0, w, h, m_cpuHiZ.mip1, w1, h1);
			const uint32_t w2 = (std::max)(1u, w1 >> 1u);
			const uint32_t h2 = (std::max)(1u, h1 >> 1u);
			downsampleMin(m_cpuHiZ.mip1, w1, h1, m_cpuHiZ.mip2, w2, h2);
			m_cpuHiZ.w        = w;
			m_cpuHiZ.h        = h;
			m_cpuHiZ.w1       = w1;
			m_cpuHiZ.h1       = h1;
			m_cpuHiZ.w2       = w2;
			m_cpuHiZ.h2       = h2;
			m_cpuHiZ.frameSeq = slot.frameSeq;
			m_cpuHiZ.rtW      = slot.rtW;
			m_cpuHiZ.rtH      = slot.rtH;
			m_cpuHiZ.view     = slot.view;
			m_cpuHiZ.proj     = slot.proj;
			memcpy(m_cpuHiZ.camPos, slot.camPos, sizeof(m_cpuHiZ.camPos));
			auto norm3 = [](float x, float y, float z, float out[3]) {
				const float l = sqrtf(x * x + y * y + z * z);
				const float inv = (l > 1e-6f) ? (1.0f / l) : 1.0f;
				out[0] = x * inv; out[1] = y * inv; out[2] = z * inv;
			};
			norm3(slot.view._11, slot.view._21, slot.view._31, m_cpuHiZ.camRight);
			norm3(slot.view._13, slot.view._23, slot.view._33, m_cpuHiZ.camFwd);
			m_cpuHiZ.valid = true;
			if (mc::IsDebugSessionActive()) {
				const uint32_t tot = w * h;
				float mn = 2.0f, mx = -1.0f;
				double sum = 0.0;
				uint32_t nz = 0, ge99 = 0, nans = 0;
				for (uint32_t k = 0; k < tot; ++k) {
					const float v = m_cpuHiZ.mip0[k];
					if (!(v == v)) { ++nans; continue; }
					if (v < mn) mn = v;
					if (v > mx) mx = v;
					sum += v;
					if (v > 1e-6f) ++nz;
					if (v >= 0.99f) ++ge99;
				}
				const float inv = (tot > 0u) ? (1.0f / static_cast<float>(tot)) : 0.0f;
				mc::DebugSessionRecordCpuHiZDepth(mn, static_cast<float>(sum) * inv, mx,
				                                  static_cast<float>(nz) * inv * 100.0f,
				                                  static_cast<float>(ge99) * inv * 100.0f, nans);
			}
		}
		m_ctx->Unmap(slot.stage, 0);
	}
}

void RetainedGpuRenderer::PollHiZCullStats()
{
	if (!m_cullPending || !m_cullStage[0] || !m_cullStage[1] || m_cullSubmitted == 0)
		return;
	D3D11_MAPPED_SUBRESOURCE mr0{}, mr1{};
	if (m_ctx->Map(m_cullStage[0], 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mr0) != S_OK)
		return;
	uint32_t drawn = 0;
	if (m_cullUsedSbStats) {
		drawn += *static_cast<const uint32_t *>(mr0.pData);
		m_ctx->Unmap(m_cullStage[0], 0);
		if (m_cullGroups[1] > 0) {
			if (m_ctx->Map(m_cullStage[1], 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mr1) != S_OK)
				return;
			drawn += *static_cast<const uint32_t *>(mr1.pData);
			m_ctx->Unmap(m_cullStage[1], 0);
		}
	} else {
		const auto *a0 = static_cast<const IndirectArgs *>(mr0.pData);
		for (uint32_t i = 0; i < m_cullGroups[0]; ++i) drawn += a0[i].instanceCount;
		m_ctx->Unmap(m_cullStage[0], 0);

		if (m_cullGroups[1] > 0) {
			if (m_ctx->Map(m_cullStage[1], 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mr1) != S_OK)
				return;
			const auto *a1 = static_cast<const IndirectArgs *>(mr1.pData);
			for (uint32_t i = 0; i < m_cullGroups[1]; ++i) drawn += a1[i].instanceCount;
			m_ctx->Unmap(m_cullStage[1], 0);
		}
	}

	const uint32_t clamped = (std::min)(drawn, m_cullSubmitted);
	const float cullPct = 100.0f * (1.0f - static_cast<float>(clamped) / static_cast<float>(m_cullSubmitted));
	if (m_cullGroups[1] > 0u) {
		m_hiZCullEmaPct = (m_hiZCullSamples == 0u) ? cullPct : (m_hiZCullEmaPct * 0.5f + cullPct * 0.5f);
		++m_hiZCullSamples;
	}
	TelemetrySetHiZCullPct(cullPct);
	mc::DebugSessionRecordHiZCullSample(m_cullSubmitted, clamped, cullPct, m_cullGroups[1] > 0u);
	m_cullPending = false;
}

bool RetainedGpuRenderer::ShouldRunTwoPhaseHiZ(uint32_t drawCount, bool &inOutSnapNow)
{
	if (m_isLowEndIgpu || drawCount < 96u) return false;
	if (m_hiZSkipRem > 0u) {
		if (drawCount > m_hiZLastProbeDr + (m_hiZLastProbeDr / 2u) + 64u) {
			m_hiZSkipRem = 0u;
			m_hiZProbePending = true;
		} else {
			if (--m_hiZSkipRem == 0u) m_hiZProbePending = true;
			return false;
		}
	}
	if (!m_hiZProbePending && m_hiZCullSamples > 0u &&
	    (m_hiZCullEmaPct < 15.0f || (m_hiZCullEmaPct < 25.0f && drawCount < 220u))) {
		m_hiZSkipRem     = 60u;
		m_hiZLastProbeDr = drawCount;
		return false;
	}
	if (m_hiZProbePending) {
		if (!m_useDefaultSrvRing && !m_cullPending && m_cullStage[0] && m_cullStage[1])
			inOutSnapNow = true;
		m_hiZProbePending = false;
	}
	m_hiZLastProbeDr = drawCount;
	return true;
}

} // namespace mc::gfx
