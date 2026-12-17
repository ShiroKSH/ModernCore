// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_cmd_stream.h"
#include "../core/debug_diag.h"
#include "../core/log.h"

#include <algorithm>
#include <math.h>
#include <string.h>

namespace mc::gfx {

namespace {

bool IsPerspective3DProjHud(const D3DMATRIX &p)
{
	return fabsf(p._34) > 0.5f && fabsf(p._44) < 0.5f;
}

bool IsOrthoProjHud(const D3DMATRIX &p)
{
	return fabsf(p._34) < 0.5f && fabsf(p._44) > 0.5f;
}

void ColorToFloat4Hud(D3DCOLOR c, float out[4])
{
	out[0] = ((c >> 16) & 0xFFu) / 255.0f;
	out[1] = ((c >>  8) & 0xFFu) / 255.0f;
	out[2] = ((c >>  0) & 0xFFu) / 255.0f;
	out[3] = ((c >> 24) & 0xFFu) / 255.0f;
}

bool UpdateCBHud(ID3D11DeviceContext *ctx, ID3D11Buffer *cb, const void *src, size_t bytes)
{
	if (!cb) return false;
	D3D11_MAPPED_SUBRESOURCE ms{};
	if (SUCCEEDED(ctx->Map(cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
		const bool ok = (ms.pData != nullptr); if (ok) memcpy(ms.pData, src, bytes);
		ctx->Unmap(cb, 0); return ok;
	}
	return false;
}

struct alignas(16) BlitRectCBHud {
	float colorOrUv[4];
	float params[4];
};

uint32_t PackTssOp(const uint32_t tss[32], uint32_t opIdx, uint32_t a1Idx, uint32_t a2Idx, uint32_t a0Idx)
{
	return (tss[opIdx] & 0xFFu) |
	       ((tss[a1Idx] & 0xFFu) << 8u) |
	       ((tss[a2Idx] & 0xFFu) << 16u) |
	       ((tss[a0Idx] & 0xFFu) << 24u);
}

uint64_t PackSamplerKey(const uint32_t smp[16])
{
	const uint32_t addrU = smp[D3DSAMP_ADDRESSU] & 7u;
	const uint32_t addrV = smp[D3DSAMP_ADDRESSV] & 7u;
	const uint32_t addrW = smp[D3DSAMP_ADDRESSW] & 7u;
	const uint32_t base =
		(addrU << 0u) | (addrV << 3u) | (addrW << 6u) |
		((smp[D3DSAMP_MAGFILTER] & 7u) << 9u) |
		((smp[D3DSAMP_MINFILTER] & 7u) << 12u) |
		((smp[D3DSAMP_MIPFILTER] & 7u) << 15u) |
		((smp[D3DSAMP_MAXANISOTROPY] & 0x1Fu) << 18u) |
		((smp[D3DSAMP_MAXMIPLEVEL] & 0xFu) << 23u);
	const bool usesBorder = (addrU == D3DTADDRESS_BORDER || addrV == D3DTADDRESS_BORDER || addrW == D3DTADDRESS_BORDER);
	const uint32_t border = usesBorder ? smp[D3DSAMP_BORDERCOLOR] : 0u;
	const uint32_t lod    = smp[D3DSAMP_MIPMAPLODBIAS];
	const uint64_t extra  = (static_cast<uint64_t>(lod) * 0x9E3779B185EBCA87ull) ^
	                        (static_cast<uint64_t>(border) * 0xC2B2AE3D27D4EB4Full);
	return static_cast<uint64_t>(base) | ((extra ^ (extra >> 27u)) << 27u);
}

} // namespace

bool D3D11Executor::IsCfLinearBlend(bool alphaBlend, uint32_t srcB, uint32_t dstB, uint32_t op)
{
	if (!alphaBlend) return true;
	if (op != D3DBLENDOP_ADD) return false;
	if (srcB == D3DBLEND_SRCALPHA && (dstB == D3DBLEND_INVSRCALPHA || dstB == D3DBLEND_ONE)) return true;
	if (srcB == D3DBLEND_ONE && (dstB == D3DBLEND_ONE || dstB == D3DBLEND_INVSRCALPHA || dstB == D3DBLEND_ZERO)) return true;
	if (srcB == D3DBLEND_BOTHSRCALPHA) return true;
	if (srcB == D3DBLEND_ZERO && dstB == D3DBLEND_ONE) return true;
	return false;
}

bool D3D11Executor::IsRhwPosAtZero(const D11VertexDecl9 *vdecl, DWORD fvf)
{
	if (vdecl && !vdecl->Elements().empty()) {
		if (!vdecl->HasPositionT()) return false;
		for (const auto &e : vdecl->Elements()) {
			if (e.Stream == 0xFF) break;
			if (e.Usage == D3DDECLUSAGE_POSITIONT)
				return (e.Stream == 0 && e.Offset == 0 && e.Type == D3DDECLTYPE_FLOAT4);
		}
		return false;
	}
	return (fvf & D3DFVF_POSITION_MASK) == D3DFVF_XYZRHW;
}

bool D3D11Executor::EnsureHudLayer(uint32_t idx, UINT w, UINT h)
{
	if (idx >= (m_isVirtualGpu ? 1u : 2u) || !m_dev || w == 0u || h == 0u)
		return false;
	auto &slot = m_hudLayers[idx];
	if (!slot.tileVb) {
		D3D11_BUFFER_DESC vbd{};
		vbd.ByteWidth      = 192u * sizeof(HudTileVert);
		vbd.Usage          = D3D11_USAGE_DYNAMIC;
		vbd.BindFlags      = D3D11_BIND_VERTEX_BUFFER;
		vbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
		m_dev->CreateBuffer(&vbd, nullptr, &slot.tileVb);
	}
	if (slot.tex && slot.rtv && slot.srv && slot.w == w && slot.h == h)
		return true;

	if (slot.srv) { slot.srv->Release(); slot.srv = nullptr; }
	if (slot.rtv) { slot.rtv->Release(); slot.rtv = nullptr; }
	if (slot.tex) { slot.tex->Release(); slot.tex = nullptr; }
	slot.w = 0u; slot.h = 0u; slot.valid = false; slot.seq = 0u;
	slot.tileMask = 0u; slot.tileVertCount = 0u; slot.tilePct = 100u;

	D3D11_TEXTURE2D_DESC td{};
	td.Width            = w;
	td.Height           = h;
	td.MipLevels        = 1u;
	td.ArraySize        = 1u;
	td.Format           = (!m_isVirtualGpu && !m_isAppleMetal) ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_B8G8R8A8_UNORM;
	td.SampleDesc.Count = 1u;
	td.Usage            = D3D11_USAGE_DEFAULT;
	td.BindFlags        = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;

	if (FAILED(m_dev->CreateTexture2D(&td, nullptr, &slot.tex)) && td.Format != DXGI_FORMAT_B8G8R8A8_UNORM) {
		td.Format = DXGI_FORMAT_B8G8R8A8_UNORM; m_dev->CreateTexture2D(&td, nullptr, &slot.tex);
	}
	if (!slot.tex || FAILED(m_dev->CreateRenderTargetView(slot.tex, nullptr, &slot.rtv)) || !slot.rtv ||
	    FAILED(m_dev->CreateShaderResourceView(slot.tex, nullptr, &slot.srv)) || !slot.srv) {
		if (slot.srv) { slot.srv->Release(); slot.srv = nullptr; }
		if (slot.rtv) { slot.rtv->Release(); slot.rtv = nullptr; }
		if (slot.tex) { slot.tex->Release(); slot.tex = nullptr; }
		return false;
	}
	slot.w = w;
	slot.h = h;
	return true;
}

void D3D11Executor::ReleaseHudLayers()
{
	for (uint32_t i = 0; i < 2u; ++i) {
		auto &slot = m_hudLayers[i];
		if (slot.srv)    { slot.srv->Release();    slot.srv    = nullptr; }
		if (slot.rtv)    { slot.rtv->Release();    slot.rtv    = nullptr; }
		if (slot.tex)    { slot.tex->Release();    slot.tex    = nullptr; }
		if (slot.tileVb) { slot.tileVb->Release(); slot.tileVb = nullptr; }
		slot.w = 0u; slot.h = 0u; slot.valid = false; slot.seq = 0u;
		slot.tileMask = 0u; slot.tileVertCount = 0u; slot.tilePct = 100u;
	}
	m_hudCaptureIdx = 0u;
	m_hudCapturing  = false;
}

bool D3D11Executor::BeginHudCapture(uint32_t idx, UINT w, UINT h)
{
	if (idx >= 2u || !m_ctx || !EnsureHudLayer(idx, w, h))
		return false;
	auto &slot = m_hudLayers[idx];
	slot.tileMask = 0u; slot.tileVertCount = 0u; slot.tilePct = 100u;
	if (m_boundTex[0] == slot.srv) {
		ID3D11ShaderResourceView *nullSrv = nullptr;
		m_ctx->PSSetShaderResources(0, 1, &nullSrv);
		m_boundTex[0] = nullptr;
	}
	static constexpr float kZero[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
	m_ctx->ClearRenderTargetView(slot.rtv, kZero);
	m_ctx->OMSetRenderTargets(1, &slot.rtv, nullptr);
	m_hudCaptureIdx = idx;
	m_hudCapturing  = true;
	m_dirtyFlags   |= 0x0088u;
	return true;
}

void D3D11Executor::EndHudCaptureAndComposite(uint32_t idx, ID3D11RenderTargetView *targetRtv, bool skipPostRestore)
{
	m_hudCapturing = false;
	if (idx >= 2u) return;
	auto &slot = m_hudLayers[idx];
	slot.valid = (slot.srv != nullptr && slot.w > 0u && slot.h > 0u);
	slot.seq   = m_curFrameSeq;
	slot.tileVertCount = 0u;
	uint32_t pop = 0u;
	for (uint32_t m = slot.tileMask; m != 0u; m &= (m - 1u)) ++pop;
	slot.tilePct = static_cast<uint8_t>((pop * 100u + 16u) / 32u);
	if (slot.valid && slot.tileMask != 0u && slot.tileMask != 0xFFFFFFFFu && slot.tileVb && m_ctx) {
		HudTileVert verts[192]{};
		uint32_t nVerts = 0u;
		uint8_t rows[4] = {
			static_cast<uint8_t>((slot.tileMask >>  0u) & 0xFFu),
			static_cast<uint8_t>((slot.tileMask >>  8u) & 0xFFu),
			static_cast<uint8_t>((slot.tileMask >> 16u) & 0xFFu),
			static_cast<uint8_t>((slot.tileMask >> 24u) & 0xFFu),
		};
		for (uint32_t r = 0u; r < 4u; ++r) {
			while (rows[r] != 0u && nVerts + 6u <= 192u) {
				uint32_t c0 = 0u;
				while (c0 < 8u && ((rows[r] & (1u << c0)) == 0u)) ++c0;
				uint32_t c1 = c0;
				while (c1 + 1u < 8u && ((rows[r] & (1u << (c1 + 1u))) != 0u)) ++c1;
				const uint8_t span = static_cast<uint8_t>(((1u << (c1 - c0 + 1u)) - 1u) << c0);
				uint32_t r1 = r;
				while (r1 + 1u < 4u && ((rows[r1 + 1u] & span) == span)) ++r1;
				for (uint32_t rr = r; rr <= r1; ++rr) rows[rr] &= static_cast<uint8_t>(~span);
				const float u0 = static_cast<float>(c0) * 0.125f, u1 = static_cast<float>(c1 + 1u) * 0.125f;
				const float v0 = static_cast<float>(r)  * 0.25f,  v1 = static_cast<float>(r1 + 1u) * 0.25f;
				const float x0 = u0 * 2.0f - 1.0f, x1 = u1 * 2.0f - 1.0f;
				const float y0 = 1.0f - v0 * 2.0f, y1 = 1.0f - v1 * 2.0f;
				verts[nVerts + 0u] = { x0, y0, u0, v0 }; verts[nVerts + 1u] = { x1, y0, u1, v0 };
				verts[nVerts + 2u] = { x1, y1, u1, v1 }; verts[nVerts + 3u] = { x0, y0, u0, v0 };
				verts[nVerts + 4u] = { x1, y1, u1, v1 }; verts[nVerts + 5u] = { x0, y1, u0, v1 };
				nVerts += 6u;
			}
		}
		if (nVerts > 0u) {
			D3D11_MAPPED_SUBRESOURCE ms{};
			if (SUCCEEDED(m_ctx->Map(slot.tileVb, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
				if (ms.pData) { if (m_inReplayExec) ++m_curRepMapCnt; memcpy(ms.pData, verts, nVerts * sizeof(HudTileVert)); slot.tileVertCount = nVerts; }
				m_ctx->Unmap(slot.tileVb, 0);
			}
		}
	}
	if (targetRtv && slot.valid && slot.tileMask != 0u) {
		CompositeHudLayer(idx, targetRtv, slot.w, slot.h, skipPostRestore);
	} else if (skipPostRestore) {
		m_needBindReset = true;
	} else if (m_ctx) {
		m_ctx->OMSetRenderTargets(targetRtv ? 1u : 0u, targetRtv ? &targetRtv : nullptr, m_curDsv);
		InvalidateBindCache();
	}
}

void D3D11Executor::CompositeHudLayer(uint32_t idx, ID3D11RenderTargetView *targetRtv, UINT w, UINT h, bool skipPostRestore)
{
	if (idx >= 2u) return;
	auto &slot = m_hudLayers[idx];
	if (slot.tileMask == 0u) return;
	if (!m_ctx || !targetRtv || !slot.srv || !m_hudCompBlend ||
	    !m_shaders.vsBlit || !m_shaders.psHudComp || w == 0u || h == 0u) {
		return;
	}
	bool changedRt = true;
	if (m_recordingReplayCl) {
		m_ctx->OMSetRenderTargets(1, &targetRtv, m_curDsv);
	} else {
		ID3D11RenderTargetView *curRtv = nullptr;
		ID3D11DepthStencilView *curDsv = nullptr;
		m_ctx->OMGetRenderTargets(1, &curRtv, &curDsv);
		changedRt = (curRtv != targetRtv);
		if (changedRt) m_ctx->OMSetRenderTargets(1, &targetRtv, m_curDsv);
		if (curRtv) curRtv->Release();
		if (curDsv) curDsv->Release();
	}
	D3D11_VIEWPORT vp{ 0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f };
	m_ctx->RSSetViewports(1, &vp);
	const bool useTiles = (slot.tileMask != 0xFFFFFFFFu && slot.tileVb && slot.tileVertCount > 0u &&
	                       m_shaders.vsHudTile && m_shaders.ilHudTile);
	if (useTiles) {
		const UINT str = static_cast<UINT>(sizeof(HudTileVert)), off = 0u;
		m_ctx->IASetInputLayout(m_shaders.ilHudTile);
		m_ctx->IASetVertexBuffers(0, 1, &slot.tileVb, &str, &off);
		m_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
		m_ctx->VSSetShader(m_shaders.vsHudTile, nullptr, 0);
	} else {
		m_ctx->IASetInputLayout(nullptr);
		m_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
		m_ctx->VSSetShader(m_shaders.vsBlit, nullptr, 0);
	}
	m_ctx->PSSetShader(m_shaders.psHudComp, nullptr, 0);
	m_ctx->PSSetShaderResources(0, 1, &slot.srv);
	m_ctx->PSSetSamplers(0, 1, &m_blitPointSmp);
	float bf[4] = {};
	m_ctx->OMSetBlendState(m_hudCompBlend, bf, 0xFFFFFFFFu);
	m_ctx->OMSetDepthStencilState(m_blitDs, 0);
	m_ctx->RSSetState(m_blitRast);
	m_ctx->Draw(useTiles ? slot.tileVertCount : 3u, 0);
	if (m_inReplayExec) ++m_curRepExtraDraws;

	ID3D11ShaderResourceView *nullSrv = nullptr;
	m_ctx->PSSetShaderResources(0, 1, &nullSrv);
	if (skipPostRestore) {
		m_needBindReset = true;
		return;
	}
	if (changedRt || m_curRtv != targetRtv)
		m_ctx->OMSetRenderTargets(m_curRtv ? 1u : 0u, m_curRtv ? &m_curRtv : nullptr, m_curDsv);
	D3D11_VIEWPORT rvp{
		static_cast<float>(m_vp.X), static_cast<float>(m_vp.Y),
		static_cast<float>(m_vp.Width), static_cast<float>(m_vp.Height),
		1.0f - m_vp.MaxZ, 1.0f - m_vp.MinZ
	};
	m_ctx->RSSetViewports(1, &rvp);
	InvalidateBindCache();
	m_boundVpValid  = false;
	m_needBindReset = false;
}

void D3D11Executor::PublishReplayExecDiag(uint32_t passDrawCnt, uint32_t hudSavedDraws,
                                          bool directToBb, uint8_t cfFolded, bool hudCached, bool clActive)
{
	const uint32_t retDc  = m_retainedReady ? m_retained.FrameDrawCalls() : 0u;
	const uint32_t retMap = m_retainedReady ? m_retained.FrameMapCalls() : 0u;
	const uint32_t flags  = (directToBb ? 1u : 0u) |
	                        ((static_cast<uint32_t>(cfFolded) & 3u) << 1u) |
	                        (hudCached ? 8u : 0u) | (clActive ? 16u : 0u);
	m_repDiagDrawCalls.store(passDrawCnt + retDc + m_curRepExtraDraws, std::memory_order_relaxed);
	m_repDiagMapCalls.store(m_curRepMapCnt + retMap, std::memory_order_relaxed);
	m_repDiagHudSaved.store(hudSavedDraws, std::memory_order_relaxed);
	m_repDiagFlags.store(flags, std::memory_order_relaxed);
}

void D3D11Executor::GetLastReplayExecDiag(ReplayDiagStats &out) const
{
	const uint32_t flags = m_repDiagFlags.load(std::memory_order_relaxed);
	out.repDrawCalls  = m_repDiagDrawCalls.load(std::memory_order_relaxed);
	out.repMapCalls   = m_repDiagMapCalls.load(std::memory_order_relaxed);
	out.hudSavedDraws = m_repDiagHudSaved.load(std::memory_order_relaxed);
	out.directToBb    = static_cast<uint8_t>(flags & 1u);
	out.cfFolded      = static_cast<uint8_t>((flags >> 1u) & 3u);
	out.hudCached     = static_cast<uint8_t>((flags >> 3u) & 1u);
	out.clActive      = static_cast<uint8_t>((flags >> 4u) & 1u);
}

void D3D11Executor::RestoreVpScissor()
{
	if (!m_ctx) return;
	if (!m_boundVpValid || memcmp(&m_boundVp, &m_vp, sizeof(m_vp)) != 0) {
		D3D11_VIEWPORT rvp{
			static_cast<float>(m_vp.X), static_cast<float>(m_vp.Y),
			static_cast<float>(m_vp.Width), static_cast<float>(m_vp.Height),
			1.0f - m_vp.MaxZ, 1.0f - m_vp.MinZ
		};
		m_ctx->RSSetViewports(1, &rvp);
		m_boundVp      = m_vp;
		m_boundVpValid = true;
	}
	if (!m_radarScissorActive && (!m_boundScissorValid || memcmp(&m_boundScissor, &m_scissor, sizeof(m_scissor)) != 0)) {
		D3D11_RECT dr{ m_scissor.left, m_scissor.top, m_scissor.right, m_scissor.bottom };
		m_ctx->RSSetScissorRects(1, &dr);
		m_boundScissor      = m_scissor;
		m_boundScissorValid = true;
	}
}

void D3D11Executor::PreUploadCfFoldCb(ID3D11DeviceContext *ctx, const ColourFilterFold &cf,
                                      uint32_t frameSeq, bool countMap)
{
	if (!ctx || !m_cbCfFold || !cf.valid || m_cfFoldCbSeq == frameSeq)
		return;
	const float maxK = (std::max)(cf.kRgb[0], (std::max)(cf.kRgb[1], cf.kRgb[2]));
	if (maxK <= 1e-6f)
		return;
	BlitRectCBHud cb{};
	if (maxK <= 1.0f) {
		cb.colorOrUv[0] = (std::max)(0.0f, cf.kRgb[0]);
		cb.colorOrUv[1] = (std::max)(0.0f, cf.kRgb[1]);
		cb.colorOrUv[2] = (std::max)(0.0f, cf.kRgb[2]);
		cb.colorOrUv[3] = 0.0f;
	} else {
		for (int c = 0; c < 3; ++c) {
			const float a = sqrtf(1.0f + (std::max)(0.0f, cf.kRgb[c])) - 1.0f;
			cb.colorOrUv[c] = (std::min)(1.0f, (std::max)(0.0f, a));
		}
		cb.colorOrUv[3] = 0.0f;
	}
	if (UpdateCBHud(ctx, m_cbCfFold, &cb, sizeof(cb))) {
		m_cfFoldCbSeq = frameSeq;
		if (countMap) ++m_curRepMapCnt;
	}
}

void D3D11Executor::PreUploadCfMulCb(ID3D11DeviceContext *ctx, const ColourFilterFold &cf,
                                     uint32_t frameSeq, bool countMap)
{
	if (!ctx || !m_cbCfMulActive || !cf.valid || !cf.inShaderOk || m_cfMulCbSeq == frameSeq)
		return;
	const float mul[4] = {
		1.0f + (std::max)(0.0f, cf.kRgb[0]),
		1.0f + (std::max)(0.0f, cf.kRgb[1]),
		1.0f + (std::max)(0.0f, cf.kRgb[2]),
		0.0f
	};
	if (UpdateCBHud(ctx, m_cbCfMulActive, mul, sizeof(mul))) {
		m_cfMulCbSeq = frameSeq;
		if (countMap) ++m_curRepMapCnt;
	}
}

void D3D11Executor::ApplyActiveCfMul(bool enable, const ColourFilterFold &cf)
{
	if (enable && m_cbCfMulActive) {
		m_activeCfMulOn  = true;
		m_activeCfMul[0] = 1.0f + (std::max)(0.0f, cf.kRgb[0]);
		m_activeCfMul[1] = 1.0f + (std::max)(0.0f, cf.kRgb[1]);
		m_activeCfMul[2] = 1.0f + (std::max)(0.0f, cf.kRgb[2]);
		if (m_ctx) m_ctx->PSSetConstantBuffers(2, 1, &m_cbCfMulActive);
		if (m_retainedReady) m_retained.SetReplayCfMul(m_activeCfMul[0], m_activeCfMul[1], m_activeCfMul[2]);
	} else {
		m_activeCfMulOn  = false;
		m_activeCfMul[0] = m_activeCfMul[1] = m_activeCfMul[2] = 1.0f;
		if (m_ctx && m_cbCfMulIdent) m_ctx->PSSetConstantBuffers(2, 1, &m_cbCfMulIdent);
		if (m_retainedReady) m_retained.SetReplayCfMul(1.0f, 1.0f, 1.0f);
	}
}

void D3D11Executor::ExecuteFoldedColourFilter(const ColourFilterFold &cf, ID3D11RenderTargetView *targetRtv,
                                              UINT w, UINT h)
{
	if (!m_ctx || !targetRtv || w == 0u || h == 0u || !m_cfFoldBlend || !m_cbCfFold ||
	    !m_shaders.vsBlit || !m_shaders.psSolid) {
		return;
	}
	const float maxK = (std::max)(cf.kRgb[0], (std::max)(cf.kRgb[1], cf.kRgb[2]));
	if (maxK <= 1e-6f)
		return;
	const int passes = (maxK <= 1.0f) ? 1 : 2;
	if (m_cfFoldCbSeq != m_curFrameSeq) {
		if (m_recordingReplayCl) { AbortReplayCl("cfFoldCb"); return; }
		PreUploadCfFoldCb(m_ctx, cf, m_curFrameSeq, m_inReplayExec);
	}

	bool changedRt = true;
	if (m_recordingReplayCl) {
		m_ctx->OMSetRenderTargets(1, &targetRtv, m_curDsv);
	} else {
		ID3D11RenderTargetView *curRtv = nullptr;
		ID3D11DepthStencilView *curDsv = nullptr;
		m_ctx->OMGetRenderTargets(1, &curRtv, &curDsv);
		changedRt = (curRtv != targetRtv);
		if (changedRt) m_ctx->OMSetRenderTargets(1, &targetRtv, m_curDsv);
		if (curRtv) curRtv->Release();
		if (curDsv) curDsv->Release();
	}
	D3D11_VIEWPORT vp{ 0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f };
	m_ctx->RSSetViewports(1, &vp);
	m_ctx->IASetInputLayout(nullptr);
	m_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	m_ctx->VSSetShader(m_shaders.vsBlit, nullptr, 0);
	m_ctx->PSSetShader(m_shaders.psSolid, nullptr, 0);
	m_ctx->PSSetConstantBuffers(0, 1, &m_cbCfFold);
	float bf[4] = {};
	m_ctx->OMSetBlendState(m_cfFoldBlend, bf, 0xFFFFFFFFu);
	m_ctx->OMSetDepthStencilState(m_blitDs, 0);
	m_ctx->RSSetState(m_blitRast);
	for (int i = 0; i < passes; ++i)
		m_ctx->Draw(3, 0);
	if (m_inReplayExec) m_curRepExtraDraws += static_cast<uint32_t>(passes);

	if (changedRt || m_curRtv != targetRtv)
		m_ctx->OMSetRenderTargets(m_curRtv ? 1u : 0u, m_curRtv ? &m_curRtv : nullptr, m_curDsv);
	D3D11_VIEWPORT rvp{
		static_cast<float>(m_vp.X), static_cast<float>(m_vp.Y),
		static_cast<float>(m_vp.Width), static_cast<float>(m_vp.Height),
		1.0f - m_vp.MaxZ, 1.0f - m_vp.MinZ
	};
	m_ctx->RSSetViewports(1, &rvp);
	InvalidateBindCache();
}

D3D11Executor::DynPrimStateKey D3D11Executor::BuildDynPrimStateKey(uint32_t stride) const
{
	DynPrimStateKey k{};
	for (int s = 0; s < 4; ++s) k.tex[s] = m_tex[s];
	k.fvf   = m_fvf;
	k.vdecl = m_vdecl;
	k.vs    = m_vs;
	k.ps    = m_ps;
	k.rsBlend =
		((m_rs[D3DRS_ALPHABLENDENABLE] != 0u) ? 1u : 0u) |
		((m_rs[D3DRS_SRCBLEND]  & 0x1Fu) << 1u) |
		((m_rs[D3DRS_DESTBLEND] & 0x1Fu) << 6u) |
		((m_rs[D3DRS_BLENDOP]   & 0x7u)  << 11u) |
		(((m_rs[D3DRS_SEPARATEALPHABLENDENABLE] != 0u) ? 1u : 0u) << 14u) |
		((m_rs[D3DRS_SRCBLENDALPHA]  & 0x1Fu) << 15u) |
		((m_rs[D3DRS_DESTBLENDALPHA] & 0x1Fu) << 20u) |
		((m_rs[D3DRS_BLENDOPALPHA]   & 0x7u)  << 25u) |
		((m_rs[D3DRS_COLORWRITEENABLE] & 0xFu) << 28u);
	k.rsBlendFactor = m_rs[D3DRS_BLENDFACTOR];
	k.rsAt =
		((m_rs[D3DRS_ALPHATESTENABLE] != 0u) ? 1u : 0u) |
		((m_rs[D3DRS_ALPHAFUNC] & 0xFu) << 1u) |
		((m_rs[D3DRS_ALPHAREF]  & 0xFFu) << 8u);
	const bool stEn = (m_rs[D3DRS_STENCILENABLE] != 0u);
	k.rsDepth =
		((m_rs[D3DRS_ZENABLE] != 0u) ? 1u : 0u) |
		(((m_rs[D3DRS_ZWRITEENABLE] != 0u) ? 1u : 0u) << 1u) |
		((m_rs[D3DRS_ZFUNC] & 0xFu) << 2u) |
		((stEn ? 1u : 0u) << 6u) |
		(stEn ? (((m_rs[D3DRS_STENCILREF]   & 0xFFu) << 8u) |
		         ((m_rs[D3DRS_STENCILFUNC]  & 0xFu)  << 16u) |
		         ((m_rs[D3DRS_STENCILPASS]  & 0xFu)  << 20u) |
		         ((m_rs[D3DRS_STENCILFAIL]  & 0xFu)  << 24u) |
		         ((m_rs[D3DRS_STENCILZFAIL] & 0xFu)  << 28u)) : 0u);
	k.rsStencil = stEn
		? ((m_rs[D3DRS_STENCILMASK] & 0xFFu) |
		   ((m_rs[D3DRS_STENCILWRITEMASK] & 0xFFu) << 8u) |
		   (((m_rs[D3DRS_TWOSIDEDSTENCILMODE] != 0u) ? 1u : 0u) << 16u))
		: 0u;
	const bool scEn = (m_rs[D3DRS_SCISSORTESTENABLE] != 0u) || m_radarScissorActive;
	const uint32_t effCull = (m_rs[D3DRS_CULLMODE] <= D3DCULL_NONE) ? D3DCULL_NONE : ((m_rs[D3DRS_CULLMODE] == D3DCULL_CW) ? D3DCULL_CW : D3DCULL_CCW);
	k.rsRast = effCull |
		(((m_rs[D3DRS_FILLMODE] == D3DFILL_WIREFRAME) ? 1u : 0u) << 2u) |
		((scEn ? 1u : 0u) << 3u) |
		(((m_rs[D3DRS_CLIPPING] != 0u) ? 1u : 0u) << 4u) |
		(((m_rs[D3DRS_FOGENABLE] != 0u) ? 1u : 0u) << 5u) |
		(((m_rs[D3DRS_LIGHTING] != 0u) ? 1u : 0u) << 6u) |
		(((m_rs[D3DRS_SPECULARENABLE] != 0u) ? 1u : 0u) << 7u) |
		(((m_rs[D3DRS_COLORVERTEX] != 0u) ? 1u : 0u) << 8u) |
		(((m_rs[D3DRS_DEPTHBIAS] != 0u) ? 1u : 0u) << 9u) |
		(((m_rs[D3DRS_SLOPESCALEDEPTHBIAS] != 0u) ? 1u : 0u) << 10u);
	k.rsTexFactor = m_rs[D3DRS_TEXTUREFACTOR]; k.tss0Const = m_tss[0][D3DTSS_CONSTANT]; k.tss1Const = m_tss[1][D3DTSS_CONSTANT];
	k.tss0C = PackTssOp(m_tss[0], D3DTSS_COLOROP, D3DTSS_COLORARG1, D3DTSS_COLORARG2, D3DTSS_COLORARG0);
	k.tss0A = PackTssOp(m_tss[0], D3DTSS_ALPHAOP, D3DTSS_ALPHAARG1, D3DTSS_ALPHAARG2, D3DTSS_ALPHAARG0);
	k.tss1C = PackTssOp(m_tss[1], D3DTSS_COLOROP, D3DTSS_COLORARG1, D3DTSS_COLORARG2, D3DTSS_COLORARG0);
	k.tss1A = PackTssOp(m_tss[1], D3DTSS_ALPHAOP, D3DTSS_ALPHAARG1, D3DTSS_ALPHAARG2, D3DTSS_ALPHAARG0);
	k.tssExtra =
		((m_tss[0][D3DTSS_TEXCOORDINDEX] & 7u) << 0u) |
		(((m_tss[0][D3DTSS_TEXCOORDINDEX] >> 16u) & 7u) << 3u) |
		((m_tss[0][D3DTSS_TEXTURETRANSFORMFLAGS] & 7u) << 6u) |
		((m_tss[1][D3DTSS_TEXCOORDINDEX] & 7u) << 9u) |
		((m_tss[1][D3DTSS_TEXTURETRANSFORMFLAGS] & 7u) << 12u) |
		(((m_tss[0][D3DTSS_TEXTURETRANSFORMFLAGS] & D3DTTFF_PROJECTED) ? 1u : 0u) << 15u) |
		((m_tss[2][D3DTSS_COLOROP] & 0x3Fu) << 16u) |
		((m_tss[3][D3DTSS_COLOROP] & 0x3Fu) << 22u) |
		(((m_tss[1][D3DTSS_TEXTURETRANSFORMFLAGS] & D3DTTFF_PROJECTED) ? 1u : 0u) << 28u) |
		(((m_tss[1][D3DTSS_TEXCOORDINDEX] >> 16u) & 7u) << 29u);
	k.smp0 = m_tex[0] ? PackSamplerKey(m_smp[0]) : 0ull;
	k.smp1 = ((m_tss[1][D3DTSS_COLOROP] & 0xFFu) > 1u && m_tex[1]) ? PackSamplerKey(m_smp[1]) : 0ull;
	k.radarMode    = m_radarMode;
	k.stride       = stride;
	k.hudCapturing = m_hudCapturing ? 1u : 0u;

	const bool isRhw = (m_vdecl && !m_vdecl->Elements().empty())
		? m_vdecl->HasPositionT()
		: ((m_fvf & D3DFVF_POSITION_MASK) == D3DFVF_XYZRHW);
	const bool noTexXform = ((m_tss[0][D3DTSS_TEXTURETRANSFORMFLAGS] & (7u | D3DTTFF_PROJECTED)) == 0u) &&
	                        ((m_tss[1][D3DTSS_TEXTURETRANSFORMFLAGS] & (7u | D3DTTFF_PROJECTED)) == 0u);
	const bool hasStage2    = ((m_tss[2][D3DTSS_COLOROP] & 0xFFu) > 1u);
	const bool hasDepthBias = (m_rs[D3DRS_DEPTHBIAS] != 0u) || (m_rs[D3DRS_SLOPESCALEDEPTHBIAS] != 0u);
	k.nonRhwEpoch = (isRhw && !m_vs && !m_ps && noTexXform && !hasStage2 && !hasDepthBias) ? 0u : m_nonRhwStateEpoch;
	return k;
}

bool D3D11Executor::RsBumpsNonRhwEpoch(uint32_t rs)
{
	switch (rs) {
	case D3DRS_AMBIENT: case D3DRS_FOGCOLOR: case D3DRS_FOGSTART: case D3DRS_FOGEND: case D3DRS_FOGDENSITY:
	case D3DRS_FOGVERTEXMODE: case D3DRS_FOGTABLEMODE: case D3DRS_NORMALIZENORMALS:
	case D3DRS_DIFFUSEMATERIALSOURCE: case D3DRS_SPECULARMATERIALSOURCE: case D3DRS_AMBIENTMATERIALSOURCE:
	case D3DRS_EMISSIVEMATERIALSOURCE: case D3DRS_DEPTHBIAS: case D3DRS_SLOPESCALEDEPTHBIAS: return true;
	default: return false;
	}
}

void D3D11Executor::FlushSimDynPrimBatch(uint32_t &passDrawCnt)
{
	if (!m_simBatchActive) return;
	m_simBatchActive     = false;
	m_canCoalesceDynPrim = false;
	if (m_simBatchVerts > 0u && !m_simBatchCpu.empty()) {
		if (m_gpuProfActive) {
			const bool onOff  = (m_execMainRtv && m_curRtv != m_execMainRtv);
			const bool isCust = (m_vs && m_vs->Compiled().vs) || (m_ps && m_ps->Compiled().ps);
			SwitchGpuProfBucket(onOff ? GpuProfBucket::Off : (isCust ? GpuProfBucket::Cust : GpuProfBucket::Ffp));
		}
		uint32_t baseV = 0u;
		UploadUpVerts(m_simBatchCpu.data(), static_cast<uint32_t>(m_simBatchCpu.size()), m_simBatchStride, baseV);
		uint32_t simTagBase = UINT32_MAX;
		if (m_lastCoalesceIdx < m_dynPrimCache.size()) {
			m_dynPrimCache[m_lastCoalesceIdx].baseVert  = baseV;
			m_dynPrimCache[m_lastCoalesceIdx].vertCount = m_simBatchVerts;
			if (m_hudCapturing) m_hudLayers[m_hudCaptureIdx].tileMask |= m_dynPrimCache[m_lastCoalesceIdx].tileMask;
			if (m_world2d.HasActiveAnchors() && m_simBatchW2dOk) {
				m_world2d.TagNonIndexedDraw(m_ctx, m_simBatchCpu.data(), static_cast<uint32_t>(m_simBatchCpu.size()), m_simBatchStride,
				                            static_cast<uint32_t>(D3DPT_TRIANGLELIST), m_simBatchVerts / 3u, 0u,
				                            m_simBatchW2dRhw, m_simBatchW2dWvp, m_vp.X, m_vp.Y, m_vp.Width, m_vp.Height,
				                            m_simBatchW2dSc, m_simBatchW2dScRect, simTagBase);
				m_dynPrimCache[m_lastCoalesceIdx].tagBaseIdx = simTagBase;
			}
		}
		if (!m_prepSkipDraw || m_curRtv != m_execMainRtv) {
			const bool w2d = (m_replayLiveView != nullptr && simTagBase != UINT32_MAX);
			const UINT str = m_simBatchStride, off = w2d ? (baseV * m_simBatchStride) : 0u;
			BindIaDrawState(&m_upVb, &str, &off, 1u, nullptr, DXGI_FORMAT_UNKNOWN, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
			if (w2d) BindW2dTagVb(simTagBase);
			m_ctx->Draw(m_simBatchVerts, w2d ? 0u : baseV);
			if (w2d) UnbindW2dTagVb();
		}
		++passDrawCnt;
	}
	m_simBatchCpu.clear();
	m_simBatchVerts = 0u;
}

bool D3D11Executor::TryPromoteSimDrawPrim(const FrameCmdBuffer &buf, uint32_t cmdOff, const CmdDrawPrim &c,
                                          ID3D11RenderTargetView *mainRtv, bool replayExecutes, bool dumping, uint32_t &passDrawCnt)
{
	DynBufReplayInfo *info = nullptr;
	for (auto &e : m_dynBufStats) {
		if (e.buf == m_streams[0]) { info = &e; break; }
	}
	const bool okPt = (c.primType == D3DPT_TRIANGLELIST) ||
	                  (c.primType == D3DPT_TRIANGLEFAN && c.primCount <= 64u);
	const bool onlyStream0 = !m_vdecl || m_vdecl->UsesOnlyStream0();
	if (info && info->isDynamic &&
	    okPt && onlyStream0 && m_streamOff[0] == 0u &&
	    m_streamStr[0] > 0u && m_upCacheValid && m_curRtv == mainRtv) {
		const uint32_t outVerts = c.primCount * 3u;
		const uint32_t srcVerts = (c.primType == D3DPT_TRIANGLEFAN) ? (c.primCount + 2u) : outVerts;
		const uint32_t stride   = m_streamStr[0];
		const uint32_t byteOff  = c.startVertex * stride;
		const uint32_t srcBytes = srcVerts * stride;
		const uint32_t outBytes = outVerts * stride;
		const uint8_t *primSrc  = nullptr;
		if (outBytes > 0u && IsBufShadowRangeValid(*info, byteOff, static_cast<uint64_t>(byteOff) + srcBytes)) {
			primSrc = info->shadowCpu.data() + byteOff;
		} else if (const uint8_t *vsrc = buf.ArenaPtr(info->lastArenaOff);
		           vsrc && outBytes > 0u && byteOff >= info->lastDstOff && (byteOff - info->lastDstOff) + srcBytes <= info->lastSize) {
			primSrc = vsrc + (byteOff - info->lastDstOff);
		}
		if (primSrc) {
			auto appendPrimVerts = [&](const uint8_t *base) {
				const size_t prevSz = m_simBatchCpu.size();
				m_simBatchCpu.resize(prevSz + outBytes);
				uint8_t *dst = m_simBatchCpu.data() + prevSz;
				if (c.primType == D3DPT_TRIANGLELIST) {
					memcpy(dst, base, outBytes);
				} else {
					for (uint32_t t = 0; t < c.primCount; ++t) {
						memcpy(dst + (t * 3u + 0u) * stride, base, stride);
						memcpy(dst + (t * 3u + 1u) * stride, base + (t + 1u) * stride, stride);
						memcpy(dst + (t * 3u + 2u) * stride, base + (t + 2u) * stride, stride);
					}
				}
			};
			info->everPromoted = true;
			const uint32_t drawMask = m_hasHudSpans
				? ComputeRhwTileMask(primSrc, srcVerts, stride, c.primType, IsRhwPosAtZero(m_vdecl, m_fvf), m_curRtW, m_curRtH)
				: 0xFFFFFFFFu;
			DynPrimStateKey curKey = BuildDynPrimStateKey(stride);
			bool forceOpaqueAlpha = false;
			if (m_simBatchActive && m_simBatchStride == stride && !m_simBatchKey.tex[0] && !curKey.tex[0] && !m_simBatchKey.vs && !m_simBatchKey.ps &&
			    (m_simBatchKey.rsBlend & 0x7FFFu) == (1u | (5u << 1u) | (6u << 6u) | (1u << 11u)) && (curKey.rsBlend & 1u) == 0u &&
			    (m_simBatchKey.rsBlend >> 28u) == (curKey.rsBlend >> 28u) &&
			    (curKey.fvf & (D3DFVF_POSITION_MASK | D3DFVF_DIFFUSE)) == (D3DFVF_XYZRHW | D3DFVF_DIFFUSE) && stride >= 20u &&
			    (curKey.tss0C & 0x00FF00FFu) == 3u && (curKey.tss0A & 0x00FF00FFu) == 3u && (curKey.tss1C & 0xFFu) <= 1u && (curKey.rsAt & 1u) == 0u &&
			    ((m_simBatchKey.rsAt & 1u) == 0u || (((m_simBatchKey.rsAt >> 1u) & 0xFu) == 5u && ((m_simBatchKey.rsAt >> 8u) & 0xFFu) < 255u))) {
				DynPrimStateKey mk = curKey; mk.rsBlend = m_simBatchKey.rsBlend; mk.rsAt = m_simBatchKey.rsAt;
				if (mk == m_simBatchKey) { curKey = m_simBatchKey; forceOpaqueAlpha = true; }
			}
			// Keep separate multi-glyph textured RHW draws (e.g. Arizona nametags) distinct for World2D tagging while still coalescing untextured bar quads.
			const bool splitW2dText = m_simBatchW2dOk && m_world2d.HasActiveAnchors() && curKey.tex[0] != nullptr && (c.primCount >= 6u || m_simBatchVerts >= 18u);
			if (m_simBatchActive && !splitW2dText && curKey == m_simBatchKey && m_simBatchStride == stride && m_simBatchCpu.size() + outBytes <= 2u * 1024u * 1024u) {
				const size_t baseOff = m_simBatchCpu.size();
				appendPrimVerts(primSrc);
				if (forceOpaqueAlpha) {
					uint8_t *vDst = m_simBatchCpu.data() + baseOff;
					for (uint32_t vi = 0; vi < outVerts; ++vi) vDst[vi * stride + 19u] = 0xFFu;
				}
				m_simBatchVerts += outVerts;
				if (m_lastCoalesceIdx < m_dynPrimCache.size())
					m_dynPrimCache[m_lastCoalesceIdx].tileMask |= drawMask;
				m_dynPrimCache.push_back({ cmdOff, 0u, 0u, stride, 0u });
				return true;
			}
			FlushSimDynPrimBatch(passDrawCnt);
			BindPipelineForDraw(false, cmdOff);
			if (dumping) DumpDrawState("DrawPrimBat", c.primType, c.primCount, static_cast<int32_t>(c.startVertex), 0u, false);
			m_simBatchCpu.clear();
			appendPrimVerts(primSrc);
			m_simBatchActive = true; m_simBatchStride = stride; m_simBatchVerts = outVerts; m_simBatchKey = curKey;
			m_simBatchW2dRhw = IsRhwPosAtZero(m_vdecl, m_fvf); m_simBatchW2dSc = (m_rs[D3DRS_SCISSORTESTENABLE] != 0u); m_simBatchW2dScRect = m_scissor;
			const bool scFull = !m_simBatchW2dSc || (m_scissor.left <= 2 && m_scissor.top <= 2 && m_scissor.right >= static_cast<LONG>(m_curRtW) - 2 && m_scissor.bottom >= static_cast<LONG>(m_curRtH) - 2);
			m_simBatchW2dOk = !m_w2dSuppress && m_simBatchW2dRhw && !(m_vs && m_vs->Compiled().vs) && (!m_execMainRtv || m_curRtv == m_execMainRtv) && (m_radarMode == 0u) && (m_rs[D3DRS_ZENABLE] == 0u) && scFull;
			m_lastCoalesceIdx = m_dynPrimCache.size();
			m_dynPrimCache.push_back({ cmdOff, 0u, outVerts, stride, drawMask });
			m_canCoalesceDynPrim = true;
			return true;
		}
	}
	FlushSimDynPrimBatch(passDrawCnt);
	m_canCoalesceDynPrim = false;
	if (TryPromoteSimDrawPrimGeneral(buf, cmdOff, c, replayExecutes, dumping, passDrawCnt))
		return true;
	if (info) {
		if (replayExecutes) info->hasUnpromotedReplayDraw = true;
		if (info->simUploadSkipped) FlushSkippedSimVbUpload(*info, buf);
	}
	return false;
}

void D3D11Executor::UploadIndexedFanIndices(const uint8_t *iSrc, uint32_t tris, DXGI_FORMAT fmt, uint32_t &outStartI, uint32_t rebaseSub)
{
	auto uploadFan = [&](auto tag, DXGI_FORMAT f) {
		(void)tag;
		using IdxT = decltype(tag);
		const auto *s = reinterpret_cast<const IdxT *>(iSrc);
		IdxT stackTri[512 * 3];
		std::vector<IdxT> heapTri;
		IdxT *dst = stackTri;
		if (tris > 512u) { heapTri.resize(tris * 3u); dst = heapTri.data(); }
		for (uint32_t t = 0; t < tris; ++t) {
			dst[t * 3 + 0] = s[0]; dst[t * 3 + 1] = s[t + 1]; dst[t * 3 + 2] = s[t + 2];
		}
		UploadUpIndices(reinterpret_cast<const uint8_t *>(dst), tris * 3u * static_cast<uint32_t>(sizeof(IdxT)), f, outStartI, rebaseSub);
	};
	if (fmt == DXGI_FORMAT_R16_UINT) uploadFan(uint16_t{}, DXGI_FORMAT_R16_UINT);
	else                             uploadFan(uint32_t{}, DXGI_FORMAT_R32_UINT);
}

bool D3D11Executor::VerifyCfQuadVerts(const FrameCmdBuffer &buf, const uint8_t *vArena, uint32_t vArenaOff,
                                      uint32_t vDstOff, uint32_t vSize, uint32_t scanOff0, int32_t baseVertex,
                                      const uint8_t *iArena, uint32_t iArenaOff, uint32_t iDstOff, uint32_t iSize,
                                      DXGI_FORMAT ibFmt, uint32_t startIndex, UINT rtW, UINT rtH, UINT texW, UINT texH,
                                      bool alphaTest, uint32_t alphaFunc, uint32_t alphaRef, uint32_t &outCol)
{
	if (!vArena || rtW == 0u || rtH == 0u || texW == 0u || texH == 0u) return false;
	uint32_t vIdx[4]     = { 0u, 1u, 2u, 3u };
	uint32_t triLocal[6] = { 0u, 1u, 2u, 0u, 2u, 3u };
	const uint32_t iElemSz  = (ibFmt == DXGI_FORMAT_R32_UINT) ? 4u : 2u;
	const uint32_t iByteOff = startIndex * iElemSz;
	const uint32_t iByteLen = 6u * iElemSz;
	if (iArena) {
		if (iByteOff < iDstOff || (iByteOff - iDstOff) + iByteLen > iSize ||
		    static_cast<uint64_t>(iArenaOff) + (iByteOff - iDstOff) + iByteLen > buf.ArenaBytes()) {
			return false;
		}
		const uint8_t *ip = iArena + (iByteOff - iDstOff);
		uint32_t uniqCnt = 0u;
		for (uint32_t k = 0; k < 6u; ++k) {
			uint32_t idx = 0u;
			if (iElemSz == 2u) { uint16_t t16 = 0; memcpy(&t16, ip + k * 2u, 2); idx = t16; }
			else               { memcpy(&idx, ip + k * 4u, 4); }
			uint32_t slot = 4u;
			for (uint32_t u = 0; u < uniqCnt; ++u) if (vIdx[u] == idx) { slot = u; break; }
			if (slot == 4u) {
				if (uniqCnt < 4u) { slot = uniqCnt; vIdx[uniqCnt++] = idx; }
				else return false;
			}
			triLocal[k] = slot;
		}
		if (uniqCnt != 4u) return false;
	} else if (startIndex != 0u) {
		return false;
	}

	struct CfVert { float x, y, z, rhw; uint32_t col; float u, v; };
	CfVert verts[4]{};
	for (uint32_t k = 0; k < 4u; ++k) {
		const int64_t vertNum = static_cast<int64_t>(baseVertex) + static_cast<int64_t>(vIdx[k]);
		if (vertNum < 0) return false;
		const uint64_t bOff = static_cast<uint64_t>(scanOff0) + static_cast<uint64_t>(vertNum) * 28ull;
		if (bOff < vDstOff || (bOff - vDstOff) + 28ull > vSize ||
		    static_cast<uint64_t>(vArenaOff) + (bOff - vDstOff) + 28ull > buf.ArenaBytes()) {
			return false;
		}
		memcpy(&verts[k], vArena + static_cast<size_t>(bOff - vDstOff), sizeof(CfVert));
	}

	float x0 = verts[0].x, x1 = verts[0].x, y0 = verts[0].y, y1 = verts[0].y;
	for (uint32_t k = 1u; k < 4u; ++k) {
		x0 = (std::min)(x0, verts[k].x); x1 = (std::max)(x1, verts[k].x);
		y0 = (std::min)(y0, verts[k].y); y1 = (std::max)(y1, verts[k].y);
	}
	const float frtW  = static_cast<float>(rtW);
	const float frtH  = static_cast<float>(rtH);
	const float ftexW = static_cast<float>(texW);
	const float ftexH = static_cast<float>(texH);
	if (fabsf(x0) > 1.5f || fabsf(y0) > 1.5f || x1 < frtW - 1.5f || y1 < frtH - 1.5f)
		return false;

	const uint32_t col = verts[0].col;
	uint32_t cornerMask = 0u;
	uint32_t cornerOf[4] = {};
	for (uint32_t k = 0; k < 4u; ++k) {
		if (verts[k].col != col) return false;
		const bool left   = fabsf(verts[k].x - x0) <= 1.5f;
		const bool right  = fabsf(verts[k].x - x1) <= 1.5f;
		const bool top    = fabsf(verts[k].y - y0) <= 1.5f;
		const bool bottom = fabsf(verts[k].y - y1) <= 1.5f;
		if ((left == right) || (top == bottom)) return false;
		const uint32_t cid = (right ? 1u : 0u) | (bottom ? 2u : 0u);
		cornerOf[k] = cid;
		cornerMask |= (1u << cid);
		if (fabsf(verts[k].u * ftexW - verts[k].x) > 1.5f ||
		    fabsf(verts[k].v * ftexH - verts[k].y) > 1.5f) {
			return false;
		}
	}
	if (cornerMask != 0xFu) return false;
	const float rectArea = (x1 - x0) * (y1 - y0);
	if (rectArea <= 1.0f) return false;
	if (iArena) {
		auto triArea = [&](uint32_t a, uint32_t b, uint32_t c) -> float {
			const float ax = verts[a].x, ay = verts[a].y;
			return 0.5f * fabsf((verts[b].x - ax) * (verts[c].y - ay) - (verts[c].x - ax) * (verts[b].y - ay));
		};
		const float a0 = triArea(triLocal[0], triLocal[1], triLocal[2]);
		const float a1 = triArea(triLocal[3], triLocal[4], triLocal[5]);
		if (a0 <= 0.0f || a1 <= 0.0f || fabsf((a0 + a1) - rectArea) > 0.02f * rectArea)
			return false;
		const uint32_t m0 = cornerOf[triLocal[0]] ^ cornerOf[triLocal[1]] ^ cornerOf[triLocal[2]];
		const uint32_t m1 = cornerOf[triLocal[3]] ^ cornerOf[triLocal[4]] ^ cornerOf[triLocal[5]];
		if ((m0 ^ m1) != 3u) return false;
	}
	if (alphaTest) {
		const uint32_t a8 = (col >> 24) & 0xFFu;
		const uint32_t r8 = alphaRef & 0xFFu;
		bool pass = true;
		switch (alphaFunc & 0xFu) {
		case D3DCMP_NEVER:        pass = false; break;
		case D3DCMP_LESS:         pass = (a8 <  r8); break;
		case D3DCMP_EQUAL:        pass = (a8 == r8); break;
		case D3DCMP_LESSEQUAL:    pass = (a8 <= r8); break;
		case D3DCMP_GREATER:      pass = (a8 >  r8); break;
		case D3DCMP_NOTEQUAL:     pass = (a8 != r8); break;
		case D3DCMP_GREATEREQUAL: pass = (a8 >= r8); break;
		default:                  break;
		}
		if (!pass) return false;
	}
	outCol = col;
	return true;
}

void D3D11Executor::ExecuteClippedClear(const CmdClear &c)
{
	if (m_recordingReplayCl) { AbortReplayCl("clipClr"); return; }
	Diag().clippedClear.fetch_add(1u, std::memory_order_relaxed);
	const LONG w = c.rect.right - c.rect.left;
	const LONG h = c.rect.bottom - c.rect.top;
	if (w <= 0 || h <= 0 || !m_cbBlitRect || !m_shaders.vsBlitRect || !m_shaders.psSolid)
		return;
	const bool doCol = ((c.flags & D3DCLEAR_TARGET) != 0) && (c.rtv != nullptr);
	const bool doZ   = ((c.flags & D3DCLEAR_ZBUFFER) != 0) && (c.dsv != nullptr);
	const bool doS   = !m_isVirtualGpu && ((c.flags & D3DCLEAR_STENCIL) != 0) && (c.dsv != nullptr);
	if (!doCol && !doZ && !doS)
		return;

	ID3D11ShaderResourceView *nullSrvs[8] = {};
	m_ctx->PSSetShaderResources(0, 8, nullSrvs);
	m_ctx->OMSetRenderTargets(c.rtv ? 1u : 0u, c.rtv ? &c.rtv : nullptr, (doZ || doS) ? c.dsv : nullptr);

	D3D11_VIEWPORT vp{
		static_cast<float>(c.rect.left), static_cast<float>(c.rect.top),
		static_cast<float>(w), static_cast<float>(h),
		0.0f, 1.0f
	};
	m_ctx->RSSetViewports(1, &vp);

	BlitRectCBHud cb{};
	ColorToFloat4Hud(c.color, cb.colorOrUv);
	if (m_activeCfMulOn && c.rtv == m_execMainRtv) {
		cb.colorOrUv[0] = (std::min)(1.0f, cb.colorOrUv[0] * m_activeCfMul[0]);
		cb.colorOrUv[1] = (std::min)(1.0f, cb.colorOrUv[1] * m_activeCfMul[1]);
		cb.colorOrUv[2] = (std::min)(1.0f, cb.colorOrUv[2] * m_activeCfMul[2]);
	}
	cb.params[0] = 1.0f - (std::max)(0.0f, (std::min)(1.0f, c.z));
	if (UpdateCBHud(m_ctx, m_cbBlitRect, &cb, sizeof(cb)) && m_inReplayExec)
		++m_curRepMapCnt;

	m_ctx->IASetInputLayout(nullptr);
	m_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	m_ctx->VSSetShader(m_shaders.vsBlitRect, nullptr, 0);
	m_ctx->VSSetConstantBuffers(0, 1, &m_cbBlitRect);
	m_ctx->PSSetShader(m_shaders.psSolid, nullptr, 0);
	m_ctx->PSSetConstantBuffers(0, 1, &m_cbBlitRect);
	float bf[4] = {};
	m_ctx->OMSetBlendState(doCol ? m_blitBlend : m_clearNoColor, bf, 0xFFFFFFFFu);
	ID3D11DepthStencilState *ds = m_blitDs;
	if (doZ && doS)      ds = m_clearDsZS;
	else if (doZ)        ds = m_clearDsZ;
	else if (doS)        ds = m_clearDsS;
	m_ctx->OMSetDepthStencilState(ds, c.stencil & 0xFFu);
	m_ctx->RSSetState(m_blitRast);
	m_ctx->Draw(3, 0);
	if (m_inReplayExec) ++m_curRepExtraDraws;

	m_ctx->OMSetRenderTargets(m_curRtv ? 1u : 0u, m_curRtv ? &m_curRtv : nullptr, m_curDsv);
	D3D11_VIEWPORT rvp{
		static_cast<float>(m_vp.X), static_cast<float>(m_vp.Y),
		static_cast<float>(m_vp.Width), static_cast<float>(m_vp.Height),
		1.0f - m_vp.MaxZ, 1.0f - m_vp.MinZ
	};
	m_ctx->RSSetViewports(1, &rvp);
	InvalidateBindCache();
}

void D3D11Executor::ExecuteScaledStretch(const CmdStretchRect &c)
{
	Diag().scaledStretch.fetch_add(1u, std::memory_order_relaxed);
	if (!c.srcSrv || !c.dstRtv || !m_shaders.vsBlitRect || !m_shaders.psBlit ||
	    c.srcW == 0 || c.srcH == 0 || c.dstW == 0 || c.dstH == 0) {
		return;
	}
	const RECT sr = c.hasSrcRect ? c.srcRect : RECT{ 0, 0, static_cast<LONG>(c.srcW), static_cast<LONG>(c.srcH) };
	const RECT dr = c.hasDstRect ? c.dstRect : RECT{ 0, 0, static_cast<LONG>(c.dstW), static_cast<LONG>(c.dstH) };
	const LONG dw = dr.right - dr.left;
	const LONG dh = dr.bottom - dr.top;
	if (dw <= 0 || dh <= 0) return;

	ID3D11Buffer *blitCb = GetStretchBlitCb(c);
	if (!blitCb) {
		if (m_recordingReplayCl) { AbortReplayCl("scaledStr"); return; }
		if (!m_cbBlitRect) return;
		const float invW = 1.0f / static_cast<float>(c.srcW), invH = 1.0f / static_cast<float>(c.srcH);
		BlitRectCBHud cb{};
		cb.colorOrUv[0] = static_cast<float>(sr.left) * invW;
		cb.colorOrUv[1] = static_cast<float>(sr.top)  * invH;
		cb.colorOrUv[2] = static_cast<float>(sr.right  - sr.left) * invW;
		cb.colorOrUv[3] = static_cast<float>(sr.bottom - sr.top)  * invH;
		if (UpdateCBHud(m_ctx, m_cbBlitRect, &cb, sizeof(cb)) && m_inReplayExec) ++m_curRepMapCnt;
		blitCb = m_cbBlitRect;
	}

	ID3D11ShaderResourceView *nullSrvs[8] = {};
	m_ctx->PSSetShaderResources(0, 8, nullSrvs);
	m_ctx->OMSetRenderTargets(1, &c.dstRtv, nullptr);

	D3D11_VIEWPORT vp{
		static_cast<float>(dr.left), static_cast<float>(dr.top),
		static_cast<float>(dw), static_cast<float>(dh),
		0.0f, 1.0f
	};
	m_ctx->RSSetViewports(1, &vp);

	m_ctx->IASetInputLayout(nullptr);
	m_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	m_ctx->VSSetShader(m_shaders.vsBlitRect, nullptr, 0);
	m_ctx->VSSetConstantBuffers(0, 1, &blitCb);
	m_ctx->PSSetShader(m_shaders.psBlit, nullptr, 0);
	m_ctx->PSSetShaderResources(0, 1, &c.srcSrv);
	ID3D11SamplerState *smp = c.linearFilter ? m_blitSmp : m_blitPointSmp;
	m_ctx->PSSetSamplers(0, 1, &smp);
	float bf[4] = {};
	m_ctx->OMSetBlendState(m_blitBlend, bf, 0xFFFFFFFFu);
	m_ctx->OMSetDepthStencilState(m_blitDs, 0);
	m_ctx->RSSetState(m_blitRast);
	m_ctx->Draw(3, 0);
	if (m_inReplayExec) ++m_curRepExtraDraws;

	m_ctx->PSSetShaderResources(0, 1, nullSrvs);
	m_ctx->OMSetRenderTargets(m_curRtv ? 1u : 0u, m_curRtv ? &m_curRtv : nullptr, m_curDsv);
	D3D11_VIEWPORT rvp{
		static_cast<float>(m_vp.X), static_cast<float>(m_vp.Y),
		static_cast<float>(m_vp.Width), static_cast<float>(m_vp.Height),
		1.0f - m_vp.MaxZ, 1.0f - m_vp.MinZ
	};
	m_ctx->RSSetViewports(1, &rvp);
	InvalidateBindCache();
}

void D3D11Executor::DumpDrawState(const char *opName, D3DPRIMITIVETYPE pt, uint32_t primCnt,
                                  int32_t baseV, uint32_t startI, bool liveApplied) const
{
	const bool isRhw = (m_vdecl && !m_vdecl->Elements().empty())
		? m_vdecl->HasPositionT()
		: ((m_fvf & D3DFVF_POSITION_MASK) == D3DFVF_XYZRHW);
	const bool onMainRt = (!m_execMainRtv || m_curRtv == m_execMainRtv);
	const char *projKind = IsPerspective3DProjHud(m_proj) ? "3D" : (IsOrthoProjHud(m_proj) ? "ORTHO" : "OTHER");
	DebugDumpLine(
		"  %-13s pt=%u prim=%u baseV=%d startI=%u vb0=%p(s=%u,o=%u) ib=%p(f=%u) RT=%s(%p) vp=(%u,%u,%ux%u) sc=(%u:%ld,%ld,%ld,%ld) "
		"rhw=%d fvf=0x%X decl=%d vs=%s ps=%s tex=(%p,%p) "
		"TSS0(c=%u:%u,%u a=%u:%u,%u) TSS1(c=%u:%u,%u,%u) AB=(%u:%u,%u) AT=(%u:%u,%u) Z=(%u,%u,%u) ST=%u "
		"CULL=%u FOG=%u LIT=%u CWE=0x%X TFAC=0x%08X SMP0=(%u/%u/%u u=%u v=%u) proj=%s live=%d",
		opName, static_cast<unsigned>(pt), primCnt, baseV, startI,
		static_cast<void *>(m_streams[0]), m_streamStr[0], m_streamOff[0],
		static_cast<void *>(m_ib), static_cast<unsigned>(m_ibFmt),
		onMainRt ? "MAIN" : "OFF", static_cast<void *>(m_curRtv),
		m_vp.X, m_vp.Y, m_vp.Width, m_vp.Height,
		m_rs[D3DRS_SCISSORTESTENABLE] ? 1u : 0u, m_scissor.left, m_scissor.top, m_scissor.right, m_scissor.bottom,
		isRhw ? 1 : 0, static_cast<unsigned>(m_fvf), m_vdecl ? 1 : 0,
		(!isRhw && m_vs && m_vs->Compiled().vs) ? "CUST" : (isRhw ? "FFP_RHW" : "FFP_3D"),
		(m_ps && m_ps->Compiled().ps) ? "CUST" : "FFP",
		static_cast<void *>(m_tex[0]), static_cast<void *>(m_tex[1]),
		m_tss[0][D3DTSS_COLOROP], m_tss[0][D3DTSS_COLORARG1], m_tss[0][D3DTSS_COLORARG2],
		m_tss[0][D3DTSS_ALPHAOP], m_tss[0][D3DTSS_ALPHAARG1], m_tss[0][D3DTSS_ALPHAARG2],
		m_tss[1][D3DTSS_COLOROP], m_tss[1][D3DTSS_COLORARG1], m_tss[1][D3DTSS_COLORARG2], m_tss[1][D3DTSS_COLORARG0],
		m_rs[D3DRS_ALPHABLENDENABLE] ? 1u : 0u, m_rs[D3DRS_SRCBLEND], m_rs[D3DRS_DESTBLEND],
		m_rs[D3DRS_ALPHATESTENABLE] ? 1u : 0u, m_rs[D3DRS_ALPHAFUNC], m_rs[D3DRS_ALPHAREF],
		m_rs[D3DRS_ZENABLE] ? 1u : 0u, m_rs[D3DRS_ZWRITEENABLE] ? 1u : 0u, m_rs[D3DRS_ZFUNC],
		m_rs[D3DRS_STENCILENABLE] ? 1u : 0u,
		m_rs[D3DRS_CULLMODE], m_rs[D3DRS_FOGENABLE] ? 1u : 0u, m_rs[D3DRS_LIGHTING] ? 1u : 0u,
		m_rs[D3DRS_COLORWRITEENABLE], m_rs[D3DRS_TEXTUREFACTOR],
		m_smp[0][D3DSAMP_MINFILTER], m_smp[0][D3DSAMP_MAGFILTER], m_smp[0][D3DSAMP_MIPFILTER],
		m_smp[0][D3DSAMP_ADDRESSU], m_smp[0][D3DSAMP_ADDRESSV],
		projKind, liveApplied ? 1 : 0);
}

} // namespace mc::gfx
