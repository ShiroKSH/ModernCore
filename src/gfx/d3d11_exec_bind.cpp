// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_cmd_stream.h"
#include "../core/config.h"
#include "../input/camera_1000hz.h"
#include "../core/debug_diag.h"
#include "../core/log.h"

#include <algorithm>
#include <math.h>
#include <string.h>

namespace mc::gfx {

namespace {

bool IsPerspective3DProj(const D3DMATRIX &p)
{
	return fabsf(p._34) > 0.5f && fabsf(p._44) < 0.5f;
}

bool IsIdentityMat(const D3DMATRIX &m)
{
	return fabsf(m._11 - 1.0f) < 1e-4f && fabsf(m._22 - 1.0f) < 1e-4f &&
	       fabsf(m._33 - 1.0f) < 1e-4f && fabsf(m._44 - 1.0f) < 1e-4f &&
	       fabsf(m._41) < 1e-4f && fabsf(m._42) < 1e-4f && fabsf(m._43) < 1e-4f &&
	       fabsf(m._12) < 1e-4f && fabsf(m._13) < 1e-4f && fabsf(m._21) < 1e-4f &&
	       fabsf(m._23) < 1e-4f && fabsf(m._31) < 1e-4f && fabsf(m._32) < 1e-4f;
}

void ColorToFloat4(D3DCOLOR c, float out[4])
{
	out[0] = ((c >> 16) & 0xFFu) / 255.0f;
	out[1] = ((c >>  8) & 0xFFu) / 255.0f;
	out[2] = ((c >>  0) & 0xFFu) / 255.0f;
	out[3] = ((c >> 24) & 0xFFu) / 255.0f;
}

void UpdateCB(ID3D11DeviceContext *ctx, ID3D11Buffer *cb, const void *src, size_t bytes, uint32_t *mapCnt = nullptr)
{
	if (!cb) return;
	D3D11_MAPPED_SUBRESOURCE ms{};
	if (SUCCEEDED(ctx->Map(cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
		if (ms.pData) { if (mapCnt) ++(*mapCnt); memcpy(ms.pData, src, bytes); }
		ctx->Unmap(cb, 0);
	}
}

struct alignas(16) PsFfpCB {
	float    fogColor[4];
	float    texFactor[4];
	uint32_t flags[4];
	uint32_t stageColorOp[4];
	uint32_t stageAlphaOp[4];
	uint32_t stageConst[4];
};

} // namespace

uint32_t D3D11Executor::RsDirtyBits(uint32_t rs)
{
	switch (rs) {
	case D3DRS_AMBIENT: case D3DRS_FOGSTART: case D3DRS_FOGEND: case D3DRS_FOGDENSITY:
		return 0x0001u;
	case D3DRS_LIGHTING: case D3DRS_COLORVERTEX: case D3DRS_NORMALIZENORMALS:
	case D3DRS_DIFFUSEMATERIALSOURCE: case D3DRS_AMBIENTMATERIALSOURCE:
	case D3DRS_SPECULARMATERIALSOURCE: case D3DRS_EMISSIVEMATERIALSOURCE:
	case D3DRS_FOGVERTEXMODE: case D3DRS_FOGTABLEMODE:
		return 0x0002u;
	case D3DRS_FOGENABLE: case D3DRS_SPECULARENABLE: case D3DRS_LOCALVIEWER:
		return 0x000Au;
	case D3DRS_FOGCOLOR: case D3DRS_TEXTUREFACTOR:
	case D3DRS_ALPHATESTENABLE: case D3DRS_ALPHAFUNC: case D3DRS_ALPHAREF:
		return 0x0008u;
	case D3DRS_ALPHABLENDENABLE: case D3DRS_SRCBLEND: case D3DRS_DESTBLEND: case D3DRS_BLENDOP:
	case D3DRS_SEPARATEALPHABLENDENABLE: case D3DRS_SRCBLENDALPHA: case D3DRS_DESTBLENDALPHA:
	case D3DRS_BLENDOPALPHA: case D3DRS_COLORWRITEENABLE: case D3DRS_BLENDFACTOR:
		return 0x0080u;
	case D3DRS_ZENABLE: case D3DRS_ZWRITEENABLE: case D3DRS_ZFUNC:
		return 0x0600u;
	case D3DRS_STENCILENABLE: case D3DRS_STENCILFAIL: case D3DRS_STENCILZFAIL:
	case D3DRS_STENCILPASS: case D3DRS_STENCILFUNC: case D3DRS_STENCILREF:
	case D3DRS_STENCILMASK: case D3DRS_STENCILWRITEMASK: case D3DRS_TWOSIDEDSTENCILMODE:
	case D3DRS_CCW_STENCILFAIL: case D3DRS_CCW_STENCILZFAIL: case D3DRS_CCW_STENCILPASS:
	case D3DRS_CCW_STENCILFUNC:
		return 0x0200u;
	case D3DRS_FILLMODE: case D3DRS_CULLMODE: case D3DRS_SCISSORTESTENABLE:
	case D3DRS_DEPTHBIAS: case D3DRS_SLOPESCALEDEPTHBIAS: case D3DRS_CLIPPING:
	case D3DRS_MULTISAMPLEANTIALIAS:
		return 0x0400u;
	default:
		return 0u;
	}
}

void D3D11Executor::BindIaDrawState(ID3D11Buffer *const *vbs, const UINT *strides, const UINT *offsets, UINT vbCount,
                                    ID3D11Buffer *ib, DXGI_FORMAT ibFmt, D3D11_PRIMITIVE_TOPOLOGY topo)
{
	int firstDiff = -1, lastDiff = -1;
	for (UINT i = 0; i < vbCount; ++i) {
		if (m_boundVbs[i] != vbs[i] || m_boundVbStr[i] != strides[i] || m_boundVbOff[i] != offsets[i]) {
			if (firstDiff < 0) firstDiff = static_cast<int>(i);
			lastDiff = static_cast<int>(i);
			m_boundVbs[i]   = vbs[i];
			m_boundVbStr[i] = strides[i];
			m_boundVbOff[i] = offsets[i];
		}
	}
	if (firstDiff >= 0) {
		m_ctx->IASetVertexBuffers(static_cast<UINT>(firstDiff),
		                          static_cast<UINT>(lastDiff - firstDiff + 1),
		                          &vbs[firstDiff], &strides[firstDiff], &offsets[firstDiff]);
	}
	if (ib && (m_boundIb != ib || m_boundIbFmt != ibFmt)) {
		m_ctx->IASetIndexBuffer(ib, ibFmt, 0);
		m_boundIb    = ib;
		m_boundIbFmt = ibFmt;
	}
	if (m_boundTopo != topo) {
		m_ctx->IASetPrimitiveTopology(topo);
		m_boundTopo = topo;
	}
}

void D3D11Executor::BindPipelineForDraw(bool isReplay, uint32_t cmdOff, D3DPRIMITIVETYPE primType, uint32_t primCount)
{
	D3DVERTEXELEMENT9 fvfElems[16];
	const D3DVERTEXELEMENT9 *elems = nullptr;
	uint64_t declHash = 0;
	uint32_t attrMask = 0;
	bool     isRhw    = false;

	if (m_vdecl && !m_vdecl->Elements().empty()) {
		elems    = m_vdecl->Elements().data();
		declHash = m_vdecl->Hash();
		attrMask = m_vdecl->AttrMask();
		isRhw    = m_vdecl->HasPositionT();
	} else {
		BuildFvfElements(m_fvf ? m_fvf : (D3DFVF_XYZ | D3DFVF_DIFFUSE), fvfElems, attrMask, isRhw);
		elems    = fvfElems;
		declHash = static_cast<uint64_t>(m_fvf) | 0x8000000000000000ull;
	}

	const bool useCustomVs = !isRhw && (m_vs && m_vs->Compiled().vs); // D3D9: XYZRHW always bypasses custom VS
	const bool useCustomPs = (m_ps && m_ps->Compiled().ps);

	// Replay CB ring cache lookup (O(1) cursor): 0-Map/0-memcpy Replay for BOTH custom VS/PS AND FFP VsDrawCB/PsFfpCB!
	const CbReplayEntry *cbHit = nullptr;
	if (isReplay && m_cbReplayValid && m_ctx1 && m_cbRing) {
		if (m_cbReplayCursor < m_cbReplayCache.size() && m_cbReplayCache[m_cbReplayCursor].cmdOff == cmdOff) {
			cbHit = &m_cbReplayCache[m_cbReplayCursor++];
		} else {
			for (size_t i = m_cbReplayCursor; i < m_cbReplayCache.size(); ++i) {
				if (m_cbReplayCache[i].cmdOff == cmdOff) {
					cbHit = &m_cbReplayCache[i];
					m_cbReplayCursor = i + 1;
					break;
				}
				if (m_cbReplayCache[i].cmdOff > cmdOff)
					break;
			}
		}
	}

	const bool prepSkip = m_prepSkipDraw && !isReplay && (m_curRtv == m_execMainRtv);
	const bool cpuSh = m_cbRingCpuShadow || prepSkip;
	auto allocRingSlice = [&](uint32_t numConsts, uint32_t &outFirst, void *&outPtr) -> bool {
		// Never mutate or discard m_cbRing during Replay or preserveReplay offscreen flushes.
		if (isReplay || m_preserveReplayActive || !m_ctx1 || !m_cbRing) return false;
		if (cpuSh) {
			if (m_cbRingNeedDiscard) { m_cbRingOff = 0; m_cbRingNeedDiscard = false; }
			if (m_cbRingOff + numConsts > m_cbRingMaxConsts) { m_cbReplayValid = false; return false; }
			const size_t needBytes = static_cast<size_t>(m_cbRingOff + numConsts) * 16u;
			if (m_cbRingCpu.size() < needBytes) m_cbRingCpu.resize(needBytes);
			outFirst = m_cbRingOff; outPtr = m_cbRingCpu.data() + static_cast<size_t>(m_cbRingOff) * 16u;
			m_cbRingOff += numConsts;
			return true;
		}
		D3D11_MAP mapType = D3D11_MAP_WRITE_NO_OVERWRITE;
		if (m_cbRingNeedDiscard) {
			m_cbRingOff = 0; m_cbRingNeedDiscard = false; mapType = D3D11_MAP_WRITE_DISCARD;
		}
		// Never mid-frame WRITE_DISCARD m_cbRing (would wipe already-bound slices like D3D9PsFog b3 / FfpVsTexCB b2).
		// Fall back cleanly to standalone CBs for the remainder of this frame and grow m_cbRing on the next Sim frame.
		if (m_cbRingOverflowConsts > 0u || m_cbRingOff + numConsts > m_cbRingGpuConsts) {
			m_cbReplayValid = false;
			if (m_cbRingOverflowConsts < m_cbRingMaxConsts) m_cbRingOverflowConsts += numConsts;
			return false;
		}
		D3D11_MAPPED_SUBRESOURCE ms{};
		if (FAILED(m_ctx->Map(m_cbRing, 0, mapType, 0, &ms))) { m_cbReplayValid = false; return false; }
		if (!ms.pData) { m_ctx->Unmap(m_cbRing, 0); m_cbReplayValid = false; return false; }
		outFirst = m_cbRingOff; outPtr = static_cast<uint8_t *>(ms.pData) + static_cast<size_t>(m_cbRingOff) * 16u; m_cbRingOff += numConsts;
		return true;
	};

	auto uploadRingSlice = [&](const float *srcConsts, uint32_t maxConstF,
	                           const std::vector<D3D9InlineConst> &inlines,
	                           uint32_t &outFirst, uint32_t &outCount) -> bool {
		const uint32_t numConsts = (maxConstF > 0u && maxConstF <= 256u) ? ((maxConstF + 15u) & ~15u) : 256u;
		void *ptr = nullptr;
		if (!allocRingSlice(numConsts, outFirst, ptr)) return false;
		float *dst = reinterpret_cast<float *>(ptr);
		memcpy(dst, srcConsts, numConsts * 16u);
		for (const auto &ic : inlines) {
			if (ic.regIndex < numConsts) memcpy(&dst[ic.regIndex * 4u], ic.val, 16);
		}
		if (!cpuSh) m_ctx->Unmap(m_cbRing, 0);
		outCount = numConsts;
		return true;
	};

	auto uploadRingStruct = [&](const void *src, uint32_t bytes, uint32_t &outFirst, uint32_t &outCount) -> bool {
		const uint32_t numConsts = (((bytes + 15u) / 16u) + 15u) & ~15u;
		void *ptr = nullptr;
		if (!allocRingSlice(numConsts, outFirst, ptr)) return false;
		memcpy(ptr, src, bytes);
		if (!cpuSh) m_ctx->Unmap(m_cbRing, 0);
		outCount = numConsts;
		return true;
	};

	CbReplayEntry recCb{}; recCb.cmdOff = cmdOff;
	bool didRecordCb = false, didAllocNewCb = false;
	// Coalesce custom VS+PS CB ring uploads into a single Map(NO_OVERWRITE)/Unmap on desktop SimExec (halves driver Maps).
	uint32_t prePsFirst = 0, prePsCount = 0; bool hasPrePs = false;
	if (!isReplay && !m_preserveReplayActive && !cpuSh && m_ctx1 && m_cbRing && useCustomVs && useCustomPs && (m_dirtyFlags & 0x0020u) && (m_dirtyFlags & 0x0040u)) {
		const auto &vc = m_vs->Compiled(); const auto &pc = m_ps->Compiled();
		const uint32_t vn = ((vc.maxConstF > 0u ? (vc.maxConstF < 256u ? vc.maxConstF : 256u) : 16u) + 15u) & ~15u;
		const uint32_t pn = ((pc.maxConstF > 0u ? (pc.maxConstF < 256u ? pc.maxConstF : 256u) : 16u) + 15u) & ~15u;
		void *ptr = nullptr; uint32_t baseC = 0;
		if (allocRingSlice(vn + pn, baseC, ptr)) {
			auto *dstV = static_cast<uint8_t *>(ptr); auto *dstP = dstV + static_cast<size_t>(vn) * 16u;
			memcpy(dstV, m_vsConstF, static_cast<size_t>(vn) * 16u);
			for (const auto &ic : vc.inlineConsts) if (ic.regIndex < vn) memcpy(dstV + ic.regIndex * 16u, ic.val, 16);
			memcpy(dstP, m_psConstF, static_cast<size_t>(pn) * 16u);
			for (const auto &ic : pc.inlineConsts) if (ic.regIndex < pn) memcpy(dstP + ic.regIndex * 16u, ic.val, 16);
			m_ctx->Unmap(m_cbRing, 0);
			m_ctx1->VSSetConstantBuffers1(0, 1, &m_cbRing, &baseC, &vn);
			m_boundVsRingFirst = baseC; m_boundVsRingCount = vn; m_boundVsFrameCb = nullptr;
			m_curCustVsRingFirst = baseC; m_curCustVsRingCount = vn;
			prePsFirst = baseC + vn; prePsCount = pn; hasPrePs = true; didAllocNewCb = true;
		}
	}

	if (useCustomVs) {
		const auto &c = m_vs->Compiled();
		ID3D11InputLayout *il = m_cachedIl;
		if (m_cachedIlDecl != m_vdecl || m_cachedIlFvf != m_fvf || m_cachedIlVs != c.vs) {
			m_cachedIlDecl = m_vdecl; m_cachedIlFvf = m_fvf; m_cachedIlVs = c.vs;
			il = m_cachedIl = GetInputLayout(elems, declHash, c.dxbc, c.hash, &c.vsInputs);
			uint32_t m = 0u;
			for (const auto &vi : c.vsInputs) {
				for (int k = 0; k < 24 && elems[k].Stream != 0xFF; ++k) {
					if (elems[k].Usage == vi.usage && elems[k].UsageIndex == vi.usageIndex) {
						if (elems[k].Type == D3DDECLTYPE_UBYTE4 && vi.vReg < 16u) m |= (1u << vi.vReg);
						else if ((elems[k].Type == D3DDECLTYPE_SHORT2 || elems[k].Type == D3DDECLTYPE_SHORT4) && vi.vReg < 16u) m |= (1u << (16u + vi.vReg));
						break;
					}
				}
			}
			m_cachedIlUb4Mask = m;
		}
		if (!prepSkip && il != m_boundIl) { m_ctx->IASetInputLayout(il); m_boundIl = il; }
		if (c.vs != m_boundVs) {
			if (!prepSkip) m_ctx->VSSetShader(c.vs, nullptr, 0);
			m_boundVs = c.vs; m_boundFfpVsCbs = false; m_dirtyFlags |= 0x0020u;
		}
		if (m_dirtyFlags & 0x0020u) {
			uint32_t ub4Mask = m_cachedIlUb4Mask;
			if (cbHit && cbHit->vsCount > 0u) {
				if (m_boundVsRingFirst != cbHit->vsFirst || m_boundVsRingCount != cbHit->vsCount) {
					m_ctx1->VSSetConstantBuffers1(0, 1, &m_cbRing, &cbHit->vsFirst, &cbHit->vsCount);
					m_boundVsRingFirst = cbHit->vsFirst; m_boundVsRingCount = cbHit->vsCount; m_boundVsFrameCb = nullptr;
				}
				ub4Mask = cbHit->ub4Mask;
			} else if (hasPrePs) {
				m_curCustVsUb4Mask = ub4Mask;
			} else {
				if (m_recordingReplayCl) { AbortReplayCl("cbVsCust"); return; }
				uint32_t firstC = 0, cntC = 0;
				if (uploadRingSlice(m_vsConstF, c.maxConstF, c.inlineConsts, firstC, cntC)) {
					if (cpuSh) {
						if (!prepSkip) { UpdateCB(m_ctx, m_cbShaderVs, m_cbRingCpu.data() + static_cast<size_t>(firstC) * 16u, cntC * 16u, nullptr); m_ctx->VSSetConstantBuffers(0, 1, &m_cbShaderVs); }
						m_boundVsRingFirst = 0xFFFFFFFFu; m_boundVsRingCount = 0u;
					} else {
						m_ctx1->VSSetConstantBuffers1(0, 1, &m_cbRing, &firstC, &cntC);
						m_boundVsRingFirst = firstC; m_boundVsRingCount = cntC;
					}
					m_boundVsFrameCb = nullptr; m_curCustVsRingFirst = firstC; m_curCustVsRingCount = cntC;
					m_curCustVsUb4Mask = ub4Mask; didAllocNewCb = true;
				} else if (!prepSkip) {
					float vsCb[256 * 4]; memcpy(vsCb, m_vsConstF, sizeof(vsCb));
					for (const auto &ic : c.inlineConsts) if (ic.regIndex < 256u) memcpy(&vsCb[ic.regIndex * 4u], ic.val, 16);
					UpdateCB(m_ctx, m_cbShaderVs, vsCb, sizeof(vsCb), isReplay ? &m_curRepMapCnt : nullptr);
					m_ctx->VSSetConstantBuffers(0, 1, &m_cbShaderVs);
					m_boundVsRingFirst = 0xFFFFFFFFu; m_boundVsRingCount = 0u; m_boundVsFrameCb = nullptr;
					if (!isReplay && !m_preserveReplayActive) { m_curCustVsRingFirst = 0xFFFFFFFFu; m_curCustVsRingCount = 0u; }
				}
			}
			const uint32_t effVsBool = (m_vsConstB & ~m_vs->Compiled().defBoolMask) | m_vs->Compiled().defBoolVal;
			if (!prepSkip && (ub4Mask != m_boundUb4Mask || effVsBool != m_boundVsBool || !m_boundVsMetaCb)) {
				if (ID3D11Buffer *imm = GetImmutableMetaCb(ub4Mask, effVsBool, 0u)) {
					if (m_boundVsMetaObj != imm || !m_boundVsMetaCb) {
						m_ctx->VSSetConstantBuffers(1, 1, &imm);
						m_boundVsMetaObj = imm; m_boundVsMetaCb = true; m_boundFfpVsRingFirst = 0xFFFFFFFFu; m_boundFfpVsRingCount = 0u; m_boundVsDrawCb = nullptr;
					}
					m_boundUb4Mask = ub4Mask; m_boundVsBool = effVsBool;
				} else if (m_cbVsMeta) {
					if (ub4Mask != m_boundUb4Mask || effVsBool != m_boundVsBool) {
						if (m_recordingReplayCl) { AbortReplayCl("cbVsMeta"); return; }
						if (m_preserveReplayActive) InvalidateReplayCl();
						uint32_t meta[4] = { ub4Mask, effVsBool, 0, 0 };
						UpdateCB(m_ctx, m_cbVsMeta, meta, sizeof(meta), isReplay ? &m_curRepMapCnt : nullptr);
						m_boundUb4Mask = ub4Mask; m_boundVsBool = effVsBool;
					}
					if (!m_boundVsMetaCb || m_boundVsMetaObj != m_cbVsMeta) {
						m_ctx->VSSetConstantBuffers(1, 1, &m_cbVsMeta);
						m_boundVsMetaObj = m_cbVsMeta; m_boundVsMetaCb = true; m_boundFfpVsRingFirst = 0xFFFFFFFFu; m_boundFfpVsRingCount = 0u; m_boundVsDrawCb = nullptr;
					}
				}
			}
			m_dirtyFlags &= ~0x0020u;
		}
		if (!prepSkip) BindCustomVsReproj(isReplay, false, primCount);
		if (m_recordingReplayCl && m_clAbort) return;
		if (!isReplay && !m_preserveReplayActive && m_curCustVsRingCount > 0u) {
			recCb.vsFirst = m_curCustVsRingFirst;
			recCb.vsCount = m_curCustVsRingCount;
			recCb.ub4Mask = m_curCustVsUb4Mask;
			didRecordCb   = true;
		}
	} else {
		ID3D11VertexShader *targetVs = isRhw ? m_shaders.vsRhw : m_shaders.vs3d;
		if (!prepSkip) {
			ID3D11InputLayout *il = (m_cachedIlDecl == m_vdecl && m_cachedIlFvf == m_fvf && m_cachedIlVs == targetVs) ? m_cachedIl
				: (m_cachedIlDecl = m_vdecl, m_cachedIlFvf = m_fvf, m_cachedIlVs = targetVs, m_cachedIl = GetInputLayout(elems, declHash, isRhw ? m_shaders.vsRhwDxbc : m_shaders.vs3dDxbc, isRhw ? 2ull : 1ull, nullptr));
			if (il != m_boundIl) { m_ctx->IASetInputLayout(il); m_boundIl = il; }
		}
		const bool vsChanged = (targetVs != m_boundVs);
		if (vsChanged) {
			if (!prepSkip) m_ctx->VSSetShader(targetVs, nullptr, 0);
			m_boundVs       = targetVs;
			m_boundVsMetaCb = false;
			if (!m_boundFfpVsCbs)
				m_dirtyFlags |= 0x0007u;
		}
		if (!m_boundFfpVsCbs) {
			m_boundFfpVsCbs = true;
			m_dirtyFlags   |= 0x0002u;
		}
		// Only override view with live 1000 Hz camera when rendering 3D perspective directly to main backbuffer
		// (never hijack offscreen 3D RTs, and keep flat simView-aligned sky gradient curtains fullscreen!).
		const bool onMainRt = (!m_execMainRtv || m_curRtv == m_execMainRtv);
		const bool isFlatSkyGrad = (!m_rs[D3DRS_ZENABLE] && !m_rs[D3DRS_ZWRITEENABLE] && !m_rs[D3DRS_LIGHTING] &&
		                            !m_texRes[0] && primType == D3DPT_TRIANGLELIST && primCount > 0u && primCount <= 16u);
		const bool useLiveView = (!isRhw && !isFlatSkyGrad && (onMainRt || m_world2d.MatchesMain3DCam(m_curRtW, m_curRtH, m_view, m_proj)) &&
		                          m_replayLiveView && IsPerspective3DProj(m_proj) && !IsIdentityMat(m_view));
		m_boundFfpUsedLiveView = useLiveView;

		if (!prepSkip) {
		ID3D11Buffer *targetFrameCb = nullptr;
		if (m_recordingReplayCl) {
			targetFrameCb = ResolveReplayClVsFrameSlot(isRhw, useLiveView);
			if (!targetFrameCb) return;
		} else if (isReplay) {
			targetFrameCb = ResolveReplayVsFrameSlot(isRhw, useLiveView);
		}
		if (!targetFrameCb) {
			if (!isRhw && useLiveView != m_prevUseLiveView) {
				m_vsFrame3dDirty  = true;
				m_prevUseLiveView = useLiveView;
			}
			const bool needFrameUp = isRhw ? m_vsFrameRhwDirty : m_vsFrame3dDirty;
			if (needFrameUp) {
				FfpVsFrameCB fcb{};
				const D3DMATRIX &activeView = useLiveView ? *m_replayLiveView : m_view;
				const bool radarOn = isRhw && (m_radarMode != 0u) && (m_replayLiveView != nullptr);
				float curAim[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
				if (!isRhw && useLiveView) mc::input::Camera1000Hz::Instance().ReadRtLocalAim(curAim);
				FillVsFrameCb(fcb, activeView, m_proj, m_vp, useLiveView, m_replayProjScale,
				              radarOn, m_radarCx, m_radarCy, m_radarRx, m_radarRy, m_replayRadarDYaw,
				              m_rs[D3DRS_AMBIENT], m_rs[D3DRS_FOGSTART], m_rs[D3DRS_FOGEND], m_rs[D3DRS_FOGDENSITY],
				              m_lights, m_lightEn, (!isRhw && useLiveView) ? m_subTickBackAlpha : 0.0f, (!isRhw && useLiveView) ? curAim : nullptr);
				UpdateCB(m_ctx, m_cbVsFrame, &fcb, sizeof(fcb), isReplay ? &m_curRepMapCnt : nullptr);
				if (isRhw) m_vsFrameRhwDirty = false;
				else { m_vsFrame3dDirty = false; m_vsFrameRhwDirty = false; }
			}
			targetFrameCb = m_cbVsFrame;
		}
		if (m_boundVsFrameCb != targetFrameCb) {
			m_ctx->VSSetConstantBuffers(0, 1, &targetFrameCb);
			m_boundVsFrameCb = targetFrameCb; m_boundVsRingFirst = 0xFFFFFFFFu; m_boundVsRingCount = 0u;
		}
		m_dirtyFlags &= ~0x0001u;
		if (isRhw) {
			if (m_replayLiveView) { BindCustomVsReproj(isReplay, true); if (m_recordingReplayCl && m_clAbort) return; }
			else if (m_cbVsReprojIdent && m_boundVsReprojCb != m_cbVsReprojIdent) { m_ctx->VSSetConstantBuffers(3, 1, &m_cbVsReprojIdent); m_boundVsReprojCb = m_cbVsReprojIdent; }
		}
		ID3D11Buffer *w2dCb = (m_world2d.HasFrameTags() && m_replayLiveView) ? m_world2d.DeltaCb() : m_world2d.IdentCb();
		if (w2dCb && w2dCb != m_boundW2dCb) { m_ctx->VSSetConstantBuffers(4, 1, &w2dCb); m_boundW2dCb = w2dCb; }
		} else { m_dirtyFlags &= ~0x0001u; }

		ID3D11ShaderResourceView *motionSrv = m_retainedReady ? m_retained.MotionDeltaSrv() : nullptr;
		const bool isPassMotion  = (!isRhw && onMainRt && m_curPassthroughMotionId != 0u && m_retainedReady &&
		                            motionSrv != nullptr && m_curPassthroughMotionId < m_retained.MotionDeltaCount());
		if (!prepSkip && isPassMotion && m_boundVsMotionSrv != motionSrv) {
			m_ctx->VSSetShaderResources(7, 1, &motionSrv);
			m_boundVsMotionSrv = motionSrv;
		}
		bool isCamAnchored = false; float skySimCam[3]{}, skyOff[3]{};
		if (!isRhw && onMainRt && useLiveView && !isPassMotion) {
			const bool zOffSky = (!m_rs[D3DRS_ZENABLE] && !m_rs[D3DRS_ZWRITEENABLE]);
			const bool nonZeroW = (fabsf(m_world._41) + fabsf(m_world._42) + fabsf(m_world._43)) > 1e-3f;
			if (zOffSky || nonZeroW) {
				if (!m_cachedSimCamValid) { mc::input::ExtractViewCamPos(m_view, m_cachedSimCamPos); m_cachedSimCamValid = true; }
				skySimCam[0] = m_cachedSimCamPos[0]; skySimCam[1] = m_cachedSimCamPos[1]; skySimCam[2] = m_cachedSimCamPos[2];
				const float dx = m_world._41 - skySimCam[0], dy = m_world._42 - skySimCam[1], dz = m_world._43 - skySimCam[2];
				if (dx * dx + dy * dy + dz * dz < (zOffSky ? 25.0f : 0.04f)) {
					isCamAnchored = true; m_dirtyFlags |= 0x0002u;
					float liveCam[3]{};
					mc::input::ExtractViewCamPos(*m_replayLiveView, liveCam);
					skyOff[0] = liveCam[0] - skySimCam[0];
					skyOff[1] = liveCam[1] - skySimCam[1];
					skyOff[2] = liveCam[2] - skySimCam[2];
				}
			}
		}
		const bool dynWorld = isCamAnchored;
		if (!dynWorld && ((!isReplay && !m_preserveReplayActive && m_curFfpVsRingCount == 0u) || (m_boundVsDrawCb && m_boundVsDrawCb != m_cbVsDraw))) m_dirtyFlags |= 0x0002u;

		if (m_dirtyFlags & 0x0002u) {
			if (cbHit && cbHit->vsCount > 0u && !dynWorld) {
				if (m_boundFfpVsRingFirst != cbHit->vsFirst || m_boundFfpVsRingCount != cbHit->vsCount) {
					m_ctx1->VSSetConstantBuffers1(1, 1, &m_cbRing, &cbHit->vsFirst, &cbHit->vsCount);
					m_boundFfpVsRingFirst = cbHit->vsFirst; m_boundFfpVsRingCount = cbHit->vsCount; m_boundVsDrawCb = nullptr;
				}
			} else {
				if (m_recordingReplayCl && !dynWorld) { AbortReplayCl("cbVsDraw"); return; }
				uint32_t activeLights = 0;
				for (int i = 0; i < 8; ++i) if (m_lightEn[i]) ++activeLights;
				D3DMATRIX effWorld = m_world;
				if (isCamAnchored && !m_recordingReplayCl) { effWorld._41 += skyOff[0]; effWorld._42 += skyOff[1]; effWorld._43 += skyOff[2]; }
				FfpVsDrawCB dcb{};
				dcb.mWorld = effWorld;
				const uint32_t gpuMid = isPassMotion ? m_curPassthroughMotionId : 0u;
				dcb.mWorldInvT0[0] = effWorld._11; dcb.mWorldInvT0[1] = effWorld._21; dcb.mWorldInvT0[2] = effWorld._31; memcpy(&dcb.mWorldInvT0[3], &gpuMid, 4);
				dcb.mWorldInvT1[0] = effWorld._12; dcb.mWorldInvT1[1] = effWorld._22; dcb.mWorldInvT1[2] = effWorld._32;
				dcb.mWorldInvT2[0] = effWorld._13; dcb.mWorldInvT2[1] = effWorld._23; dcb.mWorldInvT2[2] = effWorld._33;
				memcpy(dcb.matDiffuse, &m_material.Diffuse, 16); memcpy(dcb.matAmbient, &m_material.Ambient, 16);
				memcpy(dcb.matSpecular, &m_material.Specular, 12); dcb.matSpecular[3] = m_material.Power;
				memcpy(dcb.matEmissive, &m_material.Emissive, 16);
				uint32_t fx = attrMask | (m_rs[D3DRS_LIGHTING] ? (1u << 7) : 0u) | (m_rs[D3DRS_COLORVERTEX] ? (1u << 8) : 0u) |
				              (m_rs[D3DRS_SPECULARENABLE] ? (1u << 9) : 0u) | (m_rs[D3DRS_NORMALIZENORMALS] ? (1u << 10) : 0u) |
				              (m_rs[D3DRS_LOCALVIEWER] ? (1u << 11) : 0u) | (m_rs[D3DRS_FOGENABLE] ? (1u << 12) : 0u);
				uint32_t fy = (m_rs[D3DRS_DIFFUSEMATERIALSOURCE] & 3u) | ((m_rs[D3DRS_AMBIENTMATERIALSOURCE] & 3u) << 2) |
				              ((m_rs[D3DRS_SPECULARMATERIALSOURCE] & 3u) << 4) | ((m_rs[D3DRS_EMISSIVEMATERIALSOURCE] & 3u) << 6) |
				              ((m_rs[D3DRS_FOGVERTEXMODE] ? m_rs[D3DRS_FOGVERTEXMODE] : m_rs[D3DRS_FOGTABLEMODE]) << 8) | (activeLights << 16);
				uint32_t fz = 0, fw = 0;
				for (uint32_t s = 0; s < 4u; ++s) {
					const uint32_t tci = m_tss[s][D3DTSS_TEXCOORDINDEX];
					fz |= (((tci & 7u) | (((tci >> 16u) & 7u) << 4u)) << (s * 8u));
					fw |= ((m_tss[s][D3DTSS_TEXTURETRANSFORMFLAGS] & 7u) << (s * 8u));
				}
				dcb.flags[0] = fx; dcb.flags[1] = fy; dcb.flags[2] = fz; dcb.flags[3] = fw;
				if (m_recordingReplayCl && dynWorld) {
					ID3D11Buffer *pmCb = ResolveReplayClPassMotionSlot(0u, m_world, dcb, 2u, skySimCam);
					if (!pmCb) return;
					if (m_boundVsDrawCb != pmCb) {
						m_ctx->VSSetConstantBuffers(1, 1, &pmCb); m_boundVsDrawCb = pmCb;
						m_boundFfpVsRingFirst = 0xFFFFFFFFu; m_boundFfpVsRingCount = 0u;
					}
				} else {
					uint32_t firstC = 0, cntC = 0;
					if (!dynWorld && uploadRingStruct(&dcb, static_cast<uint32_t>(sizeof(dcb)), firstC, cntC)) {
						if (cpuSh) {
							if (!prepSkip) { UpdateCB(m_ctx, m_cbVsDraw, &dcb, sizeof(dcb), nullptr); if (m_boundVsDrawCb != m_cbVsDraw) { m_ctx->VSSetConstantBuffers(1, 1, &m_cbVsDraw); m_boundVsDrawCb = m_cbVsDraw; } }
							m_boundFfpVsRingFirst = 0xFFFFFFFFu; m_boundFfpVsRingCount = 0u;
						} else {
							m_ctx1->VSSetConstantBuffers1(1, 1, &m_cbRing, &firstC, &cntC);
							m_boundFfpVsRingFirst = firstC; m_boundFfpVsRingCount = cntC; m_boundVsDrawCb = nullptr;
						}
						m_curFfpVsRingFirst = firstC; m_curFfpVsRingCount = cntC; didAllocNewCb = true;
					} else if (!prepSkip) {
						UpdateCB(m_ctx, m_cbVsDraw, &dcb, sizeof(dcb), isReplay ? &m_curRepMapCnt : nullptr);
						if (m_boundVsDrawCb != m_cbVsDraw) { m_ctx->VSSetConstantBuffers(1, 1, &m_cbVsDraw); m_boundVsDrawCb = m_cbVsDraw; }
						m_boundFfpVsRingFirst = 0xFFFFFFFFu; m_boundFfpVsRingCount = 0u;
						if (!isReplay && !m_preserveReplayActive) { m_curFfpVsRingFirst = 0xFFFFFFFFu; m_curFfpVsRingCount = 0u; }
					}
				}
			}
			m_dirtyFlags &= ~0x0002u;
		}
		if (!isReplay && !m_preserveReplayActive && !dynWorld && m_curFfpVsRingCount > 0u) {
			recCb.vsFirst = m_curFfpVsRingFirst; recCb.vsCount = m_curFfpVsRingCount; didRecordCb = true;
		}

		bool anyTexXform = false;
		for (uint32_t s = 0; s < 4u; ++s) {
			if ((m_tss[s][D3DTSS_COLOROP] & 0xFFu) <= 1u) break;
			if ((m_tss[s][D3DTSS_TEXTURETRANSFORMFLAGS] & 7u) != 0u) { anyTexXform = true; break; }
		}
		if (!anyTexXform && m_cbVsTexIdent) {
			if (!prepSkip && m_boundVsTexCb != m_cbVsTexIdent) { m_ctx->VSSetConstantBuffers(2, 1, &m_cbVsTexIdent); m_boundVsTexCb = m_cbVsTexIdent; m_boundVsTexRingFirst = 0xFFFFFFFFu; }
		} else if (cbHit && cbHit->texFirst != 0xFFFFFFFFu) {
			static constexpr UINT kTexCnt = 16u; if (m_boundVsTexRingFirst != cbHit->texFirst) { m_ctx1->VSSetConstantBuffers1(2, 1, &m_cbRing, &cbHit->texFirst, &kTexCnt); m_boundVsTexRingFirst = cbHit->texFirst; m_boundVsTexCb = nullptr; }
		} else {
			auto bindFallbackTex = [&]() -> bool {
				if (prepSkip) return true;
				if (!m_uploadedTexMatValid || memcmp(m_uploadedTexMat, m_texMat, sizeof(m_texMat)) != 0) {
					if (m_recordingReplayCl) { AbortReplayCl("cbVsTex"); return false; }
					if (m_preserveReplayActive) InvalidateReplayCl();
					UpdateCB(m_ctx, m_cbVsTex, m_texMat, sizeof(m_texMat), isReplay ? &m_curRepMapCnt : nullptr);
					memcpy(m_uploadedTexMat, m_texMat, sizeof(m_texMat)); m_uploadedTexMatValid = true;
				}
				if (m_boundVsTexCb != m_cbVsTex) { m_ctx->VSSetConstantBuffers(2, 1, &m_cbVsTex); m_boundVsTexCb = m_cbVsTex; m_boundVsTexRingFirst = 0xFFFFFFFFu; }
				return true;
			};
			if (!isReplay && !m_preserveReplayActive) {
				if (m_vsTexContentDirty || m_curFfpTexRingFirst == 0xFFFFFFFFu) {
					uint32_t firstT = 0, cntT = 0;
					if (uploadRingStruct(m_texMat, static_cast<uint32_t>(sizeof(m_texMat)), firstT, cntT)) {
						if (cpuSh) { if (!bindFallbackTex()) return; }
						else { m_ctx1->VSSetConstantBuffers1(2, 1, &m_cbRing, &firstT, &cntT); m_boundVsTexRingFirst = firstT; m_boundVsTexCb = nullptr; }
						m_curFfpTexRingFirst = firstT; didAllocNewCb = true;
					} else {
						m_curFfpTexRingFirst = 0xFFFFFFFFu;
						if (!bindFallbackTex()) return;
					}
					m_vsTexContentDirty = false;
				} else if (!cpuSh) {
					static constexpr UINT kTexCnt = 16u; if (m_boundVsTexRingFirst != m_curFfpTexRingFirst) { m_ctx1->VSSetConstantBuffers1(2, 1, &m_cbRing, &m_curFfpTexRingFirst, &kTexCnt); m_boundVsTexRingFirst = m_curFfpTexRingFirst; m_boundVsTexCb = nullptr; }
				} else if (!bindFallbackTex()) { return; }
				if (m_curFfpTexRingFirst != 0xFFFFFFFFu) { recCb.texFirst = m_curFfpTexRingFirst; didRecordCb = true; }
			} else {
				if (!bindFallbackTex()) return;
				m_vsTexContentDirty = false;
			}
		}
		m_dirtyFlags &= ~0x0004u;
	}

	// Only re-evaluate PS SRV hazard + PSSetShaderResources when texture/RT/PS/stageCnt actually changed (0x100u)!
	// Uses cached m_texRes[s] pointer comparison (0 GetResource/Release COM calls per draw!).
	// Trim trailing D3D9 no-op stages (s >= 1) where m_tex[s] == nullptr and color/alpha ops depend on D3DTA_TEXTURE
	// (e.g. stale TSS[1].COLOROP = D3DTOP_MULTIPLYADD left behind by CCustomCarEnvMapPipeline after unbinding stage 1).
	uint32_t ffpStageCnt = 0;
	if (!useCustomPs) {
		for (uint32_t s = 0; s < 4u; ++s) {
			if ((m_tss[s][D3DTSS_COLOROP] & 0xFFu) <= 1u) break;
			ffpStageCnt = s + 1u;
		}
		auto stageUsesTex = [](uint32_t op, uint32_t a1, uint32_t a2, uint32_t a0) -> bool {
			const uint32_t s1 = a1 & D3DTA_SELECTMASK;
			const uint32_t s2 = a2 & D3DTA_SELECTMASK;
			const uint32_t s0 = a0 & D3DTA_SELECTMASK;
			if (op == D3DTOP_SELECTARG1) return s1 == D3DTA_TEXTURE;
			if (op == D3DTOP_SELECTARG2) return s2 == D3DTA_TEXTURE;
			if (op >= 25u) return (s1 == D3DTA_TEXTURE) || (s2 == D3DTA_TEXTURE) || (s0 == D3DTA_TEXTURE);
			return (s1 == D3DTA_TEXTURE) || (s2 == D3DTA_TEXTURE);
		};
		while (ffpStageCnt > 1u) {
			const uint32_t s = ffpStageCnt - 1u;
			if (m_tex[s] != nullptr) break;
			const uint32_t cop = m_tss[s][D3DTSS_COLOROP] & 0xFFu;
			const bool cNoOp = stageUsesTex(cop, m_tss[s][D3DTSS_COLORARG1], m_tss[s][D3DTSS_COLORARG2], m_tss[s][D3DTSS_COLORARG0]);
			const uint32_t aop = m_tss[s][D3DTSS_ALPHAOP] & 0xFFu;
			const bool aNoOp = (aop <= 1u) ||
			                   stageUsesTex(aop, m_tss[s][D3DTSS_ALPHAARG1], m_tss[s][D3DTSS_ALPHAARG2], m_tss[s][D3DTSS_ALPHAARG0]);
			if (!cNoOp || !aNoOp) break;
			--ffpStageCnt;
		}
	}
	if (m_dirtyFlags & 0x0100u) {
		const uint32_t usedTexMask = useCustomPs
			? (m_ps->Compiled().samplerMask & 0xFFu)
			: (ffpStageCnt > 0 ? ((1u << ffpStageCnt) - 1u) : 0u);
		ID3D11ShaderResourceView *bindTex[8] = {};
		for (int s = 0; s < 8; ++s) {
			if ((usedTexMask & (1u << s)) == 0) continue;
			if (!m_tex[s]) { if (useCustomPs && m_unboundTexSrv) bindTex[s] = m_unboundTexSrv; continue; }
			if (m_curRtRes && m_texRes[s] == m_curRtRes) {
				if (ShouldLogAnomaly(Diag().rtvSrvHazard, 8u)) {
					LogWarn("D3D11 RTV/SRV hazard on active stage %d (RTV=%p, SRV=%p) — unbound SRV",
					        s, static_cast<void *>(m_curRtv), static_cast<void *>(m_tex[s]));
				}
				continue;
			}
			bindTex[s] = m_tex[s];
		}
		int firstDiff = -1, lastDiff = -1;
		bool wantRoDsv = false;
		if (m_curRoDsv && m_curDsSrv) {
			for (int s = 0; s < 8; ++s) if (bindTex[s] == m_curDsSrv) { wantRoDsv = true; break; }
		}
		for (int s = 0; s < 8; ++s) {
			if (m_boundTex[s] != bindTex[s]) {
				if (firstDiff < 0) firstDiff = s;
				lastDiff = s;
				m_boundTex[s] = bindTex[s];
			}
		}
		if (!prepSkip) {
			if (wantRoDsv && !m_dsvBoundRo) {
				m_ctx->OMSetRenderTargets(m_curRtv ? 1u : 0u, m_curRtv ? &m_curRtv : nullptr, m_curRoDsv);
				m_dsvBoundRo = true;
			}
			if (firstDiff >= 0) {
				m_ctx->PSSetShaderResources(static_cast<UINT>(firstDiff),
				                            static_cast<UINT>(lastDiff - firstDiff + 1),
				                            &bindTex[firstDiff]);
			}
			if (!wantRoDsv && m_dsvBoundRo) {
				m_ctx->OMSetRenderTargets(m_curRtv ? 1u : 0u, m_curRtv ? &m_curRtv : nullptr, m_curDsv);
				m_dsvBoundRo = false;
			}
		}
		m_dirtyFlags &= ~0x0100u;
	}

	if (useCustomPs) {
		const auto &pc = m_ps->Compiled();
		const uint32_t rawAtFunc = m_rs[D3DRS_ALPHATESTENABLE] ? (m_rs[D3DRS_ALPHAFUNC] & 0xFu) : 0u;
		const uint32_t effAtFunc = (rawAtFunc >= 1u && rawAtFunc <= 7u) ? rawAtFunc : 0u;
		ID3D11PixelShader *ps = (effAtFunc != 0u && pc.psAlphaTest) ? pc.psAlphaTest : pc.ps;
		if (ps != m_boundPs) {
			if (!prepSkip) m_ctx->PSSetShader(ps, nullptr, 0);
			m_boundPs = ps;
		}
		if (m_boundCustomPsObj != m_ps || m_boundPsIsFfp) {
			m_boundCustomPsObj = m_ps; m_boundPsIsFfp = false; m_boundFfpPsCb = false; m_dirtyFlags |= 0x0040u;
		}
		if (m_dirtyFlags & 0x0040u) {
			if (cbHit && cbHit->psCount > 0u) {
				if (m_boundPsRingFirst != cbHit->psFirst || m_boundPsRingCount != cbHit->psCount) {
					m_ctx1->PSSetConstantBuffers1(0, 1, &m_cbRing, &cbHit->psFirst, &cbHit->psCount);
					m_boundPsRingFirst = cbHit->psFirst; m_boundPsRingCount = cbHit->psCount;
				}
			} else if (hasPrePs) {
				m_ctx1->PSSetConstantBuffers1(0, 1, &m_cbRing, &prePsFirst, &prePsCount);
				m_boundPsRingFirst = prePsFirst; m_boundPsRingCount = prePsCount; m_curCustPsRingFirst = prePsFirst; m_curCustPsRingCount = prePsCount;
			} else {
				if (m_recordingReplayCl) { AbortReplayCl("cbPsCust"); return; }
				uint32_t firstC = 0, cntC = 0;
				if (uploadRingSlice(m_psConstF, pc.maxConstF, pc.inlineConsts, firstC, cntC)) {
					if (cpuSh) {
						if (!prepSkip) { UpdateCB(m_ctx, m_cbShaderPs, m_cbRingCpu.data() + static_cast<size_t>(firstC) * 16u, cntC * 16u, nullptr); m_ctx->PSSetConstantBuffers(0, 1, &m_cbShaderPs); }
						m_boundPsRingFirst = 0xFFFFFFFFu; m_boundPsRingCount = 0u;
					} else {
						m_ctx1->PSSetConstantBuffers1(0, 1, &m_cbRing, &firstC, &cntC); m_boundPsRingFirst = firstC; m_boundPsRingCount = cntC;
					}
					m_curCustPsRingFirst = firstC; m_curCustPsRingCount = cntC; didAllocNewCb = true;
				} else if (!prepSkip) {
					float psCb[256 * 4]; memcpy(psCb, m_psConstF, sizeof(psCb));
					for (const auto &ic : pc.inlineConsts) if (ic.regIndex < 256u) memcpy(&psCb[ic.regIndex * 4u], ic.val, 16);
					UpdateCB(m_ctx, m_cbShaderPs, psCb, sizeof(psCb), isReplay ? &m_curRepMapCnt : nullptr);
					m_ctx->PSSetConstantBuffers(0, 1, &m_cbShaderPs); m_boundPsRingFirst = 0xFFFFFFFFu; m_boundPsRingCount = 0u;
					if (!isReplay && !m_preserveReplayActive) { m_curCustPsRingFirst = 0xFFFFFFFFu; m_curCustPsRingCount = 0u; }
				}
			}
			m_dirtyFlags &= ~0x0040u;
		}
		if (!isReplay && !m_preserveReplayActive && m_curCustPsRingCount > 0u) {
			recCb.psFirst = m_curCustPsRingFirst; recCb.psCount = m_curCustPsRingCount; didRecordCb = true;
		}
		if (!prepSkip && (effAtFunc != 0u || pc.usesBoolConst || pc.samplerMask != 0u)) {
			const uint32_t effPsBool = pc.usesBoolConst ? ((m_psConstB & ~pc.defBoolMask) | pc.defBoolVal) : 0u;
			const uint32_t effAtRef  = m_rs[D3DRS_ALPHAREF] & 0xFFu, effAtKey = (effAtFunc << 8u) | effAtRef;
			uint32_t effDepthMask = 0u;
			for (int s = 0; s < 8; ++s)
				if ((pc.samplerMask & (1u << s)) && m_texIsDepth[s] && m_boundTex[s]) effDepthMask |= (1u << s);
			if (effPsBool != m_boundPsBool || effAtKey != m_boundPsAtState || effDepthMask != m_boundPsDepthMask || !m_boundPsMetaCb) {
				if (ID3D11Buffer *imm = GetImmutableMetaCb(effPsBool, effAtFunc, effAtRef, effDepthMask)) {
					if (m_boundPsMetaObj != imm || !m_boundPsMetaCb) { m_ctx->PSSetConstantBuffers(1, 1, &imm); m_boundPsMetaObj = imm; m_boundPsMetaCb = true; }
					m_boundPsBool = effPsBool; m_boundPsAtState = effAtKey; m_boundPsDepthMask = effDepthMask;
				} else if (m_cbPsMeta) {
					if (effPsBool != m_boundPsBool || effAtKey != m_boundPsAtState || effDepthMask != m_boundPsDepthMask) {
						if (m_recordingReplayCl) { AbortReplayCl("cbPsMeta"); return; }
						if (m_preserveReplayActive) InvalidateReplayCl();
						uint32_t meta[4] = { effPsBool, effAtFunc, effAtRef, effDepthMask };
						UpdateCB(m_ctx, m_cbPsMeta, meta, sizeof(meta), isReplay ? &m_curRepMapCnt : nullptr);
						m_boundPsBool = effPsBool; m_boundPsAtState = effAtKey; m_boundPsDepthMask = effDepthMask;
					}
					if (!m_boundPsMetaCb || m_boundPsMetaObj != m_cbPsMeta) {
						m_ctx->PSSetConstantBuffers(1, 1, &m_cbPsMeta); m_boundPsMetaObj = m_cbPsMeta; m_boundPsMetaCb = true;
					}
				}
			}
		}
		if (pc.majorVer < 3u) {
			float fStart = 0.0f, fEnd = 1.0f, fDens = 1.0f;
			memcpy(&fStart, &m_rs[D3DRS_FOGSTART], 4); memcpy(&fEnd, &m_rs[D3DRS_FOGEND], 4); memcpy(&fDens, &m_rs[D3DRS_FOGDENSITY], 4);
			const DWORD ftm = m_rs[D3DRS_FOGTABLEMODE], fvm = m_rs[D3DRS_FOGVERTEXMODE];
			uint32_t mCode = (ftm != 0u) ? ((ftm == D3DFOG_EXP) ? 2u : ((ftm == D3DFOG_EXP2) ? 3u : 1u))
			               : ((!useCustomVs || m_vs->Compiled().wroteFog) ? 4u : ((fvm != 0u) ? ((fvm == D3DFOG_EXP) ? 2u : ((fvm == D3DFOG_EXP2) ? 3u : 1u)) : 0u));
			const float span = fEnd - fStart;
			const float invSpan = (span > 1e-4f) ? (1.0f / span) : ((fEnd > 5.0f) ? 1e6f : 0.0f);
			const bool fogOn = g_cfg.shaderFog && (mCode != 0u) && (m_rs[D3DRS_FOGENABLE] != 0u) && !isRhw && (m_rs[D3DRS_ZENABLE] != 0u) && IsPerspective3DProj(m_proj) && ((mCode != 1u) || (fEnd > 5.0f));
			if (!fogOn) {
				if (!prepSkip && m_cbPsFogOff && m_boundPsFogObj != m_cbPsFogOff) { m_ctx->PSSetConstantBuffers(3, 1, &m_cbPsFogOff); m_boundPsFogObj = m_cbPsFogOff; m_boundPsFogRingFirst = 0xFFFFFFFFu; }
			} else if (cbHit && cbHit->psFogFirst != 0xFFFFFFFFu) {
				static constexpr UINT kFogCnt = 16u; if (m_boundPsFogRingFirst != cbHit->psFogFirst) { m_ctx1->PSSetConstantBuffers1(3, 1, &m_cbRing, &cbHit->psFogFirst, &kFogCnt); m_boundPsFogRingFirst = cbHit->psFogFirst; m_boundPsFogObj = nullptr; }
			} else if (m_cbPsFog) {
				const uint32_t fk[4] = { m_rs[D3DRS_FOGCOLOR], m_rs[D3DRS_FOGSTART], m_rs[D3DRS_FOGEND], (m_rs[D3DRS_FOGDENSITY] & ~7u) | mCode };
				auto bindFallbackFog = [&]() -> bool {
					if (prepSkip) return true;
					if (!m_cbPsFogKeyValid || memcmp(fk, m_boundPsFogKey, sizeof(fk)) != 0) {
						if (m_recordingReplayCl) { AbortReplayCl("cbPsFog"); return false; }
						if (m_preserveReplayActive) InvalidateReplayCl();
						float fg[8]{}; ColorToFloat4(m_rs[D3DRS_FOGCOLOR], fg);
						fg[4] = fEnd; fg[5] = invSpan; fg[6] = fDens; fg[7] = static_cast<float>(mCode);
						UpdateCB(m_ctx, m_cbPsFog, fg, sizeof(fg), isReplay ? &m_curRepMapCnt : nullptr);
						memcpy(m_boundPsFogKey, fk, sizeof(fk)); m_cbPsFogKeyValid = true;
					}
					if (m_boundPsFogObj != m_cbPsFog) { m_ctx->PSSetConstantBuffers(3, 1, &m_cbPsFog); m_boundPsFogObj = m_cbPsFog; m_boundPsFogRingFirst = 0xFFFFFFFFu; }
					return true;
				};
				if (!isReplay && !m_preserveReplayActive) {
					if (m_curPsFogRingFirst == 0xFFFFFFFFu || memcmp(fk, m_ringPsFogKey, sizeof(fk)) != 0) {
						float fg[8]{}; ColorToFloat4(m_rs[D3DRS_FOGCOLOR], fg);
						fg[4] = fEnd; fg[5] = invSpan; fg[6] = fDens; fg[7] = static_cast<float>(mCode);
						uint32_t f0 = 0, fc = 0;
						if (uploadRingStruct(fg, sizeof(fg), f0, fc)) {
							if (cpuSh) { if (!bindFallbackFog()) return; }
							else { m_ctx1->PSSetConstantBuffers1(3, 1, &m_cbRing, &f0, &fc); m_boundPsFogRingFirst = f0; m_boundPsFogObj = nullptr; }
							m_curPsFogRingFirst = f0; memcpy(m_ringPsFogKey, fk, sizeof(fk)); didAllocNewCb = true;
						} else {
							m_curPsFogRingFirst = 0xFFFFFFFFu;
							if (!bindFallbackFog()) return;
						}
					} else if (!cpuSh) {
						static constexpr UINT kFogCnt = 16u; if (m_boundPsFogRingFirst != m_curPsFogRingFirst) { m_ctx1->PSSetConstantBuffers1(3, 1, &m_cbRing, &m_curPsFogRingFirst, &kFogCnt); m_boundPsFogRingFirst = m_curPsFogRingFirst; m_boundPsFogObj = nullptr; }
					} else if (!bindFallbackFog()) { return; }
					if (m_curPsFogRingFirst != 0xFFFFFFFFu) { recCb.psFogFirst = m_curPsFogRingFirst; didRecordCb = true; }
				} else if (!bindFallbackFog()) { return; }
			}
		}
	} else {
		// Select exact fast-path FFP pixel shader (restores hardware [earlydepthstencil], null-PS Z/stencil-only & skips uber-PS).
		ID3D11PixelShader *targetPs = m_shaders.psFfp;
		const bool hasSpec   = (m_rs[D3DRS_SPECULARENABLE] != 0u);
		const uint32_t atFn  = m_rs[D3DRS_ALPHAFUNC] & 0xFu;
		const bool hasAT     = (m_rs[D3DRS_ALPHATESTENABLE] != 0u) && (atFn != D3DCMP_ALWAYS) &&
		                       !(atFn == D3DCMP_GREATEREQUAL && (m_rs[D3DRS_ALPHAREF] & 0xFFu) == 0u);
		const bool noColorWr = !m_hudCapturing && ((m_rs[D3DRS_COLORWRITEENABLE] & 0xFu) == 0u ||
			(m_rs[D3DRS_ALPHABLENDENABLE] != 0u && m_rs[D3DRS_SRCBLEND] == D3DBLEND_ZERO && m_rs[D3DRS_DESTBLEND] == D3DBLEND_ONE &&
			 m_rs[D3DRS_BLENDOP] == D3DBLENDOP_ADD && (!m_rs[D3DRS_SEPARATEALPHABLENDENABLE] ||
			  (m_rs[D3DRS_SRCBLENDALPHA] == D3DBLEND_ZERO && m_rs[D3DRS_DESTBLENDALPHA] == D3DBLEND_ONE && m_rs[D3DRS_BLENDOPALPHA] == D3DBLENDOP_ADD))));
		if (noColorWr && !hasAT) {
			targetPs = nullptr;
		} else if (!prepSkip && !hasSpec && ffpStageCnt <= 1u) {
			auto isDiffOrCur = [](uint32_t a) { return a == D3DTA_DIFFUSE || a == D3DTA_CURRENT; };
			const uint32_t cop0 = m_tss[0][D3DTSS_COLOROP] & 0xFFu;
			const uint32_t cA1  = m_tss[0][D3DTSS_COLORARG1] & 0xFFu;
			const uint32_t cA2  = m_tss[0][D3DTSS_COLORARG2] & 0xFFu;
			const uint32_t aop0 = m_tss[0][D3DTSS_ALPHAOP] & 0xFFu;
			const uint32_t aA1  = m_tss[0][D3DTSS_ALPHAARG1] & 0xFFu;
			const uint32_t aA2  = m_tss[0][D3DTSS_ALPHAARG2] & 0xFFu;
			const bool proj0    = (m_tss[0][D3DTSS_TEXTURETRANSFORMFLAGS] & D3DTTFF_PROJECTED) != 0u;
			if (!hasAT && (ffpStageCnt == 0u ||
			               (!m_boundTex[0] &&
			                (cop0 == D3DTOP_MODULATE || cop0 == D3DTOP_SELECTARG1) && (cA1 == D3DTA_TEXTURE || isDiffOrCur(cA1)) &&
			                (aop0 <= 1u || ((aop0 == D3DTOP_MODULATE || aop0 == D3DTOP_SELECTARG1) && (aA1 == D3DTA_TEXTURE || isDiffOrCur(aA1))))))) {
				if (m_shaders.psFfpColorNoAT) targetPs = m_shaders.psFfpColorNoAT;
			} else if (ffpStageCnt == 1u && m_boundTex[0] != nullptr && !proj0) {
				const bool cMod = (cop0 == D3DTOP_MODULATE) &&
				                  ((cA1 == D3DTA_TEXTURE && isDiffOrCur(cA2)) || (cA2 == D3DTA_TEXTURE && isDiffOrCur(cA1)));
				const bool aMod = (aop0 == D3DTOP_MODULATE) &&
				                  ((aA1 == D3DTA_TEXTURE && isDiffOrCur(aA2)) || (aA2 == D3DTA_TEXTURE && isDiffOrCur(aA1)));
				if (cMod && aMod) {
					targetPs = hasAT
						? (m_shaders.psFfpTexModAT   ? m_shaders.psFfpTexModAT   : m_shaders.psFfp)
						: (m_shaders.psFfpTexModNoAT ? m_shaders.psFfpTexModNoAT : m_shaders.psFfp);
				} else if (!hasAT) {
					const bool cTex = (cop0 == D3DTOP_SELECTARG1 && cA1 == D3DTA_TEXTURE) ||
					                  (cop0 == D3DTOP_SELECTARG2 && cA2 == D3DTA_TEXTURE);
					const bool aTex = (aop0 == D3DTOP_SELECTARG1 && aA1 == D3DTA_TEXTURE) ||
					                  (aop0 == D3DTOP_SELECTARG2 && aA2 == D3DTA_TEXTURE);
					if (cTex && aTex && m_shaders.psFfpTexOnlyNoAT)
						targetPs = m_shaders.psFfpTexOnlyNoAT;
				}
			}
		}
		if (targetPs != m_boundPs) { if (!prepSkip) m_ctx->PSSetShader(targetPs, nullptr, 0); m_boundPs = targetPs; }
		if (targetPs != nullptr) {
			if (!m_boundPsIsFfp) { m_boundPsIsFfp = true; m_boundCustomPsObj = nullptr; m_boundFfpPsCb = false; m_dirtyFlags |= 0x0008u; }
			const bool hudForceOpaque = m_hudCapturing && (!m_rs[D3DRS_ALPHABLENDENABLE] ||
				(m_rs[D3DRS_SRCBLEND] == D3DBLEND_ONE && m_rs[D3DRS_DESTBLEND] == D3DBLEND_ZERO && m_rs[D3DRS_BLENDOP] == D3DBLENDOP_ADD));
			if (hudForceOpaque != m_boundPsHudForceOpaque) m_dirtyFlags |= 0x0008u;
			if ((m_dirtyFlags & 0x0008u) || !m_boundFfpPsCb) {
			if (cbHit && cbHit->psCount > 0u && !hudForceOpaque) {
				if (m_boundPsRingFirst != cbHit->psFirst || m_boundPsRingCount != cbHit->psCount) {
					m_ctx1->PSSetConstantBuffers1(0, 1, &m_cbRing, &cbHit->psFirst, &cbHit->psCount);
					m_boundPsRingFirst = cbHit->psFirst;
					m_boundPsRingCount = cbHit->psCount;
				}
				m_boundFfpPsCb          = true;
				m_boundPsHudForceOpaque = hudForceOpaque;
			} else {
				if (m_recordingReplayCl) { AbortReplayCl("cbPsFfp"); return; }
				PsFfpCB pcb{};
				ColorToFloat4(m_rs[D3DRS_FOGCOLOR], pcb.fogColor);
				ColorToFloat4(m_rs[D3DRS_TEXTUREFACTOR], pcb.texFactor);
				uint32_t texMask = 0, projMask = 0;
				for (uint32_t s = 0; s < ffpStageCnt; ++s) {
					const uint32_t cop = m_tss[s][D3DTSS_COLOROP] & 0xFFu;
					if (m_boundTex[s]) texMask |= (1u << s);
					const uint32_t ttf = m_tss[s][D3DTSS_TEXTURETRANSFORMFLAGS];
					if (ttf & D3DTTFF_PROJECTED)
						projMask |= ((ttf & 7u) << (s * 4u));
					pcb.stageColorOp[s] = cop | ((m_tss[s][D3DTSS_COLORARG1] & 0xFFu) << 8) |
						((m_tss[s][D3DTSS_COLORARG2] & 0xFFu) << 16) | ((m_tss[s][D3DTSS_COLORARG0] & 0xFFu) << 24);
					pcb.stageAlphaOp[s] = (m_tss[s][D3DTSS_ALPHAOP] & 0xFFu) | ((m_tss[s][D3DTSS_ALPHAARG1] & 0xFFu) << 8) |
						((m_tss[s][D3DTSS_ALPHAARG2] & 0xFFu) << 16) | ((m_tss[s][D3DTSS_ALPHAARG0] & 0xFFu) << 24);
					pcb.stageConst[s] = m_tss[s][D3DTSS_CONSTANT];
				}
				uint32_t pf = 0;
				if (hasAT) pf |= 1u;
				pf |= ((m_rs[D3DRS_ALPHAFUNC] & 0xFu) << 1);
				if (m_rs[D3DRS_FOGENABLE] && !isRhw) pf |= (1u << 5);
				if (hasSpec)                         pf |= (1u << 6);
				if (hudForceOpaque)                  pf |= 128u;
				pf |= (ffpStageCnt << 8) | (texMask << 12);
				pcb.flags[0] = pf;
				pcb.flags[1] = m_rs[D3DRS_ALPHAREF] & 0xFFu;
				pcb.flags[2] = projMask;
				uint32_t firstC = 0, cntC = 0;
				if (uploadRingStruct(&pcb, static_cast<uint32_t>(sizeof(pcb)), firstC, cntC)) {
					if (cpuSh) {
						if (!prepSkip) { UpdateCB(m_ctx, m_cbPsFfp, &pcb, sizeof(pcb), nullptr); if (!m_boundFfpPsCb || m_boundPsRingCount != 0u) m_ctx->PSSetConstantBuffers(0, 1, &m_cbPsFfp); }
						m_boundPsRingFirst = 0xFFFFFFFFu; m_boundPsRingCount = 0u;
					} else {
						m_ctx1->PSSetConstantBuffers1(0, 1, &m_cbRing, &firstC, &cntC);
						m_boundPsRingFirst = firstC; m_boundPsRingCount = cntC;
					}
					m_curFfpPsRingFirst = firstC; m_curFfpPsRingCount = cntC; didAllocNewCb = true;
				} else if (!prepSkip) {
					UpdateCB(m_ctx, m_cbPsFfp, &pcb, sizeof(pcb), isReplay ? &m_curRepMapCnt : nullptr);
					m_ctx->PSSetConstantBuffers(0, 1, &m_cbPsFfp); m_boundPsRingFirst = 0xFFFFFFFFu; m_boundPsRingCount = 0u;
					if (!isReplay && !m_preserveReplayActive) { m_curFfpPsRingFirst = 0xFFFFFFFFu; m_curFfpPsRingCount = 0u; }
				}
				m_boundFfpPsCb = true; m_boundPsHudForceOpaque = hudForceOpaque;
			}
			m_dirtyFlags &= ~0x0008u;
		}
			if (!isReplay && !m_preserveReplayActive && m_curFfpPsRingCount > 0u) { recCb.psFirst = m_curFfpPsRingFirst; recCb.psCount = m_curFfpPsRingCount; didRecordCb = true; }
		}
	}

	if (!isReplay && !m_preserveReplayActive && m_cbReplayValid && (didAllocNewCb || didRecordCb))
		m_cbReplayCache.push_back(recCb);
	if (prepSkip) return;

	if (m_dirtySmpMask) {
		uint8_t mask = m_dirtySmpMask; m_dirtySmpMask = 0; int firstDiff = -1, lastDiff = -1;
		for (uint32_t s = 0; s < 8u && mask; ++s) {
			if ((mask & (1u << s)) == 0u) continue;
			mask &= static_cast<uint8_t>(~(1u << s));
			ID3D11SamplerState *smp = GetSamplerState(s);
			if (smp != m_boundSmp[s]) { m_boundSmp[s] = smp; if (firstDiff < 0) firstDiff = static_cast<int>(s); lastDiff = static_cast<int>(s); }
		}
		if (firstDiff >= 0) m_ctx->PSSetSamplers(static_cast<UINT>(firstDiff), static_cast<UINT>(lastDiff - firstDiff + 1), &m_boundSmp[firstDiff]);
	}
	if (m_dirtyFlags & 0x0080u) {
		ID3D11BlendState *bs = GetBlendState();
		if (bs != m_boundBs || m_rs[D3DRS_BLENDFACTOR] != m_boundBlendFac) {
			float bf[4];
			ColorToFloat4(m_rs[D3DRS_BLENDFACTOR], bf);
			m_ctx->OMSetBlendState(bs, bf, 0xFFFFFFFFu);
			m_boundBs = bs;
			m_boundBlendFac = m_rs[D3DRS_BLENDFACTOR];
		}
		m_dirtyFlags &= ~0x0080u;
	}
	if (m_dirtyFlags & 0x0200u) {
		ID3D11DepthStencilState *ds = GetDepthStencilState();
		if (ds != m_boundDs || m_rs[D3DRS_STENCILREF] != m_boundStencilRef) {
			m_ctx->OMSetDepthStencilState(ds, m_rs[D3DRS_STENCILREF]);
			m_boundDs = ds;
			m_boundStencilRef = m_rs[D3DRS_STENCILREF];
		}
		m_dirtyFlags &= ~0x0200u;
	}
	if (m_dirtyFlags & 0x0400u) {
		ID3D11RasterizerState *rs = GetRasterizerState();
		if (rs != m_boundRs) {
			m_ctx->RSSetState(rs);
			m_boundRs = rs;
		}
		m_dirtyFlags &= ~0x0400u;
	}
	if (m_dummyVb && !m_boundDummyVb) {
		ID3D11Buffer *dvbs[2] = { m_dummyVb, m_dummyVb };
		const UINT dStr[2] = { 0u, 0u }, dOff[2] = { 0u, 0u };
		m_ctx->IASetVertexBuffers(4, 2, dvbs, dStr, dOff);
		m_boundDummyVb = true;
	}
}

namespace {
uint32_t RectToTileMaskBind(float minX, float maxX, float minY, float maxY, float fw, float fh)
{
	minX = (std::max)(0.0f, minX - 2.0f);
	maxX = (std::min)(fw,   maxX + 2.0f);
	minY = (std::max)(0.0f, minY - 2.0f);
	maxY = (std::min)(fh,   maxY + 2.0f);
	if (maxX <= minX || maxY <= minY) return 0u;
	const uint32_t c0 = (std::min)(7u, static_cast<uint32_t>((minX * 8.0f) / fw));
	const uint32_t c1 = (std::min)(7u, static_cast<uint32_t>(((std::max)(0.0f, maxX - 1e-4f) * 8.0f) / fw));
	const uint32_t r0 = (std::min)(3u, static_cast<uint32_t>((minY * 4.0f) / fh));
	const uint32_t r1 = (std::min)(3u, static_cast<uint32_t>(((std::max)(0.0f, maxY - 1e-4f) * 4.0f) / fh));
	const uint32_t rowBits = ((1u << (c1 - c0 + 1u)) - 1u) << c0;
	uint32_t mask = 0u;
	for (uint32_t r = r0; r <= r1; ++r) mask |= (rowBits << (r * 8u));
	return mask;
}
} // namespace

uint32_t D3D11Executor::ComputeRhwTileMask(const void *verts, uint32_t vertCount, uint32_t stride,
                                           D3DPRIMITIVETYPE pt, bool isRhw, uint32_t rtW, uint32_t rtH)
{
	if (!isRhw || !verts || stride < 8u || rtW == 0u || rtH == 0u) return 0xFFFFFFFFu;
	if (vertCount == 0u) return 0u;
	const auto *base = static_cast<const uint8_t *>(verts);
	const float fw = static_cast<float>(rtW), fh = static_cast<float>(rtH);
	if (pt == D3DPT_TRIANGLELIST && vertCount >= 3u) {
		uint32_t mask = 0u;
		const uint32_t tris = vertCount / 3u;
		for (uint32_t t = 0u; t < tris; ++t) {
			float p0[2], p1[2], p2[2];
			memcpy(p0, base + static_cast<size_t>(t * 3u + 0u) * stride, 8u);
			memcpy(p1, base + static_cast<size_t>(t * 3u + 1u) * stride, 8u);
			memcpy(p2, base + static_cast<size_t>(t * 3u + 2u) * stride, 8u);
			if (!isfinite(p0[0]) || !isfinite(p0[1]) || !isfinite(p1[0]) || !isfinite(p1[1]) ||
			    !isfinite(p2[0]) || !isfinite(p2[1])) return 0xFFFFFFFFu;
			mask |= RectToTileMaskBind((std::min)(p0[0], (std::min)(p1[0], p2[0])),
			                           (std::max)(p0[0], (std::max)(p1[0], p2[0])),
			                           (std::min)(p0[1], (std::min)(p1[1], p2[1])),
			                           (std::max)(p0[1], (std::max)(p1[1], p2[1])), fw, fh);
			if (mask == 0xFFFFFFFFu) return mask;
		}
		return mask;
	}
	float minX = 1e30f, maxX = -1e30f, minY = 1e30f, maxY = -1e30f;
	for (uint32_t i = 0u; i < vertCount; ++i) {
		float xy[2];
		memcpy(xy, base + static_cast<size_t>(i) * stride, 8u);
		if (!isfinite(xy[0]) || !isfinite(xy[1])) return 0xFFFFFFFFu;
		if (xy[0] < minX) minX = xy[0];
		if (xy[0] > maxX) maxX = xy[0];
		if (xy[1] < minY) minY = xy[1];
		if (xy[1] > maxY) maxY = xy[1];
	}
	return RectToTileMaskBind(minX, maxX, minY, maxY, fw, fh);
}

uint32_t D3D11Executor::ComputeRhwIndexedTileMask(const void *verts, uint32_t vertBytes, uint32_t stride,
                                                  uint32_t minV, uint32_t numV, const void *idxs, uint32_t idxBytes,
                                                  DXGI_FORMAT idxFmt, D3DPRIMITIVETYPE pt, uint32_t primCount,
                                                  bool isRhw, uint32_t rtW, uint32_t rtH)
{
	if (!isRhw || !verts || stride < 8u || rtW == 0u || rtH == 0u) return 0xFFFFFFFFu;
	const uint32_t vCount = (std::min)(numV, vertBytes / stride);
	if (vCount == 0u || primCount == 0u) return 0u;
	const auto *vbase = static_cast<const uint8_t *>(verts);
	const float fw = static_cast<float>(rtW), fh = static_cast<float>(rtH);
	const uint32_t elemSz = (idxFmt == DXGI_FORMAT_R32_UINT) ? 4u : 2u;
	if (pt == D3DPT_TRIANGLELIST && idxs && static_cast<uint64_t>(primCount) * 3ull * elemSz <= idxBytes) {
		const auto *ibase = static_cast<const uint8_t *>(idxs);
		auto readIdx = [&](uint32_t k) -> uint32_t {
			if (elemSz == 2u) { uint16_t v = 0; memcpy(&v, ibase + static_cast<size_t>(k) * 2u, 2u); return v; }
			uint32_t v = 0; memcpy(&v, ibase + static_cast<size_t>(k) * 4u, 4u); return v;
		};
		uint32_t mask = 0u;
		for (uint32_t t = 0u; t < primCount; ++t) {
			const uint32_t i0 = readIdx(t * 3u + 0u), i1 = readIdx(t * 3u + 1u), i2 = readIdx(t * 3u + 2u);
			if (i0 < minV || i1 < minV || i2 < minV ||
			    (i0 - minV) >= vCount || (i1 - minV) >= vCount || (i2 - minV) >= vCount)
				return 0xFFFFFFFFu;
			float p0[2], p1[2], p2[2];
			memcpy(p0, vbase + static_cast<size_t>(i0 - minV) * stride, 8u);
			memcpy(p1, vbase + static_cast<size_t>(i1 - minV) * stride, 8u);
			memcpy(p2, vbase + static_cast<size_t>(i2 - minV) * stride, 8u);
			if (!isfinite(p0[0]) || !isfinite(p0[1]) || !isfinite(p1[0]) || !isfinite(p1[1]) ||
			    !isfinite(p2[0]) || !isfinite(p2[1])) return 0xFFFFFFFFu;
			mask |= RectToTileMaskBind((std::min)(p0[0], (std::min)(p1[0], p2[0])),
			                           (std::max)(p0[0], (std::max)(p1[0], p2[0])),
			                           (std::min)(p0[1], (std::min)(p1[1], p2[1])),
			                           (std::max)(p0[1], (std::max)(p1[1], p2[1])), fw, fh);
			if (mask == 0xFFFFFFFFu) return mask;
		}
		return mask;
	}
	return ComputeRhwTileMask(verts, vCount, stride, D3DPT_TRIANGLESTRIP, true, rtW, rtH);
}

} // namespace mc::gfx
