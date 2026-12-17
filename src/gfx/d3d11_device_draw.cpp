// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_device9.h"
#include "../input/camera_1000hz.h"
#include "../core/debug_diag.h"
#include "../core/gta_addrs.h"
#include "../core/log.h"

#include <math.h>
#include <string.h>
#include <vector>

namespace mc::gfx {

namespace {

uint32_t VertCountForPrims(D3DPRIMITIVETYPE pt, UINT primCnt)
{
	switch (pt) {
	case D3DPT_POINTLIST:     return primCnt;
	case D3DPT_LINELIST:      return primCnt * 2u;
	case D3DPT_LINESTRIP:     return primCnt + 1u;
	case D3DPT_TRIANGLELIST:  return primCnt * 3u;
	case D3DPT_TRIANGLESTRIP: return primCnt + 2u;
	case D3DPT_TRIANGLEFAN:   return primCnt + 2u;
	default:                  return 0;
	}
}

} // namespace

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::DrawPrimitive(D3DPRIMITIVETYPE pt, UINT startV, UINT primCnt)
{
	if (primCnt == 0) return D3D_OK;
	FlushRetainedIfPending();
	if (m_dirtyProxyDev) RestoreProxyTex0IfDirty();
	ApiLockGuard lock(&m_apiLock);
	if (m_hasAsyncUploads.load(std::memory_order_relaxed)) DrainAsyncUploads();
	if ((m_vs && m_vsDirtyLo < m_vsDirtyHi) || (m_ps && m_psDirtyLo < m_psDirtyHi)) FlushDirtyShaderConsts();
	if (m_worldCmdDirty) FlushWorldTransformCmd();
	if (m_viewProjDirty) RecordLast3DViewIfPerspective();
	CheckOffscreenDrawHazard(true, false);
	MarkRtWritten(m_curRT); if (m_rs[D3DRS_ZWRITEENABLE] || m_rs[D3DRS_STENCILENABLE]) MarkDsWritten(m_curDS);
	++m_curStats.passthrough;
	if (IsSimDumpActive()) {
		UINT tw = 0, th = 0, tfmt = 0;
		if (m_tex[0] && m_tex[0]->GetType() == D3DRTYPE_TEXTURE) {
			auto *t = static_cast<D11Texture9 *>(m_tex[0]);
			tw = t->Width(); th = t->Height(); tfmt = static_cast<UINT>(t->Format());
		}
		DebugDumpLine("  SIM DrawPrim pt=%u startV=%u prim=%u vb0=%p(s=%u,o=%u) tex0=%ux%u(0x%X)",
		              static_cast<unsigned>(pt), startV, primCnt, static_cast<void *>(m_vb[0]),
		              m_vbStride[0], m_vbOff[0], tw, th, tfmt);
	}
	if (Cmd().ArenaBytes() > (32u * 1024u * 1024u)) FlushArenaIfNearFull(0u);
	auto &cmd = Cmd();
	if (m_dynVbMask) {
		const uint64_t fid  = CurrentFrameId();
		const uint32_t vCnt = VertCountForPrims(pt, primCnt);
		for (int s = 0; s < 4; ++s) {
			if ((m_dynVbMask & (1u << s)) == 0u || !m_vb[s]) continue;
			uint32_t needStart = 0, needEnd = 0;
			if (m_vbStride[s] > 0 && vCnt > 0) {
				const uint64_t startB = static_cast<uint64_t>(m_vbOff[s]) +
				                        static_cast<uint64_t>(startV) * m_vbStride[s];
				const uint64_t endB   = startB + static_cast<uint64_t>(vCnt) * m_vbStride[s];
				needStart = (startB < m_vb[s]->Desc().Size) ? static_cast<uint32_t>(startB) : 0u;
				needEnd   = (endB   < m_vb[s]->Desc().Size) ? static_cast<uint32_t>(endB)   : m_vb[s]->Desc().Size;
			}
			m_vb[s]->FlushForDraw(cmd, fid, needStart, needEnd);
		}
	}
	cmd.Emit(CmdOp::DrawPrim, CmdDrawPrim{ pt, startV, primCnt });
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::DrawIndexedPrimitive(D3DPRIMITIVETYPE pt, INT baseV, UINT minV, UINT numV,
                                                                  UINT startI, UINT primCnt)
{
	if (primCnt == 0) return D3D_OK;
	// Opaque 3D draws on mainRT commute with pending SolidOpaque/AlphaCutout Retained batches via hardware Z-buffer;
	// avoiding unnecessary flushes keeps all 500+ buildings in a single Hi-Z Super-Bucket batch instead of ~90 fragments.
	const bool isOpaqueMain3D = (m_curRT == m_mainColor) &&
	                            (m_rs[D3DRS_ALPHABLENDENABLE] == 0) &&
	                            (m_rs[D3DRS_ZENABLE] != 0) &&
	                            (m_rs[D3DRS_ZWRITEENABLE] != 0) &&
	                            (m_rs[D3DRS_STENCILENABLE] == 0) &&
	                            ((m_rs[D3DRS_COLORWRITEENABLE] & 0xFu) == 0xFu);
	if (isOpaqueMain3D) FlushRetainedIfTransparent();
	else FlushRetainedIfPending();
	if (m_dirtyProxyDev) RestoreProxyTex0IfDirty();
	ApiLockGuard lock(&m_apiLock);
	if (m_hasAsyncUploads.load(std::memory_order_relaxed)) DrainAsyncUploads();
	if ((m_vs && m_vsDirtyLo < m_vsDirtyHi) || (m_ps && m_psDirtyLo < m_psDirtyHi)) FlushDirtyShaderConsts();
	if (m_worldCmdDirty) FlushWorldTransformCmd();
	if (m_viewProjDirty) RecordLast3DViewIfPerspective();
	CheckOffscreenDrawHazard(true, true);
	MarkRtWritten(m_curRT); if (m_rs[D3DRS_ZWRITEENABLE] || m_rs[D3DRS_STENCILENABLE]) MarkDsWritten(m_curDS);
	++m_curStats.passthrough;
	if (IsSimDumpActive()) {
		UINT tw = 0, th = 0, tfmt = 0;
		if (m_tex[0] && m_tex[0]->GetType() == D3DRTYPE_TEXTURE) {
			auto *t = static_cast<D11Texture9 *>(m_tex[0]);
			tw = t->Width(); th = t->Height(); tfmt = static_cast<UINT>(t->Format());
		}
		DebugDumpLine("  SIM DrawIdx pt=%u baseV=%d minV=%u numV=%u startI=%u prim=%u vb0=%p(s=%u,o=%u) ib=%p tex0=%ux%u(0x%X)",
		              static_cast<unsigned>(pt), baseV, minV, numV, startI, primCnt,
		              static_cast<void *>(m_vb[0]), m_vbStride[0], m_vbOff[0],
		              static_cast<void *>(m_ib), tw, th, tfmt);
		if (m_vb[0] && m_vbStride[0] == 28u && m_vb[0]->CpuData() && baseV >= 0 &&
		    static_cast<size_t>(baseV) * 28u + 56u <= m_vb[0]->Desc().Size) {
			struct V28 { float x, y, z, rhw; uint32_t col; float u, v; };
			const auto *v = reinterpret_cast<const V28 *>(m_vb[0]->CpuData() + static_cast<size_t>(baseV) * 28u);
			DebugDumpLine("    V0=(%.1f,%.1f,%.3f,%.3f col=0x%08X uv=%.3f,%.3f) V1=(%.1f,%.1f,%.3f,%.3f col=0x%08X uv=%.3f,%.3f)",
			              v[0].x, v[0].y, v[0].z, v[0].rhw, v[0].col, v[0].u, v[0].v,
			              v[1].x, v[1].y, v[1].z, v[1].rhw, v[1].col, v[1].u, v[1].v);
		}
		if (m_ib && m_ib->CpuData() && m_ib->DxgiFormat() == DXGI_FORMAT_R16_UINT &&
		    (startI + 6u) * 2u <= m_ib->Desc().Size) {
			const auto *idx = reinterpret_cast<const uint16_t *>(m_ib->CpuData()) + startI;
			DebugDumpLine("    I0..5=[%u,%u,%u,%u,%u,%u]", idx[0], idx[1], idx[2], idx[3], idx[4], idx[5]);
		}
	}
	if (Cmd().ArenaBytes() > (32u * 1024u * 1024u)) FlushArenaIfNearFull(0u);
	auto &cmd = Cmd();
	if (m_dynVbMask) {
		const uint64_t fid = CurrentFrameId();
		for (int s = 0; s < 4; ++s) {
			if ((m_dynVbMask & (1u << s)) == 0u || !m_vb[s]) continue;
			uint32_t needStart = 0, needEnd = 0;
			if (m_vbStride[s] > 0 && numV > 0) {
				const int64_t loV = static_cast<int64_t>(baseV) + static_cast<int64_t>(minV);
				const int64_t hiV = loV + static_cast<int64_t>(numV);
				if (hiV > 0) {
					const uint64_t startB = static_cast<uint64_t>(m_vbOff[s]) +
					                        static_cast<uint64_t>(loV > 0 ? loV : 0) * m_vbStride[s];
					const uint64_t endB   = static_cast<uint64_t>(m_vbOff[s]) +
					                        static_cast<uint64_t>(hiV) * m_vbStride[s];
					needStart = (startB < m_vb[s]->Desc().Size) ? static_cast<uint32_t>(startB) : 0u;
					needEnd   = (endB   < m_vb[s]->Desc().Size) ? static_cast<uint32_t>(endB)   : m_vb[s]->Desc().Size;
				}
			}
			m_vb[s]->FlushForDraw(cmd, fid, needStart, needEnd);
		}
	}
	if (m_ib && m_ib->IsDynamic()) {
		const uint64_t fid       = CurrentFrameId();
		const uint32_t elemSz    = (m_ib->DxgiFormat() == DXGI_FORMAT_R32_UINT) ? 4u : 2u;
		const uint64_t startB    = static_cast<uint64_t>(startI) * elemSz;
		const uint64_t endB      = (static_cast<uint64_t>(startI) + VertCountForPrims(pt, primCnt)) * elemSz;
		const uint32_t needStart = (startB < m_ib->Desc().Size) ? static_cast<uint32_t>(startB) : 0u;
		const uint32_t needEnd   = (endB   < m_ib->Desc().Size) ? static_cast<uint32_t>(endB)   : m_ib->Desc().Size;
		m_ib->FlushForDraw(cmd, fid, needStart, needEnd);
	}
	uint32_t fanOff = FrameCmdBuffer::kInvalidArenaOff;
	uint32_t fanBytes = 0;
	if (pt == D3DPT_TRIANGLEFAN && m_ib && m_ib->CpuData()) {
		const bool is32 = (m_ib->DxgiFormat() == DXGI_FORMAT_R32_UINT);
		const uint32_t elemSz = is32 ? 4u : 2u;
		const uint32_t needSrc = (startI + primCnt + 2u) * elemSz;
		if (needSrc <= m_ib->Desc().Size) {
			if (is32) {
				const auto *src = reinterpret_cast<const uint32_t *>(m_ib->CpuData()) + startI;
				uint32_t stackTri[512 * 3];
				std::vector<uint32_t> heapTri;
				uint32_t *tri = stackTri;
				if (primCnt > 512u) { heapTri.resize(primCnt * 3u); tri = heapTri.data(); }
				for (UINT t = 0; t < primCnt; ++t) {
					tri[t * 3 + 0] = src[0]; tri[t * 3 + 1] = src[t + 1]; tri[t * 3 + 2] = src[t + 2];
				}
				fanBytes = primCnt * 12u;
				fanOff   = cmd.AllocArena(tri, fanBytes);
			} else {
				const auto *src = reinterpret_cast<const uint16_t *>(m_ib->CpuData()) + startI;
				uint16_t stackTri[512 * 3];
				std::vector<uint16_t> heapTri;
				uint16_t *tri = stackTri;
				if (primCnt > 512u) { heapTri.resize(primCnt * 3u); tri = heapTri.data(); }
				for (UINT t = 0; t < primCnt; ++t) {
					tri[t * 3 + 0] = src[0]; tri[t * 3 + 1] = src[t + 1]; tri[t * 3 + 2] = src[t + 2];
				}
				fanBytes = primCnt * 6u;
				fanOff   = cmd.AllocArena(tri, fanBytes);
			}
		}
	}
	cmd.Emit(CmdOp::DrawIndexed, CmdDrawIndexed{ pt, baseV, minV, numV, startI, primCnt, fanOff, fanBytes });
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::DrawPrimitiveUP(D3DPRIMITIVETYPE pt, UINT primCnt,
                                                             CONST void *vData, UINT stride)
{
	if (primCnt == 0 || !vData || stride == 0) return D3D_OK;
	FlushRetainedIfPending();
	if (m_dirtyProxyDev) RestoreProxyTex0IfDirty();
	ApiLockGuard lock(&m_apiLock);
	if (m_hasAsyncUploads.load(std::memory_order_relaxed)) DrainAsyncUploads();
	if ((m_vs && m_vsDirtyLo < m_vsDirtyHi) || (m_ps && m_psDirtyLo < m_psDirtyHi)) FlushDirtyShaderConsts();
	if (m_worldCmdDirty) FlushWorldTransformCmd();
	if (m_viewProjDirty) RecordLast3DViewIfPerspective();
	CheckOffscreenDrawHazard(false, false);
	MarkRtWritten(m_curRT); if (m_rs[D3DRS_ZWRITEENABLE] || m_rs[D3DRS_STENCILENABLE]) MarkDsWritten(m_curDS);
	const uint32_t vBytes = VertCountForPrims(pt, primCnt) * stride;
	if (vBytes == 0) return D3D_OK;
	if (Cmd().ArenaBytes() + vBytes > (32u * 1024u * 1024u)) FlushArenaIfNearFull(vBytes);
	auto &cmd = Cmd();
	const uint32_t vOff = cmd.AllocArena(vData, vBytes);
	if (vOff == FrameCmdBuffer::kInvalidArenaOff) return D3D_OK;
	++m_curStats.passthrough;
	cmd.Emit(CmdOp::DrawUP, CmdDrawUP{ pt, primCnt, vOff, vBytes, stride });
	// Preserve m_vb[0] in CPU/executor state so RenderWare's CPU stream cache (d3d92drend.c)
	// is never desynchronized when mods or overlays call DrawPrimitiveUP without a StateBlock.
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::DrawIndexedPrimitiveUP(D3DPRIMITIVETYPE pt, UINT minV, UINT numV,
                                                                    UINT primCnt, CONST void *iData, D3DFORMAT iFmt,
                                                                    CONST void *vData, UINT stride)
{
	if (primCnt == 0 || numV == 0 || !iData || !vData || stride == 0) return D3D_OK;
	FlushRetainedIfPending();
	if (m_dirtyProxyDev) RestoreProxyTex0IfDirty();
	ApiLockGuard lock(&m_apiLock);
	if (m_hasAsyncUploads.load(std::memory_order_relaxed)) DrainAsyncUploads();
	if ((m_vs && m_vsDirtyLo < m_vsDirtyHi) || (m_ps && m_psDirtyLo < m_psDirtyHi)) FlushDirtyShaderConsts();
	if (m_worldCmdDirty) FlushWorldTransformCmd();
	if (m_viewProjDirty) RecordLast3DViewIfPerspective();
	CheckOffscreenDrawHazard(false, false);
	MarkRtWritten(m_curRT); if (m_rs[D3DRS_ZWRITEENABLE] || m_rs[D3DRS_STENCILENABLE]) MarkDsWritten(m_curDS);
	const DXGI_FORMAT fmt = (iFmt == D3DFMT_INDEX32) ? DXGI_FORMAT_R32_UINT : DXGI_FORMAT_R16_UINT;
	const uint32_t iBytes = VertCountForPrims(pt, primCnt) * ((fmt == DXGI_FORMAT_R32_UINT) ? 4u : 2u);
	const uint32_t vBytes = numV * stride;
	if (iBytes == 0 || vBytes == 0) return D3D_OK;
	if (Cmd().ArenaBytes() + iBytes + vBytes > (32u * 1024u * 1024u)) FlushArenaIfNearFull(iBytes + vBytes);
	auto &cmd = Cmd();
	const uint32_t iOff = cmd.AllocArena(iData, iBytes);
	// D3D9 spec: vData points to vertex 0, indices reference [minV .. minV + numV - 1].
	const uint8_t *vSlice = static_cast<const uint8_t *>(vData) + static_cast<size_t>(minV) * stride;
	const uint32_t vOff = cmd.AllocArena(vSlice, vBytes);
	if (iOff == FrameCmdBuffer::kInvalidArenaOff || vOff == FrameCmdBuffer::kInvalidArenaOff)
		return D3D_OK;
	++m_curStats.passthrough;
	CmdDrawIndexedUP c{};
	c.primType       = pt;
	c.minVertexIndex = minV;
	c.numVertices    = numV;
	c.primCount      = primCnt;
	c.idxArenaOff    = iOff;
	c.idxBytes       = iBytes;
	c.idxFmt         = fmt;
	c.vertArenaOff   = vOff;
	c.vertBytes      = vBytes;
	c.stride         = stride;
	cmd.Emit(CmdOp::DrawIndexedUP, c);
	// Preserve m_vb[0] and m_ib so RenderWare's CPU cache (CurrentVertexBuffer / IndexBuffer2D
	// used by CFont::RenderFontBuffer for ESC menu & HUD) is never silently invalidated.
	return D3D_OK;
}

bool ProxyD3D11Device9::GetLast3DEyePos(float outEye[3])
{
	const D3DMATRIX &v = m_hasLast3DView ? m_last3DView : m_view;
	outEye[0] = -(v._41 * v._11 + v._42 * v._12 + v._43 * v._13);
	outEye[1] = -(v._41 * v._21 + v._42 * v._22 + v._43 * v._23);
	outEye[2] = -(v._41 * v._31 + v._42 * v._32 + v._43 * v._33);
	return m_hasLast3DView;
}

uint32_t ProxyD3D11Device9::SubmitWorldTextBatch(const WorldTextAnchor *items, uint32_t count)
{
	if (!items || count == 0) return UINT32_MAX;
	FlushRetainedIfPending();
	if (!m_hasLast3DView) return UINT32_MAX;
	MarkRtWritten(m_curRT); if (m_rs[D3DRS_ZWRITEENABLE] || m_rs[D3DRS_STENCILENABLE]) MarkDsWritten(m_curDS);
	auto &cmd = Cmd();
	const uint32_t bytes = count * static_cast<uint32_t>(sizeof(WorldTextAnchor));
	const uint32_t off   = cmd.AllocArena(items, bytes);
	if (off == FrameCmdBuffer::kInvalidArenaOff) return UINT32_MAX;
	m_curStats.worldText += count;
	CmdWorldTextBatch c{};
	c.view           = m_last3DView;
	c.proj           = m_last3DProj;
	c.anchorArenaOff = off;
	c.anchorCount    = count;
	cmd.Emit(CmdOp::WorldTextBatch, c);
	const uint32_t sliceIdx = static_cast<uint32_t>(m_worldTextArenaSlices.size());
	m_worldTextArenaSlices.push_back({ cmd.FrameSeq(), off, count });
	return sliceIdx;
}

WorldTextAnchor *ProxyD3D11Device9::GetSubmittedWorldTextSlice(uint32_t sliceIdx, uint32_t &outCount)
{
	outCount = 0u;
	if (!m_curCmd || sliceIdx >= m_worldTextArenaSlices.size()) return nullptr;
	const auto &s = m_worldTextArenaSlices[sliceIdx];
	if (s.count == 0u || s.cmdSeq != m_curCmd->FrameSeq()) return nullptr;
	const size_t arenaSz = m_curCmd->ArenaBytes();
	const size_t bytes   = static_cast<size_t>(s.count) * sizeof(WorldTextAnchor);
	if (s.off > arenaSz || bytes > arenaSz - s.off) return nullptr;
	const uint8_t *p = m_curCmd->ArenaPtr(s.off);
	if (!p) return nullptr;
	outCount = s.count;
	return reinterpret_cast<WorldTextAnchor *>(const_cast<uint8_t *>(p));
}

void ProxyD3D11Device9::SubmitWorld2DAnchors(const D3DMATRIX &simView, const D3DMATRIX &simProj,
                                             uint32_t vpW, uint32_t vpH,
                                             const World2DAnchor *anchors, uint32_t count)
{
	if (!anchors || count == 0u) return;
	if (count > kMaxWorld2DAnchors) count = kMaxWorld2DAnchors;
	auto &cmd = Cmd();
	const uint32_t bytes = count * static_cast<uint32_t>(sizeof(World2DAnchor));
	const uint32_t off   = cmd.AllocArena(anchors, bytes);
	if (off == FrameCmdBuffer::kInvalidArenaOff) return;
	CmdWorld2DAnchors c{};
	c.simView        = simView;
	c.simProj        = simProj;
	c.vpW            = vpW;
	c.vpH            = vpH;
	c.anchorArenaOff = off;
	c.anchorCount    = count;
	cmd.Emit(CmdOp::World2DAnchors, c);
}

const ProxyD3D11Device9::RetainedRenderStates &ProxyD3D11Device9::SnapshotRetainedRenderStates()
{
	if (!m_retainedRsDirty)
		return m_cachedRetainedRs;
	m_retainedRsDirty = false;
	RetainedRenderStates &s = m_cachedRetainedRs;
	s = RetainedRenderStates{};
	s.lighting   = (m_rs[D3DRS_LIGHTING] != 0);
	const DWORD af = m_rs[D3DRS_ALPHAFUNC];
	const DWORD ar = m_rs[D3DRS_ALPHAREF] & 0xFFu;
	const bool alphaFuncActive = (af != D3DCMP_ALWAYS) && (af != 0u) &&
	                             !(af == D3DCMP_GREATEREQUAL && ar == 0u);
	s.alphaFuncActive      = alphaFuncActive;
	s.alphaFuncUnsupported = alphaFuncActive && (af != D3DCMP_GREATER) && (af != D3DCMP_GREATEREQUAL);
	s.alphaTest            = (m_rs[D3DRS_ALPHATESTENABLE] != 0) && alphaFuncActive;
	s.alphaBlend     = (m_rs[D3DRS_ALPHABLENDENABLE] != 0);
	s.zEnable        = (m_rs[D3DRS_ZENABLE] != 0);
	s.zWrite         = (m_rs[D3DRS_ZWRITEENABLE] != 0);
	s.fogEnable      = (m_rs[D3DRS_FOGENABLE] != 0);
	s.stencilEnable  = (m_rs[D3DRS_STENCILENABLE] != 0);
	s.alphaRef       = (af == D3DCMP_GREATEREQUAL && ar > 0u) ? (ar - 1u) : ar;
	s.alphaRefF      = static_cast<float>(s.alphaRef) * (1.0f / 255.0f);
	s.cullMode       = m_rs[D3DRS_CULLMODE];
	s.srcBlend       = m_rs[D3DRS_SRCBLEND];
	s.dstBlend       = m_rs[D3DRS_DESTBLEND];
	s.blendOp        = m_rs[D3DRS_BLENDOP];
	s.zFunc           = m_rs[D3DRS_ZFUNC];
	s.colorWriteMask  = m_rs[D3DRS_COLORWRITEENABLE];
	s.stage0ColorOp   = m_tss[0][D3DTSS_COLOROP];
	s.stage0ColorArg1 = m_tss[0][D3DTSS_COLORARG1];
	s.stage0ColorArg2 = m_tss[0][D3DTSS_COLORARG2];
	s.stage0AlphaOp   = m_tss[0][D3DTSS_ALPHAOP];
	s.stage0Ttf       = m_tss[0][D3DTSS_TEXTURETRANSFORMFLAGS];
	s.stage0Tci       = m_tss[0][D3DTSS_TEXCOORDINDEX];
	s.stage1ColorOp   = m_tss[1][D3DTSS_COLOROP];
	if (s.stage1ColorOp > D3DTOP_DISABLE && m_tex[1] == nullptr) {
		// Stale stage-1 op (e.g. CCustomCarEnvMapPipeline leaving D3DTOP_MULTIPLYADD after unbinding stage 1):
		// in D3D9, a stage with no bound texture whose color/alpha ops depend on D3DTA_TEXTURE is a no-op.
		auto usesTex = [](uint32_t op, uint32_t a1, uint32_t a2, uint32_t a0) -> bool {
			const uint32_t x1 = a1 & D3DTA_SELECTMASK;
			const uint32_t x2 = a2 & D3DTA_SELECTMASK;
			const uint32_t x0 = a0 & D3DTA_SELECTMASK;
			if (op == D3DTOP_SELECTARG1) return x1 == D3DTA_TEXTURE;
			if (op == D3DTOP_SELECTARG2) return x2 == D3DTA_TEXTURE;
			if (op >= 25u) return (x1 == D3DTA_TEXTURE) || (x2 == D3DTA_TEXTURE) || (x0 == D3DTA_TEXTURE);
			return (x1 == D3DTA_TEXTURE) || (x2 == D3DTA_TEXTURE);
		};
		const uint32_t cop1 = s.stage1ColorOp & 0xFFu;
		const uint32_t aop1 = m_tss[1][D3DTSS_ALPHAOP] & 0xFFu;
		const bool cNoOp = usesTex(cop1, m_tss[1][D3DTSS_COLORARG1], m_tss[1][D3DTSS_COLORARG2], m_tss[1][D3DTSS_COLORARG0]);
		const bool aNoOp = (aop1 <= D3DTOP_DISABLE) ||
		                   usesTex(aop1, m_tss[1][D3DTSS_ALPHAARG1], m_tss[1][D3DTSS_ALPHAARG2], m_tss[1][D3DTSS_ALPHAARG0]);
		if (cNoOp && aNoOp)
			s.stage1ColorOp = D3DTOP_DISABLE;
	}
	memcpy(&s.depthBias, &m_rs[D3DRS_DEPTHBIAS], 4);
	s.stage0ClampUV = (m_smp[0][D3DSAMP_ADDRESSU] == D3DTADDRESS_CLAMP) ||
	                  (m_smp[0][D3DSAMP_ADDRESSV] == D3DTADDRESS_CLAMP);
	return s;
}

D11Texture9 *ProxyD3D11Device9::ValidateProxyTexture(IDirect3DTexture9 *tex)
{
	if (!tex) return nullptr;
	const void *vtbl = D11Texture9::StaticVtbl();
	if (vtbl && *reinterpret_cast<const void * const *>(tex) == vtbl) {
		auto *d = static_cast<D11Texture9 *>(tex);
		return (d->OwnerDevice() == this) ? d : nullptr;
	}
	return nullptr;
}

// Compact 16-byte L1-friendly cache (1024 * 16B = 16 KB -> stays resident in L1d, zero L2 thrash!).
struct ExtTexCacheSlot {
	IDirect3DTexture9 *rawTex   = nullptr;
	D11Texture9       *pTex     = nullptr;
	uint32_t           frameSeq = 0u;
	uint32_t           devHash  = 0u;
};
constexpr uint32_t kExtTexCacheSlots = 1024u;
ExtTexCacheSlot g_extTexCache[kExtTexCacheSlots]{};
ExtTexCacheSlot g_extTexMru{};

D11Texture9 *ProxyD3D11Device9::ResolveExternalTexture(IDirect3DTexture9 *rawTex, IDirect3DDevice9 *rwDev,
                                                       bool &outSwapped, bool allowFrameCache)
{
	outSwapped = false;
	if (!rawTex) return nullptr;

	if (rwDev && rwDev != static_cast<IDirect3DDevice9 *>(this)) {
		uint32_t cacheIdx = 0u;
		const uint32_t fSeq = (allowFrameCache && m_curCmd) ? m_curCmd->FrameSeq() : 0u;
		const uint32_t dh   = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(this) ^
		                                            (reinterpret_cast<uintptr_t>(rwDev) * 2654435761u) ^
		                                            (m_extTexCacheGen.load(std::memory_order_relaxed) * 16777619u));
		if (fSeq != 0u) {
			if (g_extTexMru.rawTex == rawTex && g_extTexMru.frameSeq == fSeq && g_extTexMru.devHash == dh)
				return g_extTexMru.pTex;
			uint32_t h = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(rawTex) >> 4u);
			h ^= h >> 16u; h *= 0x85EBCA6Bu; h ^= h >> 13u;
			cacheIdx = h & (kExtTexCacheSlots - 1u);
			const ExtTexCacheSlot &s = g_extTexCache[cacheIdx];
			if (s.rawTex == rawTex && s.frameSeq == fSeq && s.devHash == dh) {
				g_extTexMru = s;
				return s.pTex;
			}
		}
		m_resolvedTex   = rawTex;
		m_resolvingTid  = __readfsdword(0x24u);
		rwDev->SetTexture(0u, rawTex);
		IDirect3DBaseTexture9 *res = m_resolvedTex;
		m_resolvingTid  = 0;
		m_resolvedTex   = nullptr;
		m_dirtyProxyDev = rwDev;
		if (res != rawTex) {
			outSwapped = true;
			rawTex = (res && res->GetType() == D3DRTYPE_TEXTURE)
				? static_cast<IDirect3DTexture9 *>(res) : nullptr;
			return ValidateProxyTexture(rawTex);
		}
		D11Texture9 *pTex = ValidateProxyTexture(rawTex);
		if (fSeq != 0u && pTex) {
			RetainTextureInCmd(pTex);
			const ExtTexCacheSlot slot{ rawTex, pTex, fSeq, dh };
			g_extTexCache[cacheIdx] = slot;
			g_extTexMru = slot;
		}
		return pTex;
	}
	return ValidateProxyTexture(rawTex);
}

void ProxyD3D11Device9::RestoreProxyTex0IfDirty()
{
	IDirect3DDevice9 *rwDev = m_dirtyProxyDev;
	if (!rwDev) return;
	m_dirtyProxyDev = nullptr;
	m_resolvingTid  = GetCurrentThreadId();
	rwDev->SetTexture(0u, m_tex[0]);
	m_resolvingTid  = 0;
	m_resolvedTex   = nullptr;
}

void ProxyD3D11Device9::RetainTextureInCmd(D11Texture9 *tex)
{
	if (!tex) return;
	if (!m_savedMainCmd)
		tex->m_mainCmdReadFrame = m_frameId.load(std::memory_order_relaxed);
	if (tex->m_lastRetainFrame == Cmd().FrameSeq())
		return;
	Cmd().Retain(tex);
}

static float DistSqToGtaCamPos(const D3DMATRIX &v)
{
	__try {
		const float *ccP = reinterpret_cast<const float *>(gta::kTheCamera + 0x9A4u);
		if (!isfinite(ccP[0]) || !isfinite(ccP[1]) || !isfinite(ccP[2])) return -1.0f;
		float cam[3]{};
		mc::input::ExtractViewCamPos(v, cam);
		const float dx = cam[0] - ccP[0], dy = cam[1] - ccP[1], dz = cam[2] - ccP[2];
		return dx * dx + dy * dy + dz * dz;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return -1.0f;
	}
}

void ProxyD3D11Device9::RecordLast3DViewIfPerspective()
{
	if (!m_viewProjDirty || m_curRT != m_mainColor) return;
	const bool fullVp = (m_pp.BackBufferWidth == 0u || m_vp.Width >= (m_pp.BackBufferWidth >> 1)) &&
	                    (m_pp.BackBufferHeight == 0u || m_vp.Height >= (m_pp.BackBufferHeight >> 1));
	if (!fullVp) return;
	m_viewProjDirty = false;
	if (fabsf(m_proj._34) > 0.5f && fabsf(m_proj._44) < 0.5f) {
		const float *fv = &m_view._11, *fp = &m_proj._11;
		for (int i = 0; i < 16; ++i) { if (!isfinite(fv[i]) || !isfinite(fp[i])) return; }
		const bool isId = fabsf(m_view._11 - 1.0f) < 1e-4f && fabsf(m_view._22 - 1.0f) < 1e-4f &&
		                  fabsf(m_view._33 - 1.0f) < 1e-4f && fabsf(m_view._41) < 1e-4f &&
		                  fabsf(m_view._42) < 1e-4f && fabsf(m_view._43) < 1e-4f;
		if (!isId) {
			const float dNew = DistSqToGtaCamPos(m_view);
			if (m_last3DViewFromThisFrame && m_hasLast3DView) {
				const float dOld = DistSqToGtaCamPos(m_last3DView);
				if (dOld >= 0.0f && dNew >= 0.0f && dOld <= 0.01f && dNew > dOld + 0.01f)
					return;
			} else if (dNew > 0.05f) {
				static uint32_t s_firstViewShiftLogs = 0u;
				if (s_firstViewShiftLogs < 4u) {
					++s_firstViewShiftLogs;
					LogInfo("RecordLast3DView: first 3D view offset=%.3fm vp=%ux%u vs=%d",
					        sqrtf(dNew), m_vp.Width, m_vp.Height, m_vs ? 1 : 0);
				}
			}
			m_last3DView              = m_view;
			m_last3DProj              = m_proj;
			m_hasLast3DView           = true;
			m_last3DViewFromThisFrame = true;
		}
	}
}

void ProxyD3D11Device9::FillRetainedFrameEnv(RetainedFrameEnv &outEnv)
{
	outEnv.view = m_view;
	outEnv.proj = m_proj;
	RecordLast3DViewIfPerspective();
	mc::input::ExtractViewCamPos(m_view, outEnv.camPos);
	outEnv.dnBalance = 0.0f;

	outEnv.sunDir[0] = 0.0f; outEnv.sunDir[1] = 0.0f; outEnv.sunDir[2] = -1.0f;
	outEnv.sunColor[0] = outEnv.sunColor[1] = outEnv.sunColor[2] = 0.0f;
	for (int i = 0; i < 8; ++i) {
		if (m_lightEn[i] && m_lights[i].Type == D3DLIGHT_DIRECTIONAL) {
			outEnv.sunDir[0]   = m_lights[i].Direction.x;
			outEnv.sunDir[1]   = m_lights[i].Direction.y;
			outEnv.sunDir[2]   = m_lights[i].Direction.z;
			outEnv.sunColor[0] = m_lights[i].Diffuse.r;
			outEnv.sunColor[1] = m_lights[i].Diffuse.g;
			outEnv.sunColor[2] = m_lights[i].Diffuse.b;
			break;
		}
	}
	const DWORD amb = m_rs[D3DRS_AMBIENT];
	outEnv.ambientColor[0] = ((amb >> 16) & 0xFFu) / 255.0f;
	outEnv.ambientColor[1] = ((amb >>  8) & 0xFFu) / 255.0f;
	outEnv.ambientColor[2] = ((amb >>  0) & 0xFFu) / 255.0f;

	const DWORD fog = m_rs[D3DRS_FOGCOLOR];
	outEnv.fogColor[0] = ((fog >> 16) & 0xFFu) / 255.0f;
	outEnv.fogColor[1] = ((fog >>  8) & 0xFFu) / 255.0f;
	outEnv.fogColor[2] = ((fog >>  0) & 0xFFu) / 255.0f;
	memcpy(&outEnv.fogStart, &m_rs[D3DRS_FOGSTART], 4);
	memcpy(&outEnv.fogEnd,   &m_rs[D3DRS_FOGEND],   4);
	outEnv.rtWidth  = m_curRT ? m_curRT->Desc().Width  : m_pp.BackBufferWidth;
	outEnv.rtHeight = m_curRT ? m_curRT->Desc().Height : m_pp.BackBufferHeight;
}

bool ProxyD3D11Device9::RecordRetainedUploadMesh(uint32_t baseVert, const CanonicalRigidVertex *verts, uint32_t vertCnt,
                                                 uint32_t firstIdx, const uint32_t *indices, uint32_t idxCnt)
{
	auto &cmd = Cmd();
	const uint32_t vOff = (verts && vertCnt > 0) ? cmd.AllocArena(verts, vertCnt * static_cast<uint32_t>(sizeof(CanonicalRigidVertex))) : 0u;
	if (verts && vertCnt > 0 && vOff == FrameCmdBuffer::kInvalidArenaOff) return false;
	const uint32_t iOff = (indices && idxCnt > 0) ? cmd.AllocArena(indices, idxCnt * static_cast<uint32_t>(sizeof(uint32_t))) : 0u;
	if (indices && idxCnt > 0 && iOff == FrameCmdBuffer::kInvalidArenaOff) return false;
	if (verts && vertCnt > 0) cmd.Emit(CmdOp::RetainedUploadVerts, CmdRetainedUploadVerts{ baseVert, vertCnt, vOff });
	if (indices && idxCnt > 0) cmd.Emit(CmdOp::RetainedUploadIndices, CmdRetainedUploadIndices{ firstIdx, idxCnt, iOff });
	return true;
}

bool ProxyD3D11Device9::RecordRetainedUploadSkinnedMesh(uint32_t baseVert, const CanonicalSkinnedVertex *verts, uint32_t vertCnt,
                                                        uint32_t firstIdx, const uint32_t *indices, uint32_t idxCnt)
{
	auto &cmd = Cmd();
	const uint32_t vOff = (verts && vertCnt > 0) ? cmd.AllocArena(verts, vertCnt * static_cast<uint32_t>(sizeof(CanonicalSkinnedVertex))) : 0u;
	if (verts && vertCnt > 0 && vOff == FrameCmdBuffer::kInvalidArenaOff) return false;
	const uint32_t iOff = (indices && idxCnt > 0) ? cmd.AllocArena(indices, idxCnt * static_cast<uint32_t>(sizeof(uint32_t))) : 0u;
	if (indices && idxCnt > 0 && iOff == FrameCmdBuffer::kInvalidArenaOff) return false;
	if (verts && vertCnt > 0) cmd.Emit(CmdOp::RetainedUploadSkinnedVerts, CmdRetainedUploadVerts{ baseVert, vertCnt, vOff });
	if (indices && idxCnt > 0) cmd.Emit(CmdOp::RetainedUploadSkinnedIndices, CmdRetainedUploadIndices{ firstIdx, idxCnt, iOff });
	return true;
}

void ProxyD3D11Device9::SubmitRetainedBatchRange(const RetainedFrameEnv &env, uint32_t startIdx, uint32_t count)
{
	if (count == 0u) return;
	DrainAsyncUploads();
	MarkRtWritten(m_curRT); if (m_rs[D3DRS_ZWRITEENABLE] || m_rs[D3DRS_STENCILENABLE]) MarkDsWritten(m_curDS);
	m_emittedRetainedThisFrame = true;
	m_curStats.rigid += count;
	Cmd().Emit(CmdOp::RetainedBatch, CmdRetainedBatch{ env, startIdx, count });
}

void ProxyD3D11Device9::SubmitRetainedBatch(const RetainedFrameEnv &env, const RetainedDrawSubmit *items, uint32_t count)
{
	if (!items || count == 0) return;
	auto &dst = Cmd().RetainedDrawsMut();
	const uint32_t startIdx = dst.size();
	dst.AppendRaw(items, count);
	SubmitRetainedBatchRange(env, startIdx, count);
}

float *ProxyD3D11Device9::AllocRetainedSkinnedBones(uint32_t float4Count, uint32_t &outArenaOff)
{
	outArenaOff = FrameCmdBuffer::kInvalidArenaOff;
	if (float4Count == 0u) return nullptr;
	auto &cmd = Cmd();
	const uint32_t bOff = cmd.AllocArena(nullptr, float4Count * 16u);
	if (bOff == FrameCmdBuffer::kInvalidArenaOff) return nullptr;
	outArenaOff = bOff;
	return reinterpret_cast<float *>(const_cast<uint8_t *>(cmd.ArenaPtr(bOff)));
}

uint32_t ProxyD3D11Device9::SubmitRetainedSkinnedBatchPrealloc(const RetainedFrameEnv &env, const SkinnedDrawSubmit *items,
                                                               uint32_t count, uint32_t boneArenaOff, uint32_t float4Count)
{
	if (!items || count == 0u || boneArenaOff == FrameCmdBuffer::kInvalidArenaOff || float4Count == 0u)
		return UINT32_MAX;
	DrainAsyncUploads();
	MarkRtWritten(m_curRT); if (m_rs[D3DRS_ZWRITEENABLE] || m_rs[D3DRS_STENCILENABLE]) MarkDsWritten(m_curDS);
	m_emittedRetainedThisFrame = true;
	m_curStats.skinned += count;
	auto &cmd = Cmd();
	const uint32_t iOff = cmd.AllocArena(items, count * static_cast<uint32_t>(sizeof(SkinnedDrawSubmit)));
	if (iOff != FrameCmdBuffer::kInvalidArenaOff) {
		cmd.Emit(CmdOp::RetainedSkinnedBatch, CmdRetainedSkinnedBatch{ env, iOff, count, boneArenaOff, float4Count });
		const uint32_t sliceIdx = static_cast<uint32_t>(m_skinnedArenaSlices.size());
		m_skinnedArenaSlices.push_back({ cmd.FrameSeq(), boneArenaOff, float4Count });
		return sliceIdx;
	}
	return UINT32_MAX;
}

uint32_t ProxyD3D11Device9::SubmitRetainedSkinnedBatch(const RetainedFrameEnv &env, const SkinnedDrawSubmit *items, uint32_t count,
                                                       const float *boneFloat4s, uint32_t float4Count)
{
	if (!items || count == 0 || !boneFloat4s || float4Count == 0) return UINT32_MAX;
	DrainAsyncUploads();
	MarkRtWritten(m_curRT); if (m_rs[D3DRS_ZWRITEENABLE] || m_rs[D3DRS_STENCILENABLE]) MarkDsWritten(m_curDS);
	m_emittedRetainedThisFrame = true;
	m_curStats.skinned += count;
	auto &cmd = Cmd();
	const uint32_t iOff = cmd.AllocArena(items, count * static_cast<uint32_t>(sizeof(SkinnedDrawSubmit)));
	const uint32_t bOff = cmd.AllocArena(boneFloat4s, float4Count * 16u);
	if (iOff != FrameCmdBuffer::kInvalidArenaOff && bOff != FrameCmdBuffer::kInvalidArenaOff) {
		cmd.Emit(CmdOp::RetainedSkinnedBatch, CmdRetainedSkinnedBatch{ env, iOff, count, bOff, float4Count });
		const uint32_t sliceIdx = static_cast<uint32_t>(m_skinnedArenaSlices.size());
		m_skinnedArenaSlices.push_back({ cmd.FrameSeq(), bOff, float4Count });
		return sliceIdx;
	}
	return UINT32_MAX;
}

void ProxyD3D11Device9::PatchSubmittedSkinnedDeltas(uint32_t sliceIdx, uint32_t boneFloat4Off,
                                                    const float *float4Data, uint32_t float4Count)
{
	if (!float4Data || float4Count == 0u || !m_curCmd || sliceIdx >= m_skinnedArenaSlices.size()) return;
	const auto &s = m_skinnedArenaSlices[sliceIdx];
	if (s.cmdSeq != m_curCmd->FrameSeq()) return;
	if (boneFloat4Off >= s.float4Count || float4Count > s.float4Count - boneFloat4Off) return;
	const size_t   arenaSz = m_curCmd->ArenaBytes();
	const uint32_t byteOff = s.off + boneFloat4Off * 16u;
	const size_t   bytes   = static_cast<size_t>(float4Count) * 16u;
	if (byteOff > arenaSz || bytes > arenaSz - byteOff) return;
	if (const uint8_t *p = m_curCmd->ArenaPtr(byteOff))
		memcpy(const_cast<uint8_t *>(p), float4Data, bytes);
}

void ProxyD3D11Device9::SubmitRetainedIm3DBatch(const RetainedFrameEnv &env, const WorldIm3DVertex *verts, uint32_t vertCount,
                                                const uint32_t *indices, uint32_t indexCount,
                                                const Im3DDrawSubmit *draws, uint32_t drawCount)
{
	if (!verts || vertCount == 0 || !indices || indexCount == 0 || !draws || drawCount == 0) return;
	DrainAsyncUploads();
	MarkRtWritten(m_curRT); if (m_rs[D3DRS_ZWRITEENABLE] || m_rs[D3DRS_STENCILENABLE]) MarkDsWritten(m_curDS);
	m_emittedRetainedThisFrame = true;
	m_curStats.im3d += drawCount;
	auto &cmd = Cmd();
	const uint32_t vOff = cmd.AllocArena(verts, vertCount * static_cast<uint32_t>(sizeof(WorldIm3DVertex)));
	const uint32_t iOff = cmd.AllocArena(indices, indexCount * static_cast<uint32_t>(sizeof(uint32_t)));
	const uint32_t dOff = cmd.AllocArena(draws, drawCount * static_cast<uint32_t>(sizeof(Im3DDrawSubmit)));
	if (vOff != FrameCmdBuffer::kInvalidArenaOff && iOff != FrameCmdBuffer::kInvalidArenaOff &&
	    dOff != FrameCmdBuffer::kInvalidArenaOff) {
		cmd.Emit(CmdOp::RetainedIm3DBatch, CmdRetainedIm3DBatch{ env, vOff, vertCount, iOff, indexCount, dOff, drawCount });
	}
}

void ProxyD3D11Device9::SubmitRetainedMotionDeltas(const GpuMotionDelta *deltas, uint32_t count)
{
	if (!deltas || count == 0) return;
	Cmd().SetMotionDeltas(deltas, count);
}

void ProxyD3D11Device9::PatchSubmittedMotionDeltas(const GpuMotionDelta *deltas, uint32_t count)
{
	if (!deltas || count == 0 || !m_curCmd) return;
	m_curCmd->SetMotionDeltas(deltas, count);
}

void ProxyD3D11Device9::SetPassthroughMotionId(uint32_t motionId)
{
	if (m_curPassthroughMotionId == motionId) return;
	m_curPassthroughMotionId = motionId;
	Cmd().Emit(CmdOp::SetPassthroughMotion, CmdSetPassthroughMotion{ motionId });
}

uint32_t ProxyD3D11Device9::PushPassthroughMotionId(uint32_t motionId)
{
	const uint32_t prev = m_curPassthroughMotionId;
	if (motionId != prev) {
		m_curPassthroughMotionId = motionId;
		Cmd().Emit(CmdOp::SetPassthroughMotion, CmdSetPassthroughMotion{ motionId });
	}
	return prev;
}

void ProxyD3D11Device9::SetPassthroughBounds(const float sphere[4], uint32_t boundFlags)
{
	CmdSetPassthroughBounds pay{};
	if ((boundFlags & kPassBoundValid) != 0u && sphere) {
		memcpy(pay.sphere, sphere, sizeof(pay.sphere));
		pay.valid = boundFlags;
	}
	Cmd().Emit(CmdOp::SetPassthroughBounds, pay);
}

void ProxyD3D11Device9::SetRadarTransform(float cx, float cy, float rx, float ry, uint32_t mode)
{
	Cmd().Emit(CmdOp::SetRadarTransform, CmdSetRadarTransform{ cx, cy, rx, ry, mode });
}

void ProxyD3D11Device9::RecordRetainedEvictTex(uint64_t texKey)
{
	m_extTexCacheGen.fetch_add(1u, std::memory_order_relaxed);
	AcquireSRWLockExclusive(&m_evictLock);
	m_pendingEvicts.push_back(texKey);
	ReleaseSRWLockExclusive(&m_evictLock);
}

namespace {

bool IsGpuBlitCompatibleFormats(D3DFORMAT srcFmt, D3DFORMAT dstFmt)
{
	if (srcFmt == dstFmt) {
		return srcFmt == D3DFMT_A8R8G8B8 || srcFmt == D3DFMT_X8R8G8B8 ||
		       srcFmt == D3DFMT_A8B8G8R8 || srcFmt == D3DFMT_X8B8G8R8;
	}
	const bool srcAlpha = (srcFmt == D3DFMT_A8R8G8B8 || srcFmt == D3DFMT_A8B8G8R8);
	const bool srcOpaque = (srcFmt == D3DFMT_X8R8G8B8 || srcFmt == D3DFMT_X8B8G8R8);
	const bool dstAlpha = (dstFmt == D3DFMT_A8R8G8B8 || dstFmt == D3DFMT_A8B8G8R8 ||
	                       dstFmt == D3DFMT_A4R4G4B4 || dstFmt == D3DFMT_A1R5G5B5);
	const bool dstOpaque = (dstFmt == D3DFMT_X8R8G8B8 || dstFmt == D3DFMT_X8B8G8R8 ||
	                        dstFmt == D3DFMT_R5G6B5   || dstFmt == D3DFMT_X1R5G5B5 ||
	                        dstFmt == D3DFMT_X4R4G4B4 || dstFmt == D3DFMT_R8G8B8);
	if (srcAlpha && dstAlpha) return true;
	if (srcOpaque && (dstAlpha || dstOpaque)) return true;
	return false;
}

} // namespace

bool ProxyD3D11Device9::TryGpuLoadSurfaceFromSurface(IDirect3DSurface9 *dst, const RECT *dstR,
                                                     IDirect3DSurface9 *src, const RECT *srcR,
                                                     DWORD filter, D3DCOLOR colorKey)
{
	if (!dst || !src || src == dst)
		return false;
	IDirect3DDevice9 *dstDev = nullptr;
	IDirect3DDevice9 *srcDev = nullptr;
	bool bothOurs = false;
	if (SUCCEEDED(dst->GetDevice(&dstDev)) && dstDev) {
		if (SUCCEEDED(src->GetDevice(&srcDev)) && srcDev) {
			bothOurs = (dstDev == static_cast<IDirect3DDevice9 *>(this)) &&
			           (srcDev == static_cast<IDirect3DDevice9 *>(this));
			srcDev->Release();
		}
		dstDev->Release();
	}
	D3DSURFACE_DESC sd{}, dd{};
	if (!bothOurs || FAILED(src->GetDesc(&sd)) || FAILED(dst->GetDesc(&dd)))
		return false;

	auto *srcSurf = static_cast<D11Surface9 *>(src);
	auto *dstSurf = static_cast<D11Surface9 *>(dst);
	const bool srcOnGpu = ((sd.Usage & D3DUSAGE_RENDERTARGET) != 0) ||
	                      srcSurf->IsGpuWritten() ||
	                      (srcSurf->WasUploadedOnce() && srcSurf->CpuBuf().empty());
	if (!srcOnGpu || !srcSurf->D3DTex())
		return false;

	// Attach a lazy GPU shadow texture if dst is a D3DPOOL_SYSTEMMEM offscreen surface (keeps copy on GPU).
	if (colorKey == 0 && !dstSurf->D3DTex() && dd.Pool == D3DPOOL_SYSTEMMEM &&
	    IsGpuBlitCompatibleFormats(sd.Format, dd.Format)) {
		if (ID3D11Device *dev = m_presenter.Device()) {
			D3D11_TEXTURE2D_DESC td{};
			td.Width      = dd.Width;
			td.Height     = dd.Height;
			td.MipLevels  = 1;
			td.ArraySize  = 1;
			td.Format     = DXGI_FORMAT_B8G8R8A8_UNORM;
			td.SampleDesc = { 1, 0 };
			td.Usage      = D3D11_USAGE_DEFAULT;
			td.BindFlags  = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
			ID3D11Texture2D *shTex = nullptr;
			if (SUCCEEDED(dev->CreateTexture2D(&td, nullptr, &shTex)) && shTex) {
				ID3D11ShaderResourceView *shSrv = nullptr;
				dev->CreateShaderResourceView(shTex, nullptr, &shSrv);
				dstSurf->AttachGpuShadowTex(shTex, shSrv);
				if (shSrv) shSrv->Release();
				shTex->Release();
			}
		}
	}

	if (colorKey == 0 && IsGpuBlitCompatibleFormats(sd.Format, dd.Format) &&
	    (dd.Pool == D3DPOOL_DEFAULT || dd.Pool == D3DPOOL_MANAGED || dd.Pool == D3DPOOL_SYSTEMMEM) &&
	    dstSurf->D3DTex()) {
		const RECT sBox = srcR ? *srcR : RECT{ 0, 0, static_cast<LONG>(sd.Width), static_cast<LONG>(sd.Height) };
		const RECT dBox = dstR ? *dstR : RECT{ 0, 0, static_cast<LONG>(dd.Width), static_cast<LONG>(dd.Height) };
		const LONG sw = sBox.right - sBox.left;
		const LONG sh = sBox.bottom - sBox.top;
		const LONG dw = dBox.right - dBox.left;
		const LONG dh = dBox.bottom - dBox.top;
		const bool inBounds = sBox.left >= 0 && sBox.top >= 0 &&
		                      sBox.right <= static_cast<LONG>(sd.Width) && sBox.bottom <= static_cast<LONG>(sd.Height) &&
		                      dBox.left >= 0 && dBox.top >= 0 &&
		                      dBox.right <= static_cast<LONG>(dd.Width) && dBox.bottom <= static_cast<LONG>(dd.Height);
		D3D11_TEXTURE2D_DESC sTd{}, dTd{};
		srcSurf->D3DTex()->GetDesc(&sTd); dstSurf->D3DTex()->GetDesc(&dTd);
		const bool sameSize = (sw == dw && sh == dh);
		const D3DTEXTUREFILTERTYPE fType = (filter == 1u || filter == 2u) ? D3DTEXF_POINT : D3DTEXF_LINEAR;
		if (inBounds && sw > 0 && sh > 0 && dw > 0 && dh > 0) {
			if ((sameSize && sTd.Format == dTd.Format) || dstSurf->EnsureRtv() != nullptr) {
				if (SUCCEEDED(StretchRect(src, srcR, dst, dstR, sameSize ? D3DTEXF_NONE : fType)))
					return true;
			} else {
				// Non-RT D3DPOOL_DEFAULT destination with scale/downscale (e.g. Amazing Online):
				// blit src -> cached RT-bindable temp Texture2D(dw, dh, dstFmt), then CopySubresourceRegion -> dst on GPU.
				ID3D11Device *dev = m_presenter.Device();
				ID3D11ShaderResourceView *srcSrv = srcSurf->Srv() ? srcSurf->Srv() : (srcSurf->OwnerTex() ? srcSurf->OwnerTex()->Srv() : nullptr);
				if (dev && srcSrv) {
					FlushRetainedIfPending();
					ApiLockGuard lock(&m_apiLock);
					D3D11_TEXTURE2D_DESC dstDesc{};
					dstSurf->D3DTex()->GetDesc(&dstDesc);
					const UINT tw = static_cast<UINT>(dw), th = static_cast<UINT>(dh);
					if (!m_blitTmpTex || !m_blitTmpRtv || m_blitTmpW != tw || m_blitTmpH != th || m_blitTmpFmt != dstDesc.Format) {
						D3D11_TEXTURE2D_DESC td{};
						td.Width      = tw;
						td.Height     = th;
						td.MipLevels  = 1;
						td.ArraySize  = 1;
						td.Format     = dstDesc.Format;
						td.SampleDesc = { 1, 0 };
						td.Usage      = D3D11_USAGE_DEFAULT;
						td.BindFlags  = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
						ID3D11Texture2D *newTex = nullptr;
						ID3D11RenderTargetView *newRtv = nullptr;
						if (SUCCEEDED(dev->CreateTexture2D(&td, nullptr, &newTex)) && newTex) {
							if (SUCCEEDED(dev->CreateRenderTargetView(newTex, nullptr, &newRtv)) && newRtv) {
								if (m_blitTmpRtv) DeferRelease(m_blitTmpRtv);
								if (m_blitTmpTex) DeferRelease(m_blitTmpTex);
								m_blitTmpTex = newTex; m_blitTmpRtv = newRtv;
								m_blitTmpW = tw; m_blitTmpH = th; m_blitTmpFmt = dstDesc.Format;
							} else {
								newTex->Release();
							}
						}
					}
					if (m_blitTmpTex && m_blitTmpRtv && m_blitTmpW == tw && m_blitTmpH == th && m_blitTmpFmt == dstDesc.Format) {
						auto &cmd = Cmd();
						cmd.Retain(srcSurf);
						cmd.Retain(dstSurf);
						MarkRtWritten(dstSurf);
						CmdStretchRect c1{};
						c1.srcTex       = srcSurf->D3DTex();
						c1.srcSrv       = srcSrv;
						c1.srcSubres    = srcSurf->Subresource();
						c1.srcW         = sd.Width;
						c1.srcH         = sd.Height;
						c1.hasSrcRect   = srcR ? 1u : 0u;
						if (srcR) c1.srcRect = *srcR;
						c1.dstTex       = m_blitTmpTex;
						c1.dstRtv       = m_blitTmpRtv;
						c1.dstSubres    = 0u;
						c1.dstW         = tw;
						c1.dstH         = th;
						c1.hasDstRect   = 0u;
						c1.linearFilter = (fType >= D3DTEXF_LINEAR) ? 1u : 0u;
						c1.forceBlit    = 1u;
						cmd.Emit(CmdOp::StretchRect, c1);
						CmdStretchRect c2{};
						c2.srcTex       = m_blitTmpTex;
						c2.srcSrv       = nullptr;
						c2.srcSubres    = 0u;
						c2.srcW         = tw;
						c2.srcH         = th;
						c2.hasSrcRect   = 0u;
						c2.dstTex       = dstSurf->D3DTex();
						c2.dstRtv       = nullptr;
						c2.dstSubres    = dstSurf->Subresource();
						c2.dstW         = dd.Width;
						c2.dstH         = dd.Height;
						c2.hasDstRect   = dstR ? 1u : 0u;
						if (dstR) c2.dstRect = *dstR;
						c2.linearFilter = 0u;
						c2.forceBlit    = 0u;
						cmd.Emit(CmdOp::StretchRect, c2);
						if (dstSurf->Subresource() == 0 && dstSurf->OwnerTex() && dstSurf->OwnerTex()->HasAutoGenMips() && dstSurf->OwnerTex()->FullSrv()) {
							RecordGenerateMips(dstSurf->OwnerTex(), dstSurf->OwnerTex()->FullSrv());
							dstSurf->OwnerTex()->MarkAllMipsUploaded();
						}
						return true;
					}
				}
			}
		}
	}

	static std::atomic<uint32_t> s_fbCnt{ 0 };
	const uint32_t fb = s_fbCnt.fetch_add(1u, std::memory_order_relaxed);
	if (fb < 8u) {
		LogInfo("D3DXLoadSurface fallback #%u: src=%ux%u fmt=0x%X pool=%u -> dst=%ux%u fmt=0x%X pool=%u ck=0x%X flt=0x%X",
		        fb + 1u, sd.Width, sd.Height, static_cast<unsigned>(sd.Format), static_cast<unsigned>(sd.Pool),
		        dd.Width, dd.Height, static_cast<unsigned>(dd.Format), static_cast<unsigned>(dd.Pool),
		        static_cast<unsigned>(colorKey), static_cast<unsigned>(filter));
	}
	return false;
}

D11Surface9 *ProxyD3D11Device9::ResolveEffectiveDsv()
{
	if (!m_curDS) return nullptr;
	if (!m_curRT) return m_curDS;
	const UINT rw = m_curRT->Desc().Width, rh = m_curRT->Desc().Height, rs = m_curRT->SampleCount();
	const UINT dw = m_curDS->Desc().Width, dh = m_curDS->Desc().Height, ds = m_curDS->SampleCount();
	if (dw == rw && dh == rh && ds == rs) return m_curDS;
	if (dw < rw || dh < rh) return nullptr;
	// D3D9 allows binding a smaller or 1x offscreen RT while a larger/MSAA main DSV remains bound;
	// D3D11 silently unbinds ALL targets on RTV/DSV size or SampleDesc.Count mismatch!
	return GetOrCreateScratchDsv(rw, rh, rs);
}

D11Surface9 *ProxyD3D11Device9::GetOrCreateScratchDsv(UINT w, UINT h, UINT sampleCount)
{
	if (w == 0 || h == 0) return nullptr;
	if (sampleCount < 1u) sampleCount = 1u;
	for (size_t i = 0; i < m_scratchDsvCount; ++i) {
		if (m_scratchDsvPool[i] && m_scratchDsvPool[i]->Desc().Width == w &&
		    m_scratchDsvPool[i]->Desc().Height == h && m_scratchDsvPool[i]->SampleCount() == sampleCount)
			return m_scratchDsvPool[i];
	}
	ID3D11Device *dev = m_presenter.Device();
	if (!dev) return nullptr;
	const bool virtGpu = m_presenter.IsVirtualGpu();
	const DXGI_FORMAT fmt = virtGpu ? DXGI_FORMAT_D32_FLOAT : DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
	D3D11_TEXTURE2D_DESC dd{ w, h, 1u, 1u, fmt, { sampleCount, 0u }, D3D11_USAGE_DEFAULT, D3D11_BIND_DEPTH_STENCIL, 0u, 0u };
	ID3D11Texture2D *dTex = nullptr; ID3D11DepthStencilView *dDsv = nullptr;
	if (FAILED(dev->CreateTexture2D(&dd, nullptr, &dTex)) || !dTex) return nullptr;
	D3D11_DEPTH_STENCIL_VIEW_DESC dsvd{}; dsvd.Format = fmt;
	dsvd.ViewDimension = (sampleCount > 1u) ? D3D11_DSV_DIMENSION_TEXTURE2DMS : D3D11_DSV_DIMENSION_TEXTURE2D;
	if (FAILED(dev->CreateDepthStencilView(dTex, &dsvd, &dDsv)) || !dDsv) { dTex->Release(); return nullptr; }
	D3DSURFACE_DESC sd{};
	sd.Format = D3DFMT_D24S8; sd.Type = D3DRTYPE_SURFACE; sd.Usage = D3DUSAGE_DEPTHSTENCIL;
	sd.Pool = D3DPOOL_DEFAULT; sd.Width = w; sd.Height = h;
	auto *surf = new (std::nothrow) D11Surface9(this, nullptr, dTex, nullptr, dDsv, nullptr, 0, sd, false, false, false);
	if (!surf) { dDsv->Release(); dTex->Release(); return nullptr; }
	surf->AddRefPrivate();
	surf->Release();
	if (m_scratchDsvCount < kScratchDsvPoolMax) {
		m_scratchDsvPool[m_scratchDsvCount++] = surf;
	} else {
		m_scratchDsvPool[0]->ReleasePrivate();
		memmove(&m_scratchDsvPool[0], &m_scratchDsvPool[1], (kScratchDsvPoolMax - 1u) * sizeof(D11Surface9 *));
		m_scratchDsvPool[kScratchDsvPoolMax - 1u] = surf;
	}
	return surf;
}

void ProxyD3D11Device9::ClearScratchDsvPool()
{
	for (size_t i = 0; i < m_scratchDsvCount; ++i) {
		if (m_scratchDsvPool[i]) { m_scratchDsvPool[i]->ReleasePrivate(); m_scratchDsvPool[i] = nullptr; }
	}
	m_scratchDsvCount = 0;
}

} // namespace mc::gfx
