// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_device9.h"
#include "d3d11_state_block.h"
#include "../core/patch.h"

#include <algorithm>
#include <intrin.h>
#include <string.h>

namespace mc::gfx {

namespace {

void Identity(D3DMATRIX &m)
{
	memset(&m, 0, sizeof(m));
	m._11 = m._22 = m._33 = m._44 = 1.0f;
}

D3DMATRIX Mul4x4(const D3DMATRIX &a, const D3DMATRIX &b)
{
	D3DMATRIX r{};
	for (int i = 0; i < 4; ++i)
		for (int j = 0; j < 4; ++j)
			r.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j] +
			            a.m[i][2] * b.m[2][j] + a.m[i][3] * b.m[3][j];
	return r;
}

void ExtractSrvAndRes(IDirect3DBaseTexture9 *tex, ID3D11ShaderResourceView *&outSrv, ID3D11Resource *&outRes, uint8_t &outIsDepth)
{
	outSrv = nullptr; outRes = nullptr; outIsDepth = 0u;
	if (!tex) return;
	if (tex->GetType() == D3DRTYPE_TEXTURE) {
		auto *t = static_cast<D11Texture9 *>(tex);
		outSrv = t->Srv(); outRes = t->D3DTex(); outIsDepth = t->IsDepth() ? 1u : 0u;
	} else if (tex->GetType() == D3DRTYPE_CUBETEXTURE) {
		auto *c = static_cast<D11CubeTexture9 *>(tex);
		outSrv = c->Srv(); outRes = c->D3DTex();
	}
}

void MarkDirtyRange(uint64_t mask[4], uint32_t start, uint32_t cnt)
{
	const uint32_t w0 = start >> 6u, wE = (start + cnt - 1u) >> 6u;
	for (uint32_t w = w0; w <= wE; ++w) {
		const uint32_t l = (w == w0) ? (start & 63u) : 0u, h = (w == wE) ? (((start + cnt - 1u) & 63u) + 1u) : 64u;
		mask[w] |= (h - l >= 64u) ? ~0ull : (((1ull << (h - l)) - 1ull) << l);
	}
}

uint32_t FloatBits(float f)
{
	uint32_t u = 0;
	memcpy(&u, &f, 4);
	return u;
}

void BuildFvfDeclElements(DWORD fvf, D3DVERTEXELEMENT9 out[16])
{
	int n = 0;
	WORD off = 0;
	const DWORD pos = fvf & D3DFVF_POSITION_MASK;
	if (pos == D3DFVF_XYZRHW) {
		out[n++] = { 0, off, D3DDECLTYPE_FLOAT4, 0, D3DDECLUSAGE_POSITIONT, 0 };
		off += 16;
	} else if (pos == D3DFVF_XYZW) {
		out[n++] = { 0, off, D3DDECLTYPE_FLOAT4, 0, D3DDECLUSAGE_POSITION, 0 };
		off += 16;
	} else {
		out[n++] = { 0, off, D3DDECLTYPE_FLOAT3, 0, D3DDECLUSAGE_POSITION, 0 };
		off += 12;
		if (pos == D3DFVF_XYZB1)      off += 4;
		else if (pos == D3DFVF_XYZB2) off += 8;
		else if (pos == D3DFVF_XYZB3) off += 12;
		else if (pos == D3DFVF_XYZB4) off += 16;
		else if (pos == D3DFVF_XYZB5) off += 20;
	}
	if (fvf & D3DFVF_NORMAL) {
		out[n++] = { 0, off, D3DDECLTYPE_FLOAT3, 0, D3DDECLUSAGE_NORMAL, 0 };
		off += 12;
	}
	if (fvf & D3DFVF_PSIZE) off += 4;
	if (fvf & D3DFVF_DIFFUSE) {
		out[n++] = { 0, off, D3DDECLTYPE_D3DCOLOR, 0, D3DDECLUSAGE_COLOR, 0 };
		off += 4;
	}
	if (fvf & D3DFVF_SPECULAR) {
		out[n++] = { 0, off, D3DDECLTYPE_D3DCOLOR, 0, D3DDECLUSAGE_COLOR, 1 };
		off += 4;
	}
	const DWORD texCnt = (fvf & D3DFVF_TEXCOUNT_MASK) >> D3DFVF_TEXCOUNT_SHIFT;
	for (DWORD t = 0; t < texCnt && t < 4u; ++t) {
		const DWORD szCode = (fvf >> (16u + t * 2u)) & 3u;
		BYTE declT = D3DDECLTYPE_FLOAT2;
		WORD bytes = 8;
		if (szCode == 3u)      { declT = D3DDECLTYPE_FLOAT1; bytes = 4; }
		else if (szCode == 1u) { declT = D3DDECLTYPE_FLOAT3; bytes = 12; }
		else if (szCode == 2u) { declT = D3DDECLTYPE_FLOAT4; bytes = 16; }
		out[n++] = { 0, off, declT, 0, D3DDECLUSAGE_TEXCOORD, static_cast<BYTE>(t) };
		off += bytes;
	}
	out[n] = D3DDECL_END();
}

} // namespace

D11VertexDecl9 *ProxyD3D11Device9::GetOrCreateFvfDecl(DWORD fvf)
{
	if (fvf == 0) return nullptr;
	auto it = m_fvfDeclCache.find(fvf);
	if (it != m_fvfDeclCache.end())
		return it->second;
	D3DVERTEXELEMENT9 elems[16]{};
	BuildFvfDeclElements(fvf, elems);
	// Cached internally on device: owned via private ref (no circular m_dev AddRef).
	auto *decl = new D11VertexDecl9(this, elems, fvf, false);
	decl->AddRefPrivate();
	decl->Release(); // drop constructor's initial public ref so device cache holds private ref only
	m_fvfDeclCache[fvf] = decl;
	return decl;
}

void ProxyD3D11Device9::InitDefaultState()
{
	memset(m_rs, 0, sizeof(m_rs));
	m_rs[D3DRS_ZENABLE]                  = D3DZB_TRUE;
	m_rs[D3DRS_FILLMODE]                 = D3DFILL_SOLID;
	m_rs[D3DRS_SHADEMODE]                = D3DSHADE_GOURAUD;
	m_rs[D3DRS_ZWRITEENABLE]             = TRUE;
	m_rs[D3DRS_ALPHATESTENABLE]          = FALSE;
	m_rs[D3DRS_LASTPIXEL]                = TRUE;
	m_rs[D3DRS_SRCBLEND]                 = D3DBLEND_ONE;
	m_rs[D3DRS_DESTBLEND]                = D3DBLEND_ZERO;
	m_rs[D3DRS_CULLMODE]                 = D3DCULL_CCW;
	m_rs[D3DRS_ZFUNC]                    = D3DCMP_LESSEQUAL;
	m_rs[D3DRS_ALPHAREF]                 = 0u;
	m_rs[D3DRS_ALPHAFUNC]                = D3DCMP_ALWAYS;
	m_rs[D3DRS_ALPHABLENDENABLE]         = FALSE;
	m_rs[D3DRS_FOGENABLE]                = FALSE;
	m_rs[D3DRS_SPECULARENABLE]           = FALSE;
	m_rs[D3DRS_FOGEND]                   = FloatBits(1.0f);
	m_rs[D3DRS_FOGDENSITY]               = FloatBits(1.0f);
	m_rs[D3DRS_STENCILENABLE]            = FALSE;
	m_rs[D3DRS_STENCILFAIL]              = D3DSTENCILOP_KEEP;
	m_rs[D3DRS_STENCILZFAIL]             = D3DSTENCILOP_KEEP;
	m_rs[D3DRS_STENCILPASS]              = D3DSTENCILOP_KEEP;
	m_rs[D3DRS_STENCILFUNC]              = D3DCMP_ALWAYS;
	m_rs[D3DRS_STENCILREF]               = 0u;
	m_rs[D3DRS_STENCILMASK]              = 0xFFFFFFFFu;
	m_rs[D3DRS_STENCILWRITEMASK]         = 0xFFFFFFFFu;
	m_rs[D3DRS_TEXTUREFACTOR]            = 0xFFFFFFFFu;
	m_rs[D3DRS_CLIPPING]                 = TRUE; m_rs[D3DRS_MULTISAMPLEANTIALIAS] = TRUE;
	m_rs[D3DRS_LIGHTING]                 = TRUE;
	m_rs[D3DRS_COLORVERTEX]              = TRUE;
	m_rs[D3DRS_LOCALVIEWER]              = TRUE;
	m_rs[D3DRS_DIFFUSEMATERIALSOURCE]    = D3DMCS_COLOR1;
	m_rs[D3DRS_SPECULARMATERIALSOURCE]   = D3DMCS_COLOR2;
	m_rs[D3DRS_AMBIENTMATERIALSOURCE]    = D3DMCS_MATERIAL;
	m_rs[D3DRS_EMISSIVEMATERIALSOURCE]   = D3DMCS_MATERIAL;
	m_rs[D3DRS_COLORWRITEENABLE]         = 0xFu;
	m_rs[D3DRS_BLENDOP]                  = D3DBLENDOP_ADD;
	m_rs[D3DRS_TWOSIDEDSTENCILMODE]      = FALSE;
	m_rs[D3DRS_CCW_STENCILFAIL]          = D3DSTENCILOP_KEEP;
	m_rs[D3DRS_CCW_STENCILZFAIL]         = D3DSTENCILOP_KEEP;
	m_rs[D3DRS_CCW_STENCILPASS]          = D3DSTENCILOP_KEEP;
	m_rs[D3DRS_CCW_STENCILFUNC]          = D3DCMP_ALWAYS;
	m_rs[D3DRS_BLENDFACTOR]              = 0xFFFFFFFFu;
	m_rs[D3DRS_SEPARATEALPHABLENDENABLE] = FALSE;
	m_rs[D3DRS_SRCBLENDALPHA]            = D3DBLEND_ONE;
	m_rs[D3DRS_DESTBLENDALPHA]           = D3DBLEND_ZERO;
	m_rs[D3DRS_BLENDOPALPHA]             = D3DBLENDOP_ADD;

	memset(m_tss, 0, sizeof(m_tss));
	for (uint32_t s = 0; s < 4u; ++s) {
		m_tss[s][D3DTSS_COLOROP]       = (s == 0u) ? D3DTOP_MODULATE : D3DTOP_DISABLE;
		m_tss[s][D3DTSS_COLORARG1]     = D3DTA_TEXTURE;
		m_tss[s][D3DTSS_COLORARG2]     = D3DTA_CURRENT;
		m_tss[s][D3DTSS_COLORARG0]     = D3DTA_CURRENT;
		m_tss[s][D3DTSS_ALPHAOP]       = (s == 0u) ? D3DTOP_SELECTARG1 : D3DTOP_DISABLE;
		m_tss[s][D3DTSS_ALPHAARG1]     = D3DTA_TEXTURE;
		m_tss[s][D3DTSS_ALPHAARG2]     = D3DTA_CURRENT;
		m_tss[s][D3DTSS_ALPHAARG0]     = D3DTA_CURRENT;
		m_tss[s][D3DTSS_TEXCOORDINDEX] = s;
		m_tss[s][D3DTSS_RESULTARG]     = D3DTA_CURRENT; m_tss[s][D3DTSS_CONSTANT] = 0xFFFFFFFFu;
		m_tss[s][D3DTSS_TEXTURETRANSFORMFLAGS] = D3DTTFF_DISABLE;
	}
	memset(m_smp, 0, sizeof(m_smp));
	for (int s = 0; s < 8; ++s) {
		m_smp[s][D3DSAMP_ADDRESSU]      = D3DTADDRESS_WRAP;
		m_smp[s][D3DSAMP_ADDRESSV]      = D3DTADDRESS_WRAP;
		m_smp[s][D3DSAMP_ADDRESSW]      = D3DTADDRESS_WRAP;
		m_smp[s][D3DSAMP_MAGFILTER]     = D3DTEXF_POINT;
		m_smp[s][D3DSAMP_MINFILTER]     = D3DTEXF_POINT;
		m_smp[s][D3DSAMP_MIPFILTER]     = D3DTEXF_NONE;
		m_smp[s][D3DSAMP_MAXANISOTROPY] = 1u;
		if (s < 4) Identity(m_texMat[s]);
	}
	Identity(m_world);
	Identity(m_view);
	Identity(m_proj);
	m_viewProjDirty = true;
	memset(&m_material, 0, sizeof(m_material));
	memset(m_lights, 0, sizeof(m_lights));
	memset(m_lightEn, 0, sizeof(m_lightEn));
	memset(m_vsConstF, 0, sizeof(m_vsConstF));
	memset(m_psConstF, 0, sizeof(m_psConstF));
	memset(m_vsDirtyMask, 0, sizeof(m_vsDirtyMask));
	memset(m_psDirtyMask, 0, sizeof(m_psDirtyMask));
	m_vsDirtyLo = 256u; m_vsDirtyHi = 0u; m_psDirtyLo = 256u; m_psDirtyHi = 0u;
	m_vsConstB        = 0;
	m_psConstB        = 0;
	m_needPodSync     = true;
	m_retainedRsDirty = true;
}

void ProxyD3D11Device9::ReplayAllStateToCmd()
{
	InvalidateRwVertexCache(true);
	auto &cmd = Cmd();
	if (m_needPodSync) {
		const uint32_t podOff = cmd.AllocArena(nullptr, static_cast<uint32_t>(sizeof(PodExecState)));
		if (podOff != FrameCmdBuffer::kInvalidArenaOff) {
			if (auto *pod = reinterpret_cast<PodExecState *>(cmd.ArenaPtrMut(podOff))) {
				memcpy(pod->rs, m_rs, sizeof(m_rs));
				memcpy(pod->tss, m_tss, sizeof(m_tss));
				memcpy(pod->smp, m_smp, sizeof(m_smp));
				pod->world = m_world; pod->view = m_view; pod->proj = m_proj;
				memcpy(pod->texMat, m_texMat, sizeof(m_texMat));
				pod->material = m_material;
				memcpy(pod->lights, m_lights, sizeof(m_lights));
				memcpy(pod->lightEn, m_lightEn, sizeof(m_lightEn));
				memcpy(pod->vsConstF, m_vsConstF, sizeof(m_vsConstF));
				memcpy(pod->psConstF, m_psConstF, sizeof(m_psConstF));
				pod->vsConstB = m_vsConstB;
				pod->psConstB = m_psConstB;
				pod->fvf      = m_fvf;
				cmd.Emit(CmdOp::SyncPodState, CmdSyncPodState{ podOff });
				m_needPodSync = false; m_vsDirtyLo = 256u; m_vsDirtyHi = 0u; m_psDirtyLo = 256u; m_psDirtyHi = 0u;
				memset(m_vsDirtyMask, 0, sizeof(m_vsDirtyMask)); memset(m_psDirtyMask, 0, sizeof(m_psDirtyMask));
			}
		}
	}
	cmd.Emit(CmdOp::SetViewport, CmdSetViewport{ m_vp });
	cmd.Emit(CmdOp::SetScissor,  CmdSetScissor{ m_scissor });
	for (uint32_t s = 0; s < 8u; ++s) {
		if (m_tex[s] && m_tex[s]->GetType() == D3DRTYPE_TEXTURE)
			cmd.Retain(static_cast<D11Texture9 *>(m_tex[s]));
		else if (m_tex[s] && m_tex[s]->GetType() == D3DRTYPE_CUBETEXTURE)
			cmd.Retain(static_cast<D11CubeTexture9 *>(m_tex[s]));
		ID3D11ShaderResourceView *srv = nullptr; ID3D11Resource *res = nullptr; uint8_t isDepth = 0u;
		ExtractSrvAndRes(m_tex[s], srv, res, isDepth);
		cmd.Emit(CmdOp::SetTexture, CmdSetTexture{ s, srv, res, isDepth });
	}
	for (uint32_t s = 0; s < 4u; ++s) {
		if (m_vb[s]) cmd.Retain(m_vb[s]);
		cmd.Emit(CmdOp::SetStream, CmdSetStream{ s, m_vb[s] ? m_vb[s]->Buf() : nullptr, m_vbOff[s], m_vbStride[s] });
	}
	if (m_ib) cmd.Retain(m_ib);
	cmd.Emit(CmdOp::SetIndices, CmdSetIndices{ m_ib ? m_ib->Buf() : nullptr, m_ib ? m_ib->DxgiFormat() : DXGI_FORMAT_R16_UINT });
	if (m_vdecl) {
		cmd.Retain(m_vdecl);
		cmd.Emit(CmdOp::SetVDecl, CmdSetVDecl{ m_vdecl });
	} else {
		cmd.Emit(CmdOp::SetVDecl, CmdSetVDecl{ nullptr });
		if (m_fvf) cmd.Emit(CmdOp::SetFvf, CmdSetU32{ 0, m_fvf });
	}
	if (m_vs) cmd.Retain(m_vs); cmd.Emit(CmdOp::SetVS, CmdSetVS{ m_vs });
	if (m_ps) cmd.Retain(m_ps); cmd.Emit(CmdOp::SetPS, CmdSetPS{ m_ps });
	if (m_curPassthroughMotionId != 0u) cmd.Emit(CmdOp::SetPassthroughMotion, CmdSetPassthroughMotion{ m_curPassthroughMotionId });
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetRenderTarget(DWORD idx, IDirect3DSurface9 *rt)
{
	if (idx != 0) return D3D_OK;
	FlushRetainedIfPending();
	ApiLockGuard lock(&m_apiLock);
	auto *s = static_cast<D11Surface9 *>(rt);
	const bool changed = (s != m_curRT);
	if (changed) {
		D11Surface9 *oldRt = m_curRT;
		if (s) s->AddRefPrivate();
		m_curRT = s; m_viewProjDirty = true;
		if (!OnSetRenderTargetOffscreen(s)) EmitTargets();
		if (oldRt && oldRt->Subresource() == 0 && oldRt->OwnerTex() && oldRt->OwnerTex()->HasAutoGenMips() && oldRt->OwnerTex()->FullSrv()) { RecordGenerateMips(oldRt->OwnerTex(), oldRt->OwnerTex()->FullSrv()); oldRt->OwnerTex()->MarkAllMipsUploaded(); }
		if (oldRt) oldRt->ReleasePrivate();
	}
	// D3D9 spec: SetRenderTarget(0, ...) ALWAYS resets Viewport and ScissorRect to full target size.
	if (m_curRT) {
		const UINT w = m_curRT->Desc().Width;
		const UINT h = m_curRT->Desc().Height;
		m_vp      = { 0, 0, w, h, 0.0f, 1.0f };
		m_scissor = { 0, 0, static_cast<LONG>(w), static_cast<LONG>(h) };
		auto &cmd = Cmd();
		cmd.Emit(CmdOp::SetViewport, CmdSetViewport{ m_vp });
		cmd.Emit(CmdOp::SetScissor,  CmdSetScissor{ m_scissor });
	}
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetRenderTarget(DWORD idx, IDirect3DSurface9 **pp)
{
	if (idx != 0 || !pp) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	*pp = m_curRT;
	if (m_curRT) m_curRT->AddRef();
	return m_curRT ? D3D_OK : D3DERR_NOTFOUND;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetDepthStencilSurface(IDirect3DSurface9 *ds)
{
	FlushRetainedIfPending();
	ApiLockGuard lock(&m_apiLock);
	auto *s = static_cast<D11Surface9 *>(ds);
	if (s == m_curDS) return D3D_OK;
	if (s) s->AddRefPrivate();
	if (m_curDS) m_curDS->ReleasePrivate();
	m_curDS = s;
	if (m_savedMainCmd && s) { const uint64_t fid = m_frameId.load(std::memory_order_relaxed); if (s->m_mainCmdWriteFrame == fid || (s->OwnerTex() && s->OwnerTex()->m_mainCmdWriteFrame == fid)) { AbortOffscreenIsoToMain(); return D3D_OK; } }
	EmitTargets();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetDepthStencilSurface(IDirect3DSurface9 **pp)
{
	if (!pp) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	*pp = m_curDS;
	if (m_curDS) m_curDS->AddRef();
	return m_curDS ? D3D_OK : D3DERR_NOTFOUND;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetTransform(D3DTRANSFORMSTATETYPE state, CONST D3DMATRIX *mat)
{
	if (!mat) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	if (m_recordingSb) {
		auto &sn = m_recordingSb->Snap();
		if (state == D3DTS_WORLD)           { sn.world = *mat; sn.xfMask |= (1u << 0); }
		else if (state == D3DTS_VIEW)       { sn.view  = *mat; sn.xfMask |= (1u << 1); }
		else if (state == D3DTS_PROJECTION) { sn.proj  = *mat; sn.xfMask |= (1u << 2); }
		else if (state >= D3DTS_TEXTURE0 && state <= D3DTS_TEXTURE3) {
			const uint32_t i = static_cast<uint32_t>(state - D3DTS_TEXTURE0);
			sn.texMat[i] = *mat;
			sn.xfMask |= static_cast<uint8_t>(1u << (3u + i));
		}
		return D3D_OK;
	}
	D3DMATRIX *dst = nullptr;
	if (state == D3DTS_VIEW)            dst = &m_view;
	else if (state == D3DTS_PROJECTION) dst = &m_proj;
	else if (state == D3DTS_WORLD)      dst = &m_world;
	else if (state >= D3DTS_TEXTURE0 && state <= D3DTS_TEXTURE3)
		dst = &m_texMat[state - D3DTS_TEXTURE0];
	else return D3D_OK;

	if (memcmp(dst, mat, sizeof(D3DMATRIX)) == 0)
		return D3D_OK;
	if (state == D3DTS_VIEW || state == D3DTS_PROJECTION) {
		FlushRetainedIfPending();
		m_viewProjDirty = true;
	}
	*dst = *mat;
	Cmd().Emit(CmdOp::SetTransform, CmdSetTransform{ static_cast<uint32_t>(state), *mat });
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetTransform(D3DTRANSFORMSTATETYPE state, D3DMATRIX *mat)
{
	if (!mat) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	if (state == D3DTS_VIEW)            *mat = m_view;
	else if (state == D3DTS_PROJECTION) *mat = m_proj;
	else if (state == D3DTS_WORLD)      *mat = m_world;
	else if (state >= D3DTS_TEXTURE0 && state <= D3DTS_TEXTURE3)
		*mat = m_texMat[state - D3DTS_TEXTURE0];
	else Identity(*mat);
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::MultiplyTransform(D3DTRANSFORMSTATETYPE state, CONST D3DMATRIX *mat)
{
	if (!mat) return D3DERR_INVALIDCALL;
	D3DMATRIX cur{};
	GetTransform(state, &cur);
	const D3DMATRIX next = Mul4x4(*mat, cur);
	return SetTransform(state, &next);
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetViewport(CONST D3DVIEWPORT9 *vp)
{
	if (!vp) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	// Do NOT clamp viewport to m_curRT dimensions: D3D11 RSSetViewports natively clips fragments to
	// the bound RTV while preserving the full NDC-to-pixel scale (matching Windows retail D3D9 drivers,
	// required when ImGui/2D overlays project DisplaySize onto a smaller offscreen RT such as 496x94 plates).
	D3DVIEWPORT9 clamped = *vp;
	constexpr DWORD kMaxVp = 32767u;
	if (clamped.X > kMaxVp) clamped.X = kMaxVp;
	if (clamped.Y > kMaxVp) clamped.Y = kMaxVp;
	if (clamped.Width  > kMaxVp - clamped.X) clamped.Width  = kMaxVp - clamped.X;
	if (clamped.Height > kMaxVp - clamped.Y) clamped.Height = kMaxVp - clamped.Y;
	if (m_recordingSb) {
		m_recordingSb->Snap().vp    = clamped;
		m_recordingSb->Snap().hasVp = true;
		return D3D_OK;
	}
	if (memcmp(&m_vp, &clamped, sizeof(m_vp)) == 0)
		return D3D_OK;
	FlushRetainedIfPending();
	m_vp = clamped;
	Cmd().Emit(CmdOp::SetViewport, CmdSetViewport{ clamped });
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetViewport(D3DVIEWPORT9 *vp)
{
	if (!vp) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	*vp = m_vp;
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetMaterial(CONST D3DMATERIAL9 *mat)
{
	if (!mat) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	if (m_recordingSb) {
		m_recordingSb->Snap().material    = *mat;
		m_recordingSb->Snap().hasMaterial = true;
		return D3D_OK;
	}
	if (memcmp(&m_material, mat, sizeof(m_material)) == 0)
		return D3D_OK;
	m_material = *mat;
	Cmd().Emit(CmdOp::SetMaterial, CmdSetMaterial{ *mat });
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetMaterial(D3DMATERIAL9 *mat)
{
	if (!mat) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	*mat = m_material;
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetLight(DWORD idx, CONST D3DLIGHT9 *light)
{
	if (!light || idx >= 8u) return D3D_OK;
	ApiLockGuard lock(&m_apiLock);
	if (m_recordingSb) {
		m_recordingSb->Snap().lights[idx] = *light;
		m_recordingSb->Snap().lightMask  |= static_cast<uint8_t>(1u << idx);
		return D3D_OK;
	}
	if (memcmp(&m_lights[idx], light, sizeof(*light)) == 0)
		return D3D_OK;
	m_lights[idx] = *light;
	Cmd().Emit(CmdOp::SetLight, CmdSetLight{ idx, *light });
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetLight(DWORD idx, D3DLIGHT9 *light)
{
	if (!light || idx >= 8u) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	*light = m_lights[idx];
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::LightEnable(DWORD idx, BOOL enable)
{
	if (idx >= 8u) return D3D_OK;
	ApiLockGuard lock(&m_apiLock);
	const bool en = (enable != FALSE);
	if (m_recordingSb) {
		m_recordingSb->Snap().lightEn[idx] = en;
		m_recordingSb->Snap().lightEnMask |= static_cast<uint8_t>(1u << idx);
		return D3D_OK;
	}
	if (m_lightEn[idx] == en) return D3D_OK;
	m_lightEn[idx] = en;
	Cmd().Emit(CmdOp::LightEnable, CmdSetU32{ idx, en ? 1u : 0u });
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetLightEnable(DWORD idx, BOOL *enable)
{
	if (!enable || idx >= 8u) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	*enable = m_lightEn[idx] ? TRUE : FALSE;
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetRenderState(D3DRENDERSTATETYPE state, DWORD val)
{
	const uint32_t s = static_cast<uint32_t>(state);
	if (s >= 256u) return D3D_OK;
	const uintptr_t retAddr = reinterpret_cast<uintptr_t>(_ReturnAddress());
	if (retAddr < 0x007E0000u || retAddr >= 0x00825000u) FlushRwDirtyStatesIfPending();
	ApiLockGuard lock(&m_apiLock);
	if (m_recordingSb) {
		m_recordingSb->Snap().rs[s] = val;
		SetStateBit256(m_recordingSb->Snap().rsMask, s);
		return D3D_OK;
	}
	if (m_rs[s] == val) return D3D_OK;
	if (state == D3DRS_FOGCOLOR || state == D3DRS_FOGSTART || state == D3DRS_FOGEND)
		FlushRetainedIfPending();
	else if (state == D3DRS_AMBIENT)
		FlushRetainedIfLit();
	m_rs[s] = val;
	m_retainedRsDirty = true;
	Cmd().Emit(CmdOp::SetRS, CmdSetU32{ s, val });
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetRenderState(D3DRENDERSTATETYPE state, DWORD *val)
{
	if (!val) return D3DERR_INVALIDCALL;
	const uint32_t s = static_cast<uint32_t>(state);
	ApiLockGuard lock(&m_apiLock);
	*val = (s < 256u) ? m_rs[s] : 0u;
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetTexture(DWORD stage, IDirect3DBaseTexture9 *tex)
{
	if (m_resolvingTid != 0 && stage == 0u && __readfsdword(0x24u) == m_resolvingTid) {
		m_resolvedTex = tex;
		return D3D_OK;
	}
	if (stage >= 8u) return D3D_OK;
	ApiLockGuard lock(&m_apiLock);
	if (m_recordingSb) {
		auto &sn = m_recordingSb->Snap();
		AddRefTexPrivate(tex);
		ReleaseTexPrivate(sn.tex[stage]);
		sn.tex[stage] = tex;
		sn.texMask   |= static_cast<uint8_t>(1u << stage);
		return D3D_OK;
	}
	if (m_tex[stage] == tex) return D3D_OK;
	if (stage == 0u) m_dirtyProxyDev = nullptr;
	auto &cmd = Cmd();
	ID3D11ShaderResourceView *srv = nullptr; ID3D11Resource *res = nullptr; uint8_t isDepth = 0u;
	const void *const tex2dVt = D11Texture9::StaticVtbl();
	if (tex && tex2dVt && *reinterpret_cast<const void * const *>(tex) == tex2dVt) {
		auto *t = static_cast<D11Texture9 *>(tex);
		if (t->m_lastRetainFrame != cmd.FrameSeq())
			cmd.Retain(t);
		if (!m_savedMainCmd) t->m_mainCmdReadFrame = m_frameId.load(std::memory_order_relaxed);
		srv = t->Srv(); res = t->D3DTex(); isDepth = t->IsDepth() ? 1u : 0u;
	} else if (tex) {
		if (tex->GetType() == D3DRTYPE_TEXTURE)
			cmd.Retain(static_cast<D11Texture9 *>(tex));
		else if (tex->GetType() == D3DRTYPE_CUBETEXTURE)
			cmd.Retain(static_cast<D11CubeTexture9 *>(tex));
		ExtractSrvAndRes(tex, srv, res, isDepth);
	}
	m_tex[stage] = tex;
	if (stage == 1u) m_retainedRsDirty = true;
	cmd.Emit(CmdOp::SetTexture, CmdSetTexture{ stage, srv, res, isDepth });
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetTexture(DWORD stage, IDirect3DBaseTexture9 **pp)
{
	if (!pp) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	*pp = (stage < 8u) ? m_tex[stage] : nullptr;
	if (*pp) (*pp)->AddRef();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetTextureStageState(DWORD stage, D3DTEXTURESTAGESTATETYPE type, DWORD val)
{
	const uint32_t t = static_cast<uint32_t>(type);
	if (stage >= 4u || t >= 33u) return D3D_OK;
	ApiLockGuard lock(&m_apiLock);
	if (m_recordingSb) {
		m_recordingSb->Snap().tss[stage][t] = val;
		m_recordingSb->Snap().tssMask[stage] |= (1ull << t);
		return D3D_OK;
	}
	if (m_tss[stage][t] == val) return D3D_OK;
	m_tss[stage][t] = val;
	if (stage <= 1u) m_retainedRsDirty = true;
	Cmd().Emit(CmdOp::SetTSS, CmdSetStageU32{ stage, t, val });
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetTextureStageState(DWORD stage, D3DTEXTURESTAGESTATETYPE type, DWORD *val)
{
	if (!val) return D3DERR_INVALIDCALL;
	const uint32_t t = static_cast<uint32_t>(type);
	ApiLockGuard lock(&m_apiLock);
	*val = (stage < 4u && t < 33u) ? m_tss[stage][t] : 0u;
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetSamplerState(DWORD stage, D3DSAMPLERSTATETYPE type, DWORD val)
{
	const uint32_t t = static_cast<uint32_t>(type);
	if (stage >= 8u || t >= 16u) return D3D_OK;
	ApiLockGuard lock(&m_apiLock);
	if (m_recordingSb) {
		m_recordingSb->Snap().smp[stage][t] = val;
		m_recordingSb->Snap().smpMask[stage] |= static_cast<uint16_t>(1u << t);
		return D3D_OK;
	}
	if (m_smp[stage][t] == val) return D3D_OK;
	m_smp[stage][t] = val;
	if (stage == 0u && (t == D3DSAMP_ADDRESSU || t == D3DSAMP_ADDRESSV)) m_retainedRsDirty = true;
	Cmd().Emit(CmdOp::SetSampler, CmdSetStageU32{ stage, t, val });
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetSamplerState(DWORD stage, D3DSAMPLERSTATETYPE type, DWORD *val)
{
	if (!val) return D3DERR_INVALIDCALL;
	const uint32_t t = static_cast<uint32_t>(type);
	ApiLockGuard lock(&m_apiLock);
	*val = (stage < 8u && t < 16u) ? m_smp[stage][t] : 0u;
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetScissorRect(CONST RECT *rc)
{
	if (!rc) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	if (m_recordingSb) {
		m_recordingSb->Snap().scissor    = *rc;
		m_recordingSb->Snap().hasScissor = true;
		return D3D_OK;
	}
	if (memcmp(&m_scissor, rc, sizeof(m_scissor)) == 0) return D3D_OK;
	if (m_rs[D3DRS_SCISSORTESTENABLE] != 0)
		FlushRetainedIfPending();
	m_scissor = *rc;
	Cmd().Emit(CmdOp::SetScissor, CmdSetScissor{ *rc });
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetScissorRect(RECT *rc)
{
	if (!rc) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	*rc = m_scissor;
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetVertexDeclaration(IDirect3DVertexDeclaration9 *decl)
{
	ApiLockGuard lock(&m_apiLock);
	auto *d = static_cast<D11VertexDecl9 *>(decl);
	const DWORD nextFvf = d ? d->Fvf() : 0u;
	if (m_recordingSb) {
		auto &sn = m_recordingSb->Snap();
		if (d) d->AddRefPrivate();
		if (sn.vdecl) sn.vdecl->ReleasePrivate();
		sn.vdecl    = d;
		sn.fvf      = nextFvf;
		sn.hasVdecl = true;
		sn.hasFvf   = (nextFvf != 0);
		return D3D_OK;
	}
	if (d == m_vdecl && m_fvf == nextFvf) return D3D_OK;
	if (d) d->AddRefPrivate();
	if (m_vdecl) m_vdecl->ReleasePrivate();
	m_vdecl = d;
	m_fvf   = nextFvf;
	auto &cmd = Cmd();
	if (d) cmd.Retain(d);
	cmd.Emit(CmdOp::SetVDecl, CmdSetVDecl{ d });
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetVertexDeclaration(IDirect3DVertexDeclaration9 **pp)
{
	if (!pp) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	*pp = m_vdecl;
	if (m_vdecl) m_vdecl->AddRef();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetFVF(DWORD fvf)
{
	// Per D3D9 spec (relied upon by ID3DXSprite/SAMPFUNCS/ImGui), SetFVF(0) is a no-op.
	if (fvf == 0) return D3D_OK;
	ApiLockGuard lock(&m_apiLock);
	D11VertexDecl9 *d = GetOrCreateFvfDecl(fvf);
	if (m_recordingSb) {
		auto &sn = m_recordingSb->Snap();
		if (d) d->AddRefPrivate();
		if (sn.vdecl) sn.vdecl->ReleasePrivate();
		sn.vdecl    = d;
		sn.fvf      = fvf;
		sn.hasFvf   = true;
		sn.hasVdecl = true;
		return D3D_OK;
	}
	if (m_fvf == fvf && m_vdecl == d) return D3D_OK;
	if (d) d->AddRefPrivate();
	if (m_vdecl) m_vdecl->ReleasePrivate();
	m_vdecl = d;
	m_fvf   = fvf;
	// Any external SetFVF invalidates RenderWare's LastVertexDeclaration cache so Im2D/CEF draws re-bind.
	InvalidateRwVertexCache(false);
	auto &cmd = Cmd();
	if (d) {
		cmd.Retain(d);
		cmd.Emit(CmdOp::SetVDecl, CmdSetVDecl{ d });
	} else {
		cmd.Emit(CmdOp::SetFvf, CmdSetU32{ 0, fvf });
	}
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetFVF(DWORD *fvf)
{
	if (!fvf) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	*fvf = m_fvf;
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetVertexShader(IDirect3DVertexShader9 *vs)
{
	const uintptr_t retAddr = reinterpret_cast<uintptr_t>(_ReturnAddress());
	if (retAddr < 0x007E0000u || retAddr >= 0x00825000u) FlushRwDirtyStatesIfPending();
	ApiLockGuard lock(&m_apiLock);
	auto *s = static_cast<D11VertexShader9 *>(vs);
	if (m_recordingSb) {
		auto &sn = m_recordingSb->Snap();
		if (s) s->AddRefPrivate();
		if (sn.vs) sn.vs->ReleasePrivate();
		sn.vs    = s;
		sn.hasVs = true;
		return D3D_OK;
	}
	if (s) ++m_custShaderBindSeq; if (s == m_vs) return D3D_OK;
	if (s) s->AddRefPrivate();
	if (m_vs) m_vs->ReleasePrivate();
	m_vs = s;
	auto &cmd = Cmd();
	if (s) cmd.Retain(s);
	cmd.Emit(CmdOp::SetVS, CmdSetVS{ s });
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetVertexShader(IDirect3DVertexShader9 **pp)
{
	if (!pp) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	*pp = m_vs; if (m_vs) m_vs->AddRef();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetPixelShader(IDirect3DPixelShader9 *ps)
{
	const uintptr_t retAddr = reinterpret_cast<uintptr_t>(_ReturnAddress());
	if (retAddr < 0x007E0000u || retAddr >= 0x00825000u) FlushRwDirtyStatesIfPending();
	ApiLockGuard lock(&m_apiLock);
	auto *s = static_cast<D11PixelShader9 *>(ps);
	if (m_recordingSb) {
		auto &sn = m_recordingSb->Snap();
		if (s) s->AddRefPrivate(); if (sn.ps) sn.ps->ReleasePrivate();
		sn.ps = s; sn.hasPs = true;
		return D3D_OK;
	}
	if (s) ++m_custShaderBindSeq; if (s == m_ps) return D3D_OK;
	if (s) s->AddRefPrivate(); if (m_ps) m_ps->ReleasePrivate();
	m_ps = s;
	auto &cmd = Cmd();
	if (s) cmd.Retain(s);
	cmd.Emit(CmdOp::SetPS, CmdSetPS{ s });
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetPixelShader(IDirect3DPixelShader9 **pp)
{
	if (!pp) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	*pp = m_ps; if (m_ps) m_ps->AddRef();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetVertexShaderConstantF(UINT startReg, CONST float *data, UINT vec4Cnt)
{
	if (!data || vec4Cnt == 0 || startReg >= 256u) return D3D_OK;
	ApiLockGuard lock(&m_apiLock);
	const uint32_t cnt   = (std::min)(vec4Cnt, 256u - startReg);
	const uint32_t bytes = cnt * 16u;
	if (m_recordingSb) {
		auto &sn = m_recordingSb->Snap();
		memcpy(&sn.vsConstF[startReg * 4u], data, bytes);
		for (uint32_t k = 0; k < cnt; ++k) SetStateBit256(sn.vsConstMask, startReg + k);
		return D3D_OK;
	}
	if (memcmp(&m_vsConstF[startReg * 4u], data, bytes) == 0)
		return D3D_OK;
	memcpy(&m_vsConstF[startReg * 4u], data, bytes);
	MarkDirtyRange(m_vsDirtyMask, startReg, cnt);
	const uint16_t lo = static_cast<uint16_t>(startReg), hi = static_cast<uint16_t>(startReg + cnt);
	if (lo < m_vsDirtyLo) m_vsDirtyLo = lo;
	if (hi > m_vsDirtyHi) m_vsDirtyHi = hi;
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetVertexShaderConstantF(UINT startReg, float *data, UINT vec4Cnt)
{
	if (!data || vec4Cnt == 0 || startReg >= 256u) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	memcpy(data, &m_vsConstF[startReg * 4u], (std::min)(vec4Cnt, 256u - startReg) * 16u);
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetPixelShaderConstantF(UINT startReg, CONST float *data, UINT vec4Cnt)
{
	if (!data || vec4Cnt == 0 || startReg >= 256u) return D3D_OK;
	ApiLockGuard lock(&m_apiLock);
	const uint32_t cnt = (std::min)(vec4Cnt, 256u - startReg), bytes = cnt * 16u;
	if (m_recordingSb) {
		auto &sn = m_recordingSb->Snap();
		memcpy(&sn.psConstF[startReg * 4u], data, bytes);
		for (uint32_t k = 0; k < cnt; ++k) SetStateBit256(sn.psConstMask, startReg + k);
		return D3D_OK;
	}
	if (memcmp(&m_psConstF[startReg * 4u], data, bytes) == 0) return D3D_OK;
	memcpy(&m_psConstF[startReg * 4u], data, bytes);
	MarkDirtyRange(m_psDirtyMask, startReg, cnt);
	const uint16_t lo = static_cast<uint16_t>(startReg), hi = static_cast<uint16_t>(startReg + cnt);
	if (lo < m_psDirtyLo) m_psDirtyLo = lo;
	if (hi > m_psDirtyHi) m_psDirtyHi = hi;
	return D3D_OK;
}

void ProxyD3D11Device9::FlushDirtyShaderConsts()
{
	auto flushMask = [this](CmdOp op, const float *consts, uint64_t mask[4]) {
		auto &cmd = Cmd();
		uint32_t rLo = 256u, rHi = 0u;
		auto emit = [&]() {
			if (rLo >= rHi) return;
			const uint32_t cnt = rHi - rLo, off = cmd.AllocArena(&consts[rLo * 4u], cnt * 16u);
			if (off != FrameCmdBuffer::kInvalidArenaOff) cmd.Emit(op, CmdSetConstF{ rLo, cnt, off });
			else m_needPodSync = true;
			rLo = 256u; rHi = 0u;
		};
		for (uint32_t w = 0; w < 4u; ++w) {
			uint64_t bits = mask[w]; mask[w] = 0ull;
			while (bits) {
				unsigned long b = 0; const uint32_t lo32 = static_cast<uint32_t>(bits);
				if (lo32) _BitScanForward(&b, lo32); else { _BitScanForward(&b, static_cast<uint32_t>(bits >> 32u)); b += 32u; }
				const uint32_t reg = (w << 6u) + b; bits &= (bits - 1ull);
				if (rLo < rHi && reg > rHi + 2u) emit();
				if (rLo >= rHi) rLo = reg;
				rHi = reg + 1u;
			}
		}
		emit();
	};
	if (m_vs && m_vsDirtyLo < m_vsDirtyHi) { flushMask(CmdOp::SetVSConstF, m_vsConstF, m_vsDirtyMask); m_vsDirtyLo = 256u; m_vsDirtyHi = 0u; }
	if (m_ps && m_psDirtyLo < m_psDirtyHi) { flushMask(CmdOp::SetPSConstF, m_psConstF, m_psDirtyMask); m_psDirtyLo = 256u; m_psDirtyHi = 0u; }
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetPixelShaderConstantF(UINT startReg, float *data, UINT vec4Cnt)
{
	if (!data || vec4Cnt == 0 || startReg >= 256u) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	memcpy(data, &m_psConstF[startReg * 4u], (std::min)(vec4Cnt, 256u - startReg) * 16u);
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetVertexShaderConstantB(UINT start, CONST BOOL *data, UINT count)
{
	if (!data || count == 0 || start >= 16u) return D3D_OK;
	ApiLockGuard lock(&m_apiLock);
	const UINT cnt = (std::min)(count, 16u - start);
	if (m_recordingSb) { auto &sn = m_recordingSb->Snap(); for (UINT i = 0; i < cnt; ++i) { const uint16_t b = static_cast<uint16_t>(1u << (start + i)); sn.vsConstBMask |= b; sn.vsConstB = data[i] ? (sn.vsConstB | b) : (sn.vsConstB & ~b); } return D3D_OK; }
	uint32_t next = m_vsConstB;
	for (UINT i = 0; i < cnt; ++i) next = data[i] ? (next | (1u << (start + i))) : (next & ~(1u << (start + i)));
	if (next == m_vsConstB) return D3D_OK;
	m_vsConstB = next; Cmd().Emit(CmdOp::SetVSConstB, CmdSetU32{ 0u, next });
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetVertexShaderConstantB(UINT start, BOOL *data, UINT count)
{
	if (!data || count == 0 || start >= 16u) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	const UINT cnt = (std::min)(count, 16u - start);
	for (UINT i = 0; i < cnt; ++i) data[i] = ((m_vsConstB & (1u << (start + i))) != 0u) ? TRUE : FALSE;
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetPixelShaderConstantB(UINT start, CONST BOOL *data, UINT count)
{
	if (!data || count == 0 || start >= 16u) return D3D_OK;
	ApiLockGuard lock(&m_apiLock);
	const UINT cnt = (std::min)(count, 16u - start);
	if (m_recordingSb) { auto &sn = m_recordingSb->Snap(); for (UINT i = 0; i < cnt; ++i) { const uint16_t b = static_cast<uint16_t>(1u << (start + i)); sn.psConstBMask |= b; sn.psConstB = data[i] ? (sn.psConstB | b) : (sn.psConstB & ~b); } return D3D_OK; }
	uint32_t next = m_psConstB;
	for (UINT i = 0; i < cnt; ++i) next = data[i] ? (next | (1u << (start + i))) : (next & ~(1u << (start + i)));
	if (next == m_psConstB) return D3D_OK;
	m_psConstB = next; Cmd().Emit(CmdOp::SetPSConstB, CmdSetU32{ 0u, next });
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetPixelShaderConstantB(UINT start, BOOL *data, UINT count)
{
	if (!data || count == 0 || start >= 16u) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	const UINT cnt = (std::min)(count, 16u - start);
	for (UINT i = 0; i < cnt; ++i) data[i] = ((m_psConstB & (1u << (start + i))) != 0u) ? TRUE : FALSE;
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetStreamSource(UINT stream, IDirect3DVertexBuffer9 *vb, UINT off, UINT stride)
{
	if (stream >= 4u) return D3D_OK;
	ApiLockGuard lock(&m_apiLock);
	auto *v = static_cast<D11VertexBuffer9 *>(vb);
	if (m_recordingSb) {
		auto &sn = m_recordingSb->Snap();
		if (v) v->AddRefPrivate();
		if (sn.vb[stream]) sn.vb[stream]->ReleasePrivate();
		sn.vb[stream]       = v;
		sn.vbOff[stream]    = off;
		sn.vbStride[stream] = stride;
		sn.vbMask          |= static_cast<uint8_t>(1u << stream);
		return D3D_OK;
	}
	if (m_vb[stream] == v && m_vbOff[stream] == off && m_vbStride[stream] == stride)
		return D3D_OK;
	m_vb[stream]       = v;
	m_vbOff[stream]    = off;
	m_vbStride[stream] = stride;
	if (v && v->IsDynamic())
		m_dynVbMask |= static_cast<uint8_t>(1u << stream);
	else
		m_dynVbMask &= static_cast<uint8_t>(~(1u << stream));
	auto &cmd = Cmd();
	if (v && v->m_lastRetainFrame != cmd.FrameSeq()) cmd.Retain(v);
	cmd.Emit(CmdOp::SetStream, CmdSetStream{ stream, v ? v->Buf() : nullptr, off, stride });
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetStreamSource(UINT stream, IDirect3DVertexBuffer9 **pp, UINT *off, UINT *stride)
{
	if (stream >= 4u || !pp) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	*pp = m_vb[stream];
	if (*pp) (*pp)->AddRef();
	if (off) *off = m_vbOff[stream];
	if (stride) *stride = m_vbStride[stream];
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::SetIndices(IDirect3DIndexBuffer9 *ib)
{
	ApiLockGuard lock(&m_apiLock);
	auto *b = static_cast<D11IndexBuffer9 *>(ib);
	if (m_recordingSb) {
		auto &sn = m_recordingSb->Snap();
		if (b) b->AddRefPrivate();
		if (sn.ib) sn.ib->ReleasePrivate();
		sn.ib    = b;
		sn.hasIb = true;
		return D3D_OK;
	}
	if (m_ib == b) return D3D_OK;
	m_ib = b;
	auto &cmd = Cmd();
	if (b && b->m_lastRetainFrame != cmd.FrameSeq()) cmd.Retain(b);
	cmd.Emit(CmdOp::SetIndices, CmdSetIndices{ b ? b->Buf() : nullptr, b ? b->DxgiFormat() : DXGI_FORMAT_R16_UINT });
	return D3D_OK;
}

void ProxyD3D11Device9::SyncHeldDeviceRefs()
{
	for (int i = 0; i < 8; ++i) if (m_heldTex[i] != m_tex[i]) { AddRefTexPrivate(m_tex[i]); ReleaseTexPrivate(m_heldTex[i]); m_heldTex[i] = m_tex[i]; }
	for (int i = 0; i < 4; ++i) if (m_heldVb[i] != m_vb[i]) { if (m_vb[i]) m_vb[i]->AddRefPrivate(); if (m_heldVb[i]) m_heldVb[i]->ReleasePrivate(); m_heldVb[i] = m_vb[i]; }
	if (m_heldIb != m_ib) { if (m_ib) m_ib->AddRefPrivate(); if (m_heldIb) m_heldIb->ReleasePrivate(); m_heldIb = m_ib; }
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetIndices(IDirect3DIndexBuffer9 **pp)
{
	if (!pp) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	*pp = m_ib;
	if (m_ib) m_ib->AddRef();
	return D3D_OK;
}

} // namespace mc::gfx
