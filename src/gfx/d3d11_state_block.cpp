// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_state_block.h"
#include "../core/gta_addrs.h"
#include "../core/sentinel.h"

#include <intrin.h>
#include <string.h>

namespace mc::gfx {

namespace {

static constexpr D3DRENDERSTATETYPE kVertexRs[] = {
	D3DRS_ZENABLE, D3DRS_FILLMODE, D3DRS_SHADEMODE, D3DRS_CULLMODE, D3DRS_FOGENABLE,
	D3DRS_SPECULARENABLE, D3DRS_FOGCOLOR, D3DRS_FOGTABLEMODE, D3DRS_FOGSTART,
	D3DRS_FOGEND, D3DRS_FOGDENSITY, D3DRS_RANGEFOGENABLE, D3DRS_CLIPPING, D3DRS_LIGHTING,
	D3DRS_AMBIENT, D3DRS_FOGVERTEXMODE, D3DRS_COLORVERTEX, D3DRS_LOCALVIEWER,
	D3DRS_NORMALIZENORMALS, D3DRS_DIFFUSEMATERIALSOURCE, D3DRS_SPECULARMATERIALSOURCE,
	D3DRS_AMBIENTMATERIALSOURCE, D3DRS_EMISSIVEMATERIALSOURCE, D3DRS_VERTEXBLEND,
	D3DRS_CLIPPLANEENABLE, D3DRS_POINTSIZE, D3DRS_POINTSIZE_MIN, D3DRS_POINTSPRITEENABLE,
	D3DRS_POINTSCALEENABLE, D3DRS_POINTSCALE_A, D3DRS_POINTSCALE_B, D3DRS_POINTSCALE_C,
	D3DRS_MULTISAMPLEANTIALIAS, D3DRS_MULTISAMPLEMASK, D3DRS_PATCHEDGESTYLE,
	D3DRS_POINTSIZE_MAX, D3DRS_INDEXEDVERTEXBLENDENABLE, D3DRS_TWEENFACTOR,
	D3DRS_POSITIONDEGREE, D3DRS_NORMALDEGREE, D3DRS_MINTESSELLATIONLEVEL,
	D3DRS_MAXTESSELLATIONLEVEL, D3DRS_ADAPTIVETESS_X, D3DRS_ADAPTIVETESS_Y,
	D3DRS_ADAPTIVETESS_Z, D3DRS_ADAPTIVETESS_W, D3DRS_ENABLEADAPTIVETESSELLATION,
};

static constexpr D3DRENDERSTATETYPE kPixelRs[] = {
	D3DRS_ZENABLE, D3DRS_FILLMODE, D3DRS_SHADEMODE, D3DRS_ZWRITEENABLE,
	D3DRS_ALPHATESTENABLE, D3DRS_LASTPIXEL, D3DRS_SRCBLEND, D3DRS_DESTBLEND, D3DRS_ZFUNC,
	D3DRS_ALPHAREF, D3DRS_ALPHAFUNC, D3DRS_DITHERENABLE, D3DRS_ALPHABLENDENABLE,
	D3DRS_FOGENABLE, D3DRS_SPECULARENABLE, D3DRS_FOGCOLOR, D3DRS_FOGTABLEMODE,
	D3DRS_FOGSTART, D3DRS_FOGEND, D3DRS_FOGDENSITY, D3DRS_STENCILENABLE,
	D3DRS_STENCILFAIL, D3DRS_STENCILZFAIL, D3DRS_STENCILPASS, D3DRS_STENCILFUNC,
	D3DRS_STENCILREF, D3DRS_STENCILMASK, D3DRS_STENCILWRITEMASK, D3DRS_TEXTUREFACTOR,
	D3DRS_WRAP0, D3DRS_WRAP1, D3DRS_WRAP2, D3DRS_WRAP3, D3DRS_WRAP4, D3DRS_WRAP5,
	D3DRS_WRAP6, D3DRS_WRAP7, D3DRS_COLORWRITEENABLE, D3DRS_BLENDOP,
	D3DRS_SCISSORTESTENABLE, D3DRS_SLOPESCALEDEPTHBIAS, D3DRS_ANTIALIASEDLINEENABLE,
	D3DRS_TWOSIDEDSTENCILMODE, D3DRS_CCW_STENCILFAIL, D3DRS_CCW_STENCILZFAIL,
	D3DRS_CCW_STENCILPASS, D3DRS_CCW_STENCILFUNC, D3DRS_COLORWRITEENABLE1,
	D3DRS_COLORWRITEENABLE2, D3DRS_COLORWRITEENABLE3, D3DRS_BLENDFACTOR,
	D3DRS_SRGBWRITEENABLE, D3DRS_DEPTHBIAS, D3DRS_SEPARATEALPHABLENDENABLE,
	D3DRS_SRCBLENDALPHA, D3DRS_DESTBLENDALPHA, D3DRS_BLENDOPALPHA,
};

} // namespace

D11StateBlock9::D11StateBlock9(ProxyD3D11Device9 *dev) : m_dev(dev)
{
	if (m_dev) m_dev->AddRef();
}

D11StateBlock9::~D11StateBlock9()
{
	ReleaseRefs();
	if (m_dev) m_dev->Release();
}

void D11StateBlock9::InitStandardMask(D3DSTATEBLOCKTYPE type)
{
	if (type != D3DSBT_PIXELSTATE) {
		for (D3DRENDERSTATETYPE rs : kVertexRs)
			SetStateBit256(m_snap.rsMask, static_cast<uint32_t>(rs));
	}
	if (type != D3DSBT_VERTEXSTATE) {
		for (D3DRENDERSTATETYPE rs : kPixelRs)
			SetStateBit256(m_snap.rsMask, static_cast<uint32_t>(rs));
	}

	if (type != D3DSBT_VERTEXSTATE) {
		static constexpr D3DTEXTURESTAGESTATETYPE kPixelTss[] = {
			D3DTSS_COLOROP, D3DTSS_COLORARG1, D3DTSS_COLORARG2, D3DTSS_COLORARG0,
			D3DTSS_ALPHAOP, D3DTSS_ALPHAARG1, D3DTSS_ALPHAARG2, D3DTSS_ALPHAARG0,
			D3DTSS_RESULTARG, D3DTSS_CONSTANT,
		};
		static constexpr D3DSAMPLERSTATETYPE kPixelSmp[] = {
			D3DSAMP_ADDRESSU, D3DSAMP_ADDRESSV, D3DSAMP_ADDRESSW, D3DSAMP_BORDERCOLOR,
			D3DSAMP_MAGFILTER, D3DSAMP_MINFILTER, D3DSAMP_MIPFILTER,
			D3DSAMP_MIPMAPLODBIAS, D3DSAMP_MAXMIPLEVEL, D3DSAMP_MAXANISOTROPY,
			D3DSAMP_SRGBTEXTURE, D3DSAMP_ELEMENTINDEX,
		};
		for (int s = 0; s < 4; ++s) {
			for (auto t : kPixelTss) m_snap.tssMask[s] |= (1ull << static_cast<uint32_t>(t));
		}
		for (int s = 0; s < 8; ++s) {
			for (auto k : kPixelSmp) m_snap.smpMask[s] |= static_cast<uint16_t>(1u << static_cast<uint32_t>(k));
		}
		m_snap.hasPs = true;
		for (int i = 0; i < 4; ++i) m_snap.psConstMask[i] = ~0ull;
		m_snap.psConstBMask = 0xFFFFu;
	}
	if (type != D3DSBT_PIXELSTATE) {
		for (int s = 0; s < 4; ++s) {
			m_snap.tssMask[s] |= (1ull << D3DTSS_TEXCOORDINDEX) | (1ull << D3DTSS_TEXTURETRANSFORMFLAGS);
		}
		for (int s = 0; s < 8; ++s) {
			m_snap.smpMask[s] |= static_cast<uint16_t>(1u << D3DSAMP_DMAPOFFSET);
		}
		m_snap.hasVdecl    = true;
		m_snap.hasFvf      = true;
		m_snap.hasVs       = true;
		m_snap.lightMask   = 0xFFu;
		m_snap.lightEnMask = 0xFFu;
		for (int i = 0; i < 4; ++i) m_snap.vsConstMask[i] = ~0ull;
		m_snap.vsConstBMask = 0xFFFFu;
	}
	if (type == D3DSBT_ALL) {
		m_snap.texMask     = 0xFFu;
		m_snap.vbMask      = 0x0Fu;
		m_snap.hasIb       = true;
		m_snap.hasMaterial = true;
		m_snap.xfMask      = 0x7Fu; // W, V, P, Tex0..3
		m_snap.hasVp       = true;
		m_snap.hasScissor  = true;
	}
}

HRESULT STDMETHODCALLTYPE D11StateBlock9::QueryInterface(REFIID riid, void **ppv)
{
	if (!ppv) return E_POINTER;
	if (riid == IID_IUnknown || riid == IID_IDirect3DStateBlock9) {
		*ppv = static_cast<IDirect3DStateBlock9 *>(this);
		AddRef();
		return S_OK;
	}
	*ppv = nullptr;
	return E_NOINTERFACE;
}

ULONG STDMETHODCALLTYPE D11StateBlock9::AddRef()
{
	return static_cast<ULONG>(InterlockedIncrement(&m_ref));
}

ULONG STDMETHODCALLTYPE D11StateBlock9::Release()
{
	const ULONG r = static_cast<ULONG>(InterlockedDecrement(&m_ref));
	if (r == 0) delete this;
	return r;
}

HRESULT STDMETHODCALLTYPE D11StateBlock9::GetDevice(IDirect3DDevice9 **pp)
{
	if (!pp) return D3DERR_INVALIDCALL;
	*pp = m_dev;
	if (m_dev) m_dev->AddRef();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE D11StateBlock9::Capture()
{
	if (m_dev) m_dev->CaptureState(m_snap);
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE D11StateBlock9::Apply()
{
	if (m_dev) m_dev->ApplyState(m_snap);
	return D3D_OK;
}

void D11StateBlock9::ReleaseRefs()
{
	for (int i = 0; i < 8; ++i) {
		if (m_snap.tex[i]) { ReleaseTexPrivate(m_snap.tex[i]); m_snap.tex[i] = nullptr; }
	}
	for (int i = 0; i < 4; ++i) {
		if (m_snap.vb[i])  { m_snap.vb[i]->ReleasePrivate();   m_snap.vb[i]  = nullptr; }
	}
	if (m_snap.ib)    { m_snap.ib->ReleasePrivate();    m_snap.ib    = nullptr; }
	if (m_snap.vdecl) { m_snap.vdecl->ReleasePrivate(); m_snap.vdecl = nullptr; }
	if (m_snap.vs)    { m_snap.vs->ReleasePrivate();    m_snap.vs    = nullptr; }
	if (m_snap.ps)    { m_snap.ps->ReleasePrivate();    m_snap.ps    = nullptr; }
}

void ProxyD3D11Device9::FlushRwDirtyStatesIfPending()
{
	if (!SentinelEnv().isGta10US || m_recordingSb || m_inRwFlush || __readfsdword(0x24u) != m_simThreadId) return;
	if ((*reinterpret_cast<const uint32_t *>(gta::kRwD3D9DirtyRsCount) |
	     *reinterpret_cast<const uint32_t *>(gta::kRwD3D9DirtyTssCount)) == 0u) return;
	m_inRwFlush = true;
	reinterpret_cast<void(__cdecl *)()>(gta::kRwD3D9RenderStateFlush)();
	m_inRwFlush = false;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::CreateStateBlock(D3DSTATEBLOCKTYPE type, IDirect3DStateBlock9 **pp)
{
	if (!pp) return D3DERR_INVALIDCALL;
	FlushRwDirtyStatesIfPending();
	ApiLockGuard lock(&m_apiLock);
	auto *sb = new D11StateBlock9(this);
	sb->InitStandardMask(type);
	sb->Capture();
	*pp = sb;
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::BeginStateBlock()
{
	ApiLockGuard lock(&m_apiLock);
	if (m_recordingSb) m_recordingSb->Release();
	m_recordingSb = new D11StateBlock9(this);
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::EndStateBlock(IDirect3DStateBlock9 **pp)
{
	ApiLockGuard lock(&m_apiLock);
	if (!m_recordingSb) return D3DERR_INVALIDCALL;
	D11StateBlock9 *sb = m_recordingSb;
	m_recordingSb = nullptr;
	if (pp) *pp = sb;
	else sb->Release();
	return D3D_OK;
}

void ProxyD3D11Device9::CaptureState(StateSnapshot &out)
{
	FlushRwDirtyStatesIfPending();
	ApiLockGuard lock(&m_apiLock);
	for (uint32_t s = 0; s < 256u; ++s) {
		if (HasStateBit256(out.rsMask, s))
			out.rs[s] = m_rs[s];
	}
	for (uint32_t st = 0; st < 8u; ++st) {
		if (st < 4u && out.tssMask[st]) {
			for (uint32_t t = 0; t < 33u; ++t)
				if (out.tssMask[st] & (1ull << t)) out.tss[st][t] = m_tss[st][t];
		}
		if (out.smpMask[st]) {
			for (uint32_t k = 0; k < 16u; ++k)
				if (out.smpMask[st] & (1u << k)) out.smp[st][k] = m_smp[st][k];
		}
		if (out.texMask & (1u << st)) {
			AddRefTexPrivate(m_tex[st]);
			ReleaseTexPrivate(out.tex[st]);
			out.tex[st] = m_tex[st];
		}
		if (st < 4u && (out.vbMask & (1u << st))) {
			if (m_vb[st]) m_vb[st]->AddRefPrivate();
			if (out.vb[st]) out.vb[st]->ReleasePrivate();
			out.vb[st]       = m_vb[st];
			out.vbOff[st]    = m_vbOff[st];
			out.vbStride[st] = m_vbStride[st];
		}
	}
	if (out.hasIb) {
		if (m_ib) m_ib->AddRefPrivate();
		if (out.ib) out.ib->ReleasePrivate();
		out.ib = m_ib;
	}
	if (out.hasVdecl) {
		if (m_vdecl) m_vdecl->AddRefPrivate();
		if (out.vdecl) out.vdecl->ReleasePrivate();
		out.vdecl = m_vdecl;
	}
	if (out.hasFvf) out.fvf = m_fvf;
	if (out.hasVs) {
		if (m_vs) m_vs->AddRefPrivate();
		if (out.vs) out.vs->ReleasePrivate();
		out.vs = m_vs;
	}
	if (out.hasPs) {
		if (m_ps) m_ps->AddRefPrivate();
		if (out.ps) out.ps->ReleasePrivate();
		out.ps = m_ps;
	}
	if (out.xfMask & (1u << 0)) out.world = m_world;
	if (out.xfMask & (1u << 1)) out.view  = m_view;
	if (out.xfMask & (1u << 2)) out.proj  = m_proj;
	for (int s = 0; s < 4; ++s) {
		if (out.xfMask & (1u << (3 + s))) out.texMat[s] = m_texMat[s];
	}
	if (out.hasMaterial) out.material = m_material;
	for (DWORD i = 0; i < 8u; ++i) {
		if (out.lightMask & (1u << i))   GetLightImpl(i, out.lights[i]);
		if (out.lightEnMask & (1u << i)) GetLightEnableImpl(i, out.lightEn[i]);
	}
	if (out.hasVp)      out.vp      = m_vp;
	if (out.hasScissor) out.scissor = m_scissor;

	if ((out.vsConstMask[0] & out.vsConstMask[1] & out.vsConstMask[2] & out.vsConstMask[3]) == ~0ull) {
		memcpy(out.vsConstF, m_vsConstF, sizeof(m_vsConstF));
	} else {
		for (uint32_t r = 0; r < 256u; ++r)
			if (HasStateBit256(out.vsConstMask, r)) memcpy(&out.vsConstF[r * 4u], &m_vsConstF[r * 4u], 16);
	}
	if ((out.psConstMask[0] & out.psConstMask[1] & out.psConstMask[2] & out.psConstMask[3]) == ~0ull) {
		memcpy(out.psConstF, m_psConstF, sizeof(m_psConstF));
	} else {
		for (uint32_t r = 0; r < 256u; ++r)
			if (HasStateBit256(out.psConstMask, r)) memcpy(&out.psConstF[r * 4u], &m_psConstF[r * 4u], 16);
	}
	if (out.vsConstBMask) out.vsConstB = static_cast<uint16_t>((out.vsConstB & ~out.vsConstBMask) | (m_vsConstB & out.vsConstBMask));
	if (out.psConstBMask) out.psConstB = static_cast<uint16_t>((out.psConstB & ~out.psConstBMask) | (m_psConstB & out.psConstBMask));
}

void ProxyD3D11Device9::ApplyState(const StateSnapshot &in)
{
	for (uint32_t s = 0; s < 256u; ++s) {
		if (HasStateBit256(in.rsMask, s) && m_rs[s] != in.rs[s])
			SetRenderState(static_cast<D3DRENDERSTATETYPE>(s), in.rs[s]);
	}
	for (DWORD st = 0; st < 8u; ++st) {
		if ((in.texMask & (1u << st)) && m_tex[st] != in.tex[st]) SetTexture(st, in.tex[st]);
		if (st < 4u && in.tssMask[st]) {
			for (uint32_t t = 0; t < 33u; ++t) {
				if ((in.tssMask[st] & (1ull << t)) && m_tss[st][t] != in.tss[st][t])
					SetTextureStageState(st, static_cast<D3DTEXTURESTAGESTATETYPE>(t), in.tss[st][t]);
			}
		}
		if (in.smpMask[st]) {
			for (uint32_t k = 0; k < 16u; ++k) {
				if ((in.smpMask[st] & (1u << k)) && m_smp[st][k] != in.smp[st][k])
					SetSamplerState(st, static_cast<D3DSAMPLERSTATETYPE>(k), in.smp[st][k]);
			}
		}
		if (st < 4u && (in.vbMask & (1u << st)) &&
		    (m_vb[st] != in.vb[st] || m_vbOff[st] != in.vbOff[st] || m_vbStride[st] != in.vbStride[st]))
			SetStreamSource(st, in.vb[st], in.vbOff[st], in.vbStride[st]);
	}
	if (in.hasIb && m_ib != in.ib) SetIndices(in.ib);
	if (in.hasVdecl && in.vdecl) { if (m_vdecl != in.vdecl) SetVertexDeclaration(in.vdecl); }
	else if (in.hasFvf && in.fvf) { if (m_fvf != in.fvf || m_vdecl != nullptr) SetFVF(in.fvf); }
	else if (in.hasVdecl && m_vdecl != nullptr) SetVertexDeclaration(nullptr);
	if (in.hasVs && m_vs != in.vs) SetVertexShader(in.vs);
	if (in.hasPs && m_ps != in.ps) SetPixelShader(in.ps);
	if (in.xfMask & (1u << 0)) SetTransform(D3DTS_WORLD,      &in.world);
	if (in.xfMask & (1u << 1)) SetTransform(D3DTS_VIEW,       &in.view);
	if (in.xfMask & (1u << 2)) SetTransform(D3DTS_PROJECTION, &in.proj);
	for (int s = 0; s < 4; ++s) {
		if (in.xfMask & (1u << (3 + s)))
			SetTransform(static_cast<D3DTRANSFORMSTATETYPE>(D3DTS_TEXTURE0 + s), &in.texMat[s]);
	}
	if (in.hasMaterial) SetMaterial(&in.material);
	for (DWORD i = 0; i < 8u; ++i) {
		if (in.lightMask & (1u << i))   SetLight(i, &in.lights[i]);
		if (in.lightEnMask & (1u << i)) LightEnable(i, in.lightEn[i] ? TRUE : FALSE);
	}
	if (in.hasVp)      SetViewport(&in.vp);
	if (in.hasScissor) SetScissorRect(&in.scissor);

	// Apply contiguous runs of recorded VS/PS float constants so partial StateBlocks never clobber unrecorded regs.
	auto applyConstRuns = [&](const uint64_t mask[4], const float *arr, const float *cur, bool isPs) {
		if ((mask[0] & mask[1] & mask[2] & mask[3]) == ~0ull && memcmp(arr, cur, 256u * 16u) == 0)
			return;
		uint32_t r = 0;
		while (r < 256u) {
			if (!HasStateBit256(mask, r)) { ++r; continue; }
			const uint32_t start = r;
			while (r < 256u && HasStateBit256(mask, r)) ++r;
			if (memcmp(&arr[start * 4u], &cur[start * 4u], (r - start) * 16u) == 0) continue;
			if (isPs) SetPixelShaderConstantF(start, &arr[start * 4u], r - start);
			else      SetVertexShaderConstantF(start, &arr[start * 4u], r - start);
		}
	};
	applyConstRuns(in.vsConstMask, in.vsConstF, m_vsConstF, false);
	applyConstRuns(in.psConstMask, in.psConstF, m_psConstF, true);
	auto applyBoolMask = [&](uint16_t mask, uint16_t vals, uint32_t cur, bool isPs) {
		if (!mask) return;
		const uint32_t target = (cur & ~static_cast<uint32_t>(mask)) | (static_cast<uint32_t>(vals) & static_cast<uint32_t>(mask));
		if (target == cur) return;
		BOOL tmp[16]{};
		for (uint32_t i = 0; i < 16u; ++i) tmp[i] = ((target & (1u << i)) != 0u) ? TRUE : FALSE;
		if (isPs) SetPixelShaderConstantB(0, tmp, 16);
		else      SetVertexShaderConstantB(0, tmp, 16);
	};
	applyBoolMask(in.vsConstBMask, in.vsConstB, m_vsConstB, false);
	applyBoolMask(in.psConstBMask, in.psConstB, m_psConstB, true);
}

void ProxyD3D11Device9::ResetLightStore()
{
	memset(m_lights, 0, sizeof(m_lights));
	memset(m_lightEn, 0, sizeof(m_lightEn));
	for (uint32_t s = 0; s < 8u; ++s) m_hwLightOwner[s] = 0xFFFFFFFFu;
	m_lightStore.clear();
	m_lightStoreEn.clear();
}

void ProxyD3D11Device9::SetLightImpl(DWORD idx, const D3DLIGHT9 &light)
{
	if (idx >= 65536u) return;
	if (idx >= m_lightStore.size()) {
		m_lightStore.resize(idx + 1u, D3DLIGHT9{});
		m_lightStoreEn.resize(idx + 1u, 0u);
	}
	const bool unchanged = (memcmp(&m_lightStore[idx], &light, sizeof(light)) == 0);
	m_lightStore[idx] = light;
	for (DWORD hw = 0; hw < 8u; ++hw) {
		if (m_hwLightOwner[hw] == idx) {
			if (!unchanged || memcmp(&m_lights[hw], &light, sizeof(light)) != 0) {
				m_lights[hw] = light;
				Cmd().Emit(CmdOp::SetLight, CmdSetLight{ hw, light });
			}
			return;
		}
	}
}

bool ProxyD3D11Device9::GetLightImpl(DWORD idx, D3DLIGHT9 &out) const
{
	if (idx >= m_lightStore.size()) {
		if (idx < 8u) { out = D3DLIGHT9{}; return true; }
		return false;
	}
	out = m_lightStore[idx];
	return true;
}

void ProxyD3D11Device9::LightEnableImpl(DWORD idx, bool en)
{
	if (idx >= 65536u) return;
	if (idx >= m_lightStoreEn.size()) {
		m_lightStore.resize(idx + 1u, D3DLIGHT9{});
		m_lightStoreEn.resize(idx + 1u, 0u);
	}
	m_lightStoreEn[idx] = en ? 1u : 0u;
	DWORD mapped = 8u;
	for (DWORD hw = 0; hw < 8u; ++hw) {
		if (m_hwLightOwner[hw] == idx) { mapped = hw; break; }
	}
	if (en) {
		if (mapped < 8u) {
			if (!m_lightEn[mapped]) {
				m_lightEn[mapped] = true;
				Cmd().Emit(CmdOp::LightEnable, CmdSetU32{ mapped, 1u });
			}
			return;
		}
		DWORD hw = 8u;
		if (idx < 8u && m_hwLightOwner[idx] == 0xFFFFFFFFu) hw = idx;
		else {
			for (DWORD s = 0; s < 8u; ++s) { if (m_hwLightOwner[s] == 0xFFFFFFFFu) { hw = s; break; } }
		}
		if (hw >= 8u) hw = 7u;
		m_hwLightOwner[hw] = idx;
		if (memcmp(&m_lights[hw], &m_lightStore[idx], sizeof(D3DLIGHT9)) != 0) {
			m_lights[hw] = m_lightStore[idx];
			Cmd().Emit(CmdOp::SetLight, CmdSetLight{ hw, m_lights[hw] });
		}
		if (!m_lightEn[hw]) {
			m_lightEn[hw] = true;
			Cmd().Emit(CmdOp::LightEnable, CmdSetU32{ hw, 1u });
		}
	} else if (mapped < 8u) {
		m_hwLightOwner[mapped] = 0xFFFFFFFFu;
		if (m_lightEn[mapped]) {
			m_lightEn[mapped] = false;
			Cmd().Emit(CmdOp::LightEnable, CmdSetU32{ mapped, 0u });
		}
	}
}

bool ProxyD3D11Device9::GetLightEnableImpl(DWORD idx, bool &out) const
{
	if (idx >= m_lightStoreEn.size()) {
		out = false;
		return idx < 8u;
	}
	out = (m_lightStoreEn[idx] != 0u);
	return true;
}

} // namespace mc::gfx
