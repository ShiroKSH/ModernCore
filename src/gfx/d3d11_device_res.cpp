// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_device9.h"
#include "d3d11_formats.h"
#include "d3d11_shaders.h"
#include "../core/debug_diag.h"
#include "../core/debug_session.h"
#include "../core/log.h"

#include <algorithm>
#include <intrin.h>
#include <stdio.h>
#include <string.h>

namespace mc::gfx {

namespace {

UINT ComputeMipLevels(UINT w, UINT h, UINT req)
{
	UINT maxM = 1;
	UINT tw = w, th = h;
	while (tw > 1u || th > 1u) {
		tw = (std::max)(1u, tw >> 1);
		th = (std::max)(1u, th >> 1);
		++maxM;
	}
	if (req == 0 || req > maxM) return maxM;
	return req;
}

size_t CountShaderDwords(const DWORD *func)
{
	if (!func) return 0;
	const DWORD ver = func[0];
	const uint32_t maj = (ver >> 8) & 0xFFu;
	size_t i = 1;
	while (i < 65536u) {
		const DWORD tok = func[i++];
		const uint32_t op = tok & 0xFFFFu;
		if (op == 0xFFFFu) return i;
		if (op == 0xFFFEu) {
			i += (tok >> 16) & 0x7FFFu;
			continue;
		}
		if (maj >= 2u) {
			i += (tok >> 24) & 0xFu;
		} else if (op == D3DSIO_DEF) {
			i += 5u;
		} else {
			while (i < 65536u && (func[i] & 0x80000000u) != 0u) ++i;
		}
	}
	return 0;
}

} // namespace

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::CreateTexture(UINT w, UINT h, UINT levels, DWORD usage,
                                                           D3DFORMAT fmt, D3DPOOL pool,
                                                           IDirect3DTexture9 **pp, HANDLE *pShared)
{
	if (!pp) return D3DERR_INVALIDCALL;
	*pp = nullptr;
	ID3D11Device *dev = m_presenter.Device();
	if (!dev) {
		if (ShouldLogAnomaly(Diag().texCreateFail, 8u)) LogWarn("CreateTexture failed: no D3D11 device (%ux%u fmt=0x%X)", w, h, static_cast<unsigned>(fmt));
		return D3DERR_DEVICELOST;
	}
	if (w == 0) w = 1;
	if (h == 0) h = 1;

	// Arizona RP CEF publishes browser HUD via D3D9Ex legacy KMT shared handles.
	if (pShared && *pShared) {
		ID3D11Texture2D *sharedTex = nullptr;
		if (SUCCEEDED(dev->OpenSharedResource(*pShared, IID_PPV_ARGS(&sharedTex))) && sharedTex) {
			D3D11_TEXTURE2D_DESC td{};
			sharedTex->GetDesc(&td);
			ID3D11ShaderResourceView *srv = nullptr;
			dev->CreateShaderResourceView(sharedTex, nullptr, &srv);
			*pp = new D11Texture9(this, sharedTex, srv, td.Width, td.Height, td.MipLevels,
			                      usage, fmt, pool, false);
			if (srv) srv->Release();
			sharedTex->Release();
			return D3D_OK;
		}
	}

	const bool isRT  = (usage & D3DUSAGE_RENDERTARGET) != 0, isDS = (usage & D3DUSAGE_DEPTHSTENCIL) != 0;
	const FormatInfo fi = GetFormatInfo(fmt, isRT, w, h);
	bool isGen = ((usage & D3DUSAGE_AUTOGENMIPMAP) != 0) && !fi.isBlockCompressed && !fi.isDepth && !isDS && (fi.rtvFmt != DXGI_FORMAT_UNKNOWN);
	const bool virtGpu = m_presenter.IsVirtualGpu(), isDyn = (usage & D3DUSAGE_DYNAMIC) != 0;
	const bool isGpuMippable = !virtGpu && !isDyn && !fi.isBlockCompressed && !fi.isDepth && !isDS &&
	                           (fi.texFmt == DXGI_FORMAT_B8G8R8A8_UNORM || fi.texFmt == DXGI_FORMAT_B8G8R8X8_UNORM || fi.texFmt == DXGI_FORMAT_R8G8B8A8_UNORM);
	UINT mips = isGen ? ComputeMipLevels(w, h, 0)
		: ((fi.isBlockCompressed && (usage & D3DUSAGE_AUTOGENMIPMAP) != 0 && levels == 0u) ? 1u : ComputeMipLevels(w, h, levels));
	bool canGenMips = isGen || (isGpuMippable && mips > 1u);

	D3D11_TEXTURE2D_DESC td{};
	td.Width = w; td.Height = h; td.MipLevels = mips; td.ArraySize = 1; td.Format = fi.texFmt;
	td.SampleDesc = { 1, 0 }; td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
	if (isDS || fi.isDepth) td.BindFlags |= D3D11_BIND_DEPTH_STENCIL;
	else if (isRT || canGenMips || (isGpuMippable && w <= 512u && h <= 512u)) td.BindFlags |= D3D11_BIND_RENDER_TARGET;
	if (canGenMips) td.MiscFlags |= D3D11_RESOURCE_MISC_GENERATE_MIPS;

	const bool poolable = !virtGpu && !isRT && !isDS && !fi.isDepth && !isGen;
	bool wantMip0 = (mips > 1u && !isGen && !isRT && !isDS);
	const Tex2DPoolKey pkey{ w, h, mips, fi.texFmt, fi.srvFmt, td.BindFlags, td.MiscFlags, wantMip0 };
	ID3D11Texture2D *tex = nullptr; ID3D11ShaderResourceView *srv = nullptr, *srvMip0 = nullptr;
	const bool fromPool = poolable && AcquirePooledTex(pkey, tex, srv, srvMip0);
	if (!fromPool) {
		LARGE_INTEGER tc0{}, tc1{};
		const bool trackSim = (__readfsdword(0x24u) == m_simThreadId);
		if (trackSim) QueryPerformanceCounter(&tc0);
		HRESULT hr = dev->CreateTexture2D(&td, nullptr, &tex);
		if ((FAILED(hr) || !tex) && !isRT && !isDS && !fi.isDepth && ((td.MiscFlags & D3D11_RESOURCE_MISC_GENERATE_MIPS) != 0u || (td.BindFlags & D3D11_BIND_RENDER_TARGET) != 0u)) {
			if (isGen && levels == 0u) { mips = 1u; td.MipLevels = 1u; wantMip0 = false; }
			td.MiscFlags &= ~D3D11_RESOURCE_MISC_GENERATE_MIPS; td.BindFlags = D3D11_BIND_SHADER_RESOURCE; isGen = false; canGenMips = false;
			hr = dev->CreateTexture2D(&td, nullptr, &tex);
		}
		if (trackSim) {
			QueryPerformanceCounter(&tc1); const uint64_t dq = static_cast<uint64_t>(tc1.QuadPart - tc0.QuadPart);
			Diag().simTexCrQpc += dq; ++Diag().simTexCrCnt;
			if (IsDebugSessionActive()) { static LARGE_INTEGER fq{}; if (!fq.QuadPart) QueryPerformanceFrequency(&fq); DebugSessionRecordTexCreate(w, h, static_cast<uint32_t>(fmt), mips, fq.QuadPart ? static_cast<float>(static_cast<double>(dq) * 1000.0 / static_cast<double>(fq.QuadPart)) : 0.0f); }
		}
		if (FAILED(hr) || !tex) {
			if (ShouldLogAnomaly(Diag().texCreateFail, 16u)) {
				LogWarn("CreateTexture failed (%ux%u mips=%u usage=0x%X fmt=0x%X dxgi=%u hr=0x%08X)",
				        w, h, mips, static_cast<unsigned>(usage), static_cast<unsigned>(fmt),
				        static_cast<unsigned>(td.Format), static_cast<unsigned>(hr));
			}
			return D3DERR_OUTOFVIDEOMEMORY;
		}
		D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
		sd.Format = fi.srvFmt; sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D; sd.Texture2D.MipLevels = mips;
		dev->CreateShaderResourceView(tex, &sd, &srv);
		if (wantMip0) { sd.Texture2D.MipLevels = 1u; dev->CreateShaderResourceView(tex, &sd, &srvMip0); }
	}
	auto *outTex = new D11Texture9(this, tex, srv, w, h, mips, usage, fmt, pool, fi.needsCpuConv, srvMip0, isGen, canGenMips);
	if (poolable && (td.MiscFlags == pkey.miscFlags && td.BindFlags == pkey.bindFlags)) outTex->MarkPoolable(fi.texFmt, fi.srvFmt, td.BindFlags, td.MiscFlags, fromPool);
	*pp = outTex;
	if (srvMip0) srvMip0->Release();
	if (srv) srv->Release();
	tex->Release();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::CreateCubeTexture(UINT edge, UINT levels, DWORD usage,
                                                               D3DFORMAT fmt, D3DPOOL pool,
                                                               IDirect3DCubeTexture9 **pp, HANDLE *)
{
	if (!pp) return D3DERR_INVALIDCALL;
	*pp = nullptr;
	ID3D11Device *dev = m_presenter.Device();
	if (!dev) return D3DERR_DEVICELOST;

	if (edge == 0) edge = 1;
	const FormatInfo fi = GetFormatInfo(fmt, (usage & D3DUSAGE_RENDERTARGET) != 0, edge, edge);
	const UINT mips = ComputeMipLevels(edge, edge, levels);

	D3D11_TEXTURE2D_DESC td{};
	td.Width      = edge;
	td.Height     = edge;
	td.MipLevels  = mips;
	td.ArraySize  = 6;
	td.Format     = fi.texFmt;
	td.SampleDesc = { 1, 0 };
	td.Usage      = D3D11_USAGE_DEFAULT;
	const bool isRT = (usage & D3DUSAGE_RENDERTARGET) != 0;
	td.BindFlags  = D3D11_BIND_SHADER_RESOURCE | (isRT ? D3D11_BIND_RENDER_TARGET : 0u);
	td.MiscFlags  = D3D11_RESOURCE_MISC_TEXTURECUBE;

	ID3D11Texture2D *tex = nullptr;
	if (FAILED(dev->CreateTexture2D(&td, nullptr, &tex)) || !tex)
		return D3DERR_OUTOFVIDEOMEMORY;

	ID3D11ShaderResourceView *srv = nullptr;
	D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
	sd.Format                      = fi.srvFmt;
	sd.ViewDimension               = D3D11_SRV_DIMENSION_TEXTURECUBE;
	sd.TextureCube.MostDetailedMip = 0;
	sd.TextureCube.MipLevels       = mips;
	dev->CreateShaderResourceView(tex, &sd, &srv);

	*pp = new D11CubeTexture9(this, tex, srv, edge, mips, usage, fmt, pool, fi.needsCpuConv);
	if (srv) srv->Release();
	tex->Release();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::CreateVertexBuffer(UINT len, DWORD usage, DWORD fvf,
                                                                D3DPOOL pool, IDirect3DVertexBuffer9 **pp, HANDLE *)
{
	if (!pp) return D3DERR_INVALIDCALL;
	*pp = nullptr;
	ID3D11Device *dev = m_presenter.Device();
	if (!dev) return D3DERR_DEVICELOST;

	if (len == 0) len = 64u;
	const bool isDyn = (usage & D3DUSAGE_DYNAMIC) != 0;
	D3D11_BUFFER_DESC bd{};
	bd.ByteWidth      = (len + 15u) & ~15u;
	bd.Usage          = isDyn ? D3D11_USAGE_DYNAMIC : D3D11_USAGE_DEFAULT;
	bd.BindFlags      = D3D11_BIND_VERTEX_BUFFER;
	bd.CPUAccessFlags = isDyn ? D3D11_CPU_ACCESS_WRITE : 0u;

	ID3D11Buffer *buf = nullptr;
	if (FAILED(dev->CreateBuffer(&bd, nullptr, &buf)) || !buf)
		return D3DERR_OUTOFVIDEOMEMORY;

	*pp = new D11VertexBuffer9(this, buf, len, usage, fvf, pool);
	buf->Release();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::CreateIndexBuffer(UINT len, DWORD usage, D3DFORMAT fmt,
                                                               D3DPOOL pool, IDirect3DIndexBuffer9 **pp, HANDLE *)
{
	if (!pp) return D3DERR_INVALIDCALL;
	*pp = nullptr;
	ID3D11Device *dev = m_presenter.Device();
	if (!dev) return D3DERR_DEVICELOST;

	if (len == 0) len = 64u;
	const bool isDyn = (usage & D3DUSAGE_DYNAMIC) != 0;
	D3D11_BUFFER_DESC bd{};
	bd.ByteWidth      = (len + 15u) & ~15u;
	bd.Usage          = isDyn ? D3D11_USAGE_DYNAMIC : D3D11_USAGE_DEFAULT;
	bd.BindFlags      = D3D11_BIND_INDEX_BUFFER;
	bd.CPUAccessFlags = isDyn ? D3D11_CPU_ACCESS_WRITE : 0u;

	ID3D11Buffer *buf = nullptr;
	if (FAILED(dev->CreateBuffer(&bd, nullptr, &buf)) || !buf)
		return D3DERR_OUTOFVIDEOMEMORY;

	*pp = new D11IndexBuffer9(this, buf, len, usage, fmt, pool);
	buf->Release();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::CreateRenderTarget(UINT w, UINT h, D3DFORMAT fmt,
                                                                D3DMULTISAMPLE_TYPE msType, DWORD msQual, BOOL,
                                                                IDirect3DSurface9 **pp, HANDLE *)
{
	if (!pp) return D3DERR_INVALIDCALL;
	*pp = nullptr;
	ID3D11Device *dev = m_presenter.Device();
	if (!dev) return D3DERR_DEVICELOST;

	const FormatInfo fi = GetFormatInfo(fmt, true, w, h);
	const UINT msaaCount = ResolveMsaaSampleCount(msType, msQual, fi.texFmt);
	const bool isMsaa = (msaaCount > 1u);
	D3D11_TEXTURE2D_DESC td{ (std::max)(1u, w), (std::max)(1u, h), 1u, 1u, fi.texFmt, { msaaCount, 0u },
	                         D3D11_USAGE_DEFAULT, D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE, 0u, 0u };
	ID3D11Texture2D *tex = nullptr;
	if (FAILED(dev->CreateTexture2D(&td, nullptr, &tex)) || !tex) return D3DERR_OUTOFVIDEOMEMORY;
	ID3D11RenderTargetView *rtv = nullptr; ID3D11ShaderResourceView *srv = nullptr;
	D3D11_RENDER_TARGET_VIEW_DESC rtvd{}; rtvd.Format = fi.rtvFmt != DXGI_FORMAT_UNKNOWN ? fi.rtvFmt : fi.texFmt;
	rtvd.ViewDimension = isMsaa ? D3D11_RTV_DIMENSION_TEXTURE2DMS : D3D11_RTV_DIMENSION_TEXTURE2D;
	D3D11_SHADER_RESOURCE_VIEW_DESC srvd{}; srvd.Format = fi.srvFmt;
	srvd.ViewDimension = isMsaa ? D3D11_SRV_DIMENSION_TEXTURE2DMS : D3D11_SRV_DIMENSION_TEXTURE2D;
	if (!isMsaa) srvd.Texture2D.MipLevels = 1;
	dev->CreateRenderTargetView(tex, &rtvd, &rtv); dev->CreateShaderResourceView(tex, &srvd, &srv);
	D3DSURFACE_DESC sd{ fmt, D3DRTYPE_SURFACE, D3DUSAGE_RENDERTARGET, D3DPOOL_DEFAULT, isMsaa ? msType : D3DMULTISAMPLE_NONE, isMsaa ? msQual : 0u, td.Width, td.Height };
	*pp = new D11Surface9(this, nullptr, tex, rtv, nullptr, srv, 0, sd, fi.needsCpuConv);
	if (rtv) rtv->Release(); if (srv) srv->Release(); tex->Release();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::CreateDepthStencilSurface(UINT w, UINT h, D3DFORMAT fmt,
                                                                       D3DMULTISAMPLE_TYPE msType, DWORD msQual, BOOL,
                                                                       IDirect3DSurface9 **pp, HANDLE *)
{
	if (!pp) return D3DERR_INVALIDCALL;
	*pp = nullptr;
	ID3D11Device *dev = m_presenter.Device();
	if (!dev) return D3DERR_DEVICELOST;

	const FormatInfo fi = GetFormatInfo(fmt, false, w, h);
	const DXGI_FORMAT dFmt = fi.isDepth ? fi.texFmt : DXGI_FORMAT_R32G8X24_TYPELESS;
	const UINT msaaCount = ResolveMsaaSampleCount(msType, msQual, dFmt);
	const bool isMsaa = (msaaCount > 1u);
	D3D11_TEXTURE2D_DESC td{ (std::max)(1u, w), (std::max)(1u, h), 1u, 1u, dFmt, { msaaCount, 0u },
	                         D3D11_USAGE_DEFAULT, D3D11_BIND_DEPTH_STENCIL, 0u, 0u };
	ID3D11Texture2D *tex = nullptr;
	if (FAILED(dev->CreateTexture2D(&td, nullptr, &tex)) || !tex) return D3DERR_OUTOFVIDEOMEMORY;
	D3D11_DEPTH_STENCIL_VIEW_DESC dsvd{};
	dsvd.Format        = fi.isDepth ? fi.dsvFmt : DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
	dsvd.ViewDimension = isMsaa ? D3D11_DSV_DIMENSION_TEXTURE2DMS : D3D11_DSV_DIMENSION_TEXTURE2D;
	ID3D11DepthStencilView *dsv = nullptr;
	dev->CreateDepthStencilView(tex, &dsvd, &dsv);
	D3DSURFACE_DESC sd{ fmt, D3DRTYPE_SURFACE, D3DUSAGE_DEPTHSTENCIL, D3DPOOL_DEFAULT, isMsaa ? msType : D3DMULTISAMPLE_NONE, isMsaa ? msQual : 0u, td.Width, td.Height };
	*pp = new D11Surface9(this, nullptr, tex, nullptr, dsv, nullptr, 0, sd, false);
	if (dsv) dsv->Release(); tex->Release();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::CreateOffscreenPlainSurface(UINT w, UINT h, D3DFORMAT fmt,
                                                                         D3DPOOL pool, IDirect3DSurface9 **pp, HANDLE *)
{
	if (!pp) return D3DERR_INVALIDCALL;
	D3DSURFACE_DESC sd{ fmt, D3DRTYPE_SURFACE, 0, pool, D3DMULTISAMPLE_NONE, 0, (std::max)(1u, w), (std::max)(1u, h) };
	const FormatInfo fi = GetFormatInfo(fmt, false, sd.Width, sd.Height);
	*pp = new D11Surface9(this, nullptr, nullptr, nullptr, nullptr, nullptr, 0, sd, fi.needsCpuConv);
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::UpdateSurface(IDirect3DSurface9 *src, CONST RECT *srcR,
                                                           IDirect3DSurface9 *dst, CONST POINT *dstP)
{
	auto *s = static_cast<D11Surface9 *>(src);
	auto *d = static_cast<D11Surface9 *>(dst);
	if (!s || !d) return D3DERR_INVALIDCALL;
	const LONG sw = srcR ? (srcR->right - srcR->left) : static_cast<LONG>(s->Desc().Width);
	const LONG sh = srcR ? (srcR->bottom - srcR->top) : static_cast<LONG>(s->Desc().Height);
	if (sw <= 0 || sh <= 0) return D3D_OK;
	RECT dr = dstP ? RECT{ dstP->x, dstP->y, dstP->x + sw, dstP->y + sh }
	               : RECT{ 0, 0, sw, sh };
	if (s->D3DTex() && d->D3DTex() && s->Desc().Format == d->Desc().Format) {
		D3D11_TEXTURE2D_DESC sTd{}, dTd{};
		s->D3DTex()->GetDesc(&sTd); d->D3DTex()->GetDesc(&dTd);
		if (sTd.Format == dTd.Format) return StretchRect(src, srcR, dst, &dr, D3DTEXF_NONE);
		if (TryGpuLoadSurfaceFromSurface(dst, &dr, src, srcR, D3DTEXF_NONE, 0)) return D3D_OK;
	}
	const uint32_t baseW = d->OwnerTex() ? d->OwnerTex()->Width()  : d->Desc().Width;
	const uint32_t baseH = d->OwnerTex() ? d->OwnerTex()->Height() : d->Desc().Height;
	const FormatInfo fi = GetFormatInfo(d->Desc().Format, false, baseW, baseH);
	if (dr.left < 0 || dr.top < 0 ||
	    static_cast<uint32_t>(dr.left) >= d->Desc().Width ||
	    static_cast<uint32_t>(dr.top)  >= d->Desc().Height) {
		return D3DERR_INVALIDCALL;
	}
	D3DLOCKED_RECT slr{}, dlr{};
	if (FAILED(s->LockRect(&slr, srcR, D3DLOCK_READONLY))) return D3DERR_INVALIDCALL;
	if (SUCCEEDED(d->LockRect(&dlr, &dr, 0))) {
		const uint32_t copyW = (std::min)(static_cast<uint32_t>(sw), d->Desc().Width - static_cast<uint32_t>(dr.left));
		const uint32_t copyH = (std::min)(static_cast<uint32_t>(sh), d->Desc().Height - static_cast<uint32_t>(dr.top));
		const uint32_t rows  = fi.isBlockCompressed ? ((copyH + 3u) / 4u) : copyH;
		const uint32_t rowBytes = fi.isBlockCompressed ? (((copyW + 3u) / 4u) * fi.bytesPerPixel) : (copyW * fi.bytesPerPixel);
		for (uint32_t y = 0; y < rows; ++y) {
			memcpy(static_cast<uint8_t *>(dlr.pBits) + static_cast<size_t>(y) * dlr.Pitch,
			       static_cast<const uint8_t *>(slr.pBits) + static_cast<size_t>(y) * slr.Pitch, rowBytes);
		}
		d->UnlockRect();
	}
	s->UnlockRect();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::UpdateTexture(IDirect3DBaseTexture9 *src, IDirect3DBaseTexture9 *dst)
{
	if (!src || !dst || src->GetType() != D3DRTYPE_TEXTURE || dst->GetType() != D3DRTYPE_TEXTURE)
		return D3DERR_INVALIDCALL;
	auto *st = static_cast<D11Texture9 *>(src);
	auto *dt = static_cast<D11Texture9 *>(dst);
	const UINT lvls = (std::min)(st->Levels(), dt->Levels());
	for (UINT l = 0; l < lvls; ++l) {
		if (st->Surface(l) && dt->Surface(l))
			StretchRect(st->Surface(l), nullptr, dt->Surface(l), nullptr, D3DTEXF_NONE);
	}
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetRenderTargetData(IDirect3DSurface9 *rt, IDirect3DSurface9 *dst)
{
	auto *s = static_cast<D11Surface9 *>(rt);
	auto *d = static_cast<D11Surface9 *>(dst);
	if (!s || !d || !s->D3DTex()) return D3DERR_INVALIDCALL;

	// Lazy GPU-backed GetRenderTargetData for offscreen RTs (e.g. SA-MP/Arizona 512x512 SetObjectMaterialText,
	// plates, previews): copy RT -> shadow GPU texture on GPU with ZERO synchronous Readback/Drain stalls!
	// If the caller later invokes UpdateSurface/D3DXLoadSurfaceFromSurface it stays 100% GPU-resident;
	// if it actually calls dst->LockRect()/GetDC() on CPU, LockRect performs the lazy readback on demand.
	const bool dstLazyOk = !d->NeedsCpuConv() || d->Desc().Format == D3DFMT_X8R8G8B8 || d->Desc().Format == D3DFMT_X8B8G8R8;
	if (s != m_mainColor && !s->NeedsCpuConv() && dstLazyOk &&
	    s->Desc().Format == d->Desc().Format && s->Desc().Width == d->Desc().Width && s->Desc().Height == d->Desc().Height) {
		D3D11_TEXTURE2D_DESC sd{}, dd{};
		s->D3DTex()->GetDesc(&sd);
		if (sd.SampleDesc.Count == 1u) {
			if (d->D3DTex()) d->D3DTex()->GetDesc(&dd);
			if (!d->D3DTex() || dd.Format != sd.Format || dd.Width != sd.Width || dd.Height != sd.Height) {
				ID3D11Texture2D *shadowTex = nullptr; ID3D11ShaderResourceView *shadowSrv = nullptr;
				if (AcquireShadowTex(sd.Width, sd.Height, sd.Format, shadowTex, shadowSrv)) {
					d->AttachGpuShadowTex(shadowTex, shadowSrv, true, sd.Format);
					if (shadowSrv) shadowSrv->Release();
					shadowTex->Release();
					dd.Format = sd.Format;
				}
			}
			if (d->D3DTex() && dd.Format == sd.Format) return StretchRect(rt, nullptr, dst, nullptr, D3DTEXF_NONE);
		}
	}

	ApiLockGuard lock(&m_apiLock);
	if (!ReadbackSurfaceToCpu(s, "GetRTData")) return E_FAIL;
	d->EnsureCpuBuf();
	const uint32_t h = (std::min)(s->Desc().Height, d->Desc().Height);
	const uint32_t row = (std::min)(static_cast<uint32_t>(s->CpuPitch()), static_cast<uint32_t>(d->CpuPitch()));
	for (uint32_t y = 0; y < h; ++y) {
		memcpy(d->CpuBuf().data() + static_cast<size_t>(y) * d->CpuPitch(),
		       s->CpuBuf().data() + static_cast<size_t>(y) * s->CpuPitch(), row);
	}
	d->ClearGpuWritten();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::CreateVertexDeclaration(CONST D3DVERTEXELEMENT9 *elems,
                                                                     IDirect3DVertexDeclaration9 **pp)
{
	if (!pp || !elems) return D3DERR_INVALIDCALL;
	*pp = new D11VertexDecl9(this, elems);
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::CreateVertexShader(CONST DWORD *func, IDirect3DVertexShader9 **pp)
{
	if (!pp || !func) return D3DERR_INVALIDCALL;
	const size_t n = CountShaderDwords(func);
	TranspiledShader ts{};
	TranspileD3D9Shader(m_presenter.Device(), func, n, ts);
	*pp = new D11VertexShader9(this, func, n, std::move(ts));
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::CreatePixelShader(CONST DWORD *func, IDirect3DPixelShader9 **pp)
{
	if (!pp || !func) return D3DERR_INVALIDCALL;
	const size_t n = CountShaderDwords(func);
	TranspiledShader ts{};
	TranspileD3D9Shader(m_presenter.Device(), func, n, ts);
	*pp = new D11PixelShader9(this, func, n, std::move(ts));
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::CreateQuery(D3DQUERYTYPE type, IDirect3DQuery9 **pp)
{
	if (!pp) return D3D_OK; // D3D9 queries support capability probes with pp == NULL.
	*pp = new D11Query9(this, type);
	return D3D_OK;
}

void ProxyD3D11Device9::RecordUploadBuffer(D11VertexBuffer9 *owner, ID3D11Buffer *buf, uint32_t off,
                                           const void *data, uint32_t size, bool isDyn, bool discard)
{
	if (__readfsdword(0x24u) != m_simThreadId) {
		if (!owner || !buf || !data || size == 0) return;
		AsyncUploadOp op{};
		op.kind = AsyncUploadKind::Vb; op.owner = owner; op.buf = buf;
		op.a = off; op.e = size; op.f0 = isDyn ? 1u : 0u; op.f1 = discard ? 1u : 0u;
		op.data.assign(static_cast<const uint8_t *>(data), static_cast<const uint8_t *>(data) + size);
		owner->AddRefPrivate();
		AcquireSRWLockExclusive(&m_asyncLock);
		m_asyncUploads.push_back(std::move(op));
		m_hasAsyncUploads.store(true, std::memory_order_release);
		ReleaseSRWLockExclusive(&m_asyncLock);
		return;
	}
	ApiLockGuard lock(&m_apiLock);
	FlushArenaIfNearFull(size);
	auto &cmd = Cmd();
	const uint32_t aOff = cmd.AllocArena(data, size);
	if (aOff == FrameCmdBuffer::kInvalidArenaOff) return;
	cmd.Retain(owner); if (!m_savedMainCmd && owner) owner->m_mainCmdWriteFrame = m_frameId.load(std::memory_order_relaxed);
	CmdUploadBuffer c{ buf, off, aOff, size, isDyn ? 1u : 0u, discard ? 1u : 0u };
	cmd.Emit(CmdOp::UploadBuffer, c);
}

void ProxyD3D11Device9::RecordUploadBuffer(D11IndexBuffer9 *owner, ID3D11Buffer *buf, uint32_t off,
                                           const void *data, uint32_t size, bool isDyn, bool discard)
{
	if (__readfsdword(0x24u) != m_simThreadId) {
		if (!owner || !buf || !data || size == 0) return;
		AsyncUploadOp op{};
		op.kind = AsyncUploadKind::Ib; op.owner = owner; op.buf = buf;
		op.a = off; op.e = size; op.f0 = isDyn ? 1u : 0u; op.f1 = discard ? 1u : 0u;
		op.data.assign(static_cast<const uint8_t *>(data), static_cast<const uint8_t *>(data) + size);
		owner->AddRefPrivate();
		AcquireSRWLockExclusive(&m_asyncLock);
		m_asyncUploads.push_back(std::move(op));
		m_hasAsyncUploads.store(true, std::memory_order_release);
		ReleaseSRWLockExclusive(&m_asyncLock);
		return;
	}
	ApiLockGuard lock(&m_apiLock);
	FlushArenaIfNearFull(size);
	auto &cmd = Cmd();
	const uint32_t aOff = cmd.AllocArena(data, size);
	if (aOff == FrameCmdBuffer::kInvalidArenaOff) return;
	cmd.Retain(owner); if (!m_savedMainCmd && owner) owner->m_mainCmdWriteFrame = m_frameId.load(std::memory_order_relaxed);
	CmdUploadBuffer c{ buf, off, aOff, size, isDyn ? 1u : 0u, discard ? 1u : 0u };
	cmd.Emit(CmdOp::UploadBuffer, c);
}

static bool EmitPooledTex2D(FrameCmdBuffer &cmd, D11Surface9 *owner, ID3D11Texture2D *tex, uint32_t subres,
                            uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint32_t rowPitch, uint8_t isBC,
                            uint8_t *extPtr, size_t extSz)
{
	struct DetachedTexBuf { uint8_t *ptr; size_t sz; };
	auto *blk = new (std::nothrow) DetachedTexBuf{ extPtr, extSz };
	if (!blk) { RawByteBufRecycle(extPtr, extSz); return false; }
	cmd.Retain(owner);
	const uint32_t rIdx = cmd.RetainCustom(blk, [](void *p) { auto *b = static_cast<DetachedTexBuf *>(p); RawByteBufRecycle(b->ptr, b->sz); delete b; });
	cmd.Emit(CmdOp::UploadTex2D, CmdUploadTex2D{ tex, subres, x, y, w, h, FrameCmdBuffer::kInvalidArenaOff, rowPitch, isBC, extPtr, rIdx });
	return true;
}

void ProxyD3D11Device9::RecordUploadTex2D(D11Surface9 *owner, ID3D11Texture2D *tex, uint32_t subres,
                                          uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                                          const void *data, uint32_t rowPitch, bool isBC)
{
	const uint32_t bytes = rowPitch * (isBC ? ((h + 3u) / 4u) : h);
	if (__readfsdword(0x24u) != m_simThreadId) {
		if (!owner || !tex || !data || bytes == 0) return;
		AsyncUploadOp op{};
		op.kind = AsyncUploadKind::Tex2D; op.owner = owner; op.tex = tex;
		op.a = subres; op.b = x; op.c = y; op.d = (w & 0xFFFFu) | (h << 16u); op.e = rowPitch;
		op.f0 = (isBC ? 1u : 0u) | ((x == 0u && y == 0u && w == owner->Desc().Width && h == owner->Desc().Height) ? 2u : 0u) | ((!isBC && owner->Desc().Format == D3DFMT_A8R8G8B8) ? 4u : 0u);
		op.data.assign(static_cast<const uint8_t *>(data), static_cast<const uint8_t *>(data) + bytes);
		owner->AddRefPrivate();
		AcquireSRWLockExclusive(&m_asyncLock); m_asyncUploads.push_back(std::move(op)); m_hasAsyncUploads.store(true, std::memory_order_release); ReleaseSRWLockExclusive(&m_asyncLock);
		return;
	}
	if (owner && owner->OwnerTex() && m_curCmd && owner->OwnerTex()->m_lastRetainFrame == m_curCmd->FrameSeq() &&
	    !TryRenameTexForMidFrameOverwrite(owner, tex, subres, x, y, w, h)) {
		FlushRetainedIfPending();
		m_suppressReplayThisFrame = true;
	}
	ApiLockGuard lock(&m_apiLock);
	const bool firstStatic = owner && !owner->WasUploadedOnce() && !owner->IsGpuWritten() &&
	                         !owner->IsMainBackBuffer() && ((owner->Desc().Usage & (D3DUSAGE_DYNAMIC | D3DUSAGE_RENDERTARGET)) == 0);
	if (firstStatic && m_presenter.EnqueueStaticTexUpload(owner, tex, subres, x, y, w, h, data, rowPitch, bytes, isBC)) { mc::DebugSessionRecordTexUploadPath(0u); return; }
	if (!m_savedMainCmd && owner) { const uint64_t f = m_frameId.load(std::memory_order_relaxed); owner->m_mainCmdWriteFrame = f; if (owner->OwnerTex()) owner->OwnerTex()->m_mainCmdWriteFrame = f; }
	const auto *srcU8 = static_cast<const uint8_t *>(data);
	const uint8_t *bufBase = owner ? owner->CpuBuf().data() : nullptr;
	const bool inOwnerBuf = bufBase && srcU8 >= bufBase && (static_cast<size_t>(srcU8 - bufBase) + bytes) <= owner->CpuBuf().size();
	const uint8_t texFl = (isBC ? 1u : 0u) |
	                      ((owner && x == 0u && y == 0u && w == owner->Desc().Width && h == owner->Desc().Height) ? 2u : 0u) |
	                      ((!isBC && owner && owner->Desc().Format == D3DFMT_A8R8G8B8) ? 4u : 0u);
	// Zero-copy COW share for >=64KB uploads: avoids 8-33MB CEF memcpy on UnlockRect while preserving dirty-rect pixels!
	if (owner && bytes >= 65536u && !owner->IsMainBackBuffer() && !owner->IsGpuWritten() && !owner->HasInflightUploads() && inOwnerBuf) {
		if (auto *blk = owner->CpuBuf().retainShare()) {
			auto &cmd = Cmd(); cmd.Retain(owner);
			const uint32_t rIdx = cmd.RetainCustom(blk, [](void *p) { static_cast<RawByteBuf::SharedBlock *>(p)->Release(); });
			cmd.Emit(CmdOp::UploadTex2D, CmdUploadTex2D{ tex, subres, x, y, w, h, FrameCmdBuffer::kInvalidArenaOff, rowPitch, texFl, const_cast<uint8_t *>(srcU8), rIdx });
			mc::DebugSessionRecordTexUploadPath(1u); return;
		}
	}
	if (bytes >= 256u * 1024u && bytes <= 40u * 1024u * 1024u) {
		if (uint8_t *extPtr = RawByteBufAlloc(bytes)) {
			memcpy(extPtr, data, bytes);
			if (EmitPooledTex2D(Cmd(), owner, tex, subres, x, y, w, h, rowPitch, texFl, extPtr, bytes)) mc::DebugSessionRecordTexUploadPath(1u);
			return;
		}
	}
	FlushArenaIfNearFull(bytes); auto &cmd = Cmd();
	const uint32_t aOff = cmd.AllocArena(data, bytes);
	if (aOff == FrameCmdBuffer::kInvalidArenaOff) return;
	cmd.Retain(owner); cmd.Emit(CmdOp::UploadTex2D, CmdUploadTex2D{ tex, subres, x, y, w, h, aOff, rowPitch, texFl, nullptr, UINT32_MAX });
	mc::DebugSessionRecordTexUploadPath(2u);
}

void ProxyD3D11Device9::RecordUploadTex2DConverted(D11Surface9 *owner, ID3D11Texture2D *tex, uint32_t subres,
                                                   D3DFORMAT srcFmt, uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                                                   const uint8_t *src, int srcPitch)
{
	const uint32_t rowPitch = w * 4u, bytes = rowPitch * h; const uint8_t texFl = static_cast<uint8_t>(((srcFmt != D3DFMT_X8B8G8R8 && srcFmt != D3DFMT_A8B8G8R8) ? 4u : 0u) | ((owner && x == 0u && y == 0u && w == owner->Desc().Width && h == owner->Desc().Height) ? 2u : 0u));
	if (__readfsdword(0x24u) != m_simThreadId) {
		if (!owner || !tex || !src || bytes == 0) return;
		AsyncUploadOp op{};
		op.kind = AsyncUploadKind::Tex2D; op.owner = owner; op.tex = tex;
		op.a = subres; op.b = x; op.c = y; op.d = (w & 0xFFFFu) | (h << 16u); op.e = rowPitch; op.f0 = 0u;
		op.data.resize(bytes); ConvertToBgra8(srcFmt, src, srcPitch, op.data.data(), static_cast<int>(rowPitch), w, h);
		owner->AddRefPrivate();
		AcquireSRWLockExclusive(&m_asyncLock); m_asyncUploads.push_back(std::move(op)); m_hasAsyncUploads.store(true, std::memory_order_release); ReleaseSRWLockExclusive(&m_asyncLock);
		return;
	}
	if (owner && owner->OwnerTex() && m_curCmd && owner->OwnerTex()->m_lastRetainFrame == m_curCmd->FrameSeq() &&
	    !TryRenameTexForMidFrameOverwrite(owner, tex, subres, x, y, w, h)) {
		FlushRetainedIfPending();
		m_suppressReplayThisFrame = true;
	}
	ApiLockGuard lock(&m_apiLock);
	const bool firstStatic = owner && !owner->WasUploadedOnce() && !owner->IsGpuWritten() &&
	                         !owner->IsMainBackBuffer() && ((owner->Desc().Usage & (D3DUSAGE_DYNAMIC | D3DUSAGE_RENDERTARGET)) == 0);
	if (firstStatic && m_presenter.EnqueueStaticTexUploadConverted(owner, tex, subres, srcFmt, x, y, w, h, src, srcPitch)) return;
	if (bytes >= 256u * 1024u && bytes <= 40u * 1024u * 1024u) {
		if (uint8_t *ext = RawByteBufAlloc(bytes)) { ConvertToBgra8(srcFmt, src, srcPitch, ext, static_cast<int>(rowPitch), w, h); EmitPooledTex2D(Cmd(), owner, tex, subres, x, y, w, h, rowPitch, texFl, ext, bytes); return; }
	}
	FlushArenaIfNearFull(bytes); auto &cmd = Cmd();
	const uint32_t aOff = cmd.AllocArena(nullptr, bytes);
	uint8_t *dst = (aOff != FrameCmdBuffer::kInvalidArenaOff) ? cmd.ArenaPtrMut(aOff) : nullptr;
	if (!dst) return;
	ConvertToBgra8(srcFmt, src, srcPitch, dst, static_cast<int>(rowPitch), w, h);
	cmd.Retain(owner); cmd.Emit(CmdOp::UploadTex2D, CmdUploadTex2D{ tex, subres, x, y, w, h, aOff, rowPitch, texFl, nullptr });
}

void ProxyD3D11Device9::RecordUploadTex2DRows(D11Surface9 *owner, ID3D11Texture2D *tex, uint32_t subres,
                                              uint32_t x, uint32_t y, uint32_t w, uint32_t h,
                                              const uint8_t *src, int srcPitch, uint32_t rowBytes)
{
	const uint32_t bytes = rowBytes * h; const uint8_t texFl = static_cast<uint8_t>(((owner && x == 0u && y == 0u && w == owner->Desc().Width && h == owner->Desc().Height) ? 2u : 0u) | ((owner && owner->Desc().Format == D3DFMT_A8R8G8B8) ? 4u : 0u));
	if (__readfsdword(0x24u) != m_simThreadId) {
		if (!owner || !tex || !src || bytes == 0) return;
		AsyncUploadOp op{};
		op.kind = AsyncUploadKind::Tex2D; op.owner = owner; op.tex = tex;
		op.a = subres; op.b = x; op.c = y; op.d = (w & 0xFFFFu) | (h << 16u); op.e = rowBytes; op.f0 = 0u;
		op.data.resize(bytes);
		for (uint32_t row = 0; row < h; ++row) memcpy(op.data.data() + static_cast<size_t>(row) * rowBytes, src + static_cast<size_t>(row) * static_cast<size_t>(srcPitch), rowBytes);
		owner->AddRefPrivate();
		AcquireSRWLockExclusive(&m_asyncLock); m_asyncUploads.push_back(std::move(op)); m_hasAsyncUploads.store(true, std::memory_order_release); ReleaseSRWLockExclusive(&m_asyncLock);
		return;
	}
	if (owner && owner->OwnerTex() && m_curCmd && owner->OwnerTex()->m_lastRetainFrame == m_curCmd->FrameSeq() &&
	    !TryRenameTexForMidFrameOverwrite(owner, tex, subres, x, y, w, h)) {
		FlushRetainedIfPending();
		m_suppressReplayThisFrame = true;
	}
	ApiLockGuard lock(&m_apiLock);
	if (bytes >= 256u * 1024u && bytes <= 40u * 1024u * 1024u) {
		if (uint8_t *ext = RawByteBufAlloc(bytes)) { for (uint32_t row = 0; row < h; ++row) memcpy(ext + static_cast<size_t>(row) * rowBytes, src + static_cast<size_t>(row) * static_cast<size_t>(srcPitch), rowBytes); EmitPooledTex2D(Cmd(), owner, tex, subres, x, y, w, h, rowBytes, texFl, ext, bytes); return; }
	}
	FlushArenaIfNearFull(bytes); auto &cmd = Cmd();
	const uint32_t aOff = cmd.AllocArena(nullptr, bytes);
	uint8_t *dst = (aOff != FrameCmdBuffer::kInvalidArenaOff) ? cmd.ArenaPtrMut(aOff) : nullptr;
	if (!dst) return;
	for (uint32_t row = 0; row < h; ++row) memcpy(dst + static_cast<size_t>(row) * rowBytes, src + static_cast<size_t>(row) * static_cast<size_t>(srcPitch), rowBytes);
	cmd.Retain(owner); cmd.Emit(CmdOp::UploadTex2D, CmdUploadTex2D{ tex, subres, x, y, w, h, aOff, rowBytes, texFl, nullptr });
}

void ProxyD3D11Device9::RecordGenerateMips(D11Texture9 *owner, ID3D11ShaderResourceView *srv)
{
	if (__readfsdword(0x24u) != m_simThreadId) {
		if (!owner || !srv) return;
		AsyncUploadOp op{};
		op.kind = AsyncUploadKind::GenMips; op.owner = owner; op.srv = srv;
		owner->AddRefPrivate();
		AcquireSRWLockExclusive(&m_asyncLock);
		m_asyncUploads.push_back(std::move(op));
		m_hasAsyncUploads.store(true, std::memory_order_release);
		ReleaseSRWLockExclusive(&m_asyncLock);
		return;
	}
	ApiLockGuard lock(&m_apiLock);
	auto &cmd = Cmd();
	cmd.Retain(owner);
	CmdGenerateMips c{ srv };
	cmd.Emit(CmdOp::GenerateMips, c);
}

void ProxyD3D11Device9::DrainAsyncUploads()
{
	if (!m_hasAsyncUploads.load(std::memory_order_acquire))
		return;
	std::vector<AsyncUploadOp> ops;
	AcquireSRWLockExclusive(&m_asyncLock);
	ops.swap(m_asyncUploads);
	m_hasAsyncUploads.store(false, std::memory_order_release);
	ReleaseSRWLockExclusive(&m_asyncLock);
	for (auto &op : ops) {
		switch (op.kind) {
		case AsyncUploadKind::Vb: {
			auto *vb = static_cast<D11VertexBuffer9 *>(op.owner);
			RecordUploadBuffer(vb, op.buf, op.a, op.data.data(), op.e, op.f0 != 0, op.f1 != 0);
			vb->ReleasePrivate();
			break;
		}
		case AsyncUploadKind::Ib: {
			auto *ib = static_cast<D11IndexBuffer9 *>(op.owner);
			RecordUploadBuffer(ib, op.buf, op.a, op.data.data(), op.e, op.f0 != 0, op.f1 != 0);
			ib->ReleasePrivate();
			break;
		}
		case AsyncUploadKind::Tex2D: {
			auto *s = static_cast<D11Surface9 *>(op.owner);
			RecordUploadTex2D(s, op.tex, op.a, op.b, op.c, op.d & 0xFFFFu, op.d >> 16u,
			                  op.data.data(), op.e, op.f0 != 0);
			s->ReleasePrivate();
			break;
		}
		case AsyncUploadKind::GenMips: {
			auto *t = static_cast<D11Texture9 *>(op.owner);
			RecordGenerateMips(t, op.srv);
			t->ReleasePrivate();
			break;
		}
		case AsyncUploadKind::TrimCpu: {
			auto *s = static_cast<D11Surface9 *>(op.owner);
			DeferTrimCpuBuf(s, op.e);
			s->ReleasePrivate();
			break;
		}
		}
	}
}

void ProxyD3D11Device9::DiscardAsyncUploads()
{
	std::vector<AsyncUploadOp> ops;
	AcquireSRWLockExclusive(&m_asyncLock);
	ops.swap(m_asyncUploads);
	m_hasAsyncUploads.store(false, std::memory_order_release);
	ReleaseSRWLockExclusive(&m_asyncLock);
	for (auto &op : ops) {
		if (!op.owner) continue;
		switch (op.kind) {
		case AsyncUploadKind::Vb:      static_cast<D11VertexBuffer9 *>(op.owner)->ReleasePrivate(); break;
		case AsyncUploadKind::Ib:      static_cast<D11IndexBuffer9 *>(op.owner)->ReleasePrivate(); break;
		case AsyncUploadKind::Tex2D:
		case AsyncUploadKind::TrimCpu: static_cast<D11Surface9 *>(op.owner)->ReleasePrivate(); break;
		case AsyncUploadKind::GenMips: static_cast<D11Texture9 *>(op.owner)->ReleasePrivate(); break;
		}
	}
}

HRESULT STDMETHODCALLTYPE D11SwapChain9::QueryInterface(REFIID riid, void **ppv)
{
	if (!ppv) return E_POINTER;
	if (riid == IID_IUnknown || riid == IID_IDirect3DSwapChain9) {
		*ppv = static_cast<IDirect3DSwapChain9 *>(this);
		AddRef();
		return S_OK;
	}
	*ppv = nullptr;
	return E_NOINTERFACE;
}

ULONG STDMETHODCALLTYPE D11SwapChain9::Release()
{
	const ULONG r = static_cast<ULONG>(InterlockedDecrement(&m_ref));
	if (r == 0) delete this;
	return r;
}

HRESULT STDMETHODCALLTYPE D11SwapChain9::Present(CONST RECT *pSrc, CONST RECT *pDst, HWND hWnd, CONST RGNDATA *pDirty, DWORD)
{
	return m_dev ? m_dev->Present(pSrc, pDst, hWnd, pDirty) : D3DERR_DEVICELOST;
}

HRESULT STDMETHODCALLTYPE D11SwapChain9::GetFrontBufferData(IDirect3DSurface9 *pDestSurface)
{
	return m_dev ? m_dev->GetFrontBufferData(0, pDestSurface) : D3DERR_DEVICELOST;
}

HRESULT STDMETHODCALLTYPE D11SwapChain9::GetBackBuffer(UINT iBackBuffer, D3DBACKBUFFER_TYPE Type, IDirect3DSurface9 **ppBackBuffer)
{
	return m_dev ? m_dev->GetBackBuffer(0, iBackBuffer, Type, ppBackBuffer) : D3DERR_DEVICELOST;
}

HRESULT STDMETHODCALLTYPE D11SwapChain9::GetRasterStatus(D3DRASTER_STATUS *pRasterStatus)
{
	return m_dev ? m_dev->GetRasterStatus(0, pRasterStatus) : D3DERR_DEVICELOST;
}

HRESULT STDMETHODCALLTYPE D11SwapChain9::GetDisplayMode(D3DDISPLAYMODE *pMode)
{
	return m_dev ? m_dev->GetDisplayMode(0, pMode) : D3DERR_DEVICELOST;
}

HRESULT STDMETHODCALLTYPE D11SwapChain9::GetDevice(IDirect3DDevice9 **ppDevice)
{
	if (!ppDevice || !m_dev) return D3DERR_INVALIDCALL;
	*ppDevice = m_dev;
	m_dev->AddRef();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE D11SwapChain9::GetPresentParameters(D3DPRESENT_PARAMETERS *pPP)
{
	if (!pPP || !m_dev) return D3DERR_INVALIDCALL;
	*pPP = m_dev->PresentParams();
	return D3D_OK;
}

void ProxyD3D11Device9::DeferTrimCpuBuf(D11Surface9 *surf, uint32_t bytes)
{
	if (!surf) return;
	if (__readfsdword(0x24u) != m_simThreadId) {
		AsyncUploadOp op{};
		op.kind = AsyncUploadKind::TrimCpu; op.owner = surf; op.e = bytes;
		surf->AddRefPrivate();
		AcquireSRWLockExclusive(&m_asyncLock);
		m_asyncUploads.push_back(std::move(op));
		m_hasAsyncUploads.store(true, std::memory_order_release);
		ReleaseSRWLockExclusive(&m_asyncLock);
		return;
	}
	ApiLockGuard lock(&m_apiLock);
	// Keep transient CPU staging buffers alive across streaming bursts (so CPU mipmap generation /
	// Arizona LockRect(RO) checks never stall via ReadbackSurfaceToCpu), while capping total queued
	// transient RAM at 96 MB (evicting only the oldest FIFO entries needed to fit).
	constexpr uint64_t kMaxTransientBytes = 96ull * 1024ull * 1024ull;
	if (m_pendingCpuTrimBytes + bytes > kMaxTransientBytes && !m_pendingCpuTrims.empty()) {
		size_t write = 0;
		for (size_t i = 0; i < m_pendingCpuTrims.size(); ++i) {
			const PendingCpuTrim e = m_pendingCpuTrims[i];
			const bool wantDrop = (m_pendingCpuTrimBytes + bytes > kMaxTransientBytes);
			if (wantDrop && (!e.surf || e.surf->TryTrimCpuBufIfTransient(false))) {
				if (e.surf) e.surf->ReleasePrivate();
				m_pendingCpuTrimBytes = (m_pendingCpuTrimBytes >= e.bytes) ? (m_pendingCpuTrimBytes - e.bytes) : 0;
			} else {
				if (write != i) m_pendingCpuTrims[write] = e;
				++write;
			}
		}
		m_pendingCpuTrims.resize(write);
	}
	surf->AddRefPrivate();
	m_pendingCpuTrims.push_back({ surf, m_frameId.load(std::memory_order_relaxed), bytes });
	m_pendingCpuTrimBytes += bytes;
}

void ProxyD3D11Device9::FlushPendingCpuTrims(uint64_t minAgeFrames)
{
	if (m_pendingCpuTrims.empty()) return;
	const uint64_t now = m_frameId.load(std::memory_order_relaxed);
	// Budget per-frame deallocations during normal play so leaving a dense area never spikes heap/VirtualFree.
	const bool budgeted = (minAgeFrames > 0u);
	constexpr uint32_t kMaxFreesPerFrame = 16u;
	constexpr uint64_t kMaxFreeBytesPerFrame = 8ull * 1024ull * 1024ull;
	uint32_t freedCount = 0u;
	uint64_t freedBytes = 0u;
	size_t write = 0;
	for (size_t i = 0; i < m_pendingCpuTrims.size(); ++i) {
		const PendingCpuTrim e = m_pendingCpuTrims[i];
		const bool canFree = !budgeted || (now >= e.frame + minAgeFrames &&
		                                   freedCount < kMaxFreesPerFrame &&
		                                   freedBytes < kMaxFreeBytesPerFrame);
		if (canFree && (!e.surf || e.surf->TryTrimCpuBufIfTransient(!budgeted))) {
			if (e.surf) e.surf->ReleasePrivate();
			m_pendingCpuTrimBytes = (m_pendingCpuTrimBytes >= e.bytes) ? (m_pendingCpuTrimBytes - e.bytes) : 0;
			++freedCount;
			freedBytes += e.bytes;
		} else {
			if (write != i) m_pendingCpuTrims[write] = e;
			++write;
		}
	}
	m_pendingCpuTrims.resize(write);
	if (m_pendingCpuTrims.empty()) m_pendingCpuTrimBytes = 0;
}

namespace {

bool IsPrecededByX86Call(uintptr_t cand, uintptr_t regionBase)
{
	if (cand < regionBase + 7u) return false;
	const auto *p = reinterpret_cast<const uint8_t *>(cand);
	if (p[-5] == 0xE8u) {
		int32_t rel = 0;
		memcpy(&rel, p - 4, sizeof(rel));
		const uintptr_t tgt = cand + static_cast<uintptr_t>(rel);
		if (tgt >= 0x10000u && tgt < 0x7FFF0000u) return true;
	}
	if (p[-2] == 0xFFu && ((p[-1] & 0xF8u) == 0xD0u || ((p[-1] & 0xF8u) == 0x10u && (p[-1] & 7u) != 4u && (p[-1] & 7u) != 5u)))
		return true;
	if (p[-3] == 0xFFu && (p[-2] == 0x14u || ((p[-2] & 0xF8u) == 0x50u && (p[-2] & 7u) != 4u)))
		return true;
	if (p[-4] == 0xFFu && p[-3] == 0x54u) return true;
	if (p[-6] == 0xFFu && (p[-5] == 0x15u || ((p[-5] & 0xF8u) == 0x90u && (p[-5] & 7u) != 4u)))
		return true;
	return (p[-7] == 0xFFu && p[-6] == 0x94u);
}

void FormatExternalCaller(char *out, size_t cap)
{
	if (!out || cap == 0) return;
	out[0] = '\0';
	HMODULE selfMod = nullptr;
	GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
	                   reinterpret_cast<LPCSTR>(&FormatExternalCaller), &selfMod);
	const auto *sp = reinterpret_cast<const uintptr_t *>(_AddressOfReturnAddress());
	const uintptr_t stackBase = __readfsdword(0x04u);
	uintptr_t cachedBase = 0, cachedEnd = 0; DWORD cachedProt = 0;
	size_t pos = 0; int found = 0;
	for (size_t i = 0; i < 64u && found < 4; ++i) {
		const uintptr_t slotAddr = reinterpret_cast<uintptr_t>(sp + i);
		if (stackBase != 0 && slotAddr + sizeof(uintptr_t) > stackBase) break;
		const uintptr_t cand = sp[i];
		if (cand < 0x10000u) continue;
		HMODULE hm = nullptr;
		if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
		                        reinterpret_cast<LPCSTR>(cand), &hm) || !hm || hm == selfMod) continue;
		if (cand < cachedBase || cand >= cachedEnd) {
			MEMORY_BASIC_INFORMATION mbi{};
			if (!VirtualQuery(reinterpret_cast<LPCVOID>(cand), &mbi, sizeof(mbi))) continue;
			cachedBase = reinterpret_cast<uintptr_t>(mbi.BaseAddress);
			cachedEnd  = cachedBase + mbi.RegionSize;
			cachedProt = mbi.Protect & 0xFFu;
		}
		if (cachedProt != PAGE_EXECUTE_READ && cachedProt != PAGE_EXECUTE_READWRITE && cachedProt != PAGE_EXECUTE_WRITECOPY) continue;
		if (!IsPrecededByX86Call(cand, cachedBase)) continue;
		char modPath[MAX_PATH] = {}; GetModuleFileNameA(hm, modPath, MAX_PATH);
		const char *base = strrchr(modPath, '\\'); base = base ? (base + 1) : modPath;
		if (_stricmp(base, "ntdll.dll") == 0 || _stricmp(base, "kernel32.dll") == 0 ||
		    _stricmp(base, "kernelbase.dll") == 0 || _stricmp(base, "user32.dll") == 0 ||
		    _stricmp(base, "win32u.dll") == 0 || _stricmp(base, "gdi32.dll") == 0 ||
		    _stricmp(base, "gdi32full.dll") == 0 || _stricmp(base, "ucrtbase.dll") == 0) continue;
		const int n = _snprintf_s(out + pos, cap - pos, _TRUNCATE, "%s%s+0x%X", found ? " <- " : "", base, static_cast<unsigned>(cand - reinterpret_cast<uintptr_t>(hm)));
		if (n > 0) pos += static_cast<size_t>(n);
		++found;
	}
	if (found == 0) _snprintf_s(out, cap, _TRUNCATE, "unknown");
}

} // namespace

bool ProxyD3D11Device9::ReadbackSurfaceToCpu(D11Surface9 *surf, const char *reason, bool frontBuffer)
{
	if (!frontBuffer) FlushRetainedIfPending();
	ApiLockGuard lock(&m_apiLock);
	DrainAsyncUploads();
	if (!surf || !surf->D3DTex()) return false;
	const bool dbgAct = IsDebugSessionActive();
	if (dbgAct)
		DebugSessionRecordReadback(reason, surf->Desc().Width, surf->Desc().Height,
		                           static_cast<uint32_t>(surf->Desc().Format), static_cast<uint32_t>(surf->Desc().Pool));
	if (ShouldLogAnomaly(Diag().readbackCnt, 12u)) {
		const uint32_t rbCnt = Diag().readbackCnt.load(std::memory_order_relaxed);
		char caller[256] = "-";
		if (dbgAct && rbCnt <= 4u) FormatExternalCaller(caller, sizeof(caller));
		const UINT lvls = surf->OwnerTex() ? surf->OwnerTex()->Levels() : 1u;
		LogInfo("ReadbackSurfaceToCpu #%u [%s]: %ux%u fmt=0x%X usage=0x%X pool=%u sub=%u/%u gpuW=%d mainBB=%d dirtyM=%d caller=%s",
		        rbCnt, reason ? reason : "?",
		        surf->Desc().Width, surf->Desc().Height,
		        static_cast<unsigned>(surf->Desc().Format),
		        static_cast<unsigned>(surf->Desc().Usage),
		        static_cast<unsigned>(surf->Desc().Pool),
		        surf->Subresource(), lvls,
		        surf->IsGpuWritten() ? 1 : 0,
		        (surf == m_mainColor) ? 1 : 0,
		        m_mainColorDirtyThisFrame ? 1 : 0, caller);
	}
	if (IsSimDumpActive()) {
		DebugDumpLine("  SIM ReadbackSurface %ux%u fmt=0x%X mainBB=%d",
		              surf->Desc().Width, surf->Desc().Height,
		              static_cast<unsigned>(surf->Desc().Format),
		              (surf == m_mainColor) ? 1 : 0);
	}
	RecordLifecycle(LifecycleEvent::F8Readback, surf->Desc().Width, surf->Desc().Height);

	surf->EnsureCpuBuf();
	const uint32_t w = surf->Desc().Width;
	const uint32_t h = surf->Desc().Height;
	std::vector<uint8_t> convTmp;
	uint8_t *rbDst = surf->CpuBuf().data();
	uint32_t rbPitch = static_cast<uint32_t>(surf->CpuPitch());
	if (surf->NeedsCpuConv()) {
		convTmp.resize(static_cast<size_t>(w) * h * 4u);
		rbDst   = convTmp.data();
		rbPitch = w * 4u;
	}

	const bool isMain = (surf == m_mainColor);
	const bool curFrameWritten = (surf->m_mainCmdWriteFrame == m_frameId.load(std::memory_order_relaxed));
	const bool needFlush = !frontBuffer && (isMain || surf->IsGpuWritten() || curFrameWritten) && m_curCmd && m_curCmd->CmdBytes() > 0 && m_curSlot >= 0;
	const bool canPreserve = !isMain && !m_mainColorDirtyThisFrame && !m_emittedRetainedThisFrame;
	bool ok = false;
	if (frontBuffer) {
		ok = m_presenter.ReadbackFrontBufferToCpu(surf->D3DTex(), surf->Subresource(), w, h, rbDst, rbPitch);
	} else if (TryReadbackFromOffscreenIso(surf, w, h, rbPitch, rbDst, ok)) {
	} else if (needFlush) {
		struct SyncRbCtx {
			D3D11Presenter  *pres;
			ID3D11Texture2D *tex;
			uint32_t         subres, w, h, dstPitch;
			uint8_t         *dst;
			bool             isMain, ok;
		} rctx{ &m_presenter, surf->D3DTex(), surf->Subresource(), w, h, rbPitch, rbDst, isMain, false };

		// Atomic flush + readback under one queue lock (keep skinned/wt handles unique via cmdSeq).
		SyncHeldDeviceRefs();
		m_presenter.BeginSubmitSlotWithSync(
			m_curSlot, m_mainColor ? m_mainColor->Rtv() : nullptr, &m_deferQueue,
			m_frameId.load(std::memory_order_relaxed), canPreserve,
			[](void *u, ID3D11Device *dev, ID3D11DeviceContext *dctx) {
				auto *c = static_cast<SyncRbCtx *>(u);
				ID3D11Texture2D *src = c->isMain ? c->pres->ResolveMainReadbackTex(c->tex, c->w, c->h) : c->tex;
				c->ok = c->pres->ExecuteReadbackNow(dev, dctx, src, (src != c->tex) ? 0u : c->subres, c->w, c->h, c->dst, c->dstPitch);
			}, &rctx);
		m_curCmd = &m_presenter.AcquireWriteSlot(m_curSlot);
		EmitTargets();
		ReplayAllStateToCmd();
		if (!canPreserve)
			m_suppressReplayThisFrame = true;
		m_presenter.WaitSyncDone();
		ok = rctx.ok;
	} else {
		ok = m_presenter.ReadbackTexToCpu(surf->D3DTex(), surf->Subresource(), w, h, rbDst, rbPitch, canPreserve, isMain);
	}

	if (ok && surf->NeedsCpuConv()) {
		ConvertFromBgra8(surf->Desc().Format, convTmp.data(), static_cast<int>(w * 4u),
		                 surf->CpuBuf().data(), surf->CpuPitch(), w, h);
	}
	return ok;
}

} // namespace mc::gfx
