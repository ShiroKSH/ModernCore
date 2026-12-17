// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_resources.h"
#include "d3d11_device9.h"
#include "d3d11_formats.h"
#include "../core/debug_diag.h"

#include <algorithm>
#include <atomic>
#include <string.h>

namespace mc::gfx {

namespace {
struct RawPoolSlot { uint8_t *ptr = nullptr; size_t sz = 0; };
constexpr size_t kRawPoolCap           = 24u;
constexpr size_t kRawPoolMinBytes      = 65536u;
constexpr size_t kRawPoolMaxEntryBytes = 40u * 1024u * 1024u; // covers up to 3840x2160 4K BGRA8 CEF HUD textures
constexpr size_t kRawPoolMaxBytes      = 64u * 1024u * 1024u;
SRWLOCK     g_rawPoolLock = SRWLOCK_INIT;
RawPoolSlot g_rawPool[kRawPoolCap]{};
size_t      g_rawPoolCnt   = 0;
size_t      g_rawPoolBytes = 0;
} // namespace

uint8_t *RawByteBufAlloc(size_t n) noexcept
{
	if (n >= kRawPoolMinBytes && n <= kRawPoolMaxEntryBytes) {
		AcquireSRWLockExclusive(&g_rawPoolLock);
		for (size_t i = 0; i < g_rawPoolCnt; ++i) {
			if (g_rawPool[i].sz == n) {
				uint8_t *p = g_rawPool[i].ptr;
				g_rawPoolBytes -= n;
				for (size_t j = i + 1; j < g_rawPoolCnt; ++j) g_rawPool[j - 1] = g_rawPool[j];
				--g_rawPoolCnt;
				ReleaseSRWLockExclusive(&g_rawPoolLock);
				return p;
			}
		}
		ReleaseSRWLockExclusive(&g_rawPoolLock);
	}
	return new (std::nothrow) uint8_t[n];
}

void RawByteBufRecycle(uint8_t *p, size_t n) noexcept
{
	if (!p) return;
	if (n >= kRawPoolMinBytes && n <= kRawPoolMaxEntryBytes) {
		uint8_t *evict[kRawPoolCap]{};
		size_t   evictCnt = 0;
		AcquireSRWLockExclusive(&g_rawPoolLock);
		while (g_rawPoolCnt > 0u && (g_rawPoolCnt >= kRawPoolCap || g_rawPoolBytes + n > kRawPoolMaxBytes)) {
			evict[evictCnt++] = g_rawPool[0].ptr;
			g_rawPoolBytes -= g_rawPool[0].sz;
			for (size_t j = 1; j < g_rawPoolCnt; ++j) g_rawPool[j - 1] = g_rawPool[j];
			--g_rawPoolCnt;
		}
		if (g_rawPoolCnt < kRawPoolCap && g_rawPoolBytes + n <= kRawPoolMaxBytes) {
			g_rawPool[g_rawPoolCnt++] = { p, n };
			g_rawPoolBytes += n;
			p = nullptr;
		}
		ReleaseSRWLockExclusive(&g_rawPoolLock);
		for (size_t i = 0; i < evictCnt; ++i) delete[] evict[i];
		if (!p) return;
	}
	delete[] p;
}

void RawByteBufTrim() noexcept
{
	uint8_t *evict[kRawPoolCap]{};
	size_t   evictCnt = 0;
	AcquireSRWLockExclusive(&g_rawPoolLock);
	for (size_t i = 0; i < g_rawPoolCnt; ++i) evict[evictCnt++] = g_rawPool[i].ptr;
	g_rawPoolCnt   = 0;
	g_rawPoolBytes = 0;
	ReleaseSRWLockExclusive(&g_rawPoolLock);
	for (size_t i = 0; i < evictCnt; ++i) delete[] evict[i];
}

namespace {
std::atomic<uint64_t> g_nextTexUniqueId{ 1ull };
} // namespace

// -----------------------------------------------------------------------------
// DeferredReleaseQueue
// -----------------------------------------------------------------------------

void DeferredReleaseQueue::Enqueue(IUnknown *obj, uint64_t retireFrame)
{
	if (!obj)
		return;
	AcquireSRWLockExclusive(&m_lock);
	m_entries.push_back({ obj, retireFrame });
	ReleaseSRWLockExclusive(&m_lock);
}

void DeferredReleaseQueue::FlushUpTo(uint64_t completedFrame, size_t maxRelease)
{
	std::vector<IUnknown *> ready;
	AcquireSRWLockExclusive(&m_lock);
	ready.reserve((std::min)(m_entries.size(), maxRelease ? maxRelease : m_entries.size()));
	size_t write = 0;
	for (size_t i = 0; i < m_entries.size(); ++i) {
		if (m_entries[i].retireFrame <= completedFrame && (maxRelease == 0 || ready.size() < maxRelease))
			ready.push_back(m_entries[i].obj);
		else
			m_entries[write++] = m_entries[i];
	}
	m_entries.resize(write);
	ReleaseSRWLockExclusive(&m_lock);

	for (IUnknown *o : ready)
		o->Release();
}

void DeferredReleaseQueue::FlushAll()
{
	std::vector<IUnknown *> all;
	AcquireSRWLockExclusive(&m_lock);
	all.reserve(m_entries.size());
	for (const auto &e : m_entries)
		all.push_back(e.obj);
	m_entries.clear();
	ReleaseSRWLockExclusive(&m_lock);

	for (IUnknown *o : all)
		o->Release();
}

// -----------------------------------------------------------------------------
// D11Surface9
// -----------------------------------------------------------------------------

D11Surface9::D11Surface9(ProxyD3D11Device9 *dev, IUnknown *ownerContainer, ID3D11Texture2D *tex,
                         ID3D11RenderTargetView *rtv, ID3D11DepthStencilView *dsv, ID3D11ShaderResourceView *srv,
                         UINT subresource, const D3DSURFACE_DESC &desc, bool needsCpuConv,
                         bool isMainBB, bool isMainDS)
	: m_dev(dev), m_owner(ownerContainer), m_tex(tex), m_rtv(rtv), m_dsv(dsv), m_srv(srv),
	  m_subresource(subresource), m_desc(desc), m_needsCpuConv(needsCpuConv),
	  m_isMainBB(isMainBB), m_isMainDS(isMainDS)
{
	if (m_tex) {
		m_tex->AddRef();
		D3D11_TEXTURE2D_DESC td{}; m_tex->GetDesc(&td);
		m_sampleCount = (td.SampleDesc.Count > 1u) ? td.SampleDesc.Count : 1u;
	}
	if (m_rtv) m_rtv->AddRef();
	if (m_dsv) m_dsv->AddRef();
	if (m_srv) m_srv->AddRef();
	if (m_dsv && m_srv && m_tex && m_dev)
		m_roDsv = m_dev->CreateLevelDsv(m_tex, m_desc.Format, m_subresource, true);
	if (!m_owner && !m_isMainBB && !m_isMainDS && m_dev)
		m_dev->AddRef();
}

D11Surface9::~D11Surface9()
{
	if (m_dc) {
		DeleteDC(m_dc);
		m_dc = nullptr;
	}
	if (m_dcBmp) {
		DeleteObject(m_dcBmp);
		m_dcBmp = nullptr;
	}
	if (m_dev) {
		if (m_pooledShadow && m_tex && !m_rtv && !m_dsv) {
			m_dev->RecycleShadowTex(m_tex, m_srv, m_desc.Width, m_desc.Height, m_shadowFmt);
			m_tex = nullptr;
			m_srv = nullptr;
		} else {
			m_dev->DeferRelease(m_srv);
			m_dev->DeferRelease(m_tex);
		}
		m_dev->DeferRelease(m_roDsv);
		m_dev->DeferRelease(m_dsv);
		m_dev->DeferRelease(m_rtv);
	} else {
		if (m_srv) m_srv->Release();
		if (m_roDsv) m_roDsv->Release();
		if (m_dsv) m_dsv->Release();
		if (m_rtv) m_rtv->Release();
		if (m_tex) m_tex->Release();
	}
	if (!m_owner && !m_isMainBB && !m_isMainDS && m_dev)
		m_dev->Release();
}

HRESULT STDMETHODCALLTYPE D11Surface9::QueryInterface(REFIID riid, void **ppv)
{
	if (!ppv) return E_POINTER;
	if (riid == IID_IUnknown || riid == IID_IDirect3DResource9 || riid == IID_IDirect3DSurface9) {
		*ppv = static_cast<IDirect3DSurface9 *>(this);
		AddRef();
		return S_OK;
	}
	*ppv = nullptr;
	return E_NOINTERFACE;
}

ULONG STDMETHODCALLTYPE D11Surface9::AddRef()
{
	if (m_owner) return m_owner->AddRef();
	return m_refs.AddRefPublic();
}

ULONG STDMETHODCALLTYPE D11Surface9::Release()
{
	if (m_owner) return m_owner->Release();
	bool del = false;
	const ULONG r = m_refs.ReleasePublic(del);
	if (del) delete this;
	return r;
}

void D11Surface9::AddRefPrivate()
{
	if (m_ownerTex)       { m_ownerTex->AddRefPrivate(); return; }
	if (m_ownerCube)      { m_ownerCube->AddRefPrivate(); return; }
	m_refs.AddRefPrivate();
}

void D11Surface9::ReleasePrivate()
{
	if (m_ownerTex)       { m_ownerTex->ReleasePrivate(); return; }
	if (m_ownerCube)      { m_ownerCube->ReleasePrivate(); return; }
	if (m_refs.ReleasePrivate()) delete this;
}

HRESULT STDMETHODCALLTYPE D11Surface9::GetDevice(IDirect3DDevice9 **pp)
{
	if (!pp) return D3DERR_INVALIDCALL;
	*pp = m_dev;
	if (m_dev) m_dev->AddRef();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE D11Surface9::GetContainer(REFIID riid, void **pp)
{
	if (!pp) return D3DERR_INVALIDCALL;
	if (m_owner) return m_owner->QueryInterface(riid, pp);
	if (m_dev)   return m_dev->QueryInterface(riid, pp);
	*pp = nullptr;
	return E_NOINTERFACE;
}

HRESULT STDMETHODCALLTYPE D11Surface9::GetDesc(D3DSURFACE_DESC *pDesc)
{
	if (!pDesc) return D3DERR_INVALIDCALL;
	*pDesc = m_desc;
	return D3D_OK;
}

void D11Surface9::UpdateMainTargets(ID3D11Texture2D *tex, ID3D11RenderTargetView *rtv,
                                    ID3D11DepthStencilView *dsv, ID3D11ShaderResourceView *srv,
                                    UINT w, UINT h, D3DMULTISAMPLE_TYPE msaaType, DWORD msaaQual)
{
	if (tex) tex->AddRef();
	if (rtv) rtv->AddRef();
	if (dsv) dsv->AddRef();
	if (srv) srv->AddRef();

	if (m_dev) {
		m_dev->DeferRelease(m_srv);
		m_dev->DeferRelease(m_roDsv);
		m_dev->DeferRelease(m_dsv);
		m_dev->DeferRelease(m_rtv);
		m_dev->DeferRelease(m_tex);
	}
	m_tex = tex;
	m_rtv = rtv;
	m_dsv = dsv;
	m_roDsv = nullptr;
	m_srv = srv;
	m_sampleCount = 1u;
	if (m_tex) { D3D11_TEXTURE2D_DESC td{}; m_tex->GetDesc(&td); if (td.SampleDesc.Count > 1u) m_sampleCount = td.SampleDesc.Count; }
	if (m_dsv && m_srv && m_tex && m_dev) m_roDsv = m_dev->CreateLevelDsv(m_tex, m_desc.Format, m_subresource, true);
	m_desc.Width              = w;
	m_desc.Height             = h;
	m_desc.MultiSampleType    = msaaType;
	m_desc.MultiSampleQuality = msaaQual;
	if (HasInflightUploads() && m_dev) m_dev->DrainStaticTexUploads();
	m_cpuBuf.clear();
}

void D11Surface9::MarkGpuWritten()
{
	m_gpuWritten    = true;
	m_needsFullInit = false;
	if (m_ownerTex)
		m_ownerTex->MarkMipUploaded(m_subresource);
}

void D11Surface9::AttachGpuShadowTex(ID3D11Texture2D *tex, ID3D11ShaderResourceView *srv,
                                     bool pooled, DXGI_FORMAT fmt)
{
	if (tex) tex->AddRef();
	if (srv) srv->AddRef();
	if (m_dev) {
		if (m_pooledShadow && m_tex && !m_rtv && !m_dsv) {
			m_dev->RecycleShadowTex(m_tex, m_srv, m_desc.Width, m_desc.Height, m_shadowFmt);
		} else {
			m_dev->DeferRelease(m_srv);
			m_dev->DeferRelease(m_tex);
		}
	} else {
		if (m_srv) m_srv->Release();
		if (m_tex) m_tex->Release();
	}
	m_tex          = tex;
	m_srv          = srv;
	m_pooledShadow = pooled;
	m_shadowFmt    = fmt;
	if (HasInflightUploads() && m_dev) m_dev->DrainStaticTexUploads();
	m_cpuBuf.clear();
}

bool ProxyD3D11Device9::AcquireShadowTex(UINT w, UINT h, DXGI_FORMAT fmt,
                                         ID3D11Texture2D *&outTex, ID3D11ShaderResourceView *&outSrv)
{
	outTex = nullptr;
	outSrv = nullptr;
	AcquireSRWLockExclusive(&m_shadowPoolLock);
	for (size_t i = 0; i < m_shadowPoolCount; ++i) {
		const auto &e = m_shadowPool[i];
		if (e.w == w && e.h == h && e.fmt == fmt && e.tex) {
			outTex = e.tex;
			outSrv = e.srv;
			m_shadowPool[i] = m_shadowPool[--m_shadowPoolCount];
			m_shadowPool[m_shadowPoolCount] = {};
			ReleaseSRWLockExclusive(&m_shadowPoolLock);
			return true;
		}
	}
	ReleaseSRWLockExclusive(&m_shadowPoolLock);

	ID3D11Device *dev = m_presenter.Device();
	if (!dev) return false;
	D3D11_TEXTURE2D_DESC td{};
	td.Width      = w;
	td.Height     = h;
	td.MipLevels  = 1;
	td.ArraySize  = 1;
	td.Format     = fmt;
	td.SampleDesc = { 1, 0 };
	td.Usage      = D3D11_USAGE_DEFAULT;
	td.BindFlags  = D3D11_BIND_SHADER_RESOURCE;
	if (FAILED(dev->CreateTexture2D(&td, nullptr, &outTex)) || !outTex)
		return false;
	dev->CreateShaderResourceView(outTex, nullptr, &outSrv);
	return true;
}

void ProxyD3D11Device9::RecycleShadowTex(ID3D11Texture2D *tex, ID3D11ShaderResourceView *srv,
                                         UINT w, UINT h, DXGI_FORMAT fmt)
{
	if (!tex) {
		if (srv) DeferRelease(srv);
		return;
	}
	AcquireSRWLockExclusive(&m_shadowPoolLock);
	if (m_shadowPoolCount < kShadowTexPoolMax) {
		m_shadowPool[m_shadowPoolCount++] = { tex, srv, w, h, fmt };
		ReleaseSRWLockExclusive(&m_shadowPoolLock);
		return;
	}
	ReleaseSRWLockExclusive(&m_shadowPoolLock);
	DeferRelease(srv);
	DeferRelease(tex);
}

void ProxyD3D11Device9::ClearShadowTexPool()
{
	ShadowTexEntry local[kShadowTexPoolMax]{};
	size_t n = 0;
	AcquireSRWLockExclusive(&m_shadowPoolLock);
	n = m_shadowPoolCount;
	for (size_t i = 0; i < n; ++i) {
		local[i] = m_shadowPool[i];
		m_shadowPool[i] = {};
	}
	m_shadowPoolCount = 0;
	ReleaseSRWLockExclusive(&m_shadowPoolLock);
	for (size_t i = 0; i < n; ++i) {
		if (local[i].srv) local[i].srv->Release();
		if (local[i].tex) local[i].tex->Release();
	}
}

namespace {

uint32_t EstimateTex2DBytes(UINT w, UINT h, UINT mips, DXGI_FORMAT fmt)
{
	uint64_t base = 0;
	if (fmt == DXGI_FORMAT_BC1_UNORM || fmt == DXGI_FORMAT_BC1_UNORM_SRGB) {
		base = static_cast<uint64_t>((std::max)(1u, (w + 3u) / 4u)) * ((std::max)(1u, (h + 3u) / 4u)) * 8ull;
	} else if (fmt == DXGI_FORMAT_BC2_UNORM || fmt == DXGI_FORMAT_BC3_UNORM ||
	           fmt == DXGI_FORMAT_BC2_UNORM_SRGB || fmt == DXGI_FORMAT_BC3_UNORM_SRGB) {
		base = static_cast<uint64_t>((std::max)(1u, (w + 3u) / 4u)) * ((std::max)(1u, (h + 3u) / 4u)) * 16ull;
	} else if (fmt == DXGI_FORMAT_B5G6R5_UNORM || fmt == DXGI_FORMAT_B5G5R5A1_UNORM || fmt == DXGI_FORMAT_B4G4R4A4_UNORM ||
	           fmt == DXGI_FORMAT_R8G8_UNORM || fmt == DXGI_FORMAT_R16_FLOAT || fmt == DXGI_FORMAT_R16_UNORM) {
		base = static_cast<uint64_t>(w) * h * 2ull;
	} else if (fmt == DXGI_FORMAT_R8_UNORM || fmt == DXGI_FORMAT_A8_UNORM) {
		base = static_cast<uint64_t>(w) * h;
	} else {
		base = static_cast<uint64_t>(w) * h * 4ull;
	}
	if (mips > 1u) base += base / 3ull;
	return (base > 0x7FFFFFFFull) ? 0x7FFFFFFFu : static_cast<uint32_t>((std::max)(base, 64ull));
}

bool SameTex2DKey(const ProxyD3D11Device9::Tex2DPoolKey &a, const ProxyD3D11Device9::Tex2DPoolKey &b)
{
	return a.w == b.w && a.h == b.h && a.mips == b.mips && a.texFmt == b.texFmt &&
	       a.srvFmt == b.srvFmt && a.bindFlags == b.bindFlags && a.miscFlags == b.miscFlags &&
	       a.hasMip0 == b.hasMip0;
}

} // namespace

bool ProxyD3D11Device9::AcquirePooledTex(const Tex2DPoolKey &key, ID3D11Texture2D *&outTex,
                                         ID3D11ShaderResourceView *&outSrv, ID3D11ShaderResourceView *&outSrvMip0)
{
	outTex = nullptr; outSrv = nullptr; outSrvMip0 = nullptr;
	const uint64_t curFrame = m_frameId.load(std::memory_order_relaxed);
	AcquireSRWLockExclusive(&m_texPoolLock);
	for (size_t i = 0; i < m_tex2dPool.size(); ++i) {
		const auto &e = m_tex2dPool[i];
		if (e.retireFrame <= curFrame && SameTex2DKey(e.key, key)) {
			outTex     = e.tex;
			outSrv     = e.srv;
			outSrvMip0 = e.srvMip0;
			m_texPoolBytes = (m_texPoolBytes >= e.estBytes) ? (m_texPoolBytes - e.estBytes) : 0;
			m_tex2dPool[i] = m_tex2dPool.back();
			m_tex2dPool.pop_back();
			ReleaseSRWLockExclusive(&m_texPoolLock);
			return true;
		}
	}
	ReleaseSRWLockExclusive(&m_texPoolLock);
	return false;
}

void ProxyD3D11Device9::RecyclePooledTex(const Tex2DPoolKey &key, ID3D11Texture2D *tex,
                                         ID3D11ShaderResourceView *srv, ID3D11ShaderResourceView *srvMip0)
{
	const uint32_t est = EstimateTex2DBytes(key.w, key.h, key.mips, key.texFmt);
	if (!tex || !srv || !m_presenter.Device() || est > 4u * 1024u * 1024u) {
		DeferRelease(srvMip0);
		DeferRelease(srv);
		DeferRelease(tex);
		return;
	}
	const uint64_t retire = m_frameId.load(std::memory_order_relaxed) + 5ull;
	std::vector<Tex2DPoolEntry> evicted;
	AcquireSRWLockExclusive(&m_texPoolLock);
	while (!m_tex2dPool.empty() &&
	       (m_tex2dPool.size() >= kTex2DPoolMaxEntries || m_texPoolBytes + est > kTex2DPoolMaxBytes)) {
		// Evict oldest-retire entry (lowest retireFrame).
		size_t best = 0;
		for (size_t i = 1; i < m_tex2dPool.size(); ++i) {
			if (m_tex2dPool[i].retireFrame < m_tex2dPool[best].retireFrame) best = i;
		}
		evicted.push_back(m_tex2dPool[best]);
		m_texPoolBytes = (m_texPoolBytes >= m_tex2dPool[best].estBytes) ? (m_texPoolBytes - m_tex2dPool[best].estBytes) : 0;
		m_tex2dPool[best] = m_tex2dPool.back();
		m_tex2dPool.pop_back();
	}
	m_tex2dPool.push_back({ key, tex, srv, srvMip0, retire, est });
	m_texPoolBytes += est;
	ReleaseSRWLockExclusive(&m_texPoolLock);
	for (const auto &e : evicted) {
		DeferRelease(e.srvMip0);
		DeferRelease(e.srv);
		DeferRelease(e.tex);
	}
}

void ProxyD3D11Device9::ClearTex2DPool()
{
	std::vector<Tex2DPoolEntry> local;
	AcquireSRWLockExclusive(&m_texPoolLock);
	local.swap(m_tex2dPool);
	m_texPoolBytes = 0;
	ReleaseSRWLockExclusive(&m_texPoolLock);
	for (const auto &e : local) {
		if (e.srvMip0) e.srvMip0->Release();
		if (e.srv)     e.srv->Release();
		if (e.tex)     e.tex->Release();
	}
	RawByteBufTrim();
}

ID3D11RenderTargetView *D11Surface9::EnsureRtv()
{
	if (!m_rtv && m_dev && m_tex)
		m_rtv = m_dev->CreateLevelRtv(m_tex, m_desc.Format, m_subresource);
	return m_rtv;
}

void D11Surface9::EnsureCpuBuf(bool zeroInit)
{
	const uint32_t pitch = CalcMipRowPitch(m_desc.Format, m_desc.Width);
	const uint32_t size  = CalcMipSliceSize(m_desc.Format, m_desc.Width, m_desc.Height);
	if (m_cpuBuf.size() != size)
		m_cpuBuf.allocate(size, zeroInit);
	m_cpuPitch = static_cast<int>(pitch);
}

bool D11Surface9::TryTrimCpuBufIfTransient(bool forceDrop)
{
	if (!forceDrop && HasInflightUploads()) {
		m_trimQueued = true;
		return false;
	}
	m_trimQueued = false;
	if ((m_desc.Usage & D3DUSAGE_DYNAMIC) == 0 && !m_isMainBB && !m_keepCpuBuf)
		m_cpuBuf.clear();
	return true;
}

HRESULT STDMETHODCALLTYPE D11Surface9::LockRect(D3DLOCKED_RECT *pLockedRect, CONST RECT *pRect, DWORD Flags)
{
	if (!pLockedRect) return D3DERR_INVALIDCALL;
	const bool isReadOnly         = (Flags & D3DLOCK_READONLY) != 0;
	const bool isFullRect         = !pRect || (pRect->left == 0 && pRect->top == 0 &&
	                                           static_cast<uint32_t>(pRect->right) == m_desc.Width &&
	                                           static_cast<uint32_t>(pRect->bottom) == m_desc.Height);
	const bool isDiscard          = ((Flags & D3DLOCK_DISCARD) != 0) && isFullRect;
	const bool wasEmpty           = m_cpuBuf.empty();
	const bool isBcFmt            = IsBlockCompressedD3D9Format(m_desc.Format);
	const bool singleLvlRgba      = !isBcFmt && m_desc.Pool == D3DPOOL_MANAGED &&
	                                m_desc.Format == D3DFMT_A8R8G8B8 && (!m_ownerTex || m_ownerTex->Levels() <= 1u);
	const bool needEvictedRestore = wasEmpty && m_uploadedOnce && !isDiscard &&
	                                (!isFullRect || isReadOnly || singleLvlRgba);
	const bool willReadback       = (m_isMainBB || m_gpuWritten || needEvictedRestore) && m_dev && m_tex;
	if ((!isReadOnly || willReadback) && HasInflightUploads() && m_dev)
		m_dev->DrainStaticTexUploads();
	// Skip pointless 1-8 MB memset(0) when ReadbackSurfaceToCpu or a full-rect write is about to overwrite the entire CPU buffer.
	const bool wantZero = !willReadback && (!isFullRect || isReadOnly);
	EnsureCpuBuf(wantZero);
	if (m_cpuBuf.empty()) return D3DERR_OUTOFVIDEOMEMORY;

	m_lockReadOnly = isReadOnly;
	m_lockDiscard  = isDiscard;
	if (!isReadOnly || willReadback)
		m_cpuBuf.ensureWritable(!willReadback && !m_lockDiscard);
	if (m_lockDiscard) m_hasPartialLock = false;
	m_hasLockRect  = !isFullRect;
	if (pRect) m_lockRect = *pRect;
	if (!isFullRect) m_hasPartialLock = true;
	if (!isFullRect || m_uploadedOnce)
		m_keepCpuBuf = true; // Sub-rect / repeated updaters (CEF, ID3DXFont, AmazingPainter) retain CPU backing without GPU readback.

	// Restore evicted D3DPOOL_MANAGED textures from VRAM once on non-discard re-lock (e.g. AmazingPainter
	// RGB-only updates preserving startup alpha=0xFF) and pin m_keepCpuBuf so future locks never stall.
	if (needEvictedRestore && m_desc.Pool == D3DPOOL_MANAGED && !m_gpuWritten && m_cpuBuf.size() <= 4u * 1024u * 1024u)
		m_keepCpuBuf = true;
	if (willReadback) {
		const char *rbTag = m_lockReadOnly ? "LockRect(RO)" : ((m_gpuWritten || m_isMainBB) ? "LockRect(RW)" : "LockRect(Restore)");
		if (m_dev->ReadbackSurfaceToCpu(this, rbTag)) {
			if (!m_isMainBB) {
				m_gpuWritten = false;
				if ((m_lockReadOnly || needEvictedRestore) && m_cpuBuf.size() <= 4u * 1024u * 1024u)
					m_keepCpuBuf = true;
			}
		} else if (wasEmpty) {
			memset(m_cpuBuf.data(), 0, m_cpuBuf.size());
		}
	}

	pLockedRect->Pitch = m_cpuPitch;
	if (!pRect) {
		pLockedRect->pBits = m_cpuBuf.data();
		return D3D_OK;
	}
	const uint32_t baseW = m_ownerTex ? m_ownerTex->Width() : m_desc.Width;
	const uint32_t baseH = m_ownerTex ? m_ownerTex->Height() : m_desc.Height;
	const FormatInfo fi = GetFormatInfo(m_desc.Format, false, baseW, baseH);
	if (fi.isBlockCompressed || IsBlockCompressedD3D9Format(m_desc.Format)) {
		const uint32_t bx = static_cast<uint32_t>(pRect->left) / 4u;
		const uint32_t by = static_cast<uint32_t>(pRect->top) / 4u;
		pLockedRect->pBits = m_cpuBuf.data() + static_cast<size_t>(by) * m_cpuPitch + bx * fi.bytesPerPixel;
	} else {
		pLockedRect->pBits = m_cpuBuf.data() + static_cast<size_t>(pRect->top) * m_cpuPitch +
		                     static_cast<size_t>(pRect->left) * fi.bytesPerPixel;
	}
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE D11Surface9::UnlockRect()
{
	if (m_lockReadOnly || !m_dev || !m_tex) {
		m_lockReadOnly = false;
		if (m_tex && (m_desc.Usage & D3DUSAGE_DYNAMIC) == 0 && !m_isMainBB && !m_keepCpuBuf) {
			if (!HasInflightUploads()) m_cpuBuf.clear();
			else if (!m_trimQueued && m_dev) { m_trimQueued = true; m_dev->DeferTrimCpuBuf(this, static_cast<uint32_t>(m_cpuBuf.size())); }
		}
		return D3D_OK;
	}
	const uint32_t baseW = m_ownerTex ? m_ownerTex->Width() : m_desc.Width;
	const uint32_t baseH = m_ownerTex ? m_ownerTex->Height() : m_desc.Height;
	const FormatInfo fi = GetFormatInfo(m_desc.Format, false, baseW, baseH);
	const bool isBcFmt  = fi.isBlockCompressed || IsBlockCompressedD3D9Format(m_desc.Format);
	uint32_t x = 0, y = 0, w = m_desc.Width, h = m_desc.Height;
	if (!m_uploadedOnce && m_needsFullInit && m_hasLockRect && !isBcFmt)
		m_hasLockRect = false; // First upload to recycled VRAM texture must overwrite stale pixels outside pRect.
	if (m_hasLockRect && !isBcFmt) {
		x = static_cast<uint32_t>((std::max)(0L, m_lockRect.left));
		y = static_cast<uint32_t>((std::max)(0L, m_lockRect.top));
		const uint32_t rx = static_cast<uint32_t>((std::min)(static_cast<LONG>(m_desc.Width), m_lockRect.right));
		const uint32_t ry = static_cast<uint32_t>((std::min)(static_cast<LONG>(m_desc.Height), m_lockRect.bottom));
		if (rx <= x || ry <= y) {
			m_hasLockRect = false;
			return D3D_OK;
		}
		w = rx - x;
		h = ry - y;
	}

	LARGE_INTEGER tu0{}, tu1{};
	QueryPerformanceCounter(&tu0);
	if (m_needsCpuConv) {
		const uint8_t *src = m_cpuBuf.data() + static_cast<size_t>(y) * m_cpuPitch +
		                     static_cast<size_t>(x) * fi.bytesPerPixel;
		m_dev->RecordUploadTex2DConverted(this, m_tex, m_subresource, m_desc.Format, x, y, w, h, src, m_cpuPitch);
	} else if (m_hasLockRect && !fi.isBlockCompressed && (x != 0 || w != m_desc.Width)) {
		const uint32_t rowBytes = w * fi.bytesPerPixel;
		const uint8_t *src = m_cpuBuf.data() + static_cast<size_t>(y) * m_cpuPitch +
		                     static_cast<size_t>(x) * fi.bytesPerPixel;
		m_dev->RecordUploadTex2DRows(this, m_tex, m_subresource, x, y, w, h, src, m_cpuPitch, rowBytes);
	} else {
		const uint8_t *src = fi.isBlockCompressed
			? m_cpuBuf.data()
			: (m_cpuBuf.data() + static_cast<size_t>(y) * m_cpuPitch);
		m_dev->RecordUploadTex2D(this, m_tex, m_subresource, x, y, w, h, src,
		                         static_cast<uint32_t>(m_cpuPitch), fi.isBlockCompressed);
	}
	QueryPerformanceCounter(&tu1);
	Diag().simTexUpQpc += static_cast<uint64_t>(tu1.QuadPart - tu0.QuadPart);
	m_gpuWritten    = false;
	m_uploadedOnce  = true;
	m_needsFullInit = false;
	if (m_ownerTex) {
		m_ownerTex->MarkMipUploaded(m_subresource);
		if (m_subresource == 0 && m_ownerTex->HasAutoGenMips() && m_ownerTex->FullSrv()) {
			m_dev->RecordGenerateMips(m_ownerTex, m_ownerTex->FullSrv());
			m_ownerTex->MarkAllMipsUploaded();
		}
	}
	// Release persistent CPU staging buffer on large/compressed one-shot textures to save 32-bit VA;
	// keep <= 256 KB uncompressed top-level managed textures (e.g. 256x256 ID3DXFont glyph atlases)
	// so sub-rect glyph uploads never trigger mid-frame GPU readback stalls.
	const bool keepManagedSmall = !fi.isBlockCompressed &&
		((m_cpuBuf.size() <= 64u * 1024u) ||
		 (m_desc.Pool == D3DPOOL_MANAGED && m_subresource == 0 && m_cpuBuf.size() <= 256u * 1024u));
	if ((m_desc.Usage & D3DUSAGE_DYNAMIC) == 0 && !m_isMainBB && !m_keepCpuBuf && !keepManagedSmall) {
		if (!m_trimQueued && m_dev) {
			m_trimQueued = true;
			m_dev->DeferTrimCpuBuf(this, static_cast<uint32_t>(m_cpuBuf.size()));
		}
	}
	m_hasLockRect = false;
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE D11Surface9::GetDC(HDC *phdc)
{
	if (!phdc) return D3DERR_INVALIDCALL;
	if (!m_dc) {
		BITMAPINFO bmi{};
		bmi.bmiHeader.biSize        = sizeof(BITMAPINFOHEADER);
		bmi.bmiHeader.biWidth       = static_cast<LONG>(m_desc.Width);
		bmi.bmiHeader.biHeight      = -static_cast<LONG>(m_desc.Height);
		bmi.bmiHeader.biPlanes      = 1;
		bmi.bmiHeader.biBitCount    = 32;
		bmi.bmiHeader.biCompression = BI_RGB;
		m_dc    = CreateCompatibleDC(nullptr);
		m_dcBmp = CreateDIBSection(m_dc, &bmi, DIB_RGB_COLORS, &m_dcBits, nullptr, 0);
		if (!m_dc || !m_dcBmp || !m_dcBits) return E_FAIL;
		SelectObject(m_dc, m_dcBmp);
	}
	// Preserve existing surface pixels into the GDI DIB before returning HDC.
	if ((m_gpuWritten || m_uploadedOnce) && m_dev && m_tex) {
		if (HasInflightUploads()) m_dev->DrainStaticTexUploads();
		if (m_gpuWritten || m_cpuBuf.empty())
			m_dev->ReadbackSurfaceToCpu(this, "GetDC");
		if (!m_cpuBuf.empty()) {
			if (m_needsCpuConv) {
				ConvertToBgra8(m_desc.Format, m_cpuBuf.data(), m_cpuPitch,
				               static_cast<uint8_t *>(m_dcBits), static_cast<int>(m_desc.Width * 4u),
				               m_desc.Width, m_desc.Height);
			} else if (m_cpuPitch >= static_cast<int>(m_desc.Width * 4u)) {
				for (uint32_t y = 0; y < m_desc.Height; ++y) {
					memcpy(static_cast<uint8_t *>(m_dcBits) + static_cast<size_t>(y) * m_desc.Width * 4u,
					       m_cpuBuf.data() + static_cast<size_t>(y) * m_cpuPitch, m_desc.Width * 4u);
				}
			}
		}
	}
	*phdc = m_dc;
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE D11Surface9::ReleaseDC(HDC hdc)
{
	if (!hdc || hdc != m_dc || !m_dcBits || !m_dev || !m_tex)
		return D3D_OK;
	// Win32 GDI clears the alpha byte of 32bpp DIBs to 0; force opaque alpha for X*/opaque formats.
	const bool forceOpaque = (m_desc.Format == D3DFMT_X8R8G8B8 || m_desc.Format == D3DFMT_X8B8G8R8 ||
	                          m_desc.Format == D3DFMT_R5G6B5   || m_desc.Format == D3DFMT_X1R5G5B5 ||
	                          m_desc.Format == D3DFMT_X4R4G4B4 || m_desc.Format == D3DFMT_R8G8B8);
	if (forceOpaque) {
		auto *px = static_cast<uint8_t *>(m_dcBits);
		const size_t n = static_cast<size_t>(m_desc.Width) * m_desc.Height;
		for (size_t i = 0; i < n; ++i) px[i * 4 + 3] = 255u;
	}
	m_dev->RecordUploadTex2D(this, m_tex, m_subresource, 0, 0, m_desc.Width, m_desc.Height,
	                         m_dcBits, m_desc.Width * 4u, false);
	// Drop any older CPU shadow so a subsequent LockRect reads back the GDI-drawn pixels cleanly.
	if (HasInflightUploads() && m_dev) m_dev->DrainStaticTexUploads();
	m_cpuBuf.clear();
	m_gpuWritten    = false;
	m_uploadedOnce  = true;
	m_needsFullInit = false;
	if (m_ownerTex) {
		m_ownerTex->MarkMipUploaded(m_subresource);
		if (m_subresource == 0 && m_ownerTex->HasAutoGenMips() && m_ownerTex->FullSrv()) {
			m_dev->RecordGenerateMips(m_ownerTex, m_ownerTex->FullSrv());
			m_ownerTex->MarkAllMipsUploaded();
		}
	}
	return D3D_OK;
}

// -----------------------------------------------------------------------------
// D11Texture9
// -----------------------------------------------------------------------------

const void *D11Texture9::s_vtbl = nullptr;

D11Texture9::D11Texture9(ProxyD3D11Device9 *dev, ID3D11Texture2D *tex, ID3D11ShaderResourceView *srv,
                         UINT w, UINT h, UINT levels, DWORD usage, D3DFORMAT fmt, D3DPOOL pool, bool needsCpuConv,
                         ID3D11ShaderResourceView *srvMip0, bool autoGenMips, bool canGenMips)
	: m_dev(dev), m_tex(tex), m_srv(srv), m_srvMip0(srvMip0), m_w(w), m_h(h), m_levels(levels),
	  m_usage(usage), m_fmt(fmt), m_pool(pool), m_autoGenMips(autoGenMips), m_canGenMips(canGenMips),
	  m_uniqueId(g_nextTexUniqueId.fetch_add(1ull, std::memory_order_relaxed))
{
	if (!s_vtbl) s_vtbl = *reinterpret_cast<const void * const *>(this);
	UpdateValidMipCount();
	if (m_dev) m_dev->AddRef();
	if (m_tex) m_tex->AddRef();
	if (m_srv) m_srv->AddRef();
	if (m_srvMip0) m_srvMip0->AddRef();

	m_isDepth = ((usage & D3DUSAGE_DEPTHSTENCIL) != 0) || GetFormatInfo(fmt, false).isDepth;
	m_surfs.resize(levels, nullptr);
	for (UINT lvl = 0; lvl < levels; ++lvl) {
		D3DSURFACE_DESC sd{};
		sd.Format = fmt;
		sd.Type   = D3DRTYPE_SURFACE;
		sd.Usage  = usage;
		sd.Pool   = pool;
		sd.Width  = (std::max)(1u, w >> lvl);
		sd.Height = (std::max)(1u, h >> lvl);

		ID3D11RenderTargetView *rtv = nullptr;
		ID3D11DepthStencilView *dsv = nullptr;
		if ((usage & D3DUSAGE_RENDERTARGET) && m_dev && m_tex)
			rtv = m_dev->CreateLevelRtv(m_tex, fmt, lvl);
		else if (m_isDepth && m_dev && m_tex)
			dsv = m_dev->CreateLevelDsv(m_tex, fmt, lvl, false);

		auto *s = new D11Surface9(m_dev, static_cast<IDirect3DTexture9 *>(this), m_tex,
		                          rtv, dsv, m_srv, lvl, sd, needsCpuConv);
		s->SetOwnerTex(this);
		if (rtv) rtv->Release();
		if (dsv) dsv->Release();
		m_surfs[lvl] = s;
	}
}

D11Texture9::~D11Texture9()
{
	for (D11Surface9 *s : m_surfs)
		delete s;
	m_surfs.clear();
	if (m_dev) {
		m_dev->RecordRetainedEvictTex(m_uniqueId);
		if (m_poolable && m_tex && m_srv) {
			ProxyD3D11Device9::Tex2DPoolKey pk{ m_w, m_h, m_levels, m_dxgiTexFmt, m_dxgiSrvFmt,
			                                    m_bindFlags, m_miscFlags, m_srvMip0 != nullptr };
			m_dev->RecyclePooledTex(pk, m_tex, m_srv, m_srvMip0);
			m_tex = nullptr; m_srv = nullptr; m_srvMip0 = nullptr;
		} else {
			m_dev->DeferRelease(m_srvMip0);
			m_dev->DeferRelease(m_srv);
			m_dev->DeferRelease(m_tex);
		}
		m_dev->Release();
	} else {
		if (m_srvMip0) m_srvMip0->Release();
		if (m_srv) m_srv->Release();
		if (m_tex) m_tex->Release();
	}
}

HRESULT STDMETHODCALLTYPE D11Texture9::QueryInterface(REFIID riid, void **ppv)
{
	if (!ppv) return E_POINTER;
	if (riid == IID_IUnknown || riid == IID_IDirect3DResource9 ||
	    riid == IID_IDirect3DBaseTexture9 || riid == IID_IDirect3DTexture9) {
		*ppv = static_cast<IDirect3DTexture9 *>(this);
		AddRef();
		return S_OK;
	}
	*ppv = nullptr;
	return E_NOINTERFACE;
}

ULONG STDMETHODCALLTYPE D11Texture9::AddRef() { return m_refs.AddRefPublic(); }
ULONG STDMETHODCALLTYPE D11Texture9::Release()
{
	bool del = false;
	const ULONG r = m_refs.ReleasePublic(del);
	if (del) delete this;
	return r;
}
void D11Texture9::AddRefPrivate()  { m_refs.AddRefPrivate(); }
void D11Texture9::ReleasePrivate() { if (m_refs.ReleasePrivate()) delete this; }

HRESULT STDMETHODCALLTYPE D11Texture9::GetDevice(IDirect3DDevice9 **pp)
{
	if (!pp) return D3DERR_INVALIDCALL;
	*pp = m_dev;
	if (m_dev) m_dev->AddRef();
	return D3D_OK;
}

void D11Texture9::GenerateMipSubLevels()
{
	if (m_dev && m_srv && m_autoGenMips) {
		m_dev->RecordGenerateMips(this, m_srv);
		MarkAllMipsUploaded();
	}
}

HRESULT STDMETHODCALLTYPE D11Texture9::GetLevelDesc(UINT Level, D3DSURFACE_DESC *pDesc)
{
	if (Level >= m_surfs.size() || !pDesc) return D3DERR_INVALIDCALL;
	return m_surfs[Level]->GetDesc(pDesc);
}

HRESULT STDMETHODCALLTYPE D11Texture9::GetSurfaceLevel(UINT Level, IDirect3DSurface9 **pp)
{
	if (Level >= m_surfs.size() || !pp) return D3DERR_INVALIDCALL;
	*pp = m_surfs[Level];
	m_surfs[Level]->AddRef();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE D11Texture9::LockRect(UINT Level, D3DLOCKED_RECT *pLockedRect, CONST RECT *pRect, DWORD Flags)
{
	if (Level >= m_surfs.size()) return D3DERR_INVALIDCALL;
	return m_surfs[Level]->LockRect(pLockedRect, pRect, Flags);
}

HRESULT STDMETHODCALLTYPE D11Texture9::UnlockRect(UINT Level)
{
	if (Level >= m_surfs.size()) return D3DERR_INVALIDCALL;
	return m_surfs[Level]->UnlockRect();
}

// -----------------------------------------------------------------------------
// D11CubeTexture9
// -----------------------------------------------------------------------------

D11CubeTexture9::D11CubeTexture9(ProxyD3D11Device9 *dev, ID3D11Texture2D *tex, ID3D11ShaderResourceView *srv,
                                 UINT edge, UINT levels, DWORD usage, D3DFORMAT fmt, D3DPOOL pool, bool needsCpuConv)
	: m_dev(dev), m_tex(tex), m_srv(srv), m_edge(edge), m_levels(levels),
	  m_usage(usage), m_fmt(fmt), m_pool(pool),
	  m_uniqueId(g_nextTexUniqueId.fetch_add(1ull, std::memory_order_relaxed))
{
	if (m_dev) m_dev->AddRef();
	if (m_tex) m_tex->AddRef();
	if (m_srv) m_srv->AddRef();

	m_surfs.resize(6u * levels, nullptr);
	for (UINT face = 0; face < 6u; ++face) {
		for (UINT lvl = 0; lvl < levels; ++lvl) {
			D3DSURFACE_DESC sd{};
			sd.Format = fmt;
			sd.Type   = D3DRTYPE_SURFACE;
			sd.Usage  = usage;
			sd.Pool   = pool;
			sd.Width  = (std::max)(1u, edge >> lvl);
			sd.Height = (std::max)(1u, edge >> lvl);
			const UINT subres = face * levels + lvl;
			ID3D11RenderTargetView *rtv = nullptr;
			if ((usage & D3DUSAGE_RENDERTARGET) != 0 && m_dev && m_tex)
				rtv = m_dev->CreateLevelRtv(m_tex, fmt, subres);
			auto *s = new D11Surface9(m_dev, static_cast<IDirect3DCubeTexture9 *>(this), m_tex,
			                          rtv, nullptr, m_srv, subres, sd, needsCpuConv);
			if (rtv) rtv->Release();
			s->SetOwnerCube(this);
			m_surfs[subres] = s;
		}
	}
}

D11CubeTexture9::~D11CubeTexture9()
{
	for (D11Surface9 *s : m_surfs) delete s;
	m_surfs.clear();
	if (m_dev) {
		m_dev->RecordRetainedEvictTex(m_uniqueId);
		m_dev->DeferRelease(m_srv);
		m_dev->DeferRelease(m_tex);
		m_dev->Release();
	}
}

HRESULT STDMETHODCALLTYPE D11CubeTexture9::QueryInterface(REFIID riid, void **ppv)
{
	if (!ppv) return E_POINTER;
	if (riid == IID_IUnknown || riid == IID_IDirect3DResource9 ||
	    riid == IID_IDirect3DBaseTexture9 || riid == IID_IDirect3DCubeTexture9) {
		*ppv = static_cast<IDirect3DCubeTexture9 *>(this);
		AddRef();
		return S_OK;
	}
	*ppv = nullptr;
	return E_NOINTERFACE;
}

ULONG STDMETHODCALLTYPE D11CubeTexture9::AddRef() { return m_refs.AddRefPublic(); }
ULONG STDMETHODCALLTYPE D11CubeTexture9::Release()
{
	bool del = false;
	const ULONG r = m_refs.ReleasePublic(del);
	if (del) delete this;
	return r;
}
void D11CubeTexture9::AddRefPrivate()  { m_refs.AddRefPrivate(); }
void D11CubeTexture9::ReleasePrivate() { if (m_refs.ReleasePrivate()) delete this; }

HRESULT STDMETHODCALLTYPE D11CubeTexture9::GetDevice(IDirect3DDevice9 **pp)
{
	if (!pp) return D3DERR_INVALIDCALL;
	*pp = m_dev;
	if (m_dev) m_dev->AddRef();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE D11CubeTexture9::GetLevelDesc(UINT Level, D3DSURFACE_DESC *pDesc)
{
	if (Level >= m_levels || !pDesc) return D3DERR_INVALIDCALL;
	return m_surfs[Level]->GetDesc(pDesc);
}

HRESULT STDMETHODCALLTYPE D11CubeTexture9::GetCubeMapSurface(D3DCUBEMAP_FACES Face, UINT Level, IDirect3DSurface9 **pp)
{
	const UINT idx = static_cast<UINT>(Face) * m_levels + Level;
	if (idx >= m_surfs.size() || !pp) return D3DERR_INVALIDCALL;
	*pp = m_surfs[idx];
	m_surfs[idx]->AddRef();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE D11CubeTexture9::LockRect(D3DCUBEMAP_FACES Face, UINT Level, D3DLOCKED_RECT *pLockedRect, CONST RECT *pRect, DWORD Flags)
{
	const UINT idx = static_cast<UINT>(Face) * m_levels + Level;
	if (idx >= m_surfs.size()) return D3DERR_INVALIDCALL;
	return m_surfs[idx]->LockRect(pLockedRect, pRect, Flags);
}

HRESULT STDMETHODCALLTYPE D11CubeTexture9::UnlockRect(D3DCUBEMAP_FACES Face, UINT Level)
{
	const UINT idx = static_cast<UINT>(Face) * m_levels + Level;
	if (idx >= m_surfs.size()) return D3DERR_INVALIDCALL;
	return m_surfs[idx]->UnlockRect();
}

} // namespace mc::gfx
