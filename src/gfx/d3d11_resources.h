// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <atomic>
#include <d3d9.h>
#include <d3d11.h>
#include <new>
#include <stdint.h>
#include <string.h>
#include <vector>

namespace mc::gfx {

// Thread-safe size-matched pool for >=64KB staging buffers (zero-copy dynamic tex uploads, zero page-fault churn).
uint8_t *RawByteBufAlloc(size_t n) noexcept;
void     RawByteBufRecycle(uint8_t *p, size_t n) noexcept;
void     RawByteBufTrim() noexcept;

// Copy-on-write ref-counted byte buffer backed by RawByteBufAlloc/RawByteBufRecycle:
// eliminates 8-33 MB CEF/dynamic-texture memcpy on UnlockRect while preserving full D3D9 partial-write semantics.
class RawByteBuf {
public:
	struct SharedBlock {
		uint8_t              *ptr;
		size_t                sz;
		std::atomic<uint32_t> refs;
		void AddRef() noexcept { refs.fetch_add(1u, std::memory_order_relaxed); }
		void Release() noexcept
		{
			if (refs.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
				RawByteBufRecycle(ptr, sz);
				delete this;
			}
		}
	};

	RawByteBuf() = default;
	~RawByteBuf() { clear(); }
	RawByteBuf(const RawByteBuf &) = delete;
	RawByteBuf &operator=(const RawByteBuf &) = delete;

	uint8_t *data() { return m_blk ? m_blk->ptr : nullptr; }
	const uint8_t *data() const { return m_blk ? m_blk->ptr : nullptr; }
	size_t size() const { return m_blk ? m_blk->sz : 0u; }
	bool empty() const { return !m_blk || m_blk->sz == 0u || !m_blk->ptr; }
	bool isShared() const noexcept { return m_blk && m_blk->refs.load(std::memory_order_acquire) > 1u; }

	void clear()
	{
		if (m_blk) { m_blk->Release(); m_blk = nullptr; }
	}

	SharedBlock *retainShare() noexcept
	{
		if (!m_blk) return nullptr;
		m_blk->AddRef();
		return m_blk;
	}

	void ensureWritable(bool preserveContents)
	{
		if (!isShared()) return;
		const size_t n = m_blk->sz;
		uint8_t *p = RawByteBufAlloc(n);
		auto *nb = p ? new (std::nothrow) SharedBlock{ p, n, { 1u } } : nullptr;
		if (!nb) { if (p) RawByteBufRecycle(p, n); return; }
		if (m_blk->ptr)
			memcpy(p, m_blk->ptr, n);
		else if (p)
			memset(p, 0, n);
		(void)preserveContents;
		m_blk->Release();
		m_blk = nb;
	}

	void allocate(size_t n, bool zeroInit)
	{
		if (n == 0) { clear(); return; }
		if (!m_blk || m_blk->sz != n) {
			clear();
			uint8_t *p = RawByteBufAlloc(n);
			m_blk = p ? new (std::nothrow) SharedBlock{ p, n, { 1u } } : nullptr;
			if (!m_blk && p) RawByteBufRecycle(p, n);
		}
		if (zeroInit && m_blk && m_blk->ptr) {
			ensureWritable(false);
			if (m_blk && m_blk->ptr) memset(m_blk->ptr, 0, m_blk->sz);
		}
	}

private:
	SharedBlock *m_blk = nullptr;
};

class ProxyD3D11Device9;
class D11Texture9;
class D11CubeTexture9;

// Dual 32-bit refcount: pub is returned to D3D9 callers, total includes internal RenderThread refs.
struct DualRefCount {
	volatile LONG pub   = 1;
	volatile LONG total = 1;

	ULONG AddRefPublic()
	{
		InterlockedIncrement(&total);
		return static_cast<ULONG>(InterlockedIncrement(&pub));
	}
	ULONG ReleasePublic(bool &shouldDelete)
	{
		const LONG nextPub = InterlockedDecrement(&pub);
		if (nextPub < 0) {
			InterlockedIncrement(&pub);
			shouldDelete = false;
			return 0;
		}
		const LONG rem = InterlockedDecrement(&total);
		shouldDelete = (rem == 0);
		return static_cast<ULONG>(nextPub);
	}
	void AddRefPrivate()  { InterlockedIncrement(&total); }
	bool ReleasePrivate() { return InterlockedDecrement(&total) == 0; }
};

// Defers COM deletion by 3 RenderThread frames so in-flight D3D11 commands never UAF.
class DeferredReleaseQueue {
public:
	void Enqueue(IUnknown *obj, uint64_t retireFrame);
	void FlushUpTo(uint64_t completedFrame, size_t maxRelease = 64u);
	void FlushAll();

private:
	struct Entry {
		IUnknown *obj;
		uint64_t  retireFrame;
	};
	SRWLOCK            m_lock = SRWLOCK_INIT;
	std::vector<Entry> m_entries;
};

struct D3D9InlineConst {
	uint32_t regIndex;
	float    val[4];
};

struct D3D9VsInputDecl {
	uint8_t vReg;
	uint8_t usage;
	uint8_t usageIndex;
};

struct TranspiledShader {
	bool                         isPixelShader = false;
	uint8_t                      majorVer      = 0;
	uint8_t                      minorVer      = 0;
	uint64_t                     hash          = 0;
	std::vector<uint8_t>         dxbc;
	std::vector<uint8_t>         dxbcAlphaTest;
	std::vector<D3D9InlineConst> inlineConsts;
	std::vector<D3D9VsInputDecl> vsInputs;
	uint32_t                     samplerMask       = 0;
	uint32_t                     maxConstF         = 256;
	uint32_t                     defBoolMask       = 0;
	uint32_t                     defBoolVal        = 0;
	bool                         usesRelativeConst = false;
	bool                         usesBoolConst     = false;
	bool                         wroteFog          = false;
	ID3D11VertexShader          *vs          = nullptr;
	ID3D11PixelShader           *ps          = nullptr;
	ID3D11PixelShader           *psAlphaTest = nullptr;
};

class D11Surface9 final : public IDirect3DSurface9 {
public:
	D11Surface9(ProxyD3D11Device9 *dev, IUnknown *ownerContainer, ID3D11Texture2D *tex,
	            ID3D11RenderTargetView *rtv, ID3D11DepthStencilView *dsv, ID3D11ShaderResourceView *srv,
	            UINT subresource, const D3DSURFACE_DESC &desc, bool needsCpuConv,
	            bool isMainBB = false, bool isMainDS = false);
	~D11Surface9();

	HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void **ppv) override;
	ULONG   STDMETHODCALLTYPE AddRef() override;
	ULONG   STDMETHODCALLTYPE Release() override;
	void    AddRefPrivate();
	void    ReleasePrivate();

	HRESULT STDMETHODCALLTYPE GetDevice(IDirect3DDevice9 **pp) override;
	HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID, CONST void *, DWORD, DWORD) override { return S_OK; }
	HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID, void *, DWORD *) override { return D3DERR_NOTFOUND; }
	HRESULT STDMETHODCALLTYPE FreePrivateData(REFGUID) override { return S_OK; }
	DWORD   STDMETHODCALLTYPE SetPriority(DWORD) override { return 0; }
	DWORD   STDMETHODCALLTYPE GetPriority() override { return 0; }
	void    STDMETHODCALLTYPE PreLoad() override {}
	D3DRESOURCETYPE STDMETHODCALLTYPE GetType() override { return D3DRTYPE_SURFACE; }
	HRESULT STDMETHODCALLTYPE GetContainer(REFIID riid, void **pp) override;
	HRESULT STDMETHODCALLTYPE GetDesc(D3DSURFACE_DESC *pDesc) override;
	HRESULT STDMETHODCALLTYPE LockRect(D3DLOCKED_RECT *pLockedRect, CONST RECT *pRect, DWORD Flags) override;
	HRESULT STDMETHODCALLTYPE UnlockRect() override;
	HRESULT STDMETHODCALLTYPE GetDC(HDC *phdc) override;
	HRESULT STDMETHODCALLTYPE ReleaseDC(HDC hdc) override;

	void UpdateMainTargets(ID3D11Texture2D *tex, ID3D11RenderTargetView *rtv,
	                       ID3D11DepthStencilView *dsv, ID3D11ShaderResourceView *srv,
	                       UINT w, UINT h, D3DMULTISAMPLE_TYPE msaaType = D3DMULTISAMPLE_NONE, DWORD msaaQual = 0);
	void SetOwnerTex(D11Texture9 *t) { m_ownerTex = t; }
	void SetOwnerCube(D11CubeTexture9 *c) { m_ownerCube = c; }
	D11Texture9 *OwnerTex() const { return m_ownerTex; }
	void MarkGpuWritten();
	void ClearGpuWritten() { m_gpuWritten = false; }
	void MarkNeedsFullInit() { m_needsFullInit = true; }
	void AttachGpuShadowTex(ID3D11Texture2D *tex, ID3D11ShaderResourceView *srv,
	                        bool pooled = false, DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN);
	void EnsureCpuBuf(bool zeroInit = false);
	bool TryTrimCpuBufIfTransient(bool forceDrop = false);
	ID3D11RenderTargetView *EnsureRtv();

	ID3D11Texture2D          *D3DTex() const { return m_tex; }
	ID3D11RenderTargetView   *Rtv() const { return m_rtv; }
	ID3D11DepthStencilView   *Dsv() const { return m_dsv; }
	ID3D11DepthStencilView   *RoDsv() const { return m_roDsv; }
	ID3D11ShaderResourceView *Srv() const { return m_srv; }
	void                      SwapTexAndSrv(ID3D11Texture2D *newTex, ID3D11ShaderResourceView *newSrv)
	{
		if (newTex) newTex->AddRef();
		if (newSrv) newSrv->AddRef();
		if (m_tex)  m_tex->Release();
		if (m_srv)  m_srv->Release();
		m_tex = newTex; m_srv = newSrv;
	}
	UINT                      SampleCount() const { return m_sampleCount; }
	UINT                      Subresource() const { return m_subresource; }
	const D3DSURFACE_DESC    &Desc() const { return m_desc; }
	bool                      IsMainBackBuffer() const { return m_isMainBB; }
	bool                      IsMainDepth() const { return m_isMainDS; }
	bool                      NeedsCpuConv() const { return m_needsCpuConv; }
	bool                      IsGpuWritten() const { return m_gpuWritten; }
	bool                      WasUploadedOnce() const { return m_uploadedOnce; }
	bool                      HasPartialLock() const { return m_hasPartialLock; }
	bool                      WasLockedDiscard() const { return m_lockDiscard; }
	RawByteBuf               &CpuBuf() { return m_cpuBuf; }
	void                      AddInflightUpload() noexcept { m_inflightUploads.fetch_add(1u, std::memory_order_relaxed); }
	void                      ReleaseInflightUpload() noexcept { m_inflightUploads.fetch_sub(1u, std::memory_order_release); }
	bool                      HasInflightUploads() const noexcept { return m_inflightUploads.load(std::memory_order_acquire) != 0u; }
	int                       CpuPitch() const { return m_cpuPitch; }

	uint32_t m_lastRetainFrame   = 0;
	uint64_t m_offCmdWriteFrame  = 0;
	uint64_t m_mainCmdWriteFrame = 0;
	bool     m_noOffscreenIso    = false;

private:
	ProxyD3D11Device9        *m_dev;
	IUnknown                 *m_owner;
	D11Texture9              *m_ownerTex  = nullptr;
	D11CubeTexture9          *m_ownerCube = nullptr;
	DualRefCount              m_refs;
	ID3D11Texture2D          *m_tex = nullptr;
	ID3D11RenderTargetView   *m_rtv = nullptr;
	ID3D11DepthStencilView   *m_dsv = nullptr;
	ID3D11DepthStencilView   *m_roDsv = nullptr;
	ID3D11ShaderResourceView *m_srv = nullptr;
	UINT                      m_subresource  = 0;
	UINT                      m_sampleCount  = 1u;
	D3DSURFACE_DESC           m_desc{};
	bool                      m_needsCpuConv = false;
	bool                      m_isMainBB     = false;
	bool                      m_isMainDS     = false;
	bool                      m_gpuWritten   = false;
	bool                      m_uploadedOnce = false;
	bool                      m_keepCpuBuf   = false;
	bool                      m_lockReadOnly = false;
	bool                      m_hasLockRect    = false;
	bool                      m_hasPartialLock = false;
	bool                      m_lockDiscard    = false;
	bool                      m_trimQueued   = false;
	bool                      m_needsFullInit = false;
	bool                      m_pooledShadow = false;
	DXGI_FORMAT               m_shadowFmt    = DXGI_FORMAT_UNKNOWN;
	RECT                      m_lockRect{};
	RawByteBuf                m_cpuBuf;
	std::atomic<uint32_t>     m_inflightUploads{ 0u };
	int                       m_cpuPitch = 0;
	HDC                       m_dc       = nullptr;
	HBITMAP                   m_dcBmp    = nullptr;
	void                     *m_dcBits   = nullptr;
};

class D11Texture9 final : public IDirect3DTexture9 {
public:
	D11Texture9(ProxyD3D11Device9 *dev, ID3D11Texture2D *tex, ID3D11ShaderResourceView *srv,
	            UINT w, UINT h, UINT levels, DWORD usage, D3DFORMAT fmt, D3DPOOL pool, bool needsCpuConv,
	            ID3D11ShaderResourceView *srvMip0 = nullptr, bool autoGenMips = false, bool canGenMips = false);
	~D11Texture9();

	HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void **ppv) override;
	ULONG   STDMETHODCALLTYPE AddRef() override;
	ULONG   STDMETHODCALLTYPE Release() override;
	void    AddRefPrivate();
	void    ReleasePrivate();

	HRESULT STDMETHODCALLTYPE GetDevice(IDirect3DDevice9 **pp) override;
	HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID, CONST void *, DWORD, DWORD) override { return S_OK; }
	HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID, void *, DWORD *) override { return D3DERR_NOTFOUND; }
	HRESULT STDMETHODCALLTYPE FreePrivateData(REFGUID) override { return S_OK; }
	DWORD   STDMETHODCALLTYPE SetPriority(DWORD p) override { DWORD o = m_prio; m_prio = p; return o; }
	DWORD   STDMETHODCALLTYPE GetPriority() override { return m_prio; }
	void    STDMETHODCALLTYPE PreLoad() override {}
	D3DRESOURCETYPE STDMETHODCALLTYPE GetType() override { return D3DRTYPE_TEXTURE; }
	DWORD   STDMETHODCALLTYPE SetLOD(DWORD l) override { DWORD o = m_lod; m_lod = l; return o; }
	DWORD   STDMETHODCALLTYPE GetLOD() override { return m_lod; }
	DWORD   STDMETHODCALLTYPE GetLevelCount() override { return m_levels; }
	HRESULT STDMETHODCALLTYPE SetAutoGenFilterType(D3DTEXTUREFILTERTYPE f) override { m_filter = f; return S_OK; }
	D3DTEXTUREFILTERTYPE STDMETHODCALLTYPE GetAutoGenFilterType() override { return m_filter; }
	void    STDMETHODCALLTYPE GenerateMipSubLevels() override;
	HRESULT STDMETHODCALLTYPE GetLevelDesc(UINT Level, D3DSURFACE_DESC *pDesc) override;
	HRESULT STDMETHODCALLTYPE GetSurfaceLevel(UINT Level, IDirect3DSurface9 **ppSurfaceLevel) override;
	HRESULT STDMETHODCALLTYPE LockRect(UINT Level, D3DLOCKED_RECT *pLockedRect, CONST RECT *pRect, DWORD Flags) override;
	HRESULT STDMETHODCALLTYPE UnlockRect(UINT Level) override;
	HRESULT STDMETHODCALLTYPE AddDirtyRect(CONST RECT *) override { return S_OK; }

	ID3D11Texture2D          *D3DTex() const { return m_tex; }
	ID3D11ShaderResourceView *Srv() const { return (m_srvMip0 && ValidMipCount() == 1u) ? m_srvMip0 : m_srv; }
	ID3D11ShaderResourceView *FullSrv() const { return m_srv; }
	D11Surface9              *Surface(UINT level) const { return (level < m_surfs.size()) ? m_surfs[level] : nullptr; }
	UINT                      Width() const { return m_w; }
	UINT                      Height() const { return m_h; }
	UINT                      Levels() const { return m_levels; }
	D3DFORMAT                 Format() const { return m_fmt; }
	DWORD                     Usage() const { return m_usage; }
	D3DPOOL                   Pool() const { return m_pool; }
	bool                      HasAutoGenMips() const { return m_autoGenMips; }
	bool                      CanGenerateMips() const { return m_canGenMips; }
	bool                      IsDepth() const { return m_isDepth; }
	uint32_t                  ContentRevision() const { return m_contentRev; }
	void                      BumpContentRev() { ++m_contentRev; }
	void                      MarkMipUploaded(UINT level)
	{
		if (level < 32u) m_uploadedMipMask |= (1u << level);
		UpdateValidMipCount();
		++m_contentRev;
	}
	void                      MarkAllMipsUploaded()
	{
		m_uploadedMipMask = (m_levels >= 32u) ? ~0u : ((1u << m_levels) - 1u);
		m_validMipCount   = (m_levels > 0u) ? m_levels : 1u;
		++m_contentRev;
	}
	uint32_t                  ValidMipCount() const { return m_validMipCount; }
	void                      UpdateValidMipCount()
	{
		if (m_levels <= 1u || m_autoGenMips || (m_usage & D3DUSAGE_RENDERTARGET) != 0) {
			m_validMipCount = (m_levels > 0u) ? m_levels : 1u;
			return;
		}
		uint32_t n = 0;
		while (n < m_levels && n < 32u && (m_uploadedMipMask & (1u << n)) != 0u) ++n;
		m_validMipCount = (n > 0u) ? n : 1u;
	}
	uint64_t                  UniqueId() const { return m_uniqueId; }
	ProxyD3D11Device9        *OwnerDevice() const { return m_dev; }
	void                      MarkPoolable(DXGI_FORMAT texFmt, DXGI_FORMAT srvFmt, UINT bindFlags, UINT miscFlags, bool recycled = false)
	{
		m_poolable   = true;
		m_dxgiTexFmt = texFmt;
		m_dxgiSrvFmt = srvFmt;
		m_bindFlags  = bindFlags;
		m_miscFlags  = miscFlags;
		if (recycled) for (auto *s : m_surfs) if (s) s->MarkNeedsFullInit();
	}
	bool                      IsPoolable() const { return m_poolable; }
	DXGI_FORMAT               DxgiTexFmt() const { return m_dxgiTexFmt; }
	DXGI_FORMAT               DxgiSrvFmt() const { return m_dxgiSrvFmt; }
	UINT                      BindFlags() const { return m_bindFlags; }
	UINT                      MiscFlags() const { return m_miscFlags; }
	bool                      HasSrvMip0() const { return m_srvMip0 != nullptr; }
	void                      SwapBacking(ID3D11Texture2D *newTex, ID3D11ShaderResourceView *newSrv, ID3D11ShaderResourceView *newSrvMip0,
	                                      ID3D11Texture2D *&oldTex, ID3D11ShaderResourceView *&oldSrv, ID3D11ShaderResourceView *&oldSrvMip0)
	{
		oldTex = m_tex; oldSrv = m_srv; oldSrvMip0 = m_srvMip0;
		m_tex = newTex; m_srv = newSrv; m_srvMip0 = newSrvMip0;
		for (auto *s : m_surfs) if (s) s->SwapTexAndSrv(newTex, newSrv);
	}
	static const void        *StaticVtbl() { return s_vtbl; }

	uint32_t m_lastRetainFrame   = 0;
	uint64_t m_mainCmdWriteFrame = 0;
	uint64_t m_mainCmdReadFrame  = 0;
	bool     m_noOffscreenIso    = false;
	bool     m_noArrayPool       = false;

private:
	static const void        *s_vtbl;
	ProxyD3D11Device9        *m_dev;
	DualRefCount              m_refs;
	ID3D11Texture2D          *m_tex     = nullptr;
	ID3D11ShaderResourceView *m_srv     = nullptr;
	ID3D11ShaderResourceView *m_srvMip0 = nullptr;
	UINT                      m_w, m_h, m_levels;
	DWORD                     m_usage;
	D3DFORMAT                 m_fmt;
	D3DPOOL                   m_pool;
	bool                      m_autoGenMips     = false;
	bool                      m_canGenMips      = false;
	bool                      m_isDepth         = false;
	bool                      m_poolable        = false;
	DXGI_FORMAT               m_dxgiTexFmt      = DXGI_FORMAT_UNKNOWN;
	DXGI_FORMAT               m_dxgiSrvFmt      = DXGI_FORMAT_UNKNOWN;
	UINT                      m_bindFlags       = 0;
	UINT                      m_miscFlags       = 0;
	uint32_t                  m_uploadedMipMask = 0;
	uint32_t                  m_validMipCount   = 1;
	DWORD                     m_prio       = 0;
	DWORD                     m_lod        = 0;
	uint32_t                  m_contentRev = 1;
	uint64_t                  m_uniqueId   = 0;
	D3DTEXTUREFILTERTYPE      m_filter     = D3DTEXF_LINEAR;
	std::vector<D11Surface9 *> m_surfs;
};

class D11CubeTexture9 final : public IDirect3DCubeTexture9 {
public:
	D11CubeTexture9(ProxyD3D11Device9 *dev, ID3D11Texture2D *tex, ID3D11ShaderResourceView *srv,
	                UINT edge, UINT levels, DWORD usage, D3DFORMAT fmt, D3DPOOL pool, bool needsCpuConv);
	~D11CubeTexture9();

	HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void **ppv) override;
	ULONG   STDMETHODCALLTYPE AddRef() override;
	ULONG   STDMETHODCALLTYPE Release() override;
	void    AddRefPrivate();
	void    ReleasePrivate();

	HRESULT STDMETHODCALLTYPE GetDevice(IDirect3DDevice9 **pp) override;
	HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID, CONST void *, DWORD, DWORD) override { return S_OK; }
	HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID, void *, DWORD *) override { return D3DERR_NOTFOUND; }
	HRESULT STDMETHODCALLTYPE FreePrivateData(REFGUID) override { return S_OK; }
	DWORD   STDMETHODCALLTYPE SetPriority(DWORD p) override { DWORD o = m_prio; m_prio = p; return o; }
	DWORD   STDMETHODCALLTYPE GetPriority() override { return m_prio; }
	void    STDMETHODCALLTYPE PreLoad() override {}
	D3DRESOURCETYPE STDMETHODCALLTYPE GetType() override { return D3DRTYPE_CUBETEXTURE; }
	DWORD   STDMETHODCALLTYPE SetLOD(DWORD l) override { DWORD o = m_lod; m_lod = l; return o; }
	DWORD   STDMETHODCALLTYPE GetLOD() override { return m_lod; }
	DWORD   STDMETHODCALLTYPE GetLevelCount() override { return m_levels; }
	HRESULT STDMETHODCALLTYPE SetAutoGenFilterType(D3DTEXTUREFILTERTYPE f) override { m_filter = f; return S_OK; }
	D3DTEXTUREFILTERTYPE STDMETHODCALLTYPE GetAutoGenFilterType() override { return m_filter; }
	void    STDMETHODCALLTYPE GenerateMipSubLevels() override {}
	HRESULT STDMETHODCALLTYPE GetLevelDesc(UINT Level, D3DSURFACE_DESC *pDesc) override;
	HRESULT STDMETHODCALLTYPE GetCubeMapSurface(D3DCUBEMAP_FACES Face, UINT Level, IDirect3DSurface9 **pp) override;
	HRESULT STDMETHODCALLTYPE LockRect(D3DCUBEMAP_FACES Face, UINT Level, D3DLOCKED_RECT *pLockedRect, CONST RECT *pRect, DWORD Flags) override;
	HRESULT STDMETHODCALLTYPE UnlockRect(D3DCUBEMAP_FACES Face, UINT Level) override;
	HRESULT STDMETHODCALLTYPE AddDirtyRect(D3DCUBEMAP_FACES, CONST RECT *) override { return S_OK; }

	ID3D11Texture2D          *D3DTex() const { return m_tex; }
	ID3D11ShaderResourceView *Srv() const { return m_srv; }
	void                      SwapTexAndSrv(ID3D11Texture2D *newTex, ID3D11ShaderResourceView *newSrv)
	{
		if (newTex) newTex->AddRef();
		if (newSrv) newSrv->AddRef();
		if (m_tex)  m_tex->Release();
		if (m_srv)  m_srv->Release();
		m_tex = newTex; m_srv = newSrv;
	}
	uint64_t                  UniqueId() const { return m_uniqueId; }
	uint32_t m_lastRetainFrame = 0;

private:
	ProxyD3D11Device9        *m_dev;
	DualRefCount              m_refs;
	ID3D11Texture2D          *m_tex = nullptr;
	ID3D11ShaderResourceView *m_srv = nullptr;
	UINT                      m_edge, m_levels;
	DWORD                     m_usage;
	D3DFORMAT                 m_fmt;
	D3DPOOL                   m_pool;
	DWORD                     m_prio     = 0;
	DWORD                     m_lod      = 0;
	uint64_t                  m_uniqueId = 0;
	D3DTEXTUREFILTERTYPE      m_filter   = D3DTEXF_LINEAR;
	std::vector<D11Surface9 *> m_surfs;
};

class D11VertexBuffer9 final : public IDirect3DVertexBuffer9 {
public:
	D11VertexBuffer9(ProxyD3D11Device9 *dev, ID3D11Buffer *buf, UINT len, DWORD usage, DWORD fvf, D3DPOOL pool);
	~D11VertexBuffer9();

	HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void **ppv) override;
	ULONG   STDMETHODCALLTYPE AddRef() override;
	ULONG   STDMETHODCALLTYPE Release() override;
	void    AddRefPrivate();
	void    ReleasePrivate();

	HRESULT STDMETHODCALLTYPE GetDevice(IDirect3DDevice9 **pp) override;
	HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID, CONST void *, DWORD, DWORD) override { return S_OK; }
	HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID, void *, DWORD *) override { return D3DERR_NOTFOUND; }
	HRESULT STDMETHODCALLTYPE FreePrivateData(REFGUID) override { return S_OK; }
	DWORD   STDMETHODCALLTYPE SetPriority(DWORD p) override { DWORD o = m_prio; m_prio = p; return o; }
	DWORD   STDMETHODCALLTYPE GetPriority() override { return m_prio; }
	void    STDMETHODCALLTYPE PreLoad() override {}
	D3DRESOURCETYPE STDMETHODCALLTYPE GetType() override { return D3DRTYPE_VERTEXBUFFER; }
	HRESULT STDMETHODCALLTYPE Lock(UINT Offset, UINT SizeToLock, void **ppbData, DWORD Flags) override;
	HRESULT STDMETHODCALLTYPE Unlock() override;
	HRESULT STDMETHODCALLTYPE GetDesc(D3DVERTEXBUFFER_DESC *pDesc) override;

	ID3D11Buffer               *Buf() const { return m_buf; }
	const D3DVERTEXBUFFER_DESC &Desc() const { return m_desc; }
	const uint8_t              *CpuData() const { return m_cpuBuf.empty() ? nullptr : m_cpuBuf.data(); }
	bool                        IsDynamic() const { return (m_desc.Usage & D3DUSAGE_DYNAMIC) != 0; }
	void                        FlushForDraw(class FrameCmdBuffer &cmd, uint64_t fid, uint32_t needStart, uint32_t needEnd);
	uint32_t m_lastRetainFrame   = 0;
	uint64_t m_mainCmdWriteFrame = 0;

private:
	ProxyD3D11Device9   *m_dev;
	DualRefCount         m_refs;
	ID3D11Buffer        *m_buf = nullptr;
	D3DVERTEXBUFFER_DESC m_desc{};
	DWORD                m_prio = 0;
	std::vector<uint8_t> m_cpuBuf;
	UINT                 m_lockOff          = 0;
	UINT                 m_lockSize         = 0;
	DWORD                m_lockFlags        = 0;
	bool                 m_pendingDiscard   = false;
	bool                 m_hasOverwrite     = false;
	bool                 m_cpuDirty         = false;
	bool                 m_everUploaded     = false;
	bool                 m_keepCpuShadow    = false;
	UINT                 m_writtenLo        = 0xFFFFFFFFu;
	UINT                 m_writtenHi        = 0;
	UINT                 m_overStart        = 0;
	UINT                 m_overEnd          = 0;
	UINT                 m_gpuStart         = 0;
	UINT                 m_gpuEnd           = 0;
	uint64_t             m_lastDiscardFrame = 0;
};

class D11IndexBuffer9 final : public IDirect3DIndexBuffer9 {
public:
	D11IndexBuffer9(ProxyD3D11Device9 *dev, ID3D11Buffer *buf, UINT len, DWORD usage, D3DFORMAT fmt, D3DPOOL pool);
	~D11IndexBuffer9();

	HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void **ppv) override;
	ULONG   STDMETHODCALLTYPE AddRef() override;
	ULONG   STDMETHODCALLTYPE Release() override;
	void    AddRefPrivate();
	void    ReleasePrivate();

	HRESULT STDMETHODCALLTYPE GetDevice(IDirect3DDevice9 **pp) override;
	HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID, CONST void *, DWORD, DWORD) override { return S_OK; }
	HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID, void *, DWORD *) override { return D3DERR_NOTFOUND; }
	HRESULT STDMETHODCALLTYPE FreePrivateData(REFGUID) override { return S_OK; }
	DWORD   STDMETHODCALLTYPE SetPriority(DWORD p) override { DWORD o = m_prio; m_prio = p; return o; }
	DWORD   STDMETHODCALLTYPE GetPriority() override { return m_prio; }
	void    STDMETHODCALLTYPE PreLoad() override {}
	D3DRESOURCETYPE STDMETHODCALLTYPE GetType() override { return D3DRTYPE_INDEXBUFFER; }
	HRESULT STDMETHODCALLTYPE Lock(UINT Offset, UINT SizeToLock, void **ppbData, DWORD Flags) override;
	HRESULT STDMETHODCALLTYPE Unlock() override;
	HRESULT STDMETHODCALLTYPE GetDesc(D3DINDEXBUFFER_DESC *pDesc) override;

	ID3D11Buffer              *Buf() const { return m_buf; }
	const D3DINDEXBUFFER_DESC &Desc() const { return m_desc; }
	const uint8_t             *CpuData() const { return m_cpuBuf.empty() ? nullptr : m_cpuBuf.data(); }
	DXGI_FORMAT                DxgiFormat() const { return m_desc.Format == D3DFMT_INDEX32 ? DXGI_FORMAT_R32_UINT : DXGI_FORMAT_R16_UINT; }
	bool                       IsDynamic() const { return (m_desc.Usage & D3DUSAGE_DYNAMIC) != 0; }
	void                       FlushForDraw(class FrameCmdBuffer &cmd, uint64_t fid, uint32_t needStart, uint32_t needEnd);
	uint32_t m_lastRetainFrame   = 0;
	uint64_t m_mainCmdWriteFrame = 0;

private:
	ProxyD3D11Device9  *m_dev;
	DualRefCount        m_refs;
	ID3D11Buffer       *m_buf = nullptr;
	D3DINDEXBUFFER_DESC m_desc{};
	DWORD               m_prio = 0;
	std::vector<uint8_t> m_cpuBuf;
	UINT                m_lockOff          = 0;
	UINT                m_lockSize         = 0;
	DWORD               m_lockFlags        = 0;
	bool                m_pendingDiscard   = false;
	bool                m_hasOverwrite     = false;
	bool                m_cpuDirty         = false;
	bool                m_everUploaded     = false;
	bool                m_keepCpuShadow    = false;
	UINT                m_writtenLo        = 0xFFFFFFFFu;
	UINT                m_writtenHi        = 0;
	UINT                m_overStart        = 0;
	UINT                m_overEnd          = 0;
	UINT                m_gpuStart         = 0;
	UINT                m_gpuEnd           = 0;
	uint64_t            m_lastDiscardFrame = 0;
};

class D11VertexDecl9 final : public IDirect3DVertexDeclaration9 {
public:
	D11VertexDecl9(ProxyD3D11Device9 *dev, const D3DVERTEXELEMENT9 *elems, DWORD fvf = 0, bool addRefDev = true);
	~D11VertexDecl9();
	void DetachDevice() { m_dev = nullptr; m_ownsDevRef = false; }

	HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void **ppv) override;
	ULONG   STDMETHODCALLTYPE AddRef() override;
	ULONG   STDMETHODCALLTYPE Release() override;
	void    AddRefPrivate();
	void    ReleasePrivate();

	HRESULT STDMETHODCALLTYPE GetDevice(IDirect3DDevice9 **pp) override;
	HRESULT STDMETHODCALLTYPE GetDeclaration(D3DVERTEXELEMENT9 *pElement, UINT *pNumElements) override;

	const std::vector<D3DVERTEXELEMENT9> &Elements() const { return m_elems; }
	uint64_t                              Hash() const { return m_hash; }
	uint32_t                              AttrMask() const { return m_attrMask; }
	bool                                  HasPositionT() const { return m_hasPosT; }
	bool                                  UsesOnlyStream0() const { return m_usesOnlyStream0; }
	DWORD                                 Fvf() const { return m_fvf; }
	uint32_t m_lastRetainFrame = 0;

private:
	ProxyD3D11Device9            *m_dev;
	DualRefCount                  m_refs;
	std::vector<D3DVERTEXELEMENT9> m_elems;
	uint64_t                      m_hash     = 0;
	uint32_t                      m_attrMask = 0;
	bool                          m_hasPosT         = false;
	bool                          m_usesOnlyStream0 = true;
	DWORD                         m_fvf        = 0;
	bool                          m_ownsDevRef = true;
};

class D11VertexShader9 final : public IDirect3DVertexShader9 {
public:
	D11VertexShader9(ProxyD3D11Device9 *dev, const DWORD *func, size_t dwords, TranspiledShader &&compiled);
	~D11VertexShader9();

	HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void **ppv) override;
	ULONG   STDMETHODCALLTYPE AddRef() override;
	ULONG   STDMETHODCALLTYPE Release() override;
	void    AddRefPrivate();
	void    ReleasePrivate();

	HRESULT STDMETHODCALLTYPE GetDevice(IDirect3DDevice9 **pp) override;
	HRESULT STDMETHODCALLTYPE GetFunction(void *pData, UINT *pSizeOfData) override;

	const TranspiledShader &Compiled() const { return m_compiled; }
	uint32_t m_lastRetainFrame = 0;

private:
	ProxyD3D11Device9 *m_dev;
	DualRefCount       m_refs;
	std::vector<DWORD> m_bytecode;
	TranspiledShader   m_compiled;
};

class D11PixelShader9 final : public IDirect3DPixelShader9 {
public:
	D11PixelShader9(ProxyD3D11Device9 *dev, const DWORD *func, size_t dwords, TranspiledShader &&compiled);
	~D11PixelShader9();

	HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void **ppv) override;
	ULONG   STDMETHODCALLTYPE AddRef() override;
	ULONG   STDMETHODCALLTYPE Release() override;
	void    AddRefPrivate();
	void    ReleasePrivate();

	HRESULT STDMETHODCALLTYPE GetDevice(IDirect3DDevice9 **pp) override;
	HRESULT STDMETHODCALLTYPE GetFunction(void *pData, UINT *pSizeOfData) override;

	const TranspiledShader &Compiled() const { return m_compiled; }
	uint32_t m_lastRetainFrame = 0;

private:
	ProxyD3D11Device9 *m_dev;
	DualRefCount       m_refs;
	std::vector<DWORD> m_bytecode;
	TranspiledShader   m_compiled;
};

class D11Query9 final : public IDirect3DQuery9 {
public:
	D11Query9(ProxyD3D11Device9 *dev, D3DQUERYTYPE type);
	~D11Query9();

	HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void **ppv) override;
	ULONG   STDMETHODCALLTYPE AddRef() override { return static_cast<ULONG>(InterlockedIncrement(&m_ref)); }
	ULONG   STDMETHODCALLTYPE Release() override;
	HRESULT STDMETHODCALLTYPE GetDevice(IDirect3DDevice9 **pp) override;
	D3DQUERYTYPE STDMETHODCALLTYPE GetType() override { return m_type; }
	DWORD   STDMETHODCALLTYPE GetDataSize() override { return 4; }
	HRESULT STDMETHODCALLTYPE Issue(DWORD) override { return S_OK; }
	HRESULT STDMETHODCALLTYPE GetData(void *pData, DWORD dwSize, DWORD) override;

private:
	ProxyD3D11Device9 *m_dev;
	volatile LONG      m_ref = 1;
	D3DQUERYTYPE       m_type;
};

class D11SwapChain9 final : public IDirect3DSwapChain9 {
public:
	explicit D11SwapChain9(ProxyD3D11Device9 *dev) : m_dev(dev) {}

	HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void **ppv) override;
	ULONG   STDMETHODCALLTYPE AddRef() override { return static_cast<ULONG>(InterlockedIncrement(&m_ref)); }
	ULONG   STDMETHODCALLTYPE Release() override;

	HRESULT STDMETHODCALLTYPE Present(CONST RECT *pSrc, CONST RECT *pDst, HWND hWnd, CONST RGNDATA *pDirty, DWORD) override;
	HRESULT STDMETHODCALLTYPE GetFrontBufferData(IDirect3DSurface9 *pDestSurface) override;
	HRESULT STDMETHODCALLTYPE GetBackBuffer(UINT iBackBuffer, D3DBACKBUFFER_TYPE Type, IDirect3DSurface9 **ppBackBuffer) override;
	HRESULT STDMETHODCALLTYPE GetRasterStatus(D3DRASTER_STATUS *pRasterStatus) override;
	HRESULT STDMETHODCALLTYPE GetDisplayMode(D3DDISPLAYMODE *pMode) override;
	HRESULT STDMETHODCALLTYPE GetDevice(IDirect3DDevice9 **ppDevice) override;
	HRESULT STDMETHODCALLTYPE GetPresentParameters(D3DPRESENT_PARAMETERS *pPresentationParameters) override;

	void Detach() { m_dev = nullptr; }

private:
	ProxyD3D11Device9 *m_dev;
	volatile LONG      m_ref = 1;
};

// SEH-guarded D3D11 dynamic buffer Map+memcpy helper: recovers cleanly from 32-bit NVIDIA nvwgf2um.dll
// DriverCommandLists rename truncated-4KB-page faults (logs NV_MAP_FAULT and trips NvMapFaultTripped()).
bool SafeMapWriteBuf(ID3D11DeviceContext *ctx, ID3D11Buffer *buf, D3D11_MAP mt,
                     uint32_t dstOff, const void *src, size_t size, const char *site);
bool NvMapFaultTripped();

} // namespace mc::gfx
