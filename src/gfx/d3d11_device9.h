// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include "../core/debug_cpu_profiler.h"
#include "d3d11_cmd_stream.h"
#include "d3d11_presenter.h"
#include "d3d11_resources.h"
#include "world2d_reproj.h"

#include <atomic>
#include <d3d9.h>
#include <d3d11.h>
#include <stdint.h>
#include <unordered_map>
#include <vector>

namespace mc::gfx {

constexpr UINT kMsgDeferUserWindow = WM_APP + 0x4D4u;

class D11StateBlock9;

class ProxyD3D11Device9 final : public IDirect3DDevice9 {
public:
	ProxyD3D11Device9(IDirect3D9 *parentD3D, HWND hwnd, const D3DPRESENT_PARAMETERS &pp,
	                  UINT adapter, D3DDEVTYPE devType, DWORD behaviorFlags);
	~ProxyD3D11Device9();

	bool Initialize();

	// IUnknown
	HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void **ppv) override;
	ULONG   STDMETHODCALLTYPE AddRef() override { return static_cast<ULONG>(InterlockedIncrement(&m_ref)); }
	ULONG   STDMETHODCALLTYPE Release() override;

	// IDirect3DDevice9
	HRESULT STDMETHODCALLTYPE TestCooperativeLevel() override;
	UINT    STDMETHODCALLTYPE GetAvailableTextureMem() override { return 1024u * 1024u * 1024u; }
	HRESULT STDMETHODCALLTYPE EvictManagedResources() override { return D3D_OK; }
	HRESULT STDMETHODCALLTYPE GetDirect3D(IDirect3D9 **pp) override;
	HRESULT STDMETHODCALLTYPE GetDeviceCaps(D3DCAPS9 *pCaps) override;
	HRESULT STDMETHODCALLTYPE GetDisplayMode(UINT, D3DDISPLAYMODE *pMode) override;
	HRESULT STDMETHODCALLTYPE GetCreationParameters(D3DDEVICE_CREATION_PARAMETERS *pParams) override;
	HRESULT STDMETHODCALLTYPE SetCursorProperties(UINT XHotSpot, UINT YHotSpot, IDirect3DSurface9 *pCursorBitmap) override;
	void    STDMETHODCALLTYPE SetCursorPosition(int X, int Y, DWORD Flags) override;
	BOOL    STDMETHODCALLTYPE ShowCursor(BOOL bShow) override;
	HRESULT STDMETHODCALLTYPE CreateAdditionalSwapChain(D3DPRESENT_PARAMETERS *, IDirect3DSwapChain9 **) override { return D3DERR_NOTAVAILABLE; }
	HRESULT STDMETHODCALLTYPE GetSwapChain(UINT iSwapChain, IDirect3DSwapChain9 **pp) override;
	UINT    STDMETHODCALLTYPE GetNumberOfSwapChains() override { return 1; }
	HRESULT STDMETHODCALLTYPE Reset(D3DPRESENT_PARAMETERS *pPP) override;
	HRESULT STDMETHODCALLTYPE Present(CONST RECT *, CONST RECT *, HWND, CONST RGNDATA *) override;
	HRESULT STDMETHODCALLTYPE GetBackBuffer(UINT, UINT, D3DBACKBUFFER_TYPE, IDirect3DSurface9 **pp) override;
	HRESULT STDMETHODCALLTYPE GetRasterStatus(UINT, D3DRASTER_STATUS *p) override;
	HRESULT STDMETHODCALLTYPE SetDialogBoxMode(BOOL) override { return D3D_OK; }
	void    STDMETHODCALLTYPE SetGammaRamp(UINT, DWORD, CONST D3DGAMMARAMP *p) override;
	void    STDMETHODCALLTYPE GetGammaRamp(UINT, D3DGAMMARAMP *p) override { if (p) *p = m_gamma; }
	HRESULT STDMETHODCALLTYPE CreateTexture(UINT w, UINT h, UINT levels, DWORD usage, D3DFORMAT fmt, D3DPOOL pool, IDirect3DTexture9 **pp, HANDLE *pShared) override;
	HRESULT STDMETHODCALLTYPE CreateVolumeTexture(UINT, UINT, UINT, UINT, DWORD, D3DFORMAT, D3DPOOL, IDirect3DVolumeTexture9 **, HANDLE *) override { return D3DERR_NOTAVAILABLE; }
	HRESULT STDMETHODCALLTYPE CreateCubeTexture(UINT edge, UINT levels, DWORD usage, D3DFORMAT fmt, D3DPOOL pool, IDirect3DCubeTexture9 **pp, HANDLE *pShared) override;
	HRESULT STDMETHODCALLTYPE CreateVertexBuffer(UINT len, DWORD usage, DWORD fvf, D3DPOOL pool, IDirect3DVertexBuffer9 **pp, HANDLE *) override;
	HRESULT STDMETHODCALLTYPE CreateIndexBuffer(UINT len, DWORD usage, D3DFORMAT fmt, D3DPOOL pool, IDirect3DIndexBuffer9 **pp, HANDLE *) override;
	HRESULT STDMETHODCALLTYPE CreateRenderTarget(UINT w, UINT h, D3DFORMAT fmt, D3DMULTISAMPLE_TYPE, DWORD, BOOL, IDirect3DSurface9 **pp, HANDLE *) override;
	HRESULT STDMETHODCALLTYPE CreateDepthStencilSurface(UINT w, UINT h, D3DFORMAT fmt, D3DMULTISAMPLE_TYPE, DWORD, BOOL, IDirect3DSurface9 **pp, HANDLE *) override;
	HRESULT STDMETHODCALLTYPE UpdateSurface(IDirect3DSurface9 *src, CONST RECT *srcR, IDirect3DSurface9 *dst, CONST POINT *dstP) override;
	HRESULT STDMETHODCALLTYPE UpdateTexture(IDirect3DBaseTexture9 *src, IDirect3DBaseTexture9 *dst) override;
	HRESULT STDMETHODCALLTYPE GetRenderTargetData(IDirect3DSurface9 *rt, IDirect3DSurface9 *dst) override;
	HRESULT STDMETHODCALLTYPE GetFrontBufferData(UINT, IDirect3DSurface9 *dst) override;
	HRESULT STDMETHODCALLTYPE StretchRect(IDirect3DSurface9 *src, CONST RECT *srcR, IDirect3DSurface9 *dst, CONST RECT *dstR, D3DTEXTUREFILTERTYPE) override;
	HRESULT STDMETHODCALLTYPE ColorFill(IDirect3DSurface9 *surf, CONST RECT *rc, D3DCOLOR col) override;
	HRESULT STDMETHODCALLTYPE CreateOffscreenPlainSurface(UINT w, UINT h, D3DFORMAT fmt, D3DPOOL pool, IDirect3DSurface9 **pp, HANDLE *) override;
	HRESULT STDMETHODCALLTYPE SetRenderTarget(DWORD idx, IDirect3DSurface9 *rt) override;
	HRESULT STDMETHODCALLTYPE GetRenderTarget(DWORD idx, IDirect3DSurface9 **pp) override;
	HRESULT STDMETHODCALLTYPE SetDepthStencilSurface(IDirect3DSurface9 *ds) override;
	HRESULT STDMETHODCALLTYPE GetDepthStencilSurface(IDirect3DSurface9 **pp) override;
	HRESULT STDMETHODCALLTYPE BeginScene() override {
		if (m_dbgBeginSceneQpc == 0) { LARGE_INTEGER li{}; QueryPerformanceCounter(&li); m_dbgBeginSceneQpc = li.QuadPart; }
		SetSimCpuPhase(kSimPhaseScene);
		return D3D_OK;
	}
	HRESULT STDMETHODCALLTYPE EndScene() override;
	HRESULT STDMETHODCALLTYPE Clear(DWORD count, CONST D3DRECT *rects, DWORD flags, D3DCOLOR color, float z, DWORD stencil) override;
	HRESULT STDMETHODCALLTYPE SetTransform(D3DTRANSFORMSTATETYPE state, CONST D3DMATRIX *mat) override;
	HRESULT STDMETHODCALLTYPE GetTransform(D3DTRANSFORMSTATETYPE state, D3DMATRIX *mat) override;
	HRESULT STDMETHODCALLTYPE MultiplyTransform(D3DTRANSFORMSTATETYPE state, CONST D3DMATRIX *mat) override;
	HRESULT STDMETHODCALLTYPE SetViewport(CONST D3DVIEWPORT9 *vp) override;
	HRESULT STDMETHODCALLTYPE GetViewport(D3DVIEWPORT9 *vp) override;
	HRESULT STDMETHODCALLTYPE SetMaterial(CONST D3DMATERIAL9 *mat) override;
	HRESULT STDMETHODCALLTYPE GetMaterial(D3DMATERIAL9 *mat) override;
	HRESULT STDMETHODCALLTYPE SetLight(DWORD idx, CONST D3DLIGHT9 *light) override;
	HRESULT STDMETHODCALLTYPE GetLight(DWORD idx, D3DLIGHT9 *light) override;
	HRESULT STDMETHODCALLTYPE LightEnable(DWORD idx, BOOL enable) override;
	HRESULT STDMETHODCALLTYPE GetLightEnable(DWORD idx, BOOL *enable) override;
	HRESULT STDMETHODCALLTYPE SetClipPlane(DWORD, CONST float *) override { return D3D_OK; }
	HRESULT STDMETHODCALLTYPE GetClipPlane(DWORD, float *p) override { if (p) memset(p, 0, 16); return D3D_OK; }
	HRESULT STDMETHODCALLTYPE SetRenderState(D3DRENDERSTATETYPE state, DWORD val) override;
	HRESULT STDMETHODCALLTYPE GetRenderState(D3DRENDERSTATETYPE state, DWORD *val) override;
	HRESULT STDMETHODCALLTYPE CreateStateBlock(D3DSTATEBLOCKTYPE type, IDirect3DStateBlock9 **pp) override;
	HRESULT STDMETHODCALLTYPE BeginStateBlock() override;
	HRESULT STDMETHODCALLTYPE EndStateBlock(IDirect3DStateBlock9 **pp) override;
	HRESULT STDMETHODCALLTYPE SetClipStatus(CONST D3DCLIPSTATUS9 *) override { return D3D_OK; }
	HRESULT STDMETHODCALLTYPE GetClipStatus(D3DCLIPSTATUS9 *) override { return D3D_OK; }
	HRESULT STDMETHODCALLTYPE GetTexture(DWORD stage, IDirect3DBaseTexture9 **pp) override;
	HRESULT STDMETHODCALLTYPE SetTexture(DWORD stage, IDirect3DBaseTexture9 *tex) override;
	HRESULT STDMETHODCALLTYPE GetTextureStageState(DWORD stage, D3DTEXTURESTAGESTATETYPE type, DWORD *val) override;
	HRESULT STDMETHODCALLTYPE SetTextureStageState(DWORD stage, D3DTEXTURESTAGESTATETYPE type, DWORD val) override;
	HRESULT STDMETHODCALLTYPE GetSamplerState(DWORD stage, D3DSAMPLERSTATETYPE type, DWORD *val) override;
	HRESULT STDMETHODCALLTYPE SetSamplerState(DWORD stage, D3DSAMPLERSTATETYPE type, DWORD val) override;
	HRESULT STDMETHODCALLTYPE ValidateDevice(DWORD *n) override { if (n) *n = 1; return D3D_OK; }
	HRESULT STDMETHODCALLTYPE SetPaletteEntries(UINT, CONST PALETTEENTRY *) override { return D3D_OK; }
	HRESULT STDMETHODCALLTYPE GetPaletteEntries(UINT, PALETTEENTRY *) override { return D3D_OK; }
	HRESULT STDMETHODCALLTYPE SetCurrentTexturePalette(UINT) override { return D3D_OK; }
	HRESULT STDMETHODCALLTYPE GetCurrentTexturePalette(UINT *n) override { if (n) *n = 0; return D3D_OK; }
	HRESULT STDMETHODCALLTYPE SetScissorRect(CONST RECT *rc) override;
	HRESULT STDMETHODCALLTYPE GetScissorRect(RECT *rc) override;
	HRESULT STDMETHODCALLTYPE SetSoftwareVertexProcessing(BOOL) override { return D3D_OK; }
	BOOL    STDMETHODCALLTYPE GetSoftwareVertexProcessing() override { return FALSE; }
	HRESULT STDMETHODCALLTYPE SetNPatchMode(float) override { return D3D_OK; }
	float   STDMETHODCALLTYPE GetNPatchMode() override { return 0.0f; }
	HRESULT STDMETHODCALLTYPE DrawPrimitive(D3DPRIMITIVETYPE pt, UINT startV, UINT primCnt) override;
	HRESULT STDMETHODCALLTYPE DrawIndexedPrimitive(D3DPRIMITIVETYPE pt, INT baseV, UINT minV, UINT numV, UINT startI, UINT primCnt) override;
	HRESULT STDMETHODCALLTYPE DrawPrimitiveUP(D3DPRIMITIVETYPE pt, UINT primCnt, CONST void *vData, UINT stride) override;
	HRESULT STDMETHODCALLTYPE DrawIndexedPrimitiveUP(D3DPRIMITIVETYPE pt, UINT minV, UINT numV, UINT primCnt, CONST void *iData, D3DFORMAT iFmt, CONST void *vData, UINT stride) override;
	HRESULT STDMETHODCALLTYPE ProcessVertices(UINT, UINT, UINT, IDirect3DVertexBuffer9 *, IDirect3DVertexDeclaration9 *, DWORD) override { return D3D_OK; }
	HRESULT STDMETHODCALLTYPE CreateVertexDeclaration(CONST D3DVERTEXELEMENT9 *elems, IDirect3DVertexDeclaration9 **pp) override;
	HRESULT STDMETHODCALLTYPE SetVertexDeclaration(IDirect3DVertexDeclaration9 *decl) override;
	HRESULT STDMETHODCALLTYPE GetVertexDeclaration(IDirect3DVertexDeclaration9 **pp) override;
	HRESULT STDMETHODCALLTYPE SetFVF(DWORD fvf) override;
	HRESULT STDMETHODCALLTYPE GetFVF(DWORD *fvf) override;
	HRESULT STDMETHODCALLTYPE CreateVertexShader(CONST DWORD *func, IDirect3DVertexShader9 **pp) override;
	HRESULT STDMETHODCALLTYPE SetVertexShader(IDirect3DVertexShader9 *vs) override;
	HRESULT STDMETHODCALLTYPE GetVertexShader(IDirect3DVertexShader9 **pp) override;
	HRESULT STDMETHODCALLTYPE SetVertexShaderConstantF(UINT startReg, CONST float *data, UINT vec4Cnt) override;
	HRESULT STDMETHODCALLTYPE GetVertexShaderConstantF(UINT startReg, float *data, UINT vec4Cnt) override;
	HRESULT STDMETHODCALLTYPE SetVertexShaderConstantI(UINT, CONST int *, UINT) override { return D3D_OK; }
	HRESULT STDMETHODCALLTYPE GetVertexShaderConstantI(UINT, int *, UINT) override { return D3D_OK; }
	HRESULT STDMETHODCALLTYPE SetVertexShaderConstantB(UINT start, CONST BOOL *data, UINT count) override;
	HRESULT STDMETHODCALLTYPE GetVertexShaderConstantB(UINT start, BOOL *data, UINT count) override;
	HRESULT STDMETHODCALLTYPE SetStreamSource(UINT stream, IDirect3DVertexBuffer9 *vb, UINT off, UINT stride) override;
	HRESULT STDMETHODCALLTYPE GetStreamSource(UINT stream, IDirect3DVertexBuffer9 **pp, UINT *off, UINT *stride) override;
	HRESULT STDMETHODCALLTYPE SetStreamSourceFreq(UINT, UINT) override { return D3D_OK; }
	HRESULT STDMETHODCALLTYPE GetStreamSourceFreq(UINT, UINT *s) override { if (s) *s = 1; return D3D_OK; }
	HRESULT STDMETHODCALLTYPE SetIndices(IDirect3DIndexBuffer9 *ib) override;
	HRESULT STDMETHODCALLTYPE GetIndices(IDirect3DIndexBuffer9 **pp) override;
	HRESULT STDMETHODCALLTYPE CreatePixelShader(CONST DWORD *func, IDirect3DPixelShader9 **pp) override;
	HRESULT STDMETHODCALLTYPE SetPixelShader(IDirect3DPixelShader9 *ps) override;
	HRESULT STDMETHODCALLTYPE GetPixelShader(IDirect3DPixelShader9 **pp) override;
	HRESULT STDMETHODCALLTYPE SetPixelShaderConstantF(UINT startReg, CONST float *data, UINT vec4Cnt) override;
	HRESULT STDMETHODCALLTYPE GetPixelShaderConstantF(UINT startReg, float *data, UINT vec4Cnt) override;
	HRESULT STDMETHODCALLTYPE SetPixelShaderConstantI(UINT, CONST int *, UINT) override { return D3D_OK; }
	HRESULT STDMETHODCALLTYPE GetPixelShaderConstantI(UINT, int *, UINT) override { return D3D_OK; }
	HRESULT STDMETHODCALLTYPE SetPixelShaderConstantB(UINT start, CONST BOOL *data, UINT count) override;
	HRESULT STDMETHODCALLTYPE GetPixelShaderConstantB(UINT start, BOOL *data, UINT count) override;
	HRESULT STDMETHODCALLTYPE DrawRectPatch(UINT, CONST float *, CONST D3DRECTPATCH_INFO *) override { return D3D_OK; }
	HRESULT STDMETHODCALLTYPE DrawTriPatch(UINT, CONST float *, CONST D3DTRIPATCH_INFO *) override { return D3D_OK; }
	HRESULT STDMETHODCALLTYPE DeletePatch(UINT) override { return D3D_OK; }
	HRESULT STDMETHODCALLTYPE CreateQuery(D3DQUERYTYPE type, IDirect3DQuery9 **pp) override;

	// Internal resource hooks (called by D11* wrappers)
	uint64_t CurrentFrameId() const { return m_frameId.load(std::memory_order_relaxed); }
	uint32_t CurrentFrameSeq() const { return m_curCmd ? m_curCmd->FrameSeq() : 0u; }
	void DeferRelease(IUnknown *obj);
	void DeferTrimCpuBuf(D11Surface9 *surf, uint32_t bytes);
	void FlushPendingCpuTrims(uint64_t minAgeFrames);
	ID3D11RenderTargetView *CreateLevelRtv(ID3D11Texture2D *tex, D3DFORMAT fmt, UINT mip);
	ID3D11DepthStencilView *CreateLevelDsv(ID3D11Texture2D *tex, D3DFORMAT fmt, UINT mip, bool readOnly = false);
	UINT ResolveMsaaSampleCount(D3DMULTISAMPLE_TYPE msType, DWORD msQual, DXGI_FORMAT fmt1, DXGI_FORMAT fmt2 = DXGI_FORMAT_UNKNOWN) const;
	void RecordUploadBuffer(D11VertexBuffer9 *owner, ID3D11Buffer *buf, uint32_t off,
	                        const void *data, uint32_t size, bool isDyn, bool discard);
	void RecordUploadBuffer(D11IndexBuffer9 *owner, ID3D11Buffer *buf, uint32_t off,
	                        const void *data, uint32_t size, bool isDyn, bool discard);
	void RecordUploadTex2D(D11Surface9 *owner, ID3D11Texture2D *tex, uint32_t subres,
	                       uint32_t x, uint32_t y, uint32_t w, uint32_t h,
	                       const void *data, uint32_t rowPitch, bool isBC);
	void RecordUploadTex2DConverted(D11Surface9 *owner, ID3D11Texture2D *tex, uint32_t subres,
	                                D3DFORMAT srcFmt, uint32_t x, uint32_t y, uint32_t w, uint32_t h,
	                                const uint8_t *src, int srcPitch);
	void RecordUploadTex2DRows(D11Surface9 *owner, ID3D11Texture2D *tex, uint32_t subres,
	                           uint32_t x, uint32_t y, uint32_t w, uint32_t h,
	                           const uint8_t *src, int srcPitch, uint32_t rowBytes);
	void RecordGenerateMips(D11Texture9 *owner, ID3D11ShaderResourceView *srv);
	bool ReadbackSurfaceToCpu(D11Surface9 *surf, const char *reason = "unknown", bool frontBuffer = false);
	bool ReadbackBufferToCpu(ID3D11Buffer *buf, uint32_t size, const uint64_t *pMainCmdWriteFrame, std::vector<uint8_t> &outCpu);

	void OnWindowResized(UINT w, UINT h);
	void OnWindowDeactivated();
	void OnWindowRestored();
	void PlaceUserWindow();
	void OnFullscreenDeactivated();
	void EnsureTaskbarTab(HWND hwnd, const char *reason, bool logDiag);
	void ResetGammaRampToIdentity();
	void FlushRwDirtyStatesIfPending();
	LPARAM ScaleClientMouseLParam(HWND hwnd, LPARAM lParam) const;
	void FlushArenaIfNearFull(uint32_t incomingBytes);
	const D3DPRESENT_PARAMETERS &PresentParams() const { return m_pp; }
	uint32_t BackBufferWidth() const { return m_mainColor ? m_mainColor->Desc().Width : m_pp.BackBufferWidth; }
	uint32_t BackBufferHeight() const { return m_mainColor ? m_mainColor->Desc().Height : m_pp.BackBufferHeight; }
	HWND GameHwnd() const { return m_hwnd; }
	bool IsFullscreenEmulated() const { return m_fullscreenEmulated; }
	bool IsExclusiveFullscreenActive() const { return m_presenter.IsExclusiveFullscreen(); }
	bool IsInMainSwapOp() const { return m_presenter.IsInMainSwapOp(); }
	bool IsD3DCursorVisible() const { return m_d3dCursorVis.load(std::memory_order_acquire); }

	// Bottom-of-chain d3d9.dll detour dispatch (SAMPFUNCS / MoonLoader / mimgui overlays).
	HRESULT ResetInternal(D3DPRESENT_PARAMETERS *pPP);
	HRESULT PresentInternal();
	HRESULT EndSceneInternal();
	void    SetDetourEntries(void *presentFn, void *resetFn, void *endSceneFn);

	// Retained Static World bridge (Layer 2 registers callbacks; Layer 1 stays acyclic).
	struct RetainedRenderStates {
		bool     lighting;
		bool     alphaTest;
		bool     alphaFuncActive;
		bool     alphaFuncUnsupported;
		bool     alphaBlend;
		bool     zEnable;
		bool     zWrite;
		bool     fogEnable;
		bool     stencilEnable;
		uint32_t alphaRef;
		float    alphaRefF;
		uint32_t cullMode;
		uint32_t srcBlend;
		uint32_t dstBlend;
		uint32_t blendOp;
		uint32_t zFunc;
		uint32_t colorWriteMask;
		uint32_t stage0ColorOp;
		uint32_t stage0ColorArg1;
		uint32_t stage0ColorArg2;
		uint32_t stage0AlphaOp;
		uint32_t stage0Ttf;
		uint32_t stage0Tci;
		uint32_t stage1ColorOp;
		float    depthBias;
		bool     stage0ClampUV;
	};
	using RetainedCallbackFn = void (*)();
	using SimViewPublishFn   = void (*)(const D3DMATRIX &simView, const D3DMATRIX &simProj, uint64_t frameId, bool has3DView);
	using MenuActiveFn       = bool (*)();

	struct FrameDrawStats {
		uint32_t rigid       = 0;
		uint32_t skinned     = 0;
		uint32_t im3d        = 0;
		uint32_t passthrough = 0;
		uint32_t worldText   = 0;
	};
	void                 SetRetainedCallbacks(RetainedCallbackFn flushFn, RetainedCallbackFn resetFn,
	                                          RetainedCallbackFn flushIfTransFn = nullptr,
	                                          RetainedCallbackFn flushIfLitFn   = nullptr);
	void                 SetDecoupledCallbacks(D3D11Presenter::LiveViewFn liveViewFn, SimViewPublishFn publishFn,
	                                           MenuActiveFn menuActiveFn = nullptr);
	void                 SetOverlayCallbacks(D3D11Presenter::OverlayRenderFn renderFn, D3D11Presenter::OverlayShutFn shutFn) {
		m_presenter.SetOverlayCallbacks(renderFn, shutFn);
	}
	float                MeasuredRenderFps() const { return m_presenter.MeasuredRenderFps(); }
	float                TakeMaxFrameDtMs() { return m_presenter.TakeMaxFrameDtMs(); }
	uint32_t             TakeReplayCount() { return m_presenter.TakeReplayCount(); }
	uint32_t             TakePresentCount() { return m_presenter.TakePresentCount(); }
	bool                 LastFocused() const { return m_presenter.LastFocused(); }
	void                 GetRenderTimingMs(float &simMs, float &repMs, float &presMs) const {
		m_presenter.GetRenderTimingMs(simMs, repMs, presMs);
	}
	void                 GetGpuBreakdownMs(float outMs[5]) const { m_presenter.GetGpuBreakdownMs(outMs); }
	void                 GetReplayDiagStats(ReplayDiagStats &out) { m_presenter.GetReplayDiagStats(out); }
	bool                 IsVirtualGpu() const { return m_presenter.IsVirtualGpu(); }
	bool                 IsUnsupportedHardware() const { return m_presenter.IsUnsupportedHardware(); }
	bool                 IsRetainedReady() const { return m_presenter.IsRetainedReady(); }
	FrameDrawStats       LastFrameDrawStats() const { return m_lastStats; }
	void                 DrainStaticTexUploads() { m_presenter.Drain(); }
	void                 GetDebugSimPhaseQpc(int64_t &prevPresEnd, int64_t &begScene, int64_t &endScene, float &waitSlotMs) const {
		prevPresEnd = m_dbgPrevPresEndQpc; begScene = m_dbgBeginSceneQpc; endScene = m_dbgEndSceneQpc; waitSlotMs = m_dbgLastWaitSlotMs;
	}
	bool                 HasCustomShadersBound() const { return m_vs != nullptr || m_ps != nullptr; }
	bool                 HasCustomPixelShaderBound() const { return m_ps != nullptr; }
	uint32_t             CustomShaderBindSeq() const { return m_custShaderBindSeq; }
	bool                 IsRenderingToMainTarget() const { return m_curRT != nullptr && m_curRT == m_mainColor; }
	const RetainedRenderStates &SnapshotRetainedRenderStates();
	D11Texture9         *ValidateProxyTexture(IDirect3DTexture9 *tex);
	D11Texture9         *ResolveExternalTexture(IDirect3DTexture9 *rawTex, IDirect3DDevice9 *rwDev, bool &outSwapped,
	                                            bool allowFrameCache = false);
	void                 RestoreProxyTex0IfDirty();
	void                 RetainTextureInCmd(D11Texture9 *tex);
	void                 FillRetainedFrameEnv(RetainedFrameEnv &outEnv);
	bool                 RecordRetainedUploadMesh(uint32_t baseVert, const CanonicalRigidVertex *verts, uint32_t vertCnt,
	                                              uint32_t firstIdx, const uint32_t *indices, uint32_t idxCnt);
	bool                 RecordRetainedUploadSkinnedMesh(uint32_t baseVert, const CanonicalSkinnedVertex *verts, uint32_t vertCnt,
	                                                     uint32_t firstIdx, const uint32_t *indices, uint32_t idxCnt);
	RetainedDrawPool    &RetainedDrawStream() { return Cmd().RetainedDrawsMut(); }
	void                 SubmitRetainedBatchRange(const RetainedFrameEnv &env, uint32_t startIdx, uint32_t count);
	void                 SubmitRetainedBatch(const RetainedFrameEnv &env, const RetainedDrawSubmit *items, uint32_t count);
	float               *AllocRetainedSkinnedBones(uint32_t float4Count, uint32_t &outArenaOff);
	uint32_t             SubmitRetainedSkinnedBatchPrealloc(const RetainedFrameEnv &env, const SkinnedDrawSubmit *items,
	                                                        uint32_t count, uint32_t boneArenaOff, uint32_t float4Count);
	uint32_t             SubmitRetainedSkinnedBatch(const RetainedFrameEnv &env, const SkinnedDrawSubmit *items, uint32_t count,
	                                                const float *boneFloat4s, uint32_t float4Count);
	void                 PatchSubmittedSkinnedDeltas(uint32_t sliceIdx, uint32_t boneFloat4Off,
	                                                 const float *float4Data, uint32_t float4Count);
	void                 SubmitRetainedIm3DBatch(const RetainedFrameEnv &env, const WorldIm3DVertex *verts, uint32_t vertCount,
	                                             const uint32_t *indices, uint32_t indexCount,
	                                             const Im3DDrawSubmit *draws, uint32_t drawCount);
	void                 SubmitRetainedMotionDeltas(const GpuMotionDelta *deltas, uint32_t count);
	void                 PatchSubmittedMotionDeltas(const GpuMotionDelta *deltas, uint32_t count);
	void                 SetPassthroughMotionId(uint32_t motionId);
	uint32_t             PushPassthroughMotionId(uint32_t motionId);
	void                 PopPassthroughMotionId(uint32_t prevMotionId) { SetPassthroughMotionId(prevMotionId); }
	uint32_t             CurPassthroughMotionId() const { return m_curPassthroughMotionId; }
	void                 SetPassthroughBounds(const float sphere[4], uint32_t boundFlags);
	void                 SetRadarTransform(float cx, float cy, float rx, float ry, uint32_t mode);
	void                 RecordRetainedEvictTex(uint64_t texKey);
	bool                 GetLast3DEyePos(float outEye[3]);
	void                 GetCoronaProjScale(float &outPxX, float &outPxY) const {
		const float w = m_vp.Width ? static_cast<float>(m_vp.Width) : static_cast<float>(m_pp.BackBufferWidth);
		const float h = m_vp.Height ? static_cast<float>(m_vp.Height) : static_cast<float>(m_pp.BackBufferHeight);
		outPxX = m_hasLast3DView ? (w * 0.5f * fabsf(m_last3DProj._11)) : 0.0f;
		outPxY = m_hasLast3DView ? (h * 0.5f * fabsf(m_last3DProj._22)) : 0.0f;
	}
	uint32_t             SubmitWorldTextBatch(const WorldTextAnchor *items, uint32_t count);
	WorldTextAnchor     *GetSubmittedWorldTextSlice(uint32_t sliceIdx, uint32_t &outCount);
	void                 SubmitWorld2DAnchors(const D3DMATRIX &simView, const D3DMATRIX &simProj,
	                                          uint32_t vpW, uint32_t vpH,
	                                          const World2DAnchor *anchors, uint32_t count);
	bool                 TryGpuLoadSurfaceFromSurface(IDirect3DSurface9 *dst, const RECT *dstR,
	                                                  IDirect3DSurface9 *src, const RECT *srcR,
	                                                  DWORD filter, D3DCOLOR colorKey);
	bool                 AcquireShadowTex(UINT w, UINT h, DXGI_FORMAT fmt,
	                                      ID3D11Texture2D *&outTex, ID3D11ShaderResourceView *&outSrv);
	void                 RecycleShadowTex(ID3D11Texture2D *tex, ID3D11ShaderResourceView *srv,
	                                      UINT w, UINT h, DXGI_FORMAT fmt);
	struct Tex2DPoolKey {
		UINT        w         = 0;
		UINT        h         = 0;
		UINT        mips      = 0;
		DXGI_FORMAT texFmt    = DXGI_FORMAT_UNKNOWN;
		DXGI_FORMAT srvFmt    = DXGI_FORMAT_UNKNOWN;
		UINT        bindFlags = 0;
		UINT        miscFlags = 0;
		bool        hasMip0   = false;
	};
	bool                 AcquirePooledTex(const Tex2DPoolKey &key, ID3D11Texture2D *&outTex,
	                                      ID3D11ShaderResourceView *&outSrv, ID3D11ShaderResourceView *&outSrvMip0);
	void                 RecyclePooledTex(const Tex2DPoolKey &key, ID3D11Texture2D *tex,
	                                      ID3D11ShaderResourceView *srv, ID3D11ShaderResourceView *srvMip0);
	bool                 TryRenameTexForMidFrameOverwrite(D11Surface9 *owner, ID3D11Texture2D *&tex, uint32_t subres,
	                                                      uint32_t x, uint32_t y, uint32_t w, uint32_t h);

	// Exact per-state recorded snapshot for D3D9-conformant D11StateBlock9.
	struct StateSnapshot {
		uint64_t                  rsMask[4]    = {}; // 256 render states
		uint64_t                  tssMask[4]   = {}; // 33 TSS per stage (FFP 0..3, incl. D3DTSS_CONSTANT=32)
		uint16_t                  smpMask[8]   = {}; // 16 samplers per stage (0..7)
		uint8_t                   texMask      = 0;  // stages 0..7
		uint8_t                   vbMask       = 0;  // streams 0..3
		uint8_t                   xfMask       = 0;  // bit0=W, 1=V, 2=P, 3..6=Tex0..3
		uint8_t                   lightMask    = 0;  // lights 0..7
		uint8_t                   lightEnMask  = 0;  // light enable 0..7
		bool                      hasIb        = false;
		bool                      hasVdecl     = false;
		bool                      hasFvf       = false;
		bool                      hasVs        = false;
		bool                      hasPs        = false;
		bool                      hasMaterial  = false;
		bool                      hasVp        = false;
		bool                      hasScissor   = false;
		uint64_t                  vsConstMask[4] = {};
		uint64_t                  psConstMask[4] = {};
		uint16_t                  vsConstBMask   = 0;
		uint16_t                  psConstBMask   = 0;
		uint16_t                  vsConstB       = 0;
		uint16_t                  psConstB       = 0;

		uint32_t                  rs[256]      = {};
		uint32_t                  tss[4][33]   = {};
		uint32_t                  smp[8][16]   = {};
		IDirect3DBaseTexture9    *tex[8]       = {};
		D11VertexBuffer9         *vb[4]        = {};
		UINT                      vbOff[4]     = {};
		UINT                      vbStride[4]  = {};
		D11IndexBuffer9          *ib           = nullptr;
		D11VertexDecl9           *vdecl        = nullptr;
		DWORD                     fvf          = 0;
		D11VertexShader9         *vs           = nullptr;
		D11PixelShader9          *ps           = nullptr;
		D3DMATRIX                 world{};
		D3DMATRIX                 view{};
		D3DMATRIX                 proj{};
		D3DMATRIX                 texMat[4]{};
		D3DMATERIAL9              material{};
		D3DLIGHT9                 lights[8]{};
		bool                      lightEn[8]   = {};
		D3DVIEWPORT9              vp{};
		RECT                      scissor{};
		float                     vsConstF[256 * 4] = {};
		float                     psConstF[256 * 4] = {};
	};

	void CaptureState(StateSnapshot &out);
	void ApplyState(const StateSnapshot &in);

private:
	struct ApiLock {
		CRITICAL_SECTION cs{};
		bool             enabled = false;
	};
	struct ApiLockGuard {
		CRITICAL_SECTION *cs;
		explicit ApiLockGuard(ApiLock *l) : cs((l && l->enabled) ? &l->cs : nullptr) {
			if (cs) EnterCriticalSection(cs);
		}
		~ApiLockGuard() { if (cs) LeaveCriticalSection(cs); }
	};
	enum class AsyncUploadKind : uint8_t { Vb = 0, Ib = 1, Tex2D = 2, GenMips = 3, TrimCpu = 4 };
	struct AsyncUploadOp {
		AsyncUploadKind           kind  = AsyncUploadKind::Vb;
		void                     *owner = nullptr;
		ID3D11Buffer             *buf   = nullptr;
		ID3D11Texture2D          *tex   = nullptr;
		ID3D11ShaderResourceView *srv   = nullptr;
		uint32_t                  a = 0, b = 0, c = 0, d = 0, e = 0;
		uint8_t                   f0 = 0, f1 = 0;
		std::vector<uint8_t>      data;
	};
	void DrainAsyncUploads();
	void DiscardAsyncUploads();

	bool CreateMainTargets(UINT w, UINT h);
	void ApplyWindowModeForPP(const D3DPRESENT_PARAMETERS &pp);
	void RestoreDisplayModeIfNeeded();
	void EmitTargets();
	D11Surface9 *ResolveEffectiveDsv();
	D11Surface9 *GetOrCreateScratchDsv(UINT w, UINT h, UINT sampleCount = 1u);
	void ClearScratchDsvPool();
	void FlushRetainedIfPending();
	void FlushRetainedIfTransparent();
	void FlushRetainedIfLit();
	void InitDefaultState();
	void ReplayAllStateToCmd();
	void RecordLast3DViewIfPerspective();
	void FlushDirtyShaderConsts();
	void FlushWorldTransformCmd() {
		if (m_worldCmdDirty) { m_worldCmdDirty = false; Cmd().Emit(CmdOp::SetTransform, CmdSetTransform{ static_cast<uint32_t>(D3DTS_WORLD), m_world }); }
	}
	D11VertexDecl9 *GetOrCreateFvfDecl(DWORD fvf);
	FrameCmdBuffer &AcquireCmdSlow();
	FrameCmdBuffer &Cmd() { return m_curCmd ? *m_curCmd : AcquireCmdSlow(); }
	void SyncHeldDeviceRefs();

	volatile LONG             m_ref = 1;
	IDirect3D9               *m_parentD3D;
	HWND                      m_hwnd;
	D3DPRESENT_PARAMETERS     m_pp;
	D3DDEVICE_CREATION_PARAMETERS m_createParams{};
	ApiLock                   m_apiLock{}; // Lock order #1; active only when D3DCREATE_MULTITHREADED is requested.
	DWORD                     m_simThreadId = 0;
	SRWLOCK                   m_asyncLock   = SRWLOCK_INIT; // Leaf lock for off-thread resource uploads.
	std::atomic<bool>         m_hasAsyncUploads{ false };
	std::vector<AsyncUploadOp> m_asyncUploads;
	SRWLOCK                   m_evictLock = SRWLOCK_INIT; // Lock order #3 (leaf lock; safe from RenderThread dtors).
	std::vector<uint64_t>     m_pendingEvicts;
	std::atomic<uint32_t>     m_extTexCacheGen{ 1u };
	bool                      m_needPodSync     = true;
	bool                      m_retainedRsDirty = true;
	RetainedRenderStates      m_cachedRetainedRs{};

	D3D11Presenter            m_presenter;
	DeferredReleaseQueue      m_deferQueue;
	std::atomic<uint64_t>     m_frameId{ 1 };
	int                       m_curSlot   = -1;
	FrameCmdBuffer           *m_curCmd    = nullptr;
	FrameCmdBuffer           *m_savedMainCmd = nullptr;
	FrameCmdBuffer            m_offscreenCmd{};
	uint32_t                  m_offscreenSeq   = 0u;
	bool                      m_offscreenDirty = false;
	bool                      m_mainColorCopied = false;
	bool OnSetRenderTargetOffscreen(D11Surface9 *newRt);
	void ExitOffscreenIso();
	void FlushOffscreenCmdIfDirty();
	void AbortOffscreenIsoToMain();
	void CheckOffscreenDrawHazard(bool usesVb, bool usesIb);
	bool CheckOffscreenStretchRect(D11Surface9 *src, D11Surface9 *dst, FrameCmdBuffer *&outCmd);
	bool TryReadbackFromOffscreenIso(D11Surface9 *surf, uint32_t w, uint32_t h, uint32_t rbPitch, uint8_t *rbDst, bool &outOk);
	FrameDrawStats            m_curStats{};
	FrameDrawStats            m_lastStats{};

	// Stable main target proxies (RenderWare caches GetBackBuffer(0,0) across Reset).
	D11SwapChain9            *m_swapChain9 = nullptr;
	D11Surface9              *m_mainColor = nullptr;
	D11Surface9              *m_mainDepth = nullptr;
	D11Surface9              *m_curRT     = nullptr;
	D11Surface9              *m_curDS     = nullptr;

	// Shadowed D3D9 state [SimThread under m_apiLock]
	uint32_t                  m_rs[256]      = {};
	uint32_t                  m_tss[4][33]   = {};
	uint32_t                  m_smp[8][16]   = {};
	IDirect3DBaseTexture9    *m_tex[8]       = {};
	IDirect3DBaseTexture9    *m_heldTex[8]   = {};
	D3DMATRIX                 m_world{};
	D3DMATRIX                 m_view{};
	D3DMATRIX                 m_proj{};
	D3DMATRIX                 m_texMat[4]{};
	D3DMATRIX                 m_last3DView{};
	D3DMATRIX                 m_last3DProj{};
	bool                      m_hasLast3DView = false;
	bool                      m_last3DViewFromThisFrame = false;
	bool                      m_viewProjDirty = true;
	bool                      m_worldCmdDirty = false;
	uint8_t                   m_dynVbMask     = 0;
	D3DMATERIAL9              m_material{};
	D3DLIGHT9                 m_lights[8]{};
	bool                      m_lightEn[8]   = {};
	uint32_t                  m_hwLightOwner[8] = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };
	std::vector<D3DLIGHT9>    m_lightStore;
	std::vector<uint8_t>      m_lightStoreEn;
	void ResetLightStore();
	void SetLightImpl(DWORD idx, const D3DLIGHT9 &light);
	bool GetLightImpl(DWORD idx, D3DLIGHT9 &out) const;
	void LightEnableImpl(DWORD idx, bool en);
	bool GetLightEnableImpl(DWORD idx, bool &out) const;
	D3DVIEWPORT9              m_vp{};
	RECT                      m_scissor{};
	D11VertexBuffer9         *m_vb[4]        = {};
	D11VertexBuffer9         *m_heldVb[4]    = {};
	UINT                      m_vbOff[4]     = {};
	UINT                      m_vbStride[4]  = {};
	D11IndexBuffer9          *m_ib           = nullptr;
	D11IndexBuffer9          *m_heldIb       = nullptr;
	D11VertexDecl9           *m_vdecl        = nullptr;
	DWORD                     m_fvf          = 0;
	D11VertexShader9         *m_vs           = nullptr;
	D11PixelShader9          *m_ps           = nullptr;
	uint32_t                  m_custShaderBindSeq = 0;
	float                     m_vsConstF[256 * 4] = {};
	float                     m_psConstF[256 * 4] = {};
	uint64_t                  m_vsDirtyMask[4]    = {};
	uint64_t                  m_psDirtyMask[4]    = {};
	uint16_t                  m_vsDirtyLo = 256u, m_vsDirtyHi = 0u, m_psDirtyLo = 256u, m_psDirtyHi = 0u;
	uint32_t                  m_vsConstB          = 0;
	uint32_t                  m_psConstB          = 0;
	D3DGAMMARAMP              m_gamma{};
	BOOL                      m_cursorVis    = FALSE;
	std::atomic<bool>         m_d3dCursorVis{ false };
	D11StateBlock9           *m_recordingSb  = nullptr;
	void                     *m_detourPresent  = nullptr;
	void                     *m_detourReset    = nullptr;
	void                     *m_detourEndScene = nullptr;
	uint32_t                  m_resetInternalSeq = 0, m_endSceneInternalSeq = 0, m_presentInternalSeq = 0;
	RetainedCallbackFn        m_retainedFlushFn        = nullptr;
	RetainedCallbackFn        m_retainedFlushIfTransFn = nullptr;
	RetainedCallbackFn        m_retainedFlushIfLitFn   = nullptr;
	RetainedCallbackFn        m_retainedResetFn  = nullptr;
	SimViewPublishFn          m_simViewPublishFn = nullptr;
	MenuActiveFn              m_menuActiveFn     = nullptr;
	DWORD                     m_resolvingTid    = 0;
	IDirect3DBaseTexture9    *m_resolvedTex     = nullptr;
	IDirect3DDevice9         *m_dirtyProxyDev   = nullptr;
	bool                      m_fullscreenEmulated      = false;
	bool                      m_extWindowed             = false;
	bool                      m_hasInitWindowMode       = false;
	bool                      m_wasWindowedPP           = false;
	bool                      m_userWindowed            = false;
	bool                      m_userWindowPlaced        = false;
	UINT                      m_userWinW                = 0;
	UINT                      m_userWinH                = 0;
	bool                      m_displayModeChanged      = false;
	char                      m_dispDevice[32]          = {};
	UINT                      m_dispW                   = 0;
	UINT                      m_dispH                   = 0;
	void MarkRtWritten(D11Surface9 *rt) {
		if (!rt) return;
		rt->MarkGpuWritten();
		const uint64_t fid = m_frameId.load(std::memory_order_relaxed);
		if (m_savedMainCmd) {
			rt->m_offCmdWriteFrame = fid;
		} else {
			rt->m_mainCmdWriteFrame = fid;
			if (rt->OwnerTex()) rt->OwnerTex()->m_mainCmdWriteFrame = fid;
			if (rt == m_mainColor) m_mainColorDirtyThisFrame = true;
		}
	}
	void MarkDsWritten(D11Surface9 *ds) {
		if (!ds) return;
		const uint64_t fid = m_frameId.load(std::memory_order_relaxed);
		if (m_savedMainCmd) ds->m_offCmdWriteFrame = fid;
		else { ds->m_mainCmdWriteFrame = fid; if (ds->OwnerTex()) ds->OwnerTex()->m_mainCmdWriteFrame = fid; }
	}
	bool                      m_suppressReplayThisFrame  = false;
	bool                      m_mainColorDirtyThisFrame  = false;
	bool                      m_emittedRetainedThisFrame = false;
	bool                      m_inRwFlush                = false;
	bool                      m_mainHasStencil           = true;
	uint32_t                  m_curPassthroughMotionId   = 0u;
	struct SkinnedArenaSlice { uint64_t cmdSeq = 0; uint32_t off = 0; uint32_t float4Count = 0; };
	std::vector<SkinnedArenaSlice> m_skinnedArenaSlices;
	struct WorldTextArenaSlice { uint64_t cmdSeq = 0; uint32_t off = 0; uint32_t count = 0; };
	std::vector<WorldTextArenaSlice> m_worldTextArenaSlices;
	ID3D11Texture2D          *m_blitTmpTex = nullptr;
	ID3D11RenderTargetView   *m_blitTmpRtv = nullptr;
	UINT                      m_blitTmpW   = 0;
	UINT                      m_blitTmpH   = 0;
	DXGI_FORMAT               m_blitTmpFmt = DXGI_FORMAT_UNKNOWN;
	int64_t                   m_dbgBeginSceneQpc  = 0;
	int64_t                   m_dbgEndSceneQpc    = 0;
	int64_t                   m_dbgPrevPresEndQpc = 0;
	float                     m_dbgLastWaitSlotMs = 0.0f;
	struct PendingCpuTrim {
		D11Surface9 *surf   = nullptr;
		uint64_t     frame  = 0;
		uint32_t     bytes  = 0;
	};
	std::vector<PendingCpuTrim> m_pendingCpuTrims;
	uint64_t                    m_pendingCpuTrimBytes = 0;
	struct ShadowTexEntry {
		ID3D11Texture2D          *tex = nullptr;
		ID3D11ShaderResourceView *srv = nullptr;
		UINT                      w   = 0;
		UINT                      h   = 0;
		DXGI_FORMAT               fmt = DXGI_FORMAT_UNKNOWN;
	};
	static constexpr size_t kScratchDsvPoolMax = 8u;
	D11Surface9            *m_scratchDsvPool[kScratchDsvPoolMax]{};
	size_t                  m_scratchDsvCount  = 0;
	static constexpr size_t kShadowTexPoolMax = 8u;
	SRWLOCK                 m_shadowPoolLock  = SRWLOCK_INIT;
	ShadowTexEntry          m_shadowPool[kShadowTexPoolMax]{};
	size_t                  m_shadowPoolCount = 0;
	void                    ClearShadowTexPool();
	struct Tex2DPoolEntry {
		Tex2DPoolKey              key{};
		ID3D11Texture2D          *tex         = nullptr;
		ID3D11ShaderResourceView *srv         = nullptr;
		ID3D11ShaderResourceView *srvMip0     = nullptr;
		uint64_t                  retireFrame = 0;
		uint32_t                  estBytes    = 0;
	};
	static constexpr size_t   kTex2DPoolMaxEntries = 1536u;
	static constexpr uint64_t kTex2DPoolMaxBytes   = 128ull * 1024ull * 1024ull;
	SRWLOCK                     m_texPoolLock  = SRWLOCK_INIT;
	std::vector<Tex2DPoolEntry> m_tex2dPool;
	uint64_t                    m_texPoolBytes = 0;
	void                        ClearTex2DPool();
	std::unordered_map<DWORD, D11VertexDecl9 *> m_fvfDeclCache;
};

} // namespace mc::gfx
