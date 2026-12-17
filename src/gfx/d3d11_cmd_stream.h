// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include "d3d11_buf_snapshot.h"
#include "d3d11_resources.h"
#include "d3d11_shaders.h"
#include "hbao_pass.h"
#include "retained_gpu.h"
#include "world_text_gpu.h"
#include "world2d_reproj.h"

#include <atomic>
#include <d3d9.h>
#include <d3d11.h>
#include <d3d11_1.h>
#include <stdint.h>
#include <unordered_map>
#include <vector>

namespace mc::gfx {

enum class CmdOp : uint8_t {
	UploadBuffer = 1,
	UploadTex2D,
	GenerateMips,
	ResetState,
	SyncPodState,
	SetTargets,
	SetViewport,
	SetScissor,
	Clear,
	StretchRect,
	SetRS,
	SetTSS,
	SetSampler,
	SetTexture,
	SetTransform,
	SetMaterial,
	SetLight,
	LightEnable,
	SetVS,
	SetPS,
	SetVSConstF,
	SetPSConstF,
	SetVSConstB,
	SetPSConstB,
	SetStream,
	SetIndices,
	SetVDecl,
	SetFvf,
	DrawPrim,
	DrawIndexed,
	DrawUP,
	DrawIndexedUP,
	RetainedUploadVerts,
	RetainedUploadIndices,
	RetainedUploadSkinnedVerts,
	RetainedUploadSkinnedIndices,
	RetainedBatch,
	RetainedSkinnedBatch,
	RetainedIm3DBatch,
	RetainedEvictTex,
	RetainedTrimPools,
	RetainedUploadMotion,
	SetPassthroughMotion,
	SetPassthroughBounds,
	WorldTextBatch,
	SetRadarTransform, World2DAnchors,
};

struct alignas(4) CmdHeader {
	CmdOp    op;
	uint8_t  pad0;
	uint16_t size;
};

// Double-buffered frame command stream + 16-byte aligned staging arena.
// Written exclusively on [SimThread]; replayed & reset exclusively on [RenderThread].
class FrameCmdBuffer {
public:
	FrameCmdBuffer();
	~FrameCmdBuffer();

	FrameCmdBuffer(const FrameCmdBuffer &) = delete;
	FrameCmdBuffer &operator=(const FrameCmdBuffer &) = delete;

	void Reset(uint32_t newSeq);
	void ReleaseRetained();

	template <typename T>
	void Retain(T *obj)
	{
		if (!obj) return;
		if (obj->m_lastRetainFrame != m_frameSeq) {
			obj->m_lastRetainFrame = m_frameSeq;
			obj->AddRefPrivate();
			m_retained.push_back({ obj, [](void *p) { static_cast<T *>(p)->ReleasePrivate(); } });
		}
	}
	uint32_t RetainCustom(void *ptr, void (*fn)(void *)) { if (!ptr || !fn) return UINT32_MAX; m_retained.push_back({ ptr, fn }); return static_cast<uint32_t>(m_retained.size() - 1u); }
	void ReleaseRetainedSlot(uint32_t idx) const { if (idx < m_retained.size()) { void *p = InterlockedExchangePointer(&m_retained[idx].ptr, nullptr); if (p && m_retained[idx].releaseFn) m_retained[idx].releaseFn(p); } }

	static constexpr uint32_t kInvalidArenaOff = 0xFFFFFFFFu;

	uint32_t AllocArena(const void *src, uint32_t bytes);

	template <typename T>
	void Emit(CmdOp op, const T &payload)
	{
		const uint32_t total = static_cast<uint32_t>(sizeof(CmdHeader) + sizeof(T));
		if (m_cmdBytes + total > m_cmdCap)
			GrowCmd(m_cmdBytes + total);
		if (m_cmdBytes + total > m_cmdCap)
			return;
		auto *hdr = reinterpret_cast<CmdHeader *>(m_cmdData + m_cmdBytes);
		hdr->op   = op;
		hdr->pad0 = 0;
		hdr->size = static_cast<uint16_t>(total);
		memcpy(hdr + 1, &payload, sizeof(T));
		m_cmdBytes += total;
	}

	const uint8_t *CmdData() const { return m_cmdData; }
	size_t         CmdBytes() const { return m_cmdBytes; }
	size_t         ArenaBytes() const { return m_arenaBytes; }
	uint32_t       FrameSeq() const { return m_frameSeq; }
	void           SetMotionDeltas(const GpuMotionDelta *d, uint32_t n) { if (d && n) m_motionDeltas.assign(d, d + n); else m_motionDeltas.clear(); }
	const std::vector<GpuMotionDelta> &MotionDeltas() const { return m_motionDeltas; }
	RetainedDrawPool                  &RetainedDrawsMut() { return m_retainedDraws; }
	const RetainedDrawSubmit          *RetainedDrawsAt(uint32_t i) const { return (i < m_retainedDraws.size()) ? (m_retainedDraws.data() + i) : nullptr; }
	const uint8_t *ArenaPtr(uint32_t off) const
	{
		return (m_arena && off != kInvalidArenaOff && off < m_arenaBytes) ? (m_arena + off) : nullptr;
	}
	uint8_t *ArenaPtrMut(uint32_t off)
	{
		return (m_arena && off != kInvalidArenaOff && off < m_arenaBytes) ? (m_arena + off) : nullptr;
	}

private:
	struct RetainedRef { void *volatile ptr; void (*releaseFn)(void *); };

	void GrowCmd(size_t need);
	void GrowArena(size_t need);

	uint8_t                 *m_cmdData  = nullptr;
	size_t                   m_cmdBytes = 0;
	size_t                   m_cmdCap   = 0;
	uint8_t                 *m_arena      = nullptr;
	size_t                   m_arenaBytes = 0;
	size_t                   m_arenaCap   = 0;
	uint32_t                    m_frameSeq = 0, m_arenaSmallStreak = 0;
	mutable std::vector<RetainedRef> m_retained;
	std::vector<GpuMotionDelta>     m_motionDeltas;
	RetainedDrawPool                m_retainedDraws;
};

struct CmdUploadBuffer {
	ID3D11Buffer *buf;
	uint32_t      dstOff;
	uint32_t      arenaOff;
	uint32_t      size;
	uint8_t       isDynamic;
	uint8_t       discard;
};

struct CmdUploadTex2D {
	ID3D11Texture2D *tex;
	uint32_t         subres, x, y, w, h, arenaOff, rowPitch;
	uint8_t          isBlockCompressed;
	const uint8_t   *extData = nullptr;
	uint32_t         retainIdx = UINT32_MAX;
};

struct CmdGenerateMips {
	ID3D11ShaderResourceView *srv;
};

struct CmdSetTargets {
	ID3D11RenderTargetView   *rtv;
	ID3D11DepthStencilView   *dsv;
	ID3D11DepthStencilView   *roDsv;
	ID3D11ShaderResourceView *dsSrv;
	uint32_t                  rtW, rtH;
};

struct CmdSetViewport {
	D3DVIEWPORT9 vp;
};

struct CmdSetScissor {
	RECT rc;
};

struct CmdClear {
	ID3D11RenderTargetView *rtv;
	ID3D11DepthStencilView *dsv;
	DWORD                   flags;
	D3DCOLOR                color;
	float                   z;
	DWORD                   stencil;
	uint8_t                 hasRect;
	RECT                    rect;
};

struct CmdStretchRect {
	ID3D11Texture2D          *srcTex;
	ID3D11ShaderResourceView *srcSrv;
	uint32_t                  srcSubres;
	uint32_t                  srcW, srcH;
	RECT                      srcRect;
	uint8_t                   hasSrcRect;
	ID3D11Texture2D          *dstTex;
	ID3D11RenderTargetView   *dstRtv;
	uint32_t                  dstSubres;
	uint32_t                  dstW, dstH;
	RECT                      dstRect;
	uint8_t                   hasDstRect;
	uint8_t                   linearFilter;
	uint8_t                   forceBlit;
};

struct CmdSetU32 {
	uint32_t index;
	uint32_t value;
};

struct CmdSetStageU32 {
	uint32_t stage;
	uint32_t type;
	uint32_t value;
};

struct CmdSetTexture {
	uint32_t                  stage;
	ID3D11ShaderResourceView *srv;
	ID3D11Resource           *res;
	uint8_t                   isDepth;
};

struct CmdSetTransform {
	uint32_t  state;
	D3DMATRIX mat;
};

struct CmdSetMaterial {
	D3DMATERIAL9 mat;
};

struct CmdSetLight {
	uint32_t  index;
	D3DLIGHT9 light;
};

struct CmdSetVS {
	D11VertexShader9 *vs;
};

struct CmdSetPS {
	D11PixelShader9 *ps;
};

struct CmdSetConstF {
	uint32_t startReg;
	uint32_t count;
	uint32_t arenaOff;
};

struct CmdSetStream {
	uint32_t      stream;
	ID3D11Buffer *buf;
	uint32_t      offset;
	uint32_t      stride;
};

struct CmdSetIndices {
	ID3D11Buffer *buf;
	DXGI_FORMAT   fmt;
};

struct CmdSetVDecl {
	D11VertexDecl9 *decl;
};

struct CmdDrawPrim {
	D3DPRIMITIVETYPE primType;
	uint32_t         startVertex;
	uint32_t         primCount;
};

struct CmdDrawIndexed {
	D3DPRIMITIVETYPE primType;
	int32_t          baseVertex;
	uint32_t         minVertex;
	uint32_t         numVertices;
	uint32_t         startIndex;
	uint32_t         primCount;
	uint32_t         fanArenaOff; // non-kInvalidArenaOff when D3DPT_TRIANGLEFAN expanded to TRIANGLELIST
	uint32_t         fanIdxBytes;
};

struct CmdDrawUP {
	D3DPRIMITIVETYPE primType;
	uint32_t         primCount;
	uint32_t         arenaOff;
	uint32_t         vertBytes;
	uint32_t         stride;
};

struct CmdDrawIndexedUP {
	D3DPRIMITIVETYPE primType;
	uint32_t         minVertexIndex;
	uint32_t         numVertices;
	uint32_t         primCount;
	uint32_t         idxArenaOff;
	uint32_t         idxBytes;
	DXGI_FORMAT      idxFmt;
	uint32_t         vertArenaOff;
	uint32_t         vertBytes;
	uint32_t         stride;
};

struct CmdRetainedUploadVerts {
	uint32_t baseVert;
	uint32_t vertCount;
	uint32_t arenaOff;
};

struct CmdRetainedUploadIndices {
	uint32_t startIdx;
	uint32_t indexCount;
	uint32_t arenaOff;
};

struct CmdRetainedBatch {
	RetainedFrameEnv env;
	uint32_t         itemArenaOff;
	uint32_t         itemCount;
};

struct CmdRetainedSkinnedBatch {
	RetainedFrameEnv env;
	uint32_t         itemArenaOff;
	uint32_t         itemCount;
	uint32_t         boneArenaOff;
	uint32_t         boneFloat4Count;
};

struct CmdRetainedIm3DBatch {
	RetainedFrameEnv env;
	uint32_t         vertArenaOff;
	uint32_t         vertCount;
	uint32_t         idxArenaOff;
	uint32_t         idxCount;
	uint32_t         drawArenaOff;
	uint32_t         drawCount;
};

struct CmdRetainedEvictTex {
	uint64_t texKey;
};

struct CmdWorldTextBatch {
	D3DMATRIX view;
	D3DMATRIX proj;
	uint32_t  anchorArenaOff;
	uint32_t  anchorCount;
};

// Pure-POD D3D9 state snapshot (ZERO COM pointers -> zero UAF) for bit-exact Sim/Replay/Readback parity.
struct PodExecState {
	uint32_t     rs[256];
	uint32_t     tss[4][33];
	uint32_t     smp[8][16];
	D3DMATRIX    world;
	D3DMATRIX    view;
	D3DMATRIX    proj;
	D3DMATRIX    texMat[4];
	D3DMATERIAL9 material;
	D3DLIGHT9    lights[8];
	bool         lightEn[8];
	float        vsConstF[256 * 4];
	float        psConstF[256 * 4];
	uint32_t     vsConstB;
	uint32_t     psConstB;
	DWORD        fvf;
};

struct CmdSyncPodState {
	uint32_t arenaOff;
};

struct CmdRetainedUploadMotion {
	uint32_t deltaArenaOff;
	uint32_t count;
};

struct CmdSetPassthroughMotion {
	uint32_t motionId;
};

static constexpr uint32_t kPassBoundValid   = 1u;
static constexpr uint32_t kPassBoundStatic  = 2u;
static constexpr uint32_t kPassBoundDynamic = 4u;

struct CmdSetPassthroughBounds {
	float    sphere[4];
	uint32_t valid; // bitmask: kPassBoundValid | kPassBoundStatic | kPassBoundDynamic
};

struct CmdSetRadarTransform {
	float    cx, cy, rx, ry;
	uint32_t mode; // 0 = off, 1 = rotate 2D HUD radar map/blips around (cx, cy) by live delta yaw
};

struct ReplayDiagStats {
	float    repGpuMs      = 0.0f;
	float    avgWaitMs     = 0.0f;
	uint32_t repDrawCalls  = 0u;
	uint32_t repMapCalls   = 0u;
	uint32_t hudSavedDraws = 0u;
	uint32_t wsdCount      = 0u;
	uint8_t  directToBb    = 0u;
	uint8_t  cfFolded      = 0u;
	uint8_t  hudCached     = 0u;
	uint8_t  clActive      = 0u;
};

struct alignas(16) FfpVsFrameCB {
	D3DMATRIX mView;
	D3DMATRIX mProj;
	float     viewport[4];
	float     viewportZ[4];
	float     globalAmbient[4];
	float     fogParams[4];
	float     camPosWorld[4];
	struct {
		float posType[4];
		float dirRange[4];
		float diffuse[4];
		float ambient[4];
		float specular[4];
		float attenSpot[4];
	} lights[8];
	float     radarCenter[4], radarTrig[4], localAimRot[4];
};
static_assert(sizeof(FfpVsFrameCB) <= 1024u, "FfpVsFrameCB exceeds 1024B CB");

struct alignas(16) FfpVsDrawCB {
	D3DMATRIX mWorld;
	float     mWorldInvT0[4];
	float     mWorldInvT1[4];
	float     mWorldInvT2[4];
	float     matDiffuse[4];
	float     matAmbient[4];
	float     matSpecular[4];
	float     matEmissive[4];
	uint32_t  flags[4];
};
static_assert(sizeof(FfpVsDrawCB) <= 256u, "FfpVsDrawCB exceeds 256B CB");

// Dedicated [RenderThread] D3D11 state-cached command stream executor.
class D3D11Executor {
public:
	bool Init(ID3D11Device *dev, ID3D11DeviceContext *ctx);
	void Shutdown();
	void ExecuteIsolatedOffscreen(const FrameCmdBuffer &buf, ID3D11RenderTargetView *mainRtv);
	bool Execute(const FrameCmdBuffer &buf, bool isReplay = false,
	             const D3DMATRIX *liveViewOverride = nullptr,
	             ID3D11RenderTargetView *mainRtv = nullptr,
	             ID3D11RenderTargetView *overrideMainRtv = nullptr,
	             ID3D11Texture2D *overrideMainTex = nullptr,
	             float subTickAlpha = 1.0f,
	             bool preserveReplay = false,
	             float projScale = 1.0f,
	             float radarDYaw = 0.0f, bool prepareOnly = false, bool willPinReplay = true);
	void InvalidateReplayCache();
	void InvalidateReplayCl();
	void SetAnisoTier(uint8_t tier);
	void UpdateAdaptiveAniso(float gpuMs);
	void UpdateGammaLut(const D3DGAMMARAMP &ramp);
	void BlitToBackbuffer(ID3D11RenderTargetView *dstRtv, UINT dstW, UINT dstH, ID3D11ShaderResourceView *srcSrv, bool applyGamma = false, bool pointSample = false);
	void BlitCursorOverlay(ID3D11RenderTargetView *dstRtv, UINT dstW, UINT dstH,
	                       ID3D11ShaderResourceView *cursorSrv, int dstX, int dstY, UINT curW, UINT curH);
	void GetGpuBreakdownMs(float outMs[5]) const;
	bool IsVirtualGpu() const { return m_isVirtualGpu; } bool IsHybridGpu() const { return m_isHybridGpu; } bool IsDiscreteGpu() const { return m_isDiscreteGpu; }
	uint32_t AdapterVendorId() const { return m_adapterVid; } uint32_t AdapterVramMb() const { return m_adapterVramMb; }
	bool IsAppleMetal() const { return m_isAppleMetal; } bool LastPrepSkippedDraw() const { return m_lastPrepSkippedDraw; } bool LastSimDirectBb() const { return m_lastSimDirectBb; }
	bool IsRetainedReady() const { return m_retainedReady; } ID3D11ShaderResourceView *LastResolvedMainSrv() const { return m_lastResolvedMainSrv; } ID3D11Texture2D *LastResolvedMainTex() const { return m_lastResolvedMainSrv ? m_msaa2dTex : nullptr; }
	void GetLastReplayExecDiag(ReplayDiagStats &out) const;
	bool WantsGpuProfNextSim() const;

private:
	enum class GpuProfBucket : uint8_t { Ret = 0, Skin = 1, Cust = 2, Ffp = 3, Off = 4, Count = 5 };
	void InitGpuProfiler();
	void ShutdownGpuProfiler();
	void BeginGpuProfFrame(bool isReplay);
	void SwitchGpuProfBucket(GpuProfBucket next);
	void EndGpuProfFrame();
	void ResetDefaultState();
	void BindPipelineForDraw(bool isReplay, uint32_t cmdOff, D3DPRIMITIVETYPE primType = D3DPT_TRIANGLELIST, uint32_t primCount = 0u);
	void BindIaDrawState(ID3D11Buffer *const *vbs, const UINT *strides, const UINT *offsets, UINT vbCount,
	                     ID3D11Buffer *ib, DXGI_FORMAT ibFmt, D3D11_PRIMITIVE_TOPOLOGY topo);
	void DumpDrawState(const char *opName, D3DPRIMITIVETYPE pt, uint32_t primCnt,
	                   int32_t baseV, uint32_t startI, bool liveApplied) const;
	void ExecuteClippedClear(const CmdClear &c);
	void ExecuteScaledStretch(const CmdStretchRect &c);
	bool ExecuteRetainedOp(CmdOp op, const void *pay, const FrameCmdBuffer &buf,
	                       bool isReplay, bool skipOffscreen, bool dumping,
	                       const D3DMATRIX *liveViewOverride, uint32_t cmdOff);
	bool IsPassthroughDrawCulled(bool isReplay);
	void UploadUpVerts(const uint8_t *data, uint32_t bytes, uint32_t stride, uint32_t &outBaseVert);
	void UploadUpIndices(const uint8_t *data, uint32_t bytes, DXGI_FORMAT fmt, uint32_t &outStartIdx, uint32_t rebaseSub = 0u);
	ID3D11BlendState        *GetBlendState();
	ID3D11DepthStencilState *GetDepthStencilState();
	ID3D11RasterizerState   *GetRasterizerState();
	ID3D11SamplerState      *GetSamplerState(uint32_t stage);
	ID3D11Buffer            *GetImmutableMetaCb(uint32_t a, uint32_t b, uint32_t c, uint32_t d = 0u);
	void                     BindCustomVsReproj(bool isReplay, bool forRhw = false, uint32_t primCount = 0u);
	void                     UploadVsReprojCb(ID3D11DeviceContext *ctx, ID3D11Buffer *dstCb, const D3DMATRIX &simView, const D3DMATRIX &simProj,
	                                          const D3DMATRIX &liveView, float projScale, const D3DMATRIX *motionMat, uint32_t *outMaps);
	ID3D11InputLayout       *GetInputLayout(const D3DVERTEXELEMENT9 *elems, uint64_t hash,
	                                        const std::vector<uint8_t> &dxbc, uint64_t vsHash,
	                                        const std::vector<D3D9VsInputDecl> *customInputs);
	void BuildFvfElements(DWORD fvf, D3DVERTEXELEMENT9 out[16], uint32_t &outAttrMask, bool &outRhw);
	struct HudCacheSpan { uint32_t firstCmdOff = 0, endCmdOff = 0, drawCount = 0; bool valid = false, isTailOfFrame = false; };
	struct ColourFilterFold { uint32_t stretchOff = 0, quadOffs[2] = {}, quadCount = 0; UINT rtW = 0, rtH = 0; float kRgb[3] = {}; bool valid = false, inShaderOk = false; };
	struct DynPrimStateKey {
		ID3D11ShaderResourceView *tex[4] = {};
		DWORD fvf = 0; D11VertexDecl9 *vdecl = nullptr; D11VertexShader9 *vs = nullptr; D11PixelShader9 *ps = nullptr;
		uint32_t rsBlend = 0, rsBlendFactor = 0, rsAt = 0, rsDepth = 0, rsStencil = 0, rsRast = 0;
		uint32_t rsTexFactor = 0, tss0Const = 0, tss1Const = 0, tss0C = 0, tss0A = 0, tss1C = 0, tss1A = 0, tssExtra = 0;
		uint64_t smp0 = 0, smp1 = 0;
		uint32_t radarMode = 0, stride = 0, nonRhwEpoch = 0; uint8_t hudCapturing = 0;
		bool operator==(const DynPrimStateKey &) const = default;
	};
	struct MainTargetInfo {
		bool             clearsColorFirst = false, overwritesMainFirst = false;
		bool             bindsMainAsSrv = false, replayBindsMainAsSrv = false;
		bool             reusesOffscreenRt = false, smallOffReuseOk = false;
		bool             has3dAoWorld = false, mainIsMsaa = false;
		uint32_t         last3dAoCmdOff = UINT32_MAX, msaa2dStartOff = UINT32_MAX;
		D3DMATRIX        last3dProj{}; float last3dFogEnd = 0.0f;
		uint32_t         liveStretchOffs[16] = {}, liveStretchCount = 0; // 0xFFFFFFFFu = overflow
		uint32_t         deadStretchOffs[16] = {}, deadStretchCount = 0;
		ID3D11Resource  *smallOffRes[8] = {}; uint32_t smallOffCount = 0u;
		HudCacheSpan     hudSpans[2]{}; uint32_t hudSpanCount = 0u;
		ColourFilterFold cfFold{};
	};
	bool            EnsureHudLayer(uint32_t idx, UINT w, UINT h);
	void            ReleaseHudLayers();
	bool            BeginHudCapture(uint32_t idx, UINT w, UINT h);
	void            EndHudCaptureAndComposite(uint32_t idx, ID3D11RenderTargetView *targetRtv, bool skipPostRestore = false);
	void            CompositeHudLayer(uint32_t idx, ID3D11RenderTargetView *targetRtv, UINT w, UINT h, bool skipPostRestore = false);
	void            PublishReplayExecDiag(uint32_t passDrawCnt, uint32_t hudSavedDraws,
	                                      bool directToBb, uint8_t cfFolded, bool hudCached, bool clActive = false);
	void            RestoreVpScissor();
	void            PreUploadCfFoldCb(ID3D11DeviceContext *ctx, const ColourFilterFold &cf, uint32_t frameSeq, bool countMap);
	void            PreUploadCfMulCb(ID3D11DeviceContext *ctx, const ColourFilterFold &cf, uint32_t frameSeq, bool countMap);
	void            ApplyActiveCfMul(bool enable, const ColourFilterFold &cf);
	void            ExecuteFoldedColourFilter(const ColourFilterFold &cf, ID3D11RenderTargetView *targetRtv, UINT w, UINT h);
	static bool     IsCfLinearBlend(bool alphaBlend, uint32_t srcB, uint32_t dstB, uint32_t op);
	static bool     IsRhwPosAtZero(const D11VertexDecl9 *vdecl, DWORD fvf);
	static uint32_t ComputeRhwTileMask(const void *verts, uint32_t vertCount, uint32_t stride,
	                                   D3DPRIMITIVETYPE pt, bool isRhw, uint32_t rtW, uint32_t rtH);
	static uint32_t ComputeRhwIndexedTileMask(const void *verts, uint32_t vertBytes, uint32_t stride,
	                                          uint32_t minV, uint32_t numV, const void *idxs, uint32_t idxBytes,
	                                          DXGI_FORMAT idxFmt, D3DPRIMITIVETYPE pt, uint32_t primCount,
	                                          bool isRhw, uint32_t rtW, uint32_t rtH);
	void            InitReplayCl();
	void            ShutdownReplayCl();
	bool TryExecuteReplayCl(const FrameCmdBuffer &buf, bool isReplay, bool dumping, const D3DMATRIX *liveViewOverride,
	                        ID3D11RenderTargetView *mainRtv, ID3D11RenderTargetView *overrideMainRtv, float subTickAlpha,
	                        float projScale, float radarDYaw, bool &outDirectToBb);
	void BeginReplayClRecordCtx(const FrameCmdBuffer &buf, const MainTargetInfo &mtInfo, const D3DMATRIX *liveViewOverride,
	                            float radarDYaw, ID3D11DeviceContext *&outImmCtx, ID3D11DeviceContext1 *&outImmCtx1);
	bool FinishReplayClRecordCtx(const FrameCmdBuffer &buf, const MainTargetInfo &mtInfo, ID3D11DeviceContext *immCtx,
	                             ID3D11DeviceContext1 *immCtx1, ID3D11RenderTargetView *effectiveMainRtv, bool directToBb,
	                             bool usedMsaa2d, const D3DMATRIX *liveViewOverride, float projScale, float radarDYaw,
	                             uint32_t passDrawCnt, uint32_t hudSavedDraws, bool anyRepHudCache);
	void            UploadReplayClCbs(const D3DMATRIX *liveViewOverride, float projScale, float radarDYaw,
	                                  float subTickBackAlpha, bool firstUpload, uint32_t frameSeq, uint32_t &outMaps);
	void            FillVsFrameCb(FfpVsFrameCB &fcb, const D3DMATRIX &activeView, const D3DMATRIX &proj,
	                              const D3DVIEWPORT9 &vp, bool useLiveView, float projScale,
	                              bool radarActive, float radarCx, float radarCy, float radarRx, float radarRy,
	                              float radarDYaw, uint32_t ambient, uint32_t fogStart, uint32_t fogEnd,
	                              uint32_t fogDensity, const D3DLIGHT9 lights[8], const bool lightEn[8],
	                              float subTickBackAlpha = 0.0f, const float *localAimRot = nullptr) const;
	ID3D11Buffer   *ResolveReplayClVsFrameSlot(bool isRhw, bool useLiveView);
	ID3D11Buffer   *ResolveReplayVsFrameSlot(bool isRhw, bool useLiveView);
	ID3D11Buffer   *ResolveReplayClPassMotionSlot(uint32_t motionId, const D3DMATRIX &rawWorld, const FfpVsDrawCB &baseDcb,
	                                              uint8_t kind = 0u, const float *simCamPos = nullptr);
	static D3DMATRIX ApplyMotionToWorldMat(const D3DMATRIX &w, const GpuMotionDelta &md, float u);
	DynPrimStateKey BuildDynPrimStateKey(uint32_t stride) const;
	static bool     RsBumpsNonRhwEpoch(uint32_t rs);
	static bool     VerifyCfQuadVerts(const FrameCmdBuffer &buf, const uint8_t *vArena, uint32_t vArenaOff,
	                                  uint32_t vDstOff, uint32_t vSize, uint32_t scanOff0, int32_t baseVertex,
	                                  const uint8_t *iArena, uint32_t iArenaOff, uint32_t iDstOff, uint32_t iSize,
	                                  DXGI_FORMAT ibFmt, uint32_t startIndex, UINT rtW, UINT rtH, UINT texW, UINT texH,
	                                  bool alphaTest, uint32_t alphaFunc, uint32_t alphaRef, uint32_t &outCol);
	static uint32_t       RsDirtyBits(uint32_t rs);
	MainTargetInfo        AnalyzeMainTarget(const FrameCmdBuffer &buf, ID3D11RenderTargetView *mainRtv,
	                                        ID3D11Resource *mainColorRes, bool populateSkipVbs);

	ID3D11Device         *m_dev  = nullptr; // [RenderThread]
	ID3D11DeviceContext  *m_ctx  = nullptr; // [RenderThread]
	ID3D11DeviceContext1 *m_ctx1 = nullptr; // [RenderThread] FL 11.1 sub-range CB ring
	FfpShaders            m_shaders;
	RetainedGpuRenderer   m_retained;
	WorldTextGpuRenderer  m_worldText;
	HbaoPass              m_hbao;
	World2DReproj         m_world2d;
	bool                  m_retainedReady = false, m_isVirtualGpu = false, m_isHybridGpu = false, m_isAppleMetal = false, m_isDiscreteGpu = false;
	uint32_t              m_adapterVid = 0u, m_adapterVramMb = 0u;

	ID3D11Buffer             *m_cbVsFrame      = nullptr;
	ID3D11Buffer             *m_cbVsFrameSlots[128] = {};
	ID3D11Buffer             *m_cbVsDraw       = nullptr;
	ID3D11Buffer             *m_cbPassMotionSlots[1024] = {};
	ID3D11Buffer             *m_cbVsTex        = nullptr;
	ID3D11Buffer             *m_cbVsTexIdent   = nullptr;
	ID3D11Buffer             *m_cbPsFfp        = nullptr;
	ID3D11Buffer             *m_cbShaderVs     = nullptr;
	ID3D11Buffer             *m_cbShaderPs     = nullptr;
	ID3D11Buffer             *m_cbVsMeta       = nullptr;
	static constexpr uint32_t kMaxClReprojCams = 8u;
	ID3D11Buffer             *m_cbVsReprojLive = nullptr, *m_cbVsReprojIdent = nullptr, *m_boundVsReprojCb = nullptr, *m_boundW2dCb = nullptr;
	ID3D11Buffer             *m_cbVsReprojClSlots[kMaxClReprojCams] = {};
	uint32_t                  m_clReprojCamCount = 0u;
	uint64_t                  m_vsReprojUploadedGen = 0u; uint32_t m_vsReprojMotionId = 0u;
	D3DMATRIX                 m_vsReprojSimView{}, m_vsReprojSimProj{}, m_clReprojSimView[kMaxClReprojCams]{}, m_clReprojSimProj[kMaxClReprojCams]{};
	ID3D11Buffer             *m_cbPsMeta = nullptr, *m_cbPsFog = nullptr, *m_cbPsFogOff = nullptr;
	ID3D11Buffer             *m_cbRing         = nullptr; // 16 MB D3D11.1 dynamic CB ring for custom/FFP CBs (0-Map Replay!)
	ID3D11Buffer             *m_cbBlitRect = nullptr, *m_cbBlitFullUv = nullptr, *m_cbCfFold = nullptr;
	ID3D11Buffer             *m_cbCfMulIdent = nullptr, *m_cbCfMulActive = nullptr;
	uint32_t                  m_cfFoldCbSeq = 0u, m_cfMulCbSeq = 0u;
	float                     m_activeCfMul[3] = { 1.0f, 1.0f, 1.0f };
	bool                      m_activeCfMulOn  = false;
	D3DMATRIX                 m_uploadedTexMat[4]{};
	bool                      m_uploadedTexMatValid = false;
	ID3D11Buffer             *m_upVb       = nullptr;
	ID3D11Buffer             *m_upIb       = nullptr;
	ID3D11Buffer             *m_fanIb      = nullptr;
	ID3D11Buffer             *m_dummyVb    = nullptr;
	uint32_t                  m_upVbOff    = 0;
	uint32_t                  m_upIbOff    = 0;
	uint32_t                  m_upVbCap    = 4u * 1024u * 1024u, m_upVbGpuCap = 0u;
	uint32_t                  m_upIbCap    = 1u * 1024u * 1024u, m_upIbGpuCap = 0u;
	ID3D11SamplerState       *m_blitSmp      = nullptr;
	ID3D11SamplerState       *m_blitPointSmp = nullptr;
	ID3D11BlendState         *m_blitBlend    = nullptr;
	ID3D11BlendState         *m_clearNoColor = nullptr;
	ID3D11BlendState         *m_cursorBlend  = nullptr;
	ID3D11BlendState         *m_hudCompBlend = nullptr;
	ID3D11BlendState         *m_cfFoldBlend  = nullptr;
	struct HudLayerSlot {
		ID3D11Texture2D          *tex    = nullptr;
		ID3D11RenderTargetView   *rtv    = nullptr;
		ID3D11ShaderResourceView *srv    = nullptr;
		ID3D11Buffer             *tileVb = nullptr;
		UINT                      w = 0, h = 0;
		uint32_t                  seq = 0, tileMask = 0, tileVertCount = 0;
		uint8_t                   tilePct = 100u;
		bool                      valid   = false;
	};
	HudLayerSlot              m_hudLayers[2]{};
	uint32_t                  m_hudCaptureIdx = 0u;
	bool                      m_hudCapturing  = false;
	ID3D11DepthStencilState  *m_blitDs       = nullptr;
	ID3D11DepthStencilState  *m_clearDsZ     = nullptr;
	ID3D11DepthStencilState  *m_clearDsS     = nullptr;
	ID3D11DepthStencilState  *m_clearDsZS    = nullptr;
	ID3D11RasterizerState    *m_blitRast     = nullptr;

	PodExecState              m_simStartPod{};
	PodExecState              m_simEndPod{};
	bool                      m_hasSimPod      = false;
	void CapturePodState(PodExecState &out) const;
	void RestorePodState(const PodExecState &in, bool skipConstF = false);

	// Clean Sim/Replay color snapshot isolation (no stale COM ExecState pointers).
	ID3D11Texture2D          *m_simStartColor  = nullptr, *m_simEndColor = nullptr;
	uint32_t                  m_simSnapW = 0, m_simSnapH = 0, m_curRtW = 0, m_curRtH = 0, m_simSnapSamples = 1u;
	DXGI_FORMAT               m_simSnapFmt     = DXGI_FORMAT_UNKNOWN;
	bool                      m_hasSimSnaps = false, m_replayedSinceSim = false;
	ID3D11Texture2D          *m_msaaStretchTex = nullptr, *m_gammaLutTex = nullptr, *m_msaa2dTex = nullptr;
	ID3D11RenderTargetView   *m_msaa2dRtv = nullptr;
	ID3D11ShaderResourceView *m_msaaStretchSrv = nullptr, *m_gammaLutSrv = nullptr, *m_msaa2dSrv = nullptr, *m_lastResolvedMainSrv = nullptr, *m_unboundTexSrv = nullptr;
	uint32_t                  m_msaaStretchW = 0, m_msaaStretchH = 0, m_msaa2dW = 0, m_msaa2dH = 0; DXGI_FORMAT m_msaaStretchFmt = DXGI_FORMAT_UNKNOWN;
	ID3D11ShaderResourceView *ResolveMsaaStretch(ID3D11Texture2D *srcTex, uint32_t srcSubres, DXGI_FORMAT fmt, uint32_t w, uint32_t h);
	bool EnsureMsaa2dTarget(ID3D11Resource *mainColorRes); bool EnsureSimColorSnapshots(ID3D11Resource *mainColorRes);
	void ReleaseSimColorSnapshots(); void InvalidateBindCache(); void InvalidateAfterRetained();

	// Dirty flags & bound-state cache for passthrough draws (kills redundant Map/OM/RS/IA/COM binds).
	uint32_t                  m_dirtyFlags      = 0xFFFFFFFFu;
	uint8_t                   m_dirtySmpMask    = 0xFFu;
	bool                      m_boundFfpVsCbs   = false;
	bool                      m_boundFfpPsCb    = false;
	bool                      m_boundPsIsFfp    = false;
	bool                      m_boundFfpUsedLiveView = false;
	bool                      m_boundPsHudForceOpaque = false;
	bool                      m_vsFrame3dDirty       = true;
	bool                      m_vsFrameRhwDirty      = true;
	bool                      m_vsTexContentDirty    = true;
	bool                      m_prevUseLiveView      = false;
	ID3D11Buffer             *m_boundVsFrameCb       = nullptr;
	ID3D11Buffer             *m_boundVsDrawCb        = nullptr;
	ID3D11Buffer             *m_boundVsTexCb = nullptr; uint32_t m_boundVsTexRingFirst = 0xFFFFFFFFu;
	ID3D11ShaderResourceView *m_boundVsMotionSrv = nullptr;
	ID3D11InputLayout        *m_boundIl         = nullptr;
	const void               *m_cachedIlDecl    = nullptr;
	DWORD                     m_cachedIlFvf     = 0;
	const void               *m_cachedIlVs      = nullptr;
	ID3D11InputLayout        *m_cachedIl        = nullptr;
	ID3D11VertexShader       *m_boundVs         = nullptr;
	ID3D11PixelShader        *m_boundPs         = nullptr;
	D11PixelShader9          *m_boundCustomPsObj = nullptr;
	ID3D11BlendState         *m_boundBs         = nullptr;
	uint32_t                  m_boundBlendFac   = 0xFFFFFFFFu;
	ID3D11DepthStencilState  *m_boundDs         = nullptr;
	uint32_t                  m_boundStencilRef = 0xFFFFFFFFu;
	ID3D11RasterizerState    *m_boundRs         = nullptr;
	ID3D11SamplerState       *m_boundSmp[8]     = {};
	ID3D11ShaderResourceView *m_boundTex[8]     = {};
	uint8_t                   m_texIsDepth[8]   = {};
	ID3D11DepthStencilView   *m_curRoDsv        = nullptr;
	bool                      m_dsvBoundRo      = false;
	ID3D11Buffer             *m_boundVbs[4]     = {};
	UINT                      m_boundVbStr[4]   = {};
	UINT                      m_boundVbOff[4]   = {};
	ID3D11Buffer             *m_boundIb         = nullptr;
	DXGI_FORMAT               m_boundIbFmt      = DXGI_FORMAT_UNKNOWN;
	D3D11_PRIMITIVE_TOPOLOGY  m_boundTopo       = D3D11_PRIMITIVE_TOPOLOGY_UNDEFINED;
	uint32_t                  m_boundUb4Mask = 0xFFFFFFFFu, m_cachedIlUb4Mask = 0u;
	uint32_t                  m_boundVsBool     = 0xFFFFFFFFu;
	uint32_t                  m_boundPsBool     = 0xFFFFFFFFu;
	uint32_t                  m_boundPsAtState   = 0xFFFFFFFFu;
	uint32_t                  m_boundPsDepthMask = 0xFFFFFFFFu;
	bool                      m_boundVsMetaCb   = false;
	bool                      m_boundPsMetaCb   = false;
	ID3D11Buffer             *m_boundVsMetaObj  = nullptr;
	ID3D11Buffer             *m_boundPsMetaObj = nullptr, *m_boundPsFogObj = nullptr; uint32_t m_boundPsFogKey[4] = {}, m_ringPsFogKey[4] = {}, m_boundPsFogRingFirst = 0xFFFFFFFFu, m_curPsFogRingFirst = 0xFFFFFFFFu; bool m_cbPsFogKeyValid = false;
	bool                      m_boundVpValid    = false;
	D3DVIEWPORT9              m_boundVp{};
	bool                      m_boundScissorValid = false;
	RECT                      m_boundScissor{};
	bool                      m_boundDummyVb    = false;
	uint32_t                  m_boundVsRingFirst    = 0xFFFFFFFFu;
	uint32_t                  m_boundVsRingCount    = 0u;
	uint32_t                  m_boundFfpVsRingFirst = 0xFFFFFFFFu;
	uint32_t                  m_boundFfpVsRingCount = 0u;
	uint32_t                  m_boundPsRingFirst    = 0xFFFFFFFFu;
	uint32_t                  m_boundPsRingCount    = 0u;
	uint32_t                  m_curFfpVsRingFirst = 0xFFFFFFFFu, m_curFfpTexRingFirst = 0xFFFFFFFFu;
	uint32_t                  m_curFfpVsRingCount   = 0u;
	uint32_t                  m_curFfpPsRingFirst   = 0xFFFFFFFFu;
	uint32_t m_curFfpPsRingCount = 0u, m_curCustVsRingFirst = 0xFFFFFFFFu, m_curCustVsRingCount = 0u, m_curCustVsUb4Mask = 0u, m_curCustPsRingFirst = 0xFFFFFFFFu, m_curCustPsRingCount = 0u;
	ID3D11Resource           *m_curRtRes            = nullptr; // cached m_curRtv->GetResource()

	static constexpr uint32_t kCbRingMaxConsts = 2097152u; // 32 MB (131072 x 256B slices)
	struct CbReplayEntry {
		uint32_t cmdOff  = 0;
		uint32_t vsFirst = 0;
		uint32_t vsCount = 0;
		uint32_t psFirst = 0;
		uint32_t psCount = 0;
		uint32_t ub4Mask = 0, texFirst = 0xFFFFFFFFu, psFogFirst = 0xFFFFFFFFu;
	};
	void FlushShadowCbRing();
	std::vector<CbReplayEntry> m_cbReplayCache;
	std::vector<uint8_t>       m_cbRingCpu, m_upVbCpu, m_upIbCpu;
	std::vector<std::vector<uint8_t>> m_shadowCpuPool;
	size_t                     m_cbReplayCursor  = 0;
	uint32_t                   m_cbRingOff = 0, m_cbRingMaxConsts = 0, m_cbRingGpuConsts = 0, m_cbRingOverflowConsts = 0;
	bool                       m_cbRingNeedDiscard = true, m_cbReplayValid = false, m_cbRingCpuShadow = false, m_prepSkipDraw = false, m_lastPrepSkippedDraw = false, m_lastSimDirectBb = true, m_hasHudSpans = false, m_hasCopyDiscard = false;
	static constexpr uint32_t  kTexUpStgSlots = 6u; ID3D11Texture2D *m_texUpStg[kTexUpStgSlots] = {};
	uint32_t                   m_texUpStgW = 0u, m_texUpStgH = 0u, m_texUpStgCursor = 0u;
	void UploadTex2DZeroStall(const CmdUploadTex2D &c, const uint8_t *src); void ReleaseTexUploadStaging();
	static constexpr uint32_t  kMaxSmallOffSnaps = 24u;
	struct SmallOffSnapSlot { ID3D11Texture2D *tex = nullptr; ID3D11ShaderResourceView *srv = nullptr; uint32_t w = 0, h = 0; DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN; };
	struct SmallOffSnapEv   { uint32_t cmdOff = 0; ID3D11Resource *origRes = nullptr; ID3D11ShaderResourceView *snapSrv = nullptr; };
	struct SmallOffMapEnt   { ID3D11Resource *origRes = nullptr; ID3D11ShaderResourceView *snapSrv = nullptr; };
	struct DeadStretchEnt   { ID3D11Texture2D *dst = nullptr; uint32_t unusedSim = 0u; };
	SmallOffSnapSlot m_smallOffSnaps[kMaxSmallOffSnaps]{}; SmallOffSnapEv m_smallOffEvs[kMaxSmallOffSnaps]{};
	uint32_t m_smallOffEvCnt = 0u, m_smallOffSnapUsed = 0u;
	DeadStretchEnt m_deadStretch[16]{}; uint32_t m_deadStretchCnt = 0u, m_lastSeenRbCnt = 0u;
	void FinalizeSmallOffTargets(MainTargetInfo &info, ID3D11RenderTargetView *const *rtvs, const uint32_t *ws, const uint32_t *hs, uint32_t cnt, uint32_t mainW, uint32_t mainH);
	bool RecordSmallOffSnap(uint32_t cmdOff, ID3D11Resource *origRes);
	void ReleaseSmallOffSnaps();
	void AdvanceSmallOffRemap(uint32_t cmdOff, uint32_t &evCur, SmallOffMapEnt map[8], uint32_t &mapCnt);
	static ID3D11ShaderResourceView *LookupSmallOffSrv(ID3D11Resource *res, ID3D11ShaderResourceView *origSrv, const SmallOffMapEnt map[8], uint32_t mapCnt);
	void NoteDeadStretchSrvRead(ID3D11Resource *res);
	bool ShouldSkipDeadSimStretch(const MainTargetInfo &mtInfo, uint32_t cmdOff, ID3D11Texture2D *dstTex);

	uint32_t                  m_rs[256]      = {};
	uint32_t                  m_tss[4][33]   = {};
	uint32_t                  m_smp[8][16]   = {};
	ID3D11ShaderResourceView *m_tex[8]       = {};
	ID3D11Resource           *m_texRes[8]    = {};
	D3DMATRIX                 m_world{};
	D3DMATRIX                 m_view{};
	D3DMATRIX                 m_proj{};
	D3DMATRIX                 m_texMat[4]{};
	D3DMATERIAL9              m_material{};
	D3DLIGHT9                 m_lights[8]{};
	bool                      m_lightEn[8]   = {};
	D3DVIEWPORT9              m_vp{};
	RECT                      m_scissor{};
	ID3D11RenderTargetView   *m_curRtv       = nullptr;
	ID3D11DepthStencilView   *m_curDsv       = nullptr;
	ID3D11ShaderResourceView *m_curDsSrv     = nullptr;
	ID3D11Buffer             *m_streams[4]   = {};
	UINT                      m_streamOff[4] = {};
	UINT                      m_streamStr[4] = {};
	ID3D11Buffer             *m_ib           = nullptr;
	DXGI_FORMAT               m_ibFmt        = DXGI_FORMAT_R16_UINT;
	D11VertexDecl9           *m_vdecl        = nullptr;
	DWORD                     m_fvf          = 0;
	D11VertexShader9         *m_vs           = nullptr;
	D11PixelShader9          *m_ps           = nullptr;
	float                     m_vsConstF[256 * 4] = {};
	float                     m_psConstF[256 * 4] = {};
	uint32_t                  m_vsConstB          = 0;
	uint32_t                  m_psConstB          = 0;
	const D3DMATRIX          *m_replayLiveView        = nullptr;
	ID3D11RenderTargetView   *m_execMainRtv           = nullptr;
	void FillRadarCb(float &outMode, float outCenter[4], float outTrig[4]) const;
	uint32_t                  m_curPassthroughMotionId = 0;
	float                     m_subTickBackAlpha       = 0.0f;
	float                     m_replayProjScale        = 1.0f;
	float                     m_replayRadarDYaw        = 0.0f;
	float                     m_radarCx = 0.0f, m_radarCy = 0.0f, m_radarRx = 1.0f, m_radarRy = 1.0f;
	uint32_t                  m_radarMode = 0u;
	bool                      m_radarScissorActive = false, m_w2dSuppress = false;
	float                     m_passBoundSphere[4]     = {};
	uint32_t                  m_passBoundFlags         = 0;
	uint32_t                  m_curFrameSeq            = 0;
	float                     m_simFrustum[6][4]       = {};
	bool                      m_simFrustumDirty        = true;
	bool                      m_simHiZSafe             = false;
	float                     m_simHiZDCam             = 0.0f;
	float                     m_liveFrustum[6][4]      = {};
	bool                      m_liveFrustumDirty       = true;
	bool                      m_liveHiZSafe            = false;
	float                     m_liveHiZDCam            = 0.0f;

	static constexpr uint32_t kGpuProfSlots    = 3u;
	static constexpr uint32_t kGpuProfMaxSpans = 256u;
	struct GpuProfSlot {
		ID3D11Query *disjoint = nullptr;
		ID3D11Query *ts[kGpuProfMaxSpans + 1u] = {};
		uint8_t      bucket[kGpuProfMaxSpans]  = {};
		uint32_t     spanCount = 0;
		uint32_t     pollAge   = 0;
		bool         issued    = false;
	};
	GpuProfSlot               m_gpuProf[kGpuProfSlots]{};
	uint32_t                  m_gpuProfWrite     = 0;
	uint32_t                  m_gpuProfTick      = 0;
	bool                      m_gpuProfActive    = false;
	uint8_t                   m_gpuProfCurBucket = 5u;
	std::atomic<float>        m_gpuProfMs[5]{};
	bool                      m_inReplayExec     = false;
	uint32_t                  m_curRepMapCnt     = 0u;
	uint32_t                  m_curRepExtraDraws = 0u;
	uint32_t                  m_repDiagCounter   = 0u;
	std::atomic<uint32_t>     m_repDiagDrawCalls{ 0u };
	std::atomic<uint32_t>     m_repDiagMapCalls{ 0u };
	std::atomic<uint32_t>     m_repDiagHudSaved{ 0u };
	std::atomic<uint32_t>     m_repDiagFlags{ 0u };

	// Per-Sim-frame replay caches & buffer snapshot helpers (d3d11_buf_snapshot.cpp):
	static bool       IsBufShadowRangeValid(const DynBufReplayInfo &info, uint64_t reqStart, uint64_t reqEnd);
	void              HandleUploadBuffer(const FrameCmdBuffer &buf, const CmdUploadBuffer &c, bool isReplay,
	                                     bool keepReplay, bool profExec, uint64_t &qUpBuf, uint32_t &cUpBuf);
	void              FlushSkippedSimVbUpload(DynBufReplayInfo &info, const FrameCmdBuffer &buf);
	bool              EnsureBufSnapshotSlice(DynBufReplayInfo &info, bool isIb, uint32_t reqStart, uint32_t reqEnd,
	                                         uint32_t alignBytes, DXGI_FORMAT ibFmt, uint32_t &outUnitOff);
	void              PreUploadUnsafeSingleGenBufs(const FrameCmdBuffer &buf);
	ID3D11Buffer     *GetStretchBlitCb(const CmdStretchRect &c);
	void              FlushSimDynPrimBatch(uint32_t &passDrawCnt);
	bool              TryPromoteSimDrawPrim(const FrameCmdBuffer &buf, uint32_t cmdOff, const CmdDrawPrim &c,
	                                        ID3D11RenderTargetView *mainRtv, bool replayExecutes, bool dumping, uint32_t &passDrawCnt);
	bool              TryPromoteSimDrawPrimGeneral(const FrameCmdBuffer &buf, uint32_t cmdOff, const CmdDrawPrim &c,
	                                               bool replayExecutes, bool dumping, uint32_t &passDrawCnt);
	bool              TryPromoteIndexedFanVb(const FrameCmdBuffer &buf, const CmdDrawIndexed &c,
	                                         bool replayExecutes, uint32_t &outBaseV, uint32_t &outStride);
	void              UploadIndexedFanIndices(const uint8_t *iSrc, uint32_t tris, DXGI_FORMAT fmt, uint32_t &outStartI, uint32_t rebaseSub = 0u);
	bool              TryPromoteDynIndexedDraw(const FrameCmdBuffer &buf, uint32_t cmdOff, const CmdDrawIndexed &c,
	                                           bool replayExecutes, DynIdxSpan &outSpan);
	bool               FindUpSpan(uint32_t off, uint32_t &outV, uint32_t &outI, uint32_t *outTileMask = nullptr,
	                              uint32_t *outTagBase = nullptr, uint8_t *outUseUpVb = nullptr, uint32_t *outVbStride = nullptr);
	bool               PrepareW2dTag(uint32_t primCnt, bool isVOnly, bool dumpRej, bool &outIsRhw, bool &outScissor, D3DMATRIX &outWvp) const;
	void               TryTagW2dIndexed(const uint8_t *vData, uint32_t vBytes, uint32_t stride, const uint8_t *iData, uint32_t iBytes, DXGI_FORMAT iFmt, D3DPRIMITIVETYPE pt, uint32_t primCnt, int32_t baseV, uint32_t minV, uint32_t numV, uint32_t startI, uint32_t &outTagBase);
	void               TryTagW2dVertsOnly(const uint8_t *vData, uint32_t vBytes, uint32_t stride, uint32_t numV, uint32_t primCnt, uint32_t &outTagBase);
	void               TryTagW2dNonIndexed(const uint8_t *vData, uint32_t vBytes, uint32_t stride, D3DPRIMITIVETYPE pt, uint32_t primCnt, uint32_t startV, uint32_t &outTagBase);
	void               BindW2dTagVb(uint32_t tagBaseIdx); void UnbindW2dTagVb();
	const DynPrimSpan *FindDynPrimSpan(uint32_t off);
	const DynIdxSpan  *FindDynIdxSpan(uint32_t cmdOff);
	void              BindPromotedIndexedIa(const DynIdxSpan &span, D3D11_PRIMITIVE_TOPOLOGY topo);
	void              MarkStreamsNotPromoted(const FrameCmdBuffer &buf, bool replayExecutes);
	void              MarkIndexedBuffersNotPromoted(const FrameCmdBuffer &buf, const CmdDrawIndexed &c, bool replayExecutes);
	static uint32_t   PrimToVertCountHelper(D3DPRIMITIVETYPE pt, uint32_t n);
	std::vector<DynBufReplayInfo> m_dynBufStats;
	std::vector<UpDrawSpan>       m_upCache;
	std::vector<DynPrimSpan>      m_dynPrimCache;
	std::vector<DynIdxSpan>       m_dynIdxCache;
	std::vector<uint8_t>          m_simBatchCpu;
	size_t                        m_upReplayCursor      = 0;
	size_t                        m_dynPrimReplayCursor = 0;
	size_t                        m_dynIdxReplayCursor  = 0;
	size_t                        m_lastCoalesceIdx     = SIZE_MAX;
	bool m_canCoalesceDynPrim = false, m_simBatchActive = false, m_simBatchW2dOk = false, m_simBatchW2dRhw = false, m_simBatchW2dSc = false;
	RECT m_simBatchW2dScRect{}; D3DMATRIX m_simBatchW2dWvp{};
	uint32_t m_simBatchStride = 0, m_simBatchVerts = 0;
	DynPrimStateKey               m_simBatchKey{};
	uint32_t                      m_nonRhwStateEpoch    = 1u;
	bool                          m_upCacheValid = false, m_upVbNeedDiscard = true, m_upIbNeedDiscard = true;
	bool                          m_preserveReplayActive = false;
	bool                          m_needBindReset        = false;
	MainTargetInfo                m_cachedMtInfo{};
	uint64_t                      m_cachedMtSeq         = UINT64_MAX;
	ID3D11RenderTargetView       *m_cachedMtRtv         = nullptr;

	// Multi-slot VsFrameCB & PassMotionCB descriptors + Native ID3D11CommandList Replay Cache
	struct VsFrameSlotDesc {
		bool         isRhw       = false;
		bool         useLiveView = false;
		bool         radarActive = false;
		D3DVIEWPORT9 vp{};
		float        radarCx = 0.0f, radarCy = 0.0f, radarRx = 1.0f, radarRy = 1.0f;
		D3DMATRIX    rawView{};
		D3DMATRIX    rawProj{};
		uint32_t     ambient = 0u, fogStart = 0u, fogEnd = 0u, fogDensity = 0u;
		bool         lightEn[8]{};
		D3DLIGHT9    lights[8]{};
		float        uploadedRadarDYaw = -999.0f;
		uint32_t     uploadedRepGen    = 0u;
		D3DMATRIX    uploadedLiveView{};
		float        uploadedProjScale = -1.0f, uploadedBackAlpha = -999.0f, uploadedLocalAim[4] = {};
		bool         hasUploadedLive   = false;
		uint64_t     keyHash           = 0u;
	};
	struct PassMotionSlotDesc {
		D3DMATRIX rawWorld{}; FfpVsDrawCB baseDcb{}; float simCamPos[3]{}; uint32_t motionId = 0u; uint8_t kind = 0u;
	};
	ID3D11DeviceContext      *m_defCtx                = nullptr;
	ID3D11DeviceContext1     *m_defCtx1               = nullptr;
	ID3D11CommandList        *m_replayCl              = nullptr;
	bool m_driverCmdLists = false, m_recordingReplayCl = false, m_clAbort = false, m_clHasTrans = false;
	const char *m_clAbortReason = nullptr; void AbortReplayCl(const char *r) { m_clAbort = true; if (!m_clAbortReason) m_clAbortReason = r; }
	bool m_clHasRadar = false, m_clRadarRotated = false, m_clUsesWorldText = false, m_clUsesHbao = false;
	bool m_clWtLiveView = false, m_clRecordedWithLiveView = false, m_clRecordedWithLivePose = false, m_replayClHudCached = false, m_clCulledAnyPass = false;
	uint8_t m_replayClCfFolded = 0u, m_anisoTier = 2u;
	float                     m_clTransCamPos[3]      = {};
	D3DMATRIX                 m_clGuardView{};
	float                     m_clGuardCamPos[3]      = {};
	float                     m_clRecordProjScale = 1.0f, m_replayClCfK[3] = {};
	D3DMATRIX                 m_clWtProj{}, m_clWtFallbackView{};
	uint32_t                  m_clWtVpW = 0u, m_clWtVpH = 0u, m_clHbaoQuality = 0u;
	uint32_t                  m_replayClSeq = 0u, m_replayClFailedSeq = 0u, m_replayClSeqTracked = 0u;
	uint32_t                  m_replayClSeqCount = 0u, m_replayClPoolEpoch = 0u;
	uint32_t                  m_replayClDrawCalls = 0u, m_replayClHudSaved = 0u;
	ID3D11RenderTargetView   *m_replayClRtv = nullptr;
	bool                      m_replayClDirectBb = false, m_replayClUsedMsaa2d = false, m_replayClOverwritesMain = true, m_replayClReusesOffRt = false, m_replayClBindsMain = false, m_curRtIsMsaa = false;
	VsFrameSlotDesc           m_clVsFrameSlots[128]{};
	uint32_t                  m_clVsFrameSlotCount = 0u, m_clPassMotionSlotCount = 0u;
	PassMotionSlotDesc        m_clPassMotionSlots[1024]{};
	VsFrameSlotDesc           m_repVsFrameSlots[128]{};
	uint32_t                  m_repVsFrameSlotCount = 0u, m_repVsFrameSeq = 0u, m_repFrameGen = 0u, m_lastRepVsFrameGen = 0u;
	ID3D11Buffer             *m_lastRepVsFrameCb = nullptr;
	bool                      m_lastRepVsFrameIsRhw = false, m_lastRepVsFrameUseLive = false, m_lastRepVsFrameValid = false, m_cachedSimCamValid = false;
	float                     m_cachedSimCamPos[3] = {};

	std::unordered_map<uint64_t, ID3D11BlendState *>        m_blendCache;
	std::unordered_map<uint64_t, ID3D11DepthStencilState *> m_dsCache;
	std::unordered_map<uint64_t, ID3D11RasterizerState *>   m_rastCache;
	std::unordered_map<uint64_t, ID3D11SamplerState *>      m_smpCache;
	std::unordered_map<uint64_t, ID3D11InputLayout *>       m_ilCache;
	std::unordered_map<uint64_t, ID3D11Buffer *>            m_metaCbCache;
	std::unordered_map<uint64_t, ID3D11Buffer *>            m_stretchCbCache;
	uint64_t                 m_lastBsKey = UINT64_MAX; ID3D11BlendState        *m_lastBsObj = nullptr;
	uint64_t                 m_lastDsKey = UINT64_MAX; ID3D11DepthStencilState *m_lastDsObj = nullptr;
	uint64_t                 m_lastRsKey = UINT64_MAX; ID3D11RasterizerState   *m_lastRsObj = nullptr;
	uint64_t                 m_lastSmpKey[8] = { UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX,
	                                             UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX };
	ID3D11SamplerState      *m_lastSmpObj[8] = {};
};

} // namespace mc::gfx
