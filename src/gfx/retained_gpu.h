// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include "retained_shaders.h"
#include "tex_array_pool.h"

#include <d3d9.h>
#include <d3d11.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unordered_map>
#include <vector>

namespace mc::gfx {

// 32-byte canonical rigid vertex shared by all static world & SA-MP object meshes.
struct CanonicalRigidVertex {
	float    pos[3];
	uint32_t packedNormal; // snorm10_10_10_2
	uint32_t dayCol;       // RGBA8
	uint32_t nightCol;     // RGBA8
	float    uv0[2];       // full fp32 UV (zero quantization streaks on large-UV GTA:SA roads/railroads)
};
static_assert(sizeof(CanonicalRigidVertex) == 32, "CanonicalRigidVertex must be 32 bytes");

// 40-byte canonical skinned vertex supporting variable-length (1..256) ped bone palettes.
struct CanonicalSkinnedVertex {
	CanonicalRigidVertex base;
	uint32_t             packedWeights; // unorm8x4
	uint32_t             packedBones;   // uint8x4
};
static_assert(sizeof(CanonicalSkinnedVertex) == 40, "CanonicalSkinnedVertex must be 40 bytes");

struct WorldIm3DVertex {
	float    posW[3];
	uint32_t bgra;     // D3DCOLOR
	float    u, v;
	float    zBias;    // shadow/decal clip-Z bias, OR world-space billboard radius when flags & 64u
	uint32_t motionId; // 0 = static, >=1 index into GpuMotionDelta table (car headlights/shadows/coronas)
};
static_assert(sizeof(WorldIm3DVertex) == 32, "WorldIm3DVertex must be 32 bytes");

struct SkinnedDrawSubmit {
	float                     boundSphere[4]; // xyz=world center, w=conservative radius
	uint32_t                  indexStart;
	uint32_t                  indexCount;
	uint32_t                  baseVertex;
	uint32_t                  boneOffset;     // start bone index into batch bone palette (x3 float4s)
	uint32_t                  prevBoneOffset; // previous Sim tick bone index (== boneOffset if first frame/snapped)
	uint32_t                  matColor;   // RGBA8
	uint32_t                  flags;      // bit0=tex, bit2=lit, bit3=alphaTest, bit4=fog
	float                     alphaRef;
	ID3D11Texture2D          *srcTex;
	ID3D11ShaderResourceView *srcSrv;
	uint64_t                  texKey;
	uint32_t                  texRev;
	float                     ambientRgb[3];
	float                     sunColorRgb[3];
	float                     sunDir[3];
	uint8_t                   alphaBlend;
	uint8_t                   zWrite;
	uint8_t                   cullMode;  // 0=CCW, 1=NONE, 2=CW
	uint8_t                   texValidMips;
	uint32_t                  motionId;  // 0 = static/none, >=1 index into GpuMotionDelta table
};

struct Im3DDrawSubmit {
	uint32_t                  startIndex;
	uint32_t                  indexCount;
	ID3D11ShaderResourceView *srv;
	uint32_t                  flags;      // bit0=tex, bit3=alphaTest, bit4=fog
	float                     alphaRef;
	uint8_t                   zEnable;
	uint8_t                   zWrite;
	uint8_t                   zFunc;     // D3DCMPFUNC (0 = default LESSEQUAL)
	uint8_t                   alphaBlend;
	uint8_t                   srcBlend;
	uint8_t                   dstBlend;
	uint8_t                   cullMode;  // 0=CCW, 1=NONE, 2=CW
	uint8_t                   pad;
};

enum class RetainedPass : uint8_t {
	SolidOpaque  = 0,
	AlphaCutout  = 1,
	Transparent  = 2,
};

struct RetainedDrawSubmit {
	float                     worldRow0[4];   // xyz=row0, w=tx
	float                     worldRow1[4];   // xyz=row1, w=ty
	float                     worldRow2[4];   // xyz=row2, w=tz
	float                     boundSphere[4]; // xyz=world center, w=radius
	uint32_t                  indexStart;
	uint32_t                  indexCount;
	uint32_t                  baseVertex;
	uint32_t                  matColor;       // RGBA8
	uint32_t                  flags;          // bit0=tex, bit1=hasDN, bit2=lit, bit3=alphaTest, bit4=fog
	float                     alphaRef;       // 0..1
	uint32_t                  sortOrder;
	uint32_t                  persistSlot;
	ID3D11Texture2D          *srcTex;         // retained by FrameCmdBuffer
	ID3D11ShaderResourceView *srcSrv;         // fallback for non-arrayable/RT textures
	uint64_t                  texKey;
	uint32_t                  texRev;
	RetainedPass              pass;
	uint8_t                   cullMode;  // 0=CCW, 1=NONE, 2=CW
	uint8_t                   texValidMips;
	uint8_t                   pad;
	uint32_t                  motionId;  // 0 = static/none, >=1 index into GpuMotionDelta table
	ID3D11ShaderResourceView *envSrv;    // Optional EnvMap1 SRV (nullptr for non-envmap draws)
	uint32_t                  envScaleUv;   // half2(sx, sy)
	uint32_t                  envOffUv;     // half2(u, v)
	uint32_t                  envSpecPack;  // envFactor8 | specCol8<<8 | f16(specPow)<<16
	uint32_t                  surfPropPack; // half2(surfDiff, surfAmb)
	uint32_t                  packedLight;  // rgba8 * 2.0f: rgb=ambient, a=sunScale (when flags & 262144u)
};

// Zero-memset POD draw buffer for FrameCmdBuffer (avoids 176B zero-init per draw on SimThread).
struct RetainedDrawPool {
	RetainedDrawSubmit *ptr = nullptr;
	uint32_t            cnt = 0u;
	uint32_t            cap = 0u;

	~RetainedDrawPool() { free(ptr); }
	RetainedDrawPool() = default;
	RetainedDrawPool(const RetainedDrawPool &) = delete;
	RetainedDrawPool &operator=(const RetainedDrawPool &) = delete;

	void Reserve(uint32_t n)
	{
		if (n <= cap) return;
		uint32_t nc = cap ? cap : 4096u;
		while (nc < n) nc *= 2u;
		if (auto *m = static_cast<RetainedDrawSubmit *>(realloc(ptr, static_cast<size_t>(nc) * sizeof(RetainedDrawSubmit)))) {
			ptr = m; cap = nc;
		}
	}
	RetainedDrawSubmit &PushUninitialized()
	{
		if (cnt >= cap) Reserve(cnt + 1u);
		return ptr[cnt++];
	}
	void AppendRaw(const RetainedDrawSubmit *src, uint32_t n)
	{
		if (!src || n == 0u) return;
		if (cnt + n > cap) Reserve(cnt + n);
		if (cnt + n <= cap) { memcpy(ptr + cnt, src, static_cast<size_t>(n) * sizeof(RetainedDrawSubmit)); cnt += n; }
	}
	void                       clear() { cnt = 0u; }
	void                       resize(uint32_t n) { if (n <= cap) cnt = n; }
	uint32_t                   size() const { return cnt; }
	RetainedDrawSubmit        *data() { return ptr; }
	const RetainedDrawSubmit  *data() const { return ptr; }
};

struct alignas(16) GpuMotionDelta {
	float pivot[4];       // xyz = currRootPos (world pivot), w = maxDisp (cull radius pad)
	float negDeltaPos[4]; // xyz = prevRootPos - currRootPos, w = 0
	float backQuat[4];    // xyzw = unit quat rotating currOrient -> prevOrient (w >= 0 shortest arc)
};
static_assert(sizeof(GpuMotionDelta) == 48, "GpuMotionDelta must be 48 bytes");

struct RetainedFrameEnv {
	D3DMATRIX view;
	D3DMATRIX proj;
	float     camPos[3];
	float     dnBalance;
	float     sunDir[3];
	float     sunColor[3];
	float     ambientColor[3];
	float     fogColor[3];
	float     fogStart;
	float     fogEnd;
	uint32_t  rtWidth;
	uint32_t  rtHeight;
};

// [RenderThread] GPU-driven Retained Scene renderer:
// Mega-VB/IB + Texture2DArray pools + 7-level CS 5.0 2-Phase Hi-Z + DrawIndexedInstancedIndirect + LDS Bitonic Sort.
class RetainedGpuRenderer {
public:
	static constexpr uint32_t kMegaVbMaxVerts      = 3u * 1024u * 1024u; // 96 MB VRAM (zero CPU VA)
	static constexpr uint32_t kMegaIbMaxIndices    = 12u * 1024u * 1024u;// 48 MB VRAM (zero CPU VA)
	static constexpr uint32_t kSkinVbMaxVerts      = 650u * 1024u;      // 26 MB VRAM (handles high-poly custom skins)
	static constexpr uint32_t kSkinIbMaxIndices    = 2u * 1024u * 1024u; // 8 MB
	static constexpr uint32_t kRingCount           = 6u;                // Strictly > swapchain buffers (0 Intel/AMD/NV in-flight UpdateSubresource races)
	static constexpr uint32_t kMaxBoneFloat4s      = 65536u;            // curr+prev bone palettes x6 ring = 6 MB VRAM
	static constexpr uint32_t kIm3DVbMaxVerts      = 131072u;           // 3.5 MB streaming NO_OVERWRITE ring
	static constexpr uint32_t kIm3DIbMaxIndices    = 262144u;           // 1.0 MB streaming NO_OVERWRITE ring
	static constexpr uint32_t kMaxDrawsPerBatch    = 32768u;
	static constexpr uint32_t kFrameMaxDraws       = 65536u;            // Discrete GPU frame arena (handles 3,000+ cars)
	static constexpr uint32_t kFrameMaxDrawsVirt   = 16384u;            // Virtual/low-VRAM GPU cap
	static constexpr uint32_t kFrameMaxInitArgs    = 8192u;             // 160 KB x3 ring = 480 KB VRAM
	static constexpr uint32_t kMaxGroups           = 8192u;
	static constexpr uint32_t kMaxSuperBuckets     = 2048u;             // 32 KB indirect args across all batches/passes
	static constexpr uint32_t kMaxMergedRefs       = 4u * 1024u * 1024u;// 32 MB GPU-local uint2(absVert, drawIdx)
	static constexpr uint32_t kPersistSlots        = 65536u;
	static constexpr uint32_t kHiZMips             = 7u;
	static constexpr uint32_t kMaxMotionEntities   = 2048u;
	static constexpr uint32_t kFrameCbSlots        = 128u;
	uint32_t FrameMaxDraws() const { return m_useDefaultSrvRing ? kFrameMaxDrawsVirt : kFrameMaxDraws; }

	struct CpuHiZSnapshot {
		bool      valid       = false;
		uint32_t  frameSeq    = 0;
		uint32_t  w = 0, h = 0;
		uint32_t  w1 = 0, h1 = 0;
		uint32_t  w2 = 0, h2 = 0;
		uint32_t  rtW = 0, rtH = 0;
		D3DMATRIX view{};
		D3DMATRIX proj{};
		float     camPos[3]   = {};
		float     camRight[3] = {};
		float     camFwd[3]   = {};
		float     mip0[64 * 64] = {};
		float     mip1[32 * 32] = {};
		float     mip2[16 * 16] = {};
	};
	const CpuHiZSnapshot &GetCpuHiZ() const { return m_cpuHiZ; }

	bool Init(ID3D11Device *dev, ID3D11DeviceContext *ctx, bool isVirtualGpu = false, bool isLowEndIgpu = false);
	void SetMipGenPipeline(ID3D11VertexShader *vs, ID3D11PixelShader *ps, ID3D11SamplerState *smp, ID3D11BlendState *bs, ID3D11DepthStencilState *ds, ID3D11RasterizerState *rs) { m_texPool.SetMipGenPipeline(vs, ps, smp, bs, ds, rs); }
	void Shutdown();
	void SetContext(ID3D11DeviceContext *ctx) { m_ctx = ctx; }
	void SetNextBatchRawEnv(const RetainedFrameEnv &rawEnv, bool useLiveView);
	void BeginReplayClRecord();
	bool EndReplayClRecord(bool &outHasTrans, float outTransCamPos[3]);
	const char *LastClAbortReason() const { return m_clAbortReason; }
	void UpdateReplayClFrameCbs(ID3D11DeviceContext *immCtx, const D3DMATRIX *liveViewOverride,
	                            float projScale, float subTickBackAlpha, bool firstUpload,
	                            uint32_t frameSeq = 0u, uint32_t *outMaps = nullptr);
	void SetAnisoTier(uint8_t tier) { m_anisoTier = tier; }
	void SetPrepSkipDraw(bool en) { m_prepSkipDraw = en; }
	void FlushPrepSkipUploads();
	void SetReplayCfMul(float r, float g, float b) { m_cfMul[0] = r; m_cfMul[1] = g; m_cfMul[2] = b; }
	uint32_t PoolEpoch() const { return m_texPool.Epoch(); }
	bool IsReplayViewInWideGuard(const D3DMATRIX &liveView, float projScale) const;

	void UploadMeshVerts(uint32_t baseVert, const CanonicalRigidVertex *verts, uint32_t vertCount);
	void UploadMeshIndices(uint32_t startIdx, const uint32_t *indices, uint32_t indexCount);
	void UploadSkinnedVerts(uint32_t baseVert, const CanonicalSkinnedVertex *verts, uint32_t vertCount);
	void UploadSkinnedIndices(uint32_t startIdx, const uint32_t *indices, uint32_t indexCount);
	void UploadMotionDeltas(const GpuMotionDelta *deltas, uint32_t count);
	void ApplyLiveLocalMotionOverrides(ID3D11DeviceContext *ctxOverride = nullptr, uint32_t frameSeqOverride = 0u);
	bool GetMotionDelta(uint32_t motionId, GpuMotionDelta &out) const;
	ID3D11ShaderResourceView *MotionDeltaSrv() const { return m_motionSrv[m_ringIdx]; }
	uint32_t MotionDeltaCount() const { return static_cast<uint32_t>(m_motionCpuCache.size()); }
	void EvictTexture(uint64_t texKey);
	void TrimPools();
	void DeferEvictTexture(uint64_t texKey) { m_deferredEvicts.push_back(texKey); }
	void DeferTrimPools() { m_deferredTrim = true; }
	void BeginFrame(uint32_t frameSeq, bool isReplay, float subTickAlpha = 1.0f, bool hasLiveView = false);
	void InvalidateCache();
	void InvalidateHiZ() { m_hiZValid = false; m_hiZBuiltThisFrame = false; m_hiZDepthSrv = nullptr; }
	void SetRtIsMsaa(bool v) { m_rtIsMsaa = v; }

	void ExecuteBatch(const RetainedFrameEnv &env, const RetainedDrawSubmit *items, uint32_t count,
	                  ID3D11RenderTargetView *curRtv, ID3D11DepthStencilView *curDsv,
	                  ID3D11ShaderResourceView *depthSrv, bool isReplay, uint32_t cmdOff);
	void ExecuteSkinnedBatch(const RetainedFrameEnv &env, const SkinnedDrawSubmit *items, uint32_t count,
	                         const float *boneFloat4s, uint32_t float4Count, bool isReplay, uint32_t cmdOff);
	void ExecuteIm3DBatch(const RetainedFrameEnv &env, const WorldIm3DVertex *verts, uint32_t vertCount,
	                      const uint32_t *indices, uint32_t indexCount,
	                      const Im3DDrawSubmit *draws, uint32_t drawCount, bool isReplay, uint32_t cmdOff);

	uint32_t LastDrawCalls() const { return m_lastDrawCalls; }
	uint32_t LastSubmitted() const { return m_lastSubmitted; }
	uint32_t FrameDrawCalls() const { return m_frameDrawCalls; }
	uint32_t FrameMapCalls() const { return m_frameMapCalls; }

private:
	struct alignas(16) GpuDrawItem {
		float    worldRow0[4];
		float    worldRow1[4];
		float    worldRow2[4];
		float    boundSphere[4];
		uint32_t groupId;
		uint32_t groupBase;
		uint32_t texSlice;
		uint32_t matColor;
		uint32_t flags;
		float    alphaRef;
		uint32_t sortOrder;
		uint32_t persistSlot;
		uint32_t indexStart;
		uint32_t indexCount;
		uint32_t baseVertex;
		uint32_t motionId;
		uint32_t envPack[4]; // x=f16(sx,sy), y=f16(u,v), z=envF8|spec8<<8|f16(pow)<<16, w=f16(diff,amb)
	};
	static_assert(sizeof(GpuDrawItem) == 128, "GpuDrawItem must be 128 bytes");

	struct FrameCB {
		D3DMATRIX mViewProj;
		D3DMATRIX mView;
		float     frustumPlanes[6][4];
		float     camPosDn[4];
		float     sunDirFlags[4];
		float     sunColor[4];
		float     ambientColor[4];
		float     fogColor[4];
		float     fogParams[4];
		uint32_t  counts[4];
		float     motionParams[4]; // x = subTickBackAlpha (1 - alpha), yzw = ColourFilter rgb mul
		float     localAimRot[4];  // xy = local player root pivot, z = sin(aimDYaw), w = cos(aimDYaw)
	};
	static_assert((sizeof(FrameCB) % 16u) == 0u, "FrameCB must be 16-byte multiple");

	struct alignas(16) RetainedCsCB {
		uint32_t csCounts[4];
		float    csParams[4];
		float    csDims[4];
	};
	static_assert(sizeof(RetainedCsCB) == 48, "RetainedCsCB must be 48 bytes");

	struct SbChunk {
		float    boundSphere[4];
		uint32_t startVertex;
		uint32_t vertexCount;
		uint16_t sbIdx;
		uint16_t pad;
	};

	struct IndirectArgs {
		uint32_t indexCount;
		uint32_t instanceCount;
		uint32_t startIndex;
		int32_t  baseVertex;
		uint32_t startInstance;
	};

	struct MeshGroup {
		uint32_t                  indexStart;
		uint32_t                  indexCount;
		uint32_t                  baseVertex;
		uint16_t                  bucketId;
		uint8_t                   cullNone;
		uint8_t                   carShader;
		ID3D11ShaderResourceView *singleSrv; // valid only when bucketId == kInvalidBucket
		ID3D11ShaderResourceView *envSrv;    // optional EnvMap1 SRV
		uint32_t                  firstSlot;
		uint32_t                  capacity;
		float                     groupSphere[4]; // conservative enclosing world sphere for CPU frustum pre-cull
	};

	struct TransDrawRef {
		float                     boundSphere[4];
		uint32_t                  indexStart;
		uint32_t                  indexCount;
		uint32_t                  baseVertex;
		uint32_t                  sortOrder;
		uint16_t                  bucketId;
		uint8_t                   cullMode;
		uint8_t                   carShader;
		ID3D11ShaderResourceView *singleSrv;
		ID3D11ShaderResourceView *envSrv;
	};

	struct SbIndirectArgs {
		uint32_t vertexCount;
		uint32_t instanceCount;
		uint32_t startVertex;
		uint32_t startInstance;
	};

	struct SuperBucket {
		uint16_t                  bucketId;
		uint8_t                   cullMode;
		uint8_t                   carShader;
		ID3D11ShaderResourceView *singleSrv;
		ID3D11ShaderResourceView *envSrv;
		uint32_t                  mergedBase;
		uint32_t                  indexCap;
	};

	struct RigidBindState {
		ID3D11VertexShader       *curVs       = nullptr;
		ID3D11PixelShader        *curPs       = nullptr;
		ID3D11BlendState         *curBs       = nullptr;
		ID3D11DepthStencilState  *curDs       = nullptr;
		ID3D11SamplerState       *curSmp      = nullptr;
		ID3D11ShaderResourceView *curSingle   = reinterpret_cast<ID3D11ShaderResourceView *>(1);
		ID3D11ShaderResourceView *curEnv      = reinterpret_cast<ID3D11ShaderResourceView *>(1);
		uint16_t                  curBucket   = 0xFFFEu;
		uint8_t                   curCull     = 0xFFu;
		bool                      curIsSingle = false;
	};

	struct CompiledRigidBatch {
		uint32_t                  cmdOff          = 0;
		uint32_t                  drawBase[3]     = {};
		uint32_t                  drawCount[3]    = {};
		uint32_t                  argsBase[2]     = {};
		std::vector<MeshGroup>    groups[2];
		std::vector<TransDrawRef> transRefs;
		std::vector<uint32_t>     transOrder;
		float                     lastSortCam[3]  = {};
		bool                      hasSortCam      = false;
		// GPU Super-Bucket Mega-Draw state (collapses ~900 indirect draws into ~8-14 DrawInstancedIndirect calls)
		bool                      useSuperBuckets  = false;
		bool                      useDirectPass[2] = {};
		std::vector<TransDrawRef> directRefs[2];
		std::vector<SuperBucket>  superBuckets[3];
		std::vector<SbChunk>      sbCutChunks;
		std::vector<SbChunk>      sbTransChunks;
		uint32_t                  sbTotalIdx[3]     = {};
		uint32_t                  sbArgBaseP0       = 0;
		uint32_t                  sbArgBaseP1       = 0;
		uint32_t                  sbMergedBaseP0    = 0;
		uint32_t                  sbMergedBaseCut   = 0;
		uint32_t                  sbMergedBaseTrans = 0;
		bool                      sbSimValid        = false;
		bool                      sbHiZBaked        = false;
		bool                      sbCutStatic       = false;
		bool                      sbTransStatic     = false;
		D3DMATRIX                 sbCullView{};
		D3DMATRIX                 sbCullProj{};
		float                     sbCullCamPos[3] = {};
		float                     sbRawProj11     = 0.0f;
		float                     sbWideScale     = 0.68f;
	};

	struct SkinnedSortRec {
		uint32_t                  srcIdx;
		uint32_t                  indexStart;
		uint32_t                  indexCount;
		uint32_t                  baseVertex;
		uint16_t                  bucketId;
		uint16_t                  texSlice;
		uint8_t                   alphaBlend;
		uint8_t                   zWrite;
		uint8_t                   cullMode;
		uint8_t                   hasAlphaTest;
		uint8_t                   isLocalPed;
		ID3D11ShaderResourceView *singleSrv; // nullptr when bucketId != kInvalidBucket
	};

	struct SkinnedInstRun {
		float                     boundSphere[4]; // enclosing world sphere across instances in run
		uint32_t                  indexStart;
		uint32_t                  indexCount;
		uint32_t                  baseVertex;
		uint32_t                  startInstance;
		uint32_t                  instanceCount;
		uint16_t                  bucketId;
		uint8_t                   alphaBlend;
		uint8_t                   zWrite;
		uint8_t                   cullMode;
		uint8_t                   hasAlphaTest;
		uint8_t                   isLocalPed;
		uint8_t                   pad[1];
		ID3D11ShaderResourceView *singleSrv;
		GpuDrawItem               localDraw;
	};

	struct CompiledSkinnedBatch {
		uint32_t                    cmdOff = 0;
		std::vector<SkinnedInstRun> runs;
	};

	struct Im3DMergedRun {
		uint32_t                  startIndex;
		uint32_t                  indexCount;
		uint32_t                  flags;
		float                     alphaRef;
		ID3D11BlendState         *bs;
		ID3D11DepthStencilState  *ds;
		ID3D11RasterizerState    *rs;
		ID3D11ShaderResourceView *srv;
	};

	struct CompiledIm3DBatch {
		uint32_t                   cmdOff   = 0;
		uint32_t                   baseVert = 0;
		uint32_t                   baseIdx  = 0;
		uint32_t                   drawBase = 0;
		std::vector<Im3DMergedRun> runs;
	};

	bool InitSkinnedAndIm3DResources();
	void ShutdownSkinnedAndIm3DResources();
	void UploadDrawItems(uint32_t drawBase, const GpuDrawItem *src, uint32_t count);
	void UploadInitArgs(uint32_t argsBase, const IndirectArgs *src, uint32_t count);
	void UploadSbInitArgs(uint32_t sbBase, const SbIndirectArgs *src, uint32_t count);
	bool InitMegaDrawResources();
	void ShutdownMegaDrawResources();
	bool InitMotionResources();
	void ShutdownMotionResources();
	void EnsureFrameCbUploaded(const RetainedFrameEnv &env, FrameCB &outCb, bool wideGpuFrustum = false);
	void UploadCsCb(const RetainedCsCB &csCb);
	bool IsCpuHiZUsableFor(const RetainedFrameEnv &env, float &outDCam) const;
	bool TestCpuHiZSphereCut(const float sph[4], float dCam) const;
	bool BuildCutoutStaticChunks(CompiledRigidBatch &b, const RetainedFrameEnv &env,
	                             uint32_t maxAvailRefs, uint32_t &outCutTotalIdx);
	static void SortCutoutBackToFront(std::vector<TransDrawRef> &refs, const float camPos[3]);
	bool BuildTransStaticChunks(CompiledRigidBatch &b, const RetainedFrameEnv &env,
	                            uint32_t maxAvailRefs, uint32_t &outTransTotalIdx);
	void DrawStaticSuperBuckets(const FrameCB &baseCb, const std::vector<SbChunk> &chunks,
	                            const std::vector<SuperBucket> &sbs,
	                            ID3D11BlendState *bs, ID3D11DepthStencilState *ds,
	                            bool opaqueEarlyZ, RigidBindState &st, bool bindPipeline);
	bool TryCompileSuperBuckets(CompiledRigidBatch &b, const RetainedDrawSubmit *items, uint32_t count,
	                            bool canCache, const RetainedFrameEnv &env);
	void RunSuperBucketCullAndDraw(uint32_t phase, uint32_t drawBase, uint32_t drawCount,
	                               uint32_t sbArgBase, uint32_t p0ArgBase, uint32_t mergedPassBase,
	                               const std::vector<SuperBucket> &sbs,
	                               ID3D11BlendState *bs, ID3D11DepthStencilState *ds,
	                               bool useHiZ, bool opaqueEarlyZ, bool snapStats, uint32_t snapSlot);
	void MergeSuperBucketP1IntoP0(uint32_t sbArgBaseP0, uint32_t sbArgBaseP1, uint32_t nSb);
	void DrawSuperBucketsOnly(const std::vector<SuperBucket> &sbs, uint32_t sbArgBase,
	                          ID3D11BlendState *bs, ID3D11DepthStencilState *ds,
	                          bool opaqueEarlyZ, RigidBindState &st, bool bindPipeline);
	void DrawDirectSmallPass(const FrameCB &baseCb, const std::vector<TransDrawRef> &refs, uint32_t drawBase,
	                         ID3D11BlendState *bs, ID3D11DepthStencilState *ds, bool opaqueEarlyZ, bool uploadCb);
	void BindRigidMaterialState(RigidBindState &st, uint8_t cullMode, uint16_t bucketId,
	                            ID3D11ShaderResourceView *singleSrv, ID3D11ShaderResourceView *envSrv,
	                            uint8_t carShader, bool opaqueEarlyZ);
	bool ExecuteSuperBucketBatch(const FrameCB &baseCb, const RetainedFrameEnv &env, CompiledRigidBatch &b,
	                             ID3D11RenderTargetView *curRtv, ID3D11DepthStencilView *curDsv,
	                             ID3D11ShaderResourceView *depthSrv, bool isReplay, bool doHiZ);
	bool EnsureHiZResources(uint32_t rtW, uint32_t rtH);
	void BuildHiZ(ID3D11ShaderResourceView *depthSrv, uint32_t rtW, uint32_t rtH, const RetainedFrameEnv &env);
	bool IsSameHiZView(const RetainedFrameEnv &env, ID3D11ShaderResourceView *depthSrv) const;
	bool EnsureCpuHiZStage(uint32_t mipW, uint32_t mipH);
	void ShutdownCpuHiZ();
	void EnqueueCpuHiZReadback(const RetainedFrameEnv &env);
	void PollCpuHiZ();
	void RunCullAndDrawPass(const FrameCB &baseCb, uint32_t phase, uint32_t drawBase, uint32_t drawCount,
	                        uint32_t argsBase, const std::vector<MeshGroup> &groups,
	                        ID3D11BlendState *bs, ID3D11DepthStencilState *ds, bool useHiZ, bool opaqueEarlyZ);
	void RunTransparentPass(const FrameCB &baseCb, CompiledRigidBatch &batch);
	void DrawSkinnedRuns(const RetainedFrameEnv &env, const std::vector<SkinnedInstRun> &runs);
	void DrawIm3DRuns(const RetainedFrameEnv &env, const CompiledIm3DBatch &batch);

	ID3D11Device        *m_dev = nullptr;
	ID3D11DeviceContext *m_ctx = nullptr;
	RetainedShaders      m_shaders;
	TexArrayPool         m_texPool;

	ID3D11Buffer               *m_megaVb       = nullptr;
	ID3D11ShaderResourceView   *m_megaVbSrv    = nullptr;
	ID3D11Buffer               *m_megaIb       = nullptr;
	ID3D11ShaderResourceView   *m_megaIbSrv    = nullptr;
	struct ClFrameSlot {
		RetainedFrameEnv rawEnv{};
		float            cfMul[3]    = { 1.0f, 1.0f, 1.0f };
		bool             useLiveView = false;
	};
	ID3D11Buffer               *m_frameCbSlots[kFrameCbSlots] = {};
	ID3D11Buffer               *m_curFrameCb                  = nullptr;
	ID3D11Buffer               *m_csCb                        = nullptr;
	uint32_t                    m_frameCbUsed                 = 0u;
	uint32_t                    m_frameCbNext                 = 0u;
	RetainedFrameEnv            m_slotEnvs[kFrameCbSlots]{};
	float                       m_slotSubTick[kFrameCbSlots]  = {};
	float                       m_slotCfMul[kFrameCbSlots][3] = {};
	bool                        m_slotWide[kFrameCbSlots]     = {};
	FrameCB                     m_slotBaseCb[kFrameCbSlots]{};
	float                       m_cfMul[3]                    = { 1.0f, 1.0f, 1.0f };
	bool                        m_recordingReplayCl           = false;
	bool                        m_clAborted = false;
	const char                 *m_clAbortReason = nullptr;
	void AbortCl(const char *r) { m_clAborted = true; if (!m_clAbortReason) m_clAbortReason = r; }
	bool                        m_clHasTrans                  = false;
	float                       m_clTransCamPos[3]            = {};
	uint32_t                    m_clSlotCount                 = 0u;
	ClFrameSlot                 m_clSlots[kFrameCbSlots]{};
	float                       m_clLastSubTick               = -99.0f;
	bool                        m_clHasLiveGuard              = false;
	D3DMATRIX                   m_clGuardView{};
	float                       m_clGuardCamPos[3]            = {};
	float                       m_clRecordProjScale           = 1.0f;
	bool                        m_hasPendingRawEnv            = false;
	RetainedFrameEnv            m_pendingRawEnv{};
	bool                        m_pendingUseLiveView          = false;
	ID3D11Buffer               *m_mergedRefBuf[kRingCount]  = {}; // VB slot 0 + raw UAV: uint2(absVert, drawIdx)
	ID3D11UnorderedAccessView  *m_mergedRefUav[kRingCount]  = {};
	ID3D11Buffer               *m_visDrawBuf   = nullptr; // raw SRV + UAV: 20B VisDrawRec
	ID3D11ShaderResourceView   *m_visDrawSrv   = nullptr;
	ID3D11UnorderedAccessView  *m_visDrawUav   = nullptr;
	ID3D11Buffer               *m_sbIndirectBuf[kRingCount] = {}; // DrawInstancedIndirect + raw UAV (16B/super-bucket)
	ID3D11UnorderedAccessView  *m_sbIndirectUav[kRingCount] = {};
	ID3D11Buffer               *m_sbInitArgsBuf[kRingCount] = {}; // 3-ring zero-vertexCount init args
	ID3D11Buffer               *m_packDispatchBuf     = nullptr; // DispatchIndirect { visCount, 1, 1 }
	ID3D11UnorderedAccessView  *m_packDispatchUav     = nullptr;
	ID3D11Buffer               *m_packDispatchInitBuf = nullptr; // immutable { 0, 1, 1 }
	bool                        m_megaDrawReady       = false;
	uint32_t                    m_frameSbCursor       = 0;
	uint32_t                    m_frameMergedCursor   = 0;
	std::vector<SbIndirectArgs> m_sbInitScratch;
	std::vector<GpuDrawItem>    m_drawUploadScratch;
	bool                        m_cullUsedSbStats     = false;
	ID3D11Buffer               *m_drawBuf[kRingCount]     = {};
	ID3D11ShaderResourceView   *m_drawSrv[kRingCount]     = {};
	ID3D11Buffer               *m_visPrevBuf   = nullptr;
	ID3D11UnorderedAccessView  *m_visPrevUav   = nullptr;
	ID3D11Buffer               *m_drawnP0Buf   = nullptr; // per-drawIdx Phase-0 emitted flag (eliminates pSlot hash race)
	ID3D11UnorderedAccessView  *m_drawnP0Uav   = nullptr;
	ID3D11Buffer               *m_visIdsBuf    = nullptr; // VB slot 1 + raw UAV
	ID3D11UnorderedAccessView  *m_visIdsUav    = nullptr;
	ID3D11Buffer               *m_identIdsVb   = nullptr; // immutable {0..kFrameMaxDraws-1} for instanced/transparent/Im3D draws
	ID3D11Buffer               *m_indirectBuf  = nullptr; // DrawIndirect + raw UAV
	ID3D11UnorderedAccessView  *m_indirectUav  = nullptr;
	ID3D11Buffer               *m_initArgsBuf[kRingCount] = {}; // DEFAULT prebuilt zero-count IndirectArgs (3-ring)

	// M3 Skinned Mega-VB/IB + Bone Palette + World-Space Im3D
	static constexpr uint32_t kMegaStageBytes  = 4u * 1024u * 1024u;
	void StageCopyToDefaultBuf(ID3D11Buffer *dst, uint32_t dstOff, const void *src, uint32_t bytes);
	ID3D11Buffer               *m_skinVb       = nullptr;
	ID3D11Buffer               *m_skinIb       = nullptr;
	ID3D11Buffer               *m_megaStageBuf = nullptr;
	uint32_t                    m_megaStageOff = 0u;
	bool                        m_megaStageNeedDiscard = true;
	ID3D11Buffer               *m_boneBuf[kRingCount]     = {};
	ID3D11ShaderResourceView   *m_boneSrv[kRingCount]     = {};
	static constexpr uint32_t kMaxLocalPedSubmeshes = 32u;
	ID3D11Buffer               *m_localPedBoneBuf         = nullptr;
	ID3D11ShaderResourceView   *m_localPedBoneSrv         = nullptr;
	ID3D11Buffer               *m_localPedDrawBuf         = nullptr;
	ID3D11ShaderResourceView   *m_localPedDrawSrv         = nullptr;
	std::vector<GpuDrawItem>    m_clLocalPedDraws;
	uint32_t                    m_clLocalPedDrawCount     = 0u;
	ID3D11Buffer               *m_motionBuf[kRingCount]   = {};
	ID3D11ShaderResourceView   *m_motionSrv[kRingCount]   = {};
	uint32_t                    m_ringIdx                 = 0;
	uint32_t                    m_ringCount               = kRingCount;
	bool                        m_useDefaultSrvRing       = false;
	bool                        m_mapNoOverwriteSrv       = false;
	bool                        m_drawBufDiscarded        = false;
	bool                        m_boneBufDiscarded        = false;
	bool                        m_motionBufDiscarded      = false;
	bool                        m_initArgsDiscarded       = false;
	bool                        m_sbInitArgsDiscarded     = false;
	bool                        m_im3dVbNeedDiscard       = true;
	bool                        m_im3dIbNeedDiscard       = true;
	std::vector<uint64_t>       m_deferredEvicts;
	bool                        m_deferredTrim            = false;
	float                       m_subTickBackAlpha        = 0.0f;
	float                       m_lastHiZCamFwd[3]        = { 0.0f, 1.0f, 0.0f };
	D3DMATRIX                   m_virtPrevSimView{};
	float                       m_virtPrevSimCam[3]       = {};
	bool                        m_virtHasPrevSim          = false;
	uint32_t                    m_virtCamMoveTicks        = 25u;
	float                       m_virtWideScale           = 0.68f;
	float ActiveWideScale() const { return m_useDefaultSrvRing ? m_virtWideScale : 0.50f; }
	std::vector<GpuMotionDelta> m_motionCpuBase;
	std::vector<GpuMotionDelta> m_motionCpuCache;
	ID3D11Buffer               *m_im3dVb[kRingCount] = {};
	ID3D11Buffer               *m_im3dIb[kRingCount] = {};
	uint32_t MergedSlot() const { return m_useDefaultSrvRing ? m_ringIdx : 0u; }
	uint32_t Im3dSlot()   const { return m_ringIdx; }
	uint32_t MaxMergedRefs() const { return m_useDefaultSrvRing ? (kMaxMergedRefs / 4u) : kMaxMergedRefs; }
	uint32_t Im3DVbMaxVerts() const { return m_useDefaultSrvRing ? (kIm3DVbMaxVerts / 4u) : kIm3DVbMaxVerts; }
	uint32_t Im3DIbMaxIndices() const { return m_useDefaultSrvRing ? (kIm3DIbMaxIndices / 4u) : kIm3DIbMaxIndices; }
	ID3D11BlendState           *m_bsAdditive   = nullptr; // SRCALPHA + ONE
	ID3D11BlendState           *m_bsAddOne     = nullptr; // ONE + ONE
	ID3D11BlendState           *m_bsNoColor    = nullptr; // ZERO + ONE (depth-only / no-op)
	ID3D11BlendState           *m_bsDarkShadow = nullptr; // ZERO + INV_SRC_COLOR (shadows.asi dark shadows)
	ID3D11DepthStencilState    *m_dsOff        = nullptr;
	ID3D11DepthStencilState    *m_dsAlwaysWrite = nullptr;
	ID3D11SamplerState         *m_smpClamp     = nullptr;

	// 7-level Hi-Z pyramid
	ID3D11Texture2D            *m_hiZTex       = nullptr;
	ID3D11ShaderResourceView   *m_hiZFullSrv   = nullptr;
	ID3D11Texture2D            *m_hiZMip3Copy  = nullptr;
	ID3D11ShaderResourceView   *m_hiZMip3CopySrv = nullptr;
	ID3D11ShaderResourceView   *m_hiZMipSrv[kHiZMips] = {};
	ID3D11UnorderedAccessView  *m_hiZMipUav[kHiZMips] = {};
	uint32_t                    m_hiZW         = 0;
	uint32_t                    m_hiZH         = 0;
	bool                        m_hiZValid     = false;
	bool                        m_hiZBuiltThisFrame = false;
	bool                        m_hiZCamCheckedThisFrame = false;
	bool                        m_fastCamThisFrame  = false;
	uint32_t                    m_hiZFrameSeq       = 0;
	D3DMATRIX                   m_hiZView{};
	D3DMATRIX                   m_hiZProj{};
	uint32_t                    m_hiZRtW            = 0;
	uint32_t                    m_hiZRtH            = 0;
	ID3D11ShaderResourceView   *m_hiZDepthSrv       = nullptr;
	float                       m_lastHiZCamPos[3]  = {};
	bool                        m_hasLastHiZCam     = false;

	// Async non-blocking 32x32 CPU Hi-Z occlusion ring (updated ONLY on Sim frames for Replay CB parity).
	static constexpr uint32_t kCpuHiZRing = 3u;
	struct CpuHiZSlot {
		ID3D11Texture2D *stage    = nullptr;
		uint32_t         frameSeq = 0;
		uint32_t         rtW = 0, rtH = 0;
		D3DMATRIX        view{};
		D3DMATRIX        proj{};
		float            camPos[3] = {};
		bool             pending  = false;
	};
	CpuHiZSlot                  m_cpuHiZRing[kCpuHiZRing]{};
	uint32_t                    m_cpuHiZWrite  = 0;
	uint32_t                    m_cpuHiZStageW = 0;
	uint32_t                    m_cpuHiZStageH = 0;
	CpuHiZSnapshot              m_cpuHiZ{};
	bool                        m_curIsReplay = false, m_curHasLiveView = false;

	// Static D3D11 pipeline states
	ID3D11SamplerState         *m_smpLinear    = nullptr;
	ID3D11SamplerState         *m_smpAniso4    = nullptr;
	ID3D11SamplerState         *m_smpTrilinear = nullptr;
	uint8_t                     m_anisoTier    = 2u;
	bool                        m_isLowEndIgpu = false;
	bool                        m_rtIsMsaa     = false;
	ID3D11SamplerState *ActiveWorldSampler() const {
		if ((m_useDefaultSrvRing || m_anisoTier == 0u) && m_smpTrilinear) return m_smpTrilinear;
		if (m_anisoTier == 1u && m_smpAniso4) return m_smpAniso4;
		return m_smpLinear;
	}
	ID3D11SamplerState *ActiveCutoutSampler() const { return ActiveWorldSampler(); }
	ID3D11BlendState           *m_bsOpaque     = nullptr;
	ID3D11BlendState           *m_bsAlpha      = nullptr;
	ID3D11DepthStencilState    *m_dsWrite      = nullptr;
	ID3D11DepthStencilState    *m_dsReadOnly   = nullptr;
	ID3D11RasterizerState      *m_rsCullCcw    = nullptr;
	ID3D11RasterizerState      *m_rsCullCw     = nullptr;
	ID3D11RasterizerState      *m_rsCullNone   = nullptr;
	ID3D11RasterizerState      *m_rsIm3dBiasCcw  = nullptr;
	ID3D11RasterizerState      *m_rsIm3dBiasCw   = nullptr;
	ID3D11RasterizerState      *m_rsIm3dBiasNone = nullptr;

	struct GroupKey {
		uint32_t  indexStart;
		uint32_t  indexCount;
		uint32_t  baseVertex;
		uint16_t  bucketId;
		uint8_t   cullNone;
		uint8_t   carShader;
		uintptr_t singleSrv;
		uintptr_t envSrv;

		bool operator==(const GroupKey &o) const
		{
			return indexStart == o.indexStart && indexCount == o.indexCount &&
			       baseVertex == o.baseVertex && bucketId == o.bucketId &&
			       cullNone == o.cullNone && carShader == o.carShader &&
			       singleSrv == o.singleSrv && envSrv == o.envSrv;
		}
	};

	struct GroupKeyHash {
		size_t operator()(const GroupKey &k) const
		{
			uint64_t h = 14695981039346656037ull;
			h = (h ^ k.indexStart) * 1099511628211ull;
			h = (h ^ k.indexCount) * 1099511628211ull;
			h = (h ^ k.baseVertex) * 1099511628211ull;
			h = (h ^ (static_cast<uint64_t>(k.bucketId) << 16 | (static_cast<uint64_t>(k.cullNone) << 8) | k.carShader)) * 1099511628211ull;
			h = (h ^ static_cast<uint64_t>(k.singleSrv)) * 1099511628211ull;
			h = (h ^ static_cast<uint64_t>(k.envSrv)) * 1099511628211ull;
			return static_cast<size_t>(h);
		}
	};

	struct FlatGroupMap {
		struct Slot {
			GroupKey key{};
			uint32_t val = 0;
			uint32_t gen = 0;
		};
		std::vector<Slot> slots;
		uint32_t          gen  = 1;
		uint32_t          used = 0;

		void Reset()
		{
			if (slots.empty())
				slots.resize(4096);
			used = 0;
			if (++gen == 0u) {
				for (auto &s : slots) s.gen = 0;
				gen = 1;
			}
		}

		void Grow()
		{
			const size_t newCap = slots.empty() ? 4096u : (slots.size() * 2u);
			std::vector<Slot> next(newCap);
			const size_t mask = newCap - 1u;
			for (const auto &s : slots) {
				if (s.gen != gen) continue;
				size_t idx = GroupKeyHash{}(s.key) & mask;
				while (next[idx].gen == 1u) idx = (idx + 1u) & mask;
				next[idx] = { s.key, s.val, 1u };
			}
			slots.swap(next);
			gen = 1;
		}

		uint32_t *Find(const GroupKey &k)
		{
			const size_t mask = slots.size() - 1u;
			size_t idx = GroupKeyHash{}(k) & mask;
			while (slots[idx].gen == gen) {
				if (slots[idx].key == k)
					return &slots[idx].val;
				idx = (idx + 1u) & mask;
			}
			return nullptr;
		}

		void Insert(const GroupKey &k, uint32_t v)
		{
			if ((used + 1u) * 2u >= slots.size())
				Grow();
			const size_t mask = slots.size() - 1u;
			size_t idx = GroupKeyHash{}(k) & mask;
			while (slots[idx].gen == gen)
				idx = (idx + 1u) & mask;
			slots[idx] = { k, v, gen };
			++used;
		}
	};

	// Reusable scratch containers (zero per-frame heap churn after warmup)
	FlatGroupMap                           m_groupMap[2];
	std::vector<uint32_t>                  m_sortOrder;
	std::vector<uint32_t>                  m_sortRemap;
	std::vector<MeshGroup>                 m_sortGroups;
	std::vector<GpuDrawItem>               m_passDraws[3];
	std::vector<IndirectArgs>              m_initArgs;
	std::vector<SkinnedSortRec>            m_skinOpaque;
	std::vector<SkinnedSortRec>            m_skinAlpha;

	// Per-Sim-frame GPU arena cursors & compiled batch cache for zero-rebuild/zero-upload Replay
	uint32_t                               m_curFrameSeq       = 0;
	uint32_t                               m_cachedFrameSeq    = 0;
	uint32_t                               m_cachedPoolEpoch   = 0;
	bool                                   m_frameCacheValid   = false;
	uint32_t                               m_frameDrawCursor   = 0;
	uint32_t                               m_frameArgsCursor   = 0;
	uint32_t                               m_frameBoneCursor   = 0;
	uint32_t                               m_im3dVertCursor    = 0;
	uint32_t                               m_im3dIdxCursor     = 0;
	std::vector<CompiledRigidBatch>        m_cachedRigid;
	size_t                                 m_cachedRigidCount  = 0;
	size_t                                 m_replayRigidCursor = 0;
	std::vector<CompiledSkinnedBatch>      m_cachedSkinned;
	size_t                                 m_cachedSkinCount   = 0;
	size_t                                 m_replaySkinCursor  = 0;
	std::vector<CompiledIm3DBatch>         m_cachedIm3D;
	size_t                                 m_cachedIm3DCount   = 0;
	size_t                                 m_replayIm3DCursor  = 0;
	CompiledRigidBatch                     m_scratchRigid;
	CompiledSkinnedBatch                   m_scratchSkinned;
	CompiledIm3DBatch                      m_scratchIm3D;

	uint32_t m_lastDrawCalls  = 0;
	uint32_t m_lastSubmitted  = 0;
	uint32_t m_frameDrawCalls = 0u;
	uint32_t m_frameMapCalls  = 0u;

	// Async non-blocking Hi-Z cull % telemetry staging buffers (polled only when HUD/menu is open).
	ID3D11Buffer *m_cullStage[2]    = {};
	uint32_t      m_cullGroups[2]   = {};
	uint32_t      m_cullSubmitted   = 0;
	uint32_t      m_cullFrameCnt    = 0;
	bool          m_cullPending     = false;
	float         m_hiZCullEmaPct   = 50.0f;
	uint32_t      m_hiZCullSamples  = 0u, m_hiZSkipRem = 0u, m_hiZLastProbeDr = 0u;
	bool          m_hiZProbePending = false;
	bool          ShouldRunTwoPhaseHiZ(uint32_t drawCount, bool &inOutSnapNow);
	struct PendingPackJob { uint32_t count, mergedBase, drawBase; };
	std::vector<GpuDrawItem>               m_drawCpu;
	std::vector<SbIndirectArgs>            m_sbInitCpu;
	std::vector<float>                     m_boneCpu;
	std::vector<WorldIm3DVertex>           m_im3dVbCpu;
	std::vector<uint32_t>                  m_im3dIbCpu;
	std::vector<PendingPackJob>            m_pendingPackJobs;
	std::vector<SuperBucket>               m_sbSortedScratch;
	uint32_t m_drawCpuEnd = 0, m_sbInitCpuEnd = 0, m_boneCpuEndF4 = 0, m_im3dVbCpuEnd = 0, m_im3dIbCpuEnd = 0;
	bool          m_prepSkipDraw    = false;
	void PollHiZCullStats();
};

} // namespace mc::gfx
