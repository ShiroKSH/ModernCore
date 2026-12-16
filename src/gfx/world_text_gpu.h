// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <d3d9.h>
#include <d3d11.h>
#include <stdint.h>
#include <unordered_map>
#include <vector>

namespace mc::gfx {

struct WorldTextAnchor {
	float    pos[3];
	float    negDeltaPos[3]; // prevPos - currPos (sub-tick nametag/label interpolation)
	uint32_t color;          // D3DCOLOR 0xAARRGGBB
	uint8_t  flags;          // bit0 = shadow/outline, bit1 = nametag, bit2 = health/armor bar
	uint8_t  pad[3];
	float    health;         // valid when kWorldTextFlagHealthBar is set (0..100)
	float    armor;          // valid when kWorldTextFlagHealthBar is set (0..100)
	char     text[160];
};

static constexpr uint8_t kWorldTextFlagShadow    = 0x01u;
static constexpr uint8_t kWorldTextFlagNameTag   = 0x02u;
static constexpr uint8_t kWorldTextFlagHealthBar = 0x04u;

// GPU-reprojected 1000+ Hz 3D world-text & nametag renderer (Pass 4).
// Owned strictly by D3D11Executor on [RenderThread]. Zero GTA memory reads.
class WorldTextGpuRenderer {
public:
	static constexpr uint32_t kAtlasSize         = 1024u;
	static constexpr uint32_t kMaxGlyphInsts     = 32768u;
	static constexpr uint32_t kMaxGlyphInstsVirt = 8192u;

	bool Init(ID3D11Device *dev, bool isVirtualGpu = false);
	void Shutdown();

	// Draws all anchors in 1 single GPU-reprojected instanced draw call using the live View & Proj matrices.
	void Draw(ID3D11DeviceContext *ctx, const D3DMATRIX &view, const D3DMATRIX &proj,
	          uint32_t vpW, uint32_t vpH,
	          const WorldTextAnchor *anchors, uint32_t anchorCount,
	          float subTickBackAlpha = 0.0f,
	          uint64_t frameSeq = 0u, bool recordingCl = false,
	          bool *outClUsed = nullptr, bool *outClAbort = nullptr);

	void UpdateReplayClCb(ID3D11DeviceContext *immCtx, const D3DMATRIX &view, const D3DMATRIX &proj,
	                      uint32_t vpW, uint32_t vpH, float subTickBackAlpha,
	                      uint32_t *outMaps = nullptr);

private:
	struct GlyphInfo {
		float   u0, v0, u1, v1;
		float   w, h;
		float   bearingX, bearingY;
		float   advance;
		bool    hasBitmap;
	};

	struct GlyphInstance {
		float    worldPos[3];
		uint32_t colorRgba; // packed ABGR (R in low byte) + shadow flag in bit 31 of flags? Keep alpha full!
		float    pxOffset[2];
		float    pxSize[2];
		float    uvRect[4];
		float    shadowAmt;
		float    negDeltaPos[3];
	};

	struct CachedBatch {
		const WorldTextAnchor *ptr         = nullptr;
		uint32_t               anchorCount = 0u;
		uint32_t               startInst   = 0u;
		uint32_t               instCount   = 0u;
	};
	static constexpr uint32_t kMaxCachedBatches = 16u;

	bool EnsureResources(uint32_t vpH);
	bool RebuildFont(int32_t lfHeight, uint32_t weight, uint8_t italic, uint8_t charSet,
	                 uint8_t quality, uint8_t pitchAndFamily, const wchar_t *faceName, uint32_t fontGen);
	const GlyphInfo &GetOrRasterizeGlyph(wchar_t ch, bool &dirtyOut);
	void UploadAtlas(ID3D11DeviceContext *ctx);
	void AppendAnchorInstances(const WorldTextAnchor &a);

	ID3D11Device             *m_dev               = nullptr;
	bool                      m_initOk            = false;
	bool                      m_useDefaultInstBuf = false;
	uint32_t                  m_maxGlyphInsts     = kMaxGlyphInsts;
	ID3D11VertexShader       *m_vs           = nullptr;
	ID3D11PixelShader        *m_psOutline    = nullptr;
	ID3D11PixelShader        *m_ps           = nullptr;
	ID3D11InputLayout        *m_il           = nullptr;
	ID3D11Buffer             *m_identIdsVb   = nullptr;
	static constexpr uint32_t kInstRing = 4u;
	ID3D11Buffer             *m_cb           = nullptr;
	ID3D11Buffer             *m_instBuf[kInstRing] = {};
	ID3D11ShaderResourceView *m_instSrv[kInstRing] = {};
	uint32_t                  m_instRingIdx        = 0u;
	ID3D11Texture2D          *m_atlasTex     = nullptr;
	ID3D11ShaderResourceView *m_atlasSrv     = nullptr;
	ID3D11SamplerState       *m_sampler      = nullptr;
	ID3D11BlendState         *m_blend        = nullptr;
	ID3D11DepthStencilState  *m_dsOff        = nullptr;
	ID3D11RasterizerState    *m_rsNoCull     = nullptr;

	// GDI glyph rasterizer (created lazily on RenderThread)
	void                     *m_hdc          = nullptr; // HDC
	void                     *m_hfont        = nullptr; // HFONT
	void                     *m_dib          = nullptr; // HBITMAP (64x64 top-down DIBSection)
	void                     *m_oldDib       = nullptr; // HGDIOBJ
	uint32_t                 *m_dibBits      = nullptr;
	int                       m_fontPx       = 0;
	uint32_t                  m_fontWeight   = FW_BOLD;
	uint8_t                   m_fontItalic   = 0u;
	uint8_t                   m_fontQuality  = ANTIALIASED_QUALITY;
	uint32_t                  m_fontGen      = 0u;
	wchar_t                   m_fontFace[32] = L"Arial";
	float                     m_lineHeight   = 16.0f;
	float                     m_ascent       = 12.0f;
	uint32_t                  m_shelfX       = 1u;
	uint32_t                  m_shelfY       = 1u;
	uint32_t                  m_shelfH       = 0u;
	bool                      m_atlasDirty   = false;
	uint32_t                  m_dirtyY0      = 0u;
	uint32_t                  m_dirtyY1      = 0u;
	std::vector<uint8_t>      m_atlasCpu;
	std::vector<uint8_t>      m_scratchBmp;
	std::unordered_map<uint32_t, GlyphInfo> m_glyphs;
	std::vector<GlyphInstance> m_insts;
	uint64_t                  m_cachedFrameSeq   = 0u;
	uint32_t                  m_cachedInstCount  = 0u;
	uint32_t                  m_cachedVpH        = 0u;
	uint32_t                  m_cachedBatchCount = 0u;
	CachedBatch               m_cachedBatches[kMaxCachedBatches]{};
};

} // namespace mc::gfx
