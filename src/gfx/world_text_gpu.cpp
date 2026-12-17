// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "world_text_gpu.h"
#include "d3d11_shaders.h"
#include "font_atlas.h"
#include "shader_cache.h"
#include "../core/log.h"

#include <algorithm>
#include <d3dcompiler.h>
#include <math.h>
#include <string.h>
#include <windows.h>

namespace mc::gfx {

namespace {

struct alignas(16) WorldTextCb {
	float viewProj[16];
	float viewport[2];
	float invViewport[2];
	float motionParams[4]; // x = subTickBackAlpha
};
static_assert((sizeof(WorldTextCb) % 16u) == 0u, "WorldTextCb must be 16-byte multiple");

#if !defined(MC_HAS_PRECOMPILED_SHADERS)
static const char kWorldTextShaderSrc[] = R"(
cbuffer WorldTextCb : register(b0) {
	row_major float4x4 g_viewProj;
	float2 g_viewport;
	float2 g_invViewport;
	float4 g_motionParams;
};

struct GlyphInst {
	float3 worldPos;
	uint   colorRgba;
	float2 pxOffset;
	float2 pxSize;
	float4 uvRect;
	float  shadowAmt;
	float3 negDeltaPos;
};

StructuredBuffer<GlyphInst> g_insts : register(t0);
Texture2D<float4>           g_atlas : register(t1);
SamplerState                g_samp  : register(s0);

struct VsOut {
	float4 pos       : SV_POSITION;
	float2 uv        : TEXCOORD0;
	float4 color     : COLOR0;
	float  shadowAmt : TEXCOORD1;
};

VsOut WtVSMain(uint vid : SV_VertexID, uint instIdx : TEXCOORD0) {
	VsOut o;
	GlyphInst inst = g_insts[instIdx];
	float3 wp = inst.worldPos + inst.negDeltaPos * g_motionParams.x;
	float4 clip = mul(float4(wp, 1.0f), g_viewProj);
	if (clip.w <= 0.05f || clip.z < 0.0f || clip.z > clip.w) {
		o.pos = float4(2.0f, 2.0f, 2.0f, 1.0f);
		o.uv = float2(0.0f, 0.0f);
		o.color = float4(0, 0, 0, 0);
		o.shadowAmt = 0.0f;
		return o;
	}
	float2 ndc = clip.xy / clip.w;
	float2 scr = float2((ndc.x * 0.5f + 0.5f) * g_viewport.x, (0.5f - ndc.y * 0.5f) * g_viewport.y);
	scr = floor(scr + 0.5f);

	static const float2 kCorners[4] = {
		float2(0.0f, 0.0f),
		float2(1.0f, 0.0f),
		float2(0.0f, 1.0f),
		float2(1.0f, 1.0f)
	};
	float2 c = kCorners[vid & 3u];
	float2 px = scr + inst.pxOffset + c * inst.pxSize;
	float2 outNdc = float2(px.x * g_invViewport.x * 2.0f - 1.0f, 1.0f - px.y * g_invViewport.y * 2.0f);

	o.pos = float4(outNdc, 0.0f, 1.0f);
	o.uv  = lerp(inst.uvRect.xy, inst.uvRect.zw, c);
	o.color = float4(
		float((inst.colorRgba      ) & 255u) / 255.0f,
		float((inst.colorRgba >>  8) & 255u) / 255.0f,
		float((inst.colorRgba >> 16) & 255u) / 255.0f,
		float((inst.colorRgba >> 24) & 255u) / 255.0f
	);
	o.shadowAmt = inst.shadowAmt;
	return o;
}

float4 WtPSOutline(VsOut i) : SV_TARGET {
	float4 s = g_atlas.Sample(g_samp, i.uv);
	float outline = s.g * i.shadowAmt * 0.92f;
	if (outline < 0.01f) discard;
	return float4(0.0f, 0.0f, 0.0f, outline * i.color.a);
}

float4 WtPSMain(VsOut i) : SV_TARGET {
	float4 s = g_atlas.Sample(g_samp, i.uv);
	float glyph = s.r;
	if (glyph < 0.01f) discard;
	return float4(i.color.rgb, glyph * i.color.a);
}
)";
#else
static const char kWorldTextShaderSrc[] = "";
#endif

void MulMat4(const D3DMATRIX &a, const D3DMATRIX &b, float out[16])
{
	const float *am = &a._11;
	const float *bm = &b._11;
	for (int r = 0; r < 4; ++r) {
		for (int c = 0; c < 4; ++c) {
			out[r * 4 + c] = am[r * 4 + 0] * bm[0 * 4 + c] +
			                 am[r * 4 + 1] * bm[1 * 4 + c] +
			                 am[r * 4 + 2] * bm[2 * 4 + c] +
			                 am[r * 4 + 3] * bm[3 * 4 + c];
		}
	}
}

uint32_t ArgbToRgba(uint32_t d3dCol)
{
	const uint32_t a = (d3dCol >> 24) & 0xFFu;
	const uint32_t r = (d3dCol >> 16) & 0xFFu;
	const uint32_t g = (d3dCol >>  8) & 0xFFu;
	const uint32_t b = (d3dCol      ) & 0xFFu;
	return (a << 24) | (b << 16) | (g << 8) | r;
}

int HexVal(wchar_t c)
{
	if (c >= L'0' && c <= L'9') return c - L'0';
	if (c >= L'a' && c <= L'f') return 10 + (c - L'a');
	if (c >= L'A' && c <= L'F') return 10 + (c - L'A');
	return -1;
}

bool ParseInlineColor(const wchar_t *s, int rem, uint32_t alphaByte, uint32_t &outRgba)
{
	if (rem < 8 || s[0] != L'{' || s[7] != L'}') return false;
	uint32_t rgb = 0;
	for (int i = 1; i <= 6; ++i) {
		const int h = HexVal(s[i]);
		if (h < 0) return false;
		rgb = (rgb << 4) | static_cast<uint32_t>(h);
	}
	const uint32_t r = (rgb >> 16) & 0xFFu;
	const uint32_t g = (rgb >>  8) & 0xFFu;
	const uint32_t b = (rgb      ) & 0xFFu;
	outRgba = (alphaByte << 24) | (b << 16) | (g << 8) | r;
	return true;
}

void ResolveWorldFontSpec(uint32_t vpH, SampWorldFontSpec &spec)
{
	if (GetSampWorldFontSpec(spec) && spec.lfHeight >= 6) {
		if (spec.lfHeight > 44) spec.lfHeight = 44;
		if (spec.faceName[0] == L'\0') wcsncpy_s(spec.faceName, L"Arial", _TRUNCATE);
		return;
	}
	// Fallback matching vanilla SA-MP CFonts::m_pLittleFont at /fontsize 0 (positive GDI cell height).
	spec = SampWorldFontSpec{};
	spec.lfHeight = (vpH < 720u) ? 12 : (vpH < 900u) ? 14 : (vpH < 1050u) ? 16 : 18;
}

} // namespace

bool WorldTextGpuRenderer::Init(ID3D11Device *dev, bool isVirtualGpu)
{
	m_dev               = dev;
	m_useDefaultInstBuf = isVirtualGpu;
	m_maxGlyphInsts     = isVirtualGpu ? kMaxGlyphInstsVirt : kMaxGlyphInsts;
	m_insts.reserve(2048);
	return dev != nullptr;
}

bool WorldTextGpuRenderer::RebuildFont(int32_t lfHeight, uint32_t weight, uint8_t italic, uint8_t charSet,
                                       uint8_t quality, uint8_t pitchAndFamily, const wchar_t *faceName, uint32_t fontGen)
{
	if (lfHeight < 6)  lfHeight = 6;
	if (lfHeight > 44) lfHeight = 44;
	const wchar_t *face = (faceName && faceName[0] != L'\0') ? faceName : L"Arial";
	if (m_hfont && m_fontPx == lfHeight && m_fontWeight == weight && m_fontItalic == italic &&
	    m_fontQuality == quality && wcscmp(m_fontFace, face) == 0) {
		m_fontGen = fontGen;
		return true;
	}
	if (!m_hdc)
		m_hdc = CreateCompatibleDC(nullptr);
	if (!m_hdc)
		return false;

	// Pass positive lfHeight directly to match D3DXCreateFontIndirect / SA-MP CFonts::m_pLittleFont cell height.
	HFONT newFont = CreateFontW(lfHeight, 0, 0, 0, static_cast<int>(weight), italic ? TRUE : FALSE, FALSE, FALSE,
	                            charSet, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
	                            quality, pitchAndFamily, face);
	if (!newFont)
		return false;

	if (!m_dib) {
		BITMAPINFO bmi{};
		bmi.bmiHeader.biSize        = sizeof(BITMAPINFOHEADER);
		bmi.bmiHeader.biWidth       = 64;
		bmi.bmiHeader.biHeight      = -64;
		bmi.bmiHeader.biPlanes      = 1;
		bmi.bmiHeader.biBitCount    = 32;
		bmi.bmiHeader.biCompression = BI_RGB;
		void *bits = nullptr;
		HBITMAP bmp = CreateDIBSection(static_cast<HDC>(m_hdc), &bmi, DIB_RGB_COLORS, &bits, nullptr, 0);
		if (bmp && bits) {
			m_oldDib  = SelectObject(static_cast<HDC>(m_hdc), bmp);
			m_dib     = bmp;
			m_dibBits = static_cast<uint32_t *>(bits);
		}
		SetBkMode(static_cast<HDC>(m_hdc), TRANSPARENT);
		SetTextColor(static_cast<HDC>(m_hdc), RGB(255, 255, 255));
		SetBkColor(static_cast<HDC>(m_hdc), RGB(0, 0, 0));
		SetTextAlign(static_cast<HDC>(m_hdc), TA_TOP | TA_LEFT);
	}

	HFONT oldFont = static_cast<HFONT>(SelectObject(static_cast<HDC>(m_hdc), newFont));
	if (m_hfont && oldFont != static_cast<HFONT>(m_hfont))
		DeleteObject(static_cast<HFONT>(m_hfont));
	else if (m_hfont)
		DeleteObject(oldFont);
	m_hfont       = newFont;
	m_fontPx      = lfHeight;
	m_fontWeight  = weight;
	m_fontItalic  = italic;
	m_fontQuality = quality;
	m_fontGen     = fontGen;
	wcsncpy_s(m_fontFace, face, _TRUNCATE);

	TEXTMETRICW tm{};
	if (GetTextMetricsW(static_cast<HDC>(m_hdc), &tm)) {
		m_ascent     = static_cast<float>(tm.tmAscent);
		m_lineHeight = static_cast<float>(tm.tmHeight + 1);
	}
	m_glyphs.clear();
	m_shelfX = 1u;
	m_shelfY = 1u;
	m_shelfH = 0u;
	m_atlasCpu.assign(kAtlasSize * kAtlasSize * 4u, 0u);
	// Pixel (0, 0) = solid white texel for GPU-projected solid rects (SA-MP player health & armor bars).
	m_atlasCpu[0] = 255u; m_atlasCpu[1] = 0u; m_atlasCpu[2] = 255u; m_atlasCpu[3] = 255u;
	m_atlasDirty       = true;
	m_dirtyY0          = 0u;
	m_dirtyY1          = kAtlasSize;
	m_cachedFrameSeq   = 0u;
	m_cachedInstCount  = 0u;
	m_cachedVpH        = 0u;
	m_cachedBatchCount = 0u;
	return true;
}

bool WorldTextGpuRenderer::EnsureResources(uint32_t vpH)
{
	SampWorldFontSpec spec{};
	ResolveWorldFontSpec(vpH, spec);
	if (m_initOk) {
		RebuildFont(spec.lfHeight, spec.weight, spec.italic, spec.charSet,
		            spec.quality, spec.pitchAndFamily, spec.faceName, spec.generation);
		return true;
	}
	if (!m_dev) return false;

	std::vector<uint8_t> vsBc, psOutBc, psBc;
	if (!CompileHlsl(kWorldTextShaderSrc, sizeof(kWorldTextShaderSrc) - 1, "WtVSMain", "vs_4_0", vsBc) ||
	    !CompileHlsl(kWorldTextShaderSrc, sizeof(kWorldTextShaderSrc) - 1, "WtPSOutline", "ps_4_0", psOutBc) ||
	    !CompileHlsl(kWorldTextShaderSrc, sizeof(kWorldTextShaderSrc) - 1, "WtPSMain", "ps_4_0", psBc)) {
		return false;
	}
	ShaderCacheFlush();
	HRESULT hr = m_dev->CreateVertexShader(vsBc.data(), vsBc.size(), nullptr, &m_vs);
	if (FAILED(hr)) return false;
	hr = m_dev->CreatePixelShader(psOutBc.data(), psOutBc.size(), nullptr, &m_psOutline);
	if (FAILED(hr)) return false;
	hr = m_dev->CreatePixelShader(psBc.data(), psBc.size(), nullptr, &m_ps);
	if (FAILED(hr)) return false;

	static constexpr D3D11_INPUT_ELEMENT_DESC kLayout[] = {
		{ "TEXCOORD", 0, DXGI_FORMAT_R32_UINT, 0, 0, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
	};
	hr = m_dev->CreateInputLayout(kLayout, 1u, vsBc.data(), vsBc.size(), &m_il);
	if (FAILED(hr)) return false;

	{
		std::vector<uint32_t> ids(m_maxGlyphInsts);
		for (uint32_t i = 0; i < m_maxGlyphInsts; ++i) ids[i] = i;
		D3D11_BUFFER_DESC idd{};
		idd.ByteWidth = m_maxGlyphInsts * sizeof(uint32_t);
		idd.Usage     = D3D11_USAGE_IMMUTABLE;
		idd.BindFlags = D3D11_BIND_VERTEX_BUFFER;
		D3D11_SUBRESOURCE_DATA isd{ ids.data(), 0, 0 };
		if (FAILED(m_dev->CreateBuffer(&idd, &isd, &m_identIdsVb))) return false;
	}

	D3D11_BUFFER_DESC cbd{};
	cbd.ByteWidth      = sizeof(WorldTextCb);
	cbd.Usage          = D3D11_USAGE_DYNAMIC;
	cbd.BindFlags      = D3D11_BIND_CONSTANT_BUFFER;
	cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
	if (FAILED(m_dev->CreateBuffer(&cbd, nullptr, &m_cb))) return false;

	// Virtual WDDM GPUs (Parallels Metal D3D11) crash the host video thread in loadData() on
	// DYNAMIC + BUFFER_STRUCTURED buffers (ASSERT "loadData: invalid vidmem offset"). Use
	// USAGE_DEFAULT + tight UpdateSubresource on virtual GPUs; keep zero-copy DYNAMIC on real GPUs.
	D3D11_BUFFER_DESC ibd{};
	ibd.ByteWidth           = m_maxGlyphInsts * sizeof(GlyphInstance);
	ibd.Usage               = m_useDefaultInstBuf ? D3D11_USAGE_DEFAULT : D3D11_USAGE_DYNAMIC;
	ibd.BindFlags           = D3D11_BIND_SHADER_RESOURCE;
	ibd.CPUAccessFlags      = m_useDefaultInstBuf ? 0u : D3D11_CPU_ACCESS_WRITE;
	ibd.MiscFlags           = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
	ibd.StructureByteStride = sizeof(GlyphInstance);
	D3D11_SHADER_RESOURCE_VIEW_DESC isrv{};
	isrv.Format              = DXGI_FORMAT_UNKNOWN;
	isrv.ViewDimension       = D3D11_SRV_DIMENSION_BUFFER;
	isrv.Buffer.FirstElement = 0;
	isrv.Buffer.NumElements  = m_maxGlyphInsts;
	const uint32_t ringN = m_useDefaultInstBuf ? kInstRing : 1u;
	for (uint32_t i = 0; i < ringN; ++i) {
		if (FAILED(m_dev->CreateBuffer(&ibd, nullptr, &m_instBuf[i]))) return false;
		if (FAILED(m_dev->CreateShaderResourceView(m_instBuf[i], &isrv, &m_instSrv[i]))) return false;
	}
	m_instRingIdx = 0u;

	D3D11_TEXTURE2D_DESC td{};
	td.Width            = kAtlasSize;
	td.Height           = kAtlasSize;
	td.MipLevels        = 1;
	td.ArraySize        = 1;
	td.Format           = DXGI_FORMAT_R8G8B8A8_UNORM;
	td.SampleDesc.Count = 1;
	td.Usage            = D3D11_USAGE_DEFAULT;
	td.BindFlags        = D3D11_BIND_SHADER_RESOURCE;
	if (FAILED(m_dev->CreateTexture2D(&td, nullptr, &m_atlasTex))) return false;
	if (FAILED(m_dev->CreateShaderResourceView(m_atlasTex, nullptr, &m_atlasSrv))) return false;

	D3D11_SAMPLER_DESC sd{};
	sd.Filter         = D3D11_FILTER_MIN_MAG_MIP_POINT;
	sd.AddressU       = D3D11_TEXTURE_ADDRESS_CLAMP;
	sd.AddressV       = D3D11_TEXTURE_ADDRESS_CLAMP;
	sd.AddressW       = D3D11_TEXTURE_ADDRESS_CLAMP;
	sd.ComparisonFunc = D3D11_COMPARISON_NEVER;
	if (FAILED(m_dev->CreateSamplerState(&sd, &m_sampler))) return false;

	D3D11_BLEND_DESC bd{};
	bd.RenderTarget[0].BlendEnable           = TRUE;
	bd.RenderTarget[0].SrcBlend              = D3D11_BLEND_SRC_ALPHA;
	bd.RenderTarget[0].DestBlend             = D3D11_BLEND_INV_SRC_ALPHA;
	bd.RenderTarget[0].BlendOp               = D3D11_BLEND_OP_ADD;
	bd.RenderTarget[0].SrcBlendAlpha         = D3D11_BLEND_ONE;
	bd.RenderTarget[0].DestBlendAlpha        = D3D11_BLEND_INV_SRC_ALPHA;
	bd.RenderTarget[0].BlendOpAlpha          = D3D11_BLEND_OP_ADD;
	bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
	if (FAILED(m_dev->CreateBlendState(&bd, &m_blend))) return false;

	D3D11_DEPTH_STENCIL_DESC dsd{};
	dsd.DepthEnable    = FALSE;
	dsd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
	dsd.DepthFunc      = D3D11_COMPARISON_ALWAYS;
	if (FAILED(m_dev->CreateDepthStencilState(&dsd, &m_dsOff))) return false;

	D3D11_RASTERIZER_DESC rd{};
	rd.FillMode        = D3D11_FILL_SOLID;
	rd.CullMode        = D3D11_CULL_NONE;
	rd.DepthClipEnable = FALSE;
	if (FAILED(m_dev->CreateRasterizerState(&rd, &m_rsNoCull))) return false;

	m_scratchBmp.reserve(4096u);
	RebuildFont(spec.lfHeight, spec.weight, spec.italic, spec.charSet,
	            spec.quality, spec.pitchAndFamily, spec.faceName, spec.generation);
	m_initOk = true;
	LogInfo("WorldTextGpuRenderer: initialized (1024x1024 glyph atlas, lfHeight=%d @ %up, max %u glyphs, defBuf=%d)",
	        m_fontPx, static_cast<unsigned>(vpH), m_maxGlyphInsts, m_useDefaultInstBuf ? 1 : 0);
	return true;
}

void WorldTextGpuRenderer::Shutdown()
{
	// DeleteDC before DeleteObject so the selected HFONT / HBITMAP are unselected and not leaked by Win32 GDI.
	if (m_hdc && m_oldDib) { SelectObject(static_cast<HDC>(m_hdc), static_cast<HGDIOBJ>(m_oldDib)); m_oldDib = nullptr; }
	if (m_hdc)   { DeleteDC(static_cast<HDC>(m_hdc));         m_hdc   = nullptr; }
	if (m_dib)   { DeleteObject(static_cast<HBITMAP>(m_dib)); m_dib   = nullptr; }
	if (m_hfont) { DeleteObject(static_cast<HFONT>(m_hfont)); m_hfont = nullptr; }
	m_dibBits = nullptr;
	m_fontPx  = 0;
	m_fontGen = 0u;
	auto rel = [](auto *&p) { if (p) { p->Release(); p = nullptr; } };
	rel(m_rsNoCull); rel(m_dsOff); rel(m_blend); rel(m_sampler);
	rel(m_atlasSrv); rel(m_atlasTex);
	for (uint32_t i = 0; i < kInstRing; ++i) { rel(m_instSrv[i]); rel(m_instBuf[i]); }
	m_instRingIdx = 0u;
	rel(m_cb); rel(m_identIdsVb); rel(m_il); rel(m_psOutline); rel(m_ps); rel(m_vs);
	m_glyphs.clear();
	m_atlasCpu.clear();
	m_atlasDirty       = false;
	m_dirtyY0          = 0u;
	m_dirtyY1          = 0u;
	m_insts.clear();
	m_cachedFrameSeq   = 0u;
	m_cachedInstCount  = 0u;
	m_cachedVpH        = 0u;
	m_cachedBatchCount = 0u;
	m_initOk = false;
	m_dev = nullptr;
}

const WorldTextGpuRenderer::GlyphInfo &WorldTextGpuRenderer::GetOrRasterizeGlyph(wchar_t ch, bool &dirtyOut)
{
	const uint32_t key = static_cast<uint32_t>(ch);
	auto it = m_glyphs.find(key);
	if (it != m_glyphs.end()) return it->second;

	GlyphInfo g{};
	HDC hdc = static_cast<HDC>(m_hdc);
	if (!hdc || !m_dibBits) {
		g.advance = 7.0f;
		return m_glyphs.emplace(key, g).first->second;
	}

	HFONT fbFont = nullptr;
	bool missingInFont = false;
	if (ch > 0x7Fu) {
		WORD gIdx = 0u;
		if (GetGlyphIndicesW(hdc, &ch, 1, &gIdx, GGI_MARK_NONEXISTING_GLYPHS) == 1u && gIdx == 0xFFFFu) {
			missingInFont = true;
			if (_wcsicmp(m_fontFace, L"Arial") != 0) {
				fbFont = CreateFontW(m_fontPx, 0, 0, 0, static_cast<int>(m_fontWeight), m_fontItalic ? TRUE : FALSE, FALSE, FALSE,
				                     DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, m_fontQuality,
				                     DEFAULT_PITCH | FF_SWISS, L"Arial");
				if (fbFont) {
					SelectObject(hdc, fbFont);
					WORD fbIdx = 0u;
					if (GetGlyphIndicesW(hdc, &ch, 1, &fbIdx, GGI_MARK_NONEXISTING_GLYPHS) == 1u && fbIdx != 0xFFFFu)
						missingInFont = false;
				}
			}
		}
	}

	static constexpr MAT2 kIdentMat2 = { { 0, 1 }, { 0, 0 }, { 0, 0 }, { 0, 1 } };
	GLYPHMETRICS gm{};
	ABC abc{};
	if (missingInFont) {
		// GDI font linking (e.g. CJK ideographs linked from Arial -> SimSun/YaHei): GetGlyphOutlineW does NOT font-link!
		SIZE sz{};
		g.advance = GetTextExtentPoint32W(hdc, &ch, 1, &sz) ? static_cast<float>(sz.cx) : static_cast<float>(m_fontPx);
	} else if (GetGlyphOutlineW(hdc, ch, GGO_METRICS, &gm, 0u, nullptr, &kIdentMat2) != GDI_ERROR && gm.gmCellIncX > 0) {
		g.advance = static_cast<float>(gm.gmCellIncX);
	} else if (GetCharABCWidthsW(hdc, ch, ch, &abc)) {
		g.advance = static_cast<float>(abc.abcA + static_cast<int>(abc.abcB) + abc.abcC);
	} else {
		SIZE sz{};
		g.advance = GetTextExtentPoint32W(hdc, &ch, 1, &sz) ? static_cast<float>(sz.cx) : 7.0f;
	}

	constexpr int kDibS = 64;
	constexpr int kPadX = 8;
	constexpr int kPadY = 4;
	memset(m_dibBits, 0, kDibS * kDibS * 4u);
	ExtTextOutW(hdc, kPadX, kPadY, 0, nullptr, &ch, 1, nullptr);
	GdiFlush();
	if (fbFont) {
		SelectObject(hdc, static_cast<HFONT>(m_hfont));
		DeleteObject(fbFont);
	}

	int minX = kDibS, minY = kDibS, maxX = -1, maxY = -1;
	for (int y = 0; y < kDibS; ++y) {
		const uint32_t *row = m_dibBits + static_cast<size_t>(y) * kDibS;
		for (int x = 0; x < kDibS; ++x) {
			if ((row[x] & 0x00FFFFFFu) != 0u) {
				if (x < minX) minX = x;
				if (x > maxX) maxX = x;
				if (y < minY) minY = y;
				if (y > maxY) maxY = y;
			}
		}
	}
	if (maxX < minX || maxY < minY) {
		g.hasBitmap = false;
		return m_glyphs.emplace(key, g).first->second;
	}

	// Pad by 1 px on all sides for crisp baked 1px black outline matching vanilla SA-MP CFonts.
	const uint32_t gw   = static_cast<uint32_t>(maxX - minX + 1);
	const uint32_t gh   = static_cast<uint32_t>(maxY - minY + 1);
	const uint32_t cw   = gw + 2u;
	const uint32_t chPx = gh + 2u;

	if (m_shelfX + cw + 1u >= kAtlasSize) {
		m_shelfX = 1u;
		m_shelfY += m_shelfH + 1u;
		m_shelfH = 0u;
	}
	if (m_shelfY + chPx + 1u >= kAtlasSize) {
		g.hasBitmap = false;
		return m_glyphs.emplace(key, g).first->second;
	}

	const uint32_t ax = m_shelfX;
	const uint32_t ay = m_shelfY;
	m_shelfX += cw + 1u;
	if (chPx > m_shelfH) m_shelfH = chPx;

	auto sampleSrc = [&](int x, int y) -> uint8_t {
		if (x < 0 || y < 0 || x >= static_cast<int>(gw) || y >= static_cast<int>(gh)) return 0u;
		const uint32_t p = m_dibBits[static_cast<size_t>(minY + y) * kDibS + static_cast<size_t>(minX + x)];
		const uint32_t r = (p >> 16) & 0xFFu;
		const uint32_t gr = (p >> 8) & 0xFFu;
		const uint32_t b = p & 0xFFu;
		return static_cast<uint8_t>((77u * r + 150u * gr + 29u * b + 128u) >> 8);
	};

	for (uint32_t py = 0; py < chPx; ++py) {
		for (uint32_t px = 0; px < cw; ++px) {
			const int sx = static_cast<int>(px) - 1;
			const int sy = static_cast<int>(py) - 1;
			const uint8_t center = sampleSrc(sx, sy);
			// Crisp 4-way 1px outline matching vanilla SA-MP CFonts::DrawText (±1,0 and 0,±1).
			uint8_t outline = center;
			const uint8_t nL = sampleSrc(sx - 1, sy);
			const uint8_t nR = sampleSrc(sx + 1, sy);
			const uint8_t nU = sampleSrc(sx, sy - 1);
			const uint8_t nD = sampleSrc(sx, sy + 1);
			if (nL > outline) outline = nL;
			if (nR > outline) outline = nR;
			if (nU > outline) outline = nU;
			if (nD > outline) outline = nD;
			const size_t dst = ((static_cast<size_t>(ay + py) * kAtlasSize) + (ax + px)) * 4u;
			m_atlasCpu[dst + 0] = center;
			m_atlasCpu[dst + 1] = outline;
			m_atlasCpu[dst + 2] = 255u;
			m_atlasCpu[dst + 3] = 255u;
		}
	}

	constexpr float kInv = 1.0f / static_cast<float>(kAtlasSize);
	g.u0        = static_cast<float>(ax) * kInv;
	g.v0        = static_cast<float>(ay) * kInv;
	g.u1        = static_cast<float>(ax + cw) * kInv;
	g.v1        = static_cast<float>(ay + chPx) * kInv;
	g.w         = static_cast<float>(cw);
	g.h         = static_cast<float>(chPx);
	g.bearingX  = static_cast<float>(minX - kPadX) - 1.0f;
	g.bearingY  = static_cast<float>(minY - kPadY) - 1.0f;
	g.hasBitmap = true;

	if (!m_atlasDirty) {
		m_dirtyY0 = ay;
		m_dirtyY1 = ay + chPx;
	} else {
		if (ay < m_dirtyY0) m_dirtyY0 = ay;
		if (ay + chPx > m_dirtyY1) m_dirtyY1 = ay + chPx;
	}
	m_atlasDirty = true;
	dirtyOut = true;
	return m_glyphs.emplace(key, g).first->second;
}

void WorldTextGpuRenderer::UploadAtlas(ID3D11DeviceContext *ctx)
{
	if (!m_atlasDirty || !m_atlasTex || m_atlasCpu.empty()) return;
	const uint32_t y0 = (m_dirtyY0 < kAtlasSize) ? m_dirtyY0 : 0u;
	const uint32_t y1 = (m_dirtyY1 <= kAtlasSize) ? m_dirtyY1 : kAtlasSize;
	if (y1 > y0) {
		const D3D11_BOX box{ 0u, y0, 0u, kAtlasSize, y1, 1u };
		ctx->UpdateSubresource(m_atlasTex, 0u, &box,
		                       m_atlasCpu.data() + static_cast<size_t>(y0) * kAtlasSize * 4u,
		                       kAtlasSize * 4u, 0u);
	}
	m_atlasDirty = false;
	m_dirtyY0    = 0u;
	m_dirtyY1    = 0u;
}

void WorldTextGpuRenderer::AppendAnchorInstances(const WorldTextAnchor &a)
{
	if ((a.flags & kWorldTextFlagHealthBar) != 0u) {
		if (a.health <= 0.0f) return;
		const float hp = (a.health > 100.0f) ? 100.0f : a.health;
		const float ar = (a.armor  > 100.0f) ? 100.0f : a.armor;
		constexpr float kWhiteUv = 0.5f / static_cast<float>(kAtlasSize);

		auto emitBar = [&](float yTop, float val, uint32_t bgArgb, uint32_t fillArgb) {
			auto emitRect = [&](float x0, float y0, float w, float h, uint32_t argb) {
				if (w <= 0.0f || h <= 0.0f || m_insts.size() >= m_maxGlyphInsts) return;
				GlyphInstance inst{};
				inst.worldPos[0]    = a.pos[0];         inst.worldPos[1]    = a.pos[1];         inst.worldPos[2]    = a.pos[2];
				inst.colorRgba      = ArgbToRgba(argb);
				inst.pxOffset[0]    = x0;               inst.pxOffset[1]    = y0;
				inst.pxSize[0]      = w;                inst.pxSize[1]      = h;
				inst.uvRect[0]      = kWhiteUv;         inst.uvRect[1]      = kWhiteUv;
				inst.uvRect[2]      = kWhiteUv;         inst.uvRect[3]      = kWhiteUv;
				inst.shadowAmt      = 0.0f;
				inst.negDeltaPos[0] = a.negDeltaPos[0]; inst.negDeltaPos[1] = a.negDeltaPos[1]; inst.negDeltaPos[2] = a.negDeltaPos[2];
				m_insts.push_back(inst);
			};
			// Exact samp.dll CPlayerTags::DrawHealthBar pixel geometry (outer [-20..+21]x6, inner [-19..+19]x4, fill = val*0.38461539).
			emitRect(-20.0f, yTop,        41.0f, 6.0f, 0xFF000000u);
			emitRect(-19.0f, yTop + 1.0f, 38.0f, 4.0f, bgArgb);
			emitRect(-19.0f, yTop + 1.0f, val * 0.38461539f, 4.0f, fillArgb);
		};

		if (ar > 0.0f) {
			emitBar(18.0f, ar, 0xFF282828u, 0xFFC8C8C8u);
			emitBar(26.0f, hp, 0xFF4B0B14u, 0xFFB92228u);
		} else {
			emitBar(18.0f, hp, 0xFF4B0B14u, 0xFFB92228u);
		}
		return;
	}

	wchar_t wbuf[168]{};
	const int wlen = MultiByteToWideChar(CP_ACP, 0, a.text, -1, wbuf, 167);
	if (wlen <= 1) return;
	const int nChars = wlen - 1;

	// Pass 1: count lines & measure pixel width of each line (ignoring {RRGGBB} tags).
	static constexpr int kMaxLines = 12;
	float lineWidths[kMaxLines]{};
	int   lineStarts[kMaxLines]{};
	int   lineEnds[kMaxLines]{};
	int   numLines = 0;

	bool dirty = false;
	int curStart = 0;
	float curW = 0.0f;
	for (int i = 0; i <= nChars; ++i) {
		if (i == nChars || wbuf[i] == L'\n') {
			if (numLines < kMaxLines) {
				lineStarts[numLines] = curStart;
				lineEnds[numLines]   = i;
				lineWidths[numLines] = curW;
				++numLines;
			}
			curStart = i + 1;
			curW = 0.0f;
			continue;
		}
		if (wbuf[i] == L'\r') continue;
		uint32_t dummyCol = 0;
		if (wbuf[i] == L'{' && ParseInlineColor(wbuf + i, nChars - i, 255u, dummyCol)) {
			i += 7;
			continue;
		}
		const GlyphInfo &g = GetOrRasterizeGlyph(wbuf[i], dirty);
		curW += g.advance;
	}
	if (numLines == 0) return;

	const uint32_t baseRgba  = ArgbToRgba(a.color);
	const uint32_t alphaByte = (baseRgba >> 24) & 0xFFu;
	uint32_t curRgba = baseRgba;
	const float shadowAmt = (a.flags & kWorldTextFlagShadow) ? 1.0f : 0.0f;
	const float totalH = static_cast<float>(numLines) * m_lineHeight;
	// samp.dll CPlayerTags::DrawHealthBar draws the HP bar at screenY + 18..24 px from the shared
	// (pos.z + 0.20 + dist * 0.0475) anchor. Align nametag bottom cleanly 3 px above screenY + 18 px
	// so it sits pixel-perfect above the HP bar at every resolution (720p / 1080p / 1440p).
	const float startY = (a.flags & kWorldTextFlagNameTag)
		? floorf(15.0f - totalH)
		: -floorf(totalH * 0.5f);

	for (int li = 0; li < numLines; ++li) {
		float penX = -floorf(lineWidths[li] * 0.5f);
		const float penY = startY + static_cast<float>(li) * m_lineHeight;
		for (int i = lineStarts[li]; i < lineEnds[li]; ++i) {
			if (wbuf[i] == L'\r') continue;
			uint32_t nextCol = 0;
			if (wbuf[i] == L'{' && ParseInlineColor(wbuf + i, lineEnds[li] - i, alphaByte, nextCol)) {
				curRgba = nextCol;
				i += 7;
				continue;
			}
			const GlyphInfo &g = GetOrRasterizeGlyph(wbuf[i], dirty);
			if (g.hasBitmap && m_insts.size() < m_maxGlyphInsts) {
				GlyphInstance inst{};
				inst.worldPos[0]    = a.pos[0];         inst.worldPos[1]    = a.pos[1];         inst.worldPos[2]    = a.pos[2];
				inst.colorRgba      = curRgba;
				inst.pxOffset[0]    = floorf(penX + g.bearingX + 0.5f);
				inst.pxOffset[1]    = floorf(penY + g.bearingY + 0.5f);
				inst.pxSize[0]      = g.w;
				inst.pxSize[1]      = g.h;
				inst.uvRect[0]      = g.u0;
				inst.uvRect[1]      = g.v0;
				inst.uvRect[2]      = g.u1;
				inst.uvRect[3]      = g.v1;
				inst.shadowAmt      = shadowAmt;
				inst.negDeltaPos[0] = a.negDeltaPos[0]; inst.negDeltaPos[1] = a.negDeltaPos[1]; inst.negDeltaPos[2] = a.negDeltaPos[2];
				m_insts.push_back(inst);
			}
			penX += g.advance;
		}
	}
}

void WorldTextGpuRenderer::UpdateReplayClCb(ID3D11DeviceContext *immCtx, const D3DMATRIX &view,
                                            const D3DMATRIX &proj, uint32_t vpW, uint32_t vpH,
                                            float subTickBackAlpha, uint32_t *outMaps)
{
	if (!immCtx || !m_cb || vpW == 0u || vpH == 0u) return;
	WorldTextCb cb{};
	MulMat4(view, proj, cb.viewProj);
	cb.viewport[0]     = static_cast<float>(vpW);
	cb.viewport[1]     = static_cast<float>(vpH);
	cb.invViewport[0]  = 1.0f / static_cast<float>(vpW);
	cb.invViewport[1]  = 1.0f / static_cast<float>(vpH);
	cb.motionParams[0] = subTickBackAlpha;
	D3D11_MAPPED_SUBRESOURCE mr{};
	if (SUCCEEDED(immCtx->Map(m_cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &mr))) {
		if (mr.pData) memcpy(mr.pData, &cb, sizeof(cb));
		immCtx->Unmap(m_cb, 0);
		if (outMaps) ++(*outMaps);
	}
}

void WorldTextGpuRenderer::Draw(ID3D11DeviceContext *ctx, const D3DMATRIX &view, const D3DMATRIX &proj,
                                uint32_t vpW, uint32_t vpH,
                                const WorldTextAnchor *anchors, uint32_t anchorCount,
                                float subTickBackAlpha,
                                uint64_t frameSeq, bool recordingCl,
                                bool *outClUsed, bool *outClAbort)
{
	if (!ctx || !anchors || anchorCount == 0u || vpW == 0u || vpH == 0u) return;

	uint32_t drawStartInst = 0u;
	uint32_t drawInstCount = 0u;

	if (recordingCl) {
		SampWorldFontSpec wantSpec{};
		ResolveWorldFontSpec(vpH, wantSpec);
		const bool cacheReady = m_initOk && (m_fontGen == wantSpec.generation) && (m_fontPx == wantSpec.lfHeight) &&
		                        !m_atlasDirty && (frameSeq != 0u) && (m_cachedFrameSeq == frameSeq) && (m_cachedVpH == vpH);
		if (!cacheReady) {
			if (outClAbort) *outClAbort = true;
			return;
		}
		bool found = false;
		for (uint32_t bi = 0u; bi < m_cachedBatchCount; ++bi) {
			if (m_cachedBatches[bi].ptr == anchors && m_cachedBatches[bi].anchorCount == anchorCount) {
				drawStartInst = m_cachedBatches[bi].startInst;
				drawInstCount = m_cachedBatches[bi].instCount;
				found         = true;
				break;
			}
		}
		if (!found) {
			if (outClAbort) *outClAbort = true;
			return;
		}
		if (drawInstCount == 0u)
			return;
		if (outClUsed) *outClUsed = true;
	} else {
		if (!EnsureResources(vpH)) return;

		bool cacheHit = false;
		if (frameSeq != 0u && m_cachedFrameSeq == frameSeq && m_cachedVpH == vpH && !m_atlasDirty) {
			for (uint32_t bi = 0u; bi < m_cachedBatchCount; ++bi) {
				if (m_cachedBatches[bi].ptr == anchors && m_cachedBatches[bi].anchorCount == anchorCount) {
					drawStartInst = m_cachedBatches[bi].startInst;
					drawInstCount = m_cachedBatches[bi].instCount;
					cacheHit      = true;
					break;
				}
			}
		}

		if (cacheHit) {
			if (drawInstCount == 0u) return;
		} else {
			if (frameSeq == 0u || m_cachedFrameSeq != frameSeq || m_cachedVpH != vpH ||
			    m_cachedBatchCount >= kMaxCachedBatches) {
				m_insts.clear();
				m_cachedFrameSeq   = frameSeq;
				m_cachedVpH        = vpH;
				m_cachedInstCount  = 0u;
				m_cachedBatchCount = 0u;
			}
			const uint32_t startInst = static_cast<uint32_t>(m_insts.size());
			for (uint32_t i = 0u; i < anchorCount; ++i) {
				AppendAnchorInstances(anchors[i]);
				if (m_insts.size() >= m_maxGlyphInsts) break;
			}
			const uint32_t batchCount = static_cast<uint32_t>(m_insts.size()) - startInst;
			if (frameSeq != 0u && m_cachedBatchCount < kMaxCachedBatches) {
				m_cachedBatches[m_cachedBatchCount++] = { anchors, anchorCount, startInst, batchCount };
				m_cachedInstCount = static_cast<uint32_t>(m_insts.size());
			}
			UploadAtlas(ctx);
			if (batchCount == 0u) return;

			if (m_useDefaultInstBuf) {
				m_instRingIdx = (m_instRingIdx + 1u) % kInstRing;
				const D3D11_BOX bx{ 0u, 0u, 0u, static_cast<UINT>(m_insts.size() * sizeof(GlyphInstance)), 1u, 1u };
				ctx->UpdateSubresource(m_instBuf[m_instRingIdx], 0u, &bx, m_insts.data(), 0u, 0u);
			} else {
				D3D11_MAPPED_SUBRESOURCE mr{};
				if (SUCCEEDED(ctx->Map(m_instBuf[0], 0, D3D11_MAP_WRITE_DISCARD, 0, &mr))) {
					const bool ok = (mr.pData != nullptr);
					if (ok) memcpy(mr.pData, m_insts.data(), m_insts.size() * sizeof(GlyphInstance));
					ctx->Unmap(m_instBuf[0], 0);
					if (!ok) return;
				} else {
					return;
				}
			}
			drawStartInst = startInst;
			drawInstCount = batchCount;
		}

		WorldTextCb cb{};
		MulMat4(view, proj, cb.viewProj);
		cb.viewport[0]     = static_cast<float>(vpW);
		cb.viewport[1]     = static_cast<float>(vpH);
		cb.invViewport[0]  = 1.0f / static_cast<float>(vpW);
		cb.invViewport[1]  = 1.0f / static_cast<float>(vpH);
		cb.motionParams[0] = subTickBackAlpha;
		D3D11_MAPPED_SUBRESOURCE mr{};
		if (SUCCEEDED(ctx->Map(m_cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &mr))) {
			const bool ok = (mr.pData != nullptr);
			if (ok) memcpy(mr.pData, &cb, sizeof(cb));
			ctx->Unmap(m_cb, 0);
			if (!ok) return;
		} else {
			return;
		}
	}

	const float bf[4] = { 0, 0, 0, 0 };
	const UINT stride = sizeof(uint32_t);
	const UINT offset = 0u;
	ctx->IASetInputLayout(m_il);
	ctx->IASetVertexBuffers(0, 1, &m_identIdsVb, &stride, &offset);
	ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
	ctx->VSSetShader(m_vs, nullptr, 0);
	ctx->PSSetShader(m_ps, nullptr, 0);
	ctx->VSSetConstantBuffers(0, 1, &m_cb);
	ID3D11ShaderResourceView *curInstSrv = m_instSrv[m_useDefaultInstBuf ? m_instRingIdx : 0u];
	ctx->VSSetShaderResources(0, 1, &curInstSrv);
	ctx->PSSetShaderResources(1, 1, &m_atlasSrv);
	ctx->PSSetSamplers(0, 1, &m_sampler);
	ctx->OMSetBlendState(m_blend, bf, 0xFFFFFFFFu);
	ctx->OMSetDepthStencilState(m_dsOff, 0);
	ctx->RSSetState(m_rsNoCull);

	// 2-pass outline -> fill matches vanilla SA-MP CFonts so a glyph's outline never cuts into the previous glyph.
	if (m_psOutline) {
		ctx->PSSetShader(m_psOutline, nullptr, 0);
		ctx->DrawInstanced(4u, drawInstCount, 0u, drawStartInst);
	}
	ctx->PSSetShader(m_ps, nullptr, 0);
	ctx->DrawInstanced(4u, drawInstCount, 0u, drawStartInst);

	ID3D11ShaderResourceView *nullSrvs[2] = { nullptr, nullptr };
	ctx->VSSetShaderResources(0, 1, nullSrvs);
	ctx->PSSetShaderResources(1, 1, nullSrvs);
}

} // namespace mc::gfx
