// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "overlay_renderer.h"
#include "overlay_renderer_internal.h"
#include "overlay_controller.h"
#include "../gfx/d3d11_shaders.h"
#include "../gfx/shader_cache.h"
#include "../core/config.h"
#include "../core/debug_diag.h"
#include "../core/log.h"
#include "../sim/subtick_engine.h"

#include <algorithm>
#include <d3dcompiler.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

namespace mc::ui {

namespace {

constexpr uint32_t kColHudOutline = 0xE0000000u;
constexpr uint32_t kColHudValue   = 0xFAFAF7F5u;
constexpr uint32_t kColHudLabel   = 0xFAD6CCC2u;
constexpr uint32_t kColHudWarn    = 0xFA3BA9E5u;

constexpr uint32_t kHudFontAtlasX = 8u;
constexpr uint32_t kHudFontAtlasY = 0u;

static const uint8_t kFont5x7[95][5] = {
	{0x00,0x00,0x00,0x00,0x00},{0x00,0x00,0x5F,0x00,0x00},{0x00,0x07,0x00,0x07,0x00},{0x14,0x7F,0x14,0x7F,0x14},
	{0x24,0x2A,0x7F,0x2A,0x12},{0x23,0x13,0x08,0x64,0x62},{0x36,0x49,0x55,0x22,0x50},{0x00,0x05,0x03,0x00,0x00},
	{0x00,0x1C,0x22,0x41,0x00},{0x00,0x41,0x22,0x1C,0x00},{0x14,0x08,0x3E,0x08,0x14},{0x08,0x08,0x3E,0x08,0x08},
	{0x00,0x50,0x30,0x00,0x00},{0x08,0x08,0x08,0x08,0x08},{0x00,0x60,0x60,0x00,0x00},{0x20,0x10,0x08,0x04,0x02},
	{0x3E,0x51,0x49,0x45,0x3E},{0x00,0x42,0x7F,0x40,0x00},{0x42,0x61,0x51,0x49,0x46},{0x21,0x41,0x45,0x4B,0x31},
	{0x18,0x14,0x12,0x7F,0x10},{0x27,0x45,0x45,0x45,0x39},{0x3C,0x4A,0x49,0x49,0x30},{0x01,0x71,0x09,0x05,0x03},
	{0x36,0x49,0x49,0x49,0x36},{0x06,0x49,0x49,0x29,0x1E},{0x00,0x36,0x36,0x00,0x00},{0x00,0x56,0x36,0x00,0x00},
	{0x08,0x14,0x22,0x41,0x00},{0x14,0x14,0x14,0x14,0x14},{0x00,0x41,0x22,0x14,0x08},{0x02,0x01,0x51,0x09,0x06},
	{0x3E,0x41,0x5D,0x55,0x1E},{0x7E,0x11,0x11,0x11,0x7E},{0x7F,0x49,0x49,0x49,0x36},{0x3E,0x41,0x41,0x41,0x22},
	{0x7F,0x41,0x41,0x22,0x1C},{0x7F,0x49,0x49,0x49,0x41},{0x7F,0x09,0x09,0x09,0x01},{0x3E,0x41,0x49,0x49,0x7A},
	{0x7F,0x08,0x08,0x08,0x7F},{0x00,0x41,0x7F,0x41,0x00},{0x20,0x40,0x41,0x3F,0x01},{0x7F,0x08,0x14,0x22,0x41},
	{0x7F,0x40,0x40,0x40,0x40},{0x7F,0x02,0x0C,0x02,0x7F},{0x7F,0x04,0x08,0x10,0x7F},{0x3E,0x41,0x41,0x41,0x3E},
	{0x7F,0x09,0x09,0x09,0x06},{0x3E,0x41,0x51,0x21,0x5E},{0x7F,0x09,0x19,0x29,0x46},{0x46,0x49,0x49,0x49,0x31},
	{0x01,0x01,0x7F,0x01,0x01},{0x3F,0x40,0x40,0x40,0x3F},{0x1F,0x20,0x40,0x20,0x1F},{0x3F,0x40,0x38,0x40,0x3F},
	{0x63,0x14,0x08,0x14,0x63},{0x07,0x08,0x70,0x08,0x07},{0x61,0x51,0x49,0x45,0x43},{0x00,0x7F,0x41,0x41,0x00},
	{0x02,0x04,0x08,0x10,0x20},{0x00,0x41,0x41,0x7F,0x00},{0x04,0x02,0x01,0x02,0x04},{0x40,0x40,0x40,0x40,0x40},
	{0x00,0x01,0x02,0x04,0x00},{0x20,0x54,0x54,0x54,0x78},{0x7F,0x48,0x44,0x44,0x38},{0x38,0x44,0x44,0x44,0x20},
	{0x38,0x44,0x44,0x48,0x7F},{0x38,0x54,0x54,0x54,0x18},{0x08,0x7E,0x09,0x01,0x02},{0x0C,0x52,0x52,0x52,0x3E},
	{0x7F,0x08,0x04,0x04,0x78},{0x00,0x44,0x7D,0x40,0x00},{0x20,0x40,0x44,0x3D,0x00},{0x7F,0x10,0x28,0x44,0x00},
	{0x00,0x41,0x7F,0x40,0x00},{0x7C,0x04,0x18,0x04,0x78},{0x7C,0x08,0x04,0x04,0x78},{0x38,0x44,0x44,0x44,0x38},
	{0x7C,0x14,0x14,0x14,0x08},{0x08,0x14,0x14,0x18,0x7C},{0x7C,0x08,0x04,0x04,0x08},{0x48,0x54,0x54,0x54,0x20},
	{0x04,0x3F,0x44,0x40,0x20},{0x3C,0x40,0x40,0x20,0x7C},{0x1C,0x20,0x40,0x20,0x1C},{0x3C,0x40,0x30,0x40,0x3C},
	{0x44,0x28,0x10,0x28,0x44},{0x0C,0x50,0x50,0x50,0x3C},{0x44,0x64,0x54,0x4C,0x44},{0x00,0x08,0x36,0x41,0x00},
	{0x00,0x00,0x7F,0x00,0x00},{0x00,0x41,0x36,0x08,0x00},{0x10,0x08,0x08,0x10,0x08},
};

struct alignas(16) UiCb {
	float invViewport[2];
	float pad[2];
};

#if !defined(MC_HAS_PRECOMPILED_SHADERS)
static const char kUiSdfShaderSrc[] = R"(
cbuffer UiCb : register(b0) {
	float2 g_invViewport;
	float2 g_pad;
};
Texture2D<float4> g_atlas : register(t0);
SamplerState      g_samp  : register(s0);

struct VsIn {
	float2 pos    : POSITION;
	float2 uv     : TEXCOORD0;
	float4 params : TEXCOORD1;
	float4 col    : COLOR0;
};
struct VsOut {
	float4 pos    : SV_POSITION;
	float2 uv     : TEXCOORD0;
	float4 params : TEXCOORD1;
	float4 col    : COLOR0;
};

VsOut OvVSMain(VsIn i) {
	VsOut o;
	float2 ndc = float2(i.pos.x * g_invViewport.x * 2.0f - 1.0f,
	                    1.0f - i.pos.y * g_invViewport.y * 2.0f);
	o.pos    = float4(ndc, 0.0f, 1.0f);
	o.uv     = i.uv;
	o.params = i.params;
	o.col    = i.col;
	return o;
}

float4 OvPSMain(VsOut i) : SV_TARGET {
	if (i.params.w < -1.5f) {
		float s = saturate(i.uv.x);
		return float4(i.col.rgb, i.col.a * s * s);
	}
	if (i.params.w < 0.0f) {
		float4 t = g_atlas.Sample(g_samp, i.uv);
		return float4(i.col.rgb * t.rgb, i.col.a * t.a);
	}
	float2 he  = i.params.xy;
	float  rad = min(i.params.z, min(he.x, he.y));
	float2 q   = abs(i.uv) - (he - rad);
	float  d   = length(max(q, 0.0f)) + min(max(q.x, q.y), 0.0f) - rad;
	float  cov;
	if (i.params.w > 0.0f) {
		float halfSw = max(i.params.w * 0.5f, 0.55f);
		float aa = 0.50f;
		cov = 1.0f - smoothstep(halfSw - aa, halfSw + aa, abs(d + halfSw));
	} else {
		float aa = 0.55f;
		cov = 1.0f - smoothstep(-aa, aa, d);
	}
	return float4(i.col.rgb, i.col.a * cov);
}
)";
#else
static const char kUiSdfShaderSrc[] = "";
#endif

bool IsHudValueChar(const char *line, int len, int i, unsigned char c)
{
	if (c == '.')
		return i > 0 && line[i - 1] >= '0' && line[i - 1] <= '9' &&
		       !(line[i - 1] == '0' && (i + 2) < len && line[i + 1] == '1' && line[i + 2] == '%');
	if (!(c >= '0' && c <= '9')) return false;
	if (c == '1' && (i + 1) < len && line[i + 1] == '%') return false;
	if (c == '0' && (i + 3) < len && line[i + 1] == '.' && line[i + 2] == '1' && line[i + 3] == '%') return false;
	if (i > 0 && (line[i - 1] == 'L' || line[i - 1] == 'l') && (i == 1 || line[i - 2] == ' ')) return false;
	return true;
}

size_t Utf8CharLen(unsigned char lead)
{
	if ((lead & 0x80u) == 0u) return 1u;
	if ((lead & 0xE0u) == 0xC0u) return 2u;
	if ((lead & 0xF0u) == 0xE0u) return 3u;
	if ((lead & 0xF8u) == 0xF0u) return 4u;
	return 1u;
}

detail::NativeUiRenderer g_renderer;

} // namespace

namespace detail {

bool NativeUiRenderer::EnsureInit(ID3D11Device *dev)
{
	if (m_initOk && m_dev == dev) return true;
	if (m_dev != dev) Shutdown();
	if (!dev) return false;
	m_dev = dev;

	std::vector<uint8_t> vsb, psb;
	if (!mc::gfx::CompileHlsl(kUiSdfShaderSrc, sizeof(kUiSdfShaderSrc) - 1, "OvVSMain", "vs_4_0", vsb) ||
	    !mc::gfx::CompileHlsl(kUiSdfShaderSrc, sizeof(kUiSdfShaderSrc) - 1, "OvPSMain", "ps_4_0", psb)) {
		return false;
	}
	mc::gfx::ShaderCacheFlush();

	static const D3D11_INPUT_ELEMENT_DESC kElems[4] = {
		{ "POSITION", 0, DXGI_FORMAT_R32G32_FLOAT,       0, 0,  D3D11_INPUT_PER_VERTEX_DATA, 0 },
		{ "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0, 8,  D3D11_INPUT_PER_VERTEX_DATA, 0 },
		{ "TEXCOORD", 1, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 16, D3D11_INPUT_PER_VERTEX_DATA, 0 },
		{ "COLOR",    0, DXGI_FORMAT_R8G8B8A8_UNORM,     0, 32, D3D11_INPUT_PER_VERTEX_DATA, 0 },
	};
	HRESULT hr = dev->CreateInputLayout(kElems, 4, vsb.data(), vsb.size(), &m_il);
	if (SUCCEEDED(hr)) hr = dev->CreateVertexShader(vsb.data(), vsb.size(), nullptr, &m_vs);
	if (SUCCEEDED(hr)) hr = dev->CreatePixelShader(psb.data(), psb.size(), nullptr, &m_ps);
	if (FAILED(hr)) { Shutdown(); return false; }

	D3D11_BUFFER_DESC cbd{};
	cbd.ByteWidth = sizeof(UiCb); cbd.Usage = D3D11_USAGE_DYNAMIC;
	cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER; cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
	if (FAILED(dev->CreateBuffer(&cbd, nullptr, &m_cb))) { Shutdown(); return false; }

	D3D11_BUFFER_DESC vbd{};
	vbd.ByteWidth = kMaxVerts * sizeof(UiVert); vbd.Usage = D3D11_USAGE_DYNAMIC;
	vbd.BindFlags = D3D11_BIND_VERTEX_BUFFER; vbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
	if (FAILED(dev->CreateBuffer(&vbd, nullptr, &m_vb))) { Shutdown(); return false; }
	vbd.ByteWidth = kMaxHudVerts * sizeof(UiVert);
	if (FAILED(dev->CreateBuffer(&vbd, nullptr, &m_hudVb))) { Shutdown(); return false; }

	D3D11_TEXTURE2D_DESC td{};
	td.Width = kAtlasW; td.Height = kAtlasH; td.MipLevels = 1; td.ArraySize = 1;
	td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
	td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
	if (FAILED(dev->CreateTexture2D(&td, nullptr, &m_atlasTex)) ||
	    FAILED(dev->CreateShaderResourceView(m_atlasTex, nullptr, &m_atlasSrv))) {
		Shutdown();
		return false;
	}

	D3D11_SAMPLER_DESC sd{};
	sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
	sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
	dev->CreateSamplerState(&sd, &m_smp);

	D3D11_BLEND_DESC bd{};
	bd.RenderTarget[0].BlendEnable           = TRUE;
	bd.RenderTarget[0].SrcBlend              = D3D11_BLEND_SRC_ALPHA;
	bd.RenderTarget[0].DestBlend             = D3D11_BLEND_INV_SRC_ALPHA;
	bd.RenderTarget[0].BlendOp               = D3D11_BLEND_OP_ADD;
	bd.RenderTarget[0].SrcBlendAlpha         = D3D11_BLEND_ONE;
	bd.RenderTarget[0].DestBlendAlpha        = D3D11_BLEND_INV_SRC_ALPHA;
	bd.RenderTarget[0].BlendOpAlpha          = D3D11_BLEND_OP_ADD;
	bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
	dev->CreateBlendState(&bd, &m_blend);

	D3D11_DEPTH_STENCIL_DESC dsd{};
	dsd.DepthEnable = FALSE; dsd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
	dev->CreateDepthStencilState(&dsd, &m_ds);

	D3D11_RASTERIZER_DESC rd{};
	rd.FillMode = D3D11_FILL_SOLID; rd.CullMode = D3D11_CULL_NONE; rd.DepthClipEnable = FALSE;
	dev->CreateRasterizerState(&rd, &m_rs);

	m_hdc = CreateCompatibleDC(nullptr);
	ResetAtlasAndFonts(1.0f);

	m_verts.reserve(4096);
	m_scratch.reserve(2048);
	m_hudLine[0] = m_hudDbgLine1[0] = m_hudDbgLine2[0] = '\0';
	m_lastHudTick = 0u; m_lastDebugHud = false;
	m_vbCachedCount = m_vbCacheSw = m_vbCacheSh = 0u;
	m_vbCacheValid = false;

	D3D11_FEATURE_DATA_THREADING tdFeat{};
	if (SUCCEEDED(dev->CheckFeatureSupport(D3D11_FEATURE_THREADING, &tdFeat, sizeof(tdFeat))) &&
	    tdFeat.DriverCommandLists) {
		dev->CreateDeferredContext(0, &m_defCtx);
	}
	m_initOk = true;
	return true;
}

void NativeUiRenderer::ResetAtlasAndFonts(float scale)
{
	for (int i = 0; i < kFontCount; ++i) {
		if (m_fonts[i])    { DeleteObject(m_fonts[i]);    m_fonts[i]    = nullptr; }
		if (m_cjkFonts[i]) { DeleteObject(m_cjkFonts[i]); m_cjkFonts[i] = nullptr; }
	}
	auto mkSz = [scale](float base) -> int {
		int px = static_cast<int>(floorf(base * scale + 0.5f));
		return -(px < 10 ? 10 : px);
	};
	const wchar_t *uiFace = (GetFileAttributesW(L"C:\\Windows\\Fonts\\bahnschrift.ttf") != INVALID_FILE_ATTRIBUTES)
		? L"Bahnschrift" : L"Segoe UI";
	const wchar_t *cjkFace = (GetFileAttributesW(L"C:\\Windows\\Fonts\\msyh.ttc") != INVALID_FILE_ATTRIBUTES)
		? L"Microsoft YaHei UI" : L"SimHei";
	const float sizes[kFontCount]   = { 15.5f, 14.5f, 17.0f, 23.0f, 12.5f };
	const int   weights[kFontCount] = { FW_SEMIBOLD, FW_NORMAL, FW_SEMIBOLD, FW_BOLD, FW_BOLD };
	for (int i = 0; i < kFontCount; ++i) {
		m_fonts[i] = CreateFontW(mkSz(sizes[i]), 0, 0, 0, weights[i], FALSE, FALSE, FALSE,
		                         DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
		                         ANTIALIASED_QUALITY, (i == 0) ? (FIXED_PITCH | FF_MODERN) : (DEFAULT_PITCH | FF_SWISS),
		                         (i == 0) ? L"Consolas" : uiFace);
		m_cjkFonts[i] = CreateFontW(mkSz(sizes[i]), 0, 0, 0, weights[i], FALSE, FALSE, FALSE,
		                            GB2312_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
		                            ANTIALIASED_QUALITY, DEFAULT_PITCH | FF_SWISS, cjkFace);
	}
	for (int i = 0; i < kFontCount; ++i) {
		m_ascent[i] = 11.0f; m_lineH[i] = 15.0f; m_capH[i] = 9.0f;
		if (m_hdc && m_fonts[i]) {
			SelectObject(m_hdc, m_fonts[i]);
			TEXTMETRICW tm{};
			if (GetTextMetricsW(m_hdc, &tm)) {
				m_ascent[i] = static_cast<float>(tm.tmAscent);
				m_lineH[i]  = static_cast<float>(tm.tmHeight);
				m_capH[i]   = static_cast<float>(tm.tmAscent - tm.tmInternalLeading);
			}
		}
	}
	m_fontScale = scale;
	m_glyphs.clear();
	m_atlasCpu.assign(kAtlasW * kAtlasH * 4u, 0u);
	for (uint32_t y = 0; y < 4u; ++y) {
		for (uint32_t x = 0; x < 4u; ++x) {
			const size_t idx = (static_cast<size_t>(y) * kAtlasW + x) * 4u;
			m_atlasCpu[idx + 0] = m_atlasCpu[idx + 1] = m_atlasCpu[idx + 2] = m_atlasCpu[idx + 3] = 255u;
		}
	}
	for (uint32_t g = 0; g < 95u; ++g) {
		for (uint32_t col = 0; col < 5u; ++col) {
			const uint8_t bits = kFont5x7[g][col];
			for (uint32_t row = 0; row < 7u; ++row) {
				if ((bits & (1u << row)) == 0u) continue;
				const size_t idx = (static_cast<size_t>(kHudFontAtlasY + row) * kAtlasW + (kHudFontAtlasX + g * 6u + col)) * 4u;
				m_atlasCpu[idx + 0] = m_atlasCpu[idx + 1] = m_atlasCpu[idx + 2] = m_atlasCpu[idx + 3] = 255u;
			}
		}
	}
	BakeAtlasIconsAndFlags(m_atlasCpu);
	m_shelfX = 1u; m_shelfY = 22u; m_shelfH = 0u;
	m_atlasDirty = true;
	InvalidateHudCl();
	m_vbCacheValid = false;
}

void NativeUiRenderer::InvalidateHudCl()
{
	if (m_hudCl) { m_hudCl->Release(); m_hudCl = nullptr; }
	m_hudClRtv = nullptr; m_hudClSw = m_hudClSh = m_hudClVerts = 0u;
}

void NativeUiRenderer::Shutdown()
{
	InvalidateHudCl();
	if (m_hdc) { DeleteDC(m_hdc); m_hdc = nullptr; }
	for (int i = 0; i < kFontCount; ++i) {
		if (m_fonts[i])    { DeleteObject(m_fonts[i]);    m_fonts[i]    = nullptr; }
		if (m_cjkFonts[i]) { DeleteObject(m_cjkFonts[i]); m_cjkFonts[i] = nullptr; }
	}
	auto rel = [](auto *&p) { if (p) { p->Release(); p = nullptr; } };
	rel(m_defCtx); rel(m_rs); rel(m_ds); rel(m_blend); rel(m_smp);
	rel(m_atlasSrv); rel(m_atlasTex); rel(m_hudVb); rel(m_vb); rel(m_cb);
	rel(m_ps); rel(m_vs); rel(m_il);
	m_glyphs.clear(); m_atlasCpu.clear(); m_verts.clear();
	m_hudLine[0] = m_hudDbgLine1[0] = m_hudDbgLine2[0] = '\0';
	m_lastHudTick = 0u; m_lastDebugHud = false;
	m_vbCachedCount = m_vbCacheSw = m_vbCacheSh = 0u;
	m_vbCacheValid = false; m_initOk = false; m_dev = nullptr;
}

void NativeUiRenderer::PushQuadRaw(float x, float y, float w, float h, float u0, float v0, float u1, float v1,
                                   float hx, float hy, float rad, float stroke, uint32_t col)
{
	if (m_verts.size() + 6u > kMaxVerts || (col >> 24) == 0u) return;
	const float x1 = x + w, y1 = y + h;
	m_verts.push_back({ x,  y,  u0, v0, hx, hy, rad, stroke, col });
	m_verts.push_back({ x1, y,  u1, v0, hx, hy, rad, stroke, col });
	m_verts.push_back({ x,  y1, u0, v1, hx, hy, rad, stroke, col });
	m_verts.push_back({ x1, y,  u1, v0, hx, hy, rad, stroke, col });
	m_verts.push_back({ x1, y1, u1, v1, hx, hy, rad, stroke, col });
	m_verts.push_back({ x,  y1, u0, v1, hx, hy, rad, stroke, col });
}

void NativeUiRenderer::PushAtlasQuad(float x, float y, float w, float h, float u0, float v0, float u1, float v1, uint32_t col)
{
	PushQuadRaw(x, y, w, h, u0, v0, u1, v1, 0.0f, 0.0f, 0.0f, -1.0f, col);
}

void NativeUiRenderer::PushRect(float x, float y, float w, float h, uint32_t col)
{
	constexpr float kU = 1.5f / static_cast<float>(kAtlasW);
	constexpr float kV = 1.5f / static_cast<float>(kAtlasH);
	PushAtlasQuad(x, y, w, h, kU, kV, kU, kV, col);
}

void NativeUiRenderer::PushHorizShadow(float x, float y, float w, float h, uint32_t col)
{
	PushQuadRaw(x, y, w, h, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, -2.0f, col);
}

void NativeUiRenderer::PushRoundRect(float x, float y, float w, float h, float rad, uint32_t col)
{
	if (w <= 0.0f || h <= 0.0f) return;
	const float hx = w * 0.5f, hy = h * 0.5f;
	constexpr float m = 1.0f;
	PushQuadRaw(x - m, y - m, w + m * 2.0f, h + m * 2.0f,
	            -hx - m, -hy - m, hx + m, hy + m, hx, hy, rad, 0.0f, col);
}

void NativeUiRenderer::PushRoundBorder(float x, float y, float w, float h, float rad, float strokeW, uint32_t col)
{
	if (w <= 0.0f || h <= 0.0f || strokeW <= 0.0f) return;
	const float hx = w * 0.5f, hy = h * 0.5f;
	constexpr float m = 1.0f;
	PushQuadRaw(x - m, y - m, w + m * 2.0f, h + m * 2.0f,
	            -hx - m, -hy - m, hx + m, hy + m, hx, hy, rad, strokeW, col);
}

void NativeUiRenderer::PushCircle(float cx, float cy, float r, uint32_t col)
{
	PushRoundRect(cx - r, cy - r, r * 2.0f, r * 2.0f, r, col);
}

void NativeUiRenderer::PushCircleBorder(float cx, float cy, float r, float strokeW, uint32_t col)
{
	PushRoundBorder(cx - r, cy - r, r * 2.0f, r * 2.0f, r, strokeW, col);
}

void NativeUiRenderer::PushSocialIcon(int32_t iconIdx, float x, float y, float sz, uint32_t col)
{
	if (iconIdx < 0 || iconIdx >= 4) return;
	const float bx = static_cast<float>(kSocialIconAtlasX + static_cast<uint32_t>(iconIdx) * kSocialIconStride);
	const float by = static_cast<float>(kSocialIconAtlasY);
	const float u0 = bx / static_cast<float>(kAtlasW);
	const float v0 = by / static_cast<float>(kAtlasH);
	const float u1 = (bx + static_cast<float>(kSocialIconSize)) / static_cast<float>(kAtlasW);
	const float v1 = (by + static_cast<float>(kSocialIconSize)) / static_cast<float>(kAtlasH);
	PushAtlasQuad(floorf(x + 0.5f), floorf(y + 0.5f), sz, sz, u0, v0, u1, v1, col);
}

void NativeUiRenderer::PushFlagIcon(int32_t flagIdx, float x, float y, float w, float h, uint32_t col)
{
	if (flagIdx < 0 || flagIdx >= 3) return;
	const float bx = static_cast<float>(kFlagAtlasX + static_cast<uint32_t>(flagIdx) * kFlagStride);
	const float by = static_cast<float>(kFlagAtlasY);
	const float u0 = bx / static_cast<float>(kAtlasW);
	const float v0 = by / static_cast<float>(kAtlasH);
	const float u1 = (bx + static_cast<float>(kFlagW)) / static_cast<float>(kAtlasW);
	const float v1 = (by + static_cast<float>(kFlagH)) / static_cast<float>(kAtlasH);
	PushAtlasQuad(floorf(x + 0.5f), floorf(y + 0.5f), w, h, u0, v0, u1, v1, col);
}

const GlyphMetric &NativeUiRenderer::GetGlyph(int fontIdx, wchar_t ch)
{
	const uint32_t key = (static_cast<uint32_t>(fontIdx) << 20) | static_cast<uint32_t>(ch);
	auto it = m_glyphs.find(key);
	if (it != m_glyphs.end()) return it->second;

	GlyphMetric g{};
	if (!m_hdc || fontIdx < 0 || fontIdx >= kFontCount || !m_fonts[fontIdx]) {
		g.adv = 7.0f;
		return m_glyphs.emplace(key, g).first->second;
	}
	HFONT hf = (ch >= 0x2E80 && m_cjkFonts[fontIdx]) ? m_cjkFonts[fontIdx] : m_fonts[fontIdx];
	SelectObject(m_hdc, hf);
	if (ch > 0x7Fu && hf == m_fonts[fontIdx]) {
		WORD gi = 0u;
		if (GetGlyphIndicesW(m_hdc, &ch, 1, &gi, GGI_MARK_NONEXISTING_GLYPHS) == 1u && gi == 0xFFFFu) {
			if (m_cjkFonts[fontIdx]) {
				SelectObject(m_hdc, m_cjkFonts[fontIdx]);
				if (GetGlyphIndicesW(m_hdc, &ch, 1, &gi, GGI_MARK_NONEXISTING_GLYPHS) == 1u && gi == 0xFFFFu && m_fonts[0])
					SelectObject(m_hdc, m_fonts[0]);
			} else if (m_fonts[0]) {
				SelectObject(m_hdc, m_fonts[0]);
			}
		}
	}
	static const MAT2 kId = { {0, 1}, {0, 0}, {0, 0}, {0, 1} };
	GLYPHMETRICS gm{};
	const DWORD bytes = GetGlyphOutlineW(m_hdc, ch, GGO_GRAY8_BITMAP, &gm, 0, nullptr, &kId);
	if (bytes == GDI_ERROR) {
		g.adv = 7.0f;
		return m_glyphs.emplace(key, g).first->second;
	}
	g.adv = static_cast<float>(gm.gmCellIncX);
	if (bytes == 0 || gm.gmBlackBoxX == 0 || gm.gmBlackBoxY == 0)
		return m_glyphs.emplace(key, g).first->second;

	m_scratch.resize(bytes);
	if (GetGlyphOutlineW(m_hdc, ch, GGO_GRAY8_BITMAP, &gm, bytes, m_scratch.data(), &kId) == GDI_ERROR)
		return m_glyphs.emplace(key, g).first->second;

	const uint32_t gw = gm.gmBlackBoxX, gh = gm.gmBlackBoxY;
	const uint32_t stride = (gw + 3u) & ~3u;
	if (m_shelfX + gw + 2u >= kAtlasW) {
		m_shelfX = 1u;
		m_shelfY += m_shelfH + 2u;
		m_shelfH = 0u;
	}
	if (m_shelfY + gh + 2u >= kAtlasH)
		return m_glyphs.emplace(key, g).first->second;

	const uint32_t ax = m_shelfX, ay = m_shelfY;
	m_shelfX += gw + 2u;
	if (gh > m_shelfH) m_shelfH = gh;

	for (uint32_t py = 0; py < gh; ++py) {
		for (uint32_t px = 0; px < gw; ++px) {
			const uint32_t v = m_scratch[static_cast<size_t>(py) * stride + px];
			const uint8_t a = static_cast<uint8_t>((std::min)(255u, (v * 255u + 32u) / 64u));
			const size_t dst = (static_cast<size_t>(ay + py) * kAtlasW + (ax + px)) * 4u;
			m_atlasCpu[dst + 0] = m_atlasCpu[dst + 1] = m_atlasCpu[dst + 2] = 255u;
			m_atlasCpu[dst + 3] = a;
		}
	}
	g.u0 = static_cast<float>(ax) / static_cast<float>(kAtlasW);
	g.v0 = static_cast<float>(ay) / static_cast<float>(kAtlasH);
	g.u1 = static_cast<float>(ax + gw) / static_cast<float>(kAtlasW);
	g.v1 = static_cast<float>(ay + gh) / static_cast<float>(kAtlasH);
	g.w  = static_cast<float>(gw);
	g.h  = static_cast<float>(gh);
	g.bx = static_cast<float>(gm.gmptGlyphOrigin.x);
	g.by = m_ascent[fontIdx] - static_cast<float>(gm.gmptGlyphOrigin.y);
	g.hasBmp = true;
	m_atlasDirty = true;
	return m_glyphs.emplace(key, g).first->second;
}

float NativeUiRenderer::MeasureText(int fontIdx, const char *text)
{
	if (!text || !text[0]) return 0.0f;
	wchar_t wbuf[256]{};
	const int wn = MultiByteToWideChar(CP_UTF8, 0, text, -1, wbuf, 255);
	float w = 0.0f;
	for (int i = 0; i < wn - 1; ++i)
		w += GetGlyph(fontIdx, wbuf[i]).adv;
	return w;
}

float NativeUiRenderer::PushText(int fontIdx, float x, float y, const char *text, uint32_t col)
{
	if (!text || !text[0] || (col >> 24) == 0u) return x;
	wchar_t wbuf[256]{};
	const int wn = MultiByteToWideChar(CP_UTF8, 0, text, -1, wbuf, 255);
	float penX = floorf(x + 0.5f);
	const float penY = floorf(y + 0.5f);
	for (int i = 0; i < wn - 1; ++i) {
		const GlyphMetric &g = GetGlyph(fontIdx, wbuf[i]);
		if (g.hasBmp)
			PushAtlasQuad(penX + g.bx, penY + g.by, g.w, g.h, g.u0, g.v0, g.u1, g.v1, col);
		penX += g.adv;
	}
	return penX;
}

void NativeUiRenderer::WrapTextLines(int fontIdx, const char *text, float maxW, std::vector<std::string> &outLines)
{
	outLines.clear();
	if (!text || !text[0] || maxW < 20.0f) return;
	std::string cur;
	const char *p = text;
	while (*p) {
		while (*p == ' ') ++p;
		if (!*p) break;
		const char *wStart = p;
		while (*p && *p != ' ' && *p != '\n') ++p;
		std::string word(wStart, static_cast<size_t>(p - wStart));
		std::string cand = cur.empty() ? word : (cur + " " + word);
		if (MeasureText(fontIdx, cand.c_str()) <= maxW) {
			cur = cand;
		} else if (!cur.empty() && MeasureText(fontIdx, word.c_str()) <= maxW) {
			outLines.push_back(cur);
			cur = word;
		} else {
			// CJK or extra-long token without spaces: wrap cleanly on UTF-8 codepoint boundaries.
			if (!cur.empty()) {
				std::string sep = cur + " ";
				if (MeasureText(fontIdx, sep.c_str()) < maxW) cur = sep;
				else { outLines.push_back(cur); cur.clear(); }
			}
			size_t i = 0;
			while (i < word.size()) {
				size_t cl = Utf8CharLen(static_cast<unsigned char>(word[i]));
				if (i + cl > word.size()) cl = word.size() - i;
				std::string next = cur + word.substr(i, cl);
				if (!cur.empty() && MeasureText(fontIdx, next.c_str()) > maxW) {
					outLines.push_back(cur);
					cur = word.substr(i, cl);
				} else {
					cur = next;
				}
				i += cl;
			}
		}
		if (*p == '\n') {
			outLines.push_back(cur);
			cur.clear();
			++p;
		}
	}
	if (!cur.empty()) outLines.push_back(cur);
}

float NativeUiRenderer::CenteredTextY(int fontIdx, float boxY, float boxH) const
{
	return floorf(boxY + boxH * 0.5f - (m_ascent[fontIdx] - m_capH[fontIdx] * 0.5f) + 0.5f);
}

float NativeUiRenderer::PushBitmapHudLine(UINT sw, UINT sh, float bottomY, const char *line, uint32_t labelOverrideCol,
                                          int tgLinkStart, int tgLinkLen, bool tgHovered)
{
	int len = static_cast<int>(strlen(line));
	if (len <= 0) return 0.0f;
	if (len > 140) len = 140;

	const float scale  = (static_cast<float>(len) * 12.0f > static_cast<float>(sw) - 16.0f) ? 1.0f : 2.0f;
	const float cellW  = 6.0f * scale;
	const float glyphW = 5.0f * scale;
	const float glyphH = 7.0f * scale;
	const float totalW = static_cast<float>(len) * cellW - scale;
	const float startX = floorf((static_cast<float>(sw) - totalW) * 0.5f);
	const float startY = floorf(bottomY - glyphH);

	if (tgLinkStart >= 0 && tgLinkLen > 0 && tgLinkStart + tgLinkLen <= len) {
		const float lx0 = startX + static_cast<float>(tgLinkStart) * cellW;
		const float lx1 = lx0 + static_cast<float>(tgLinkLen) * cellW - scale;
		SetHudTgLinkRect(static_cast<int32_t>(lx0), static_cast<int32_t>(startY),
		                 static_cast<int32_t>(lx1), static_cast<int32_t>(startY + glyphH),
		                 static_cast<int32_t>(sw), static_cast<int32_t>(sh));
		if (tgHovered) {
			const float uy = startY + glyphH + 2.0f;
			PushRect(lx0 - 1.0f, uy - 1.0f, (lx1 - lx0) + 2.0f, scale + 2.0f, kColHudOutline);
			PushRect(lx0, uy, lx1 - lx0, scale, kColHudValue);
		}
	}

	constexpr float kInvW = 1.0f / static_cast<float>(kAtlasW);
	constexpr float kInvH = 1.0f / static_cast<float>(kAtlasH);
	constexpr float kV0   = static_cast<float>(kHudFontAtlasY) * kInvH;
	constexpr float kV1   = static_cast<float>(kHudFontAtlasY + 7u) * kInvH;

	auto emitGlyph = [&](float x, float y, int glyphIdx, uint32_t col) {
		const float u0 = static_cast<float>(kHudFontAtlasX + static_cast<uint32_t>(glyphIdx) * 6u) * kInvW;
		const float u1 = static_cast<float>(kHudFontAtlasX + static_cast<uint32_t>(glyphIdx) * 6u + 5u) * kInvW;
		PushAtlasQuad(x, y, glyphW, glyphH, u0, kV0, u1, kV1, col);
	};

	static constexpr float kOutOff[4][2] = { {-1,0}, {1,0}, {0,-1}, {0,1} };
	for (int o = 0; o < 4; ++o) {
		for (int i = 0; i < len; ++i) {
			const unsigned char c = static_cast<unsigned char>(line[i]);
			if (c <= 32 || c > 126) continue;
			emitGlyph(startX + static_cast<float>(i) * cellW + kOutOff[o][0],
			          startY + kOutOff[o][1], c - 32, kColHudOutline);
		}
	}
	const uint32_t lblCol = (labelOverrideCol != 0u) ? labelOverrideCol : kColHudLabel;
	for (int i = 0; i < len; ++i) {
		const unsigned char c = static_cast<unsigned char>(line[i]);
		if (c <= 32 || c > 126) continue;
		const bool inHoverTg = tgHovered && tgLinkStart >= 0 && i >= tgLinkStart && i < (tgLinkStart + tgLinkLen);
		const uint32_t col = (inHoverTg || IsHudValueChar(line, len, i, c)) ? kColHudValue : lblCol;
		emitGlyph(startX + static_cast<float>(i) * cellW, startY, c - 32, col);
	}
	return glyphH;
}

void NativeUiRenderer::RenderHud(UINT sw, UINT sh, const TelemetrySnapshot &t, bool debugHud)
{
	const ULONGLONG now = GetTickCount64();
	if (!m_hudLine[0] || debugHud != m_lastDebugHud || (now - m_lastHudTick) >= 250u) {
		m_lastHudTick  = now;
		m_lastDebugHud = debugHud;

		const float fps     = (t.renderFps > 0.0f) ? t.renderFps : 0.0f;
		const float frameMs = (fps > 0.1f) ? (1000.0f / fps) : 0.0f;
		int pos = _snprintf_s(m_hudLine, sizeof(m_hudLine), _TRUNCATE,
		                      "%.0f FPS  %.1fMS  SIM %.0fHZ", fps, frameMs, t.simHz);
		if (pos < 0) pos = static_cast<int>(strlen(m_hudLine));
		const uint32_t pedHz = (mc::sim::IsSubtickEngineActive() && !mc::sim::IsSubtickDownsampleActive())
			? mc::sim::GetSubtickTargetHz() : 0u;
		if (pedHz > 0u && pos < static_cast<int>(sizeof(m_hudLine) - 1)) {
			const int n = _snprintf_s(m_hudLine + pos, sizeof(m_hudLine) - static_cast<size_t>(pos), _TRUNCATE, "  PED %uHZ", pedHz);
			if (n > 0) pos += n;
		}
		if (t.simMs > 0.005f && pos < static_cast<int>(sizeof(m_hudLine) - 1)) {
			const int n = _snprintf_s(m_hudLine + pos, sizeof(m_hudLine) - static_cast<size_t>(pos), _TRUNCATE, "  CPU %.1fMS", t.simMs);
			if (n > 0) pos += n;
		}
		if (t.gpuMs > 0.005f && pos < static_cast<int>(sizeof(m_hudLine) - 1)) {
			const int n = _snprintf_s(m_hudLine + pos, sizeof(m_hudLine) - static_cast<size_t>(pos), _TRUNCATE, "  GPU %.1fMS", t.gpuMs);
			if (n > 0) pos += n;
		}
		if (t.freeVaMB > 0u && pos < static_cast<int>(sizeof(m_hudLine) - 1)) {
			const int n = _snprintf_s(m_hudLine + pos, sizeof(m_hudLine) - static_cast<size_t>(pos), _TRUNCATE, "  VA %uMB", t.freeVaMB);
			if (n > 0) pos += n;
		}
		if (pos < static_cast<int>(sizeof(m_hudLine) - 1)) {
			if (g_cfg.hudToggleVk != 0u) {
				_snprintf_s(m_hudLine + pos, sizeof(m_hudLine) - static_cast<size_t>(pos), _TRUNCATE,
				            "  L%u  TG: @SOFTIK_INQUISITOR | %s", t.level, g_cfg.hudToggleKeyName);
			} else {
				_snprintf_s(m_hudLine + pos, sizeof(m_hudLine) - static_cast<size_t>(pos), _TRUNCATE,
				            "  L%u  TG: @SOFTIK_INQUISITOR", t.level);
			}
		}

		if (debugHud) {
			float low1 = (t.fps1PctLow > 0.0f) ? t.fps1PctLow : fps;
			if (low1 > fps && fps > 0.0f) low1 = fps;
			float low01 = (t.fps01PctLow > 0.0f) ? t.fps01PctLow : low1;
			if (low01 > low1 && low1 > 0.0f) low01 = low1;
			_snprintf_s(m_hudDbgLine1, sizeof(m_hudDbgLine1), _TRUNCATE,
			            "0.1%% LOW %.0f  SIM %.1fMS  RT %.1fMS  HIZ %.0f%%  DRW R:%u S:%u I:%u P:%u T:%u",
			            low01, t.simMs, t.renderMs, t.hiZCullPct,
			            t.drawsRigid, t.drawsSkin, t.drawsIm3D, t.drawsPass, t.drawsWorldText);
			const auto &d = Diag();
			const uint32_t il = d.ilFail.load(std::memory_order_relaxed);
			const uint32_t shd = d.shaderFail.load(std::memory_order_relaxed);
			const uint32_t tex = d.texCreateFail.load(std::memory_order_relaxed);
			const uint32_t haz = d.rtvSrvHazard.load(std::memory_order_relaxed);
			const uint32_t rb  = d.readbackCnt.load(std::memory_order_relaxed);
			const uint32_t oom = d.arenaFail.load(std::memory_order_relaxed);
			const uint32_t dxgi = d.dxgiErr.load(std::memory_order_relaxed);
			m_hudDbgHasErr = (il | shd | tex | haz | oom | dxgi) != 0u;
			_snprintf_s(m_hudDbgLine2, sizeof(m_hudDbgLine2), _TRUNCATE,
			            "ERR IL:%u SHD:%u TEX:%u HAZ:%u RB:%u OOM:%u DXGI:%u  CAM %u/%u/%u",
			            il, shd, tex, haz, rb, oom, dxgi,
			            d.camApplied.load(std::memory_order_relaxed),
			            d.camSnaps.load(std::memory_order_relaxed),
			            d.camMismatch.load(std::memory_order_relaxed));
		} else {
			m_hudDbgLine1[0] = m_hudDbgLine2[0] = '\0';
			m_hudDbgHasErr = false;
		}
	}

	float curBottomY = static_cast<float>(sh) - 10.0f;
	static constexpr const char kTgTag[] = "TG: @SOFTIK_INQUISITOR";
	const char *tgPtr = strstr(m_hudLine, kTgTag);
	const int tgStart = tgPtr ? static_cast<int>(tgPtr - m_hudLine) : -1;
	const int tgLen   = static_cast<int>(sizeof(kTgTag) - 1u);
	const bool tgHov  = IsHudTgLinkHovered();
	m_lastTgHovered   = tgHov;
	const float mainH = PushBitmapHudLine(sw, sh, curBottomY, m_hudLine, 0u, tgStart, tgLen, tgHov);
	if (debugHud && mainH > 0.0f) {
		curBottomY -= (mainH + 6.0f);
		const float dbg1H = PushBitmapHudLine(sw, sh, curBottomY, m_hudDbgLine1);
		if (dbg1H > 0.0f) {
			curBottomY -= (dbg1H + 6.0f);
			PushBitmapHudLine(sw, sh, curBottomY, m_hudDbgLine2, m_hudDbgHasErr ? kColHudWarn : 0u);
		}
	}
}

void NativeUiRenderer::RecordDrawCommands(ID3D11DeviceContext *target, ID3D11RenderTargetView *bbRtv,
                                          ID3D11Buffer *vb, UINT sw, UINT sh, UINT drawVertCount) const
{
	const UINT stride = sizeof(UiVert), offset = 0;
	const float bf[4] = {};
	D3D11_VIEWPORT vp{ 0.0f, 0.0f, static_cast<float>(sw), static_cast<float>(sh), 0.0f, 1.0f };
	bool needSetRt = (target == m_defCtx);
	if (!needSetRt) {
		ID3D11RenderTargetView *curRtv = nullptr;
		ID3D11DepthStencilView *curDsv = nullptr;
		target->OMGetRenderTargets(1, &curRtv, &curDsv);
		needSetRt = (curRtv != bbRtv);
		if (curRtv) curRtv->Release();
		if (curDsv) curDsv->Release();
	}
	if (needSetRt) target->OMSetRenderTargets(1, &bbRtv, nullptr);
	target->RSSetViewports(1, &vp);
	target->IASetInputLayout(m_il);
	target->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	target->IASetVertexBuffers(0, 1, &vb, &stride, &offset);
	target->VSSetShader(m_vs, nullptr, 0);
	target->PSSetShader(m_ps, nullptr, 0);
	target->VSSetConstantBuffers(0, 1, &m_cb);
	target->PSSetShaderResources(0, 1, &m_atlasSrv);
	target->PSSetSamplers(0, 1, &m_smp);
	target->OMSetBlendState(m_blend, bf, 0xFFFFFFFFu);
	target->OMSetDepthStencilState(m_ds, 0);
	target->RSSetState(m_rs);
	target->Draw(drawVertCount, 0u);
}

void NativeUiRenderer::Render(ID3D11Device *dev, ID3D11DeviceContext *ctx, ID3D11RenderTargetView *bbRtv, UINT sw, UINT sh)
{
	if (!bbRtv) {
		InvalidateHudCl();
		return;
	}
	if (!dev || !ctx || sw < 64u || sh < 64u) return;
	SetOverlaySwapSize(sw, sh);

	const bool menuOpen = UiIsMenuOpen();
	DrawerRenderState st{};
	if (menuOpen) {
		ReadDrawerRenderState(st);
		st.menuOpen = true;
	} else {
		st.hudVisible = UiIsHudVisible();
		st.menuOpen   = false;
	}
	const bool debugHud = UiIsDebugHud();
	if (!st.hudVisible && !st.menuOpen && !debugHud) return;
	if (!EnsureInit(dev)) return;

	const bool tgHovNow = IsHudTgLinkHovered();
	const bool hudTextDue = !m_hudLine[0] || debugHud != m_lastDebugHud || tgHovNow != m_lastTgHovered ||
	                        (GetTickCount64() - m_lastHudTick) >= 250u;
	const bool canReuseVb = !st.menuOpen && m_vbCacheValid && !hudTextDue &&
	                        m_vbCacheSw == sw && m_vbCacheSh == sh && !m_atlasDirty && m_vbCachedCount > 0u;

	if (canReuseVb && m_hudCl && m_hudClRtv == bbRtv &&
	    m_hudClSw == sw && m_hudClSh == sh && m_hudClVerts == m_vbCachedCount) {
		ctx->ExecuteCommandList(m_hudCl, FALSE);
		return;
	}

	UINT drawVertCount = m_vbCachedCount;
	ID3D11Buffer *activeVb = m_vbCachedUseHud ? m_hudVb : m_vb;
	if (!canReuseVb) {
		InvalidateHudCl();
		TelemetrySnapshot t{};
		TelemetryRead(t);

		m_verts.clear();
		if (st.hudVisible || debugHud) {
			UINT hudSw = sw;
			if (st.menuOpen) {
				DrawerLayout tmpLo{};
				ComputeDrawerLayout(sw, sh, tmpLo, nullptr);
				if (tmpLo.panelRect.x >= 320.0f)
					hudSw = static_cast<UINT>(tmpLo.panelRect.x);
			}
			RenderHud(hudSw, sh, t, debugHud);
		}
		if (st.menuOpen)
			RenderDrawer(sw, sh, t, st);
		if (m_verts.empty()) {
			m_vbCacheValid  = false;
			m_vbCachedCount = 0u;
			return;
		}

		if (m_atlasDirty) {
			ctx->UpdateSubresource(m_atlasTex, 0, nullptr, m_atlasCpu.data(), kAtlasW * 4u, 0);
			m_atlasDirty = false;
		}

		const bool useHudVb = !st.menuOpen && m_hudVb && m_verts.size() <= kMaxHudVerts;
		activeVb = useHudVb ? m_hudVb : m_vb;
		D3D11_MAPPED_SUBRESOURCE mr{};
		if (SUCCEEDED(ctx->Map(activeVb, 0, D3D11_MAP_WRITE_DISCARD, 0, &mr))) {
			const bool ok = (mr.pData != nullptr);
			if (ok) memcpy(mr.pData, m_verts.data(), m_verts.size() * sizeof(UiVert));
			ctx->Unmap(activeVb, 0);
			if (!ok) return;
		} else {
			return;
		}
		drawVertCount = static_cast<UINT>(m_verts.size());
		if (m_vbCacheSw != sw || m_vbCacheSh != sh) {
			UiCb cb{ { 1.0f / static_cast<float>(sw), 1.0f / static_cast<float>(sh) }, { 0.0f, 0.0f } };
			if (SUCCEEDED(ctx->Map(m_cb, 0, D3D11_MAP_WRITE_DISCARD, 0, &mr))) {
				const bool ok = (mr.pData != nullptr);
				if (ok) memcpy(mr.pData, &cb, sizeof(cb));
				ctx->Unmap(m_cb, 0);
				if (!ok) return;
			} else {
				return;
			}
			m_vbCacheSw = sw;
			m_vbCacheSh = sh;
		}
		m_vbCachedCount  = drawVertCount;
		m_vbCachedUseHud = useHudVb;
		m_vbCacheValid   = !st.menuOpen;
	}

	if (!st.menuOpen && m_defCtx && !m_atlasDirty) {
		InvalidateHudCl();
		RecordDrawCommands(m_defCtx, bbRtv, activeVb, sw, sh, drawVertCount);
		if (SUCCEEDED(m_defCtx->FinishCommandList(FALSE, &m_hudCl)) && m_hudCl) {
			m_hudClRtv   = bbRtv;
			m_hudClSw    = sw;
			m_hudClSh    = sh;
			m_hudClVerts = drawVertCount;
			ctx->ExecuteCommandList(m_hudCl, FALSE);
			return;
		}
		m_defCtx->ClearState();
		InvalidateHudCl();
	}
	RecordDrawCommands(ctx, bbRtv, activeVb, sw, sh, drawVertCount);
}

} // namespace detail

void RenderOverlayOnRenderThread(ID3D11Device *dev, ID3D11DeviceContext *ctx,
                                 ID3D11RenderTargetView *bbRtv, UINT w, UINT h)
{
	g_renderer.Render(dev, ctx, bbRtv, w, h);
}

void ShutdownOverlayOnRenderThread()
{
	g_renderer.Shutdown();
}

} // namespace mc::ui
