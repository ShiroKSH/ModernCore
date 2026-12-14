// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include "overlay_model.h"
#include "../core/telemetry.h"

#include <d3d11.h>
#include <math.h>
#include <stdint.h>
#include <string>
#include <unordered_map>
#include <vector>
#include <windows.h>

namespace mc::ui::detail {

constexpr uint32_t kAtlasW      = 1024u;
constexpr uint32_t kAtlasH      = 1024u;
constexpr uint32_t kMaxVerts    = 24576u;
constexpr uint32_t kMaxHudVerts = 2048u;
constexpr int      kFontCount   = 5;

constexpr uint32_t kSocialIconAtlasX = 592u;
constexpr uint32_t kSocialIconAtlasY = 0u;
constexpr uint32_t kSocialIconSize   = 16u;
constexpr uint32_t kSocialIconStride = 20u;

constexpr uint32_t kFlagAtlasX  = 680u;
constexpr uint32_t kFlagAtlasY  = 0u;
constexpr uint32_t kFlagW       = 24u;
constexpr uint32_t kFlagH       = 16u;
constexpr uint32_t kFlagStride  = 28u;

// Brand hover bar accents (ABGR)
constexpr uint32_t kColBrandTg       = 0xFFEEAB2Au; // #2AABEE Telegram
constexpr uint32_t kColBrandYt       = 0xFF3B3BFFu; // #FF3B3B YouTube
constexpr uint32_t kColBrandTt       = 0xFFC76EFFu; // #FF6EC7 ModernCore / TikTok pink
constexpr uint32_t kColBrandDc       = 0xFFF26558u; // #5865F2 Discord

// Monochrome deep graphite + signature ModernCore pink (#FF6EC7) accent (ABGR: R low, A high).
constexpr uint32_t kColPanelBg       = 0xFA100D0Du; // rgba(13, 13, 16, 250) solid matte graphite (zero bleed-through)
constexpr uint32_t kColPanelEdge     = 0x1EFFFFFFu;
constexpr uint32_t kColHairline      = 0x16FFFFFFu;
constexpr uint32_t kColRowHover      = 0x0BFFFFFFu;
constexpr uint32_t kColControlBg     = 0x10FFFFFFu;
constexpr uint32_t kColControlHover  = 0x1AFFFFFFu;
constexpr uint32_t kColControlEdge   = 0x22FFFFFFu;
constexpr uint32_t kColControlEdgeHi = 0x48FFFFFFu;
constexpr uint32_t kColTrackBg       = 0x20FFFFFFu;
constexpr uint32_t kColPillActiveBg  = 0xF8F5F2F2u;
constexpr uint32_t kColDarkInk       = 0xFF100D0Du;
constexpr uint32_t kColTextPrimary   = 0xFFF5F2F2u;
constexpr uint32_t kColTextSecondary = 0xFFB0A7A4u;
constexpr uint32_t kColTextDim       = 0xFF948784u;
constexpr uint32_t kColAccent        = 0xFFC76EFFu; // #FF6EC7 ModernCore chat pink
constexpr uint32_t kColAccentTint    = 0x22C76EFFu; // rgba(255, 110, 199, 34)
constexpr uint32_t kColAccentEdge    = 0x98C76EFFu; // rgba(255, 110, 199, 152)
constexpr uint32_t kColAccentSel     = 0x54C76EFFu; // rgba(255, 110, 199, 84) input selection
constexpr uint32_t kColDanger        = 0xFF6454FFu; // #FF5464 restrained red for destructive confirm
constexpr uint32_t kColDangerTint    = 0x2A6454FFu; // rgba(255, 84, 100, 42)
constexpr uint32_t kColDangerEdge    = 0xB86454FFu; // rgba(255, 84, 100, 184)
constexpr uint32_t kColWarn          = 0xFF4AC2FFu; // #FFC24A warm amber for inactive-setting notice
constexpr uint32_t kColWarnTint      = 0x264AC2FFu; // rgba(255, 194, 74, 38)
constexpr uint32_t kColWarnEdge      = 0xCC4AC2FFu; // rgba(255, 194, 74, 204)
constexpr uint32_t kColTipBg         = 0xFC181414u; // rgba(20, 20, 24, 252) crisp popover card
constexpr uint32_t kColTipEdge       = 0x2CFFFFFFu;
constexpr uint32_t kColTipBody       = 0xFFD0C6C6u;
constexpr uint32_t kColShadow        = 0x82000000u;

inline uint32_t ScaleAlpha(uint32_t col, float a)
{
	if (a >= 0.999f) return col;
	if (a <= 0.0f)   return col & 0x00FFFFFFu;
	const uint32_t na = static_cast<uint32_t>(floorf(static_cast<float>(col >> 24) * a + 0.5f));
	return (col & 0x00FFFFFFu) | ((na > 255u ? 255u : na) << 24);
}

struct UiVert {
	float    x, y;
	float    u, v;
	float    hx, hy;
	float    rad;
	float    stroke;
	uint32_t col;
};

struct GlyphMetric {
	float u0, v0, u1, v1;
	float w, h;
	float bx, by;
	float adv;
	bool  hasBmp;
};

class NativeUiRenderer {
public:
	bool EnsureInit(ID3D11Device *dev);
	void ResetAtlasAndFonts(float scale);
	void InvalidateHudCl();
	void Shutdown();
	void Render(ID3D11Device *dev, ID3D11DeviceContext *ctx, ID3D11RenderTargetView *bbRtv, UINT sw, UINT sh);

	void PushQuadRaw(float x, float y, float w, float h, float u0, float v0, float u1, float v1,
	                 float hx, float hy, float rad, float stroke, uint32_t col);
	void PushAtlasQuad(float x, float y, float w, float h, float u0, float v0, float u1, float v1, uint32_t col);
	void PushRect(float x, float y, float w, float h, uint32_t col);
	void PushHorizShadow(float x, float y, float w, float h, uint32_t col);
	void PushRoundRect(float x, float y, float w, float h, float rad, uint32_t col);
	void PushRoundBorder(float x, float y, float w, float h, float rad, float strokeW, uint32_t col);
	void PushCircle(float cx, float cy, float r, uint32_t col);
	void PushCircleBorder(float cx, float cy, float r, float strokeW, uint32_t col);
	void PushSocialIcon(int32_t iconIdx, float x, float y, float sz, uint32_t col);
	void PushFlagIcon(int32_t flagIdx, float x, float y, float w, float h, uint32_t col);

	const GlyphMetric &GetGlyph(int fontIdx, wchar_t ch);
	float MeasureText(int fontIdx, const char *text);
	float PushText(int fontIdx, float x, float y, const char *text, uint32_t col);
	void  WrapTextLines(int fontIdx, const char *text, float maxW, std::vector<std::string> &outLines);
	float CenteredTextY(int fontIdx, float boxY, float boxH) const;

	// Implemented in overlay_drawer_draw.cpp
	void DrawInfoIcon(const UiRect &r, bool hovered, bool warn, float alpha);
	void DrawFloatingTooltip(UINT sw, UINT sh, const DrawerLayout &lo, int32_t row, float slideX, float alpha);
	void RenderDrawer(UINT sw, UINT sh, const TelemetrySnapshot &t, const DrawerRenderState &st);

	float FontScale() const { return m_fontScale; }
	float Ascent(int i) const { return m_ascent[i]; }
	float LineH(int i) const { return m_lineH[i]; }
	float CapH(int i) const { return m_capH[i]; }

private:
	float PushBitmapHudLine(UINT sw, UINT sh, float bottomY, const char *line, uint32_t labelOverrideCol = 0u,
	                        int tgLinkStart = -1, int tgLinkLen = 0, bool tgHovered = false);
	void  RenderHud(UINT sw, UINT sh, const TelemetrySnapshot &t, bool debugHud);
	void  RecordDrawCommands(ID3D11DeviceContext *target, ID3D11RenderTargetView *bbRtv,
	                         ID3D11Buffer *vb, UINT sw, UINT sh, UINT drawVertCount) const;

	ID3D11Device             *m_dev      = nullptr;
	bool                      m_initOk   = false;
	ID3D11DeviceContext      *m_defCtx   = nullptr;
	ID3D11CommandList        *m_hudCl    = nullptr;
	ID3D11RenderTargetView   *m_hudClRtv = nullptr;
	UINT                      m_hudClSw  = 0u;
	UINT                      m_hudClSh  = 0u;
	UINT                      m_hudClVerts = 0u;
	ID3D11InputLayout        *m_il       = nullptr;
	ID3D11VertexShader       *m_vs       = nullptr;
	ID3D11PixelShader        *m_ps       = nullptr;
	ID3D11Buffer             *m_cb       = nullptr;
	ID3D11Buffer             *m_vb       = nullptr;
	ID3D11Buffer             *m_hudVb    = nullptr;
	ID3D11Texture2D          *m_atlasTex = nullptr;
	ID3D11ShaderResourceView *m_atlasSrv = nullptr;
	ID3D11SamplerState       *m_smp      = nullptr;
	ID3D11BlendState         *m_blend    = nullptr;
	ID3D11DepthStencilState  *m_ds       = nullptr;
	ID3D11RasterizerState    *m_rs       = nullptr;

	HDC                       m_hdc      = nullptr;
	HFONT                     m_fonts[kFontCount]    = {};
	HFONT                     m_cjkFonts[kFontCount] = {};
	float                     m_ascent[kFontCount] = { 11.0f, 10.0f, 12.0f, 16.0f, 9.0f };
	float                     m_lineH[kFontCount]  = { 14.0f, 13.0f, 15.0f, 20.0f, 11.0f };
	float                     m_capH[kFontCount]   = { 9.0f,  8.5f,  10.0f, 14.0f, 7.5f };
	float                     m_fontScale          = 1.0f;
	uint32_t                  m_shelfX   = 1u;
	uint32_t                  m_shelfY   = 10u;
	uint32_t                  m_shelfH   = 0u;
	bool                      m_atlasDirty = false;
	std::vector<uint8_t>      m_atlasCpu;
	std::vector<uint8_t>      m_scratch;
	std::unordered_map<uint32_t, GlyphMetric> m_glyphs;
	std::vector<UiVert>       m_verts;
	char                      m_hudLine[128]     = {};
	char                      m_hudDbgLine1[128] = {};
	char                      m_hudDbgLine2[128] = {};
	ULONGLONG                 m_lastHudTick      = 0u;
	bool                      m_lastDebugHud     = false;
	bool                      m_lastTgHovered    = false;
	bool                      m_hudDbgHasErr     = false;
	UINT                      m_vbCachedCount    = 0u;
	UINT                      m_vbCacheSw        = 0u;
	UINT                      m_vbCacheSh        = 0u;
	bool                      m_vbCacheValid     = false;
	bool                      m_vbCachedUseHud   = false;
};

void BakeAtlasIconsAndFlags(std::vector<uint8_t> &atlasCpu);

} // namespace mc::ui::detail
