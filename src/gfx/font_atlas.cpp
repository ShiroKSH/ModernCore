// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "font_atlas.h"
#include "../core/config.h"
#include "../core/debug_diag.h"
#include "../core/debug_session.h"
#include "../core/log.h"
#include "../core/patch.h"
#include "../retained/world2d_anchors.h"

#include <algorithm>
#include <d3d9.h>
#include <intrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <unordered_map>
#include <vector>

namespace mc::gfx {

namespace {

struct D3DXFontDescA {
	INT   Height;
	UINT  Width;
	UINT  Weight;
	UINT  MipLevels;
	BOOL  Italic;
	BYTE  CharSet;
	BYTE  OutputPrecision;
	BYTE  Quality;
	BYTE  PitchAndFamily;
	CHAR  FaceName[32];
};

struct D3DXFontDescW {
	INT   Height;
	UINT  Width;
	UINT  Weight;
	UINT  MipLevels;
	BOOL  Italic;
	BYTE  CharSet;
	BYTE  OutputPrecision;
	BYTE  Quality;
	BYTE  PitchAndFamily;
	WCHAR FaceName[32];
};

struct ID3DXFontRaw : public IUnknown {
	virtual HRESULT STDMETHODCALLTYPE GetDevice(IDirect3DDevice9 **ppDevice) = 0;
	virtual HRESULT STDMETHODCALLTYPE GetDescA(D3DXFontDescA *pDesc) = 0;
	virtual HRESULT STDMETHODCALLTYPE GetDescW(D3DXFontDescW *pDesc) = 0;
	virtual BOOL    STDMETHODCALLTYPE GetTextMetricsA(TEXTMETRICA *pTextMetrics) = 0;
	virtual BOOL    STDMETHODCALLTYPE GetTextMetricsW(TEXTMETRICW *pTextMetrics) = 0;
	virtual HDC     STDMETHODCALLTYPE GetDC() = 0;
	virtual HRESULT STDMETHODCALLTYPE GetGlyphData(UINT Glyph, IDirect3DTexture9 **ppTexture, RECT *pBlackBox, POINT *pCellInc) = 0;
	virtual HRESULT STDMETHODCALLTYPE PreloadCharacters(UINT First, UINT Last) = 0;
	virtual HRESULT STDMETHODCALLTYPE PreloadGlyphs(UINT First, UINT Last) = 0;
	virtual HRESULT STDMETHODCALLTYPE PreloadTextA(LPCSTR pString, INT Count) = 0;
	virtual HRESULT STDMETHODCALLTYPE PreloadTextW(LPCWSTR pString, INT Count) = 0;
	virtual INT     STDMETHODCALLTYPE DrawTextA(void *pSprite, LPCSTR pString, INT Count, LPRECT pRect, DWORD Format, D3DCOLOR Color) = 0;
	virtual INT     STDMETHODCALLTYPE DrawTextW(void *pSprite, LPCWSTR pString, INT Count, LPRECT pRect, DWORD Format, D3DCOLOR Color) = 0;
	virtual HRESULT STDMETHODCALLTYPE OnLostDevice() = 0;
	virtual HRESULT STDMETHODCALLTYPE OnResetDevice() = 0;
};

struct D3DXVec3 {
	float x, y, z;
};

struct ID3DXSpriteRaw : public IUnknown {
	virtual HRESULT STDMETHODCALLTYPE GetDevice(IDirect3DDevice9 **ppDevice) = 0;
	virtual HRESULT STDMETHODCALLTYPE GetTransform(D3DMATRIX *pTransform) = 0;
	virtual HRESULT STDMETHODCALLTYPE SetTransform(const D3DMATRIX *pTransform) = 0;
	virtual HRESULT STDMETHODCALLTYPE SetWorldViewRH(const D3DMATRIX *pWorld, const D3DMATRIX *pView) = 0;
	virtual HRESULT STDMETHODCALLTYPE SetWorldViewLH(const D3DMATRIX *pWorld, const D3DMATRIX *pView) = 0;
	virtual HRESULT STDMETHODCALLTYPE Begin(DWORD Flags) = 0;
	virtual HRESULT STDMETHODCALLTYPE Draw(IDirect3DTexture9 *pTexture, const RECT *pSrcRect,
	                                       const D3DXVec3 *pCenter, const D3DXVec3 *pPosition,
	                                       D3DCOLOR Color) = 0;
	virtual HRESULT STDMETHODCALLTYPE Flush() = 0;
	virtual HRESULT STDMETHODCALLTYPE End() = 0;
	virtual HRESULT STDMETHODCALLTYPE OnLostDevice() = 0;
	virtual HRESULT STDMETHODCALLTYPE OnResetDevice() = 0;
};

struct GlyphInfo {
	float u0, v0, u1, v1;
	RECT  srcRect;
	int   bearingX, bearingY;
	int   w, h;
	int   advance;
	bool  hasPixels;
	bool  missing;
};

struct TextVert {
	float    x, y, z, rhw;
	D3DCOLOR col;
	float    u, v;
};

constexpr uint32_t kAtlasW = 1024u;
constexpr uint32_t kAtlasH = 1024u;

class ProxyID3DXFont final : public ID3DXFontRaw {
public:
	ProxyID3DXFont(IDirect3DDevice9 *dev, ID3DXFontRaw *real) : m_dev(dev), m_real(real)
	{
		if (m_dev)  m_dev->AddRef();
		if (m_real) m_real->AddRef();
		if (m_real) {
			m_real->GetTextMetricsW(&m_tm);
			m_lineHeight = (std::max)(1, static_cast<int>(m_tm.tmHeight));
		}
	}

	~ProxyID3DXFont()
	{
		ReleaseAtlas();
		ReleaseDib();
		if (m_real) m_real->Release();
		if (m_dev)  m_dev->Release();
	}

	HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void **ppv) override
	{
		if (!ppv) return E_POINTER;
		if (riid == IID_IUnknown) { *ppv = static_cast<IUnknown *>(this); AddRef(); return S_OK; }
		return m_real ? m_real->QueryInterface(riid, ppv) : E_NOINTERFACE;
	}
	ULONG STDMETHODCALLTYPE AddRef() override { return static_cast<ULONG>(InterlockedIncrement(&m_ref)); }
	ULONG STDMETHODCALLTYPE Release() override
	{
		const ULONG r = static_cast<ULONG>(InterlockedDecrement(&m_ref));
		if (r == 0) delete this;
		return r;
	}

	HRESULT STDMETHODCALLTYPE GetDevice(IDirect3DDevice9 **pp) override { return m_real->GetDevice(pp); }
	HRESULT STDMETHODCALLTYPE GetDescA(D3DXFontDescA *d) override { return m_real->GetDescA(d); }
	HRESULT STDMETHODCALLTYPE GetDescW(D3DXFontDescW *d) override { return m_real->GetDescW(d); }
	BOOL    STDMETHODCALLTYPE GetTextMetricsA(TEXTMETRICA *tm) override { return m_real->GetTextMetricsA(tm); }
	BOOL    STDMETHODCALLTYPE GetTextMetricsW(TEXTMETRICW *tm) override { return m_real->GetTextMetricsW(tm); }
	HDC     STDMETHODCALLTYPE GetDC() override { return m_real->GetDC(); }
	HRESULT STDMETHODCALLTYPE GetGlyphData(UINT g, IDirect3DTexture9 **t, RECT *bb, POINT *ci) override { return m_real->GetGlyphData(g, t, bb, ci); }
	HRESULT STDMETHODCALLTYPE PreloadCharacters(UINT f, UINT l) override { return m_real->PreloadCharacters(f, l); }
	HRESULT STDMETHODCALLTYPE PreloadGlyphs(UINT f, UINT l) override { return m_real->PreloadGlyphs(f, l); }
	HRESULT STDMETHODCALLTYPE PreloadTextA(LPCSTR s, INT c) override { return m_real->PreloadTextA(s, c); }
	HRESULT STDMETHODCALLTYPE PreloadTextW(LPCWSTR s, INT c) override { return m_real->PreloadTextW(s, c); }

	HRESULT STDMETHODCALLTYPE OnLostDevice() override
	{
		ReleaseAtlas();
		return m_real->OnLostDevice();
	}
	HRESULT STDMETHODCALLTYPE OnResetDevice() override
	{
		return m_real->OnResetDevice();
	}

	INT STDMETHODCALLTYPE DrawTextA(void *pSprite, LPCSTR pString, INT Count, LPRECT pRect, DWORD Format, D3DCOLOR Color) override
	{
		if (!g_cfg.fontAtlas || !pString || !pRect) {
			Diag().fontReal.fetch_add(1u, std::memory_order_relaxed);
			if (IsDebugSessionActive()) DebugSessionRecordFontFallback("nullOrOff", Format);
			if (IsSimDumpActive() && pString) {
				DebugDumpLine("  SIM FONT DrawTextA spr=%d fmt=0x%X col=0x%08X path=REAL text=\"%.48s\"",
				              pSprite ? 1 : 0, static_cast<unsigned>(Format), static_cast<unsigned>(Color), pString);
			}
			return m_real->DrawTextA(pSprite, pString, Count, pRect, Format, Color);
		}
		// Fast path for single-line text without RTL/ellipsis (DT_EXPANDTABS handled in DrawCachedW: only falls back if literal '\t' exists).
		if ((Format & (DT_RTLREADING | DT_END_ELLIPSIS | DT_PATH_ELLIPSIS)) != 0) {
			Diag().fontReal.fetch_add(1u, std::memory_order_relaxed);
			if (IsDebugSessionActive()) DebugSessionRecordFontFallback("flagsA", Format);
			if (IsSimDumpActive()) {
				DebugDumpLine("  SIM FONT DrawTextA spr=%d fmt=0x%X col=0x%08X rc=(%ld,%ld,%ld,%ld) path=REAL_FLAGS text=\"%.48s\"",
				              pSprite ? 1 : 0, static_cast<unsigned>(Format), static_cast<unsigned>(Color),
				              pRect->left, pRect->top, pRect->right, pRect->bottom, pString);
			}
			return m_real->DrawTextA(pSprite, pString, Count, pRect, Format, Color);
		}

		const size_t maxLen = (Count < 0) ? 257u : static_cast<size_t>(Count);
		const int srcLen = static_cast<int>(strnlen(pString, maxLen));
		if (srcLen == 0) return 0;
		if (srcLen < 0 || srcLen > 256) {
			Diag().fontReal.fetch_add(1u, std::memory_order_relaxed);
			if (IsDebugSessionActive()) DebugSessionRecordFontFallback("len256A", 0u);
			return m_real->DrawTextA(pSprite, pString, Count, pRect, Format, Color);
		}

		wchar_t wbuf[260];
		const int wlen = MultiByteToWideChar(CP_ACP, 0, pString, srcLen, wbuf, 256);
		if (wlen <= 0)
			return 0;
		if (IsSimDumpActive()) {
			DebugDumpLine("  SIM FONT DrawTextA spr=%d fmt=0x%X col=0x%08X rc=(%ld,%ld,%ld,%ld) len=%d path=FAST text=\"%.48s\"",
			              pSprite ? 1 : 0, static_cast<unsigned>(Format), static_cast<unsigned>(Color),
			              pRect->left, pRect->top, pRect->right, pRect->bottom, srcLen, pString);
		}
		return DrawCachedW(pSprite, wbuf, wlen, pRect, Format, Color);
	}

	INT STDMETHODCALLTYPE DrawTextW(void *pSprite, LPCWSTR pString, INT Count, LPRECT pRect, DWORD Format, D3DCOLOR Color) override
	{
		if (!g_cfg.fontAtlas || !pString || !pRect ||
		    (Format & (DT_RTLREADING | DT_END_ELLIPSIS | DT_PATH_ELLIPSIS)) != 0) {
			Diag().fontReal.fetch_add(1u, std::memory_order_relaxed);
			if (IsDebugSessionActive()) DebugSessionRecordFontFallback("flagsW", Format);
			if (IsSimDumpActive()) {
				DebugDumpLine("  SIM FONT DrawTextW spr=%d fmt=0x%X col=0x%08X path=REAL",
				              pSprite ? 1 : 0, static_cast<unsigned>(Format), static_cast<unsigned>(Color));
			}
			return m_real->DrawTextW(pSprite, pString, Count, pRect, Format, Color);
		}
		const size_t maxLen = (Count < 0) ? 257u : static_cast<size_t>(Count);
		const int wlen = static_cast<int>(wcsnlen(pString, maxLen));
		if (wlen == 0) return 0;
		if (wlen < 0 || wlen > 256) {
			Diag().fontReal.fetch_add(1u, std::memory_order_relaxed);
			if (IsDebugSessionActive()) DebugSessionRecordFontFallback("len256W", 0u);
			return m_real->DrawTextW(pSprite, pString, Count, pRect, Format, Color);
		}
		if (IsSimDumpActive()) {
			DebugDumpLine("  SIM FONT DrawTextW spr=%d fmt=0x%X col=0x%08X rc=(%ld,%ld,%ld,%ld) wlen=%d path=FAST",
			              pSprite ? 1 : 0, static_cast<unsigned>(Format), static_cast<unsigned>(Color),
			              pRect->left, pRect->top, pRect->right, pRect->bottom, wlen);
		}
		return DrawCachedW(pSprite, pString, wlen, pRect, Format, Color);
	}

private:
	void ReleaseAtlas()
	{
		if (m_atlasTex) { m_atlasTex->Release(); m_atlasTex = nullptr; }
		m_glyphs.clear();
		memset(m_fastAscii, 0, sizeof(m_fastAscii));
		memset(m_fastCyr, 0, sizeof(m_fastCyr));
		m_penX = 1; m_penY = 1; m_rowH = 0;
	}

	bool EnsureAtlas()
	{
		if (m_atlasTex) return true;
		if (!m_dev) return false;
		if (FAILED(m_dev->CreateTexture(kAtlasW, kAtlasH, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED, &m_atlasTex, nullptr)))
			return false;
		RECT fullRect{ 0, 0, static_cast<LONG>(kAtlasW), static_cast<LONG>(kAtlasH) };
		D3DLOCKED_RECT lr{};
		if (SUCCEEDED(m_atlasTex->LockRect(0, &lr, &fullRect, 0)) && lr.pBits) {
			memset(lr.pBits, 0, static_cast<size_t>(lr.Pitch) * kAtlasH);
			m_atlasTex->UnlockRect(0);
		}
		return true;
	}

	void ReleaseDib()
	{
		if (m_memDc) {
			if (m_oldDib) SelectObject(m_memDc, m_oldDib);
			if (m_oldFont) SelectObject(m_memDc, m_oldFont);
			DeleteDC(m_memDc);
			m_memDc = nullptr;
		}
		if (m_dib) {
			DeleteObject(m_dib);
			m_dib = nullptr;
		}
		m_oldDib  = nullptr;
		m_oldFont = nullptr;
		m_dibBits = nullptr;
		m_dibW = m_dibH = 0;
	}

	bool EnsureDib(int w, int h)
	{
		if (m_memDc && m_dib && m_dibBits && m_dibW >= w && m_dibH >= h)
			return true;
		ReleaseDib();
		m_memDc = CreateCompatibleDC(nullptr);
		if (!m_memDc) return false;
		BITMAPINFO bmi{};
		bmi.bmiHeader.biSize        = sizeof(BITMAPINFOHEADER);
		bmi.bmiHeader.biWidth       = w;
		bmi.bmiHeader.biHeight      = -h; // top-down
		bmi.bmiHeader.biPlanes      = 1;
		bmi.bmiHeader.biBitCount    = 32;
		bmi.bmiHeader.biCompression = BI_RGB;
		void *bits = nullptr;
		m_dib = CreateDIBSection(m_memDc, &bmi, DIB_RGB_COLORS, &bits, nullptr, 0);
		if (!m_dib || !bits) {
			ReleaseDib();
			return false;
		}
		m_oldDib  = SelectObject(m_memDc, m_dib);
		m_dibBits = static_cast<uint32_t *>(bits);
		m_dibW    = w;
		m_dibH    = h;
		SetBkMode(m_memDc, TRANSPARENT);
		SetTextColor(m_memDc, RGB(255, 255, 255));
		SetBkColor(m_memDc, RGB(0, 0, 0));
		SetTextAlign(m_memDc, TA_TOP | TA_LEFT);
		return true;
	}

	const GlyphInfo *GetOrRasterizeGlyph(wchar_t ch)
	{
		if (ch < 128u && m_fastAscii[ch])
			return m_fastAscii[ch];
		if (ch >= 0x0400u && ch < 0x0460u && m_fastCyr[ch - 0x0400u])
			return m_fastCyr[ch - 0x0400u]->missing ? nullptr : m_fastCyr[ch - 0x0400u];

		auto cacheAndReturn = [&](const GlyphInfo &val) -> const GlyphInfo * {
			const GlyphInfo *ptr = &(m_glyphs[ch] = val);
			if (ch < 128u) m_fastAscii[ch] = ptr;
			else if (ch >= 0x0400u && ch < 0x0460u) m_fastCyr[ch - 0x0400u] = ptr;
			return ptr;
		};

		auto it = m_glyphs.find(ch);
		if (it != m_glyphs.end()) {
			if (ch < 128u) m_fastAscii[ch] = &it->second;
			else if (ch >= 0x0400u && ch < 0x0460u) m_fastCyr[ch - 0x0400u] = &it->second;
			return it->second.missing ? nullptr : &it->second;
		}

		HDC realDc = m_real->GetDC();
		if (!realDc) return nullptr;
		HFONT hfont = static_cast<HFONT>(GetCurrentObject(realDc, OBJ_FONT));
		if (!hfont) return nullptr;

		const int needW = (std::max)(64, static_cast<int>(m_tm.tmMaxCharWidth) + 24);
		const int needH = (std::max)(64, static_cast<int>(m_tm.tmHeight) + 16);
		if (needW > 384 || needH > 256 || !EnsureDib(needW, needH)) return nullptr;

		HGDIOBJ prevF = SelectObject(m_memDc, hfont);
		if (!m_oldFont) m_oldFont = prevF;

		// Custom fonts (e.g. 'gtasa') may lack Unicode glyphs like '№' (U+2116); GDI ExtTextOutW lacks
		// Uniscribe font-linking and would bake a .notdef box, so defer missing glyphs to m_real->DrawTextW.
		if (ch > 0x7Fu) {
			WORD gIdx = 0u;
			if (GetGlyphIndicesW(m_memDc, &ch, 1, &gIdx, GGI_MARK_NONEXISTING_GLYPHS) == 1u && gIdx == 0xFFFFu) {
				GlyphInfo miss{};
				miss.missing = true;
				cacheAndReturn(miss);
				return nullptr;
			}
		}

		GlyphInfo gi{};
		static constexpr MAT2 kIdentMat2 = { { 0, 1 }, { 0, 0 }, { 0, 0 }, { 0, 1 } };
		GLYPHMETRICS gm{};
		ABC abc{};
		if (GetGlyphOutlineW(m_memDc, ch, GGO_METRICS, &gm, 0u, nullptr, &kIdentMat2) != GDI_ERROR && gm.gmCellIncX > 0) {
			gi.advance = gm.gmCellIncX;
		} else if (GetCharABCWidthsW(m_memDc, ch, ch, &abc)) {
			gi.advance = abc.abcA + static_cast<int>(abc.abcB) + abc.abcC;
		} else {
			SIZE sz{};
			if (GetTextExtentPoint32W(m_memDc, &ch, 1, &sz))
				gi.advance = sz.cx;
		}

		// Rasterize via GDI ExtTextOutW into DIBSection so ClearType/AA/Non-AA hinting and bold
		// stem weight match vanilla d3dx9 ID3DXFont 1-to-1 (cached once per unique character).
		const int padX = 10;
		const int padY = 4;
		memset(m_dibBits, 0, static_cast<size_t>(m_dibW) * static_cast<size_t>(m_dibH) * 4u);
		ExtTextOutW(m_memDc, padX, padY, 0, nullptr, &ch, 1, nullptr);
		GdiFlush();

		int minX = m_dibW, minY = m_dibH, maxX = -1, maxY = -1;
		for (int y = 0; y < m_dibH; ++y) {
			const uint32_t *row = m_dibBits + static_cast<size_t>(y) * static_cast<size_t>(m_dibW);
			for (int x = 0; x < m_dibW; ++x) {
				if ((row[x] & 0x00FFFFFFu) != 0u) {
					if (x < minX) minX = x;
					if (x > maxX) maxX = x;
					if (y < minY) minY = y;
					if (y > maxY) maxY = y;
				}
			}
		}
		if (maxX < minX || maxY < minY)
			return cacheAndReturn(gi);

		const uint32_t gw = static_cast<uint32_t>(maxX - minX + 1);
		const uint32_t gh = static_cast<uint32_t>(maxY - minY + 1);
		if (m_penX + gw + 2u >= kAtlasW) {
			m_penX = 1;
			m_penY += m_rowH + 2u;
			m_rowH = 0;
		}
		if (m_penY + gh + 2u >= kAtlasH || !EnsureAtlas()) return nullptr; // atlas full or alloc failed -> fallback to real ID3DXFont

		RECT ur{ static_cast<LONG>(m_penX), static_cast<LONG>(m_penY),
		         static_cast<LONG>(m_penX + gw), static_cast<LONG>(m_penY + gh) };
		D3DLOCKED_RECT lr{};
		if (SUCCEEDED(m_atlasTex->LockRect(0, &lr, &ur, 0)) && lr.pBits) {
			for (uint32_t y = 0; y < gh; ++y) {
				auto *dst = reinterpret_cast<uint32_t *>(static_cast<uint8_t *>(lr.pBits) + static_cast<size_t>(y) * lr.Pitch);
				const uint32_t *src = m_dibBits + static_cast<size_t>(minY + static_cast<int>(y)) * static_cast<size_t>(m_dibW) + static_cast<size_t>(minX);
				for (uint32_t x = 0; x < gw; ++x) {
					const uint32_t p = src[x];
					const uint32_t r = (p >> 16) & 0xFFu;
					const uint32_t g = (p >>  8) & 0xFFu;
					const uint32_t b =  p        & 0xFFu;
					const uint32_t a = (77u * r + 150u * g + 29u * b + 128u) >> 8;
					dst[x] = (a << 24) | 0x00FFFFFFu;
				}
			}
			m_atlasTex->UnlockRect(0);
		}

		gi.u0        = static_cast<float>(m_penX) / static_cast<float>(kAtlasW);
		gi.v0        = static_cast<float>(m_penY) / static_cast<float>(kAtlasH);
		gi.u1        = static_cast<float>(m_penX + gw) / static_cast<float>(kAtlasW);
		gi.v1        = static_cast<float>(m_penY + gh) / static_cast<float>(kAtlasH);
		gi.srcRect   = ur;
		gi.bearingX  = minX - padX;
		gi.bearingY  = minY - padY;
		gi.w         = static_cast<int>(gw);
		gi.h         = static_cast<int>(gh);
		gi.hasPixels = true;

		m_penX += gw + 2u;
		if (gh > m_rowH) m_rowH = gh;
		return cacheAndReturn(gi);
	}

	INT DrawCachedW(void *pSprite, const wchar_t *str, int len, LPRECT rc, DWORD fmt, D3DCOLOR col)
	{
		// Skip multi-line, tabbed, or real mnemonic-underline strings so layout matches D3DX identically.
		// Handle escaped "&&" (-> literal '&') and non-underlined '&' (DT_HIDEPREFIX / '& ' / trailing '&') in fast-path!
		const bool allowPrefix = (fmt & DT_NOPREFIX) == 0;
		const bool hidePrefix  = (fmt & DT_HIDEPREFIX) != 0;
		int totalW = 0, gCnt = 0;
		const GlyphInfo *gPtrs[260];
		for (int i = 0; i < len; ++i) {
			const wchar_t c = str[i];
			if (c == L'\n' || c == L'\r' || c == L'\t') {
				Diag().fontReal.fetch_add(1u, std::memory_order_relaxed);
				if (IsDebugSessionActive()) DebugSessionRecordFontFallback("multiline", 0u);
				return m_real->DrawTextW(pSprite, str, len, rc, fmt, col);
			}
			wchar_t drawCh = c;
			if (allowPrefix && c == L'&') {
				if (i + 1 < len && str[i + 1] == L'&') {
					++i; // "&&" -> single literal '&'
				} else if (hidePrefix || i + 1 >= len || str[i + 1] == L' ') {
					continue; // non-underlined prefix stripped by DrawTextW
				} else {
					Diag().fontReal.fetch_add(1u, std::memory_order_relaxed);
					if (IsDebugSessionActive()) DebugSessionRecordFontFallback("ampPrefix", 0u);
					return m_real->DrawTextW(pSprite, str, len, rc, fmt, col);
				}
			}
			const GlyphInfo *g = GetOrRasterizeGlyph(drawCh);
			if (!g) {
				Diag().fontReal.fetch_add(1u, std::memory_order_relaxed);
				if (IsDebugSessionActive()) DebugSessionRecordFontFallback("noGlyph", 0u);
				return m_real->DrawTextW(pSprite, str, len, rc, fmt, col);
			}
			gPtrs[gCnt++] = g;
			totalW += g->advance;
		}

		// If DT_WORDBREAK is requested and the string actually overflows rc width, defer to real D3DX for wrapping.
		if ((fmt & DT_WORDBREAK) != 0 && rc->right > rc->left && totalW > (rc->right - rc->left)) {
			Diag().fontReal.fetch_add(1u, std::memory_order_relaxed);
			if (IsDebugSessionActive()) DebugSessionRecordFontFallback("wordbreak", 0u);
			return m_real->DrawTextW(pSprite, str, len, rc, fmt, col);
		}

		// DT_CALCRECT: return exact atlas advance width so colored SA-MP chat segments rendered
		// via our ID3DXSprite::Draw path align pixel-for-pixel without ever touching TextShaping.dll.
		if (fmt & DT_CALCRECT) {
			rc->right  = rc->left + totalW;
			rc->bottom = rc->top + m_lineHeight;
			Diag().fontFast.fetch_add(1u, std::memory_order_relaxed);
			return m_lineHeight;
		}

		int penX = rc->left;
		int penY = rc->top;
		if (fmt & DT_CENTER)
			penX = rc->left + ((rc->right - rc->left) - totalW) / 2;
		else if (fmt & DT_RIGHT)
			penX = rc->right - totalW;
		if (fmt & DT_VCENTER)
			penY = rc->top + ((rc->bottom - rc->top) - m_lineHeight) / 2;
		else if (fmt & DT_BOTTOM)
			penY = rc->bottom - m_lineHeight;

		// If caller wants clipping against rc and the string actually overflows rc, defer to real D3DX.
		if ((fmt & DT_NOCLIP) == 0) {
			if ((rc->right > rc->left && (penX < rc->left || penX + totalW > rc->right)) ||
			    (rc->bottom > rc->top && (penY < rc->top || penY + m_lineHeight > rc->bottom))) {
				Diag().fontReal.fetch_add(1u, std::memory_order_relaxed);
				if (IsDebugSessionActive()) DebugSessionRecordFontFallback("clip", 0u);
				return m_real->DrawTextW(pSprite, str, len, rc, fmt, col);
			}
		}

		// Native ID3DXSprite path: batches all glyphs directly into the caller's sprite with exact
		// transforms, alpha blending, and Z-order, completely bypassing Uniscribe / TextShaping.dll!
		if (pSprite != nullptr) {
			auto *spr = static_cast<ID3DXSpriteRaw *>(pSprite);
			for (int i = 0; i < gCnt; ++i) {
				const GlyphInfo *g = gPtrs[i];
				if (g->hasPixels) {
					const D3DXVec3 pos{
						static_cast<float>(penX + g->bearingX),
						static_cast<float>(penY + g->bearingY),
						0.0f
					};
					spr->Draw(m_atlasTex, &g->srcRect, nullptr, &pos, col);
				}
				penX += g->advance;
			}
			Diag().fontFast.fetch_add(1u, std::memory_order_relaxed);
			return m_lineHeight;
		}

		m_verts.clear();
		m_indices.clear();
		for (int i = 0; i < gCnt; ++i) {
			const GlyphInfo *g = gPtrs[i];
			if (g->hasPixels) {
				// D3D9 RHW pixel corners sit at -0.5 so VsFfpRHW (+0.5) lands on exact 1:1 texel centers.
				const float x0 = static_cast<float>(penX + g->bearingX) - 0.5f;
				const float y0 = static_cast<float>(penY + g->bearingY) - 0.5f;
				const float x1 = x0 + static_cast<float>(g->w);
				const float y1 = y0 + static_cast<float>(g->h);
				const uint16_t base = static_cast<uint16_t>(m_verts.size());
				m_verts.push_back({ x0, y0, 0.0f, 1.0f, col, g->u0, g->v0 });
				m_verts.push_back({ x1, y0, 0.0f, 1.0f, col, g->u1, g->v0 });
				m_verts.push_back({ x1, y1, 0.0f, 1.0f, col, g->u1, g->v1 });
				m_verts.push_back({ x0, y1, 0.0f, 1.0f, col, g->u0, g->v1 });
				m_indices.push_back(base + 0); m_indices.push_back(base + 1); m_indices.push_back(base + 2);
				m_indices.push_back(base + 0); m_indices.push_back(base + 2); m_indices.push_back(base + 3);
			}
			penX += g->advance;
		}
		if (m_verts.empty())
			return m_lineHeight;
		Diag().fontFast.fetch_add(1u, std::memory_order_relaxed);

		// Preserve all D3D9 states touched by glyph quad batch (including VDecl, BlendOp, Stencil, Scissor, Samplers).
		IDirect3DBaseTexture9       *oldTex  = nullptr;
		IDirect3DVertexShader9      *oldVs   = nullptr;
		IDirect3DPixelShader9       *oldPs   = nullptr;
		IDirect3DVertexDeclaration9 *oldDecl = nullptr;
		IDirect3DVertexBuffer9      *oldVb0  = nullptr;
		IDirect3DIndexBuffer9       *oldIb   = nullptr;
		UINT oldVbOff0 = 0, oldVbStr0 = 0;
		DWORD oldFvf = 0, oldAb = 0, oldSrc = 0, oldDst = 0, oldBop = 0, oldSepAb = 0, oldCwe = 0;
		DWORD oldZe = 0, oldZw = 0, oldSt = 0, oldSc = 0, oldAt = 0, oldCull = 0, oldFog = 0, oldLight = 0;
		DWORD oldMin = 0, oldMag = 0, oldMip = 0, oldAu = 0, oldAv = 0;
		DWORD oldCop0 = 0, oldCa1 = 0, oldCa2 = 0, oldAop0 = 0, oldAa1 = 0, oldAa2 = 0, oldCop1 = 0, oldAop1 = 0;
		DWORD oldTci0 = 0, oldTtf0 = 0;
		m_dev->GetTexture(0, &oldTex);
		m_dev->GetVertexShader(&oldVs);
		m_dev->GetPixelShader(&oldPs);
		m_dev->GetVertexDeclaration(&oldDecl);
		m_dev->GetStreamSource(0, &oldVb0, &oldVbOff0, &oldVbStr0);
		m_dev->GetIndices(&oldIb);
		m_dev->GetFVF(&oldFvf);
		m_dev->GetRenderState(D3DRS_ALPHABLENDENABLE, &oldAb);
		m_dev->GetRenderState(D3DRS_SRCBLEND, &oldSrc);
		m_dev->GetRenderState(D3DRS_DESTBLEND, &oldDst);
		m_dev->GetRenderState(D3DRS_BLENDOP, &oldBop);
		m_dev->GetRenderState(D3DRS_SEPARATEALPHABLENDENABLE, &oldSepAb);
		m_dev->GetRenderState(D3DRS_COLORWRITEENABLE, &oldCwe);
		m_dev->GetRenderState(D3DRS_ZENABLE, &oldZe);
		m_dev->GetRenderState(D3DRS_ZWRITEENABLE, &oldZw);
		m_dev->GetRenderState(D3DRS_STENCILENABLE, &oldSt);
		m_dev->GetRenderState(D3DRS_SCISSORTESTENABLE, &oldSc);
		m_dev->GetRenderState(D3DRS_ALPHATESTENABLE, &oldAt);
		m_dev->GetRenderState(D3DRS_CULLMODE, &oldCull);
		m_dev->GetRenderState(D3DRS_FOGENABLE, &oldFog);
		m_dev->GetRenderState(D3DRS_LIGHTING, &oldLight);
		m_dev->GetSamplerState(0, D3DSAMP_MINFILTER, &oldMin);
		m_dev->GetSamplerState(0, D3DSAMP_MAGFILTER, &oldMag);
		m_dev->GetSamplerState(0, D3DSAMP_MIPFILTER, &oldMip);
		m_dev->GetSamplerState(0, D3DSAMP_ADDRESSU, &oldAu);
		m_dev->GetSamplerState(0, D3DSAMP_ADDRESSV, &oldAv);
		m_dev->GetTextureStageState(0, D3DTSS_COLOROP, &oldCop0);
		m_dev->GetTextureStageState(0, D3DTSS_COLORARG1, &oldCa1);
		m_dev->GetTextureStageState(0, D3DTSS_COLORARG2, &oldCa2);
		m_dev->GetTextureStageState(0, D3DTSS_ALPHAOP, &oldAop0);
		m_dev->GetTextureStageState(0, D3DTSS_ALPHAARG1, &oldAa1);
		m_dev->GetTextureStageState(0, D3DTSS_ALPHAARG2, &oldAa2);
		m_dev->GetTextureStageState(0, D3DTSS_TEXCOORDINDEX, &oldTci0);
		m_dev->GetTextureStageState(0, D3DTSS_TEXTURETRANSFORMFLAGS, &oldTtf0);
		m_dev->GetTextureStageState(1, D3DTSS_COLOROP, &oldCop1);
		m_dev->GetTextureStageState(1, D3DTSS_ALPHAOP, &oldAop1);

		m_dev->SetVertexShader(nullptr);
		m_dev->SetPixelShader(nullptr);
		m_dev->SetTexture(0, m_atlasTex);
		m_dev->SetSamplerState(0, D3DSAMP_MINFILTER, D3DTEXF_POINT);
		m_dev->SetSamplerState(0, D3DSAMP_MAGFILTER, D3DTEXF_POINT);
		m_dev->SetSamplerState(0, D3DSAMP_MIPFILTER, D3DTEXF_NONE);
		m_dev->SetSamplerState(0, D3DSAMP_ADDRESSU, D3DTADDRESS_CLAMP);
		m_dev->SetSamplerState(0, D3DSAMP_ADDRESSV, D3DTADDRESS_CLAMP);
		m_dev->SetTextureStageState(0, D3DTSS_COLOROP, D3DTOP_MODULATE);
		m_dev->SetTextureStageState(0, D3DTSS_COLORARG1, D3DTA_TEXTURE);
		m_dev->SetTextureStageState(0, D3DTSS_COLORARG2, D3DTA_DIFFUSE);
		m_dev->SetTextureStageState(0, D3DTSS_ALPHAOP, D3DTOP_MODULATE);
		m_dev->SetTextureStageState(0, D3DTSS_ALPHAARG1, D3DTA_TEXTURE);
		m_dev->SetTextureStageState(0, D3DTSS_ALPHAARG2, D3DTA_DIFFUSE);
		m_dev->SetTextureStageState(0, D3DTSS_TEXCOORDINDEX, 0);
		m_dev->SetTextureStageState(0, D3DTSS_TEXTURETRANSFORMFLAGS, D3DTTFF_DISABLE);
		m_dev->SetTextureStageState(1, D3DTSS_COLOROP, D3DTOP_DISABLE);
		m_dev->SetTextureStageState(1, D3DTSS_ALPHAOP, D3DTOP_DISABLE);
		m_dev->SetRenderState(D3DRS_ALPHABLENDENABLE, TRUE);
		m_dev->SetRenderState(D3DRS_SRCBLEND, D3DBLEND_SRCALPHA);
		m_dev->SetRenderState(D3DRS_DESTBLEND, D3DBLEND_INVSRCALPHA);
		m_dev->SetRenderState(D3DRS_BLENDOP, D3DBLENDOP_ADD);
		m_dev->SetRenderState(D3DRS_SEPARATEALPHABLENDENABLE, FALSE);
		m_dev->SetRenderState(D3DRS_COLORWRITEENABLE, 0xFu);
		m_dev->SetRenderState(D3DRS_ZENABLE, FALSE);
		m_dev->SetRenderState(D3DRS_ZWRITEENABLE, FALSE);
		m_dev->SetRenderState(D3DRS_STENCILENABLE, FALSE);
		m_dev->SetRenderState(D3DRS_SCISSORTESTENABLE, FALSE);
		m_dev->SetRenderState(D3DRS_ALPHATESTENABLE, FALSE);
		m_dev->SetRenderState(D3DRS_CULLMODE, D3DCULL_NONE);
		m_dev->SetRenderState(D3DRS_FOGENABLE, FALSE);
		m_dev->SetRenderState(D3DRS_LIGHTING, FALSE);
		m_dev->SetFVF(D3DFVF_XYZRHW | D3DFVF_DIFFUSE | D3DFVF_TEX1);
		m_dev->DrawIndexedPrimitiveUP(D3DPT_TRIANGLELIST, 0,
		                              static_cast<UINT>(m_verts.size()),
		                              static_cast<UINT>(m_indices.size() / 3u),
		                              m_indices.data(), D3DFMT_INDEX16,
		                              m_verts.data(), sizeof(TextVert));

		m_dev->SetTextureStageState(1, D3DTSS_ALPHAOP, oldAop1);
		m_dev->SetTextureStageState(1, D3DTSS_COLOROP, oldCop1);
		m_dev->SetTextureStageState(0, D3DTSS_TEXTURETRANSFORMFLAGS, oldTtf0);
		m_dev->SetTextureStageState(0, D3DTSS_TEXCOORDINDEX, oldTci0);
		m_dev->SetTextureStageState(0, D3DTSS_ALPHAARG2, oldAa2);
		m_dev->SetTextureStageState(0, D3DTSS_ALPHAARG1, oldAa1);
		m_dev->SetTextureStageState(0, D3DTSS_ALPHAOP, oldAop0);
		m_dev->SetTextureStageState(0, D3DTSS_COLORARG2, oldCa2);
		m_dev->SetTextureStageState(0, D3DTSS_COLORARG1, oldCa1);
		m_dev->SetTextureStageState(0, D3DTSS_COLOROP, oldCop0);
		m_dev->SetSamplerState(0, D3DSAMP_ADDRESSV, oldAv);
		m_dev->SetSamplerState(0, D3DSAMP_ADDRESSU, oldAu);
		m_dev->SetSamplerState(0, D3DSAMP_MIPFILTER, oldMip);
		m_dev->SetSamplerState(0, D3DSAMP_MAGFILTER, oldMag);
		m_dev->SetSamplerState(0, D3DSAMP_MINFILTER, oldMin);
		m_dev->SetRenderState(D3DRS_LIGHTING, oldLight);
		m_dev->SetRenderState(D3DRS_FOGENABLE, oldFog);
		m_dev->SetRenderState(D3DRS_CULLMODE, oldCull);
		m_dev->SetRenderState(D3DRS_ALPHATESTENABLE, oldAt);
		m_dev->SetRenderState(D3DRS_SCISSORTESTENABLE, oldSc);
		m_dev->SetRenderState(D3DRS_STENCILENABLE, oldSt);
		m_dev->SetRenderState(D3DRS_ZWRITEENABLE, oldZw);
		m_dev->SetRenderState(D3DRS_ZENABLE, oldZe);
		m_dev->SetRenderState(D3DRS_COLORWRITEENABLE, oldCwe);
		m_dev->SetRenderState(D3DRS_SEPARATEALPHABLENDENABLE, oldSepAb);
		m_dev->SetRenderState(D3DRS_BLENDOP, oldBop);
		m_dev->SetRenderState(D3DRS_DESTBLEND, oldDst);
		m_dev->SetRenderState(D3DRS_SRCBLEND, oldSrc);
		m_dev->SetRenderState(D3DRS_ALPHABLENDENABLE, oldAb);
		if (oldDecl) {
			m_dev->SetVertexDeclaration(oldDecl);
			oldDecl->Release();
		} else if (oldFvf) {
			m_dev->SetFVF(oldFvf);
		} else {
			m_dev->SetVertexDeclaration(nullptr);
		}
		m_dev->SetStreamSource(0, oldVb0, oldVbOff0, oldVbStr0);
		m_dev->SetIndices(oldIb);
		m_dev->SetVertexShader(oldVs);
		m_dev->SetPixelShader(oldPs);
		m_dev->SetTexture(0, oldTex);
		if (oldVb0) oldVb0->Release();
		if (oldIb)  oldIb->Release();
		if (oldTex) oldTex->Release();
		if (oldVs)  oldVs->Release();
		if (oldPs)  oldPs->Release();
		return m_lineHeight;
	}

	volatile LONG                           m_ref = 1;
	IDirect3DDevice9                       *m_dev;
	ID3DXFontRaw                           *m_real;
	TEXTMETRICW                             m_tm{};
	int                                     m_lineHeight = 16;
	IDirect3DTexture9                      *m_atlasTex   = nullptr;
	HDC                                     m_memDc      = nullptr;
	HBITMAP                                 m_dib        = nullptr;
	HGDIOBJ                                 m_oldDib     = nullptr;
	HGDIOBJ                                 m_oldFont    = nullptr;
	uint32_t                               *m_dibBits    = nullptr;
	int                                     m_dibW       = 0;
	int                                     m_dibH       = 0;
	uint32_t                                m_penX = 1, m_penY = 1, m_rowH = 0;
	std::unordered_map<wchar_t, GlyphInfo>  m_glyphs;
	const GlyphInfo                        *m_fastAscii[128] = {};
	const GlyphInfo                        *m_fastCyr[96]    = {};
	std::vector<TextVert>                   m_verts;
	std::vector<uint16_t>                   m_indices;
};

using CreateFontAFn    = HRESULT(WINAPI *)(IDirect3DDevice9 *, INT, UINT, UINT, UINT, BOOL, DWORD, DWORD, DWORD, DWORD, LPCSTR, ID3DXFontRaw **);
using CreateFontWFn    = HRESULT(WINAPI *)(IDirect3DDevice9 *, INT, UINT, UINT, UINT, BOOL, DWORD, DWORD, DWORD, DWORD, LPCWSTR, ID3DXFontRaw **);
using CreateFontIndAFn = HRESULT(WINAPI *)(IDirect3DDevice9 *, const D3DXFontDescA *, ID3DXFontRaw **);
using CreateFontIndWFn = HRESULT(WINAPI *)(IDirect3DDevice9 *, const D3DXFontDescW *, ID3DXFontRaw **);

SRWLOCK           g_sampFontLock   = SRWLOCK_INIT;
SampWorldFontSpec g_sampWorldFont{};
int32_t           g_lastMainFontH  = 0;
uint32_t          g_lastMainFontW  = 0;
uint32_t          g_lastMainFontCnt = 0;
wchar_t           g_lastMainFace[32] = {};
thread_local int  g_sampFontCreateDepth = 0;

bool IsAddressInModule(const void *addr, HMODULE mod)
{
	if (!addr || !mod) return false;
	HMODULE fm = nullptr;
	if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
	                        static_cast<LPCSTR>(addr), &fm))
		return false;
	return fm == mod;
}

HMODULE GetSampModule()
{
	HMODULE hSamp = GetModuleHandleA("samp.dll");
	if (!hSamp) hSamp = GetModuleHandleA("azmp.dll");
	return hSamp;
}

bool IsCallReturnSite(const void *addr)
{
	const auto *p = static_cast<const uint8_t *>(addr);
	__try {
		if (p[-5] == 0xE8u) return true;
		if (p[-6] == 0xFFu && p[-5] == 0x15u) return true;
		if (p[-2] == 0xFFu && ((p[-1] & 0xF8u) == 0xD0u || (p[-1] & 0xF8u) == 0x10u)) return true;
		if (p[-3] == 0xFFu && (p[-2] & 0xF8u) == 0x50u) return true;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
	}
	return false;
}

bool IsCallerSampDll(HMODULE d3dxMod, const void *retAddr, void *retAddrSlot)
{
	if (g_sampFontCreateDepth > 0) return true;
	HMODULE hSamp = GetSampModule();
	if (!hSamp) return false;
	if (IsAddressInModule(retAddr, hSamp)) return true;
	// SA-MP CFonts::Reset() clobbers EBP with fontHeight before calling D3DXCreateFontA, which breaks
	// CaptureStackBackTrace(). When called from inside d3dx9_*.dll (D3DXCreateFontA -> D3DXCreateFontIndirectA),
	// scan only D3DXCreateFontA/W's immediate stack frame (~160 B) for a direct CALL return site inside samp.dll.
	if (!d3dxMod || !retAddrSlot || !IsAddressInModule(retAddr, d3dxMod))
		return false;
	const auto *tib = reinterpret_cast<const NT_TIB *>(NtCurrentTeb());
	const uintptr_t stackBase  = tib ? reinterpret_cast<uintptr_t>(tib->StackBase) : 0u;
	const uintptr_t stackLimit = tib ? reinterpret_cast<uintptr_t>(tib->StackLimit) : 0u;
	const auto *sp = static_cast<const uintptr_t *>(retAddrSlot);
	__try {
		for (size_t i = 1u; i <= 40u; ++i) {
			const uintptr_t slotAddr = reinterpret_cast<uintptr_t>(sp + i);
			if (slotAddr < stackLimit || slotAddr + sizeof(uintptr_t) > stackBase) break;
			const void *cand = reinterpret_cast<const void *>(sp[i]);
			if (IsAddressInModule(cand, hSamp) && reinterpret_cast<uintptr_t>(cand) >= reinterpret_cast<uintptr_t>(hSamp) + 0x1000u && IsCallReturnSite(cand))
				return true;
		}
	} __except (EXCEPTION_EXECUTE_HANDLER) {
	}
	return false;
}

void ObserveSampFontCreate(int32_t height, uint32_t width, uint32_t weight, uint32_t mipLevels,
                           BOOL italic, BYTE charSet, BYTE quality, BYTE pitchAndFamily,
                           const wchar_t *faceW, const char *faceAForLog)
{
	// SA-MP CFonts::Reset() (0.3.7-R1..R5, 0.3DL) creates 4 back-to-back ANTIALIASED_QUALITY fonts:
	// m_pFont (H), m_pShadow (H), m_pLittleFont (H-2), m_pLittleShadow (H-2).
	// Requiring quality==ANTIALIASED_QUALITY and two H calls before H-2 prevents CreateObjectMaterialText
	// (quality==DEFAULT_QUALITY, single font per billboard) from ever overwriting g_sampWorldFont.
	if (width != 0u || height < 4 || height > 48 || mipLevels != 1u ||
	    quality != ANTIALIASED_QUALITY || charSet == SYMBOL_CHARSET ||
	    !faceW || faceW[0] == L'\0' || _wcsnicmp(faceW, L"GTAWEAP", 7) == 0) {
		return;
	}
	bool captured = false;
	AcquireSRWLockExclusive(&g_sampFontLock);
	if (g_lastMainFontCnt >= 2u && g_lastMainFontH == height + 2 && g_lastMainFontW == weight &&
	    _wcsicmp(g_lastMainFace, faceW) == 0) {
		g_sampWorldFont.lfHeight       = height;
		g_sampWorldFont.weight         = weight;
		g_sampWorldFont.italic         = italic ? 1u : 0u;
		g_sampWorldFont.charSet        = charSet;
		g_sampWorldFont.quality        = quality;
		g_sampWorldFont.pitchAndFamily = pitchAndFamily;
		wcsncpy_s(g_sampWorldFont.faceName, faceW, _TRUNCATE);
		++g_sampWorldFont.generation;
		g_lastMainFontH   = 0; // ignore the 4th m_pLittleShadow call right after m_pLittleFont
		g_lastMainFontCnt = 0;
		captured = true;
	} else if (g_lastMainFontH == height && g_lastMainFontW == weight &&
	           _wcsicmp(g_lastMainFace, faceW) == 0) {
		++g_lastMainFontCnt;
	} else {
		g_lastMainFontH   = height;
		g_lastMainFontW   = weight;
		g_lastMainFontCnt = 1u;
		wcsncpy_s(g_lastMainFace, faceW, _TRUNCATE);
	}
	ReleaseSRWLockExclusive(&g_sampFontLock);
	if (captured) {
		LogInfo("FontAtlas: captured SA-MP world font ('%s', lfHeight=%d, weight=%u)",
		        faceAForLog ? faceAForLog : "Arial", height, weight);
	}
}

constexpr size_t kMaxFontDllSlots = 8u;
HMODULE          g_hookedFontMods[kMaxFontDllSlots] = {};
CreateFontAFn    g_origCreateFontA[kMaxFontDllSlots] = {};
CreateFontWFn    g_origCreateFontW[kMaxFontDllSlots] = {};
CreateFontIndAFn g_origCreateFontIndA[kMaxFontDllSlots] = {};
CreateFontIndWFn g_origCreateFontIndW[kMaxFontDllSlots] = {};
size_t           g_hookedFontModCount = 0;

template <size_t Slot>
HRESULT WINAPI hkCreateFontA(IDirect3DDevice9 *dev, INT h, UINT w, UINT weight, UINT mips, BOOL italic,
                             DWORD charSet, DWORD outPrec, DWORD quality, DWORD pitchFam, LPCSTR face, ID3DXFontRaw **pp)
{
	const bool fromSamp = IsAddressInModule(_ReturnAddress(), GetSampModule());
	if (fromSamp) ++g_sampFontCreateDepth;
	const HRESULT hr = g_origCreateFontA[Slot](dev, h, w, weight, mips, italic, charSet, outPrec, quality, pitchFam, face, pp);
	if (fromSamp) --g_sampFontCreateDepth;
	return hr;
}

template <size_t Slot>
HRESULT WINAPI hkCreateFontW(IDirect3DDevice9 *dev, INT h, UINT w, UINT weight, UINT mips, BOOL italic,
                             DWORD charSet, DWORD outPrec, DWORD quality, DWORD pitchFam, LPCWSTR face, ID3DXFontRaw **pp)
{
	const bool fromSamp = IsAddressInModule(_ReturnAddress(), GetSampModule());
	if (fromSamp) ++g_sampFontCreateDepth;
	const HRESULT hr = g_origCreateFontW[Slot](dev, h, w, weight, mips, italic, charSet, outPrec, quality, pitchFam, face, pp);
	if (fromSamp) --g_sampFontCreateDepth;
	return hr;
}

template <size_t Slot>
HRESULT WINAPI hkCreateFontIndirectA(IDirect3DDevice9 *dev, const D3DXFontDescA *desc, ID3DXFontRaw **pp)
{
	ID3DXFontRaw *real = nullptr;
	const HRESULT hr = g_origCreateFontIndA[Slot](dev, desc, &real);
	if (FAILED(hr) || !real || !pp) {
		if (pp) *pp = real;
		return hr;
	}
	if (desc && IsCallerSampDll(g_hookedFontMods[Slot], _ReturnAddress(), _AddressOfReturnAddress())) {
		wchar_t faceW[32]{};
		MultiByteToWideChar(CP_ACP, 0, desc->FaceName, -1, faceW, 32);
		faceW[31] = L'\0';
		ObserveSampFontCreate(desc->Height, desc->Width, desc->Weight, desc->MipLevels,
		                      desc->Italic, desc->CharSet, desc->Quality, desc->PitchAndFamily,
		                      faceW, desc->FaceName);
	}
	// Never wrap symbol/icon fonts (e.g. SA-MP killlist GTAWEAPON3 weapon icon font) or when FontAtlas=0.
	if (!g_cfg.fontAtlas || (desc && (desc->CharSet == SYMBOL_CHARSET || _strnicmp(desc->FaceName, "GTAWEAP", 7) == 0))) {
		*pp = real;
		return D3D_OK;
	}
	*pp = new ProxyID3DXFont(dev, real);
	real->Release();
	return D3D_OK;
}

template <size_t Slot>
HRESULT WINAPI hkCreateFontIndirectW(IDirect3DDevice9 *dev, const D3DXFontDescW *desc, ID3DXFontRaw **pp)
{
	ID3DXFontRaw *real = nullptr;
	const HRESULT hr = g_origCreateFontIndW[Slot](dev, desc, &real);
	if (FAILED(hr) || !real || !pp) {
		if (pp) *pp = real;
		return hr;
	}
	if (desc && IsCallerSampDll(g_hookedFontMods[Slot], _ReturnAddress(), _AddressOfReturnAddress())) {
		char faceA[32]{};
		WideCharToMultiByte(CP_ACP, 0, desc->FaceName, -1, faceA, 32, nullptr, nullptr);
		faceA[31] = '\0';
		ObserveSampFontCreate(desc->Height, desc->Width, desc->Weight, desc->MipLevels,
		                      desc->Italic, desc->CharSet, desc->Quality, desc->PitchAndFamily,
		                      desc->FaceName, faceA);
	}
	if (!g_cfg.fontAtlas || (desc && (desc->CharSet == SYMBOL_CHARSET || _wcsnicmp(desc->FaceName, L"GTAWEAP", 7) == 0))) {
		*pp = real;
		return D3D_OK;
	}
	*pp = new ProxyID3DXFont(dev, real);
	real->Release();
	return D3D_OK;
}

struct D3DXProjVec3 { float x, y, z; };
using D3DXVec3ProjectFn = D3DXProjVec3 *(WINAPI *)(D3DXProjVec3 *, const D3DXProjVec3 *, const D3DVIEWPORT9 *, const D3DMATRIX *, const D3DMATRIX *, const D3DMATRIX *);
D3DXVec3ProjectFn g_origVec3Project[kMaxFontDllSlots] = {};

template <size_t Slot>
D3DXProjVec3 *WINAPI hkVec3Project(D3DXProjVec3 *pOut, const D3DXProjVec3 *pV, const D3DVIEWPORT9 *pVp,
                                   const D3DMATRIX *pProj, const D3DMATRIX *pView, const D3DMATRIX *pWorld)
{
	D3DXProjVec3 *ret = g_origVec3Project[Slot](pOut, pV, pVp, pProj, pView, pWorld);
	if (ret && pV && pProj && pView && fabsf(pProj->_34) > 0.5f && fabsf(pProj->_44) < 0.5f &&
	    (!pVp || (pVp->Width >= 320u && pVp->Height >= 240u)) &&
	    isfinite(ret->x) && isfinite(ret->y) && isfinite(ret->z) && ret->z > 1e-4f && ret->z < 1.0f) {
		float wx = pV->x, wy = pV->y, wz = pV->z;
		if (pWorld) {
			wx = pV->x * pWorld->_11 + pV->y * pWorld->_21 + pV->z * pWorld->_31 + pWorld->_41;
			wy = pV->x * pWorld->_12 + pV->y * pWorld->_22 + pV->z * pWorld->_32 + pWorld->_42;
			wz = pV->x * pWorld->_13 + pV->y * pWorld->_23 + pV->z * pWorld->_33 + pWorld->_43;
		}
		const float clipW = (wx * pView->_13 + wy * pView->_23 + wz * pView->_33 + pView->_43) * pProj->_34;
		if (isfinite(wx) && isfinite(wy) && isfinite(wz) && isfinite(clipW) && clipW > 0.35f)
			mc::retained::World2DAnchorCollector::Instance().RecordCalcScreenAnchor(wx, wy, wz, ret->x, ret->y, clipW);
	}
	return ret;
}

void *const kVec3ProjThunks[kMaxFontDllSlots] = {
	reinterpret_cast<void *>(&hkVec3Project<0>), reinterpret_cast<void *>(&hkVec3Project<1>), reinterpret_cast<void *>(&hkVec3Project<2>), reinterpret_cast<void *>(&hkVec3Project<3>),
	reinterpret_cast<void *>(&hkVec3Project<4>), reinterpret_cast<void *>(&hkVec3Project<5>), reinterpret_cast<void *>(&hkVec3Project<6>), reinterpret_cast<void *>(&hkVec3Project<7>),
};
void *const kFontCreateThunksA[kMaxFontDllSlots] = {
	reinterpret_cast<void *>(&hkCreateFontA<0>), reinterpret_cast<void *>(&hkCreateFontA<1>), reinterpret_cast<void *>(&hkCreateFontA<2>), reinterpret_cast<void *>(&hkCreateFontA<3>),
	reinterpret_cast<void *>(&hkCreateFontA<4>), reinterpret_cast<void *>(&hkCreateFontA<5>), reinterpret_cast<void *>(&hkCreateFontA<6>), reinterpret_cast<void *>(&hkCreateFontA<7>),
};
void *const kFontCreateThunksW[kMaxFontDllSlots] = {
	reinterpret_cast<void *>(&hkCreateFontW<0>), reinterpret_cast<void *>(&hkCreateFontW<1>), reinterpret_cast<void *>(&hkCreateFontW<2>), reinterpret_cast<void *>(&hkCreateFontW<3>),
	reinterpret_cast<void *>(&hkCreateFontW<4>), reinterpret_cast<void *>(&hkCreateFontW<5>), reinterpret_cast<void *>(&hkCreateFontW<6>), reinterpret_cast<void *>(&hkCreateFontW<7>),
};
void *const kFontThunksA[kMaxFontDllSlots] = {
	reinterpret_cast<void *>(&hkCreateFontIndirectA<0>), reinterpret_cast<void *>(&hkCreateFontIndirectA<1>), reinterpret_cast<void *>(&hkCreateFontIndirectA<2>), reinterpret_cast<void *>(&hkCreateFontIndirectA<3>),
	reinterpret_cast<void *>(&hkCreateFontIndirectA<4>), reinterpret_cast<void *>(&hkCreateFontIndirectA<5>), reinterpret_cast<void *>(&hkCreateFontIndirectA<6>), reinterpret_cast<void *>(&hkCreateFontIndirectA<7>),
};
void *const kFontThunksW[kMaxFontDllSlots] = {
	reinterpret_cast<void *>(&hkCreateFontIndirectW<0>), reinterpret_cast<void *>(&hkCreateFontIndirectW<1>), reinterpret_cast<void *>(&hkCreateFontIndirectW<2>), reinterpret_cast<void *>(&hkCreateFontIndirectW<3>),
	reinterpret_cast<void *>(&hkCreateFontIndirectW<4>), reinterpret_cast<void *>(&hkCreateFontIndirectW<5>), reinterpret_cast<void *>(&hkCreateFontIndirectW<6>), reinterpret_cast<void *>(&hkCreateFontIndirectW<7>),
};

} // namespace

void HookD3DX9FontExports(HMODULE hD3DX)
{
	if (!hD3DX) return;
	for (size_t i = 0; i < g_hookedFontModCount; ++i) {
		if (g_hookedFontMods[i] == hD3DX)
			return;
	}
	if (g_hookedFontModCount >= kMaxFontDllSlots)
		return;
	const size_t slot = g_hookedFontModCount++;
	g_hookedFontMods[slot] = hD3DX;
	// Hook EVERY loaded d3dx9_*.dll independently (e.g. SAMPFUNCS d3dx9_43.dll AND SA-MP d3dx9_25.dll).
	PatchExportJump5(hD3DX, "D3DXCreateFontA", kFontCreateThunksA[slot],
	                 reinterpret_cast<void **>(&g_origCreateFontA[slot]));
	PatchExportJump5(hD3DX, "D3DXCreateFontW", kFontCreateThunksW[slot],
	                 reinterpret_cast<void **>(&g_origCreateFontW[slot]));
	if (PatchExportJump5(hD3DX, "D3DXCreateFontIndirectA", kFontThunksA[slot],
	                     reinterpret_cast<void **>(&g_origCreateFontIndA[slot]))) {
		LogInfo("FontAtlas: hooked D3DXCreateFontIndirectA (slot=%zu mod=%p)", slot, static_cast<void *>(hD3DX));
	}
	if (PatchExportJump5(hD3DX, "D3DXCreateFontIndirectW", kFontThunksW[slot],
	                     reinterpret_cast<void **>(&g_origCreateFontIndW[slot]))) {
		LogInfo("FontAtlas: hooked D3DXCreateFontIndirectW (slot=%zu mod=%p)", slot, static_cast<void *>(hD3DX));
	}
	if (PatchExportJump5(hD3DX, "D3DXVec3Project", kVec3ProjThunks[slot],
	                     reinterpret_cast<void **>(&g_origVec3Project[slot]))) {
		LogInfo("World2DAnchors: hooked D3DXVec3Project (slot=%zu mod=%p)", slot, static_cast<void *>(hD3DX));
	}
}

bool GetSampWorldFontSpec(SampWorldFontSpec &out)
{
	AcquireSRWLockShared(&g_sampFontLock);
	out = g_sampWorldFont;
	ReleaseSRWLockShared(&g_sampFontLock);
	return out.generation != 0u;
}

} // namespace mc::gfx
