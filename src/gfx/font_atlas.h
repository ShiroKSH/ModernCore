// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <stdint.h>
#include <windows.h>

namespace mc::gfx {

struct SampWorldFontSpec {
	int32_t  lfHeight       = 0;
	uint32_t weight         = FW_BOLD;
	uint8_t  italic         = 0u;
	uint8_t  charSet        = DEFAULT_CHARSET;
	uint8_t  quality        = ANTIALIASED_QUALITY;
	uint8_t  pitchAndFamily = DEFAULT_PITCH;
	uint32_t generation     = 0u;
	wchar_t  faceName[32]   = L"Arial";
};

// Tier-0 version-agnostic text cache: wraps ID3DXFont in d3dx9_25..43.dll with a GDI glyph atlas.
void HookD3DX9FontExports(HMODULE hD3DX);

// Thread-safe snapshot of SA-MP CFonts::m_pLittleFont (used by nametags & 3D labels, obeys /fontsize & sa-mp.cfg).
bool GetSampWorldFontSpec(SampWorldFontSpec &out);

} // namespace mc::gfx
