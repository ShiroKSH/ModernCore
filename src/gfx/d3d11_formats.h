// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <d3d9.h>
#include <dxgi.h>
#include <stdint.h>

namespace mc::gfx {

struct FormatInfo {
	DXGI_FORMAT texFmt            = DXGI_FORMAT_UNKNOWN;
	DXGI_FORMAT srvFmt            = DXGI_FORMAT_UNKNOWN;
	DXGI_FORMAT rtvFmt            = DXGI_FORMAT_UNKNOWN;
	DXGI_FORMAT dsvFmt            = DXGI_FORMAT_UNKNOWN;
	uint32_t    bytesPerPixel     = 4;
	bool        isBlockCompressed = false;
	bool        isDepth           = false;
	bool        needsCpuConv      = false;
};

inline bool IsBlockCompressedD3D9Format(D3DFORMAT fmt)
{
	const uint32_t f = static_cast<uint32_t>(fmt);
	return f == D3DFMT_DXT1 || f == D3DFMT_DXT2 || f == D3DFMT_DXT3 || f == D3DFMT_DXT4 ||
	       f == D3DFMT_DXT5 || f == MAKEFOURCC('A', 'T', 'I', '1') || f == MAKEFOURCC('A', 'T', 'I', '2');
}

FormatInfo GetFormatInfo(D3DFORMAT fmt, bool isRenderTarget, uint32_t baseW = 4, uint32_t baseH = 4);
uint32_t   CalcMipRowPitch(D3DFORMAT fmt, uint32_t w);
uint32_t   CalcMipSliceSize(D3DFORMAT fmt, uint32_t w, uint32_t h);

void ConvertToBgra8(D3DFORMAT srcFmt, const uint8_t *src, int srcPitch,
                    uint8_t *dstBgra, int dstPitch, uint32_t w, uint32_t h);
void ConvertFromBgra8(D3DFORMAT dstFmt, const uint8_t *srcBgra, int srcPitch,
                      uint8_t *dst, int dstPitch, uint32_t w, uint32_t h);

} // namespace mc::gfx
