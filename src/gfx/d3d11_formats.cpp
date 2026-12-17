// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_formats.h"
#include "../core/job_system.h"

#include <d3d11.h>
#include <dxgi1_6.h>
#include <algorithm>
#include <emmintrin.h>
#include <string.h>
#include <vector>

namespace mc::gfx {

namespace {

uint32_t AlignUp4(uint32_t v) { return (v + 3u) & ~3u; }

uint8_t Expand5(uint32_t v) { return static_cast<uint8_t>((v << 3) | (v >> 2)); }
uint8_t Expand6(uint32_t v) { return static_cast<uint8_t>((v << 2) | (v >> 4)); }
uint8_t Expand4(uint32_t v) { return static_cast<uint8_t>((v << 4) | v); }

} // namespace

FormatInfo GetFormatInfo(D3DFORMAT fmt, bool isRenderTarget, uint32_t baseW, uint32_t baseH)
{
	FormatInfo fi{};
	const bool sub4 = (baseW < 4u || baseH < 4u || (baseW & 3u) != 0u || (baseH & 3u) != 0u);

	switch (static_cast<uint32_t>(fmt)) {
	case D3DFMT_A8R8G8B8:
		fi.texFmt = fi.srvFmt = fi.rtvFmt = DXGI_FORMAT_B8G8R8A8_UNORM;
		fi.bytesPerPixel = 4;
		return fi;
	case D3DFMT_X8R8G8B8:
		if (isRenderTarget) {
			// Hardware-enforced alpha=1.0 on SRV reads (D3D9 X8R8G8B8 contract, e.g. CPostEffects frontbuffer RT).
			fi.texFmt = fi.srvFmt = fi.rtvFmt = DXGI_FORMAT_B8G8R8X8_UNORM;
			fi.bytesPerPixel = 4;
			fi.needsCpuConv = false;
			return fi;
		}
		// Force alpha=255 via CPU conv on non-RT uploads so shaders sampling alpha never see 0.
		fi.texFmt = fi.srvFmt = fi.rtvFmt = DXGI_FORMAT_B8G8R8A8_UNORM;
		fi.bytesPerPixel = 4;
		fi.needsCpuConv = true;
		return fi;
	case D3DFMT_A8B8G8R8:
	case D3DFMT_X8B8G8R8:
		fi.texFmt = fi.srvFmt = fi.rtvFmt = DXGI_FORMAT_R8G8B8A8_UNORM;
		fi.bytesPerPixel = 4;
		fi.needsCpuConv = (fmt == D3DFMT_X8B8G8R8 && !isRenderTarget);
		return fi;
	case D3DFMT_A8:
		fi.texFmt = fi.srvFmt = fi.rtvFmt = DXGI_FORMAT_A8_UNORM;
		fi.bytesPerPixel = 1;
		return fi;
	case D3DFMT_R5G6B5:
	case D3DFMT_A1R5G5B5:
	case D3DFMT_X1R5G5B5:
	case D3DFMT_A4R4G4B4:
	case D3DFMT_X4R4G4B4:
	case D3DFMT_A8L8:
		fi.texFmt = fi.srvFmt = fi.rtvFmt = DXGI_FORMAT_B8G8R8A8_UNORM;
		fi.bytesPerPixel = 2;
		fi.needsCpuConv = true;
		return fi;
	case D3DFMT_L8:
		fi.texFmt = fi.srvFmt = fi.rtvFmt = DXGI_FORMAT_B8G8R8A8_UNORM;
		fi.bytesPerPixel = 1;
		fi.needsCpuConv = true;
		return fi;
	case D3DFMT_R8G8B8:
		fi.texFmt = fi.srvFmt = fi.rtvFmt = DXGI_FORMAT_B8G8R8A8_UNORM;
		fi.bytesPerPixel = 3;
		fi.needsCpuConv = true;
		return fi;
	case D3DFMT_DXT1:
		if (sub4) {
			fi.texFmt = fi.srvFmt = DXGI_FORMAT_B8G8R8A8_UNORM;
			fi.bytesPerPixel = 8;
			fi.needsCpuConv = true;
			return fi;
		}
		fi.texFmt = fi.srvFmt = DXGI_FORMAT_BC1_UNORM;
		fi.bytesPerPixel = 8;
		fi.isBlockCompressed = true;
		return fi;
	case D3DFMT_DXT2:
	case D3DFMT_DXT3:
		if (sub4) {
			fi.texFmt = fi.srvFmt = DXGI_FORMAT_B8G8R8A8_UNORM;
			fi.bytesPerPixel = 16;
			fi.needsCpuConv = true;
			return fi;
		}
		fi.texFmt = fi.srvFmt = DXGI_FORMAT_BC2_UNORM;
		fi.bytesPerPixel = 16;
		fi.isBlockCompressed = true;
		return fi;
	case D3DFMT_DXT4:
	case D3DFMT_DXT5:
		if (sub4) {
			fi.texFmt = fi.srvFmt = DXGI_FORMAT_B8G8R8A8_UNORM;
			fi.bytesPerPixel = 16;
			fi.needsCpuConv = true;
			return fi;
		}
		fi.texFmt = fi.srvFmt = DXGI_FORMAT_BC3_UNORM;
		fi.bytesPerPixel = 16;
		fi.isBlockCompressed = true;
		return fi;
	case D3DFMT_R16F:
		fi.texFmt = fi.srvFmt = fi.rtvFmt = DXGI_FORMAT_R16_FLOAT;
		fi.bytesPerPixel = 2;
		return fi;
	case D3DFMT_G16R16F:
		fi.texFmt = fi.srvFmt = fi.rtvFmt = DXGI_FORMAT_R16G16_FLOAT;
		fi.bytesPerPixel = 4;
		return fi;
	case D3DFMT_A16B16G16R16F:
		fi.texFmt = fi.srvFmt = fi.rtvFmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
		fi.bytesPerPixel = 8;
		return fi;
	case D3DFMT_R32F:
		fi.texFmt = fi.srvFmt = fi.rtvFmt = DXGI_FORMAT_R32_FLOAT;
		fi.bytesPerPixel = 4;
		return fi;
	case D3DFMT_G32R32F:
		fi.texFmt = fi.srvFmt = fi.rtvFmt = DXGI_FORMAT_R32G32_FLOAT;
		fi.bytesPerPixel = 8;
		return fi;
	case D3DFMT_A32B32G32R32F:
		fi.texFmt = fi.srvFmt = fi.rtvFmt = DXGI_FORMAT_R32G32B32A32_FLOAT;
		fi.bytesPerPixel = 16;
		return fi;
	case D3DFMT_L16:
		fi.texFmt = fi.srvFmt = fi.rtvFmt = DXGI_FORMAT_R16_UNORM;
		fi.bytesPerPixel = 2;
		return fi;
	case D3DFMT_G16R16:
		fi.texFmt = fi.srvFmt = fi.rtvFmt = DXGI_FORMAT_R16G16_UNORM;
		fi.bytesPerPixel = 4;
		return fi;
	case D3DFMT_A16B16G16R16:
		fi.texFmt = fi.srvFmt = fi.rtvFmt = DXGI_FORMAT_R16G16B16A16_UNORM;
		fi.bytesPerPixel = 8;
		return fi;
	case D3DFMT_A2B10G10R10:
		fi.texFmt = fi.srvFmt = fi.rtvFmt = DXGI_FORMAT_R10G10B10A2_UNORM;
		fi.bytesPerPixel = 4;
		return fi;
	case D3DFMT_V8U8:
		fi.texFmt = fi.srvFmt = DXGI_FORMAT_R8G8_SNORM;
		fi.rtvFmt = isRenderTarget ? DXGI_FORMAT_R8G8_SNORM : DXGI_FORMAT_UNKNOWN;
		fi.bytesPerPixel = 2;
		return fi;
	case D3DFMT_Q8W8V8U8:
		fi.texFmt = fi.srvFmt = DXGI_FORMAT_R8G8B8A8_SNORM;
		fi.rtvFmt = isRenderTarget ? DXGI_FORMAT_R8G8B8A8_SNORM : DXGI_FORMAT_UNKNOWN;
		fi.bytesPerPixel = 4;
		return fi;
	case MAKEFOURCC('A', 'T', 'I', '1'):
		// D3D9 ATI1 replicates single channel to (r,r,r,1), whereas D3D11 BC4_UNORM samples (r,0,0,1).
		fi.texFmt = fi.srvFmt = DXGI_FORMAT_B8G8R8A8_UNORM; fi.bytesPerPixel = 8; fi.needsCpuConv = true; return fi;
	case MAKEFOURCC('A', 'T', 'I', '2'):
		// D3D9 ATI2 (3Dc) stores Block0=Green, Block1=Red (opposite of D3D11 BC5_UNORM R/G order).
		fi.texFmt = fi.srvFmt = DXGI_FORMAT_B8G8R8A8_UNORM; fi.bytesPerPixel = 16; fi.needsCpuConv = true; return fi;
	case D3DFMT_D24S8:
	case D3DFMT_D24X8:
	case D3DFMT_D24X4S4:
	case D3DFMT_D32:
	case MAKEFOURCC('I', 'N', 'T', 'Z'):
		fi.texFmt = DXGI_FORMAT_R32G8X24_TYPELESS;
		fi.srvFmt = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
		fi.dsvFmt = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
		fi.bytesPerPixel = 8;
		fi.isDepth = true;
		return fi;
	case D3DFMT_D16:
	case D3DFMT_D16_LOCKABLE:
		fi.texFmt = DXGI_FORMAT_R16_TYPELESS;
		fi.srvFmt = DXGI_FORMAT_R16_UNORM;
		fi.dsvFmt = DXGI_FORMAT_D16_UNORM;
		fi.bytesPerPixel = 2;
		fi.isDepth = true;
		return fi;
	default:
		fi.texFmt = fi.srvFmt = fi.rtvFmt = DXGI_FORMAT_B8G8R8A8_UNORM;
		fi.bytesPerPixel = 4;
		return fi;
	}
}

uint32_t CalcMipRowPitch(D3DFORMAT fmt, uint32_t w)
{
	if (w == 0)
		w = 1;
	switch (static_cast<uint32_t>(fmt)) {
	case D3DFMT_DXT1:
	case MAKEFOURCC('A', 'T', 'I', '1'):
		return (AlignUp4(w) / 4u) * 8u;
	case D3DFMT_DXT2:
	case D3DFMT_DXT3:
	case D3DFMT_DXT4:
	case D3DFMT_DXT5:
	case MAKEFOURCC('A', 'T', 'I', '2'):
		return (AlignUp4(w) / 4u) * 16u;
	default: {
		const FormatInfo fi = GetFormatInfo(fmt, false);
		// D3D9 guarantees 4-byte DWORD-aligned D3DLOCKED_RECT::Pitch (RenderWare _rwD3D9NativeTextureRead
		// writes TXD mip slices authored with DWORD-aligned pitch directly into m_cpuBuf without bounds checks).
		return AlignUp4(w * fi.bytesPerPixel);
	}
	}
}

uint32_t CalcMipSliceSize(D3DFORMAT fmt, uint32_t w, uint32_t h)
{
	if (w == 0) w = 1;
	if (h == 0) h = 1;
	const uint32_t pitch = CalcMipRowPitch(fmt, w);
	switch (static_cast<uint32_t>(fmt)) {
	case D3DFMT_DXT1:
	case D3DFMT_DXT2:
	case D3DFMT_DXT3:
	case D3DFMT_DXT4:
	case D3DFMT_DXT5:
	case MAKEFOURCC('A', 'T', 'I', '1'):
	case MAKEFOURCC('A', 'T', 'I', '2'):
		return pitch * (AlignUp4(h) / 4u);
	default:
		return pitch * h;
	}
}

static void DecodeDxtRowsToBgra8(D3DFORMAT fmt, const uint8_t *src, int srcPitch,
                                 uint8_t *dstBgra, int dstPitch, uint32_t w, uint32_t h,
                                 uint32_t byBegin, uint32_t byEnd)
{
	const bool isDxt1  = (fmt == D3DFMT_DXT1);
	const bool isDxt23 = (fmt == D3DFMT_DXT2 || fmt == D3DFMT_DXT3);
	const uint32_t blkBytes = isDxt1 ? 8u : 16u;
	const uint32_t bxCnt = (w + 3u) / 4u;
	for (uint32_t by = byBegin; by < byEnd; ++by) {
		const uint8_t *bRow = src + static_cast<size_t>(by) * static_cast<size_t>(srcPitch);
		for (uint32_t bx = 0; bx < bxCnt; ++bx) {
			const uint8_t *blk = bRow + static_cast<size_t>(bx) * blkBytes;
			const uint8_t *cBlk = isDxt1 ? blk : (blk + 8);
			const uint16_t c0 = static_cast<uint16_t>(cBlk[0] | (cBlk[1] << 8));
			const uint16_t c1 = static_cast<uint16_t>(cBlk[2] | (cBlk[3] << 8));
			uint8_t pal[4][4]{};
			pal[0][2] = Expand5((c0 >> 11) & 31u); pal[0][1] = Expand6((c0 >> 5) & 63u); pal[0][0] = Expand5(c0 & 31u); pal[0][3] = 255u;
			pal[1][2] = Expand5((c1 >> 11) & 31u); pal[1][1] = Expand6((c1 >> 5) & 63u); pal[1][0] = Expand5(c1 & 31u); pal[1][3] = 255u;
			if (!isDxt1 || c0 > c1) {
				for (int ch = 0; ch < 3; ++ch) {
					pal[2][ch] = static_cast<uint8_t>((2u * pal[0][ch] + pal[1][ch] + 1u) / 3u);
					pal[3][ch] = static_cast<uint8_t>((pal[0][ch] + 2u * pal[1][ch] + 1u) / 3u);
				}
				pal[2][3] = pal[3][3] = 255u;
			} else {
				for (int ch = 0; ch < 3; ++ch) {
					pal[2][ch] = static_cast<uint8_t>((pal[0][ch] + pal[1][ch]) >> 1);
					pal[3][ch] = 0u;
				}
				pal[2][3] = 255u; pal[3][3] = 0u;
			}
			const uint32_t bits = static_cast<uint32_t>(cBlk[4]) | (static_cast<uint32_t>(cBlk[5]) << 8) |
			                      (static_cast<uint32_t>(cBlk[6]) << 16) | (static_cast<uint32_t>(cBlk[7]) << 24);
			uint8_t aPal[8]{};
			uint64_t aIdx = 0;
			if (!isDxt1 && !isDxt23) {
				aPal[0] = blk[0]; aPal[1] = blk[1];
				if (aPal[0] > aPal[1]) {
					for (int i = 1; i <= 6; ++i)
						aPal[i + 1] = static_cast<uint8_t>(((7 - i) * aPal[0] + i * aPal[1] + 3) / 7);
				} else {
					for (int i = 1; i <= 4; ++i)
						aPal[i + 1] = static_cast<uint8_t>(((5 - i) * aPal[0] + i * aPal[1] + 2) / 5);
					aPal[6] = 0u; aPal[7] = 255u;
				}
				for (int k = 0; k < 6; ++k) aIdx |= (static_cast<uint64_t>(blk[2 + k]) << (k * 8));
			}
			for (uint32_t py = 0; py < 4u; ++py) {
				const uint32_t y = by * 4u + py;
				if (y >= h) break;
				uint8_t *dRow = dstBgra + static_cast<size_t>(y) * static_cast<size_t>(dstPitch);
				for (uint32_t px = 0; px < 4u; ++px) {
					const uint32_t x = bx * 4u + px;
					if (x >= w) break;
					const uint32_t pi = py * 4u + px;
					const uint32_t ci = (bits >> (pi * 2u)) & 3u;
					uint8_t a = pal[ci][3];
					if (isDxt23) {
						const uint8_t a4 = (blk[pi >> 1] >> ((pi & 1u) * 4u)) & 0xFu;
						a = Expand4(a4);
					} else if (!isDxt1) {
						a = aPal[(aIdx >> (pi * 3u)) & 7u];
					}
					dRow[x * 4 + 0] = pal[ci][0];
					dRow[x * 4 + 1] = pal[ci][1];
					dRow[x * 4 + 2] = pal[ci][2];
					dRow[x * 4 + 3] = a;
				}
			}
		}
	}
}

static void ConvertRowsToBgra8(D3DFORMAT srcFmt, const uint8_t *src, int srcPitch,
                               uint8_t *dstBgra, int dstPitch, uint32_t w, uint32_t yBegin, uint32_t yEnd)
{
	const __m128i kAlphaFF = _mm_set1_epi32(static_cast<int>(0xFF000000u));
	for (uint32_t y = yBegin; y < yEnd; ++y) {
		const uint8_t *sRow = src + static_cast<size_t>(y) * static_cast<size_t>(srcPitch);
		uint8_t       *dRow = dstBgra + static_cast<size_t>(y) * static_cast<size_t>(dstPitch);

		switch (srcFmt) {
		case D3DFMT_X8R8G8B8:
		case D3DFMT_X8B8G8R8: {
			uint32_t x = 0;
			for (; x + 4u <= w; x += 4u) {
				__m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(sRow + x * 4u));
				_mm_storeu_si128(reinterpret_cast<__m128i *>(dRow + x * 4u), _mm_or_si128(v, kAlphaFF));
			}
			for (; x < w; ++x) {
				dRow[x * 4 + 0] = sRow[x * 4 + 0];
				dRow[x * 4 + 1] = sRow[x * 4 + 1];
				dRow[x * 4 + 2] = sRow[x * 4 + 2];
				dRow[x * 4 + 3] = 255u;
			}
			break;
		}
		case D3DFMT_R5G6B5:
			for (uint32_t x = 0; x < w; ++x) {
				const uint16_t p = *reinterpret_cast<const uint16_t *>(sRow + x * 2);
				dRow[x * 4 + 0] = Expand5(p & 0x1Fu);
				dRow[x * 4 + 1] = Expand6((p >> 5) & 0x3Fu);
				dRow[x * 4 + 2] = Expand5((p >> 11) & 0x1Fu);
				dRow[x * 4 + 3] = 255u;
			}
			break;
		case D3DFMT_A1R5G5B5:
		case D3DFMT_X1R5G5B5:
			for (uint32_t x = 0; x < w; ++x) {
				const uint16_t p = *reinterpret_cast<const uint16_t *>(sRow + x * 2);
				dRow[x * 4 + 0] = Expand5(p & 0x1Fu);
				dRow[x * 4 + 1] = Expand5((p >> 5) & 0x1Fu);
				dRow[x * 4 + 2] = Expand5((p >> 10) & 0x1Fu);
				dRow[x * 4 + 3] = (srcFmt == D3DFMT_X1R5G5B5 || (p & 0x8000u)) ? 255u : 0u;
			}
			break;
		case D3DFMT_A4R4G4B4:
		case D3DFMT_X4R4G4B4:
			for (uint32_t x = 0; x < w; ++x) {
				const uint16_t p = *reinterpret_cast<const uint16_t *>(sRow + x * 2);
				dRow[x * 4 + 0] = Expand4(p & 0xFu);
				dRow[x * 4 + 1] = Expand4((p >> 4) & 0xFu);
				dRow[x * 4 + 2] = Expand4((p >> 8) & 0xFu);
				dRow[x * 4 + 3] = (srcFmt == D3DFMT_X4R4G4B4) ? 255u : Expand4((p >> 12) & 0xFu);
			}
			break;
		case D3DFMT_L8:
			for (uint32_t x = 0; x < w; ++x) {
				const uint8_t l = sRow[x];
				dRow[x * 4 + 0] = l;
				dRow[x * 4 + 1] = l;
				dRow[x * 4 + 2] = l;
				dRow[x * 4 + 3] = 255u;
			}
			break;
		case D3DFMT_A8L8:
			for (uint32_t x = 0; x < w; ++x) {
				const uint8_t l = sRow[x * 2 + 0];
				const uint8_t a = sRow[x * 2 + 1];
				dRow[x * 4 + 0] = l;
				dRow[x * 4 + 1] = l;
				dRow[x * 4 + 2] = l;
				dRow[x * 4 + 3] = a;
			}
			break;
		case D3DFMT_R8G8B8:
			for (uint32_t x = 0; x < w; ++x) {
				dRow[x * 4 + 0] = sRow[x * 3 + 0];
				dRow[x * 4 + 1] = sRow[x * 3 + 1];
				dRow[x * 4 + 2] = sRow[x * 3 + 2];
				dRow[x * 4 + 3] = 255u;
			}
			break;
		default:
			// Sub-4x4 DXT fallback: fill opaque neutral gray to avoid invalid BC dimensions.
			for (uint32_t x = 0; x < w; ++x) {
				dRow[x * 4 + 0] = 192u;
				dRow[x * 4 + 1] = 192u;
				dRow[x * 4 + 2] = 192u;
				dRow[x * 4 + 3] = 255u;
			}
			break;
		}
	}
}

static void DecodeBc4Block(const uint8_t *blk, uint8_t out16[16])
{
	uint8_t pal[8]{ blk[0], blk[1] };
	if (pal[0] > pal[1]) {
		for (int i = 1; i <= 6; ++i) pal[i + 1] = static_cast<uint8_t>(((7 - i) * pal[0] + i * pal[1] + 3) / 7);
	} else {
		for (int i = 1; i <= 4; ++i) pal[i + 1] = static_cast<uint8_t>(((5 - i) * pal[0] + i * pal[1] + 2) / 5);
		pal[6] = 0u; pal[7] = 255u;
	}
	uint64_t idx = 0;
	for (int k = 0; k < 6; ++k) idx |= (static_cast<uint64_t>(blk[2 + k]) << (k * 8));
	for (uint32_t pi = 0; pi < 16u; ++pi) out16[pi] = pal[(idx >> (pi * 3u)) & 7u];
}

static void DecodeBc45RowsToBgra8(bool isBc5, const uint8_t *src, int srcPitch,
                                   uint8_t *dstBgra, int dstPitch, uint32_t w, uint32_t h)
{
	const uint32_t blkBytes = isBc5 ? 16u : 8u;
	const uint32_t bxCnt = (w + 3u) / 4u, byCnt = (h + 3u) / 4u;
	for (uint32_t by = 0; by < byCnt; ++by) {
		const uint8_t *bRow = src + static_cast<size_t>(by) * static_cast<size_t>(srcPitch);
		for (uint32_t bx = 0; bx < bxCnt; ++bx) {
			const uint8_t *blk = bRow + static_cast<size_t>(bx) * blkBytes;
			uint8_t c0[16]{}, c1[16]{};
			DecodeBc4Block(blk, c0);
			if (isBc5) DecodeBc4Block(blk + 8, c1);
			for (uint32_t py = 0; py < 4u; ++py) {
				const uint32_t y = by * 4u + py;
				if (y >= h) break;
				uint8_t *dRow = dstBgra + static_cast<size_t>(y) * static_cast<size_t>(dstPitch);
				for (uint32_t px = 0; px < 4u; ++px) {
					const uint32_t x = bx * 4u + px;
					if (x >= w) break;
					const uint32_t pi = py * 4u + px;
					dRow[x * 4 + 0] = isBc5 ? 0u : c0[pi];
					dRow[x * 4 + 1] = c0[pi];
					dRow[x * 4 + 2] = isBc5 ? c1[pi] : c0[pi];
					dRow[x * 4 + 3] = 255u;
				}
			}
		}
	}
}

void ConvertToBgra8(D3DFORMAT srcFmt, const uint8_t *src, int srcPitch,
                    uint8_t *dstBgra, int dstPitch, uint32_t w, uint32_t h)
{
	if (!src || !dstBgra || w == 0 || h == 0)
		return;
	const uint32_t uFmt = static_cast<uint32_t>(srcFmt);
	if (uFmt == MAKEFOURCC('A', 'T', 'I', '1') || uFmt == MAKEFOURCC('A', 'T', 'I', '2')) {
		DecodeBc45RowsToBgra8(uFmt == MAKEFOURCC('A', 'T', 'I', '2'), src, srcPitch, dstBgra, dstPitch, w, h);
		return;
	}
	const bool isDxt = (srcFmt == D3DFMT_DXT1 || srcFmt == D3DFMT_DXT2 || srcFmt == D3DFMT_DXT3 ||
	                    srcFmt == D3DFMT_DXT4 || srcFmt == D3DFMT_DXT5);
	const uint64_t pixels = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
	const bool useParallel = (h >= 64u && pixels >= 65536ull && JobSystem::Instance().WorkerCount() > 0u);

	if (isDxt) {
		const uint32_t byCnt = (h + 3u) / 4u;
		if (useParallel && byCnt >= 16u) {
			struct DxtCtx {
				D3DFORMAT fmt; const uint8_t *src; int srcPitch;
				uint8_t *dst; int dstPitch; uint32_t w, h;
			} ctx{ srcFmt, src, srcPitch, dstBgra, dstPitch, w, h };
			JobSystem::Instance().ParallelFor(byCnt, 4u, [](uint32_t b, uint32_t e, void *p) {
				const auto &c = *static_cast<const DxtCtx *>(p);
				DecodeDxtRowsToBgra8(c.fmt, c.src, c.srcPitch, c.dst, c.dstPitch, c.w, c.h, b, e);
			}, &ctx);
		} else {
			DecodeDxtRowsToBgra8(srcFmt, src, srcPitch, dstBgra, dstPitch, w, h, 0u, byCnt);
		}
		return;
	}

	if (useParallel) {
		struct RowCtx {
			D3DFORMAT fmt; const uint8_t *src; int srcPitch;
			uint8_t *dst; int dstPitch; uint32_t w;
		} ctx{ srcFmt, src, srcPitch, dstBgra, dstPitch, w };
		JobSystem::Instance().ParallelFor(h, 16u, [](uint32_t b, uint32_t e, void *p) {
			const auto &c = *static_cast<const RowCtx *>(p);
			ConvertRowsToBgra8(c.fmt, c.src, c.srcPitch, c.dst, c.dstPitch, c.w, b, e);
		}, &ctx);
	} else {
		ConvertRowsToBgra8(srcFmt, src, srcPitch, dstBgra, dstPitch, w, 0u, h);
	}
}

static void ConvertRowsFromBgra8(D3DFORMAT dstFmt, const uint8_t *srcBgra, int srcPitch,
                                 uint8_t *dst, int dstPitch, uint32_t w, uint32_t yBegin, uint32_t yEnd)
{
	for (uint32_t y = yBegin; y < yEnd; ++y) {
		const uint8_t *sRow = srcBgra + static_cast<size_t>(y) * static_cast<size_t>(srcPitch);
		uint8_t       *dRow = dst + static_cast<size_t>(y) * static_cast<size_t>(dstPitch);
		switch (dstFmt) {
		case D3DFMT_A8R8G8B8:
		case D3DFMT_X8R8G8B8:
			memcpy(dRow, sRow, static_cast<size_t>(w) * 4u);
			break;
		case D3DFMT_R5G6B5:
			for (uint32_t x = 0; x < w; ++x) {
				const uint16_t b = static_cast<uint16_t>(sRow[x * 4 + 0] >> 3);
				const uint16_t g = static_cast<uint16_t>(sRow[x * 4 + 1] >> 2);
				const uint16_t r = static_cast<uint16_t>(sRow[x * 4 + 2] >> 3);
				*reinterpret_cast<uint16_t *>(dRow + x * 2) = static_cast<uint16_t>((r << 11) | (g << 5) | b);
			}
			break;
		case D3DFMT_A4R4G4B4:
		case D3DFMT_X4R4G4B4:
			for (uint32_t x = 0; x < w; ++x) {
				const uint16_t b = static_cast<uint16_t>(sRow[x * 4 + 0] >> 4);
				const uint16_t g = static_cast<uint16_t>(sRow[x * 4 + 1] >> 4);
				const uint16_t r = static_cast<uint16_t>(sRow[x * 4 + 2] >> 4);
				const uint16_t a = static_cast<uint16_t>(sRow[x * 4 + 3] >> 4);
				*reinterpret_cast<uint16_t *>(dRow + x * 2) = static_cast<uint16_t>((a << 12) | (r << 8) | (g << 4) | b);
			}
			break;
		case D3DFMT_A1R5G5B5:
		case D3DFMT_X1R5G5B5:
			for (uint32_t x = 0; x < w; ++x) {
				const uint16_t b = static_cast<uint16_t>(sRow[x * 4 + 0] >> 3);
				const uint16_t g = static_cast<uint16_t>(sRow[x * 4 + 1] >> 3);
				const uint16_t r = static_cast<uint16_t>(sRow[x * 4 + 2] >> 3);
				const uint16_t a = (sRow[x * 4 + 3] >= 128u) ? 1u : 0u;
				*reinterpret_cast<uint16_t *>(dRow + x * 2) = static_cast<uint16_t>((a << 15) | (r << 10) | (g << 5) | b);
			}
			break;
		case D3DFMT_A8L8:
			for (uint32_t x = 0; x < w; ++x) {
				dRow[x * 2 + 0] = sRow[x * 4 + 2];
				dRow[x * 2 + 1] = sRow[x * 4 + 3];
			}
			break;
		case D3DFMT_L8:
			for (uint32_t x = 0; x < w; ++x)
				dRow[x] = sRow[x * 4 + 2];
			break;
		case D3DFMT_R8G8B8:
			for (uint32_t x = 0; x < w; ++x) {
				dRow[x * 3 + 0] = sRow[x * 4 + 0];
				dRow[x * 3 + 1] = sRow[x * 4 + 1];
				dRow[x * 3 + 2] = sRow[x * 4 + 2];
			}
			break;
		default: {
			const size_t nCopy = (dstPitch > 0) ? (std::min)(static_cast<size_t>(dstPitch), static_cast<size_t>(w) * 4u) : 0u;
			if (nCopy > 0) memcpy(dRow, sRow, nCopy);
			break;
		}
		}
	}
}

void ConvertFromBgra8(D3DFORMAT dstFmt, const uint8_t *srcBgra, int srcPitch,
                      uint8_t *dst, int dstPitch, uint32_t w, uint32_t h)
{
	if (!srcBgra || !dst || w == 0 || h == 0)
		return;
	const uint64_t pixels = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
	if (h >= 64u && pixels >= 65536ull && JobSystem::Instance().WorkerCount() > 0u) {
		struct FromCtx {
			D3DFORMAT fmt; const uint8_t *src; int srcPitch;
			uint8_t *dst; int dstPitch; uint32_t w;
		} ctx{ dstFmt, srcBgra, srcPitch, dst, dstPitch, w };
		JobSystem::Instance().ParallelFor(h, 16u, [](uint32_t b, uint32_t e, void *p) {
			const auto &c = *static_cast<const FromCtx *>(p);
			ConvertRowsFromBgra8(c.fmt, c.src, c.srcPitch, c.dst, c.dstPitch, c.w, b, e);
		}, &ctx);
		return;
	}
	ConvertRowsFromBgra8(dstFmt, srcBgra, srcPitch, dst, dstPitch, w, 0u, h);
}

HRESULT CreateHighPerfD3D11Device(IDXGIFactory1 *factory, UINT flags, ID3D11Device **outDev,
                                  ID3D11DeviceContext **outCtx, D3D_FEATURE_LEVEL *outFl)
{
	static constexpr D3D_FEATURE_LEVEL kLevels[] = { D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };
	auto tryCreateOnAdapter = [&](IDXGIAdapter1 *ad) -> HRESULT {
		HRESULT r = D3D11CreateDevice(ad, ad ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE,
		                              nullptr, flags, kLevels, 2, D3D11_SDK_VERSION, outDev, outFl, outCtx);
		if (FAILED(r)) {
			r = D3D11CreateDevice(ad, ad ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE,
			                      nullptr, flags, &kLevels[1], 1, D3D11_SDK_VERSION, outDev, outFl, outCtx);
		}
		return r;
	};

	HRESULT lastHr = E_FAIL;
	if (factory) {
		// 1) Windows 10 1803+: let DXGI 1.6 pick the discrete / high-performance GPU automatically (Optimus / AMD Switchable).
		IDXGIFactory6 *fac6 = nullptr;
		if (SUCCEEDED(factory->QueryInterface(IID_PPV_ARGS(&fac6))) && fac6) {
			for (UINT idx = 0; ; ++idx) {
				IDXGIAdapter1 *ad = nullptr;
				if (fac6->EnumAdapterByGpuPreference(idx, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad)) == DXGI_ERROR_NOT_FOUND)
					break;
				if (!ad) continue;
				DXGI_ADAPTER_DESC1 desc{};
				const bool isSw = SUCCEEDED(ad->GetDesc1(&desc)) &&
				                  ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0u || desc.VendorId == 0x1414u);
				if (!isSw) {
					lastHr = tryCreateOnAdapter(ad);
					if (SUCCEEDED(lastHr) && *outDev && *outCtx) {
						ad->Release(); fac6->Release();
						return lastHr;
					}
				}
				ad->Release();
			}
			fac6->Release();
		}

		// 2) Windows 7 / 8 / pre-1803 fallback: enumerate hardware adapters and prefer discrete GPU / largest dedicated VRAM.
		struct AdCand { IDXGIAdapter1 *ad; bool discrete; SIZE_T vram; UINT idx; };
		std::vector<AdCand> cands;
		for (UINT idx = 0; ; ++idx) {
			IDXGIAdapter1 *ad = nullptr;
			if (factory->EnumAdapters1(idx, &ad) == DXGI_ERROR_NOT_FOUND) break;
			if (!ad) continue;
			DXGI_ADAPTER_DESC1 desc{};
			const bool ok = SUCCEEDED(ad->GetDesc1(&desc));
			const bool isSw = ok && ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0u || desc.VendorId == 0x1414u);
			if (isSw) { ad->Release(); continue; }
			const bool isDisc = ok && (desc.VendorId == 0x10DEu || desc.VendorId == 0x1002u) &&
			                    desc.DedicatedVideoMemory >= (256ull * 1024ull * 1024ull);
			cands.push_back({ ad, isDisc, ok ? desc.DedicatedVideoMemory : 0u, idx });
		}
		std::sort(cands.begin(), cands.end(), [](const AdCand &a, const AdCand &b) {
			if (a.discrete != b.discrete) return a.discrete > b.discrete;
			if (a.vram     != b.vram)     return a.vram     > b.vram;
			return a.idx < b.idx;
		});
		bool created = false;
		for (const auto &c : cands) {
			if (!created) {
				lastHr = tryCreateOnAdapter(c.ad);
				if (SUCCEEDED(lastHr) && *outDev && *outCtx) created = true;
			}
			c.ad->Release();
		}
		if (created) return lastHr;
	}

	// 3) Final fallback: default adapter.
	return tryCreateOnAdapter(nullptr);
}

} // namespace mc::gfx
