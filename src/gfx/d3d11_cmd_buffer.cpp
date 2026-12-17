// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_cmd_stream.h"
#include "../core/debug_diag.h"
#include "../core/log.h"
#include <stdlib.h>
#include <string.h>

namespace mc::gfx {

namespace {

D3D11_BLEND MapBlend(DWORD b)
{
	switch (b) {
	case D3DBLEND_ZERO:           return D3D11_BLEND_ZERO;
	case D3DBLEND_ONE:            return D3D11_BLEND_ONE;
	case D3DBLEND_SRCCOLOR:       return D3D11_BLEND_SRC_COLOR;
	case D3DBLEND_INVSRCCOLOR:    return D3D11_BLEND_INV_SRC_COLOR;
	case D3DBLEND_SRCALPHA:       return D3D11_BLEND_SRC_ALPHA;
	case D3DBLEND_INVSRCALPHA:    return D3D11_BLEND_INV_SRC_ALPHA;
	case D3DBLEND_DESTALPHA:      return D3D11_BLEND_DEST_ALPHA;
	case D3DBLEND_INVDESTALPHA:   return D3D11_BLEND_INV_DEST_ALPHA;
	case D3DBLEND_DESTCOLOR:      return D3D11_BLEND_DEST_COLOR;
	case D3DBLEND_INVDESTCOLOR:   return D3D11_BLEND_INV_DEST_COLOR;
	case D3DBLEND_SRCALPHASAT:    return D3D11_BLEND_SRC_ALPHA_SAT;
	case D3DBLEND_BLENDFACTOR:    return D3D11_BLEND_BLEND_FACTOR;
	case D3DBLEND_INVBLENDFACTOR: return D3D11_BLEND_INV_BLEND_FACTOR;
	default:                      return D3D11_BLEND_ONE;
	}
}

D3D11_BLEND MapAlphaBlend(DWORD b)
{
	switch (b) {
	case D3DBLEND_ZERO:           return D3D11_BLEND_ZERO;
	case D3DBLEND_ONE:            return D3D11_BLEND_ONE;
	case D3DBLEND_SRCCOLOR:
	case D3DBLEND_SRCALPHA:       return D3D11_BLEND_SRC_ALPHA;
	case D3DBLEND_INVSRCCOLOR:
	case D3DBLEND_INVSRCALPHA:    return D3D11_BLEND_INV_SRC_ALPHA;
	case D3DBLEND_DESTCOLOR:
	case D3DBLEND_DESTALPHA:      return D3D11_BLEND_DEST_ALPHA;
	case D3DBLEND_INVDESTCOLOR:
	case D3DBLEND_INVDESTALPHA:   return D3D11_BLEND_INV_DEST_ALPHA;
	case D3DBLEND_SRCALPHASAT:    return D3D11_BLEND_SRC_ALPHA_SAT;
	case D3DBLEND_BLENDFACTOR:    return D3D11_BLEND_BLEND_FACTOR;
	case D3DBLEND_INVBLENDFACTOR: return D3D11_BLEND_INV_BLEND_FACTOR;
	default:                      return D3D11_BLEND_ONE;
	}
}

D3D11_STENCIL_OP MapStencilOp(DWORD op)
{
	switch (op) {
	case D3DSTENCILOP_ZERO:    return D3D11_STENCIL_OP_ZERO;
	case D3DSTENCILOP_REPLACE: return D3D11_STENCIL_OP_REPLACE;
	case D3DSTENCILOP_INCRSAT: return D3D11_STENCIL_OP_INCR_SAT;
	case D3DSTENCILOP_DECRSAT: return D3D11_STENCIL_OP_DECR_SAT;
	case D3DSTENCILOP_INVERT:  return D3D11_STENCIL_OP_INVERT;
	case D3DSTENCILOP_INCR:    return D3D11_STENCIL_OP_INCR;
	case D3DSTENCILOP_DECR:    return D3D11_STENCIL_OP_DECR;
	default:                   return D3D11_STENCIL_OP_KEEP;
	}
}

D3D11_BLEND_OP MapBlendOp(DWORD op)
{
	switch (op) {
	case D3DBLENDOP_SUBTRACT:    return D3D11_BLEND_OP_SUBTRACT;
	case D3DBLENDOP_REVSUBTRACT: return D3D11_BLEND_OP_REV_SUBTRACT;
	case D3DBLENDOP_MIN:         return D3D11_BLEND_OP_MIN;
	case D3DBLENDOP_MAX:         return D3D11_BLEND_OP_MAX;
	default:                     return D3D11_BLEND_OP_ADD;
	}
}

D3D11_COMPARISON_FUNC MapCmp(DWORD fn)
{
	switch (fn) {
	case D3DCMP_NEVER:        return D3D11_COMPARISON_NEVER;
	case D3DCMP_LESS:         return D3D11_COMPARISON_LESS;
	case D3DCMP_EQUAL:        return D3D11_COMPARISON_EQUAL;
	case D3DCMP_LESSEQUAL:    return D3D11_COMPARISON_LESS_EQUAL;
	case D3DCMP_GREATER:      return D3D11_COMPARISON_GREATER;
	case D3DCMP_NOTEQUAL:     return D3D11_COMPARISON_NOT_EQUAL;
	case D3DCMP_GREATEREQUAL: return D3D11_COMPARISON_GREATER_EQUAL;
	default:                  return D3D11_COMPARISON_ALWAYS;
	}
}

D3D11_TEXTURE_ADDRESS_MODE MapAddr(DWORD a)
{
	switch (a) {
	case D3DTADDRESS_MIRROR:     return D3D11_TEXTURE_ADDRESS_MIRROR;
	case D3DTADDRESS_CLAMP:      return D3D11_TEXTURE_ADDRESS_CLAMP;
	case D3DTADDRESS_BORDER:     return D3D11_TEXTURE_ADDRESS_BORDER;
	case D3DTADDRESS_MIRRORONCE: return D3D11_TEXTURE_ADDRESS_MIRROR_ONCE;
	default:                     return D3D11_TEXTURE_ADDRESS_WRAP;
	}
}

DXGI_FORMAT MapDeclType(BYTE t)
{
	switch (t) {
	case D3DDECLTYPE_FLOAT1:   return DXGI_FORMAT_R32_FLOAT;
	case D3DDECLTYPE_FLOAT2:   return DXGI_FORMAT_R32G32_FLOAT;
	case D3DDECLTYPE_FLOAT3:   return DXGI_FORMAT_R32G32B32_FLOAT;
	case D3DDECLTYPE_FLOAT4:   return DXGI_FORMAT_R32G32B32A32_FLOAT;
	case D3DDECLTYPE_D3DCOLOR: return DXGI_FORMAT_B8G8R8A8_UNORM;
	case D3DDECLTYPE_UBYTE4:   return DXGI_FORMAT_R8G8B8A8_UNORM;
	case D3DDECLTYPE_UBYTE4N:  return DXGI_FORMAT_R8G8B8A8_UNORM;
	case D3DDECLTYPE_SHORT2:   return DXGI_FORMAT_R16G16_SNORM;
	case D3DDECLTYPE_SHORT4:   return DXGI_FORMAT_R16G16B16A16_SNORM;
	case D3DDECLTYPE_SHORT2N:  return DXGI_FORMAT_R16G16_SNORM;
	case D3DDECLTYPE_SHORT4N:  return DXGI_FORMAT_R16G16B16A16_SNORM;
	case D3DDECLTYPE_USHORT2N: return DXGI_FORMAT_R16G16_UNORM;
	case D3DDECLTYPE_USHORT4N: return DXGI_FORMAT_R16G16B16A16_UNORM;
	case D3DDECLTYPE_FLOAT16_2:return DXGI_FORMAT_R16G16_FLOAT;
	case D3DDECLTYPE_FLOAT16_4:return DXGI_FORMAT_R16G16B16A16_FLOAT;
	default:                   return DXGI_FORMAT_R32G32B32A32_FLOAT;
	}
}

const char *MapDeclSemantic(BYTE usage)
{
	switch (usage) {
	case D3DDECLUSAGE_POSITION:     return "POSITION";
	case D3DDECLUSAGE_POSITIONT:    return "POSITION";
	case D3DDECLUSAGE_BLENDWEIGHT:  return "BLENDWEIGHT";
	case D3DDECLUSAGE_BLENDINDICES: return "BLENDINDICES";
	case D3DDECLUSAGE_NORMAL:       return "NORMAL";
	case D3DDECLUSAGE_PSIZE:        return "PSIZE";
	case D3DDECLUSAGE_COLOR:        return "COLOR";
	case D3DDECLUSAGE_TEXCOORD:     return "TEXCOORD";
	case D3DDECLUSAGE_TANGENT:      return "TANGENT";
	case D3DDECLUSAGE_BINORMAL:     return "BINORMAL";
	case D3DDECLUSAGE_TESSFACTOR:   return "TESSFACTOR";
	case D3DDECLUSAGE_FOG:          return "FOG";
	default:                        return "TEXCOORD";
	}
}

uint32_t FloatBitsExec(float f)
{
	uint32_t u = 0;
	memcpy(&u, &f, 4);
	return u;
}

} // namespace

FrameCmdBuffer::FrameCmdBuffer()
{
	m_cmdCap   = 512u * 1024u;
	m_cmdData  = static_cast<uint8_t *>(malloc(m_cmdCap));
	m_arenaCap = 4u * 1024u * 1024u;
	m_arena    = static_cast<uint8_t *>(malloc(m_arenaCap));
	m_retained.reserve(1024);
}

FrameCmdBuffer::~FrameCmdBuffer()
{
	ReleaseRetained();
	free(m_cmdData);
	free(m_arena);
}

void FrameCmdBuffer::Reset(uint32_t newSeq)
{
	ReleaseRetained();
	const size_t prevArena = m_arenaBytes;
	m_cmdBytes = 0; m_arenaBytes = 0; m_frameSeq = newSeq; m_motionDeltas.clear(); m_retainedDraws.clear();
	// Shrink transient spikes > 16 MB back to 4 MB only after 120 small frames (avoids CEF realloc thrash).
	if (m_arenaCap > 16u * 1024u * 1024u && prevArena <= 8u * 1024u * 1024u) {
		if (++m_arenaSmallStreak >= 120u) {
			m_arenaSmallStreak = 0;
			if (auto *p = static_cast<uint8_t *>(realloc(m_arena, 4u * 1024u * 1024u))) { m_arena = p; m_arenaCap = 4u * 1024u * 1024u; }
		}
	} else { m_arenaSmallStreak = 0; }
}

void FrameCmdBuffer::ReleaseRetained()
{
	for (auto &r : m_retained) if (void *p = InterlockedExchangePointer(&r.ptr, nullptr); p && r.releaseFn) r.releaseFn(p);
	m_retained.clear();
}

void FrameCmdBuffer::GrowCmd(size_t need)
{
	size_t cap = m_cmdCap ? m_cmdCap : (512u * 1024u);
	while (cap < need) cap *= 2u;
	auto *p = static_cast<uint8_t *>(realloc(m_cmdData, cap));
	if (p) { m_cmdData = p; m_cmdCap = cap; }
}

void FrameCmdBuffer::GrowArena(size_t need)
{
	// Hard ceiling 128 MB in 32-bit address space so a rogue spike can never exhaust process VA.
	constexpr size_t kMaxArenaCap = 128u * 1024u * 1024u;
	if (need > kMaxArenaCap) return;
	size_t cap = m_arenaCap ? m_arenaCap : (4u * 1024u * 1024u);
	while (cap < need && cap < kMaxArenaCap) cap *= 2u;
	if (cap > kMaxArenaCap) cap = kMaxArenaCap;
	auto *p = static_cast<uint8_t *>(realloc(m_arena, cap));
	if (!p && cap > need) {
		const size_t tight = (need + 0xFFFFFu) & ~static_cast<size_t>(0xFFFFFu);
		cap = (tight <= kMaxArenaCap && tight >= need) ? tight : need;
		if (!(p = static_cast<uint8_t *>(realloc(m_arena, cap))) && cap > need) { cap = need; p = static_cast<uint8_t *>(realloc(m_arena, cap)); }
	}
	if (p) { m_arena = p; m_arenaCap = cap; }
}

uint32_t FrameCmdBuffer::AllocArena(const void *src, uint32_t bytes)
{
	const size_t aligned = (m_arenaBytes + 15u) & ~static_cast<size_t>(15u);
	const size_t end     = aligned + bytes;
	if (end < aligned) {
		if (ShouldLogAnomaly(Diag().arenaFail, 8u))
			LogWarn("FrameCmdBuffer::AllocArena overflow (bytes=%u, used=%zu)", bytes, m_arenaBytes);
		return kInvalidArenaOff;
	}
	if (end > m_arenaCap) GrowArena(end);
	if (end > m_arenaCap || !m_arena) {
		if (ShouldLogAnomaly(Diag().arenaFail, 8u))
			LogWarn("FrameCmdBuffer::AllocArena OOM (bytes=%u, need=%zu, cap=%zu)", bytes, end, m_arenaCap);
		return kInvalidArenaOff;
	}
	if (src && bytes) memcpy(m_arena + aligned, src, bytes);
	m_arenaBytes = end;
	return static_cast<uint32_t>(aligned);
}

ID3D11BlendState *D3D11Executor::GetBlendState()
{
	const uint64_t key =
		(static_cast<uint64_t>(m_rs[D3DRS_ALPHABLENDENABLE] != 0) << 0) |
		(static_cast<uint64_t>(m_rs[D3DRS_SRCBLEND]  & 0x1Fu) << 1) |
		(static_cast<uint64_t>(m_rs[D3DRS_DESTBLEND] & 0x1Fu) << 6) |
		(static_cast<uint64_t>(m_rs[D3DRS_BLENDOP]   & 0x7u)  << 11) |
		(static_cast<uint64_t>(m_rs[D3DRS_SEPARATEALPHABLENDENABLE] != 0) << 14) |
		(static_cast<uint64_t>(m_rs[D3DRS_SRCBLENDALPHA]  & 0x1Fu) << 15) |
		(static_cast<uint64_t>(m_rs[D3DRS_DESTBLENDALPHA] & 0x1Fu) << 20) |
		(static_cast<uint64_t>(m_rs[D3DRS_BLENDOPALPHA]   & 0x7u)  << 25) |
		(static_cast<uint64_t>(m_rs[D3DRS_COLORWRITEENABLE] & 0xFu) << 28) |
		(static_cast<uint64_t>(m_hudCapturing ? 1u : 0u) << 32);

	if (key == m_lastBsKey && m_lastBsObj) return m_lastBsObj;
	auto it = m_blendCache.find(key);
	if (it != m_blendCache.end()) { m_lastBsKey = key; m_lastBsObj = it->second; return it->second; }

	D3D11_BLEND_DESC d{};
	auto &rt = d.RenderTarget[0];
	const bool sepAlpha = (m_rs[D3DRS_SEPARATEALPHABLENDENABLE] != 0);
	rt.BlendEnable      = (m_rs[D3DRS_ALPHABLENDENABLE] != 0);
	DWORD srcB = m_rs[D3DRS_SRCBLEND];
	DWORD dstB = m_rs[D3DRS_DESTBLEND];
	if (srcB == D3DBLEND_BOTHSRCALPHA) {
		srcB = D3DBLEND_SRCALPHA;
		dstB = D3DBLEND_INVSRCALPHA;
	} else if (srcB == D3DBLEND_BOTHINVSRCALPHA) {
		srcB = D3DBLEND_INVSRCALPHA;
		dstB = D3DBLEND_SRCALPHA;
	}
	rt.SrcBlend  = MapBlend(srcB);
	rt.DestBlend = MapBlend(dstB);
	rt.BlendOp   = MapBlendOp(m_rs[D3DRS_BLENDOP]);
	if (sepAlpha) {
		DWORD srcBA = m_rs[D3DRS_SRCBLENDALPHA];
		DWORD dstBA = m_rs[D3DRS_DESTBLENDALPHA];
		if (srcBA == D3DBLEND_BOTHSRCALPHA)         { srcBA = D3DBLEND_SRCALPHA;    dstBA = D3DBLEND_INVSRCALPHA; }
		else if (srcBA == D3DBLEND_BOTHINVSRCALPHA) { srcBA = D3DBLEND_INVSRCALPHA; dstBA = D3DBLEND_SRCALPHA; }
		rt.SrcBlendAlpha  = MapAlphaBlend(srcBA);
		rt.DestBlendAlpha = MapAlphaBlend(dstBA);
		rt.BlendOpAlpha   = MapBlendOp(m_rs[D3DRS_BLENDOPALPHA]);
	} else {
		rt.SrcBlendAlpha  = MapAlphaBlend(srcB);
		rt.DestBlendAlpha = MapAlphaBlend(dstB);
		rt.BlendOpAlpha   = rt.BlendOp;
	}
	rt.RenderTargetWriteMask = static_cast<UINT8>(m_rs[D3DRS_COLORWRITEENABLE] & 0xFu);
	if (!m_hudCapturing && rt.BlendEnable &&
	    rt.SrcBlend == D3D11_BLEND_ZERO && rt.DestBlend == D3D11_BLEND_ONE && rt.BlendOp == D3D11_BLEND_OP_ADD &&
	    rt.SrcBlendAlpha == D3D11_BLEND_ZERO && rt.DestBlendAlpha == D3D11_BLEND_ONE && rt.BlendOpAlpha == D3D11_BLEND_OP_ADD) {
		rt.BlendEnable           = FALSE;
		rt.RenderTargetWriteMask = 0;
	}
	if (m_hudCapturing) {
		if (rt.BlendEnable) {
			if (dstB == D3DBLEND_ONE && rt.BlendOp == D3D11_BLEND_OP_ADD) {
				rt.SrcBlendAlpha  = D3D11_BLEND_ZERO;
				rt.DestBlendAlpha = D3D11_BLEND_ONE;
				rt.BlendOpAlpha   = D3D11_BLEND_OP_ADD;
			} else {
				rt.SrcBlendAlpha  = D3D11_BLEND_ONE;
				rt.DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
				rt.BlendOpAlpha   = D3D11_BLEND_OP_ADD;
			}
		}
		rt.RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
	}

	ID3D11BlendState *bs = nullptr;
	m_dev->CreateBlendState(&d, &bs);
	m_blendCache[key] = bs;
	m_lastBsKey = key;
	m_lastBsObj = bs;
	return bs;
}

ID3D11DepthStencilState *D3D11Executor::GetDepthStencilState()
{
	const bool stEn = !m_isVirtualGpu && (m_rs[D3DRS_STENCILENABLE] != 0);
	const bool twoSided = stEn && (m_rs[D3DRS_TWOSIDEDSTENCILMODE] != 0);
	uint64_t key =
		(static_cast<uint64_t>(m_rs[D3DRS_ZENABLE] != 0)      << 0) |
		(static_cast<uint64_t>(m_rs[D3DRS_ZWRITEENABLE] != 0) << 1) |
		(static_cast<uint64_t>(m_rs[D3DRS_ZFUNC] & 0xFu)      << 2) |
		(static_cast<uint64_t>(stEn ? 1u : 0u)                << 6) |
		(static_cast<uint64_t>(twoSided ? 1u : 0u)            << 7);
	if (stEn) {
		key |= (static_cast<uint64_t>(m_rs[D3DRS_STENCILFUNC] & 0xFu)       << 8) |
		       (static_cast<uint64_t>(m_rs[D3DRS_STENCILFAIL] & 0xFu)       << 12) |
		       (static_cast<uint64_t>(m_rs[D3DRS_STENCILZFAIL] & 0xFu)      << 16) |
		       (static_cast<uint64_t>(m_rs[D3DRS_STENCILPASS] & 0xFu)       << 20) |
		       (static_cast<uint64_t>(m_rs[D3DRS_STENCILMASK] & 0xFFu)      << 24) |
		       (static_cast<uint64_t>(m_rs[D3DRS_STENCILWRITEMASK] & 0xFFu) << 32);
		if (twoSided) {
			key |= (static_cast<uint64_t>(m_rs[D3DRS_CCW_STENCILFUNC] & 0xFu)  << 40) |
			       (static_cast<uint64_t>(m_rs[D3DRS_CCW_STENCILFAIL] & 0xFu)  << 44) |
			       (static_cast<uint64_t>(m_rs[D3DRS_CCW_STENCILZFAIL] & 0xFu) << 48) |
			       (static_cast<uint64_t>(m_rs[D3DRS_CCW_STENCILPASS] & 0xFu)  << 52);
		}
	}

	if (key == m_lastDsKey && m_lastDsObj) return m_lastDsObj;
	auto it = m_dsCache.find(key);
	if (it != m_dsCache.end()) { m_lastDsKey = key; m_lastDsObj = it->second; return it->second; }

	D3D11_DEPTH_STENCIL_DESC d{};
	d.DepthEnable    = (m_rs[D3DRS_ZENABLE] != 0);
	d.DepthWriteMask = m_rs[D3DRS_ZWRITEENABLE] ? D3D11_DEPTH_WRITE_MASK_ALL : D3D11_DEPTH_WRITE_MASK_ZERO;
	// Reversed-Z depth comparison (D32_FLOAT_S8X24_UINT: near=1.0, far=0.0 -> 10000x map depth precision).
	auto mapRevDepthCmp = [](DWORD f) -> D3D11_COMPARISON_FUNC {
		switch (f) {
		case D3DCMP_LESS:         return D3D11_COMPARISON_GREATER;
		case D3DCMP_LESSEQUAL:    return D3D11_COMPARISON_GREATER_EQUAL;
		case D3DCMP_GREATER:      return D3D11_COMPARISON_LESS;
		case D3DCMP_GREATEREQUAL: return D3D11_COMPARISON_LESS_EQUAL;
		default:                  return MapCmp(f);
		}
	};
	d.DepthFunc      = mapRevDepthCmp(m_rs[D3DRS_ZFUNC]);
	if (stEn) {
		d.StencilEnable    = TRUE;
		d.StencilReadMask  = static_cast<UINT8>(m_rs[D3DRS_STENCILMASK] & 0xFFu);
		d.StencilWriteMask = static_cast<UINT8>(m_rs[D3DRS_STENCILWRITEMASK] & 0xFFu);
		d.FrontFace.StencilFunc        = MapCmp(m_rs[D3DRS_STENCILFUNC]);
		d.FrontFace.StencilFailOp      = MapStencilOp(m_rs[D3DRS_STENCILFAIL]);
		d.FrontFace.StencilDepthFailOp = MapStencilOp(m_rs[D3DRS_STENCILZFAIL]);
		d.FrontFace.StencilPassOp      = MapStencilOp(m_rs[D3DRS_STENCILPASS]);
		if (twoSided) {
			d.BackFace.StencilFunc        = MapCmp(m_rs[D3DRS_CCW_STENCILFUNC]);
			d.BackFace.StencilFailOp      = MapStencilOp(m_rs[D3DRS_CCW_STENCILFAIL]);
			d.BackFace.StencilDepthFailOp = MapStencilOp(m_rs[D3DRS_CCW_STENCILZFAIL]);
			d.BackFace.StencilPassOp      = MapStencilOp(m_rs[D3DRS_CCW_STENCILPASS]);
		} else {
			d.BackFace = d.FrontFace;
		}
	}

	ID3D11DepthStencilState *ds = nullptr;
	m_dev->CreateDepthStencilState(&d, &ds);
	m_dsCache[key] = ds;
	m_lastDsKey = key;
	m_lastDsObj = ds;
	return ds;
}

ID3D11RasterizerState *D3D11Executor::GetRasterizerState()
{
	float depthBiasF = 0.0f, slopeBiasF = 0.0f;
	memcpy(&depthBiasF, &m_rs[D3DRS_DEPTHBIAS], 4);
	memcpy(&slopeBiasF, &m_rs[D3DRS_SLOPESCALEDEPTHBIAS], 4);
	// D32_FLOAT RevZ DepthBias is in float32 ULPs (not 1/2^24); scale explicit D3D9 bias and nudge coplanar
	// non-zwrite LESSEQUAL overlays (+64 ULPs ~ 0.07mm@10m) so FFP/Retained vs custom-VS road passes never Z-fight.
	const bool coplanarOv = (!m_vs && depthBiasF == 0.0f && m_rs[D3DRS_ZENABLE] != 0u && m_rs[D3DRS_ZWRITEENABLE] == 0u && m_rs[D3DRS_ZFUNC] == D3DCMP_LESSEQUAL);
	const int32_t qDepthBias = (depthBiasF != 0.0f)
		? (std::max)(-16384, (std::min)(16384, static_cast<int32_t>(depthBiasF * 268435456.0f))) : (coplanarOv ? -64 : 0);
	const int32_t qSlopeBias = (slopeBiasF != 0.0f)
		? (std::max)(-64, (std::min)(64, static_cast<int32_t>(slopeBiasF * 4.0f))) : (coplanarOv ? -1 : 0);

	const bool scissorEn = (m_rs[D3DRS_SCISSORTESTENABLE] != 0) || m_radarScissorActive;
	const bool msaaEn    = (m_rs[D3DRS_MULTISAMPLEANTIALIAS] != 0);
	const uint32_t effCull = (m_rs[D3DRS_CULLMODE] <= D3DCULL_NONE) ? D3DCULL_NONE : ((m_rs[D3DRS_CULLMODE] == D3DCULL_CW) ? D3DCULL_CW : D3DCULL_CCW);
	const uint64_t key = (static_cast<uint64_t>(effCull) << 0) |
		(static_cast<uint64_t>(m_rs[D3DRS_FILLMODE] == D3DFILL_WIREFRAME) << 2) |
		(static_cast<uint64_t>(scissorEn ? 1u : 0u) << 3) | (static_cast<uint64_t>(m_rs[D3DRS_CLIPPING] != 0) << 4) |
		(static_cast<uint64_t>(msaaEn ? 1u : 0u) << 5) |
		(static_cast<uint64_t>(static_cast<uint32_t>(qDepthBias + 16384) & 0xFFFFu) << 8) |
		(static_cast<uint64_t>(static_cast<uint32_t>(qSlopeBias + 64) & 0xFFu) << 24);
	if (key == m_lastRsKey && m_lastRsObj) return m_lastRsObj;
	auto it = m_rastCache.find(key);
	if (it != m_rastCache.end()) { m_lastRsKey = key; m_lastRsObj = it->second; return it->second; }
	D3D11_RASTERIZER_DESC d{};
	d.FillMode              = (m_rs[D3DRS_FILLMODE] == D3DFILL_WIREFRAME) ? D3D11_FILL_WIREFRAME : D3D11_FILL_SOLID;
	d.CullMode              = (effCull == D3DCULL_NONE) ? D3D11_CULL_NONE : D3D11_CULL_BACK;
	d.FrontCounterClockwise = (effCull == D3DCULL_CW);
	// Reversed-Z: invert depth bias sign so negative D3D9 bias pushes toward near=1.0.
	d.DepthBias             = -qDepthBias;
	d.SlopeScaledDepthBias  = -static_cast<float>(qSlopeBias) * 0.25f;
	d.DepthClipEnable       = (m_rs[D3DRS_CLIPPING] != 0);
	d.ScissorEnable         = scissorEn;
	d.MultisampleEnable     = msaaEn ? TRUE : FALSE;
	ID3D11RasterizerState *rs = nullptr;
	m_dev->CreateRasterizerState(&d, &rs);
	m_rastCache[key] = rs; m_lastRsKey = key; m_lastRsObj = rs;
	return rs;
}

ID3D11SamplerState *D3D11Executor::GetSamplerState(uint32_t s)
{
	const uint32_t anisoCap = m_isVirtualGpu ? 2u : ((m_anisoTier >= 2u) ? 16u : ((m_anisoTier == 1u) ? 4u : 1u));
	const uint32_t maxAniso = (std::min)(anisoCap, (std::max)(1u, static_cast<uint32_t>(m_smp[s][D3DSAMP_MAXANISOTROPY])));
	float biasF = 0.0f;
	memcpy(&biasF, &m_smp[s][D3DSAMP_MIPMAPLODBIAS], 4);
	if (biasF < -8.0f) biasF = -8.0f;
	if (biasF >  8.0f) biasF =  8.0f;
	const int32_t qBias = static_cast<int32_t>(biasF * 4.0f + (biasF >= 0.0f ? 0.5f : -0.5f));
	const uint32_t maxMip = (std::min)(15u, static_cast<uint32_t>(m_smp[s][D3DSAMP_MAXMIPLEVEL]));
	const uint32_t addrU  = m_smp[s][D3DSAMP_ADDRESSU] & 7u;
	const uint32_t addrV  = m_smp[s][D3DSAMP_ADDRESSV] & 7u;
	const uint32_t addrW  = m_smp[s][D3DSAMP_ADDRESSW] & 7u;
	const bool usesBorder = (addrU == D3DTADDRESS_BORDER || addrV == D3DTADDRESS_BORDER || addrW == D3DTADDRESS_BORDER);
	const uint32_t bCol   = usesBorder ? m_smp[s][D3DSAMP_BORDERCOLOR] : 0u;
	const uint32_t bHash  = usesBorder ? (((bCol >> 28) & 0xFu) | (((bCol >> 20) & 0xFu) << 4) |
	                                      (((bCol >> 12) & 0xFu) << 8) | (((bCol >> 4) & 0xFu) << 12)) : 0u;

	const uint64_t key =
		(static_cast<uint64_t>(addrU) << 0) |
		(static_cast<uint64_t>(addrV) << 3) |
		(static_cast<uint64_t>(addrW) << 6) |
		(static_cast<uint64_t>(m_smp[s][D3DSAMP_MAGFILTER] & 7u) << 9) |
		(static_cast<uint64_t>(m_smp[s][D3DSAMP_MINFILTER] & 7u) << 12) |
		(static_cast<uint64_t>(m_smp[s][D3DSAMP_MIPFILTER] & 7u) << 15) |
		(static_cast<uint64_t>(maxAniso & 0x1Fu) << 18) |
		(static_cast<uint64_t>(maxMip & 0xFu) << 23) |
		(static_cast<uint64_t>(static_cast<uint32_t>(qBias + 32) & 0x7Fu) << 27) |
		(static_cast<uint64_t>(bHash) << 34);

	if (key == m_lastSmpKey[s] && m_lastSmpObj[s]) return m_lastSmpObj[s];
	auto it = m_smpCache.find(key);
	if (it != m_smpCache.end()) { m_lastSmpKey[s] = key; m_lastSmpObj[s] = it->second; return it->second; }
	if (m_smpCache.size() >= 2048u) return m_blitSmp;

	D3D11_SAMPLER_DESC d{};
	const uint32_t magF = m_smp[s][D3DSAMP_MAGFILTER];
	const uint32_t minF = m_smp[s][D3DSAMP_MINFILTER];
	const uint32_t mipF = m_smp[s][D3DSAMP_MIPFILTER];
	if ((minF == D3DTEXF_ANISOTROPIC || magF == D3DTEXF_ANISOTROPIC) && maxAniso > 1u) {
		d.Filter        = D3D11_FILTER_ANISOTROPIC;
		d.MaxAnisotropy = maxAniso;
	} else {
		const bool lMin = (minF >= D3DTEXF_LINEAR);
		const bool lMag = (magF >= D3DTEXF_LINEAR);
		const bool lMip = (mipF >= D3DTEXF_LINEAR);
		if (!lMin && !lMag && !lMip)      d.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
		else if (!lMin && !lMag &&  lMip) d.Filter = D3D11_FILTER_MIN_MAG_POINT_MIP_LINEAR;
		else if (!lMin &&  lMag && !lMip) d.Filter = D3D11_FILTER_MIN_POINT_MAG_LINEAR_MIP_POINT;
		else if (!lMin &&  lMag &&  lMip) d.Filter = D3D11_FILTER_MIN_POINT_MAG_MIP_LINEAR;
		else if ( lMin && !lMag && !lMip) d.Filter = D3D11_FILTER_MIN_LINEAR_MAG_MIP_POINT;
		else if ( lMin && !lMag &&  lMip) d.Filter = D3D11_FILTER_MIN_LINEAR_MAG_POINT_MIP_LINEAR;
		else if ( lMin &&  lMag && !lMip) d.Filter = D3D11_FILTER_MIN_MAG_LINEAR_MIP_POINT;
		else                              d.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
		d.MaxAnisotropy = 1;
	}
	d.AddressU       = MapAddr(addrU);
	d.AddressV       = MapAddr(addrV);
	d.AddressW       = MapAddr(addrW);
	d.MipLODBias     = static_cast<float>(qBias) * 0.25f;
	d.MinLOD         = static_cast<float>(maxMip);
	d.MaxLOD         = (mipF == D3DTEXF_NONE) ? 0.0f : D3D11_FLOAT32_MAX;
	d.BorderColor[0] = ((bCol >> 16) & 0xFFu) / 255.0f;
	d.BorderColor[1] = ((bCol >>  8) & 0xFFu) / 255.0f;
	d.BorderColor[2] = ((bCol >>  0) & 0xFFu) / 255.0f;
	d.BorderColor[3] = ((bCol >> 24) & 0xFFu) / 255.0f;

	ID3D11SamplerState *smp = nullptr;
	m_dev->CreateSamplerState(&d, &smp);
	m_smpCache[key] = smp;
	m_lastSmpKey[s] = key;
	m_lastSmpObj[s] = smp;
	return smp;
}

ID3D11InputLayout *D3D11Executor::GetInputLayout(const D3DVERTEXELEMENT9 *elems, uint64_t hash,
                                                 const std::vector<uint8_t> &dxbc, uint64_t vsHash,
                                                 const std::vector<D3D9VsInputDecl> *customInputs)
{
	const uint64_t key = hash ^ (vsHash * 0x9E3779B97F4A7C15ull);
	auto it = m_ilCache.find(key);
	if (it != m_ilCache.end()) return it->second;

	D3D11_INPUT_ELEMENT_DESC descs[32]{};
	UINT count = 0;
	for (int i = 0; i < 24 && elems[i].Stream != 0xFF; ++i) {
		auto &de = descs[count++];
		de.SemanticName         = MapDeclSemantic(elems[i].Usage);
		de.SemanticIndex        = elems[i].UsageIndex;
		de.Format               = MapDeclType(elems[i].Type);
		de.InputSlot            = elems[i].Stream;
		de.AlignedByteOffset    = elems[i].Offset;
		de.InputSlotClass       = D3D11_INPUT_PER_VERTEX_DATA;
		de.InstanceDataStepRate = 0;
	}

	auto ensureSemantic = [&](const char *sem, UINT idx, DXGI_FORMAT fmt) {
		for (UINT k = 0; k < count; ++k) {
			if (descs[k].SemanticIndex == idx && strcmp(descs[k].SemanticName, sem) == 0)
				return;
		}
		if (count < 32u) {
			auto &de = descs[count++];
			de.SemanticName         = sem;
			de.SemanticIndex        = idx;
			de.Format               = fmt;
			de.InputSlot            = 4u; // bound to immutable 16-byte zero VB
			de.AlignedByteOffset    = 0u;
			de.InputSlotClass       = D3D11_INPUT_PER_INSTANCE_DATA;
			de.InstanceDataStepRate = 0u;
		}
	};

	if (customInputs) {
		for (const auto &vi : *customInputs)
			ensureSemantic(MapDeclSemantic(vi.usage), vi.usageIndex, DXGI_FORMAT_R32G32B32A32_FLOAT);
	} else {
		// FfpVsIn signature: POSITION0, NORMAL0, COLOR0, COLOR1, TEXCOORD0..3
		ensureSemantic("POSITION", 0u, DXGI_FORMAT_R32G32B32A32_FLOAT);
		ensureSemantic("NORMAL",   0u, DXGI_FORMAT_R32G32B32_FLOAT);
		ensureSemantic("COLOR",    0u, DXGI_FORMAT_R32G32B32A32_FLOAT);
		ensureSemantic("COLOR",    1u, DXGI_FORMAT_R32G32B32A32_FLOAT);
		ensureSemantic("TEXCOORD", 0u, DXGI_FORMAT_R32G32B32A32_FLOAT);
		ensureSemantic("TEXCOORD", 1u, DXGI_FORMAT_R32G32B32A32_FLOAT);
		ensureSemantic("TEXCOORD", 2u, DXGI_FORMAT_R32G32B32A32_FLOAT);
		ensureSemantic("TEXCOORD", 3u, DXGI_FORMAT_R32G32B32A32_FLOAT);
		if (count < 32u)
			descs[count++] = { "TEXCOORD", 7u, DXGI_FORMAT_R16_UINT, 5u, 0u, D3D11_INPUT_PER_VERTEX_DATA, 0u };
	}

	ID3D11InputLayout *il = nullptr;
	const HRESULT hr = m_dev->CreateInputLayout(descs, count, dxbc.data(), dxbc.size(), &il);
	if (FAILED(hr) || !il) {
		if (ShouldLogAnomaly(Diag().ilFail, 16u)) {
			LogError("CreateInputLayout failed (hr=0x%08X, count=%u, hash=0x%llX, vsHash=0x%llX)",
			         static_cast<unsigned>(hr), count, static_cast<unsigned long long>(hash),
			         static_cast<unsigned long long>(vsHash));
		}
	}
	m_ilCache[key] = il;
	return il;
}

void D3D11Executor::BuildFvfElements(DWORD fvf, D3DVERTEXELEMENT9 out[16], uint32_t &outAttrMask, bool &outRhw)
{
	int n = 0;
	WORD off = 0;
	outAttrMask = 0;
	outRhw = false;

	const DWORD pos = fvf & D3DFVF_POSITION_MASK;
	if (pos == D3DFVF_XYZRHW) {
		out[n++] = { 0, off, D3DDECLTYPE_FLOAT4, 0, D3DDECLUSAGE_POSITIONT, 0 };
		off += 16;
		outRhw = true;
	} else if (pos == D3DFVF_XYZW) {
		out[n++] = { 0, off, D3DDECLTYPE_FLOAT4, 0, D3DDECLUSAGE_POSITION, 0 };
		off += 16;
	} else {
		out[n++] = { 0, off, D3DDECLTYPE_FLOAT3, 0, D3DDECLUSAGE_POSITION, 0 };
		off += 12;
		if (pos == D3DFVF_XYZB1)      off += 4;
		else if (pos == D3DFVF_XYZB2) off += 8;
		else if (pos == D3DFVF_XYZB3) off += 12;
		else if (pos == D3DFVF_XYZB4) off += 16;
		else if (pos == D3DFVF_XYZB5) off += 20;
	}
	if (fvf & D3DFVF_NORMAL) {
		out[n++] = { 0, off, D3DDECLTYPE_FLOAT3, 0, D3DDECLUSAGE_NORMAL, 0 };
		off += 12;
		outAttrMask |= (1u << 0);
	}
	if (fvf & D3DFVF_PSIZE) off += 4;
	if (fvf & D3DFVF_DIFFUSE) {
		out[n++] = { 0, off, D3DDECLTYPE_D3DCOLOR, 0, D3DDECLUSAGE_COLOR, 0 };
		off += 4;
		outAttrMask |= (1u << 1);
	}
	if (fvf & D3DFVF_SPECULAR) {
		out[n++] = { 0, off, D3DDECLTYPE_D3DCOLOR, 0, D3DDECLUSAGE_COLOR, 1 };
		off += 4;
		outAttrMask |= (1u << 2);
	}
	const DWORD texCnt = (fvf & D3DFVF_TEXCOUNT_MASK) >> D3DFVF_TEXCOUNT_SHIFT;
	for (DWORD t = 0; t < texCnt && t < 4u; ++t) {
		const DWORD szCode = (fvf >> (16u + t * 2u)) & 3u;
		BYTE declT = D3DDECLTYPE_FLOAT2;
		WORD bytes = 8;
		if (szCode == 3u)      { declT = D3DDECLTYPE_FLOAT1; bytes = 4; }
		else if (szCode == 1u) { declT = D3DDECLTYPE_FLOAT3; bytes = 12; }
		else if (szCode == 2u) { declT = D3DDECLTYPE_FLOAT4; bytes = 16; }
		out[n++] = { 0, off, declT, 0, D3DDECLUSAGE_TEXCOORD, static_cast<BYTE>(t) };
		off += bytes;
		outAttrMask |= (1u << (3u + t));
	}
	out[n] = D3DDECL_END();
}

void D3D11Executor::InvalidateBindCache()
{
	m_dirtyFlags      = 0xFFFFFFFFu;
	m_dirtySmpMask    = 0xFFu;
	m_boundFfpVsCbs   = false;
	m_boundFfpPsCb    = false;
	m_boundPsIsFfp    = false;
	m_boundFfpUsedLiveView  = false;
	m_boundPsHudForceOpaque = false;
	m_boundIl         = nullptr;
	m_cachedIlDecl    = nullptr;
	m_cachedIlFvf     = 0;
	m_cachedIlVs      = nullptr;
	m_cachedIl        = nullptr;
	m_boundVs         = nullptr;
	m_boundPs         = reinterpret_cast<ID3D11PixelShader *>(static_cast<uintptr_t>(1));
	m_boundCustomPsObj = nullptr;
	m_boundBs         = nullptr;
	m_boundBlendFac   = 0xFFFFFFFFu;
	m_boundDs         = nullptr;
	m_boundStencilRef = 0xFFFFFFFFu;
	m_boundRs         = nullptr;
	memset(m_boundSmp, 0, sizeof(m_boundSmp));
	memset(m_boundTex, 0, sizeof(m_boundTex));
	memset(m_boundVbs, 0, sizeof(m_boundVbs));
	memset(m_boundVbStr, 0, sizeof(m_boundVbStr));
	memset(m_boundVbOff, 0, sizeof(m_boundVbOff));
	m_boundIb         = nullptr;
	m_boundIbFmt      = DXGI_FORMAT_UNKNOWN;
	m_boundTopo       = D3D11_PRIMITIVE_TOPOLOGY_UNDEFINED;
	m_boundUb4Mask     = 0xFFFFFFFFu;
	m_boundVsBool      = 0xFFFFFFFFu;
	m_boundPsBool      = 0xFFFFFFFFu;
	m_boundPsAtState   = 0xFFFFFFFFu; m_boundPsDepthMask = 0xFFFFFFFFu; m_dsvBoundRo = false;
	m_boundVsMetaCb    = false; m_lastRepVsFrameValid = false; m_lastRepVsFrameCb = nullptr;
	m_boundPsMetaCb    = false;
	m_boundVsMetaObj   = nullptr;
	m_boundVsReprojCb  = nullptr;
	m_boundW2dCb       = nullptr;
	m_boundPsMetaObj = nullptr; m_boundPsFogObj = nullptr; m_boundPsFogRingFirst = 0xFFFFFFFFu;
	m_boundVpValid     = false;
	m_boundScissorValid = false;
	m_boundDummyVb        = false;
	m_boundVsFrameCb      = nullptr;
	m_boundVsDrawCb       = nullptr;
	m_boundVsTexCb        = nullptr; m_boundVsTexRingFirst = 0xFFFFFFFFu; m_boundVsMotionSrv = nullptr;
	m_boundVsRingFirst    = 0xFFFFFFFFu;
	m_boundVsRingCount    = 0u;
	m_boundFfpVsRingFirst = 0xFFFFFFFFu;
	m_boundFfpVsRingCount = 0u;
	m_boundPsRingFirst    = 0xFFFFFFFFu;
	m_boundPsRingCount    = 0u;
	if (m_ctx) {
		ID3D11ShaderResourceView *nullSrvs[8] = {};
		m_ctx->PSSetShaderResources(0, 8, nullSrvs);
		m_ctx->VSSetShaderResources(7, 1, nullSrvs);
	}
}

void D3D11Executor::InvalidateAfterRetained()
{
	// RetainedGpuRenderer only touches IA slots 0..1, IB, Topo, VS, VS CB0, PS, PS CB0,
	// PS SRVs 0..5 (including car envmap on t5), PS Sampler 0, BS, DS, RS.
	// Preserving t6..t7, s1..s7, m_cbVsMeta (VS b1), m_cbPsMeta (PS b1), m_dummyVb (IA 4), and VB 2..3
	// eliminates 16x/frame redundant SRV(0..7)/Sampler(1..7)/CB1 re-binds on Arizona snow shaders!
	m_dirtyFlags      = 0xFFFFFFFFu;
	m_dirtySmpMask   |= 0x01u;
	m_boundFfpVsCbs   = false;
	m_boundFfpPsCb    = false;
	m_boundPsIsFfp    = false;
	m_boundFfpUsedLiveView  = false;
	m_boundPsHudForceOpaque = false;
	m_boundIl         = nullptr;
	m_boundVs         = nullptr;
	m_boundPs         = reinterpret_cast<ID3D11PixelShader *>(static_cast<uintptr_t>(1));
	m_boundCustomPsObj = nullptr;
	m_boundBs         = nullptr;
	m_boundBlendFac   = 0xFFFFFFFFu;
	m_boundDs         = nullptr;
	m_boundStencilRef = 0xFFFFFFFFu;
	m_boundRs         = nullptr;
	m_boundSmp[0]     = nullptr;
	for (int s = 0; s < 6; ++s) m_boundTex[s] = nullptr;
	if (m_ctx) {
		ID3D11ShaderResourceView *nullSrvs[4] = {};
		m_ctx->PSSetShaderResources(2, 4, nullSrvs); // Clear Texture2DArray on t2 before PsFfp (Texture2D g_tex2)!
		m_ctx->VSSetShaderResources(0, 2, nullSrvs); // Clear dynamic draw/bone SRVs before next Map(NO_OVERWRITE).
		m_ctx->VSSetShaderResources(7, 1, nullSrvs);
	}
	for (int v = 0; v < 2; ++v) {
		m_boundVbs[v]   = nullptr;
		m_boundVbStr[v] = 0;
		m_boundVbOff[v] = 0;
	}
	m_boundIb             = nullptr;
	m_boundIbFmt          = DXGI_FORMAT_UNKNOWN;
	m_boundTopo           = D3D11_PRIMITIVE_TOPOLOGY_UNDEFINED;
	m_boundVsFrameCb      = nullptr;
	m_boundVsDrawCb       = nullptr;
	m_boundVsTexCb        = nullptr; m_boundVsTexRingFirst = 0xFFFFFFFFu; m_boundVsMotionSrv = nullptr;
	m_boundVsRingFirst    = 0xFFFFFFFFu;
	m_boundVsRingCount    = 0u;
	m_boundFfpVsRingFirst = 0xFFFFFFFFu;
	m_boundFfpVsRingCount = 0u;
	m_boundPsRingFirst    = 0xFFFFFFFFu;
	m_boundPsRingCount    = 0u;
}

void D3D11Executor::ResetDefaultState()
{
	auto setId = [](D3DMATRIX &m) {
		memset(&m, 0, sizeof(m));
		m._11 = m._22 = m._33 = m._44 = 1.0f;
	};
	memset(m_rs, 0, sizeof(m_rs));
	m_rs[D3DRS_ZENABLE]                  = D3DZB_TRUE;
	m_rs[D3DRS_FILLMODE]                 = D3DFILL_SOLID;
	m_rs[D3DRS_SHADEMODE]                = D3DSHADE_GOURAUD;
	m_rs[D3DRS_ZWRITEENABLE]             = TRUE;
	m_rs[D3DRS_ALPHATESTENABLE]          = FALSE;
	m_rs[D3DRS_LASTPIXEL]                = TRUE;
	m_rs[D3DRS_SRCBLEND]                 = D3DBLEND_ONE;
	m_rs[D3DRS_DESTBLEND]                = D3DBLEND_ZERO;
	m_rs[D3DRS_CULLMODE]                 = D3DCULL_CCW;
	m_rs[D3DRS_ZFUNC]                    = D3DCMP_LESSEQUAL;
	m_rs[D3DRS_ALPHAREF]                 = 0u;
	m_rs[D3DRS_ALPHAFUNC]                = D3DCMP_ALWAYS;
	m_rs[D3DRS_ALPHABLENDENABLE]         = FALSE;
	m_rs[D3DRS_FOGENABLE]                = FALSE;
	m_rs[D3DRS_SPECULARENABLE]           = FALSE;
	m_rs[D3DRS_FOGEND]                   = FloatBitsExec(1.0f);
	m_rs[D3DRS_FOGDENSITY]               = FloatBitsExec(1.0f);
	m_rs[D3DRS_STENCILENABLE]            = FALSE;
	m_rs[D3DRS_STENCILFAIL]              = D3DSTENCILOP_KEEP;
	m_rs[D3DRS_STENCILZFAIL]             = D3DSTENCILOP_KEEP;
	m_rs[D3DRS_STENCILPASS]              = D3DSTENCILOP_KEEP;
	m_rs[D3DRS_STENCILFUNC]              = D3DCMP_ALWAYS;
	m_rs[D3DRS_STENCILREF]               = 0u;
	m_rs[D3DRS_STENCILMASK]              = 0xFFFFFFFFu;
	m_rs[D3DRS_STENCILWRITEMASK]         = 0xFFFFFFFFu;
	m_rs[D3DRS_TEXTUREFACTOR]            = 0xFFFFFFFFu;
	m_rs[D3DRS_CLIPPING]                 = TRUE;
	m_rs[D3DRS_MULTISAMPLEANTIALIAS]     = TRUE;
	m_rs[D3DRS_LIGHTING]                 = TRUE;
	m_rs[D3DRS_COLORVERTEX]              = TRUE;
	m_rs[D3DRS_LOCALVIEWER]              = TRUE;
	m_rs[D3DRS_DIFFUSEMATERIALSOURCE]    = D3DMCS_COLOR1;
	m_rs[D3DRS_SPECULARMATERIALSOURCE]   = D3DMCS_COLOR2;
	m_rs[D3DRS_AMBIENTMATERIALSOURCE]    = D3DMCS_MATERIAL;
	m_rs[D3DRS_EMISSIVEMATERIALSOURCE]   = D3DMCS_MATERIAL;
	m_rs[D3DRS_COLORWRITEENABLE]         = 0xFu;
	m_rs[D3DRS_BLENDOP]                  = D3DBLENDOP_ADD;
	m_rs[D3DRS_TWOSIDEDSTENCILMODE]      = FALSE;
	m_rs[D3DRS_CCW_STENCILFAIL]          = D3DSTENCILOP_KEEP;
	m_rs[D3DRS_CCW_STENCILZFAIL]         = D3DSTENCILOP_KEEP;
	m_rs[D3DRS_CCW_STENCILPASS]          = D3DSTENCILOP_KEEP;
	m_rs[D3DRS_CCW_STENCILFUNC]          = D3DCMP_ALWAYS;
	m_rs[D3DRS_BLENDFACTOR]              = 0xFFFFFFFFu;
	m_rs[D3DRS_SEPARATEALPHABLENDENABLE] = FALSE;
	m_rs[D3DRS_SRCBLENDALPHA]            = D3DBLEND_ONE;
	m_rs[D3DRS_DESTBLENDALPHA]           = D3DBLEND_ZERO;
	m_rs[D3DRS_BLENDOPALPHA]             = D3DBLENDOP_ADD;

	memset(m_tss, 0, sizeof(m_tss));
	for (uint32_t s = 0; s < 4u; ++s) {
		m_tss[s][D3DTSS_COLOROP]       = (s == 0u) ? D3DTOP_MODULATE : D3DTOP_DISABLE;
		m_tss[s][D3DTSS_COLORARG1]     = D3DTA_TEXTURE;
		m_tss[s][D3DTSS_COLORARG2]     = D3DTA_CURRENT;
		m_tss[s][D3DTSS_COLORARG0]     = D3DTA_CURRENT;
		m_tss[s][D3DTSS_ALPHAOP]       = (s == 0u) ? D3DTOP_SELECTARG1 : D3DTOP_DISABLE;
		m_tss[s][D3DTSS_ALPHAARG1]     = D3DTA_TEXTURE;
		m_tss[s][D3DTSS_ALPHAARG2]     = D3DTA_CURRENT;
		m_tss[s][D3DTSS_ALPHAARG0]     = D3DTA_CURRENT;
		m_tss[s][D3DTSS_TEXCOORDINDEX] = s;
		m_tss[s][D3DTSS_RESULTARG]     = D3DTA_CURRENT; m_tss[s][D3DTSS_CONSTANT] = 0xFFFFFFFFu;
		m_tss[s][D3DTSS_TEXTURETRANSFORMFLAGS] = D3DTTFF_DISABLE;
	}
	memset(m_smp, 0, sizeof(m_smp));
	for (int s = 0; s < 8; ++s) {
		m_smp[s][D3DSAMP_ADDRESSU]      = D3DTADDRESS_WRAP;
		m_smp[s][D3DSAMP_ADDRESSV]      = D3DTADDRESS_WRAP;
		m_smp[s][D3DSAMP_ADDRESSW]      = D3DTADDRESS_WRAP;
		m_smp[s][D3DSAMP_MAGFILTER]     = D3DTEXF_POINT;
		m_smp[s][D3DSAMP_MINFILTER]     = D3DTEXF_POINT;
		m_smp[s][D3DSAMP_MIPFILTER]     = D3DTEXF_NONE;
		m_smp[s][D3DSAMP_MAXANISOTROPY] = 1u;
		if (s < 4) setId(m_texMat[s]);
	}
	setId(m_world);
	setId(m_view);
	setId(m_proj);
	memset(&m_material, 0, sizeof(m_material));
	memset(m_lights, 0, sizeof(m_lights));
	memset(m_lightEn, 0, sizeof(m_lightEn));
	memset(m_tex, 0, sizeof(m_tex));
	memset(m_texRes, 0, sizeof(m_texRes)); memset(m_texIsDepth, 0, sizeof(m_texIsDepth));
	memset(m_streams, 0, sizeof(m_streams));
	memset(m_streamOff, 0, sizeof(m_streamOff));
	memset(m_streamStr, 0, sizeof(m_streamStr));
	m_ib    = nullptr;
	m_vdecl = nullptr;
	m_fvf   = 0;
	m_vs    = nullptr; m_vsConstB = 0u;
	m_ps    = nullptr; m_psConstB = 0u;
	memset(m_vsConstF, 0, sizeof(m_vsConstF));
	memset(m_psConstF, 0, sizeof(m_psConstF));
	m_vsFrame3dDirty  = true; m_cachedSimCamValid = false;
	m_vsFrameRhwDirty = true;
	m_vsTexContentDirty = true;
	++m_nonRhwStateEpoch;
	InvalidateBindCache();
}

void D3D11Executor::UpdateGammaLut(const D3DGAMMARAMP &ramp)
{
	if (!m_dev || !m_ctx) return;
	uint16_t rgba[256 * 4];
	for (uint32_t i = 0u; i < 256u; ++i) {
		rgba[i * 4u + 0u] = ramp.red[i]; rgba[i * 4u + 1u] = ramp.green[i];
		rgba[i * 4u + 2u] = ramp.blue[i]; rgba[i * 4u + 3u] = 65535u;
	}
	if (!m_gammaLutTex) {
		D3D11_TEXTURE2D_DESC td{ 256u, 1u, 1u, 1u, DXGI_FORMAT_R16G16B16A16_UNORM, { 1u, 0u }, D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE, 0u, 0u };
		D3D11_SUBRESOURCE_DATA init{ rgba, 256u * 8u, 0u };
		if (SUCCEEDED(m_dev->CreateTexture2D(&td, &init, &m_gammaLutTex)) && m_gammaLutTex)
			m_dev->CreateShaderResourceView(m_gammaLutTex, nullptr, &m_gammaLutSrv);
		return;
	}
	m_ctx->UpdateSubresource(m_gammaLutTex, 0u, nullptr, rgba, 256u * 8u, 0u);
}

void D3D11Executor::BlitToBackbuffer(ID3D11RenderTargetView *dstRtv, UINT dstW, UINT dstH,
                                     ID3D11ShaderResourceView *srcSrv, bool applyGamma, bool pointSample)
{
	if (!dstRtv || !srcSrv) return;
	ID3D11ShaderResourceView *nullSrv[8] = {};
	m_ctx->PSSetShaderResources(0, 8, nullSrv);
	m_ctx->OMSetRenderTargets(1, &dstRtv, nullptr);
	D3D11_VIEWPORT vp{ 0.0f, 0.0f, static_cast<float>(dstW), static_cast<float>(dstH), 0.0f, 1.0f };
	m_ctx->RSSetViewports(1, &vp);
	m_ctx->IASetInputLayout(nullptr);
	m_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	m_ctx->VSSetShader(m_shaders.vsBlit, nullptr, 0);
	const bool useGamma = applyGamma && m_shaders.psBlitGamma && m_gammaLutSrv;
	m_ctx->PSSetShader(useGamma ? m_shaders.psBlitGamma : m_shaders.psBlit, nullptr, 0);
	ID3D11ShaderResourceView *srvs[2] = { srcSrv, m_gammaLutSrv };
	ID3D11SamplerState *smps[2] = { (pointSample && m_blitPointSmp) ? m_blitPointSmp : m_blitSmp, m_blitSmp };
	m_ctx->PSSetShaderResources(0, useGamma ? 2u : 1u, srvs);
	m_ctx->PSSetSamplers(0, useGamma ? 2u : 1u, smps);
	float bf[4] = {};
	m_ctx->OMSetBlendState(m_blitBlend, bf, 0xFFFFFFFFu);
	m_ctx->OMSetDepthStencilState(m_blitDs, 0);
	m_ctx->RSSetState(m_blitRast);
	m_ctx->Draw(3, 0);
	m_ctx->PSSetShaderResources(0, useGamma ? 2u : 1u, nullSrv);
	m_ctx->OMSetRenderTargets(m_curRtv ? 1u : 0u, m_curRtv ? &m_curRtv : nullptr, m_curDsv);
	D3D11_VIEWPORT rvp{
		static_cast<float>(m_vp.X), static_cast<float>(m_vp.Y),
		static_cast<float>(m_vp.Width), static_cast<float>(m_vp.Height),
		1.0f - m_vp.MaxZ, 1.0f - m_vp.MinZ
	};
	m_ctx->RSSetViewports(1, &rvp);
	InvalidateBindCache();
}

void D3D11Executor::BlitCursorOverlay(ID3D11RenderTargetView *dstRtv, UINT dstW, UINT dstH,
                                      ID3D11ShaderResourceView *cursorSrv, int dstX, int dstY, UINT curW, UINT curH)
{
	if (!dstRtv || !cursorSrv || !m_cursorBlend || curW == 0 || curH == 0)
		return;
	if (dstX >= static_cast<int>(dstW) || dstY >= static_cast<int>(dstH) ||
	    dstX + static_cast<int>(curW) <= 0 || dstY + static_cast<int>(curH) <= 0)
		return;

	ID3D11ShaderResourceView *nullSrv = nullptr;
	ID3D11RenderTargetView *curRtv = nullptr;
	ID3D11DepthStencilView *curDsv = nullptr;
	m_ctx->OMGetRenderTargets(1, &curRtv, &curDsv);
	if (curRtv != dstRtv) m_ctx->OMSetRenderTargets(1, &dstRtv, nullptr);
	if (curRtv) curRtv->Release();
	if (curDsv) curDsv->Release();
	D3D11_VIEWPORT vp{
		static_cast<float>(dstX), static_cast<float>(dstY),
		static_cast<float>(curW), static_cast<float>(curH),
		0.0f, 1.0f
	};
	m_ctx->RSSetViewports(1, &vp);
	m_ctx->IASetInputLayout(nullptr);
	m_ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
	m_ctx->VSSetShader(m_shaders.vsBlit, nullptr, 0);
	m_ctx->PSSetShader(m_shaders.psBlit, nullptr, 0);
	m_ctx->PSSetShaderResources(0, 1, &cursorSrv);
	m_ctx->PSSetSamplers(0, 1, &m_blitSmp);
	float bf[4] = {};
	m_ctx->OMSetBlendState(m_cursorBlend, bf, 0xFFFFFFFFu);
	m_ctx->OMSetDepthStencilState(m_blitDs, 0);
	m_ctx->RSSetState(m_blitRast);
	m_ctx->Draw(3, 0);
	m_ctx->PSSetShaderResources(0, 1, &nullSrv);
	m_ctx->OMSetRenderTargets(m_curRtv ? 1u : 0u, m_curRtv ? &m_curRtv : nullptr, m_curDsv);
	D3D11_VIEWPORT rvp{
		static_cast<float>(m_vp.X), static_cast<float>(m_vp.Y),
		static_cast<float>(m_vp.Width), static_cast<float>(m_vp.Height),
		1.0f - m_vp.MaxZ, 1.0f - m_vp.MinZ
	};
	m_ctx->RSSetViewports(1, &rvp);
	InvalidateBindCache();
}

void D3D11Executor::ReleaseSimColorSnapshots()
{
	auto rel = [](auto *&p) { if (p) { p->Release(); p = nullptr; } };
	rel(m_simStartColor); rel(m_simEndColor); rel(m_msaaStretchSrv); rel(m_msaaStretchTex);
	rel(m_msaa2dSrv); rel(m_msaa2dRtv); rel(m_msaa2dTex);
	m_simSnapW = m_simSnapH = m_msaaStretchW = m_msaaStretchH = m_msaa2dW = m_msaa2dH = 0u;
	m_simSnapFmt = m_msaaStretchFmt = DXGI_FORMAT_UNKNOWN;
	m_hasSimSnaps = false; m_lastResolvedMainSrv = nullptr;
}

ID3D11ShaderResourceView *D3D11Executor::ResolveMsaaStretch(ID3D11Texture2D *srcTex, uint32_t srcSubres, DXGI_FORMAT fmt, uint32_t w, uint32_t h)
{
	if (!m_dev || !m_ctx || !srcTex || w == 0u || h == 0u) return nullptr;
	if (!m_msaaStretchTex || m_msaaStretchW != w || m_msaaStretchH != h || m_msaaStretchFmt != fmt) {
		if (m_msaaStretchSrv) { m_msaaStretchSrv->Release(); m_msaaStretchSrv = nullptr; }
		if (m_msaaStretchTex) { m_msaaStretchTex->Release(); m_msaaStretchTex = nullptr; }
		D3D11_TEXTURE2D_DESC td{ w, h, 1u, 1u, fmt, { 1u, 0u }, D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE, 0u, 0u };
		if (FAILED(m_dev->CreateTexture2D(&td, nullptr, &m_msaaStretchTex)) || !m_msaaStretchTex ||
		    FAILED(m_dev->CreateShaderResourceView(m_msaaStretchTex, nullptr, &m_msaaStretchSrv))) {
			if (m_msaaStretchTex) { m_msaaStretchTex->Release(); m_msaaStretchTex = nullptr; }
			return nullptr;
		}
		m_msaaStretchW = w; m_msaaStretchH = h; m_msaaStretchFmt = fmt;
	}
	m_ctx->ResolveSubresource(m_msaaStretchTex, 0u, srcTex, srcSubres, fmt);
	return m_msaaStretchSrv;
}

bool D3D11Executor::EnsureSimColorSnapshots(ID3D11Resource *mainColorRes)
{
	if (!m_dev || !mainColorRes) return false;
	ID3D11Texture2D *tex = nullptr;
	if (FAILED(mainColorRes->QueryInterface(IID_PPV_ARGS(&tex))) || !tex) return false;
	D3D11_TEXTURE2D_DESC td{}; tex->GetDesc(&td); tex->Release();
	if (m_simStartColor && m_simEndColor && m_simSnapW == td.Width && m_simSnapH == td.Height &&
	    m_simSnapFmt == td.Format && m_simSnapSamples == td.SampleDesc.Count) return true;
	auto relSnaps = [&]() { if (m_simStartColor) { m_simStartColor->Release(); m_simStartColor = nullptr; } if (m_simEndColor) { m_simEndColor->Release(); m_simEndColor = nullptr; } m_simSnapW = m_simSnapH = 0u; m_simSnapFmt = DXGI_FORMAT_UNKNOWN; m_hasSimSnaps = false; };
	relSnaps();
	D3D11_TEXTURE2D_DESC sd{ td.Width, td.Height, 1u, 1u, td.Format, td.SampleDesc, D3D11_USAGE_DEFAULT, 0u, 0u, 0u };
	if (FAILED(m_dev->CreateTexture2D(&sd, nullptr, &m_simStartColor)) || !m_simStartColor ||
	    FAILED(m_dev->CreateTexture2D(&sd, nullptr, &m_simEndColor)) || !m_simEndColor) { relSnaps(); return false; }
	m_simSnapW = td.Width; m_simSnapH = td.Height; m_simSnapFmt = td.Format; m_simSnapSamples = td.SampleDesc.Count;
	return true;
}

void D3D11Executor::CapturePodState(PodExecState &out) const
{
	memcpy(out.rs, m_rs, sizeof(m_rs)); memcpy(out.tss, m_tss, sizeof(m_tss)); memcpy(out.smp, m_smp, sizeof(m_smp));
	out.world = m_world; out.view = m_view; out.proj = m_proj;
	memcpy(out.texMat, m_texMat, sizeof(m_texMat)); out.material = m_material;
	memcpy(out.lights, m_lights, sizeof(m_lights)); memcpy(out.lightEn, m_lightEn, sizeof(m_lightEn));
	memcpy(out.vsConstF, m_vsConstF, sizeof(m_vsConstF)); memcpy(out.psConstF, m_psConstF, sizeof(m_psConstF));
	out.vsConstB = m_vsConstB; out.psConstB = m_psConstB; out.fvf = m_fvf;
}

void D3D11Executor::RestorePodState(const PodExecState &in, bool skipConstF)
{
	memcpy(m_rs, in.rs, sizeof(m_rs)); memcpy(m_tss, in.tss, sizeof(m_tss)); memcpy(m_smp, in.smp, sizeof(m_smp));
	m_world = in.world; m_view = in.view; m_proj = in.proj;
	memcpy(m_texMat, in.texMat, sizeof(m_texMat)); m_material = in.material;
	memcpy(m_lights, in.lights, sizeof(m_lights)); memcpy(m_lightEn, in.lightEn, sizeof(m_lightEn));
	if (!skipConstF) { memcpy(m_vsConstF, in.vsConstF, sizeof(m_vsConstF)); memcpy(m_psConstF, in.psConstF, sizeof(m_psConstF)); }
	m_vsConstB = in.vsConstB; m_psConstB = in.psConstB;
	m_fvf      = in.fvf;
	m_simFrustumDirty     = true;
	m_liveFrustumDirty    = true;
	m_vsFrame3dDirty  = true; m_cachedSimCamValid = false;
	m_vsFrameRhwDirty = true;
	m_vsTexContentDirty = true;
	++m_nonRhwStateEpoch;
	InvalidateBindCache();
}

} // namespace mc::gfx
