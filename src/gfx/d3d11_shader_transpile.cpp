// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_shaders.h"
#include "../core/config.h"
#include "../core/log.h"

#include <stdio.h>
#include <string.h>
#include <string>
#include <unordered_map>

namespace mc::gfx {

namespace {

// Persistent disk DXBC shader cache (eliminates 25-50ms D3DCompile hitches on Amazing/Arizona).
constexpr uint32_t kShaderCacheMagic = 0x4353434Du; // "MCSC"
constexpr uint32_t kShaderCacheVer   = 13u; // v13: fast-path _mcTexFix uniform bypass + GREATER alpha-test short-circuit

struct DiskShaderRecHdr {
	uint64_t hash;
	uint8_t  isPs;
	uint8_t  majorVer;
	uint8_t  minorVer;
	uint8_t  flags; // bit0=usesRelativeConst, bit1=usesBoolConst, bit2=wroteFog
	uint32_t samplerMask;
	uint32_t maxConstF;
	uint32_t defBoolMask;
	uint32_t defBoolVal;
	uint32_t numInlines;
	uint32_t numVsInputs;
	uint32_t dxbcBytes;
	uint32_t dxbcAtBytes;
};

struct CachedShaderBlob {
	DiskShaderRecHdr             hdr{};
	std::vector<D3D9InlineConst> inlineConsts;
	std::vector<D3D9VsInputDecl> vsInputs;
	std::vector<uint8_t>         dxbc;
	std::vector<uint8_t>         dxbcAlphaTest;
};

SRWLOCK                                    g_shCacheLock = SRWLOCK_INIT;
bool                                       g_shCacheLoaded = false;
char                                       g_shCachePath[MAX_PATH] = {};
std::unordered_map<uint64_t, CachedShaderBlob> g_shCache;

void EnsureShaderCacheLoaded()
{
	if (g_shCacheLoaded) return;
	g_shCacheLoaded = true;
	const char *dir = PluginDir();
	if (!dir || !dir[0]) return;
	_snprintf_s(g_shCachePath, sizeof(g_shCachePath), _TRUNCATE, "%s\\ModernCore_shaders.cache", dir);
	HANDLE hf = CreateFileA(g_shCachePath, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
	                        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
	if (hf == INVALID_HANDLE_VALUE) return;
	LARGE_INTEGER fsz{};
	if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart < 8LL || fsz.QuadPart > 64LL * 1024LL * 1024LL) {
		CloseHandle(hf);
		return;
	}
	std::vector<uint8_t> raw(static_cast<size_t>(fsz.QuadPart));
	DWORD rd = 0;
	const BOOL ok = ReadFile(hf, raw.data(), static_cast<DWORD>(raw.size()), &rd, nullptr);
	CloseHandle(hf);
	if (!ok || rd < 8u) return;
	uint32_t magic = 0, ver = 0;
	memcpy(&magic, raw.data(), 4);
	memcpy(&ver, raw.data() + 4, 4);
	if (magic != kShaderCacheMagic || ver != kShaderCacheVer) {
		DeleteFileA(g_shCachePath);
		return;
	}
	size_t off = 8u;
	while (off + sizeof(DiskShaderRecHdr) <= rd) {
		DiskShaderRecHdr h{};
		memcpy(&h, raw.data() + off, sizeof(h));
		off += sizeof(h);
		const size_t inlBytes = static_cast<size_t>(h.numInlines) * sizeof(D3D9InlineConst);
		const size_t vsiBytes = static_cast<size_t>(h.numVsInputs) * sizeof(D3D9VsInputDecl);
		const size_t dxBytes   = static_cast<size_t>(h.dxbcBytes);
		const size_t dxAtBytes = static_cast<size_t>(h.dxbcAtBytes);
		if (h.numInlines > 256u || h.numVsInputs > 32u || dxBytes == 0u || dxBytes > 4u * 1024u * 1024u ||
		    dxAtBytes > 4u * 1024u * 1024u || off + inlBytes + vsiBytes + dxBytes + dxAtBytes > rd) {
			break;
		}
		CachedShaderBlob b{};
		b.hdr = h;
		if (h.numInlines) { b.inlineConsts.resize(h.numInlines); memcpy(b.inlineConsts.data(), raw.data() + off, inlBytes); off += inlBytes; }
		if (h.numVsInputs) { b.vsInputs.resize(h.numVsInputs); memcpy(b.vsInputs.data(), raw.data() + off, vsiBytes); off += vsiBytes; }
		b.dxbc.resize(dxBytes);
		memcpy(b.dxbc.data(), raw.data() + off, dxBytes);
		off += dxBytes;
		if (dxAtBytes) {
			b.dxbcAlphaTest.resize(dxAtBytes);
			memcpy(b.dxbcAlphaTest.data(), raw.data() + off, dxAtBytes);
			off += dxAtBytes;
		}
		g_shCache[h.hash] = std::move(b);
	}
	if (!g_shCache.empty())
		LogInfo("ShaderCache: loaded %zu precompiled D3D11 shaders from disk", g_shCache.size());
}

bool TryLookupShaderCache(uint64_t hash, bool isPs, TranspiledShader &out)
{
	AcquireSRWLockExclusive(&g_shCacheLock);
	EnsureShaderCacheLoaded();
	auto it = g_shCache.find(hash);
	const bool hit = (it != g_shCache.end() && (it->second.hdr.isPs != 0) == isPs);
	if (hit) {
		const auto &b = it->second;
		out.isPixelShader     = (b.hdr.isPs != 0);
		out.majorVer          = b.hdr.majorVer;
		out.minorVer          = b.hdr.minorVer;
		out.hash              = b.hdr.hash;
		out.samplerMask       = b.hdr.samplerMask;
		out.maxConstF         = b.hdr.maxConstF;
		out.defBoolMask       = b.hdr.defBoolMask;
		out.defBoolVal        = b.hdr.defBoolVal;
		out.usesRelativeConst = (b.hdr.flags & 1u) != 0;
		out.usesBoolConst     = (b.hdr.flags & 2u) != 0;
		out.wroteFog          = (b.hdr.flags & 4u) != 0;
		out.inlineConsts      = b.inlineConsts;
		out.vsInputs          = b.vsInputs;
		out.dxbc              = b.dxbc;
		out.dxbcAlphaTest     = b.dxbcAlphaTest;
	}
	ReleaseSRWLockExclusive(&g_shCacheLock);
	return hit;
}

void StoreShaderCache(const TranspiledShader &ts)
{
	if (ts.dxbc.empty() || ts.hash == 0) return;
	AcquireSRWLockExclusive(&g_shCacheLock);
	EnsureShaderCacheLoaded();
	if (g_shCache.find(ts.hash) != g_shCache.end()) {
		ReleaseSRWLockExclusive(&g_shCacheLock);
		return;
	}
	DiskShaderRecHdr h{};
	h.hash        = ts.hash;
	h.isPs        = ts.isPixelShader ? 1u : 0u;
	h.majorVer    = ts.majorVer;
	h.minorVer    = ts.minorVer;
	h.flags       = (ts.usesRelativeConst ? 1u : 0u) | (ts.usesBoolConst ? 2u : 0u) | (ts.wroteFog ? 4u : 0u);
	h.samplerMask = ts.samplerMask;
	h.maxConstF   = ts.maxConstF;
	h.defBoolMask = ts.defBoolMask;
	h.defBoolVal  = ts.defBoolVal;
	h.numInlines  = static_cast<uint32_t>(ts.inlineConsts.size());
	h.numVsInputs = static_cast<uint32_t>(ts.vsInputs.size());
	h.dxbcBytes   = static_cast<uint32_t>(ts.dxbc.size());
	h.dxbcAtBytes = static_cast<uint32_t>(ts.dxbcAlphaTest.size());
	CachedShaderBlob b{};
	b.hdr           = h;
	b.inlineConsts  = ts.inlineConsts;
	b.vsInputs      = ts.vsInputs;
	b.dxbc          = ts.dxbc;
	b.dxbcAlphaTest = ts.dxbcAlphaTest;
	g_shCache[ts.hash] = std::move(b);
	if (g_shCachePath[0] != '\0') {
		HANDLE hf = CreateFileA(g_shCachePath, GENERIC_WRITE, FILE_SHARE_READ, nullptr,
		                        OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
		if (hf != INVALID_HANDLE_VALUE) {
			LARGE_INTEGER fsz{};
			DWORD wr = 0;
			if (GetFileSizeEx(hf, &fsz) && fsz.QuadPart == 0) {
				uint32_t fileHdr[2] = { kShaderCacheMagic, kShaderCacheVer };
				WriteFile(hf, fileHdr, sizeof(fileHdr), &wr, nullptr);
			} else {
				SetFilePointer(hf, 0, nullptr, FILE_END);
			}
			WriteFile(hf, &h, sizeof(h), &wr, nullptr);
			if (!ts.inlineConsts.empty())
				WriteFile(hf, ts.inlineConsts.data(), static_cast<DWORD>(ts.inlineConsts.size() * sizeof(D3D9InlineConst)), &wr, nullptr);
			if (!ts.vsInputs.empty())
				WriteFile(hf, ts.vsInputs.data(), static_cast<DWORD>(ts.vsInputs.size() * sizeof(D3D9VsInputDecl)), &wr, nullptr);
			WriteFile(hf, ts.dxbc.data(), static_cast<DWORD>(ts.dxbc.size()), &wr, nullptr);
			if (!ts.dxbcAlphaTest.empty())
				WriteFile(hf, ts.dxbcAlphaTest.data(), static_cast<DWORD>(ts.dxbcAlphaTest.size()), &wr, nullptr);
			CloseHandle(hf);
		}
	}
	ReleaseSRWLockExclusive(&g_shCacheLock);
}

const char *UsageSemantic(uint8_t usage)
{
	switch (usage) {
	case D3DDECLUSAGE_POSITION:     return "POSITION";
	case D3DDECLUSAGE_BLENDWEIGHT:  return "BLENDWEIGHT";
	case D3DDECLUSAGE_BLENDINDICES: return "BLENDINDICES";
	case D3DDECLUSAGE_NORMAL:       return "NORMAL";
	case D3DDECLUSAGE_PSIZE:        return "PSIZE";
	case D3DDECLUSAGE_TEXCOORD:     return "TEXCOORD";
	case D3DDECLUSAGE_TANGENT:      return "TANGENT";
	case D3DDECLUSAGE_BINORMAL:     return "BINORMAL";
	case D3DDECLUSAGE_COLOR:        return "COLOR";
	default:                        return "TEXCOORD";
	}
}

const char *CmpOpStr(uint32_t cmp)
{
	switch (cmp) {
	case D3DSPC_GT: return ">";
	case D3DSPC_EQ: return "==";
	case D3DSPC_GE: return ">=";
	case D3DSPC_LT: return "<";
	case D3DSPC_NE: return "!=";
	case D3DSPC_LE: return "<=";
	default:        return "!=";
	}
}

uint32_t RegType(DWORD token)
{
	return ((token >> 28) & 0x7u) | ((token >> 8) & 0x18u);
}

std::string SwizzleStr(DWORD tok)
{
	static const char kC[4] = { 'x', 'y', 'z', 'w' };
	const uint32_t sx = (tok >> 16) & 3u;
	const uint32_t sy = (tok >> 18) & 3u;
	const uint32_t sz = (tok >> 20) & 3u;
	const uint32_t sw = (tok >> 22) & 3u;
	if (sx == 0 && sy == 1 && sz == 2 && sw == 3)
		return "";
	char b[6] = { '.', kC[sx], kC[sy], kC[sz], kC[sw], '\0' };
	return b;
}

std::string WriteMaskStr(DWORD tok)
{
	const uint32_t m = (tok >> 16) & 0xFu;
	if (m == 0xFu || m == 0u)
		return "";
	char b[6] = { '.' };
	int n = 1;
	if (m & 1u) b[n++] = 'x';
	if (m & 2u) b[n++] = 'y';
	if (m & 4u) b[n++] = 'z';
	if (m & 8u) b[n++] = 'w';
	b[n] = '\0';
	return b;
}

int MaskCount(DWORD tok)
{
	const uint32_t m = (tok >> 16) & 0xFu;
	if (m == 0u) return 4;
	return ((m & 1u) ? 1 : 0) + ((m & 2u) ? 1 : 0) + ((m & 4u) ? 1 : 0) + ((m & 8u) ? 1 : 0);
}

std::string FormatSrc(DWORD tok, bool isPs, bool hasRel, DWORD relTok,
                      bool &usesRel, uint32_t &maxC, bool &usesVFace,
                      uint32_t &psInputMask, uint32_t &psTexRegMask)
{
	const uint32_t rt  = RegType(tok);
	const uint32_t idx = tok & 0x7FFu;
	const uint32_t mod = (tok >> 24) & 0xFu;
	char buf[96];

	if (rt == D3DSPR_TEMP) {
		_snprintf_s(buf, sizeof(buf), _TRUNCATE, "r%u", idx & 31u);
	} else if (rt == D3DSPR_INPUT) {
		if (isPs) psInputMask |= (1u << (idx & 15u));
		_snprintf_s(buf, sizeof(buf), _TRUNCATE, isPs ? "vCol%u" : "v%u", idx & 15u);
	} else if (rt == D3DSPR_CONST) {
		if (hasRel) {
			usesRel = true;
			const char comp = "xyzw"[(relTok >> 16) & 3u];
			_snprintf_s(buf, sizeof(buf), _TRUNCATE, "c[clamp((int)%u + (int)a0.%c, 0, 255)]", idx, comp);
		} else {
			if (idx + 1u > maxC) maxC = idx + 1u;
			_snprintf_s(buf, sizeof(buf), _TRUNCATE, "c[%u]", idx & 255u);
		}
	} else if (rt == D3DSPR_ADDR) { // D3DSPR_TEXTURE in PS
		if (isPs) psTexRegMask |= (1u << (idx & 7u));
		_snprintf_s(buf, sizeof(buf), _TRUNCATE, isPs ? "t%u" : "a0", idx & 7u);
	} else if (rt == D3DSPR_CONSTINT) {
		_snprintf_s(buf, sizeof(buf), _TRUNCATE, "float4(i%u)", idx & 15u);
	} else if (rt == D3DSPR_MISCTYPE && isPs) {
		if (idx == 0u) {
			_snprintf_s(buf, sizeof(buf), _TRUNCATE, "float4(inp.pos.x - 0.5f, inp.pos.y - 0.5f, 1.0f - inp.pos.z, inp.pos.w)");
		} else {
			usesVFace = true;
			_snprintf_s(buf, sizeof(buf), _TRUNCATE, "float4(isFrontFace ? 1.0f : -1.0f, 0.0f, 0.0f, 1.0f)");
		}
	} else {
		_snprintf_s(buf, sizeof(buf), _TRUNCATE, "float4(0,0,0,1)");
	}

	std::string s = buf;
	s += SwizzleStr(tok);
	if (mod == 1u)       s = "(-" + s + ")";
	else if (mod == 2u)  s = "(" + s + " - 0.5f)";
	else if (mod == 3u)  s = "(-(" + s + " - 0.5f))";
	else if (mod == 4u)  s = "((" + s + " - 0.5f) * 2.0f)";
	else if (mod == 5u)  s = "(-(((" + s + ") - 0.5f) * 2.0f))";
	else if (mod == 6u)  s = "(1.0f - (" + s + "))";
	else if (mod == 7u)  s = "((" + s + ") * 2.0f)";
	else if (mod == 8u)  s = "(-((" + s + ") * 2.0f))";
	else if (mod == 9u)  s = "((" + s + ") / max(abs((" + s + ").z), 1e-6f))";
	else if (mod == 10u) s = "((" + s + ") / max(abs((" + s + ").w), 1e-6f))";
	else if (mod == 11u) s = "abs(" + s + ")";
	else if (mod == 12u) s = "(-abs(" + s + "))";
	return s;
}

std::string FormatDstBase(DWORD tok, bool isPs, uint8_t majorVer,
                          const std::string vsOutputMap[16], const bool vsOutputScalar[16],
                          bool &outIsScalar, uint32_t &psTexRegMask,
                          bool &vsWroteCol1, bool &vsWroteFog, uint32_t &vsTexMask, bool &psWroteDepth)
{
	const uint32_t rt  = RegType(tok);
	const uint32_t idx = tok & 0x7FFu;
	char buf[48];
	outIsScalar = false;

	if (rt == D3DSPR_TEMP) {
		_snprintf_s(buf, sizeof(buf), _TRUNCATE, "r%u", idx & 31u);
	} else if (rt == D3DSPR_ADDR) {
		if (isPs) psTexRegMask |= (1u << (idx & 7u));
		_snprintf_s(buf, sizeof(buf), _TRUNCATE, isPs ? "t%u" : "a0", idx & 7u);
	} else if (rt == D3DSPR_RASTOUT) {
		if (idx == 0u)      _snprintf_s(buf, sizeof(buf), _TRUNCATE, "oPos");
		else if (idx == 1u) { _snprintf_s(buf, sizeof(buf), _TRUNCATE, "o.fog"); outIsScalar = true; vsWroteFog = true; }
		else                _snprintf_s(buf, sizeof(buf), _TRUNCATE, "oPts");
	} else if (rt == D3DSPR_ATTROUT) {
		if (idx != 0u) vsWroteCol1 = true;
		_snprintf_s(buf, sizeof(buf), _TRUNCATE, (idx == 0u) ? "o.col0" : "o.col1");
	} else if (rt == D3DSPR_OUTPUT) { // D3DSPR_TEXCRDOUT in SM 1/2, generic o0..o11 in vs_3_0
		if (!isPs && majorVer >= 3u) {
			const uint32_t slot = idx & 15u;
			outIsScalar = vsOutputScalar[slot];
			const std::string &m = vsOutputMap[slot];
			if (m == "o.col1") vsWroteCol1 = true;
			else if (m == "o.fog") vsWroteFog = true;
			else if (m.size() == 6 && m.compare(0, 5, "o.tex") == 0 && m[5] >= '0' && m[5] <= '9')
				vsTexMask |= (1u << static_cast<uint32_t>(m[5] - '0'));
			return m;
		}
		vsTexMask |= (1u << (idx & 7u));
		_snprintf_s(buf, sizeof(buf), _TRUNCATE, "o.tex%u", idx & 7u);
	} else if (rt == D3DSPR_COLOROUT) {
		_snprintf_s(buf, sizeof(buf), _TRUNCATE, isPs ? ((idx == 0u) ? "oColor" : "oColorExtra") : "o.col0");
	} else if (rt == D3DSPR_DEPTHOUT && isPs) {
		outIsScalar = true; psWroteDepth = true; _snprintf_s(buf, sizeof(buf), _TRUNCATE, "oDepth");
	} else if (rt == D3DSPR_SAMPLER) {
		vsTexMask |= (1u << (idx & 7u));
		_snprintf_s(buf, sizeof(buf), _TRUNCATE, "o.tex%u", idx & 7u);
	} else {
		_snprintf_s(buf, sizeof(buf), _TRUNCATE, "r0");
	}
	return buf;
}

uint64_t HashBytecode(const DWORD *p, size_t n)
{
	uint64_t h = 14695981039346656037ull;
	const auto *b = reinterpret_cast<const uint8_t *>(p);
	for (size_t i = 0; i < n * 4u; ++i)
		h = (h ^ b[i]) * 1099511628211ull;
	return h;
}

} // namespace

bool TranspileD3D9Shader(ID3D11Device *dev, const DWORD *bc, size_t dwords, TranspiledShader &out)
{
	if (!dev || !bc || dwords < 2)
		return false;

	const DWORD ver = bc[0];
	const bool isPs = ((ver >> 16) == 0xFFFFu);
	const bool isVs = ((ver >> 16) == 0xFFFEu);
	if (!isPs && !isVs)
		return false;

	out = {};
	out.isPixelShader = isPs;
	out.majorVer      = static_cast<uint8_t>((ver >> 8) & 0xFFu);
	out.minorVer      = static_cast<uint8_t>(ver & 0xFFu);
	out.hash          = HashBytecode(bc, dwords);

	if (TryLookupShaderCache(out.hash, isPs, out)) {
		const HRESULT hr = isPs
			? dev->CreatePixelShader(out.dxbc.data(), out.dxbc.size(), nullptr, &out.ps)
			: dev->CreateVertexShader(out.dxbc.data(), out.dxbc.size(), nullptr, &out.vs);
		if (SUCCEEDED(hr)) {
			if (isPs && !out.dxbcAlphaTest.empty())
				dev->CreatePixelShader(out.dxbcAlphaTest.data(), out.dxbcAlphaTest.size(), nullptr, &out.psAlphaTest);
			return true;
		}
		out = {};
		out.isPixelShader = isPs;
		out.majorVer      = static_cast<uint8_t>((ver >> 8) & 0xFFu);
		out.minorVer      = static_cast<uint8_t>(ver & 0xFFu);
		out.hash          = HashBytecode(bc, dwords);
	}

	std::string body;
	body.reserve(12288);

	std::string psInputMap[16] = {
		"inp.col0", "inp.col1", "inp.tex0", "inp.tex1",
		"inp.tex2", "inp.tex3", "inp.tex4", "inp.tex5",
		"inp.tex6", "inp.tex7", "float4(0,0,0,1)", "float4(0,0,0,1)",
		"float4(0,0,0,1)", "float4(0,0,0,1)", "float4(0,0,0,1)", "float4(0,0,0,1)"
	};
	std::string vsOutputMap[16] = {
		"oPos", "o.tex0", "o.tex1", "o.tex2",
		"o.tex3", "o.tex4", "o.tex5", "o.tex6",
		"o.tex7", "o.tex8", "o.tex9", "o.col0",
		"o.col1", "oPts", "oPts", "oPts"
	};
	bool     vsOutputScalar[16] = {};
	bool     samplerIsCube[8]   = {};
	int32_t  intConsts[16][4]   = {};
	bool     intConstUsed[16]   = {};
	bool     usesVFace          = false;
	bool     psUsesTexkill = false, psWroteDepth = false;
	bool     hasRepLoop         = false;
	bool     vsWroteCol1        = false;
	bool     vsWroteFog         = false;
	uint32_t vsTexMask          = 0u;
	uint32_t psInputMask        = 0u;
	uint32_t psTexRegMask       = 0u;
	uint32_t maxC               = 0;
	uint32_t repCounter         = 0;

	size_t i = 1;
	while (i < dwords) {
		const DWORD tok = bc[i++];
		const uint32_t op = tok & 0xFFFFu;
		if (op == 0xFFFFu) break; // D3DSIO_END
		if (op == 0xFFFEu) {      // D3DSIO_COMMENT
			const uint32_t skip = (tok >> 16) & 0x7FFFu;
			i += skip;
			continue;
		}

		// Determine instruction length (SM 2.0+ encodes count in bits 24..27).
		uint32_t nParam = (out.majorVer >= 2) ? ((tok >> 24) & 0xFu) : 0u;
		if (out.majorVer < 2) {
			switch (op) {
			case D3DSIO_NOP: case D3DSIO_ELSE: case D3DSIO_ENDIF: case D3DSIO_ENDREP: case D3DSIO_BREAK:
				nParam = 0; break;
			case D3DSIO_TEXKILL: case D3DSIO_REP: case D3DSIO_IF:
				nParam = 1; break;
			case D3DSIO_MOV: case D3DSIO_RCP: case D3DSIO_RSQ: case D3DSIO_EXP: case D3DSIO_LOG:
			case D3DSIO_LIT: case D3DSIO_FRC: case D3DSIO_EXPP: case D3DSIO_LOGP:
			case D3DSIO_MOVA: case D3DSIO_ABS: case D3DSIO_NRM: case D3DSIO_DCL:
			case D3DSIO_IFC: case D3DSIO_BREAKC: case D3DSIO_DSX: case D3DSIO_DSY:
				nParam = 2; break;
			case D3DSIO_ADD: case D3DSIO_SUB: case D3DSIO_MUL: case D3DSIO_DP3: case D3DSIO_DP4:
			case D3DSIO_MIN: case D3DSIO_MAX: case D3DSIO_SLT: case D3DSIO_SGE: case D3DSIO_DST:
			case D3DSIO_M4x4: case D3DSIO_M4x3: case D3DSIO_M3x4: case D3DSIO_M3x3: case D3DSIO_M3x2:
			case D3DSIO_POW: case D3DSIO_CRS: case D3DSIO_TEXLDL:
				nParam = 3; break;
			case D3DSIO_TEX:
				nParam = (isPs && out.minorVer <= 3) ? 1u : ((isPs && out.minorVer == 4) ? 2u : 3u);
				break;
			case D3DSIO_TEXCOORD:
				nParam = (isPs && out.minorVer <= 3) ? 1u : 2u;
				break;
			case D3DSIO_MAD: case D3DSIO_LRP: case D3DSIO_SGN: case D3DSIO_SINCOS:
			case D3DSIO_DP2ADD: case D3DSIO_CMP:
				nParam = 4; break;
			case D3DSIO_DEF: case D3DSIO_DEFI: case D3DSIO_TEXLDD:
				nParam = 5; break;
			default:
				nParam = 2; break;
			}
		}
		if (i + nParam > dwords)
			break;

		// Constant declarations
		if (op == D3DSIO_DEF && nParam >= 5) {
			D3D9InlineConst ic{};
			ic.regIndex = bc[i] & 0x7FFu;
			memcpy(ic.val, &bc[i + 1], 16);
			out.inlineConsts.push_back(ic);
			if (ic.regIndex + 1u > maxC) maxC = ic.regIndex + 1u;
			i += nParam;
			continue;
		}
		if (op == D3DSIO_DEFI && nParam >= 5) {
			const uint32_t rIdx = bc[i] & 15u;
			memcpy(intConsts[rIdx], &bc[i + 1], 16);
			intConstUsed[rIdx] = true;
			i += nParam;
			continue;
		}
		if (op == D3DSIO_DEFB && nParam >= 2) {
			const uint32_t bIdx = bc[i] & 15u;
			out.defBoolMask |= (1u << bIdx);
			if (bc[i + 1] != 0u) out.defBoolVal |= (1u << bIdx);
			i += nParam;
			continue;
		}

		// Semantic / sampler declarations
		if (op == D3DSIO_DCL && nParam >= 2) {
			const DWORD usageTok = bc[i];
			const DWORD regTok   = bc[i + 1];
			const uint32_t rt    = RegType(regTok);
			const uint32_t rIdx  = regTok & 0x7FFu;
			const uint8_t  u     = static_cast<uint8_t>(usageTok & 0x1Fu);
			const uint8_t  ui    = static_cast<uint8_t>((usageTok >> 16) & 0xFu);

			if (!isPs && rt == D3DSPR_INPUT && rIdx < 16u) {
				D3D9VsInputDecl d{};
				d.vReg       = static_cast<uint8_t>(rIdx);
				d.usage      = u;
				d.usageIndex = ui;
				out.vsInputs.push_back(d);
			} else if (!isPs && out.majorVer >= 3u && rt == D3DSPR_OUTPUT && rIdx < 16u) {
				if (u == D3DDECLUSAGE_POSITION) {
					if (ui == 0u) vsOutputMap[rIdx] = "oPos";
					else { vsOutputMap[rIdx] = "o.tex8"; vsTexMask |= (1u << 8u); }
				} else if (u == D3DDECLUSAGE_COLOR) {
					vsOutputMap[rIdx] = (ui == 0u) ? "o.col0" : "o.col1";
				} else if (u == D3DDECLUSAGE_TEXCOORD) {
					const uint32_t ti = (ui < 10u) ? ui : 9u;
					char tb[24]; _snprintf_s(tb, sizeof(tb), _TRUNCATE, "o.tex%u", ti);
					vsOutputMap[rIdx] = tb; vsTexMask |= (1u << ti);
				} else if (u == D3DDECLUSAGE_NORMAL)   { vsOutputMap[rIdx] = "o.tex9"; vsTexMask |= (1u << 9u); }
				else if (u == D3DDECLUSAGE_TANGENT)    { vsOutputMap[rIdx] = "o.tex7"; vsTexMask |= (1u << 7u); }
				else if (u == D3DDECLUSAGE_BINORMAL)   { vsOutputMap[rIdx] = "o.tex6"; vsTexMask |= (1u << 6u); }
				else if (u == D3DDECLUSAGE_FOG)        { vsOutputMap[rIdx] = "o.fog"; vsOutputScalar[rIdx] = true; }
				else if (u == D3DDECLUSAGE_PSIZE)      { vsOutputMap[rIdx] = "oPts"; }
			} else if (isPs && out.majorVer >= 3u && rt == D3DSPR_INPUT && rIdx < 16u) {
				if (u == D3DDECLUSAGE_COLOR) {
					psInputMap[rIdx] = (ui == 0u) ? "inp.col0" : "inp.col1";
				} else if (u == D3DDECLUSAGE_TEXCOORD) {
					char tb[24]; _snprintf_s(tb, sizeof(tb), _TRUNCATE, "inp.tex%u", (ui < 10u) ? ui : 9u);
					psInputMap[rIdx] = tb;
				} else if (u == D3DDECLUSAGE_FOG)      { psInputMap[rIdx] = "float4(inp.fog, inp.fog, inp.fog, 1.0f)"; }
				else if (u == D3DDECLUSAGE_POSITION)   { psInputMap[rIdx] = (ui == 0u) ? "inp.pos" : "inp.tex8"; }
				else if (u == D3DDECLUSAGE_NORMAL)     { psInputMap[rIdx] = "inp.tex9"; }
				else if (u == D3DDECLUSAGE_TANGENT)    { psInputMap[rIdx] = "inp.tex7"; }
				else if (u == D3DDECLUSAGE_BINORMAL)   { psInputMap[rIdx] = "inp.tex6"; }
			} else if (isPs && rt == D3DSPR_SAMPLER) {
				const uint32_t sIdx = rIdx & 7u;
				out.samplerMask |= (1u << sIdx);
				const uint32_t texType = (usageTok >> D3DSP_TEXTURETYPE_SHIFT) & 0xFu;
				if (texType == 3u) // D3DSTT_CUBE
					samplerIsCube[sIdx] = true;
			}
			i += nParam;
			continue;
		}

		// Flow-control instructions (no destination operand)
		if (op == D3DSIO_REP && nParam >= 1) {
			const uint32_t iIdx = bc[i] & 15u;
			intConstUsed[iIdx] = true;
			char lb[112];
			const int32_t cnt = intConsts[iIdx][0];
			if (cnt > 0 && cnt <= 2) {
				_snprintf_s(lb, sizeof(lb), _TRUNCATE, "\t[unroll] for (int _rep%u = 0; _rep%u < %d; ++_rep%u) {\n",
				            repCounter, repCounter, cnt, repCounter);
			} else if (cnt > 2 && cnt <= 64) {
				hasRepLoop = true;
				_snprintf_s(lb, sizeof(lb), _TRUNCATE, "\tMC_REP_ATTR for (int _rep%u = 0; _rep%u < %d; ++_rep%u) {\n",
				            repCounter, repCounter, cnt, repCounter);
			} else {
				hasRepLoop = true;
				_snprintf_s(lb, sizeof(lb), _TRUNCATE, "\tMC_REP_ATTR for (int _rep%u = 0; _rep%u < i%u.x; ++_rep%u) {\n",
				            repCounter, repCounter, iIdx, repCounter);
			}
			++repCounter;
			body += lb;
			i += nParam;
			continue;
		}
		if (op == D3DSIO_ENDREP || op == D3DSIO_ENDIF) {
			body += "\t}\n";
			i += nParam;
			continue;
		}
		if (op == D3DSIO_ELSE) {
			body += "\t} else {\n";
			i += nParam;
			continue;
		}
		if (op == D3DSIO_BREAK) {
			body += "\tbreak;\n";
			i += nParam;
			continue;
		}
		if (op == D3DSIO_IF && nParam >= 1) {
			const uint32_t bIdx = bc[i] & 15u;
			const bool neg = (((bc[i] >> 24) & 0xFu) == 13u); // D3DSPSM_NOT
			out.usesBoolConst = true;
			char ib[64];
			_snprintf_s(ib, sizeof(ib), _TRUNCATE, "\tif ((%s & %uu) %s 0u) {\n",
			            isPs ? "psMeta.x" : "vsMeta.y", (1u << bIdx), neg ? "==" : "!=");
			body += ib;
			i += nParam;
			continue;
		}
		if ((op == D3DSIO_IFC || op == D3DSIO_BREAKC) && nParam >= 2) {
			size_t cur = i;
			const size_t end = i + nParam;
			std::string cmpSrc[2];
			for (int k = 0; k < 2 && cur < end; ++k) {
				const DWORD st = bc[cur++];
				bool hasRel = false;
				DWORD relTok = 0;
				if ((st & (1u << 13)) && cur < end) { hasRel = true; relTok = bc[cur++]; }
				cmpSrc[k] = FormatSrc(st, isPs, hasRel, relTok, out.usesRelativeConst, maxC, usesVFace, psInputMask, psTexRegMask);
			}
			const char *cop = CmpOpStr((tok >> 16) & 7u);
			if (op == D3DSIO_IFC)
				body += "\tif ((" + cmpSrc[0] + ").x " + cop + " (" + cmpSrc[1] + ").x) {\n";
			else
				body += "\tif ((" + cmpSrc[0] + ").x " + cop + " (" + cmpSrc[1] + ").x) break;\n";
			i = end;
			continue;
		}

		// Legacy PS 1.x / clip instructions
		if (op == D3DSIO_TEXKILL && isPs && nParam >= 1) {
			psUsesTexkill = true;
			bool sc = false;
			const std::string t = FormatDstBase(bc[i], true, out.majorVer, vsOutputMap, vsOutputScalar, sc,
			                                    psTexRegMask, vsWroteCol1, vsWroteFog, vsTexMask, psWroteDepth);
			body += "\tclip((" + t + ").xyz);\n";
			i += nParam;
			continue;
		}
		if (op == D3DSIO_TEX && isPs && out.majorVer == 1 && out.minorVer <= 3 && nParam == 1) {
			const uint32_t tIdx = bc[i] & 7u;
			out.samplerMask |= (1u << tIdx);
			psTexRegMask    |= (1u << tIdx);
			char tb[128];
			_snprintf_s(tb, sizeof(tb), _TRUNCATE, "\tt%u = _mcTexFix(g_tex%u.Sample(g_smp%u, t%u.xy), %uu);\n", tIdx, tIdx, tIdx, tIdx, 1u << tIdx);
			body += tb;
			i += nParam;
			continue;
		}
		if (op == D3DSIO_TEXCOORD && isPs && out.majorVer == 1 && out.minorVer <= 3 && nParam == 1) {
			psTexRegMask |= (1u << (bc[i] & 7u));
			i += nParam;
			continue;
		}

		// Parse destination + sources (handling relative address token on dst/src).
		if (nParam < 2) { i += nParam; continue; }
		size_t cur = i;
		const size_t end = i + nParam;
		const DWORD dstTok = bc[cur++];
		if ((dstTok & (1u << 13)) && cur < end) ++cur; // skip dst relative address token if present
		const bool sat = ((dstTok >> 20) & 1u) != 0;
		bool isScalarDst = false;
		const std::string baseDst = FormatDstBase(dstTok, isPs, out.majorVer, vsOutputMap, vsOutputScalar, isScalarDst,
		                                          psTexRegMask, vsWroteCol1, vsWroteFog, vsTexMask, psWroteDepth);
		const std::string wm      = isScalarDst ? std::string(".x") : WriteMaskStr(dstTok);
		const std::string dst     = isScalarDst ? baseDst : (baseDst + wm);
		const int mc              = isScalarDst ? 1 : MaskCount(dstTok);

		std::string src[4];
		DWORD srcToks[4]   = {};
		bool  srcHasRel[4] = {};
		DWORD srcRelTok[4] = {};
		int nSrc = 0;
		while (cur < end && nSrc < 4) {
			const DWORD st = bc[cur++];
			bool hasRel = false;
			DWORD relTok = 0;
			if ((st & (1u << 13)) && cur < end) {
				hasRel = true;
				relTok = bc[cur++];
			}
			srcToks[nSrc]   = st;
			srcHasRel[nSrc] = hasRel;
			srcRelTok[nSrc] = relTok;
			src[nSrc] = FormatSrc(st, isPs, hasRel, relTok, out.usesRelativeConst, maxC, usesVFace, psInputMask, psTexRegMask);
			++nSrc;
		}
		i = end;

		// Matrix multiply instructions (RW vs_1_1 skinning uses m4x3/m4x4/m3x3).
		if ((op == D3DSIO_M4x4 || op == D3DSIO_M4x3 || op == D3DSIO_M3x4 || op == D3DSIO_M3x3 || op == D3DSIO_M3x2) && nSrc >= 2) {
			const int rows = (op == D3DSIO_M4x4 || op == D3DSIO_M3x4) ? 4 : ((op == D3DSIO_M3x2) ? 2 : 3);
			const bool is3 = (op == D3DSIO_M3x4 || op == D3DSIO_M3x3 || op == D3DSIO_M3x2);
			static const char kComp[4] = { 'x', 'y', 'z', 'w' };
			for (int r = 0; r < rows; ++r) {
				const DWORD rowTok = (srcToks[1] & ~0x7FFu) | ((srcToks[1] + static_cast<DWORD>(r)) & 0x7FFu);
				const std::string rowSrc = FormatSrc(rowTok, isPs, srcHasRel[1], srcRelTok[1],
				                                     out.usesRelativeConst, maxC, usesVFace, psInputMask, psTexRegMask);
				std::string dotExpr = is3
					? ("dot((" + src[0] + ").xyz, (" + rowSrc + ").xyz)")
					: ("dot(" + src[0] + ", " + rowSrc + ")");
				if (sat) dotExpr = "saturate(" + dotExpr + ")";
				body += "\t" + baseDst + "." + kComp[r] + " = " + dotExpr + ";\n";
			}
			continue;
		}

		std::string expr;
		if (op == D3DSIO_MOV)      expr = "(" + src[0] + ")" + wm;
		else if (op == D3DSIO_ADD) expr = "(" + src[0] + " + " + src[1] + ")" + wm;
		else if (op == D3DSIO_SUB) expr = "(" + src[0] + " - " + src[1] + ")" + wm;
		else if (op == D3DSIO_MAD) expr = "(" + src[0] + " * " + src[1] + " + " + src[2] + ")" + wm;
		else if (op == D3DSIO_MUL) expr = "(" + src[0] + " * " + src[1] + ")" + wm;
		else if (op == D3DSIO_RCP) expr = "(abs((" + src[0] + ").x) > 1e-20f ? rcp((" + src[0] + ").x) : 0.0f)";
		else if (op == D3DSIO_RSQ) expr = "rsqrt(max(abs((" + src[0] + ").x), 1e-12f))";
		else if (op == D3DSIO_DP3) expr = "dot((" + src[0] + ").xyz, (" + src[1] + ").xyz)";
		else if (op == D3DSIO_DP4) expr = "dot(" + src[0] + ", " + src[1] + ")";
		else if (op == D3DSIO_MIN) expr = "min(" + src[0] + ", " + src[1] + ")" + wm;
		else if (op == D3DSIO_MAX) expr = "max(" + src[0] + ", " + src[1] + ")" + wm;
		else if (op == D3DSIO_SLT) expr = "float4(" + src[0] + " < " + src[1] + ")" + wm;
		else if (op == D3DSIO_SGE) expr = "float4(" + src[0] + " >= " + src[1] + ")" + wm;
		else if (op == D3DSIO_EXP || op == D3DSIO_EXPP) expr = "exp2((" + src[0] + ").x)";
		else if (op == D3DSIO_LOG || op == D3DSIO_LOGP) expr = "log2(max(abs((" + src[0] + ").x), 1e-12f))";
		else if (op == D3DSIO_LIT) expr = "lit((" + src[0] + ").x, (" + src[0] + ").y, (" + src[0] + ").w)" + wm;
		else if (op == D3DSIO_LRP) expr = "lerp(" + src[2] + ", " + src[1] + ", " + src[0] + ")" + wm;
		else if (op == D3DSIO_FRC) expr = "frac(" + src[0] + ")" + wm;
		else if (op == D3DSIO_POW) expr = "pow(max(abs((" + src[0] + ").x), 1e-12f), (" + src[1] + ").x)";
		else if (op == D3DSIO_CRS) expr = "float4(cross((" + src[0] + ").xyz, (" + src[1] + ").xyz), 0.0f)" + wm;
		else if (op == D3DSIO_ABS) expr = "abs(" + src[0] + ")" + wm;
		else if (op == D3DSIO_NRM) expr = "((" + src[0] + ") * rsqrt(max(dot((" + src[0] + ").xyz, (" + src[0] + ").xyz), 1e-20f)))" + wm;
		else if (op == D3DSIO_SINCOS) expr = "float4(cos((" + src[0] + ").x), sin((" + src[0] + ").x), 0.0f, 1.0f)" + wm;
		else if (op == D3DSIO_CMP && nSrc >= 3) expr = "((" + src[0] + " >= 0.0f) ? (" + src[1] + ") : (" + src[2] + "))" + wm;
		else if (op == D3DSIO_DP2ADD && nSrc >= 3) expr = "(dot((" + src[0] + ").xy, (" + src[1] + ").xy) + (" + src[2] + ").x)";
		else if (op == D3DSIO_DSX && isPs) expr = "ddx(" + src[0] + ")" + wm;
		else if (op == D3DSIO_DSY && isPs) expr = "ddy(" + src[0] + ")" + wm;
		else if (op == D3DSIO_MOVA) expr = "round(" + src[0] + ")" + wm;
		else if (op == D3DSIO_TEX && isPs) {
			const uint32_t sIdx = (nSrc >= 2) ? (srcToks[1] & 7u) : (dstTok & 7u);
			out.samplerMask |= (1u << sIdx);
			const uint32_t texMod = (tok >> 16) & 0xFFu;
			char tb[256];
			if (samplerIsCube[sIdx]) {
				_snprintf_s(tb, sizeof(tb), _TRUNCATE, "g_tex%u.Sample(g_smp%u, (%s).xyz)%s",
				            sIdx, sIdx, src[0].c_str(), wm.c_str());
			} else if (texMod == 1u) { // D3DSI_TEXLD_PROJECT
				_snprintf_s(tb, sizeof(tb), _TRUNCATE, "_mcTexFix(g_tex%u.Sample(g_smp%u, (%s).xy / max((%s).w, 1e-6f)), %uu)%s",
				            sIdx, sIdx, src[0].c_str(), src[0].c_str(), 1u << sIdx, wm.c_str());
			} else if (texMod == 2u) { // D3DSI_TEXLD_BIAS
				_snprintf_s(tb, sizeof(tb), _TRUNCATE, "_mcTexFix(g_tex%u.SampleBias(g_smp%u, (%s).xy, (%s).w), %uu)%s",
				            sIdx, sIdx, src[0].c_str(), src[0].c_str(), 1u << sIdx, wm.c_str());
			} else {
				_snprintf_s(tb, sizeof(tb), _TRUNCATE, "_mcTexFix(g_tex%u.Sample(g_smp%u, (%s).xy), %uu)%s",
				            sIdx, sIdx, src[0].c_str(), 1u << sIdx, wm.c_str());
			}
			expr = tb;
		} else if (op == D3DSIO_TEXLDL && isPs && nSrc >= 2) {
			const uint32_t sIdx = srcToks[1] & 7u;
			out.samplerMask |= (1u << sIdx);
			char tb[300];
			if (samplerIsCube[sIdx])
				_snprintf_s(tb, sizeof(tb), _TRUNCATE, "g_tex%u.SampleLevel(g_smp%u, (%s).xyz, (%s).w)%s", sIdx, sIdx, src[0].c_str(), src[0].c_str(), wm.c_str());
			else
				_snprintf_s(tb, sizeof(tb), _TRUNCATE, "_mcTexFix(g_tex%u.SampleLevel(g_smp%u, (%s).xy, (%s).w), %uu)%s", sIdx, sIdx, src[0].c_str(), src[0].c_str(), 1u << sIdx, wm.c_str());
			expr = tb;
		} else if (op == D3DSIO_TEXLDD && isPs && nSrc >= 4) {
			const uint32_t sIdx = srcToks[1] & 7u;
			out.samplerMask |= (1u << sIdx);
			char tb[360];
			if (samplerIsCube[sIdx])
				_snprintf_s(tb, sizeof(tb), _TRUNCATE, "g_tex%u.SampleGrad(g_smp%u, (%s).xyz, (%s).xyz, (%s).xyz)%s", sIdx, sIdx, src[0].c_str(), src[2].c_str(), src[3].c_str(), wm.c_str());
			else
				_snprintf_s(tb, sizeof(tb), _TRUNCATE, "_mcTexFix(g_tex%u.SampleGrad(g_smp%u, (%s).xy, (%s).xy, (%s).xy), %uu)%s", sIdx, sIdx, src[0].c_str(), src[2].c_str(), src[3].c_str(), 1u << sIdx, wm.c_str());
			expr = tb;
		} else if (op == D3DSIO_TEXCOORD && isPs && nSrc >= 1) {
			expr = "saturate(" + src[0] + ")" + wm;
		} else {
			LogWarn("ShaderTranspile(%s %u.%u): skipped unhandled op=0x%X",
			        isPs ? "ps" : "vs", out.majorVer, out.minorVer, op);
			continue;
		}

		// Scalar results assigned to multi-component dst broadcast cleanly via .xxxx
		if (op == D3DSIO_RCP || op == D3DSIO_RSQ || op == D3DSIO_DP3 || op == D3DSIO_DP4 ||
		    op == D3DSIO_EXP || op == D3DSIO_EXPP || op == D3DSIO_LOG || op == D3DSIO_LOGP ||
		    op == D3DSIO_POW || op == D3DSIO_DP2ADD) {
			if (mc > 1)
				expr = "(" + expr + ").xxxx" + wm;
		}
		if (sat)
			expr = "saturate(" + expr + ")";
		body += "\t" + dst + " = " + expr + ";\n";
	}

	// Default vs_1_1 RW skinning input layout if no explicit DCL tokens were present.
	if (!isPs && out.vsInputs.empty()) {
		out.vsInputs = {
			{ 0, D3DDECLUSAGE_POSITION,     0 },
			{ 1, D3DDECLUSAGE_BLENDWEIGHT,  0 },
			{ 2, D3DDECLUSAGE_BLENDINDICES, 0 },
			{ 3, D3DDECLUSAGE_NORMAL,       0 },
			{ 4, D3DDECLUSAGE_COLOR,        0 },
			{ 5, D3DDECLUSAGE_TEXCOORD,     0 },
			{ 6, D3DDECLUSAGE_TEXCOORD,     1 },
		};
	}

	out.maxConstF = out.usesRelativeConst ? 256u : ((maxC + 15u) & ~15u);
	if (out.maxConstF == 0) out.maxConstF = 16u;
	if (out.maxConstF > 256u) out.maxConstF = 256u;

	// D3D11 VS->PS linkage is strictly POSITIONAL by register index (o0->v0, o1->v1, ...), NOT by semantic name!
	// Never omit interior fields (that shifts every later semantic to the wrong VS output register!).
	// Canonical prefix o0..o7 matches FFP VsOut in d3d11_shaders.cpp 1:1; only trailing unused slots may be trimmed.
	int maxSlot = isPs ? 0 : 7; // VS always emits full FFP prefix o0..o7 so Custom VS + FFP PS pairs cleanly.
	auto touchSlot = [&](int slot) { if (slot > maxSlot) maxSlot = slot; };
	out.wroteFog = vsWroteFog;
	if (vsWroteCol1) touchSlot(2);
	if (vsWroteFog)  touchSlot(7);
	const uint32_t texMask = isPs ? psTexRegMask : vsTexMask;
	for (uint32_t t = 0; t < 10u; ++t) {
		if ((texMask & (1u << t)) == 0u) continue;
		if (t < 4u)      touchSlot(3 + static_cast<int>(t));
		else             touchSlot(4 + static_cast<int>(t)); // tex4..tex9 -> slots 8..13 after fog(7)
	}
	if (isPs) {
		if (out.majorVer < 3u) touchSlot(7); // always pass VS o.fog for D3D9 vertex-fog mode (mode 4)
		for (int vi = 0; vi < 16; ++vi) {
			if ((psInputMask & (1u << vi)) == 0u) continue;
			const std::string &m = psInputMap[vi];
			if (m == "inp.col0")                         touchSlot(1);
			else if (m == "inp.col1")                    touchSlot(2);
			else if (m.find("inp.fog") != std::string::npos) touchSlot(7);
			else if (m.size() == 8 && m.compare(0, 7, "inp.tex") == 0 && m[7] >= '0' && m[7] <= '9') {
				const int ti = m[7] - '0';
				touchSlot((ti < 4) ? (3 + ti) : (4 + ti));
			}
		}
	}
	const bool needCol0 = (maxSlot >= 1);
	const bool needFog  = (maxSlot >= 7);

	std::string hlsl;
	hlsl.reserve(body.size() + 2560);
	hlsl += "struct VsToPs {\n\tfloat4 pos : SV_POSITION;\n";
	if (maxSlot >= 1)  hlsl += "\tfloat4 col0 : COLOR0;\n";
	if (maxSlot >= 2)  hlsl += "\tfloat4 col1 : COLOR1;\n";
	if (maxSlot >= 3)  hlsl += "\tfloat4 tex0 : TEXCOORD0;\n";
	if (maxSlot >= 4)  hlsl += "\tfloat4 tex1 : TEXCOORD1;\n";
	if (maxSlot >= 5)  hlsl += "\tfloat4 tex2 : TEXCOORD2;\n";
	if (maxSlot >= 6)  hlsl += "\tfloat4 tex3 : TEXCOORD3;\n";
	if (maxSlot >= 7)  hlsl += "\tfloat fog : TEXCOORD8;\n";
	if (maxSlot >= 8)  hlsl += "\tfloat4 tex4 : TEXCOORD4;\n";
	if (maxSlot >= 9)  hlsl += "\tfloat4 tex5 : TEXCOORD5;\n";
	if (maxSlot >= 10) hlsl += "\tfloat4 tex6 : TEXCOORD6;\n";
	if (maxSlot >= 11) hlsl += "\tfloat4 tex7 : TEXCOORD7;\n";
	if (maxSlot >= 12) hlsl += "\tfloat4 tex8 : TEXCOORD9;\n";
	if (maxSlot >= 13) hlsl += "\tfloat4 tex9 : TEXCOORD10;\n";
	hlsl += "};\n";
	{
		char cbLine[128];
		_snprintf_s(cbLine, sizeof(cbLine), _TRUNCATE, "cbuffer D3D9ConstF : register(b0) { float4 c[%u]; };\n", out.maxConstF);
		hlsl += cbLine;
	}
	if (!isPs)
		hlsl += "cbuffer D3D9VsMeta : register(b1) { uint4 vsMeta; };\n"
		        "cbuffer D3D9VsReproj : register(b3) { float4 reprojRow[4]; float4 reprojFlags; };\n";
	else {
		hlsl += "cbuffer D3D9PsMeta : register(b1) { uint4 psMeta; };\n";
		if (out.majorVer < 3u)
			hlsl += "cbuffer D3D9PsFog : register(b3) { float4 psFogColor; float4 psFogParams; };\n";
	}

	if (!isPs) {
		hlsl += "struct VsIn {\n";
		for (const auto &d : out.vsInputs) {
			char line[96];
			_snprintf_s(line, sizeof(line), _TRUNCATE, "\tfloat4 v%u : %s%u;\n",
			            d.vReg, UsageSemantic(d.usage), d.usageIndex);
			hlsl += line;
		}
		hlsl += "};\nVsToPs main(VsIn inp) {\n\tVsToPs o = (VsToPs)0; o.col0 = 1;";
		if (needFog) hlsl += " o.fog = 1;";
		hlsl += "\n"
		        "\tfloat4 r0=0,r1=0,r2=0,r3=0,r4=0,r5=0,r6=0,r7=0,r8=0,r9=0,r10=0,r11=0,r12=0,r13=0,r14=0,r15=0;\n"
		        "\tfloat4 r16=0,r17=0,r18=0,r19=0,r20=0,r21=0,r22=0,r23=0,r24=0,r25=0,r26=0,r27=0,r28=0,r29=0,r30=0,r31=0;\n"
		        "\tfloat4 a0=0,oPos=float4(0,0,0,1),oPts=0;\n";
		for (int ii = 0; ii < 16; ++ii) {
			if (!intConstUsed[ii]) continue;
			char iline[96];
			_snprintf_s(iline, sizeof(iline), _TRUNCATE, "\tint4 i%d = int4(%d,%d,%d,%d);\n",
			            ii, intConsts[ii][0], intConsts[ii][1], intConsts[ii][2], intConsts[ii][3]);
			hlsl += iline;
		}
		for (const auto &d : out.vsInputs) {
			char line[192];
			_snprintf_s(line, sizeof(line), _TRUNCATE,
			            "\tfloat4 v%u = (vsMeta.x & %uu) ? round(inp.v%u * 255.0f) : ((vsMeta.x & %uu) ? round(inp.v%u * 32767.0f) : inp.v%u);\n",
			            d.vReg, (1u << d.vReg), d.vReg, (1u << (16u + d.vReg)), d.vReg, d.vReg);
			hlsl += line;
		}
		hlsl += body;
		if (out.majorVer < 3u) hlsl += vsWroteCol1 ? "\to.col0 = saturate(o.col0); o.col1 = saturate(o.col1);\n" : "\to.col0 = saturate(o.col0);\n";
		hlsl += "\tif (reprojFlags.x > 0.5f) oPos = float4(dot(oPos, reprojRow[0]), dot(oPos, reprojRow[1]), dot(oPos, reprojRow[2]), dot(oPos, reprojRow[3]));\n"
		        "\to.pos = float4(oPos.x, oPos.y, oPos.w - oPos.z, oPos.w);\n\treturn o;\n}\n";
	} else {
		for (int s = 0; s < 8; ++s) {
			if ((out.samplerMask & (1u << s)) == 0u) continue;
			char tline[96];
			_snprintf_s(tline, sizeof(tline), _TRUNCATE, "%s g_tex%d:register(t%d); SamplerState g_smp%d:register(s%d);\n",
			            samplerIsCube[s] ? "TextureCube" : "Texture2D", s, s, s, s);
			hlsl += tline;
		}
		if (out.samplerMask != 0u)
			hlsl += "float4 _mcTexFix(float4 v, uint b) { if ((psMeta.w & b) == 0u) return v; float z = 1.0f - v.x; return float4(z, z, z, 1.0f); }\n";
		std::string psBody; psBody.reserve(body.size() + 1024);
		psBody += "float4 main(VsToPs inp"; if (usesVFace) psBody += ", bool isFrontFace : SV_IsFrontFace"; if (psWroteDepth) psBody += ", out float _mcDepth : SV_Depth"; psBody += ") : SV_TARGET {\n";
		psBody += "\tfloat4 r0=0,r1=0,r2=0,r3=0,r4=0,r5=0,r6=0,r7=0,r8=0,r9=0,r10=0,r11=0,r12=0,r13=0,r14=0,r15=0;\n"
		          "\tfloat4 r16=0,r17=0,r18=0,r19=0,r20=0,r21=0,r22=0,r23=0,r24=0,r25=0,r26=0,r27=0,r28=0,r29=0,r30=0,r31=0;\n";
		psBody += needCol0 ? ((out.majorVer < 3u) ? "\tfloat4 oColor=saturate(inp.col0), oColorExtra=0;\n" : "\tfloat4 oColor=inp.col0, oColorExtra=0;\n") : "\tfloat4 oColor=float4(1,1,1,1), oColorExtra=0;\n";
		if (psWroteDepth) psBody += "\tfloat oDepth = 0.0f;\n";
		for (int ii = 0; ii < 16; ++ii) {
			if (!intConstUsed[ii]) continue;
			char iline[96];
			_snprintf_s(iline, sizeof(iline), _TRUNCATE, "\tint4 i%d = int4(%d,%d,%d,%d);\n",
			            ii, intConsts[ii][0], intConsts[ii][1], intConsts[ii][2], intConsts[ii][3]);
			psBody += iline;
		}
		for (int vi = 0; vi < 16; ++vi) {
			if ((psInputMask & (1u << vi)) == 0u) continue;
			const bool satCol = (out.majorVer < 3u) && (psInputMap[vi] == "inp.col0" || psInputMap[vi] == "inp.col1");
			char vline[112];
			_snprintf_s(vline, sizeof(vline), _TRUNCATE, satCol ? "\tfloat4 vCol%d = saturate(%s);\n" : "\tfloat4 vCol%d = %s;\n", vi, psInputMap[vi].c_str());
			psBody += vline;
		}
		for (uint32_t ti = 0; ti < 8u; ++ti) {
			if ((psTexRegMask & (1u << ti)) == 0u) continue;
			char tline[64];
			_snprintf_s(tline, sizeof(tline), _TRUNCATE, "\tfloat4 t%u = inp.tex%u;\n", ti, ti);
			psBody += tline;
		}
		psBody += body;
		psBody += (out.majorVer < 2) ? "\tfloat4 _mcOut = r0;\n" : "\tfloat4 _mcOut = oColor;\n";
		std::string fogEpi;
		if (out.majorVer < 3u)
			fogEpi = "\tif (psFogParams.w > 0.5f) { float _f; if (psFogParams.w > 3.5f) { _f = saturate(inp.fog); } "
			         "else { float _d = rcp(max(abs(inp.pos.w), 1e-6f)); float _e = _d * psFogParams.z; "
			         "_f = (psFogParams.w < 1.5f) ? saturate((psFogParams.x - _d) * psFogParams.y) : ((psFogParams.w < 2.5f) ? exp(-_e) : exp(-_e * _e)); } "
			         "_mcOut.rgb = lerp(psFogColor.rgb, _mcOut.rgb, _f); }\n";
		const std::string depthEpi = psWroteDepth ? "\t_mcDepth = saturate(1.0f - oDepth);\n" : std::string();
		std::string hlslNoAt = hlsl;
		if (!psUsesTexkill && !psWroteDepth) hlslNoAt += "[earlydepthstencil]\n";
		hlslNoAt += psBody + fogEpi + depthEpi + "\treturn _mcOut;\n}\n";
		std::string hlslWithAt = hlsl + psBody +
			"\tuint _a = (uint)round(saturate(_mcOut.a) * 255.0f), _r = psMeta.z; bool _pass = true;\n"
			"\tif (psMeta.y == 5u) _pass = (_a > _r); else if (psMeta.y == 7u) _pass = (_a >= _r); else if (psMeta.y == 1u) _pass = false;\n"
			"\telse if (psMeta.y == 2u) _pass = (_a < _r); else if (psMeta.y == 3u) _pass = (_a == _r); else if (psMeta.y == 4u) _pass = (_a <= _r);\n"
			"\telse if (psMeta.y == 6u) _pass = (_a != _r); if (!_pass) discard;\n" + fogEpi + depthEpi + "\treturn _mcOut;\n}\n";

		auto compileVariant = [&](const std::string &src, std::vector<uint8_t> &dxbc) -> bool {
			if (!hasRepLoop)
				return CompileHlsl(src.data(), src.size(), "main", "ps_5_0", dxbc);
			std::string sLoop = "#define MC_REP_ATTR [loop]\n" + src;
			if (CompileHlsl(sLoop.data(), sLoop.size(), "main", "ps_5_0", dxbc, true))
				return true;
			std::string sUnroll = "#define MC_REP_ATTR [unroll]\n" + src;
			return CompileHlsl(sUnroll.data(), sUnroll.size(), "main", "ps_5_0", dxbc, false);
		};

		if (!compileVariant(hlslNoAt, out.dxbc))
			return false;
		if (!compileVariant(hlslWithAt, out.dxbcAlphaTest))
			out.dxbcAlphaTest.clear();

		StoreShaderCache(out);
		const HRESULT hr = dev->CreatePixelShader(out.dxbc.data(), out.dxbc.size(), nullptr, &out.ps);
		if (SUCCEEDED(hr) && !out.dxbcAlphaTest.empty())
			dev->CreatePixelShader(out.dxbcAlphaTest.data(), out.dxbcAlphaTest.size(), nullptr, &out.psAlphaTest);
		return SUCCEEDED(hr);
	}

	if (hasRepLoop) {
		std::string sLoop = "#define MC_REP_ATTR [loop]\n" + hlsl;
		if (!CompileHlsl(sLoop.data(), sLoop.size(), "main", "vs_5_0", out.dxbc, true)) {
			std::string sUnroll = "#define MC_REP_ATTR [unroll]\n" + hlsl;
			if (!CompileHlsl(sUnroll.data(), sUnroll.size(), "main", "vs_5_0", out.dxbc, false))
				return false;
		}
	} else if (!CompileHlsl(hlsl.data(), hlsl.size(), "main", "vs_5_0", out.dxbc)) {
		return false;
	}

	StoreShaderCache(out);
	return SUCCEEDED(dev->CreateVertexShader(out.dxbc.data(), out.dxbc.size(), nullptr, &out.vs));
}

} // namespace mc::gfx
