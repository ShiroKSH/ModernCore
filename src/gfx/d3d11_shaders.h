// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include "d3d11_resources.h"

#include <d3d11.h>
#include <stdint.h>
#include <vector>

namespace mc::gfx {

struct HudTileVert {
	float x, y, u, v;
};

struct FfpShaders {
	ID3D11VertexShader  *vs3d            = nullptr;
	ID3D11VertexShader  *vsRhw           = nullptr;
	ID3D11PixelShader   *psFfp           = nullptr;
	ID3D11PixelShader   *psFfpATMsaa     = nullptr;
	ID3D11PixelShader   *psFfpTexModNoAT = nullptr;
	ID3D11PixelShader   *psFfpTexModAT   = nullptr;
	ID3D11PixelShader   *psFfpTexModATMsaa = nullptr;
	ID3D11PixelShader   *psFfpTexOnlyNoAT    = nullptr;
	ID3D11PixelShader   *psFfpColorNoAT      = nullptr;
	ID3D11PixelShader   *psFfpColorAT        = nullptr;
	ID3D11PixelShader   *psFfpTfacNoAT       = nullptr;
	ID3D11PixelShader   *psFfpTfacTexAlphaAT = nullptr;
	ID3D11PixelShader   *psFfpConstTexAlpha  = nullptr;
	ID3D11PixelShader   *psFfpCarEnvNoAT     = nullptr;
	ID3D11PixelShader   *psFfpCarEnvAT       = nullptr;
	ID3D11VertexShader  *vsBlit          = nullptr;
	ID3D11VertexShader  *vsBlitRect      = nullptr;
	ID3D11VertexShader  *vsHudTile       = nullptr;
	ID3D11InputLayout   *ilHudTile       = nullptr;
	ID3D11PixelShader   *psBlit          = nullptr;
	ID3D11PixelShader   *psBlitGamma     = nullptr;
	ID3D11PixelShader   *psSolid         = nullptr;
	ID3D11PixelShader   *psHudComp       = nullptr;
	std::vector<uint8_t> vs3dDxbc;
	std::vector<uint8_t> vsRhwDxbc;

	bool Init(ID3D11Device *dev);
	void Shutdown();
};

bool CompileHlsl(const char *src, size_t len, const char *entry, const char *profile,
                 std::vector<uint8_t> &outDxbc, bool silent = false);
bool TranspileD3D9Shader(ID3D11Device *dev, const DWORD *bytecode, size_t dwords, TranspiledShader &out);
ID3D11PixelShader *SelectFastFfpPs(const FfpShaders &sh, uint32_t ffpStageCnt, bool hasTex0,
                                   bool hasTex1, bool hasAT, bool hasSpec, bool useMsaaAt,
                                   const uint32_t (&tss0)[33], const uint32_t (&tss1)[33]);

// Exact double-precision Reversed-Z projection (col2_rev = col3 - col2): eliminates float32
// clip.w - clip.z cancellation (5,000x-9,500x better depth precision on small zNear like 0.30m).
inline D3DMATRIX BuildRevZProjDouble(const D3DMATRIX &p)
{
	D3DMATRIX r = p;
	r._13 = static_cast<float>(static_cast<double>(p._14) - static_cast<double>(p._13));
	r._23 = static_cast<float>(static_cast<double>(p._24) - static_cast<double>(p._23));
	r._33 = static_cast<float>(static_cast<double>(p._34) - static_cast<double>(p._33));
	r._43 = static_cast<float>(static_cast<double>(p._44) - static_cast<double>(p._43));
	return r;
}

// Camera-relative shifted view matrix: [P - anchor, 1] * V_rel == [P, 1] * V identically,
// eliminating float32 catastrophic cancellation at large GTA world coordinates (|posW| ~ 2500-4000m).
inline D3DMATRIX BuildCamRelViewDouble(const D3DMATRIX &v, const float anchor[3])
{
	D3DMATRIX r = v;
	const double cx = static_cast<double>(anchor[0]);
	const double cy = static_cast<double>(anchor[1]);
	const double cz = static_cast<double>(anchor[2]);
	r._41 = static_cast<float>(cx * v._11 + cy * v._21 + cz * v._31 + static_cast<double>(v._41));
	r._42 = static_cast<float>(cx * v._12 + cy * v._22 + cz * v._32 + static_cast<double>(v._42));
	r._43 = static_cast<float>(cx * v._13 + cy * v._23 + cz * v._33 + static_cast<double>(v._43));
	r._44 = static_cast<float>(cx * v._14 + cy * v._24 + cz * v._34 + static_cast<double>(v._44));
	return r;
}

// Combined double-precision camera-relative Reversed-Z ViewProj: [P - anchor, 1] * out -> direct Reversed-Z clip.
inline D3DMATRIX BuildCamRelRevZViewProj(const D3DMATRIX &v, const D3DMATRIX &p, const float anchor[3])
{
	double vs[4][4];
	const float *vf = &v._11;
	for (int i = 0; i < 4; ++i)
		for (int j = 0; j < 4; ++j)
			vs[i][j] = static_cast<double>(vf[i * 4 + j]);
	const double cx = static_cast<double>(anchor[0]);
	const double cy = static_cast<double>(anchor[1]);
	const double cz = static_cast<double>(anchor[2]);
	for (int j = 0; j < 4; ++j)
		vs[3][j] += cx * vs[0][j] + cy * vs[1][j] + cz * vs[2][j];

	double pr[4][4];
	const float *pf = &p._11;
	for (int i = 0; i < 4; ++i)
		for (int j = 0; j < 4; ++j)
			pr[i][j] = static_cast<double>(pf[i * 4 + j]);
	for (int i = 0; i < 4; ++i)
		pr[i][2] = pr[i][3] - pr[i][2];

	D3DMATRIX out{};
	float *of = &out._11;
	for (int i = 0; i < 4; ++i) {
		for (int j = 0; j < 4; ++j) {
			of[i * 4 + j] = static_cast<float>(
				vs[i][0] * pr[0][j] + vs[i][1] * pr[1][j] +
				vs[i][2] * pr[2][j] + vs[i][3] * pr[3][j]);
		}
	}
	return out;
}

} // namespace mc::gfx
