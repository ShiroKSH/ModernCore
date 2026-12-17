// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <d3d11.h>
#include <stdint.h>
#include <vector>

namespace mc::gfx {

struct RetainedShaders {
	ID3D11VertexShader  *vsRigid              = nullptr;
	ID3D11VertexShader  *vsMerged             = nullptr;
	ID3D11VertexShader  *vsMergedOpaque       = nullptr;
	ID3D11VertexShader  *vsMergedCutout       = nullptr;
	ID3D11VertexShader  *vsSkinned            = nullptr;
	ID3D11VertexShader  *vsIm3D               = nullptr;
	ID3D11PixelShader   *psArray              = nullptr;
	ID3D11PixelShader   *psArrayMsaa          = nullptr;
	ID3D11PixelShader   *psSingle             = nullptr;
	ID3D11PixelShader   *psSingleMsaa         = nullptr;
	ID3D11PixelShader   *psArrayOpaque        = nullptr;
	ID3D11PixelShader   *psArrayMergedOpaque  = nullptr;
	ID3D11PixelShader   *psArrayMergedCutout  = nullptr;
	ID3D11PixelShader   *psArrayMergedCutoutMsaa = nullptr;
	ID3D11PixelShader   *psSingleOpaque      = nullptr;
	ID3D11PixelShader   *psArrayCar          = nullptr;
	ID3D11PixelShader   *psSingleCar         = nullptr;
	ID3D11PixelShader   *psIm3D              = nullptr;
	ID3D11PixelShader   *psIm3DOpaque        = nullptr;
	ID3D11ComputeShader *csHiZInit4          = nullptr;
	ID3D11ComputeShader *csHiZDown3          = nullptr;
	ID3D11ComputeShader *csCull              = nullptr;
	ID3D11ComputeShader *csCullSB            = nullptr;
	ID3D11ComputeShader *csPackRefs          = nullptr;
	ID3D11ComputeShader *csPackStatic        = nullptr;
	ID3D11InputLayout   *ilRigid             = nullptr;
	ID3D11InputLayout   *ilMerged            = nullptr;
	ID3D11InputLayout   *ilSkinned           = nullptr;
	ID3D11InputLayout   *ilIm3D              = nullptr;

	bool Init(ID3D11Device *dev);
	void Shutdown();
};

} // namespace mc::gfx
