// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <d3d9.h>
#include <d3d11.h>
#include <stdint.h>

namespace mc::gfx {

// Native D3D11 Variance-Free GTAO/HBAO+ with 4-mip Linear-Z pyramid, plane-aware bilateral blur,
// and depth-aware bilateral upsampling. Zero GTA memory reads; zero VRAM allocated when OFF.
class HbaoPass {
public:
	static constexpr uint32_t kLinZMips = 4u;
	static constexpr uint32_t kCbPasses = 7u;

	bool Init(ID3D11Device *dev);
	void Shutdown();
	void ReleaseRuntimeTargets() { ReleaseTargets(); }

	// quality: 1 = Medium (half-res 4x5 + bilateral upsample), 2 = High (full-res 6x6, NVIDIA Inspector HQ look).
	void Apply(ID3D11DeviceContext *ctx, ID3D11RenderTargetView *colorRtv,
	           ID3D11DepthStencilView *curDsv, ID3D11ShaderResourceView *depthSrv,
	           const D3DVIEWPORT9 &vp, uint32_t rtW, uint32_t rtH,
	           const D3DMATRIX &proj, float projScale, uint32_t quality, float fogEnd = 0.0f,
	           bool recordingCl = false, bool *outClUsed = nullptr, bool *outClAbort = nullptr,
	           bool dumpDiag = false);

	void UpdateReplayClCbs(ID3D11DeviceContext *immCtx, float projScale, bool firstUpload,
	                       uint32_t *outMaps = nullptr);

private:
	bool EnsureShaders();
	bool EnsureTargets(uint32_t aoW, uint32_t aoH);
	void ReleaseTargets();

	ID3D11Device             *m_dev       = nullptr;
	bool                      m_shadersOk = false;
	bool                      m_shaderErr = false;

	ID3D11VertexShader       *m_vsFull    = nullptr;
	ID3D11PixelShader        *m_psLinZ    = nullptr;
	ID3D11PixelShader        *m_psLinZMs  = nullptr;
	ID3D11PixelShader        *m_psDownZ   = nullptr;
	ID3D11PixelShader        *m_psHbaoMed = nullptr;
	ID3D11PixelShader        *m_psHbaoHi  = nullptr;
	ID3D11PixelShader        *m_psBlur    = nullptr;
	ID3D11PixelShader        *m_psApply   = nullptr;
	ID3D11PixelShader        *m_psApplyMs = nullptr;
	ID3D11Buffer             *m_cbPass[kCbPasses] = {};
	ID3D11SamplerState       *m_smpPoint  = nullptr;
	ID3D11SamplerState       *m_smpLinear = nullptr;
	ID3D11BlendState         *m_blendOff  = nullptr;
	ID3D11BlendState         *m_blendMul  = nullptr;
	ID3D11DepthStencilState  *m_dsOff     = nullptr;
	ID3D11RasterizerState    *m_rsNoCull  = nullptr;

	ID3D11Texture2D          *m_linZTex              = nullptr;
	ID3D11ShaderResourceView *m_linZFullSrv          = nullptr;
	ID3D11RenderTargetView   *m_linZMipRtv[kLinZMips] = {};
	ID3D11ShaderResourceView *m_linZMipSrv[kLinZMips] = {};

	ID3D11Texture2D          *m_aoTexA    = nullptr;
	ID3D11RenderTargetView   *m_aoRtvA    = nullptr;
	ID3D11ShaderResourceView *m_aoSrvA    = nullptr;
	ID3D11Texture2D          *m_aoTexB    = nullptr;
	ID3D11RenderTargetView   *m_aoRtvB    = nullptr;
	ID3D11ShaderResourceView *m_aoSrvB    = nullptr;
	uint32_t                  m_aoW       = 0;
	uint32_t                  m_aoH       = 0;

	D3DVIEWPORT9              m_clVp{};
	uint32_t                  m_clRtW           = 0;
	uint32_t                  m_clRtH           = 0;
	uint32_t                  m_clQuality       = 0;
	D3DMATRIX                 m_clProj{};
	float                     m_clFogEnd        = 0.0f;
	float                     m_clLastProjScale = -1.0f;
	bool                      m_clIsMsaa        = false;
};

} // namespace mc::gfx
