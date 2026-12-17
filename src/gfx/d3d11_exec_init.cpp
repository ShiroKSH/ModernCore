// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_cmd_stream.h"
#include "../core/config.h"
#include "../core/debug_session.h"
#include "../core/log.h"
#include <algorithm>
#include <math.h>
#include <vector>

namespace mc::gfx {

namespace {

bool IsD3d11UsingWineD3d()
{
	HMODULE hm = GetModuleHandleA("d3d11.dll");
	if (!hm) return false;
	const auto *base = reinterpret_cast<const uint8_t *>(hm);
	const auto *dos  = reinterpret_cast<const IMAGE_DOS_HEADER *>(base);
	if (dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
	const auto *nt = reinterpret_cast<const IMAGE_NT_HEADERS *>(base + dos->e_lfanew);
	const DWORD rva = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT].VirtualAddress;
	if (!rva) return false;
	for (const auto *imp = reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR *>(base + rva); imp->Name; ++imp)
		if (_stricmp(reinterpret_cast<const char *>(base + imp->Name), "wined3d.dll") == 0) return true;
	return false;
}

ID3D11Buffer *CreateDynCB(ID3D11Device *dev, UINT bytes)
{
	D3D11_BUFFER_DESC bd{ (bytes + 15u) & ~15u, D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0 };
	ID3D11Buffer *b = nullptr;
	dev->CreateBuffer(&bd, nullptr, &b);
	return b;
}

bool DetectVirtualWddmGpu(ID3D11Device *dev, uint32_t &outVid, uint32_t &outVramMb, bool &outHybrid)
{
	IDXGIDevice *dd = nullptr; IDXGIAdapter *ad = nullptr; bool virt = false; outVid = 0u; outVramMb = 0u; outHybrid = false;
	if (dev && SUCCEEDED(dev->QueryInterface(IID_PPV_ARGS(&dd))) && dd) {
		if (SUCCEEDED(dd->GetAdapter(&ad)) && ad) {
			DXGI_ADAPTER_DESC d{};
			if (SUCCEEDED(ad->GetDesc(&d))) {
				outVid = static_cast<uint32_t>(d.VendorId); outVramMb = static_cast<uint32_t>(d.DedicatedVideoMemory >> 20u);
				virt = (d.VendorId == 0x1414u || d.VendorId == 0x1AB8u || d.VendorId == 0x5404C42u ||
				        d.VendorId == 0x15ADu || d.VendorId == 0x80EEu || wcsstr(d.Description, L"Parallels") ||
				        wcsstr(d.Description, L"VMware") || wcsstr(d.Description, L"VirtualBox") || wcsstr(d.Description, L"Basic Render"));
				IDXGIOutput *out0 = nullptr; const bool hasOut = SUCCEEDED(ad->EnumOutputs(0, &out0)) && out0 != nullptr; if (out0) out0->Release();
				outHybrid = !virt && !hasOut && (outVramMb >= 512u);
				LogInfo("Adapter: %ls (vid=0x%04X vram=%uMB FL=0x%X hybrid=%d)", d.Description, static_cast<unsigned>(outVid),
				        static_cast<unsigned>(outVramMb), static_cast<unsigned>(dev->GetFeatureLevel()), outHybrid ? 1 : 0);
			}
			ad->Release();
		}
		dd->Release();
	}
	return virt;
}

} // namespace

bool D3D11Executor::Init(ID3D11Device *dev, ID3D11DeviceContext *ctx)
{
	m_dev = dev; m_ctx = ctx;
	if (!m_dev || !m_ctx || !m_shaders.Init(m_dev)) return false;
	m_ctx->QueryInterface(IID_PPV_ARGS(&m_ctx1));

	m_cbVsFrame = CreateDynCB(m_dev, 1024u); m_cbVsDraw = CreateDynCB(m_dev, 256u);
	m_cbVsTex   = CreateDynCB(m_dev, sizeof(D3DMATRIX) * 4u); m_cbPsFfp = CreateDynCB(m_dev, 128u);
	m_cbShaderVs = CreateDynCB(m_dev, 256u * 16u); m_cbShaderPs = CreateDynCB(m_dev, 256u * 16u);
	m_cbVsMeta   = CreateDynCB(m_dev, 16u); m_cbPsMeta = CreateDynCB(m_dev, 16u);
	m_cbPsFog    = CreateDynCB(m_dev, 32u);
	static constexpr float kFogZero[8] = {};
	D3D11_BUFFER_DESC fzd{ sizeof(kFogZero), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0 };
	D3D11_SUBRESOURCE_DATA fzs{ kFogZero, 0, 0 };
	m_dev->CreateBuffer(&fzd, &fzs, &m_cbPsFogOff);
	uint32_t adVid = 0u, adVramMb = 0u;
	m_isVirtualGpu  = DetectVirtualWddmGpu(m_dev, adVid, adVramMb, m_isHybridGpu);
	m_adapterVid    = adVid; m_adapterVramMb = adVramMb; m_isAppleMetal = (adVid == 0x106Bu);
	m_isDiscreteGpu = !m_isVirtualGpu && (adVramMb >= 1024u) && (m_dev->GetFeatureLevel() >= D3D_FEATURE_LEVEL_11_0);
	const bool shadowCbRing = m_isVirtualGpu || (adVramMb > 0u && adVramMb <= 64u) || (adVid == 0x8086u && m_dev->GetFeatureLevel() < D3D_FEATURE_LEVEL_11_1);
	m_upVbCap = shadowCbRing ? (512u * 1024u) : (8u * 1024u * 1024u);
	m_upIbCap = shadowCbRing ? (128u * 1024u) : (2u * 1024u * 1024u);
	m_upVbGpuCap = 512u * 1024u; m_upIbGpuCap = 128u * 1024u;
	D3D11_FEATURE_DATA_D3D11_OPTIONS opts11{};
	const bool gotOpts11 = m_ctx1 && SUCCEEDED(m_dev->CheckFeatureSupport(D3D11_FEATURE_D3D11_OPTIONS, &opts11, sizeof(opts11)));
	const bool hasCbOffset = gotOpts11 && opts11.ConstantBufferOffsetting;
	m_hasCopyDiscard = gotOpts11 && opts11.DiscardAPIsSeenByDriver;
	if (shadowCbRing && hasCbOffset) {
		m_cbRingCpuShadow = true;
		m_cbRingGpuConsts = 16384u; // 256 KB initial GPU CB (grows power-of-2 up to 2 MB on demand)
		m_cbRing = CreateDynCB(m_dev, m_cbRingGpuConsts * 16u);
		if (m_cbRing) { m_cbRingMaxConsts = 131072u; m_cbRingCpu.reserve(256u * 1024u); }
		else { m_cbRingGpuConsts = 0u; m_cbRingCpuShadow = false; }
	} else if (!shadowCbRing && hasCbOffset && opts11.MapNoOverwriteOnDynamicConstantBuffer) {
		m_cbRingGpuConsts = 131072u; // 2 MB initial GPU CB (grows power-of-2 up to 32 MB on demand)
		m_cbRing = CreateDynCB(m_dev, m_cbRingGpuConsts * 16u);
		if (m_cbRing) m_cbRingMaxConsts = kCbRingMaxConsts;
		else m_cbRingGpuConsts = 0u;
	}
	m_cbBlitRect = CreateDynCB(m_dev, 32u);
	static constexpr float kBlitFullUv[8] = { 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f };
	D3D11_BUFFER_DESC bfud{ sizeof(kBlitFullUv), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0 };
	D3D11_SUBRESOURCE_DATA bfus{ kBlitFullUv, 0, 0 };
	m_dev->CreateBuffer(&bfud, &bfus, &m_cbBlitFullUv);

	D3D11_BUFFER_DESC vbd{ m_upVbGpuCap, D3D11_USAGE_DYNAMIC, D3D11_BIND_VERTEX_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0 };
	m_dev->CreateBuffer(&vbd, nullptr, &m_upVb);
	D3D11_BUFFER_DESC ibd{ m_upIbGpuCap, D3D11_USAGE_DYNAMIC, D3D11_BIND_INDEX_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0 };
	m_dev->CreateBuffer(&ibd, nullptr, &m_upIb);

	std::vector<uint16_t> fan(16384u * 3u);
	for (uint32_t t = 0; t < 16384u; ++t) { fan[t * 3] = 0; fan[t * 3 + 1] = static_cast<uint16_t>(t + 1u); fan[t * 3 + 2] = static_cast<uint16_t>(t + 2u); }
	D3D11_BUFFER_DESC fbd{ static_cast<UINT>(fan.size() * sizeof(uint16_t)), D3D11_USAGE_IMMUTABLE, D3D11_BIND_INDEX_BUFFER, 0, 0, 0 };
	D3D11_SUBRESOURCE_DATA fsd{ fan.data(), 0, 0 };
	m_dev->CreateBuffer(&fbd, &fsd, &m_fanIb);

	static constexpr float kDummyZero[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
	D3D11_BUFFER_DESC dbd{ sizeof(kDummyZero), D3D11_USAGE_IMMUTABLE, D3D11_BIND_VERTEX_BUFFER, 0, 0, 0 };
	D3D11_SUBRESOURCE_DATA dsd0{ kDummyZero, 0, 0 };
	m_dev->CreateBuffer(&dbd, &dsd0, &m_dummyVb);

	D3D11_SAMPLER_DESC sd{};
	sd.Filter   = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
	sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
	sd.MaxLOD   = D3D11_FLOAT32_MAX;
	m_dev->CreateSamplerState(&sd, &m_blitSmp);
	sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
	m_dev->CreateSamplerState(&sd, &m_blitPointSmp);

	D3D11_BLEND_DESC bd{};
	bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
	m_dev->CreateBlendState(&bd, &m_blitBlend);
	bd.RenderTarget[0].RenderTargetWriteMask = 0;
	m_dev->CreateBlendState(&bd, &m_clearNoColor);

	D3D11_BLEND_DESC cbd{};
	cbd.RenderTarget[0].BlendEnable           = TRUE;
	cbd.RenderTarget[0].SrcBlend              = D3D11_BLEND_SRC_ALPHA;
	cbd.RenderTarget[0].DestBlend             = D3D11_BLEND_INV_SRC_ALPHA;
	cbd.RenderTarget[0].BlendOp               = D3D11_BLEND_OP_ADD;
	cbd.RenderTarget[0].SrcBlendAlpha         = D3D11_BLEND_ONE;
	cbd.RenderTarget[0].DestBlendAlpha        = D3D11_BLEND_INV_SRC_ALPHA;
	cbd.RenderTarget[0].BlendOpAlpha          = D3D11_BLEND_OP_ADD;
	cbd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
	m_dev->CreateBlendState(&cbd, &m_cursorBlend);

	D3D11_BLEND_DESC hbd{};
	hbd.RenderTarget[0].BlendEnable           = TRUE;
	hbd.RenderTarget[0].SrcBlend              = D3D11_BLEND_ONE;
	hbd.RenderTarget[0].DestBlend             = D3D11_BLEND_INV_SRC_ALPHA;
	hbd.RenderTarget[0].BlendOp               = D3D11_BLEND_OP_ADD;
	hbd.RenderTarget[0].SrcBlendAlpha         = D3D11_BLEND_ONE;
	hbd.RenderTarget[0].DestBlendAlpha        = D3D11_BLEND_INV_SRC_ALPHA;
	hbd.RenderTarget[0].BlendOpAlpha          = D3D11_BLEND_OP_ADD;
	hbd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
	m_dev->CreateBlendState(&hbd, &m_hudCompBlend);

	D3D11_BLEND_DESC cfbd{};
	cfbd.RenderTarget[0].BlendEnable           = TRUE;
	cfbd.RenderTarget[0].SrcBlend              = D3D11_BLEND_DEST_COLOR;
	cfbd.RenderTarget[0].DestBlend             = D3D11_BLEND_ONE;
	cfbd.RenderTarget[0].BlendOp               = D3D11_BLEND_OP_ADD;
	cfbd.RenderTarget[0].SrcBlendAlpha         = D3D11_BLEND_ZERO;
	cfbd.RenderTarget[0].DestBlendAlpha        = D3D11_BLEND_ONE;
	cfbd.RenderTarget[0].BlendOpAlpha          = D3D11_BLEND_OP_ADD;
	cfbd.RenderTarget[0].RenderTargetWriteMask =
		D3D11_COLOR_WRITE_ENABLE_RED | D3D11_COLOR_WRITE_ENABLE_GREEN | D3D11_COLOR_WRITE_ENABLE_BLUE;
	m_dev->CreateBlendState(&cfbd, &m_cfFoldBlend);

	D3D11_DEPTH_STENCIL_DESC dsd{};
	m_dev->CreateDepthStencilState(&dsd, &m_blitDs);
	dsd.DepthEnable    = TRUE;
	dsd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
	dsd.DepthFunc      = D3D11_COMPARISON_ALWAYS;
	m_dev->CreateDepthStencilState(&dsd, &m_clearDsZ);
	dsd.StencilEnable    = TRUE;
	dsd.StencilReadMask  = 0xFFu;
	dsd.StencilWriteMask = 0xFFu;
	dsd.FrontFace.StencilFunc        = D3D11_COMPARISON_ALWAYS;
	dsd.FrontFace.StencilFailOp      = D3D11_STENCIL_OP_REPLACE;
	dsd.FrontFace.StencilDepthFailOp = D3D11_STENCIL_OP_REPLACE;
	dsd.FrontFace.StencilPassOp      = D3D11_STENCIL_OP_REPLACE;
	dsd.BackFace                     = dsd.FrontFace;
	m_dev->CreateDepthStencilState(&dsd, &m_clearDsZS);
	dsd.DepthEnable    = FALSE;
	dsd.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
	m_dev->CreateDepthStencilState(&dsd, &m_clearDsS);

	D3D11_RASTERIZER_DESC rd{};
	rd.FillMode        = D3D11_FILL_SOLID;
	rd.CullMode        = D3D11_CULL_NONE;
	rd.DepthClipEnable = FALSE;
	m_dev->CreateRasterizerState(&rd, &m_blitRast);
	{ // 1x1 (0,0,0,1) SRV matching D3D9 unbound-sampler semantics for custom pixel shaders.
		const uint32_t px = 0xFF000000u; D3D11_SUBRESOURCE_DATA sd1{ &px, 4u, 4u };
		D3D11_TEXTURE2D_DESC td{ 1u, 1u, 1u, 1u, DXGI_FORMAT_R8G8B8A8_UNORM, { 1u, 0u }, D3D11_USAGE_IMMUTABLE, D3D11_BIND_SHADER_RESOURCE, 0u, 0u };
		ID3D11Texture2D *ut = nullptr; if (SUCCEEDED(m_dev->CreateTexture2D(&td, &sd1, &ut)) && ut) { m_dev->CreateShaderResourceView(ut, nullptr, &m_unboundTexSrv); ut->Release(); }
	}

	ResetDefaultState();
	// On virtual WDDM GPUs (Parallels/VMware) and Apple Metal (DXMT), use safe 2-slot D3D11_USAGE_DEFAULT SRV rings;
	// on Wine's legacy OpenGL wined3d.dll (when D3DMetal falls back for 32-bit), skip RetainedGpu (wined3d corrupts raw ByteAddressBuffer pulls).
	const bool isLowEndIgpu = !m_isDiscreteGpu && (adVramMb > 0u && adVramMb < 512u); if (isLowEndIgpu) m_anisoTier = 0u;
	m_retainedReady = !IsD3d11UsingWineD3d() && m_retained.Init(m_dev, m_ctx, m_isVirtualGpu || m_isAppleMetal, isLowEndIgpu);
	if (m_retainedReady) m_retained.SetMipGenPipeline(m_shaders.vsBlit, m_shaders.psBlit, m_blitPointSmp, m_blitBlend, m_blitDs, m_blitRast); m_worldText.Init(m_dev, m_isVirtualGpu || m_isAppleMetal);
	m_hbao.Init(m_dev);
	m_world2d.Init(m_dev);
	InitGpuProfiler();
	InitReplayCl();
	m_dynBufStats.reserve(32);
	m_upCache.reserve(64);
	m_dynPrimCache.reserve(128);
	m_simBatchCpu.reserve(256u * 1024u);
	m_cbReplayCache.reserve(4096);
	LogInfo("D3D11Executor ready (RetainedGpu=%d, CbRing=%d, ReplayCL=%d, VirtGpu=%d)",
	        m_retainedReady ? 1 : 0, (m_ctx1 && m_cbRing) ? (m_cbRingCpuShadow ? 2 : 1) : 0, m_driverCmdLists ? 1 : 0, m_isVirtualGpu ? 1 : 0);
	return true;
}

D3D11Executor::MainTargetInfo D3D11Executor::AnalyzeMainTarget(const FrameCmdBuffer &buf,
                                                                 ID3D11RenderTargetView *mainRtv,
                                                                 ID3D11Resource *mainColorRes,
                                                                 bool populateSkipVbs)
{
	MainTargetInfo info{};
	if (!mainRtv) return info;
	const uint8_t *cmdStart = buf.CmdData();
	const uint8_t *p        = cmdStart;
	const uint8_t *end      = p + buf.CmdBytes();
	bool scanOnMain      = false;
	bool decidedFirst    = false;
	bool sawMainZClear   = false;
	bool sawOpaqueSkybox = false;
	const bool useSimPod   = (m_replayedSinceSim && m_hasSimPod);
	const uint32_t *initRs = useSimPod ? m_simEndPod.rs : m_rs;
	const auto &initTss    = useSimPod ? m_simEndPod.tss : m_tss;
	bool scanZEnable = (initRs[D3DRS_ZENABLE] != 0u), scanZWrite = (initRs[D3DRS_ZWRITEENABLE] != 0u);
	uint32_t scanZFunc = initRs[D3DRS_ZFUNC], scanSrcBlend = initRs[D3DRS_SRCBLEND], scanDestBlend = initRs[D3DRS_DESTBLEND], scanBlendOp = initRs[D3DRS_BLENDOP];
	bool scanStencilEn = (initRs[D3DRS_STENCILENABLE] != 0u), scanAlphaBlend = (initRs[D3DRS_ALPHABLENDENABLE] != 0u), scanAlphaTest = (initRs[D3DRS_ALPHATESTENABLE] != 0u);
	uint32_t scanAlphaFunc = initRs[D3DRS_ALPHAFUNC], scanAlphaRef = initRs[D3DRS_ALPHAREF], scanCwe = initRs[D3DRS_COLORWRITEENABLE] & 0xFu;
	bool scanScissorEn = (initRs[D3DRS_SCISSORTESTENABLE] != 0u), scanSpecEn = (initRs[D3DRS_SPECULARENABLE] != 0u);
	uint32_t scanTss0Cop = initTss[0][D3DTSS_COLOROP], scanTss0Ca1 = initTss[0][D3DTSS_COLORARG1], scanTss0Ca2 = initTss[0][D3DTSS_COLORARG2];
	uint32_t scanTss0Aop = initTss[0][D3DTSS_ALPHAOP], scanTss0Aa1 = initTss[0][D3DTSS_ALPHAARG1], scanTss0Aa2 = initTss[0][D3DTSS_ALPHAARG2];
	uint32_t scanTss0Tci = initTss[0][D3DTSS_TEXCOORDINDEX], scanTss0Ttf = initTss[0][D3DTSS_TEXTURETRANSFORMFLAGS], scanTss1Cop = initTss[1][D3DTSS_COLOROP];
	DWORD scanFvf = useSimPod ? m_simEndPod.fvf : m_fvf;
	D3DMATRIX scanProj = useSimPod ? m_simEndPod.proj : m_proj, scanView = useSimPod ? m_simEndPod.view : m_view;
	D3DVIEWPORT9 scanVp = m_vp; uint32_t scanRtW = m_curRtW, scanRtH = m_curRtH;
	D11VertexShader9 *scanVs = m_vs; D11PixelShader9 *scanPs = m_ps;
	uint32_t scanRadarMode = 0u, scanPassMotionId = 0u, msaa2dCand = UINT32_MAX;
	const CmdWorld2DAnchors *w2dCmd = nullptr;
	uint32_t mainW = 0u, mainH = 0u;
	if (mainColorRes) {
		ID3D11Texture2D *mt = nullptr;
		if (SUCCEEDED(mainColorRes->QueryInterface(IID_PPV_ARGS(&mt))) && mt) {
			D3D11_TEXTURE2D_DESC td{}; mt->GetDesc(&td); mt->Release();
			mainW = td.Width; mainH = td.Height;
			info.mainIsMsaa = (td.SampleDesc.Count > 1u && td.Format == DXGI_FORMAT_B8G8R8A8_UNORM && td.MipLevels == 1u && td.ArraySize == 1u);
		}
	}
	auto isPersp3d = [](const D3DMATRIX &m) { return fabsf(m._34) > 0.5f && fabsf(m._44) < 0.5f; };
	auto isOrtho2d = [](const D3DMATRIX &m) { return fabsf(m._34) < 0.5f && fabsf(m._44) > 0.5f; };
	auto isIdentMat = [](const D3DMATRIX &m) {
		return fabsf(m._11 - 1.0f) < 1e-4f && fabsf(m._22 - 1.0f) < 1e-4f && fabsf(m._33 - 1.0f) < 1e-4f &&
		       fabsf(m._44 - 1.0f) < 1e-4f && fabsf(m._41) < 1e-4f && fabsf(m._42) < 1e-4f && fabsf(m._43) < 1e-4f;
	};

	struct ScanVb {
		ID3D11Buffer *buf              = nullptr;
		uint32_t      uploads          = 0, discards = 0, mainDraws = 0, offDraws = 0;
		uint32_t      lastArenaOff     = FrameCmdBuffer::kInvalidArenaOff;
		uint32_t      lastDstOff       = 0, lastSize = 0;
		bool          isDynamic        = false, firstNoOverwrite = false, eligible = true;
	};
	static thread_local std::vector<ScanVb> scanVbs;
	scanVbs.clear();
	auto findScanVb = [&](ID3D11Buffer *b, bool add) -> ScanVb * {
		for (auto &sv : scanVbs)
			if (sv.buf == b) return &sv;
		if (add && scanVbs.size() < 2048u) {
			scanVbs.push_back({ b, 0u, 0u, 0u, 0u, FrameCmdBuffer::kInvalidArenaOff, 0u, 0u, false, false, true });
			return &scanVbs.back();
		}
		return nullptr;
	};
	ID3D11Buffer   *scanStr0    = nullptr;
	D11VertexDecl9 *scanDecl    = nullptr;
	ID3D11Buffer   *scanIb      = m_ib;
	DXGI_FORMAT     scanIbFmt   = m_ibFmt;
	uint32_t        scanOff0    = 0;
	uint32_t        scanStride0 = 0;
	struct OffRtTrack { ID3D11RenderTargetView *rtv = nullptr; uint32_t w = 0u, h = 0u; uint8_t phase = 0u; bool reused = false; };
	OffRtTrack offTracks[32]{}; uint32_t offTrackCnt = 0u; bool offOverflow = false;
	auto markOffWrite = [&](ID3D11RenderTargetView *rtv, uint32_t w, uint32_t h) {
		if (!rtv) return;
		for (uint32_t i = 0; i < offTrackCnt; ++i) {
			if (offTracks[i].rtv == rtv) {
				if (offTracks[i].phase == 2u) { info.reusesOffscreenRt = true; offTracks[i].reused = true; offTracks[i].phase = 1u; offTracks[i].w = w; offTracks[i].h = h; }
				return;
			}
		}
		if (offTrackCnt < 32u) offTracks[offTrackCnt++] = { rtv, w, h, 1u, false };
		else { info.reusesOffscreenRt = true; offOverflow = true; }
	};
	ID3D11Resource *scanTexRes[8]; memcpy(scanTexRes, m_texRes, sizeof(scanTexRes));
	struct ScanStretch {
		uint32_t cmdOff = 0, srcW = 0, srcH = 0, dstW = 0, dstH = 0, cfQuadOffs[2] = {}, cfQuadCount = 0;
		ID3D11Texture2D *srcTex = nullptr, *dstTex = nullptr;
		float cfKRgb[3] = {};
		bool scaled = false, live = false, liveAny = false, fromMain = false, dstOpaqueAlpha = false;
		bool cfEligible = false, cfRejected = false, cfClosed = false, cfSawMainWrite = false, cfInShaderOk = false;
	};
	ScanStretch scanStretches[16]{}; uint32_t scanStretchCnt = 0, openCfCount = 0;
	bool stretchOverflow = false, cfShaderEligibleSoFar = true;
	const char *cfShaderRejectReason = nullptr;
	auto checkCfDraw = [&]() {
		if (!scanOnMain || !cfShaderEligibleSoFar) return;
		if ((scanPs && scanPs->Compiled().ps) || !IsCfLinearBlend(scanAlphaBlend, scanSrcBlend, scanDestBlend, scanBlendOp)) {
			cfShaderEligibleSoFar = false;
			cfShaderRejectReason  = (scanPs && scanPs->Compiled().ps) ? "customPs" : "nonLinearBlend";
		}
	};
	auto markBoundStretchLive = [&]() {
		for (int s = 0; s < 8; ++s) {
			if (!scanTexRes[s]) continue;
			if (scanOnMain && mainColorRes && scanTexRes[s] == mainColorRes) info.replayBindsMainAsSrv = true;
			for (int j = static_cast<int>(scanStretchCnt) - 1; j >= 0; --j) {
				if (scanStretches[j].dstTex == scanTexRes[s]) { scanStretches[j].liveAny = true; if (scanOnMain) scanStretches[j].live = true; break; }
			}
		}
	};
	auto rejectCfUsingBoundTex = [&]() {
		if (openCfCount == 0u) return;
		for (int s = 0; s < 8; ++s) {
			if (!scanTexRes[s]) continue;
			for (int j = static_cast<int>(scanStretchCnt) - 1; j >= 0; --j) {
				if (scanStretches[j].dstTex == scanTexRes[s]) {
					if (scanStretches[j].cfEligible && !scanStretches[j].cfClosed && !scanStretches[j].cfRejected) {
						scanStretches[j].cfRejected = true;
						--openCfCount;
					}
					break;
				}
			}
		}
	};
	auto noteMainWriteForCf = [&]() {
		if (openCfCount == 0u) return;
		for (uint32_t j = 0; j < scanStretchCnt; ++j) {
			if (scanStretches[j].cfEligible && !scanStretches[j].cfClosed)
				scanStretches[j].cfSawMainWrite = true;
		}
	};

	HudCacheSpan hudSpans[16]{};
	uint32_t     hudSpanCnt       = 0;
	HudCacheSpan curHud{};
	uint32_t     lastActiveCmdOff = 0; bool aoWorldLocked = false, scanFogEn = false; float scanFogEnd = 0.0f;
	auto isFullMainVp = [&]() -> bool {
		return scanVp.X == 0u && scanVp.Y == 0u && scanVp.Width == scanRtW && scanVp.Height == scanRtH &&
		       fabsf(scanVp.MinZ) < 1e-4f && fabsf(scanVp.MaxZ - 1.0f) < 1e-4f;
	};
	auto markPass3dAo = [&](uint32_t cOff) {
		if (!scanOnMain) return;
		const bool scanIsRhw = scanDecl ? scanDecl->HasPositionT() : ((scanFvf & D3DFVF_POSITION_MASK) == D3DFVF_XYZRHW);
		if (scanIsRhw) { if (info.has3dAoWorld && scanZEnable && scanZWrite) aoWorldLocked = true; return; }
		if (aoWorldLocked || !scanZEnable || !scanZWrite || scanZFunc == D3DCMP_ALWAYS) return;
		if (scanAlphaBlend && !(scanAlphaTest && scanAlphaRef >= 32u)) return;
		if (!isPersp3d(scanProj) || isIdentMat(scanView)) return;
		if (!isFullMainVp()) { if (info.has3dAoWorld) aoWorldLocked = true; return; }
		info.has3dAoWorld = true; info.last3dAoCmdOff = cOff; info.last3dProj = scanProj;
		if (scanFogEn && scanFogEnd > 5.0f) info.last3dFogEnd = scanFogEnd;
	};
	auto flushHudSpan = [&](bool allowTail = false) {
		const uint32_t minDc = allowTail ? 4u : 8u;
		if (curHud.drawCount >= minDc && hudSpanCnt < 16u)
			hudSpans[hudSpanCnt++] = curHud;
		curHud = HudCacheSpan{};
	};
	auto isHudDrawEligible = [&]() -> bool {
		if (!scanOnMain || scanRadarMode != 0u || scanPassMotionId != 0u) return false;
		const bool zOff = !scanZEnable || (!scanZWrite && scanZFunc == D3DCMP_ALWAYS);
		if (!zOff || scanStencilEn) return false;
		const bool isRhw = scanDecl ? scanDecl->HasPositionT() : ((scanFvf & D3DFVF_POSITION_MASK) == D3DFVF_XYZRHW);
		if ((!isRhw && scanVs && scanVs->Compiled().vs) || (scanPs && scanPs->Compiled().ps)) return false;
		if (!isRhw && !isOrtho2d(scanProj)) return false;
		if (scanCwe != 0xFu && scanCwe != 0x7u) return false;
		bool blendOk = !scanAlphaBlend;
		if (!blendOk && scanBlendOp == D3DBLENDOP_ADD) {
			if ((scanSrcBlend == D3DBLEND_SRCALPHA && (scanDestBlend == D3DBLEND_INVSRCALPHA || scanDestBlend == D3DBLEND_ONE)) ||
			    scanSrcBlend == D3DBLEND_BOTHSRCALPHA ||
			    (scanSrcBlend == D3DBLEND_ONE && (scanDestBlend == D3DBLEND_INVSRCALPHA || scanDestBlend == D3DBLEND_ZERO || scanDestBlend == D3DBLEND_ONE))) {
				blendOk = true;
			}
		}
		if (!blendOk) return false;
		for (int s = 0; s < 4; ++s) {
			if (!scanTexRes[s]) continue;
			if (mainColorRes && scanTexRes[s] == mainColorRes) return false;
			for (uint32_t j = 0; j < scanStretchCnt; ++j) {
				if (scanStretches[j].fromMain && scanStretches[j].dstTex == scanTexRes[s])
					return false;
			}
		}
		return true;
	};
	auto recordHudDraw = [&](uint32_t cOff, uint32_t cSize, bool eligible) {
		if (eligible) {
			if (curHud.drawCount == 0u) curHud.firstCmdOff = cOff;
			curHud.endCmdOff = cOff + cSize; ++curHud.drawCount;
		} else { flushHudSpan(); }
	};
	uint32_t lastMsaaBarrierOff = 0u;
	bool     sawMain3d = false;
	auto resetMsaa2d = [&](uint32_t cOff) { msaa2dCand = UINT32_MAX; if (cOff > lastMsaaBarrierOff) lastMsaaBarrierOff = cOff; };
	auto noteMsaa2dDraw = [&](uint32_t cOff, bool force2d, bool flatRhw2d) {
		if (!scanOnMain) return;
		if (mainColorRes) { for (int s = 0; s < 8; ++s) if (scanTexRes[s] == mainColorRes) { resetMsaa2d(cOff); return; } }
		if (force2d) { if (msaa2dCand == UINT32_MAX) msaa2dCand = cOff; return; }
		const bool isRhw = scanDecl ? scanDecl->HasPositionT() : ((scanFvf & D3DFVF_POSITION_MASK) == D3DFVF_XYZRHW);
		const bool persp = !isRhw && isPersp3d(scanProj);
		if (persp) sawMain3d = true;
		const bool zOff  = !scanZEnable || (!scanZWrite && scanZFunc == D3DCMP_ALWAYS);
		const bool rhw2d = isRhw && !scanStencilEn && scanRadarMode == 0u && (zOff || (flatRhw2d && !(scanZEnable && scanZWrite && scanZFunc == D3DCMP_ALWAYS)));
		if (rhw2d || (zOff && !scanStencilEn && !persp && scanRadarMode == 0u)) { if (msaa2dCand == UINT32_MAX) msaa2dCand = cOff; }
		else resetMsaa2d(cOff);
	};

	while (p + sizeof(CmdHeader) <= end) {
		const auto *hdr = reinterpret_cast<const CmdHeader *>(p);
		if (hdr->size < sizeof(CmdHeader) || p + hdr->size > end)
			break;
		const void *pay = hdr + 1;
		const uint32_t cmdOff = static_cast<uint32_t>(p - cmdStart);
		switch (hdr->op) {
		case CmdOp::ResetState:
			flushHudSpan(); lastActiveCmdOff = cmdOff;
			scanZEnable = true; scanZWrite = true; scanZFunc = D3DCMP_LESSEQUAL; scanStencilEn = false; scanAlphaBlend = false;
			scanSrcBlend = D3DBLEND_ONE; scanDestBlend = D3DBLEND_ZERO; scanBlendOp = D3DBLENDOP_ADD;
			scanAlphaTest = false; scanAlphaFunc = D3DCMP_ALWAYS; scanAlphaRef = 0u;
			scanCwe = 0xFu; scanScissorEn = false; scanSpecEn = false;
			scanTss0Cop = D3DTOP_MODULATE; scanTss0Ca1 = D3DTA_TEXTURE; scanTss0Ca2 = D3DTA_CURRENT;
			scanTss0Aop = D3DTOP_SELECTARG1; scanTss0Aa1 = D3DTA_TEXTURE; scanTss0Aa2 = D3DTA_CURRENT;
			scanTss0Tci = 0u; scanTss0Ttf = 0u; scanTss1Cop = D3DTOP_DISABLE;
			scanFvf = 0u; scanDecl = nullptr; scanVs = nullptr; scanPs = nullptr;
			scanStr0 = nullptr; scanIb = nullptr; scanOff0 = 0u; scanStride0 = 0u;
			memset(scanTexRes, 0, sizeof(scanTexRes));
			memset(&scanProj, 0, sizeof(scanProj)); scanProj._11 = scanProj._22 = scanProj._33 = scanProj._44 = 1.0f;
			scanView = scanProj;
			break;
		case CmdOp::SyncPodState: {
			const auto &c = *static_cast<const CmdSyncPodState *>(pay);
			if (const auto *snap = reinterpret_cast<const PodExecState *>(buf.ArenaPtr(c.arenaOff))) {
				scanZEnable = (snap->rs[D3DRS_ZENABLE] != 0u); scanZWrite = (snap->rs[D3DRS_ZWRITEENABLE] != 0u);
				scanZFunc = snap->rs[D3DRS_ZFUNC]; scanStencilEn = (snap->rs[D3DRS_STENCILENABLE] != 0u);
				scanAlphaBlend = (snap->rs[D3DRS_ALPHABLENDENABLE] != 0u); scanSrcBlend = snap->rs[D3DRS_SRCBLEND];
				scanDestBlend = snap->rs[D3DRS_DESTBLEND]; scanBlendOp = snap->rs[D3DRS_BLENDOP];
				scanAlphaTest = (snap->rs[D3DRS_ALPHATESTENABLE] != 0u); scanAlphaFunc = snap->rs[D3DRS_ALPHAFUNC];
				scanAlphaRef = snap->rs[D3DRS_ALPHAREF]; scanCwe = snap->rs[D3DRS_COLORWRITEENABLE] & 0xFu;
				scanScissorEn = (snap->rs[D3DRS_SCISSORTESTENABLE] != 0u); scanSpecEn = (snap->rs[D3DRS_SPECULARENABLE] != 0u);
				scanTss0Cop = snap->tss[0][D3DTSS_COLOROP]; scanTss0Ca1 = snap->tss[0][D3DTSS_COLORARG1];
				scanTss0Ca2 = snap->tss[0][D3DTSS_COLORARG2]; scanTss0Aop = snap->tss[0][D3DTSS_ALPHAOP];
				scanTss0Aa1 = snap->tss[0][D3DTSS_ALPHAARG1]; scanTss0Aa2 = snap->tss[0][D3DTSS_ALPHAARG2];
				scanTss0Tci = snap->tss[0][D3DTSS_TEXCOORDINDEX]; scanTss0Ttf = snap->tss[0][D3DTSS_TEXTURETRANSFORMFLAGS];
				scanTss1Cop = snap->tss[1][D3DTSS_COLOROP]; scanFvf = snap->fvf;
				scanProj = snap->proj; scanView = snap->view;
				scanFogEn = (snap->rs[D3DRS_FOGENABLE] != 0u); memcpy(&scanFogEnd, &snap->rs[D3DRS_FOGEND], 4);
			}
			break;
		}
		case CmdOp::SetRS: {
			const auto &c = *static_cast<const CmdSetU32 *>(pay);
			switch (c.index) {
			case D3DRS_ZENABLE:           scanZEnable    = (c.value != 0u); break;
			case D3DRS_ZWRITEENABLE:      scanZWrite     = (c.value != 0u); break;
			case D3DRS_ZFUNC:             scanZFunc      = c.value; break;
			case D3DRS_STENCILENABLE:     scanStencilEn  = (c.value != 0u); break;
			case D3DRS_ALPHABLENDENABLE:  scanAlphaBlend = (c.value != 0u); break;
			case D3DRS_SRCBLEND:          scanSrcBlend   = c.value; break;
			case D3DRS_DESTBLEND:         scanDestBlend  = c.value; break;
			case D3DRS_BLENDOP:           scanBlendOp    = c.value; break;
			case D3DRS_ALPHATESTENABLE:   scanAlphaTest  = (c.value != 0u); break;
			case D3DRS_ALPHAFUNC:         scanAlphaFunc  = c.value; break;
			case D3DRS_ALPHAREF:          scanAlphaRef   = c.value; break;
			case D3DRS_COLORWRITEENABLE:  scanCwe        = c.value & 0xFu; break;
			case D3DRS_SCISSORTESTENABLE: scanScissorEn  = (c.value != 0u); break;
			case D3DRS_SPECULARENABLE:    scanSpecEn     = (c.value != 0u); break;
			case D3DRS_FOGENABLE:         scanFogEn      = (c.value != 0u); break;
			case D3DRS_FOGEND:            memcpy(&scanFogEnd, &c.value, 4); break;
			default: break;
			}
			break;
		}
		case CmdOp::SetTSS: {
			const auto &c = *static_cast<const CmdSetStageU32 *>(pay);
			if (c.stage == 0u) {
				if (c.type == D3DTSS_COLOROP)                   scanTss0Cop = c.value;
				else if (c.type == D3DTSS_COLORARG1)            scanTss0Ca1 = c.value;
				else if (c.type == D3DTSS_COLORARG2)            scanTss0Ca2 = c.value;
				else if (c.type == D3DTSS_ALPHAOP)              scanTss0Aop = c.value;
				else if (c.type == D3DTSS_ALPHAARG1)            scanTss0Aa1 = c.value;
				else if (c.type == D3DTSS_ALPHAARG2)            scanTss0Aa2 = c.value;
				else if (c.type == D3DTSS_TEXCOORDINDEX)        scanTss0Tci = c.value;
				else if (c.type == D3DTSS_TEXTURETRANSFORMFLAGS) scanTss0Ttf = c.value;
			} else if (c.stage == 1u && c.type == D3DTSS_COLOROP) {
				scanTss1Cop = c.value;
			}
			break;
		}
		case CmdOp::SetViewport: scanVp = static_cast<const CmdSetViewport *>(pay)->vp; break;
		case CmdOp::SetVS:       scanVs = static_cast<const CmdSetVS *>(pay)->vs; break;
		case CmdOp::SetPS:       scanPs = static_cast<const CmdSetPS *>(pay)->ps; break;
		case CmdOp::SetRadarTransform: {
			const uint32_t rm = static_cast<const CmdSetRadarTransform *>(pay)->mode;
			if (rm < 0x10u) {
				scanRadarMode = rm;
				if (scanRadarMode != 0u) flushHudSpan();
			}
			break;
		}
		case CmdOp::SetPassthroughMotion: scanPassMotionId = static_cast<const CmdSetPassthroughMotion *>(pay)->motionId; break;
		case CmdOp::World2DAnchors: w2dCmd = static_cast<const CmdWorld2DAnchors *>(pay); break;
		case CmdOp::SetTransform: {
			const auto &c = *static_cast<const CmdSetTransform *>(pay);
			if (c.state == D3DTS_PROJECTION) scanProj = c.mat;
			if (c.state == D3DTS_VIEW)       scanView = c.mat;
			break;
		}
		case CmdOp::UploadBuffer: {
			const auto &c = *static_cast<const CmdUploadBuffer *>(pay);
			if (c.buf) if (ScanVb *sv = findScanVb(c.buf, true)) {
				sv->lastArenaOff = c.arenaOff; sv->lastDstOff = c.dstOff; sv->lastSize = c.size;
				++sv->uploads;
				if (c.isDynamic) { sv->isDynamic = true; if (c.discard) ++sv->discards; else if (sv->discards == 0u) sv->firstNoOverwrite = true; }
				else sv->eligible = false;
			}
			break;
		}
		case CmdOp::SetStream: {
			const auto &c = *static_cast<const CmdSetStream *>(pay);
			if (c.stream == 0u) { scanStr0 = c.buf; scanOff0 = c.offset; scanStride0 = c.stride; }
			else if (c.buf) { if (ScanVb *sv = findScanVb(c.buf, true)) sv->eligible = false; }
			break;
		}
		case CmdOp::SetIndices: {
			const auto &c = *static_cast<const CmdSetIndices *>(pay);
			scanIb = c.buf; scanIbFmt = c.fmt;
			break;
		}
		case CmdOp::SetVDecl: scanDecl = static_cast<const CmdSetVDecl *>(pay)->decl; scanFvf = scanDecl ? scanDecl->Fvf() : 0u; break;
		case CmdOp::SetFvf:   scanFvf = static_cast<const CmdSetU32 *>(pay)->value; scanDecl = nullptr; break;
		case CmdOp::SetTargets: {
			flushHudSpan(); lastActiveCmdOff = cmdOff;
			const auto &c = *static_cast<const CmdSetTargets *>(pay);
			scanOnMain = (c.rtv == mainRtv);
			scanRtW = c.rtW; scanRtH = c.rtH;
			if (!scanOnMain) noteMainWriteForCf();
			if (mainRtv && c.rtv) {
				if (!scanOnMain) markOffWrite(c.rtv, c.rtW, c.rtH);
				else for (uint32_t oi = 0; oi < offTrackCnt; ++oi) if (offTracks[oi].phase == 1u) offTracks[oi].phase = 2u;
			}
			break;
		}
		case CmdOp::SetTexture: {
			const auto &c = *static_cast<const CmdSetTexture *>(pay);
			if (c.stage < 8u) scanTexRes[c.stage] = c.res;
			if (mainColorRes && c.res == mainColorRes) { info.bindsMainAsSrv = true; resetMsaa2d(cmdOff); }
			break;
		}
		case CmdOp::Clear: {
			flushHudSpan(); lastActiveCmdOff = cmdOff;
			const auto &c = *static_cast<const CmdClear *>(pay);
			const bool targetsMain = c.rtv ? (c.rtv == mainRtv) : scanOnMain;
			if (targetsMain) {
				resetMsaa2d(cmdOff); noteMainWriteForCf();
				if (info.has3dAoWorld && (c.flags & D3DCLEAR_ZBUFFER) != 0u) aoWorldLocked = true;
			}
			if (!decidedFirst && targetsMain && !c.hasRect) {
				if ((c.flags & D3DCLEAR_TARGET) != 0) {
					info.clearsColorFirst    = true;
					info.overwritesMainFirst = true;
					decidedFirst = true;
				} else if ((c.flags & D3DCLEAR_ZBUFFER) != 0) {
					sawMainZClear = true;
				}
			}
			break;
		}
		case CmdOp::StretchRect: {
			flushHudSpan(); lastActiveCmdOff = cmdOff;
			const auto &c = *static_cast<const CmdStretchRect *>(pay);
			const LONG sw = c.hasSrcRect ? (c.srcRect.right - c.srcRect.left) : static_cast<LONG>(c.srcW);
			const LONG sh = c.hasSrcRect ? (c.srcRect.bottom - c.srcRect.top) : static_cast<LONG>(c.srcH);
			const LONG dw = c.hasDstRect ? (c.dstRect.right - c.dstRect.left) : static_cast<LONG>(c.dstW);
			const LONG dh = c.hasDstRect ? (c.dstRect.bottom - c.dstRect.top) : static_cast<LONG>(c.dstH);
			const bool isScaled = (sw != dw || sh != dh || c.forceBlit != 0u);
			bool fm = (mainColorRes != nullptr && c.srcTex == mainColorRes);
			if (fm || (mainColorRes && c.dstTex == mainColorRes)) resetMsaa2d(cmdOff);
			if (fm && info.has3dAoWorld) aoWorldLocked = true;
			for (uint32_t j = 0; j < scanStretchCnt; ++j) {
				auto &prev = scanStretches[j];
				if (prev.fromMain && prev.dstTex == c.srcTex) fm = true;
				if (prev.cfEligible && !prev.cfClosed) {
					const bool wasOpen = !prev.cfRejected;
					if (c.srcTex == prev.dstTex) prev.cfRejected = true;
					if (c.dstTex == prev.dstTex) prev.cfClosed = true;
					if (wasOpen && (prev.cfRejected || prev.cfClosed)) --openCfCount;
				}
			}
			if (mainColorRes && c.dstTex == mainColorRes) {
				info.bindsMainAsSrv = true; info.replayBindsMainAsSrv = true;
				cfShaderEligibleSoFar = false; noteMainWriteForCf();
				if (!decidedFirst) decidedFirst = true;
			}
			bool dstOpaqueAlpha = false;
			if (mainColorRes && c.srcTex == mainColorRes && c.dstTex) {
				D3D11_TEXTURE2D_DESC dd{};
				c.dstTex->GetDesc(&dd);
				dstOpaqueAlpha = (dd.Format == DXGI_FORMAT_B8G8R8X8_UNORM || dd.Format == DXGI_FORMAT_B8G8R8A8_UNORM);
			}
			const bool srcFull = !c.hasSrcRect || (c.srcRect.left == 0 && c.srcRect.top == 0 &&
			                                       c.srcRect.right == static_cast<LONG>(c.srcW) &&
			                                       c.srcRect.bottom == static_cast<LONG>(c.srcH));
			const bool dstAtOrigin = !c.hasDstRect || (c.dstRect.left == 0 && c.dstRect.top == 0 &&
			                                           c.dstRect.right == static_cast<LONG>(c.srcW) &&
			                                           c.dstRect.bottom == static_cast<LONG>(c.srcH));
			const bool exactFull = (mainColorRes != nullptr && c.srcTex == mainColorRes) &&
			                       c.srcSubres == 0u && c.dstSubres == 0u && c.srcW > 0u && c.srcH > 0u &&
			                       (sw == dw) && (sh == dh) &&
			                       (sw == static_cast<LONG>(c.srcW)) && (sh == static_cast<LONG>(c.srcH)) &&
			                       (c.dstW >= c.srcW) && (c.dstH >= c.srcH) &&
			                       srcFull && dstAtOrigin &&
			                       (c.hasDstRect || (c.dstW == c.srcW && c.dstH == c.srcH)) &&
			                       (!c.forceBlit || dstOpaqueAlpha);
			const bool cfElig = (exactFull && c.dstTex != nullptr && c.dstTex != mainColorRes);
			if (scanStretchCnt < 16u) {
				ScanStretch st{};
				st.cmdOff = cmdOff; st.srcTex = c.srcTex; st.dstTex = c.dstTex; st.srcW = c.srcW; st.srcH = c.srcH; st.dstW = c.dstW; st.dstH = c.dstH;
				st.scaled = isScaled; st.live = (c.dstTex == mainColorRes); st.fromMain = fm; st.dstOpaqueAlpha = dstOpaqueAlpha;
				st.cfEligible = cfElig; st.cfInShaderOk = cfShaderEligibleSoFar;
				if (cfElig) ++openCfCount;
				scanStretches[scanStretchCnt++] = st;
			} else {
				stretchOverflow = true;
				if (mainColorRes && c.srcTex == mainColorRes && isScaled) { info.bindsMainAsSrv = true; info.replayBindsMainAsSrv = true; }
			}
			break;
		}
		case CmdOp::RetainedIm3DBatch: {
			flushHudSpan(); lastActiveCmdOff = cmdOff;
			if (scanOnMain) { sawMain3d = true; resetMsaa2d(cmdOff); noteMainWriteForCf(); }
			if (!decidedFirst && scanOnMain) {
				const auto &c = *static_cast<const CmdRetainedIm3DBatch *>(pay);
				const auto *imDraws = reinterpret_cast<const Im3DDrawSubmit *>(buf.ArenaPtr(c.drawArenaOff));
				if (sawMainZClear && c.drawCount >= 1u && imDraws &&
				    imDraws[0].alphaBlend == 0u && imDraws[0].zEnable == 0u) {
					sawOpaqueSkybox = true;
				} else {
					decidedFirst = true;
				}
			}
			break;
		}
		case CmdOp::RetainedBatch: {
			flushHudSpan(); lastActiveCmdOff = cmdOff;
			const auto &c = *static_cast<const CmdRetainedBatch *>(pay);
			if (scanOnMain) {
				sawMain3d = true; resetMsaa2d(cmdOff); noteMainWriteForCf();
				if (!decidedFirst) {
					if (sawMainZClear && sawOpaqueSkybox)
						info.overwritesMainFirst = true;
					decidedFirst = true;
				}
				if (g_cfg.ambientOcclusion > 0u && !aoWorldLocked && c.itemCount > 0u && isPersp3d(c.env.proj) && isFullMainVp()) {
					const auto *items = buf.RetainedDrawsAt(c.itemArenaOff);
					bool hasOpaque = false;
					if (items) {
						for (uint32_t k = 0; k < c.itemCount; ++k)
							if (items[k].pass != RetainedPass::Transparent) { hasOpaque = true; break; }
					}
					if (hasOpaque) {
						info.has3dAoWorld = true; info.last3dAoCmdOff = cmdOff; info.last3dProj = c.env.proj;
						if (c.env.fogEnd > 5.0f && c.env.fogEnd > c.env.fogStart) info.last3dFogEnd = c.env.fogEnd;
					}
				}
			}
			break;
		}
		case CmdOp::DrawPrim: {
			lastActiveCmdOff = cmdOff; checkCfDraw(); rejectCfUsingBoundTex(); markBoundStretchLive();
			if (scanOnMain) noteMainWriteForCf();
			noteMsaa2dDraw(cmdOff, false, false);
			recordHudDraw(cmdOff, hdr->size, isHudDrawEligible());
			if (!decidedFirst && scanOnMain) {
				const auto &dp = *static_cast<const CmdDrawPrim *>(pay);
				const bool triPt = (dp.primType == D3DPT_TRIANGLELIST || dp.primType == D3DPT_TRIANGLESTRIP || dp.primType == D3DPT_TRIANGLEFAN);
				if (sawMainZClear && !scanZEnable && !scanZWrite && !scanAlphaBlend && !scanAlphaTest && triPt) sawOpaqueSkybox = true;
				else { if (sawMainZClear && sawOpaqueSkybox) info.overwritesMainFirst = true; decidedFirst = true; }
			}
			markPass3dAo(cmdOff);
			if (populateSkipVbs && scanStr0) {
				const auto &c = *static_cast<const CmdDrawPrim *>(pay);
				if (ScanVb *sv = findScanVb(scanStr0, false)) {
					const bool okPt = (c.primType == D3DPT_TRIANGLELIST) ||
					                  (c.primType == D3DPT_TRIANGLEFAN && c.primCount <= 64u);
					const uint32_t srcV = (c.primType == D3DPT_TRIANGLEFAN) ? (c.primCount + 2u) : (c.primCount * 3u);
					const uint32_t bOff = c.startVertex * scanStride0;
					const uint32_t bLen = srcV * scanStride0;
					const bool covered  = (bLen > 0u) && (bOff >= sv->lastDstOff) &&
					                      ((bOff - sv->lastDstOff) + bLen <= sv->lastSize);
					const bool onlyStream0 = !scanDecl || scanDecl->UsesOnlyStream0();
					if (scanOnMain) ++sv->mainDraws; else ++sv->offDraws;
					if (!(okPt && covered && onlyStream0 && scanOff0 == 0u && scanStride0 > 0u && scanOnMain))
						sv->eligible = false;
				}
			}
			break;
		}
		case CmdOp::DrawIndexed: {
			lastActiveCmdOff = cmdOff;
			const auto &c = *static_cast<const CmdDrawIndexed *>(pay);
			bool handledAsCfQuad = false;
			int cfStretchIdx = -1;
			if (openCfCount > 0u) {
				for (int j = static_cast<int>(scanStretchCnt) - 1; j >= 0; --j) {
					if (!scanStretches[j].cfEligible || scanStretches[j].cfClosed || scanStretches[j].cfRejected) continue;
					bool usesThis = false;
					for (int s = 0; s < 8; ++s) {
						if (scanTexRes[s] == scanStretches[j].dstTex) { usesThis = true; break; }
					}
					if (usesThis) { cfStretchIdx = j; break; }
				}
			}
			if (cfStretchIdx >= 0) {
				auto &st = scanStretches[cfStretchIdx];
				const bool ptOk = (c.primType == D3DPT_TRIANGLELIST || c.primType == D3DPT_TRIANGLESTRIP || c.primType == D3DPT_TRIANGLEFAN);
				uint32_t failMask = 0u;
				if (st.cfRejected || st.cfSawMainWrite || st.cfQuadCount >= 2u || !scanOnMain) failMask |= 0x001u;
				if (scanTexRes[0] != st.dstTex || scanRadarMode != 0u || scanPassMotionId != 0u) failMask |= 0x002u;
				const bool isRhwCf = scanDecl ? scanDecl->HasPositionT() : ((scanFvf & D3DFVF_POSITION_MASK) == D3DFVF_XYZRHW);
				if ((!isRhwCf && scanVs && scanVs->Compiled().vs) || (scanPs && scanPs->Compiled().ps)) failMask |= 0x004u;
				if (!ptOk || c.primCount != 2u) failMask |= 0x008u;
				if (scanFvf != 0x144u || scanStride0 != 28u || (scanDecl && !scanDecl->UsesOnlyStream0())) failMask |= 0x010u;
				if (scanZEnable || scanZWrite || scanStencilEn || scanScissorEn || scanSpecEn) failMask |= 0x020u;
				if (scanVp.X != 0u || scanVp.Y != 0u || scanVp.Width != st.srcW || scanVp.Height != st.srcH || scanRtW != st.srcW || scanRtH != st.srcH) failMask |= 0x040u;
				if (!scanAlphaBlend || (scanSrcBlend != D3DBLEND_SRCALPHA && scanSrcBlend != D3DBLEND_ONE) || scanDestBlend != D3DBLEND_ONE || scanBlendOp != D3DBLENDOP_ADD || (scanCwe & 0x7u) != 0x7u) failMask |= 0x080u;
				if (((scanTss1Cop & 0xFFu) > 1u && scanTexRes[1] != nullptr) || scanTss0Ttf != 0u || (scanTss0Tci & 0xFFFF0007u) != 0u) failMask |= 0x100u;
				for (int s = 1; s < 8; ++s) if (scanTexRes[s] == st.dstTex) { failMask |= 0x200u; break; }
				if (failMask == 0u) {
					const bool isRhw = scanDecl ? scanDecl->HasPositionT() : ((scanFvf & D3DFVF_POSITION_MASK) == D3DFVF_XYZRHW);
					auto isDiffOrCur = [](uint32_t a) { return a == D3DTA_DIFFUSE || a == D3DTA_CURRENT; };
					const uint32_t cop0 = scanTss0Cop & 0xFFu, aop0 = scanTss0Aop & 0xFFu;
					const bool cMod = (cop0 == D3DTOP_MODULATE) &&
						((scanTss0Ca1 == D3DTA_TEXTURE && isDiffOrCur(scanTss0Ca2)) || (scanTss0Ca2 == D3DTA_TEXTURE && isDiffOrCur(scanTss0Ca1)));
					const bool aOk = (!scanAlphaTest && scanSrcBlend == D3DBLEND_ONE) || (aop0 <= 1u) ||
						(aop0 == D3DTOP_SELECTARG1 && isDiffOrCur(scanTss0Aa1)) || (aop0 == D3DTOP_SELECTARG2 && isDiffOrCur(scanTss0Aa2)) ||
						(st.dstOpaqueAlpha && aop0 == D3DTOP_MODULATE &&
						 ((scanTss0Aa1 == D3DTA_TEXTURE && isDiffOrCur(scanTss0Aa2)) || (scanTss0Aa2 == D3DTA_TEXTURE && isDiffOrCur(scanTss0Aa1))));
					if (!isRhw || !cMod || !aOk) failMask |= 0x400u;
				}
				if (failMask == 0u && scanStr0 && scanIb) {
					const ScanVb *sv = findScanVb(scanStr0, false), *si = findScanVb(scanIb, false);
					uint32_t col = 0u, expIdx[6]{};
					const uint8_t *iPtr = si ? buf.ArenaPtr(si->lastArenaOff) : nullptr;
					uint32_t iAOff = si ? si->lastArenaOff : FrameCmdBuffer::kInvalidArenaOff;
					uint32_t iDOff = si ? si->lastDstOff : 0u, iSz = si ? si->lastSize : 0u, iStart = c.startIndex;
					DXGI_FORMAT iFmt = scanIbFmt;
					const uint32_t elemSz = (scanIbFmt == DXGI_FORMAT_R32_UINT) ? 4u : 2u;
					if (c.primType == D3DPT_TRIANGLEFAN && c.fanArenaOff != FrameCmdBuffer::kInvalidArenaOff && c.fanIdxBytes >= 6u * elemSz) {
						iPtr = buf.ArenaPtr(c.fanArenaOff); iAOff = c.fanArenaOff; iDOff = 0u; iSz = c.fanIdxBytes; iStart = 0u;
					} else if (c.primType != D3DPT_TRIANGLELIST && iPtr) {
						const uint32_t bOff = c.startIndex * elemSz, bLen = 4u * elemSz;
						if (bOff >= iDOff && (bOff - iDOff) + bLen <= iSz && static_cast<uint64_t>(iAOff) + (bOff - iDOff) + bLen <= buf.ArenaBytes()) {
							const uint8_t *ip = iPtr + (bOff - iDOff); uint32_t q[4]{};
							for (uint32_t k = 0; k < 4u; ++k) { if (elemSz == 2u) { uint16_t t = 0; memcpy(&t, ip + k * 2u, 2); q[k] = t; } else memcpy(&q[k], ip + k * 4u, 4); }
							expIdx[0] = q[0]; expIdx[1] = q[1]; expIdx[2] = q[2];
							expIdx[3] = (c.primType == D3DPT_TRIANGLESTRIP) ? q[1] : q[0];
							expIdx[4] = (c.primType == D3DPT_TRIANGLESTRIP) ? q[3] : q[2];
							expIdx[5] = (c.primType == D3DPT_TRIANGLESTRIP) ? q[2] : q[3];
							iPtr = reinterpret_cast<const uint8_t *>(expIdx); iAOff = 0u; iDOff = 0u; iSz = 24u; iFmt = DXGI_FORMAT_R32_UINT; iStart = 0u;
						}
					}
					if (sv && VerifyCfQuadVerts(buf, buf.ArenaPtr(sv->lastArenaOff), sv->lastArenaOff, sv->lastDstOff, sv->lastSize,
							scanOff0, c.baseVertex, iPtr, iAOff, iDOff, iSz, iFmt, iStart, st.srcW, st.srcH, st.dstW, st.dstH,
							scanAlphaTest, scanAlphaFunc, scanAlphaRef, col)) {
						const float sc = (scanSrcBlend == D3DBLEND_SRCALPHA) ? (static_cast<float>((col >> 24) & 0xFFu) / 255.0f) : 1.0f;
						st.cfQuadOffs[st.cfQuadCount++] = cmdOff;
						st.cfKRgb[0] += (static_cast<float>((col >> 16) & 0xFFu) / 255.0f) * sc;
						st.cfKRgb[1] += (static_cast<float>((col >>  8) & 0xFFu) / 255.0f) * sc;
						st.cfKRgb[2] += (static_cast<float>((col >>  0) & 0xFFu) / 255.0f) * sc;
						handledAsCfQuad = true;
					}
				}
				if (!handledAsCfQuad && !st.cfRejected) {
					st.cfRejected = true; --openCfCount;
					if (failMask != 0u) {
						static uint32_t s_cfFailLog = 0u;
						if (s_cfFailLog < 4u) {
							++s_cfFailLog;
							LogInfo("CfFold reject mask=0x%03X pt=%u pc=%u fvf=0x%X str=%u ab=%u sb=%u db=%u op=%u vp=%ux%u rt=%ux%u src=%ux%u",
							        failMask, static_cast<unsigned>(c.primType), c.primCount, static_cast<unsigned>(scanFvf), scanStride0,
							        scanAlphaBlend ? 1u : 0u, scanSrcBlend, scanDestBlend, scanBlendOp, scanVp.Width, scanVp.Height, scanRtW, scanRtH, st.srcW, st.srcH);
						}
					}
					if (IsDebugSessionActive()) DebugSessionRecordCfReject(buf.FrameSeq(), (failMask == 0u) ? "verifyVertsFail" : (st.cfSawMainWrite ? "sawMainWrite" : "stateMismatch"));
				}
			}
			if (!handledAsCfQuad) {
				checkCfDraw(); rejectCfUsingBoundTex(); markBoundStretchLive();
				if (scanOnMain) noteMainWriteForCf();
				noteMsaa2dDraw(cmdOff, false, false);
			} else if (scanOnMain) { resetMsaa2d(cmdOff); }
			recordHudDraw(cmdOff, hdr->size, !handledAsCfQuad && isHudDrawEligible());
			if (!decidedFirst && scanOnMain) {
				const bool triPt = (c.primType == D3DPT_TRIANGLELIST || c.primType == D3DPT_TRIANGLESTRIP || c.primType == D3DPT_TRIANGLEFAN);
				if (sawMainZClear && !scanZEnable && !scanZWrite && !scanAlphaBlend && !scanAlphaTest && triPt) sawOpaqueSkybox = true;
				else { if (sawMainZClear && sawOpaqueSkybox) info.overwritesMainFirst = true; decidedFirst = true; }
			}
			markPass3dAo(cmdOff);
			if (populateSkipVbs && !handledAsCfQuad) {
				const bool onlyStream0 = !scanDecl || scanDecl->UsesOnlyStream0();
				const bool okIdxPt = (c.primType != D3DPT_TRIANGLEFAN);
				if (scanStr0) {
					if (ScanVb *sv = findScanVb(scanStr0, false)) {
						if (scanOnMain) ++sv->mainDraws; else ++sv->offDraws;
						const int64_t loV = static_cast<int64_t>(c.baseVertex) + static_cast<int64_t>(c.minVertex);
						const uint64_t bOff = (loV >= 0) ? (static_cast<uint64_t>(loV) * scanStride0) : 0ull;
						const uint64_t bLen = static_cast<uint64_t>(c.numVertices) * scanStride0;
						if (!(okIdxPt && onlyStream0 && scanOff0 == 0u && scanStride0 > 0u && scanOnMain &&
						      loV >= 0 && c.numVertices > 0u && bLen > 0u && bLen <= 2u * 1024u * 1024u &&
						      bOff >= sv->lastDstOff && (bOff - sv->lastDstOff) + bLen <= sv->lastSize))
							sv->eligible = false;
					}
				}
				if (scanIb && !(c.primType == D3DPT_TRIANGLEFAN && c.fanArenaOff != FrameCmdBuffer::kInvalidArenaOff && c.fanIdxBytes > 0u)) {
					if (ScanVb *si = findScanVb(scanIb, false)) {
						if (scanOnMain) ++si->mainDraws; else ++si->offDraws;
						const uint32_t idxCnt = PrimToVertCountHelper(c.primType, c.primCount);
						const uint32_t elemSz = (scanIbFmt == DXGI_FORMAT_R32_UINT) ? 4u : 2u;
						const uint64_t iOff   = static_cast<uint64_t>(c.startIndex) * elemSz;
						const uint64_t iLen   = static_cast<uint64_t>(idxCnt) * elemSz;
						if (!(okIdxPt && scanOnMain && idxCnt > 0u && iLen > 0u && iLen <= 512u * 1024u &&
						      iOff >= si->lastDstOff && (iOff - si->lastDstOff) + iLen <= si->lastSize))
							si->eligible = false;
					}
				}
			}
			break;
		}
		case CmdOp::RetainedSkinnedBatch: {
			flushHudSpan(); lastActiveCmdOff = cmdOff;
			const auto &c = *static_cast<const CmdRetainedSkinnedBatch *>(pay);
			if (scanOnMain) { sawMain3d = true; resetMsaa2d(cmdOff); noteMainWriteForCf(); }
			if (!decidedFirst && scanOnMain) {
				if (sawMainZClear && sawOpaqueSkybox) info.overwritesMainFirst = true;
				decidedFirst = true;
			}
			if (!aoWorldLocked && scanOnMain && c.itemCount > 0u && isPersp3d(c.env.proj) && isFullMainVp()) {
				const auto *items = reinterpret_cast<const SkinnedDrawSubmit *>(buf.ArenaPtr(c.itemArenaOff));
				bool hasOpaque = false;
				if (items) {
					for (uint32_t k = 0; k < c.itemCount; ++k)
						if (items[k].zWrite != 0u && items[k].alphaBlend == 0u) { hasOpaque = true; break; }
				}
				if (hasOpaque) {
					info.has3dAoWorld = true; info.last3dAoCmdOff = cmdOff; info.last3dProj = c.env.proj;
					if (c.env.fogEnd > 5.0f && c.env.fogEnd > c.env.fogStart) info.last3dFogEnd = c.env.fogEnd;
				}
			}
			break;
		}
		case CmdOp::DrawUP: case CmdOp::DrawIndexedUP: {
			lastActiveCmdOff = cmdOff; checkCfDraw(); rejectCfUsingBoundTex(); markBoundStretchLive();
			if (scanOnMain) noteMainWriteForCf();
			bool flatUp2d = false;
			if (scanOnMain && !scanStencilEn && IsRhwPosAtZero(scanDecl, scanFvf)) {
				const uint32_t vOff = (hdr->op == CmdOp::DrawUP) ? static_cast<const CmdDrawUP *>(pay)->arenaOff : static_cast<const CmdDrawIndexedUP *>(pay)->vertArenaOff;
				const uint32_t vLen = (hdr->op == CmdOp::DrawUP) ? static_cast<const CmdDrawUP *>(pay)->vertBytes : static_cast<const CmdDrawIndexedUP *>(pay)->vertBytes;
				if (vLen >= 16u) if (const auto *vf = reinterpret_cast<const float *>(buf.ArenaPtr(vOff))) flatUp2d = (vf[2] <= 1e-4f || fabsf(vf[3] - 1.0f) < 1e-3f);
			}
			noteMsaa2dDraw(cmdOff, false, flatUp2d); recordHudDraw(cmdOff, hdr->size, isHudDrawEligible());
			if (!decidedFirst && scanOnMain) { if (sawMainZClear && sawOpaqueSkybox) info.overwritesMainFirst = true; decidedFirst = true; }
			markPass3dAo(cmdOff); break;
		}
		case CmdOp::WorldTextBatch:
			flushHudSpan(); lastActiveCmdOff = cmdOff;
			if (scanOnMain) { cfShaderEligibleSoFar = false; if (info.has3dAoWorld) aoWorldLocked = true; }
			markBoundStretchLive();
			if (scanOnMain) noteMainWriteForCf();
			noteMsaa2dDraw(cmdOff, true, false);
			if (!decidedFirst && scanOnMain) {
				if (sawMainZClear && sawOpaqueSkybox) info.overwritesMainFirst = true;
				decidedFirst = true;
			}
			break;
		default:
			break;
		}
		p += hdr->size;
	}
	flushHudSpan(true);

	// Finalize verified ColourFilter algebraic fold before StretchRect liveness propagation (unlocks directToBb!).
	for (uint32_t i = 0; i < scanStretchCnt; ++i) {
		const auto &st = scanStretches[i];
		if (st.cfEligible && !st.cfRejected && st.cfQuadCount >= 1u && st.cfQuadCount <= 2u) {
			info.cfFold.stretchOff = st.cmdOff; info.cfFold.quadOffs[0] = st.cfQuadOffs[0]; info.cfFold.quadOffs[1] = st.cfQuadOffs[1];
			info.cfFold.quadCount = st.cfQuadCount; info.cfFold.rtW = st.srcW; info.cfFold.rtH = st.srcH;
			info.cfFold.kRgb[0] = st.cfKRgb[0]; info.cfFold.kRgb[1] = st.cfKRgb[1]; info.cfFold.kRgb[2] = st.cfKRgb[2];
			info.cfFold.valid = true;
			const float maxK = (std::max)(st.cfKRgb[0], (std::max)(st.cfKRgb[1], st.cfKRgb[2]));
			info.cfFold.inShaderOk = st.cfInShaderOk && info.overwritesMainFirst && (maxK > 1e-6f) && (maxK <= 4.0f);
			if (!st.cfInShaderOk && cfShaderRejectReason && IsDebugSessionActive())
				DebugSessionRecordCfReject(buf.FrameSeq(), cfShaderRejectReason);
			scanStretches[i].live = false;
			break;
		}
	}

	// Pick up to 2 longest non-overlapping static 2D HUD spans strictly after HBAO 3D world completion.
	if (w2dCmd) hudSpanCnt = 0u;
	int best0 = -1, best1 = -1;
	for (uint32_t i = 0; i < hudSpanCnt; ++i) {
		const auto &s = hudSpans[i];
		const uint32_t minDc = (lastActiveCmdOff < s.endCmdOff) ? 4u : 8u;
		if (s.drawCount < minDc || (info.has3dAoWorld && s.firstCmdOff <= info.last3dAoCmdOff)) continue;
		if (best0 < 0 || s.drawCount > hudSpans[best0].drawCount) { best1 = best0; best0 = static_cast<int>(i); }
		else if (best1 < 0 || s.drawCount > hudSpans[best1].drawCount) { best1 = static_cast<int>(i); }
	}
	if (best0 >= 0) { info.hudSpans[info.hudSpanCount] = hudSpans[best0]; info.hudSpans[info.hudSpanCount++].valid = true; }
	if (best1 >= 0) { info.hudSpans[info.hudSpanCount] = hudSpans[best1]; info.hudSpans[info.hudSpanCount++].valid = true; }
	if (info.hudSpanCount == 2u && info.hudSpans[0].firstCmdOff > info.hudSpans[1].firstCmdOff) {
		const HudCacheSpan tmp = info.hudSpans[0];
		info.hudSpans[0] = info.hudSpans[1];
		info.hudSpans[1] = tmp;
	}
	if (info.hudSpanCount > 0u) {
		auto &lastS = info.hudSpans[info.hudSpanCount - 1u];
		lastS.isTailOfFrame = (lastActiveCmdOff < lastS.endCmdOff);
		if (lastS.isTailOfFrame)
			lastS.endCmdOff = static_cast<uint32_t>(buf.CmdBytes());
	}

	// Distinguish Replay liveness (direct MAIN reads before chained non-main StretchRects) vs Sim liveness.
	if (stretchOverflow) {
		info.liveStretchCount = 0xFFFFFFFFu; info.bindsMainAsSrv = true; info.replayBindsMainAsSrv = true;
	} else {
		for (uint32_t i = 0; i < scanStretchCnt; ++i) {
			if (!scanStretches[i].live) continue;
			if (info.liveStretchCount < 16u) info.liveStretchOffs[info.liveStretchCount++] = scanStretches[i].cmdOff;
			if (mainColorRes && scanStretches[i].srcTex == mainColorRes && scanStretches[i].scaled) info.replayBindsMainAsSrv = true;
		}
		for (int i = static_cast<int>(scanStretchCnt) - 1; i >= 0; --i) {
			if (scanStretches[i].live) scanStretches[i].liveAny = true;
			if (!scanStretches[i].liveAny) continue;
			for (int j = i - 1; j >= 0; --j) {
				if (scanStretches[j].dstTex == scanStretches[i].srcTex) { scanStretches[j].liveAny = true; if (scanStretches[i].live) scanStretches[j].live = true; break; }
			}
		}
		for (uint32_t i = 0; i < scanStretchCnt; ++i) {
			if (scanStretches[i].liveAny && mainColorRes && scanStretches[i].srcTex == mainColorRes && scanStretches[i].scaled) info.bindsMainAsSrv = true;
			if (!scanStretches[i].liveAny && mainColorRes && scanStretches[i].srcTex == mainColorRes && scanStretches[i].dstTex && scanStretches[i].dstTex != mainColorRes && info.deadStretchCount < 16u)
				info.deadStretchOffs[info.deadStretchCount++] = scanStretches[i].cmdOff;
		}
	}
	if (info.reusesOffscreenRt && !offOverflow && !stretchOverflow && !info.replayBindsMainAsSrv && mainW >= 128u && mainH >= 128u) {
		ID3D11RenderTargetView *rRtvs[32]{}; uint32_t rWs[32]{}, rHs[32]{}, rCnt = 0u;
		for (uint32_t i = 0; i < offTrackCnt; ++i) if (offTracks[i].reused) { rRtvs[rCnt] = offTracks[i].rtv; rWs[rCnt] = offTracks[i].w; rHs[rCnt++] = offTracks[i].h; }
		if (rCnt > 0u) FinalizeSmallOffTargets(info, rRtvs, rWs, rHs, rCnt, mainW, mainH);
	}
	if (info.mainIsMsaa && (info.overwritesMainFirst || sawMain3d) && msaa2dCand != UINT32_MAX) {
		uint32_t startOff = msaa2dCand; bool straddles = false;
		for (uint32_t i = 0; i < info.hudSpanCount; ++i)
			if (info.hudSpans[i].firstCmdOff < startOff && info.hudSpans[i].endCmdOff > startOff) {
				if (info.hudSpans[i].firstCmdOff > lastMsaaBarrierOff) startOff = info.hudSpans[i].firstCmdOff; else straddles = true;
			}
		if (!straddles && (!info.has3dAoWorld || startOff > info.last3dAoCmdOff) && (!info.cfFold.valid || startOff > info.cfFold.stretchOff))
			info.msaa2dStartOff = startOff;
	}

	if (populateSkipVbs) {
		for (const auto &sv : scanVbs) {
			const bool needsSnap = (sv.isDynamic && (sv.discards > 1u || sv.firstNoOverwrite)) || (!sv.isDynamic && sv.uploads > 1u);
			const bool wantSkip  = sv.isDynamic && sv.eligible && sv.uploads >= 1u && sv.mainDraws >= 1u && sv.offDraws == 0u && !info.reusesOffscreenRt;
			if (needsSnap || wantSkip) {
				DynBufReplayInfo fresh{};
				fresh.buf                 = sv.buf;
				fresh.isDynamic           = sv.isDynamic;
				fresh.needsReplaySnapshot = needsSnap;
				fresh.skipSimUpload       = wantSkip;
				m_dynBufStats.push_back(std::move(fresh));
			}
		}
	}
	if (populateSkipVbs)
		m_world2d.BeginSimFrame(w2dCmd, w2dCmd ? reinterpret_cast<const World2DAnchor *>(buf.ArenaPtr(w2dCmd->anchorArenaOff)) : nullptr, w2dCmd ? w2dCmd->anchorCount : 0u);
	return info;
}

} // namespace mc::gfx
