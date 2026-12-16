// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <d3d9.h>
#include <d3d11.h>
#include <stdint.h>
#include <vector>

namespace mc::gfx {

class FrameCmdBuffer;

constexpr uint32_t kMaxWorld2DAnchors = 511u; // Slot 0 = identity (static HUD), 1..511 = 3D anchors
constexpr uint32_t kW2DFlagLocalVeh   = 0x20u; // Welded to localOrContactVeh 100+ Hz live rigid frame
constexpr uint32_t kW2DFlagLocalPed   = 0x40u; // Welded to local ped bone 100+ Hz live pose (bits 8..15 = boneIdx)

enum World2DAnchorKind : uint32_t {
	kW2DKindNone       = 0u,
	kW2DKindCalcScreen = 1u,
	kW2DKindPed        = 2u,
	kW2DKindVehicle    = 3u,
	kW2DKindEpipolar   = 4u,
};

struct World2DAnchor {
	float    worldPos[3];      // SimFrame N world position
	float    simDepthZ;        // Sim view-space depth (> 0)
	float    negDeltaPos[3];   // prevPos - currPos (uPrev carry-patched)
	uint32_t flags;            // bits 0..3 = World2DAnchorKind, bit 4 = hasPrevScreen
	float    screenPos[2];     // Sim screen pixel (sx, sy)
	float    prevScreenPos[2]; // SimFrame N-1 screen pixel (static-HUD guard)
};
static_assert(sizeof(World2DAnchor) == 48u, "World2DAnchor must be 48B");

struct CmdWorld2DAnchors {
	D3DMATRIX simView;
	D3DMATRIX simProj;
	uint32_t  vpW;
	uint32_t  vpH;
	uint32_t  anchorArenaOff;
	uint32_t  anchorCount;
};

class World2DReproj {
public:
	bool Init(ID3D11Device *dev);
	void Shutdown();

	// Called in AnalyzeMainTarget (RenderThread, before Sim pass executes).
	void BeginSimFrame(const CmdWorld2DAnchors *cmd, const World2DAnchor *anchors, uint32_t count);
	void ClearFrame();

	bool HasActiveAnchors() const { return m_active && m_anchorCount > 0u; }
	bool HasFrameTags() const { return m_active && m_tagWritePos > 0u; }

	// Cluster & tag an eligible 2D ORTHO or RHW draw on Sim pass.
	// Returns true and sets outTagBaseIdx if at least one primitive matched a 3D anchor.
	bool TagIndexedDraw(ID3D11DeviceContext *ctx,
	                    const uint8_t *vbData, uint32_t vbBytes, uint32_t stride,
	                    const uint8_t *ibData, uint32_t ibBytes, DXGI_FORMAT ibFmt,
	                    uint32_t primType, uint32_t primCount,
	                    int32_t baseVertex, uint32_t minVertex, uint32_t numVertices, uint32_t startIndex,
	                    bool isRhw, const D3DMATRIX &wvp,
	                    uint32_t vpX, uint32_t vpY, uint32_t vpW, uint32_t vpH,
	                    bool scissorEn, const RECT &scissorRect,
	                    uint32_t &outTagBaseIdx);

	bool TagNonIndexedDraw(ID3D11DeviceContext *ctx,
	                       const uint8_t *vbData, uint32_t vbBytes, uint32_t stride,
	                       uint32_t primType, uint32_t primCount, uint32_t startVertex,
	                       bool isRhw, const D3DMATRIX &wvp,
	                       uint32_t vpX, uint32_t vpY, uint32_t vpW, uint32_t vpH,
	                       bool scissorEn, const RECT &scissorRect,
	                       uint32_t &outTagBaseIdx);
	bool TagVertsOnlyDraw(ID3D11DeviceContext *ctx,
	                      const uint8_t *vbData, uint32_t vbBytes, uint32_t stride,
	                      uint32_t numVertices, uint32_t primCount,
	                      bool isRhw, const D3DMATRIX &wvp,
	                      uint32_t vpX, uint32_t vpY, uint32_t vpW, uint32_t vpH,
	                      bool scissorEn, const RECT &scissorRect,
	                      uint32_t &outTagBaseIdx);

	// Upload per-frame 8KB CB (512 float4 deltas) to b4.
	void UploadDeltaCb(ID3D11DeviceContext *ctx, const D3DMATRIX &liveView,
	                   float projScale, float backAlpha, uint32_t *outMaps, uint32_t frameSeq = 0u);
	void EnsureDeltaCbUploaded(ID3D11DeviceContext *ctx, const D3DMATRIX &liveView,
	                           float projScale, float backAlpha, uint32_t *outMaps, uint32_t frameSeq = 0u)
	{
		if (m_deltaDirty) UploadDeltaCb(ctx, liveView, projScale, backAlpha, outMaps, frameSeq);
	}

	ID3D11Buffer *TagVb() const { return m_tagVb; }
	ID3D11Buffer *DeltaCb() const { return m_cbDelta; }
	ID3D11Buffer *IdentCb() const { return m_cbIdent; }
	bool          HasCalcScreenAnchors() const { return m_hasCalcScreenAnchors; }
	bool          MatchesMain3DCam(uint32_t rtW, uint32_t rtH, const D3DMATRIX &view, const D3DMATRIX &proj) const
	{
		return m_active && rtW == m_vpW && rtH == m_vpH &&
		       memcmp(&view, &m_simView, sizeof(D3DMATRIX)) == 0 &&
		       memcmp(&proj, &m_simProj, sizeof(D3DMATRIX)) == 0;
	}

private:
	struct Cluster2D {
		float    minX, minY, maxX, maxY;
		uint32_t primCount;
		uint16_t anchorId;
		uint16_t pad;
	};
	struct PrevCluster2D {
		float    cx, cy, w, h;
		uint32_t primCount;
		uint8_t  provenHud;
	};
	struct MatchedRect2D {
		float    minX, minY, maxX, maxY;
		uint16_t anchorId;
		uint16_t flags; // bit 0 = isRhw
	};

	uint16_t MatchClusterToAnchor(const Cluster2D &c, bool isRhw, bool scissorEn, const RECT &sc,
	                              bool camMoved, const float prevCamPos[3], const float currCamPos[3],
	                              bool isVertsOnly = false, uint8_t *outProvenHud = nullptr);
	bool     MatchCurrentClusters(bool isRhw, bool scissorEn, const RECT &scissorRect);
	bool     TryUploadTags(ID3D11DeviceContext *ctx, const uint16_t *tags, uint32_t count, uint32_t &outBase);

	ID3D11Buffer *m_tagVb   = nullptr; // 256 KB dynamic R16_UINT (131072 vertices/frame)
	ID3D11Buffer *m_cbDelta = nullptr; // 8192 B dynamic CB (float4[512])
	ID3D11Buffer *m_cbIdent = nullptr; // 8192 B immutable identity CB

	bool          m_active               = false;
	bool          m_hasPrevFrame         = false;
	bool          m_deltaDirty           = false;
	bool          m_hasCalcScreenAnchors = false;
	D3DMATRIX     m_simView{};
	D3DMATRIX     m_simProj{};
	D3DMATRIX     m_prevSimView{};
	D3DMATRIX     m_prevSimProj{};
	float         m_simCamPos[3]    = {};
	float         m_prevCamPos[3]   = {};
	uint32_t      m_vpW             = 0;
	uint32_t      m_vpH             = 0;
	uint32_t      m_anchorCount     = 0;
	uint32_t      m_tagWritePos     = 0;
	uint32_t      m_tagCap          = 131072u;

	World2DAnchor              m_anchors[kMaxWorld2DAnchors + 1u]{};
	std::vector<Cluster2D>     m_clusters;
	std::vector<PrevCluster2D> m_prevClusters;
	std::vector<PrevCluster2D> m_currClusters;
	std::vector<MatchedRect2D> m_matchedRects;
	std::vector<uint32_t>      m_primCluster;
	std::vector<uint16_t>      m_scratchTags;
};

} // namespace mc::gfx
