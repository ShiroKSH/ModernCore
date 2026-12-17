// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "world2d_reproj.h"
#include "d3d11_cmd_stream.h"
#include "../core/debug_diag.h"
#include "../core/debug_session.h"
#include "../input/camera_1000hz.h"
#include "../retained/local_live_pose.h"

#include <algorithm>
#include <math.h>
#include <string.h>

namespace mc::gfx {

namespace {

void ExtractCamPos(const D3DMATRIX &v, float out[3])
{
	mc::input::ExtractViewCamPos(v, out);
}

D3DMATRIX MulMat4(const D3DMATRIX &a, const D3DMATRIX &b)
{
	D3DMATRIX o{};
	const float *fa = &a._11, *fb = &b._11;
	float *fo = &o._11;
	for (int r = 0; r < 4; ++r) {
		for (int c = 0; c < 4; ++c) {
			float s = 0.0f;
			for (int k = 0; k < 4; ++k) s += fa[r * 4 + k] * fb[k * 4 + c];
			fo[r * 4 + c] = s;
		}
	}
	return o;
}

bool ProjectVertex2D(const uint8_t *vPtr, bool isRhw, const D3DMATRIX &wvp,
                     float vpX, float vpY, float vpW, float vpH, float &outX, float &outY)
{
	if (isRhw) {
		float v[4];
		memcpy(v, vPtr, 16u);
		if (!isfinite(v[0]) || !isfinite(v[1]) || !isfinite(v[3]) || v[3] <= 0.0f)
			return false;
		outX = v[0];
		outY = v[1];
		return true;
	}
	float p[3];
	memcpy(p, vPtr, 12u);
	if (!isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2]))
		return false;
	const float cx = p[0] * wvp._11 + p[1] * wvp._21 + p[2] * wvp._31 + wvp._41;
	const float cy = p[0] * wvp._12 + p[1] * wvp._22 + p[2] * wvp._32 + wvp._42;
	const float cw = p[0] * wvp._14 + p[1] * wvp._24 + p[2] * wvp._34 + wvp._44;
	if (!isfinite(cx) || !isfinite(cy) || !isfinite(cw) || fabsf(cw) < 1e-6f)
		return false;
	const float nx = cx / cw;
	const float ny = cy / cw;
	outX = vpX + (nx * 0.5f + 0.5f) * vpW;
	outY = vpY + (0.5f - ny * 0.5f) * vpH;
	return true;
}

bool UnprojectRay(float sx, float sy, float vpW, float vpH,
                  const D3DMATRIX &view, const D3DMATRIX &proj, float outDir[3])
{
	if (vpW <= 0.0f || vpH <= 0.0f || fabsf(proj._11) < 1e-6f || fabsf(proj._22) < 1e-6f)
		return false;
	const float nx = (sx / vpW) * 2.0f - 1.0f;
	const float ny = 1.0f - (sy / vpH) * 2.0f;
	const float vz = (proj._34 >= 0.0f) ? 1.0f : -1.0f;
	const float vx = (nx - proj._31 * vz) / proj._11;
	const float vy = (ny - proj._32 * vz) / proj._22;
	const float vLen = sqrtf(vx * vx + vy * vy + vz * vz);
	if (vLen < 1e-6f) return false;
	const float dvx = vx / vLen, dvy = vy / vLen, dvz = vz / vLen;
	const float wx = dvx * view._11 + dvy * view._12 + dvz * view._13;
	const float wy = dvx * view._21 + dvy * view._22 + dvz * view._23;
	const float wz = dvx * view._31 + dvy * view._32 + dvz * view._33;
	const float wLen = sqrtf(wx * wx + wy * wy + wz * wz);
	if (wLen < 1e-6f) return false;
	outDir[0] = wx / wLen;
	outDir[1] = wy / wLen;
	outDir[2] = wz / wLen;
	return true;
}

bool ProjectWorldToScreen(const float w[3], const D3DMATRIX &view, const D3DMATRIX &proj,
                          float vpW, float vpH, float &outSx, float &outSy)
{
	const float vx = w[0] * view._11 + w[1] * view._21 + w[2] * view._31 + view._41;
	const float vy = w[0] * view._12 + w[1] * view._22 + w[2] * view._32 + view._42;
	const float vz = w[0] * view._13 + w[1] * view._23 + w[2] * view._33 + view._43;
	const float vw = w[0] * view._14 + w[1] * view._24 + w[2] * view._34 + view._44;
	const float cx = vx * proj._11 + vy * proj._21 + vz * proj._31 + vw * proj._41;
	const float cy = vx * proj._12 + vy * proj._22 + vz * proj._32 + vw * proj._42;
	const float cw = vx * proj._14 + vy * proj._24 + vz * proj._34 + vw * proj._44;
	if (!isfinite(cx) || !isfinite(cy) || !isfinite(cw) || cw <= 0.05f)
		return false;
	outSx = ((cx / cw) * 0.5f + 0.5f) * vpW;
	outSy = (0.5f - (cy / cw) * 0.5f) * vpH;
	return true;
}

} // namespace

bool World2DReproj::Init(ID3D11Device *dev)
{
	if (!dev) return false;
	D3D11_BUFFER_DESC vbd{};
	vbd.ByteWidth      = m_tagCap * static_cast<UINT>(sizeof(uint16_t));
	vbd.Usage          = D3D11_USAGE_DYNAMIC;
	vbd.BindFlags      = D3D11_BIND_VERTEX_BUFFER;
	vbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
	if (FAILED(dev->CreateBuffer(&vbd, nullptr, &m_tagVb)) || !m_tagVb) {
		Shutdown();
		return false;
	}

	D3D11_BUFFER_DESC cbd{};
	cbd.ByteWidth      = 512u * 16u;
	cbd.Usage          = D3D11_USAGE_DYNAMIC;
	cbd.BindFlags      = D3D11_BIND_CONSTANT_BUFFER;
	cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
	if (FAILED(dev->CreateBuffer(&cbd, nullptr, &m_cbDelta)) || !m_cbDelta) {
		Shutdown();
		return false;
	}

	float identData[512u * 4u];
	for (uint32_t i = 0u; i < 512u; ++i) {
		identData[i * 4u + 0u] = 0.0f;
		identData[i * 4u + 1u] = 0.0f;
		identData[i * 4u + 2u] = 1.0f;
		identData[i * 4u + 3u] = 0.0f;
	}
	D3D11_BUFFER_DESC ibd{};
	ibd.ByteWidth = sizeof(identData);
	ibd.Usage     = D3D11_USAGE_IMMUTABLE;
	ibd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
	D3D11_SUBRESOURCE_DATA isd{ identData, 0, 0 };
	if (FAILED(dev->CreateBuffer(&ibd, &isd, &m_cbIdent)) || !m_cbIdent) {
		Shutdown();
		return false;
	}

	m_clusters.reserve(128u);
	m_prevClusters.reserve(256u);
	m_currClusters.reserve(256u);
	m_matchedRects.reserve(256u);
	m_primCluster.reserve(2048u);
	m_scratchTags.reserve(8192u);
	return true;
}

void World2DReproj::Shutdown()
{
	if (m_tagVb)   { m_tagVb->Release();   m_tagVb   = nullptr; }
	if (m_cbDelta) { m_cbDelta->Release(); m_cbDelta = nullptr; }
	if (m_cbIdent) { m_cbIdent->Release(); m_cbIdent = nullptr; }
	m_active       = false;
	m_hasPrevFrame = false;
	m_anchorCount  = 0u;
	m_tagWritePos  = 0u;
	m_clusters.clear();
	m_prevClusters.clear();
	m_currClusters.clear();
	m_matchedRects.clear();
	m_primCluster.clear();
	m_scratchTags.clear();
}

void World2DReproj::ClearFrame()
{
	m_active      = false;
	m_anchorCount = 0u;
	m_tagWritePos = 0u;
}

void World2DReproj::BeginSimFrame(const CmdWorld2DAnchors *cmd, const World2DAnchor *anchors, uint32_t count)
{
	CURSORINFO ci{ sizeof(ci) };
	if (!cmd || !m_tagVb || !m_cbDelta || !m_cbIdent || cmd->vpW == 0u || cmd->vpH == 0u ||
	    (GetCursorInfo(&ci) && (ci.flags & CURSOR_SHOWING) != 0u)) {
		ClearFrame();
		return;
	}
	if (m_active) {
		m_prevClusters.swap(m_currClusters);
		m_prevSimView = m_simView;
		m_prevSimProj = m_simProj;
		memcpy(m_prevCamPos, m_simCamPos, sizeof(m_simCamPos));
		m_hasPrevFrame = true;
	}
	m_currClusters.clear();
	m_matchedRects.clear();

	m_simView = cmd->simView;
	m_simProj = cmd->simProj;
	m_vpW     = cmd->vpW;
	m_vpH     = cmd->vpH;
	ExtractCamPos(m_simView, m_simCamPos);

	memset(&m_anchors[0], 0, sizeof(World2DAnchor));
	const uint32_t n = (anchors && count > 0u) ? (std::min)(count, kMaxWorld2DAnchors) : 0u;
	if (n > 0u)
		memcpy(&m_anchors[1], anchors, static_cast<size_t>(n) * sizeof(World2DAnchor));
	m_anchorCount = n;
	m_hasCalcScreenAnchors = false;
	for (uint32_t i = 1u; i <= n; ++i) {
		if ((m_anchors[i].flags & 0xFu) == kW2DKindCalcScreen) { m_hasCalcScreenAnchors = true; break; }
	}
	m_tagWritePos = 0u;
	m_active      = true;
	m_deltaDirty  = true;
	if (mc::IsRenderDumpActive()) {
		mc::DebugDumpLine("  W2D_BEGIN anchors=%u calc=%d vp=%ux%u hasPrev=%d",
		                  m_anchorCount, m_hasCalcScreenAnchors ? 1 : 0, m_vpW, m_vpH, m_hasPrevFrame ? 1 : 0);
		const uint32_t lim = (std::min)(m_anchorCount, 32u);
		for (uint32_t i = 1u; i <= lim; ++i) {
			const auto &a = m_anchors[i];
			mc::DebugDumpLine("    W2D_ANC[%u] k=%u scr=(%.1f,%.1f) prev=(%.1f,%.1f) hp=%u w=(%.1f,%.1f,%.1f)",
			                  i, a.flags & 0xFu, a.screenPos[0], a.screenPos[1], a.prevScreenPos[0], a.prevScreenPos[1],
			                  (a.flags >> 4u) & 1u, a.worldPos[0], a.worldPos[1], a.worldPos[2]);
		}
	}
}

uint16_t World2DReproj::MatchClusterToAnchor(const Cluster2D &c, bool isRhw, bool scissorEn, const RECT &sc,
                                             bool camMoved, const float prevCamPos[3], const float currCamPos[3],
                                             bool isVertsOnly, uint8_t *outProvenHud)
{
	if (outProvenHud) *outProvenHud = 0u;
	if (scissorEn) {
		if (c.maxX < static_cast<float>(sc.left) || c.minX > static_cast<float>(sc.right) ||
		    c.maxY < static_cast<float>(sc.top)  || c.minY > static_cast<float>(sc.bottom))
			return 0u;
	}
	const float fw = static_cast<float>(m_vpW), fh = static_cast<float>(m_vpH);
	const float w = c.maxX - c.minX, h = c.maxY - c.minY;
	if (w > 0.35f * fw || h > 0.25f * fh) return 0u;
	if (isRhw && (w > 280.0f || h > 110.0f)) return 0u;
	if (isVertsOnly && c.primCount <= 2u && (w > 96.0f || h > 96.0f)) return 0u;
	const float cx = 0.5f * (c.minX + c.maxX), cy = 0.5f * (c.minY + c.maxY);
	const bool inRadarCorner = (cx < 0.24f * fw && cy > 0.64f * fh);
	const bool inTopRightHud = (c.minX > 0.72f * fw && c.maxY < 0.36f * fh);
	// Guard custom Lua/CLEO/SAMPFUNCS RHW crosshairs (3rd-person ~0.53W/0.40H or 1st-person center 0.50W/0.50H).
	const bool inCrosshair = (w <= 128.0f && h <= 128.0f) &&
	                         ((fabsf(cx - 0.53f * fw) < 0.045f * fw && fabsf(cy - 0.40f * fh) < 0.065f * fh) ||
	                          (fabsf(cx - 0.50f * fw) < 0.035f * fw && fabsf(cy - 0.50f * fh) < 0.045f * fh));

	bool isStaticHud = false, strictStaticHud = false;
	uint8_t prevProvenHud = 0u;
	if (m_hasPrevFrame) {
		for (const auto &pc : m_prevClusters) {
			const float pcMinX = pc.cx - 0.5f * pc.w, pcMaxX = pc.cx + 0.5f * pc.w, pcMinY = pc.cy - 0.5f * pc.h;
			const bool exactBox = (fabsf(cx - pc.cx) < 0.35f && fabsf(cy - pc.cy) < 0.35f &&
			                       fabsf(w - pc.w) < 0.8f && fabsf(h - pc.h) < 0.8f);
			const bool cornerAnchored = (fabsf(c.minY - pcMinY) < 1.0f) &&
			                            (fabsf(c.minX - pcMinX) < 1.0f || fabsf(c.maxX - pcMaxX) < 1.0f);
			if (exactBox || cornerAnchored) {
				isStaticHud = true;
				if (exactBox) strictStaticHud = true;
				if (pc.provenHud && (exactBox || fabsf(h - pc.h) < 2.0f)) { prevProvenHud = 1u; break; }
			}
		}
	}
	if (prevProvenHud) { if (outProvenHud) *outProvenHud = 1u; return 0u; }

	uint16_t bestId   = 0u;
	float    bestCost = 1e30f;
	bool     fromRhwParent = false;
	// Motion-verified spatial HUD guard: block static HUD/crosshairs/radar, but NEVER kill moving 3D nametags panning through HUD zones.
	const bool blockSpatialHud = (isStaticHud || !m_hasPrevFrame || !camMoved);
	// Rigid RHW parent-child lock: HP/armor bars drawn directly below an already-matched nametag text
	// inherit that nametag's exact anchor so bars never detach or hijack a distant background ped in crowds.
	if (isRhw && !isVertsOnly && !(blockSpatialHud && (inCrosshair || inRadarCorner)) && c.primCount <= 24u && w <= 160.0f && h <= 36.0f) {
		for (size_t ri = m_matchedRects.size(); ri > 0u; --ri) {
			const auto &mr = m_matchedRects[ri - 1u];
			if ((mr.flags & 1u) == 0u) continue;
			const float mrCx = 0.5f * (mr.minX + mr.maxX);
			if (c.minX >= mr.minX - 16.0f && c.maxX <= mr.maxX + 16.0f && fabsf(cx - mrCx) <= 24.0f &&
			    c.minY >= mr.maxY - 4.0f && c.minY <= mr.maxY + 24.0f) {
				bestId = mr.anchorId;
				fromRhwParent = true;
				break;
			}
		}
	}
	const bool inVOnlyStrip = isVertsOnly && (inRadarCorner || inTopRightHud || (c.minX < 0.08f * fw && c.maxY < 0.36f * fh) || (c.minX > 0.72f * fw && c.minY > 0.14f * fh && c.maxY < 0.68f * fh));
	if (bestId == 0u && isRhw && blockSpatialHud && (inRadarCorner || inTopRightHud || inCrosshair)) {
		if (inCrosshair && mc::IsDebugSessionActive())
			mc::DebugSessionRecordW2dEvent(1u, true, isVertsOnly, c.minX, c.minY, c.maxX, c.maxY, c.primCount, 0u, 0u);
		return 0u;
	}
	if (inVOnlyStrip && blockSpatialHud)
		return 0u;

	// Small ImGui badge/pill/icon directly touching an already-matched rect, OR vertically stacked centered line
	// of the same multi-line 3D label (e.g. Arizona house info #47874), inherits that rect's exact anchor.
	if (bestId == 0u && !isRhw && !isVertsOnly && !strictStaticHud && !inRadarCorner) {
		for (size_t ri = m_matchedRects.size(); ri > 0u; --ri) {
			const auto &mr = m_matchedRects[ri - 1u];
			if ((mr.flags & 1u) != 0u) continue;
			const float mrCx = 0.5f * (mr.minX + mr.maxX);
			if (fabsf(cx - mrCx) <= 8.0f && c.minY >= mr.maxY - 6.0f && c.minY <= mr.maxY + 36.0f) { bestId = mr.anchorId; break; }
		}
		if (bestId == 0u && c.primCount <= 6u) {
			float bestAdj = 14.0f * 14.0f;
			for (const auto &mr : m_matchedRects) {
				if ((mr.flags & 1u) != 0u) continue;
				const float gx = (c.maxX < mr.minX) ? (mr.minX - c.maxX) : ((c.minX > mr.maxX) ? (c.minX - mr.maxX) : 0.0f);
				const float gy = (c.maxY < mr.minY) ? (mr.minY - c.maxY) : ((c.minY > mr.maxY) ? (c.minY - mr.maxY) : 0.0f);
				if (gx <= 14.0f && gy <= 8.0f && gx * gx + gy * gy <= bestAdj) { bestAdj = gx * gx + gy * gy; bestId = mr.anchorId; }
			}
		}
	}
	const bool movingRhw = isRhw && !isStaticHud && m_hasPrevFrame && camMoved;
	if (bestId == 0u) for (uint32_t i = 1u; i <= m_anchorCount; ++i) {
		const World2DAnchor &a = m_anchors[i];
		const uint32_t kind = a.flags & 0xFu;
		// For RHW draws and verts-only D3DXSprite/ID3DXFont draws (SA-MP killfeed/chat/TAB), ONLY allow exact
		// CSprite::CalcScreenCoors / D3DXVec3Project anchors (never hijack static UI onto passing background peds).
		if (isRhw || isVertsOnly) {
			if (kind != kW2DKindCalcScreen)
				continue;
		} else if (kind != kW2DKindCalcScreen && kind != kW2DKindPed && kind != kW2DKindVehicle) {
			continue;
		}
		const float ax = a.screenPos[0];
		const float ay = a.screenPos[1];
		const float dxBox = (ax < c.minX) ? (c.minX - ax) : ((ax > c.maxX) ? (ax - c.maxX) : 0.0f);
		float dyBox = (ay < c.minY) ? (c.minY - ay) : ((ay > c.maxY) ? (ay - c.maxY) : 0.0f);
		const bool ancMoving = movingRhw && ((a.flags & 0x10u) != 0u) &&
			((ax - a.prevScreenPos[0]) * (ax - a.prevScreenPos[0]) + (ay - a.prevScreenPos[1]) * (ay - a.prevScreenPos[1]) >= 4.0f);
		if (kind == kW2DKindPed) {
			// Nametags/HP/family bars sit ABOVE the ped's head (up to ~180px when close up, <=32px below).
			if (dxBox > 96.0f) continue;
			if (c.maxY < ay) {
				if ((ay - c.maxY) > 180.0f) continue;
				dyBox = (ay - c.maxY) * 0.35f;
			} else if (c.minY > ay) {
				if ((c.minY - ay) > 32.0f) continue;
			}
		} else {
			// Arizona projects TOP of nametag: text sits +6..8px below ay, HP/armor bars sit +28..56px below ay.
			const float maxBx = (kind == kW2DKindCalcScreen) ? (isRhw ? (ancMoving ? 56.0f : 28.0f) : (isVertsOnly ? 96.0f : 150.0f)) : 64.0f;
			const float maxBy = (kind == kW2DKindCalcScreen)
				? (isRhw ? ((c.maxY < ay) ? 72.0f : 64.0f) : (isVertsOnly ? 110.0f : ((c.maxY < ay) ? 180.0f : 140.0f)))
				: 56.0f;
			if (dxBox > maxBx || dyBox > maxBy)
				continue;
		}
		const float dxC = ax - cx;
		const float dyC = ay - cy;
		const float maxC = (kind == kW2DKindCalcScreen) ? (isRhw ? (ancMoving ? 180.0f : 140.0f) : (isVertsOnly ? 240.0f : 360.0f)) : 320.0f;
		if (dxC * dxC + dyC * dyC > maxC * maxC)
			continue;
		// Strongly prefer exact CSprite::CalcScreenCoors anchors over generic Ped/Vehicle fallback anchors;
		// for RHW, weight horizontal centering strongly since nametags/bars center on ax.
		const float kindBias = (kind == kW2DKindCalcScreen) ? 0.0f : ((kind == kW2DKindPed) ? 10000.0f : 16000.0f);
		const float cxW = (isRhw || !isVertsOnly) ? 0.25f : 0.05f;
		const float cost = (isRhw ? 1.0f : 2.0f) * dxBox * dxBox + dyBox * dyBox + cxW * dxC * dxC + 0.05f * dyC * dyC + kindBias;
		if (cost < bestCost) {
			bestCost = cost;
			bestId   = static_cast<uint16_t>(i);
		}
	}

	// Cross-draw-call cohesion for multi-draw ImGui badges (pills/icons/borders adjacent to a matched badge rect).
	if (bestId == 0u && !isRhw && !isVertsOnly && !strictStaticHud && !inRadarCorner && c.primCount <= 12u) {
		float bestAdj = 28.0f * 28.0f;
		for (const auto &mr : m_matchedRects) {
			if ((mr.flags & 1u) != 0u) continue;
			const float gx = (c.maxX < mr.minX) ? (mr.minX - c.maxX) : ((c.minX > mr.maxX) ? (c.minX - mr.maxX) : 0.0f);
			const float gy = (c.maxY < mr.minY) ? (mr.minY - c.maxY) : ((c.minY > mr.maxY) ? (c.minY - mr.maxY) : 0.0f);
			const float d2 = gx * gx + gy * gy;
			if (d2 <= bestAdj) {
				bestAdj = d2;
				bestId  = mr.anchorId;
			}
		}
	}

	if (bestId != 0u) {
		const World2DAnchor &a = m_anchors[bestId];
		float adx = 0.0f, ady = 0.0f;
		bool hasAncDelta = false, ancOffPrev = false;
		if ((a.flags & (1u << 4u)) != 0u) {
			adx = a.screenPos[0] - a.prevScreenPos[0]; ady = a.screenPos[1] - a.prevScreenPos[1]; hasAncDelta = true;
		} else if (camMoved && m_hasPrevFrame) {
			float psx = 0.0f, psy = 0.0f;
			if (ProjectWorldToScreen(a.worldPos, m_prevSimView, m_prevSimProj, fw, fh, psx, psy)) {
				adx = a.screenPos[0] - psx; ady = a.screenPos[1] - psy; hasAncDelta = true;
			} else { ancOffPrev = true; }
		}
		const float ad2 = adx * adx + ady * ady;
		const bool anchorMoved = ancOffPrev || (hasAncDelta && ad2 >= 0.64f);
		if (isStaticHud) {
			const bool edgeHud = (c.minX > 0.72f * fw || c.maxX < 0.28f * fw || c.minY < 0.14f * fh || c.maxY > 0.78f * fh);
			if (anchorMoved || (!fromRhwParent && strictStaticHud && camMoved && edgeHud)) {
				if (outProvenHud && camMoved && strictStaticHud && anchorMoved) *outProvenHud = 1u;
				return 0u;
			}
		}
		const bool inSpatialHud = !fromRhwParent && ((isRhw && (inRadarCorner || inTopRightHud || inCrosshair)) || inVOnlyStrip);
		if (inSpatialHud) {
			bool motionMatched = false;
			if (hasAncDelta && m_hasPrevFrame && ad2 >= 0.64f) {
				const float tol = 0.5f * sqrtf(ad2) + 3.0f, tol2 = tol * tol;
				for (const auto &pc : m_prevClusters) {
					if (fabsf(w - pc.w) > 8.0f || fabsf(h - pc.h) > 8.0f) continue;
					const float cdx = cx - pc.cx, cdy = cy - pc.cy;
					if (cdx * cdx + cdy * cdy < 0.64f) continue;
					const float ex = cdx - adx, ey = cdy - ady;
					if (ex * ex + ey * ey <= tol2) { motionMatched = true; break; }
				}
			}
			if (!motionMatched) {
				if (inCrosshair && isRhw && mc::IsDebugSessionActive())
					mc::DebugSessionRecordW2dEvent(1u, true, isVertsOnly, c.minX, c.minY, c.maxX, c.maxY, c.primCount, 0u, 0u);
				return 0u;
			}
		}
		if (m_matchedRects.size() < 512u && (!isRhw || (c.primCount >= 8u && h >= 6.0f && h <= 80.0f)))
			m_matchedRects.push_back({ c.minX, c.minY, c.maxX, c.maxY, bestId, isRhw ? 1u : 0u });
		if (mc::IsDebugSessionActive())
			mc::DebugSessionRecordW2dEvent(3u, isRhw, isVertsOnly, c.minX, c.minY, c.maxX, c.maxY, c.primCount, m_anchors[bestId].flags & 0xFu, bestId);
		return bestId;
	}
	if (strictStaticHud && camMoved && outProvenHud) *outProvenHud = 1u;

	// Source C: Epipolar static-3D fallback ONLY for non-RHW ORTHO multi-glyph text clusters (ImGui/mimgui 3D texts),
	// never for RHW HUD/radar blips or single 2-tri icons, and never inside the bottom-left radar zone.
	if (!isRhw && !isVertsOnly && !isStaticHud && !inRadarCorner && c.primCount >= 6u && m_hasPrevFrame && camMoved && m_anchorCount < kMaxWorld2DAnchors) {
		const float cdx = currCamPos[0] - prevCamPos[0];
		const float cdy = currCamPos[1] - prevCamPos[1];
		const float cdz = currCamPos[2] - prevCamPos[2];
		const float camDist = sqrtf(cdx * cdx + cdy * cdy + cdz * cdz);
		float dCurr[3]{};
		if (!UnprojectRay(cx, cy, fw, fh, m_simView, m_simProj, dCurr))
			return 0u;

		for (const auto &pc : m_prevClusters) {
			const float maxDw = 0.15f * (std::max)(w, 8.0f);
			const float maxDh = 0.15f * (std::max)(h, 8.0f);
			if (fabsf(w - pc.w) > maxDw || fabsf(h - pc.h) > maxDh)
				continue;
			const float mdx = cx - pc.cx;
			const float mdy = cy - pc.cy;
			const float move2 = mdx * mdx + mdy * mdy;
			if (move2 < 1.5f * 1.5f || move2 > 420.0f * 420.0f)
				continue;

			float dPrev[3]{};
			if (!UnprojectRay(pc.cx, pc.cy, fw, fh, m_prevSimView, m_prevSimProj, dPrev))
				continue;

			float worldPt[3]{};
			float depth = 25.0f;
			bool  ok    = false;
			if (camDist < 0.02f) {
				const float testW[3] = {
					currCamPos[0] + 25.0f * dPrev[0],
					currCamPos[1] + 25.0f * dPrev[1],
					currCamPos[2] + 25.0f * dPrev[2]
				};
				float px = 0.0f, py = 0.0f;
				if (ProjectWorldToScreen(testW, m_simView, m_simProj, fw, fh, px, py)) {
					const float ex = px - cx, ey = py - cy;
					if (ex * ex + ey * ey < 9.0f) {
						worldPt[0] = currCamPos[0] + 25.0f * dCurr[0];
						worldPt[1] = currCamPos[1] + 25.0f * dCurr[1];
						worldPt[2] = currCamPos[2] + 25.0f * dCurr[2];
						ok = true;
					}
				}
			} else {
				const float w0[3] = {
					prevCamPos[0] - currCamPos[0],
					prevCamPos[1] - currCamPos[1],
					prevCamPos[2] - currCamPos[2]
				};
				const float b = dPrev[0] * dCurr[0] + dPrev[1] * dCurr[1] + dPrev[2] * dCurr[2];
				const float d = dPrev[0] * w0[0]    + dPrev[1] * w0[1]    + dPrev[2] * w0[2];
				const float e = dCurr[0] * w0[0]    + dCurr[1] * w0[1]    + dCurr[2] * w0[2];
				const float denom = 1.0f - b * b;
				if (denom > 1e-6f) {
					const float t1 = (b * e - d) / denom;
					const float t2 = (e - b * d) / denom;
					if (t1 >= 1.0f && t1 <= 250.0f && t2 >= 1.0f && t2 <= 250.0f) {
						worldPt[0] = 0.5f * ((prevCamPos[0] + t1 * dPrev[0]) + (currCamPos[0] + t2 * dCurr[0]));
						worldPt[1] = 0.5f * ((prevCamPos[1] + t1 * dPrev[1]) + (currCamPos[1] + t2 * dCurr[1]));
						worldPt[2] = 0.5f * ((prevCamPos[2] + t1 * dPrev[2]) + (currCamPos[2] + t2 * dCurr[2]));
						float p1x = 0.0f, p1y = 0.0f, p2x = 0.0f, p2y = 0.0f;
						if (ProjectWorldToScreen(worldPt, m_prevSimView, m_prevSimProj, fw, fh, p1x, p1y) &&
						    ProjectWorldToScreen(worldPt, m_simView, m_simProj, fw, fh, p2x, p2y)) {
							const float e1x = p1x - pc.cx, e1y = p1y - pc.cy;
							const float e2x = p2x - cx,    e2y = p2y - cy;
							if (e1x * e1x + e1y * e1y < 9.0f && e2x * e2x + e2y * e2y < 9.0f) {
								depth = t2;
								ok    = true;
							}
						}
					}
				}
			}
			if (ok && m_anchorCount < kMaxWorld2DAnchors) {
				const uint32_t nid = ++m_anchorCount;
				World2DAnchor &na = m_anchors[nid];
				memset(&na, 0, sizeof(na));
				na.worldPos[0]  = worldPt[0];
				na.worldPos[1]  = worldPt[1];
				na.worldPos[2]  = worldPt[2];
				na.simDepthZ    = depth;
				na.flags        = kW2DKindEpipolar;
				na.screenPos[0] = cx;
				na.screenPos[1] = cy;
				m_deltaDirty    = true;
				if (mc::IsDebugSessionActive())
					mc::DebugSessionRecordW2dEvent(3u, isRhw, isVertsOnly, c.minX, c.minY, c.maxX, c.maxY, c.primCount, kW2DKindEpipolar, nid);
				return static_cast<uint16_t>(nid);
			}
		}
	}
	return 0u;
}

bool World2DReproj::TryUploadTags(ID3D11DeviceContext *ctx, const uint16_t *tags, uint32_t count, uint32_t &outBase)
{
	if (!ctx || !m_tagVb || !tags || count == 0u || m_tagWritePos + count > m_tagCap)
		return false;
	const D3D11_MAP mapType = (m_tagWritePos == 0u) ? D3D11_MAP_WRITE_DISCARD : D3D11_MAP_WRITE_NO_OVERWRITE;
	D3D11_MAPPED_SUBRESOURCE ms{};
	if (FAILED(ctx->Map(m_tagVb, 0, mapType, 0, &ms)))
		return false;
	if (!ms.pData) { ctx->Unmap(m_tagVb, 0); return false; }
	memcpy(static_cast<uint16_t *>(ms.pData) + m_tagWritePos, tags, static_cast<size_t>(count) * sizeof(uint16_t));
	ctx->Unmap(m_tagVb, 0);
	outBase = m_tagWritePos;
	m_tagWritePos += count;
	return true;
}

bool World2DReproj::TagIndexedDraw(ID3D11DeviceContext *ctx,
                                   const uint8_t *vbData, uint32_t vbBytes, uint32_t stride,
                                   const uint8_t *ibData, uint32_t ibBytes, DXGI_FORMAT ibFmt,
                                   uint32_t primType, uint32_t primCount,
                                   int32_t baseVertex, uint32_t minVertex, uint32_t numVertices, uint32_t startIndex,
                                   bool isRhw, const D3DMATRIX &wvp,
                                   uint32_t vpX, uint32_t vpY, uint32_t vpW, uint32_t vpH,
                                   bool scissorEn, const RECT &scissorRect,
                                   uint32_t &outTagBaseIdx)
{
	(void)baseVertex;
	outTagBaseIdx = UINT32_MAX;
	if (!m_active || !ctx || !vbData || !ibData || primCount == 0u || numVertices == 0u || vpW == 0u || vpH == 0u || (isRhw && !m_hasCalcScreenAnchors))
		return false;
	if (stride < (isRhw ? 16u : 12u))
		return false;
	if (primType != D3DPT_TRIANGLELIST && primType != D3DPT_TRIANGLESTRIP && primType != D3DPT_TRIANGLEFAN)
		return false;

	const uint32_t vCap   = (std::min)(numVertices, vbBytes / stride);
	const uint32_t elemSz = (ibFmt == DXGI_FORMAT_R32_UINT) ? 4u : 2u;
	const uint32_t idxNeed = (primType == D3DPT_TRIANGLELIST) ? (primCount * 3u) : (primCount + 2u);
	if (vCap == 0u || static_cast<uint64_t>(startIndex + idxNeed) * elemSz > ibBytes)
		return false;

	auto readIdx = [&](uint32_t k) -> uint32_t {
		const size_t off = static_cast<size_t>(startIndex + k) * elemSz;
		if (elemSz == 2u) { uint16_t v = 0u; memcpy(&v, ibData + off, 2u); return v; }
		uint32_t v = 0u; memcpy(&v, ibData + off, 4u); return v;
	};
	auto triVerts = [&](uint32_t p, uint32_t &v0, uint32_t &v1, uint32_t &v2) -> bool {
		uint32_t i0 = 0u, i1 = 0u, i2 = 0u;
		if (primType == D3DPT_TRIANGLELIST)       { i0 = readIdx(p * 3u); i1 = readIdx(p * 3u + 1u); i2 = readIdx(p * 3u + 2u); }
		else if (primType == D3DPT_TRIANGLESTRIP) { i0 = readIdx(p);      i1 = readIdx(p + 1u);      i2 = readIdx(p + 2u); }
		else                                      { i0 = readIdx(0u);     i1 = readIdx(p + 1u);      i2 = readIdx(p + 2u); }
		if (i0 < minVertex || i1 < minVertex || i2 < minVertex) return false;
		v0 = i0 - minVertex; v1 = i1 - minVertex; v2 = i2 - minVertex;
		return v0 < vCap && v1 < vCap && v2 < vCap;
	};

	const float fVpX = static_cast<float>(vpX), fVpY = static_cast<float>(vpY);
	const float fVpW = static_cast<float>(vpW), fVpH = static_cast<float>(vpH);
	const float maxPrimW = 0.35f * fVpW, maxPrimH = 0.25f * fVpH;

	m_clusters.clear();
	m_primCluster.assign(primCount, UINT32_MAX);

	for (uint32_t p = 0u; p < primCount; ++p) {
		uint32_t v0 = 0u, v1 = 0u, v2 = 0u;
		if (!triVerts(p, v0, v1, v2)) continue;
		float x0, y0, x1, y1, x2, y2;
		if (!ProjectVertex2D(vbData + static_cast<size_t>(v0) * stride, isRhw, wvp, fVpX, fVpY, fVpW, fVpH, x0, y0) ||
		    !ProjectVertex2D(vbData + static_cast<size_t>(v1) * stride, isRhw, wvp, fVpX, fVpY, fVpW, fVpH, x1, y1) ||
		    !ProjectVertex2D(vbData + static_cast<size_t>(v2) * stride, isRhw, wvp, fVpX, fVpY, fVpW, fVpH, x2, y2))
			continue;

		const float pMinX = (std::min)(x0, (std::min)(x1, x2));
		const float pMaxX = (std::max)(x0, (std::max)(x1, x2));
		const float pMinY = (std::min)(y0, (std::min)(y1, y2));
		const float pMaxY = (std::max)(y0, (std::max)(y1, y2));
		if ((pMaxX - pMinX) > maxPrimW || (pMaxY - pMinY) > maxPrimH)
			continue;
		if (pMaxX < fVpX || pMinX > fVpX + fVpW || pMaxY < fVpY || pMinY > fVpY + fVpH)
			continue;

		uint32_t assigned = UINT32_MAX;
		const size_t cCnt = m_clusters.size();
		const size_t cLo  = (cCnt > 8u) ? (cCnt - 8u) : 0u;
		for (size_t ci = cCnt; ci > cLo; --ci) {
			Cluster2D &cl = m_clusters[ci - 1u];
			if (pMinX <= cl.maxX + 12.0f && pMaxX >= cl.minX - 12.0f &&
			    pMinY <= cl.maxY + 8.0f && pMaxY >= cl.minY - 8.0f) {
				const float nMinX = (std::min)(cl.minX, pMinX);
				const float nMaxX = (std::max)(cl.maxX, pMaxX);
				const float nMinY = (std::min)(cl.minY, pMinY);
				const float nMaxY = (std::max)(cl.maxY, pMaxY);
				if ((nMaxX - nMinX) <= 480.0f && (nMaxY - nMinY) <= 260.0f) {
					cl.minX = nMinX; cl.maxX = nMaxX; cl.minY = nMinY; cl.maxY = nMaxY;
					++cl.primCount;
					assigned = static_cast<uint32_t>(ci - 1u);
					break;
				}
			}
		}
		if (assigned == UINT32_MAX && m_clusters.size() < 512u) {
			assigned = static_cast<uint32_t>(m_clusters.size());
			m_clusters.push_back({ pMinX, pMinY, pMaxX, pMaxY, 1u, 0u, 0u });
		}
		m_primCluster[p] = assigned;
	}

	if (!MatchCurrentClusters(isRhw, scissorEn, scissorRect))
		return false;

	m_scratchTags.assign(vCap, 0u);
	for (uint32_t p = 0u; p < primCount; ++p) {
		const uint32_t ci = m_primCluster[p];
		if (ci == UINT32_MAX) continue;
		const uint16_t aid = m_clusters[ci].anchorId;
		if (aid == 0u) continue;
		uint32_t v0 = 0u, v1 = 0u, v2 = 0u;
		if (triVerts(p, v0, v1, v2)) {
			m_scratchTags[v0] = aid;
			m_scratchTags[v1] = aid;
			m_scratchTags[v2] = aid;
		}
	}
	return TryUploadTags(ctx, m_scratchTags.data(), vCap, outTagBaseIdx);
}

bool World2DReproj::MatchCurrentClusters(bool isRhw, bool scissorEn, const RECT &scissorRect)
{
	if (m_clusters.empty()) return false;
	const float cdx = m_simCamPos[0] - m_prevCamPos[0], cdy = m_simCamPos[1] - m_prevCamPos[1], cdz = m_simCamPos[2] - m_prevCamPos[2];
	const float fwdDot = m_simView._13 * m_prevSimView._13 + m_simView._23 * m_prevSimView._23 + m_simView._33 * m_prevSimView._33;
	const float rgtDot = m_simView._11 * m_prevSimView._11 + m_simView._21 * m_prevSimView._21 + m_simView._31 * m_prevSimView._31;
	const bool camMoved = m_hasPrevFrame && ((cdx * cdx + cdy * cdy + cdz * cdz) > 1e-4f || fwdDot < 0.99998f || rgtDot < 0.99998f);
	bool anyMatched = false;
	const bool dumpW2d = mc::IsRenderDumpActive();
	for (size_t ci = 0u; ci < m_clusters.size(); ++ci) {
		auto &cl = m_clusters[ci];
		uint8_t provHud = 0u;
		cl.anchorId = MatchClusterToAnchor(cl, isRhw, scissorEn, scissorRect, camMoved, m_prevCamPos, m_simCamPos, false, &provHud);
		cl.pad = 0u;
		if (m_currClusters.size() < 1024u)
			m_currClusters.push_back({ 0.5f * (cl.minX + cl.maxX), 0.5f * (cl.minY + cl.maxY), cl.maxX - cl.minX, cl.maxY - cl.minY, cl.primCount, provHud });
		else if (mc::IsDebugSessionActive())
			mc::DebugSessionRecordW2dEvent(2u, isRhw, false, cl.minX, cl.minY, cl.maxX, cl.maxY, cl.primCount, 0u, 0u);
		if (cl.anchorId != 0u) anyMatched = true;
		if (dumpW2d && ci < 16u)
			mc::DebugDumpLine("    W2D_CL[%u] idx rhw=%d box=(%.0f..%.0f,%.0f..%.0f) p=%u anc=%u",
			                  static_cast<unsigned>(ci), isRhw ? 1 : 0, cl.minX, cl.maxX, cl.minY, cl.maxY, cl.primCount, cl.anchorId);
	}
	return anyMatched;
}

bool World2DReproj::TagNonIndexedDraw(ID3D11DeviceContext *ctx,
                                      const uint8_t *vbData, uint32_t vbBytes, uint32_t stride,
                                      uint32_t primType, uint32_t primCount, uint32_t startVertex,
                                      bool isRhw, const D3DMATRIX &wvp,
                                      uint32_t vpX, uint32_t vpY, uint32_t vpW, uint32_t vpH,
                                      bool scissorEn, const RECT &scissorRect,
                                      uint32_t &outTagBaseIdx)
{
	outTagBaseIdx = UINT32_MAX;
	if (!m_active || !ctx || !vbData || primCount == 0u || vpW == 0u || vpH == 0u || (isRhw && !m_hasCalcScreenAnchors))
		return false;
	if (stride < (isRhw ? 16u : 12u))
		return false;
	if (primType != D3DPT_TRIANGLELIST && primType != D3DPT_TRIANGLESTRIP && primType != D3DPT_TRIANGLEFAN)
		return false;

	const uint64_t startOff = static_cast<uint64_t>(startVertex) * stride;
	const uint32_t vertCount = (primType == D3DPT_TRIANGLELIST) ? (primCount * 3u) : (primCount + 2u);
	if (startOff + static_cast<uint64_t>(vertCount) * stride > vbBytes)
		return false;
	const uint8_t *base = vbData + static_cast<size_t>(startOff);

	auto triVerts = [&](uint32_t p, uint32_t &v0, uint32_t &v1, uint32_t &v2) {
		if (primType == D3DPT_TRIANGLELIST)       { v0 = p * 3u; v1 = p * 3u + 1u; v2 = p * 3u + 2u; }
		else if (primType == D3DPT_TRIANGLESTRIP) { v0 = p;      v1 = p + 1u;      v2 = p + 2u; }
		else                                      { v0 = 0u;     v1 = p + 1u;      v2 = p + 2u; }
	};

	const float fVpX = static_cast<float>(vpX), fVpY = static_cast<float>(vpY);
	const float fVpW = static_cast<float>(vpW), fVpH = static_cast<float>(vpH);
	const float maxPrimW = 0.35f * fVpW, maxPrimH = 0.25f * fVpH;

	m_clusters.clear();
	m_primCluster.assign(primCount, UINT32_MAX);

	for (uint32_t p = 0u; p < primCount; ++p) {
		uint32_t v0 = 0u, v1 = 0u, v2 = 0u;
		triVerts(p, v0, v1, v2);
		float x0, y0, x1, y1, x2, y2;
		if (!ProjectVertex2D(base + static_cast<size_t>(v0) * stride, isRhw, wvp, fVpX, fVpY, fVpW, fVpH, x0, y0) ||
		    !ProjectVertex2D(base + static_cast<size_t>(v1) * stride, isRhw, wvp, fVpX, fVpY, fVpW, fVpH, x1, y1) ||
		    !ProjectVertex2D(base + static_cast<size_t>(v2) * stride, isRhw, wvp, fVpX, fVpY, fVpW, fVpH, x2, y2))
			continue;

		const float pMinX = (std::min)(x0, (std::min)(x1, x2));
		const float pMaxX = (std::max)(x0, (std::max)(x1, x2));
		const float pMinY = (std::min)(y0, (std::min)(y1, y2));
		const float pMaxY = (std::max)(y0, (std::max)(y1, y2));
		if ((pMaxX - pMinX) > maxPrimW || (pMaxY - pMinY) > maxPrimH)
			continue;
		if (pMaxX < fVpX || pMinX > fVpX + fVpW || pMaxY < fVpY || pMinY > fVpY + fVpH)
			continue;

		uint32_t assigned = UINT32_MAX;
		const size_t cCnt = m_clusters.size();
		const size_t cLo  = (cCnt > 8u) ? (cCnt - 8u) : 0u;
		for (size_t ci = cCnt; ci > cLo; --ci) {
			Cluster2D &cl = m_clusters[ci - 1u];
			if (pMinX <= cl.maxX + 12.0f && pMaxX >= cl.minX - 12.0f &&
			    pMinY <= cl.maxY + 8.0f && pMaxY >= cl.minY - 8.0f) {
				const float nMinX = (std::min)(cl.minX, pMinX);
				const float nMaxX = (std::max)(cl.maxX, pMaxX);
				const float nMinY = (std::min)(cl.minY, pMinY);
				const float nMaxY = (std::max)(cl.maxY, pMaxY);
				if ((nMaxX - nMinX) <= 480.0f && (nMaxY - nMinY) <= 260.0f) {
					cl.minX = nMinX; cl.maxX = nMaxX; cl.minY = nMinY; cl.maxY = nMaxY;
					++cl.primCount;
					assigned = static_cast<uint32_t>(ci - 1u);
					break;
				}
			}
		}
		if (assigned == UINT32_MAX && m_clusters.size() < 512u) {
			assigned = static_cast<uint32_t>(m_clusters.size());
			m_clusters.push_back({ pMinX, pMinY, pMaxX, pMaxY, 1u, 0u, 0u });
		}
		m_primCluster[p] = assigned;
	}

	if (!MatchCurrentClusters(isRhw, scissorEn, scissorRect))
		return false;

	m_scratchTags.assign(vertCount, 0u);
	for (uint32_t p = 0u; p < primCount; ++p) {
		const uint32_t ci = m_primCluster[p];
		if (ci == UINT32_MAX) continue;
		const uint16_t aid = m_clusters[ci].anchorId;
		if (aid == 0u) continue;
		uint32_t v0 = 0u, v1 = 0u, v2 = 0u;
		triVerts(p, v0, v1, v2);
		m_scratchTags[v0] = aid;
		m_scratchTags[v1] = aid;
		m_scratchTags[v2] = aid;
	}
	return TryUploadTags(ctx, m_scratchTags.data(), vertCount, outTagBaseIdx);
}

bool World2DReproj::TagVertsOnlyDraw(ID3D11DeviceContext *ctx,
                                     const uint8_t *vbData, uint32_t vbBytes, uint32_t stride,
                                     uint32_t numVertices, uint32_t primCount,
                                     bool isRhw, const D3DMATRIX &wvp,
                                     uint32_t vpX, uint32_t vpY, uint32_t vpW, uint32_t vpH,
                                     bool scissorEn, const RECT &scissorRect,
                                     uint32_t &outTagBaseIdx)
{
	outTagBaseIdx = UINT32_MAX;
	if (!m_active || !m_hasCalcScreenAnchors || !ctx || !vbData || numVertices < 3u || primCount == 0u || vpW == 0u || vpH == 0u) return false;
	if (stride < (isRhw ? 16u : 12u)) return false;
	const uint32_t vCap = (std::min)(numVertices, vbBytes / stride);
	if (vCap < 3u) return false;
	const float fVpX = static_cast<float>(vpX), fVpY = static_cast<float>(vpY);
	const float fVpW = static_cast<float>(vpW), fVpH = static_cast<float>(vpH);
	float minX = 1e30f, minY = 1e30f, maxX = -1e30f, maxY = -1e30f;
	uint32_t okV = 0u;
	for (uint32_t v = 0u; v < vCap; ++v) {
		float x = 0.0f, y = 0.0f;
		if (!ProjectVertex2D(vbData + static_cast<size_t>(v) * stride, isRhw, wvp, fVpX, fVpY, fVpW, fVpH, x, y)) continue;
		if (x < minX) minX = x; if (x > maxX) maxX = x;
		if (y < minY) minY = y; if (y > maxY) maxY = y;
		++okV;
	}
	if (okV < 3u || maxX < fVpX || minX > fVpX + fVpW || maxY < fVpY || minY > fVpY + fVpH) return false;
	const float cdx = m_simCamPos[0] - m_prevCamPos[0], cdy = m_simCamPos[1] - m_prevCamPos[1], cdz = m_simCamPos[2] - m_prevCamPos[2];
	const float fwdDot = m_simView._13 * m_prevSimView._13 + m_simView._23 * m_prevSimView._23 + m_simView._33 * m_prevSimView._33;
	const float rgtDot = m_simView._11 * m_prevSimView._11 + m_simView._21 * m_prevSimView._21 + m_simView._31 * m_prevSimView._31;
	const bool camMoved = m_hasPrevFrame && ((cdx * cdx + cdy * cdy + cdz * cdz) > 1e-4f || fwdDot < 0.99998f || rgtDot < 0.99998f);
	Cluster2D cl{ minX, minY, maxX, maxY, primCount, 0u, 0u };
	uint8_t provHud = 0u;
	cl.anchorId = MatchClusterToAnchor(cl, isRhw, scissorEn, scissorRect, camMoved, m_prevCamPos, m_simCamPos, true, &provHud);
	if (m_currClusters.size() < 1024u)
		m_currClusters.push_back({ 0.5f * (minX + maxX), 0.5f * (minY + maxY), maxX - minX, maxY - minY, primCount, provHud });
	else if (mc::IsDebugSessionActive())
		mc::DebugSessionRecordW2dEvent(2u, isRhw, true, minX, minY, maxX, maxY, primCount, 0u, 0u);
	if (mc::IsRenderDumpActive())
		mc::DebugDumpLine("    W2D_CL[0] vOnly rhw=%d box=(%.0f..%.0f,%.0f..%.0f) p=%u anc=%u", isRhw ? 1 : 0, minX, maxX, minY, maxY, primCount, cl.anchorId);
	if (cl.anchorId == 0u) return false;
	m_scratchTags.assign(vCap, cl.anchorId);
	return TryUploadTags(ctx, m_scratchTags.data(), vCap, outTagBaseIdx);
}

void World2DReproj::UploadDeltaCb(ID3D11DeviceContext *ctx, const D3DMATRIX &liveView,
                                  float projScale, float backAlpha, uint32_t *outMaps, uint32_t frameSeq)
{
	if (!ctx || !m_cbDelta || !m_active)
		return;
	const bool hasLive = (frameSeq != 0u) && mc::retained::HasLocalLivePose();
	int64_t evalQpc = 0;
	if (hasLive) {
		evalQpc = mc::input::Camera1000Hz::Instance().LastRtEvalQpc();
		if (evalQpc <= 0) { LARGE_INTEGER li{}; QueryPerformanceCounter(&li); evalQpc = li.QuadPart; }
	}
	D3DMATRIX liveProj = m_simProj;
	if (fabsf(projScale - 1.0f) > 1e-4f) {
		liveProj._11 *= projScale;
		liveProj._22 *= projScale;
	}
	double simVP[4][4]{}, liveVP[4][4]{};
	const float *fsv = &m_simView._11, *fsp = &m_simProj._11;
	const float *flv = &liveView._11,  *flp = &liveProj._11;
	for (int r = 0; r < 4; ++r) {
		for (int c = 0; c < 4; ++c) {
			double sv = 0.0, lv = 0.0;
			for (int k = 0; k < 4; ++k) {
				sv += static_cast<double>(fsv[r * 4 + k]) * static_cast<double>(fsp[k * 4 + c]);
				lv += static_cast<double>(flv[r * 4 + k]) * static_cast<double>(flp[k * 4 + c]);
			}
			simVP[r][c]  = sv;
			liveVP[r][c] = lv;
		}
	}

	float deltas[512u * 4u];
	for (uint32_t i = 0u; i < 512u; ++i) {
		deltas[i * 4u + 0u] = 0.0f;
		deltas[i * 4u + 1u] = 0.0f;
		deltas[i * 4u + 2u] = 1.0f;
		deltas[i * 4u + 3u] = 0.0f;
	}

	const uint32_t cnt = (std::min)(m_anchorCount, kMaxWorld2DAnchors);
	for (uint32_t i = 1u; i <= cnt; ++i) {
		const World2DAnchor &a = m_anchors[i];
		const double wx  = a.worldPos[0], wy = a.worldPos[1], wz = a.worldPos[2];
		double lwx = wx + static_cast<double>(backAlpha) * a.negDeltaPos[0];
		double lwy = wy + static_cast<double>(backAlpha) * a.negDeltaPos[1];
		double lwz = wz + static_cast<double>(backAlpha) * a.negDeltaPos[2];
		if (hasLive && (a.flags & kW2DFlagLocalVeh) != 0u) {
			float liveP[3]{};
			if (mc::retained::EvalLocalVehLiveDeltaForPoint(frameSeq, a.worldPos, evalQpc, liveP)) {
				lwx = liveP[0]; lwy = liveP[1]; lwz = liveP[2];
			}
		} else if (hasLive && (a.flags & kW2DFlagLocalPed) != 0u) {
			float liveP[3]{};
			if (mc::retained::EvalLocalPedLiveDeltaForPoint(frameSeq, (a.flags >> 8u) & 0xFFu, a.worldPos, evalQpc, liveP)) {
				lwx = liveP[0]; lwy = liveP[1]; lwz = liveP[2];
			}
		}

		const double scx = wx * simVP[0][0] + wy * simVP[1][0] + wz * simVP[2][0] + simVP[3][0];
		const double scy = wx * simVP[0][1] + wy * simVP[1][1] + wz * simVP[2][1] + simVP[3][1];
		const double scw = wx * simVP[0][3] + wy * simVP[1][3] + wz * simVP[2][3] + simVP[3][3];

		const double lcx = lwx * liveVP[0][0] + lwy * liveVP[1][0] + lwz * liveVP[2][0] + liveVP[3][0];
		const double lcy = lwx * liveVP[0][1] + lwy * liveVP[1][1] + lwz * liveVP[2][1] + liveVP[3][1];
		const double lcw = lwx * liveVP[0][3] + lwy * liveVP[1][3] + lwz * liveVP[2][3] + liveVP[3][3];

		if (lcw <= 0.15) {
			if (scw > 0.5) deltas[i * 4u + 2u] = -1.0f;
		} else if (scw > 0.25) {
			const float dx = static_cast<float>(lcx / lcw - scx / scw);
			const float dy = static_cast<float>(lcy / lcw - scy / scw);
			if (fabsf(dx) > 4.0f || fabsf(dy) > 4.0f) {
				deltas[i * 4u + 2u] = -1.0f;
			} else {
				deltas[i * 4u + 0u] = dx;
				deltas[i * 4u + 1u] = dy;
				deltas[i * 4u + 2u] = 1.0f;
			}
		}
	}

	D3D11_MAPPED_SUBRESOURCE ms{};
	if (SUCCEEDED(ctx->Map(m_cbDelta, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
		if (ms.pData) { if (outMaps) ++(*outMaps); memcpy(ms.pData, deltas, sizeof(deltas)); m_deltaDirty = false; }
		ctx->Unmap(m_cbDelta, 0);
	}
}

// -----------------------------------------------------------------------------
// D3D11Executor World2D helpers (kept here to respect 1000-LOC cap in core files)
// -----------------------------------------------------------------------------

bool D3D11Executor::PrepareW2dTag(uint32_t primCnt, bool isVOnly, bool dumpRej, bool &outIsRhw, bool &outScissor, D3DMATRIX &outWvp) const
{
	if ((m_vs && m_vs->Compiled().vs) || (m_execMainRtv && m_curRtv != m_execMainRtv)) {
		if (dumpRej) mc::DebugDumpLine("  W2D_REJ[idx] p=%u custVs=%d offRt=%d", primCnt, (m_vs && m_vs->Compiled().vs) ? 1 : 0, (m_execMainRtv && m_curRtv != m_execMainRtv) ? 1 : 0);
		return false;
	}
	if (m_w2dSuppress || m_radarMode != 0u || m_rs[D3DRS_ZENABLE] != 0u) {
		if (m_w2dSuppress && mc::IsDebugSessionActive()) mc::DebugSessionRecordW2dEvent(0u, false, isVOnly, 0, 0, 0, 0, primCnt, 0u, 0u);
		if (dumpRej) mc::DebugDumpLine("  W2D_REJ[idx] p=%u sup=%d rad=%u z=%u", primCnt, m_w2dSuppress ? 1 : 0, m_radarMode, m_rs[D3DRS_ZENABLE]);
		return false;
	}
	outScissor = (m_rs[D3DRS_SCISSORTESTENABLE] != 0u);
	if (outScissor && (m_scissor.left > 2 || m_scissor.top > 2 || m_scissor.right < static_cast<LONG>(m_curRtW) - 2 || m_scissor.bottom < static_cast<LONG>(m_curRtH) - 2)) {
		if (dumpRej) mc::DebugDumpLine("  W2D_REJ[idx] p=%u scissor=(%ld,%ld,%ld,%ld)", primCnt, m_scissor.left, m_scissor.top, m_scissor.right, m_scissor.bottom);
		return false;
	}
	outIsRhw = IsRhwPosAtZero(m_vdecl, m_fvf);
	if (!outIsRhw) {
		if (fabsf(m_proj._34) >= 0.5f || fabsf(m_proj._44) <= 0.5f) { if (dumpRej) mc::DebugDumpLine("  W2D_REJ[idx] p=%u notOrtho p34=%.2f p44=%.2f", primCnt, m_proj._34, m_proj._44); return false; }
		if (m_vdecl && !m_vdecl->Elements().empty() && (m_vdecl->Elements()[0].Offset != 0u || m_vdecl->Elements()[0].Stream != 0u)) {
			if (dumpRej) mc::DebugDumpLine("  W2D_REJ[idx] p=%u declOff=%u str=%u", primCnt, m_vdecl->Elements()[0].Offset, m_vdecl->Elements()[0].Stream);
			return false;
		}
		outWvp = MulMat4(MulMat4(m_world, m_view), m_proj);
	}
	return true;
}

void D3D11Executor::TryTagW2dIndexed(const uint8_t *vData, uint32_t vBytes, uint32_t stride,
                                     const uint8_t *iData, uint32_t iBytes, DXGI_FORMAT iFmt,
                                     D3DPRIMITIVETYPE pt, uint32_t primCnt, int32_t baseV,
                                     uint32_t minV, uint32_t numV, uint32_t startI, uint32_t &outTagBase)
{
	outTagBase = UINT32_MAX;
	const bool dump = mc::IsRenderDumpActive();
	if (!m_world2d.HasActiveAnchors() || !vData || !iData) { if (dump) mc::DebugDumpLine("  W2D_REJ[idx] p=%u noAnc/ptr", primCnt); return; }
	bool isRhw = false, scissorEn = false; D3DMATRIX wvp{};
	if (!PrepareW2dTag(primCnt, false, dump, isRhw, scissorEn, wvp)) return;
	const bool ok = m_world2d.TagIndexedDraw(m_ctx, vData, vBytes, stride, iData, iBytes, iFmt, static_cast<uint32_t>(pt), primCnt, baseV, minV, numV, startI, isRhw, wvp, m_vp.X, m_vp.Y, m_vp.Width, m_vp.Height, scissorEn, m_scissor, outTagBase);
	if (dump) mc::DebugDumpLine("  W2D_TAG[idx] p=%u rhw=%d ok=%d tagBase=%d", primCnt, isRhw ? 1 : 0, ok ? 1 : 0, outTagBase == UINT32_MAX ? -1 : static_cast<int>(outTagBase));
}

void D3D11Executor::TryTagW2dVertsOnly(const uint8_t *vData, uint32_t vBytes, uint32_t stride,
                                       uint32_t numV, uint32_t primCnt, uint32_t &outTagBase)
{
	outTagBase = UINT32_MAX;
	if (!m_world2d.HasActiveAnchors() || !vData) return;
	bool isRhw = false, scissorEn = false; D3DMATRIX wvp{};
	if (!PrepareW2dTag(primCnt, true, false, isRhw, scissorEn, wvp)) return;
	const bool ok = m_world2d.TagVertsOnlyDraw(m_ctx, vData, vBytes, stride, numV, primCnt, isRhw, wvp, m_vp.X, m_vp.Y, m_vp.Width, m_vp.Height, scissorEn, m_scissor, outTagBase);
	if (mc::IsRenderDumpActive()) mc::DebugDumpLine("  W2D_TAG[vOnly] p=%u rhw=%d ok=%d tagBase=%d", primCnt, isRhw ? 1 : 0, ok ? 1 : 0, outTagBase == UINT32_MAX ? -1 : static_cast<int>(outTagBase));
}

void D3D11Executor::TryTagW2dNonIndexed(const uint8_t *vData, uint32_t vBytes, uint32_t stride,
                                        D3DPRIMITIVETYPE pt, uint32_t primCnt, uint32_t startV,
                                        uint32_t &outTagBase)
{
	outTagBase = UINT32_MAX;
	if (!m_world2d.HasActiveAnchors() || !vData) return;
	bool isRhw = false, scissorEn = false; D3DMATRIX wvp{};
	if (!PrepareW2dTag(primCnt, true, false, isRhw, scissorEn, wvp)) return;
	m_world2d.TagNonIndexedDraw(m_ctx, vData, vBytes, stride, static_cast<uint32_t>(pt), primCnt, startV, isRhw, wvp, m_vp.X, m_vp.Y, m_vp.Width, m_vp.Height, scissorEn, m_scissor, outTagBase);
}

void D3D11Executor::BindW2dTagVb(uint32_t tagBaseIdx)
{
	ID3D11Buffer *tb = m_world2d.TagVb();
	if (!m_ctx || !tb) return;
	if (m_replayLiveView) {
		if (!m_recordingReplayCl)
			m_world2d.EnsureDeltaCbUploaded(m_ctx, *m_replayLiveView, m_replayProjScale, m_subTickBackAlpha, m_inReplayExec ? &m_curRepMapCnt : nullptr, m_curFrameSeq);
		ID3D11Buffer *dcb = m_world2d.DeltaCb();
		if (dcb && dcb != m_boundW2dCb) { m_ctx->VSSetConstantBuffers(4, 1, &dcb); m_boundW2dCb = dcb; }
	}
	const UINT str = 2u, off = tagBaseIdx * 2u;
	m_ctx->IASetVertexBuffers(5, 1, &tb, &str, &off);
}

void D3D11Executor::UnbindW2dTagVb()
{
	if (!m_ctx || !m_dummyVb) return;
	const UINT str = 0u, off = 0u;
	m_ctx->IASetVertexBuffers(5, 1, &m_dummyVb, &str, &off);
}

} // namespace mc::gfx
