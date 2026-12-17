// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "im3d_capture.h"
#include "im3d_shadow_motion.h"
#include "leaf_capture.h"
#include "motion_tracker.h"
#include "particle_motion.h"
#include "../core/config.h"
#include "../core/gta_addrs.h"
#include "../core/job_system.h"
#include "../core/log.h"
#include "../core/patch.h"
#include "../core/rw_types.h"
#include "../core/sentinel.h"
#include "../gfx/d3d11_device9.h"

#include <algorithm>
#include <math.h>
#include <string.h>
#include <vector>

namespace mc::retained {

namespace {

using Im3DTransformFn   = void *(__cdecl *)(rw::RwIm3DVertex *verts, uint32_t numVerts, rw::RwMatrix *ltm, uint32_t flags);
using Im3DRenderIdxFn   = int32_t(__cdecl *)(uint32_t primType, uint16_t *indices, int32_t numIndices);
using Im3DRenderPrimFn  = int32_t(__cdecl *)(uint32_t primType);
using Im3DRenderLineFn  = int32_t(__cdecl *)(int32_t vert1, int32_t vert2);
using Im3DRenderTriFn   = int32_t(__cdecl *)(int32_t vert1, int32_t vert2, int32_t vert3);
using Im3DEndFn         = int32_t(__cdecl *)();

Im3DTransformFn  g_origTransform  = nullptr;
Im3DRenderIdxFn  g_origRenderIdx  = nullptr;
Im3DRenderPrimFn g_origRenderPrim = nullptr;
Im3DRenderLineFn g_origRenderLine = nullptr;
Im3DRenderTriFn  g_origRenderTri  = nullptr;
Im3DEndFn        g_origEnd        = nullptr;

mc::gfx::ProxyD3D11Device9 *g_dev = nullptr;
bool g_installed  = false;
bool g_hasSkyGrad = false;

// Active RwIm3DTransform -> RwIm3DEnd capture block [SimThread].
bool              g_capturing        = false;
bool              g_inIm3DCapture    = false;
bool              g_curBlockHasDraws = false;
bool              g_curAllowNearFx   = false;
uint32_t          g_curBaseVert      = 0;
uint32_t          g_curNumVerts    = 0;
uint32_t          g_curFlags       = 0;
rw::RwIm3DVertex *g_rawVerts       = nullptr;
rw::RwMatrix     *g_rawLtm         = nullptr;

std::vector<mc::gfx::WorldIm3DVertex> g_verts;
std::vector<uint32_t>                 g_indices;
std::vector<mc::gfx::Im3DDrawSubmit>  g_draws;

// Sub-tick motion tracking for moving vehicle headlight beams, road light reflections, shadows & coronas.
uint32_t g_activeIm3DMotionId    = 0;
bool     g_inRenderStoredShadows = false;
uint32_t g_shadowSlotMotion[64]  = {};

using VehHeadBeamFn      = void(__fastcall *)(void *veh, void *edx, int dummy, void *mat, uint8_t isRight);
using VehHeadReflSglFn   = void(__fastcall *)(void *veh, void *edx, void *mat);
using VehHeadReflTwinFn  = void(__fastcall *)(void *veh, void *edx, void *mat, uint32_t flags, uint8_t left, uint8_t right);
using StoreShadowVehFn   = void(__cdecl *)(void *veh, int vehType);
using RenderStoredShdFn  = void(__cdecl *)();
using CalcScreenCoorsFn  = uint8_t(__cdecl *)(const rw::RwV3d *inPos, rw::RwV3d *outPos, float *outW, float *outH, uint8_t checkFar, uint8_t checkNear);
using DrawCoronaSprFn    = void(__cdecl *)(float sx, float sy, float sz, float halfW, float halfH,
                                           uint8_t r, uint8_t g, uint8_t b, int16_t intensity, float rhw, float angle, uint8_t a);
using RadarDrawFn        = void(__cdecl *)();
using RadarToScreenFn    = void(__cdecl *)(rw::RwV2d *out, const rw::RwV2d *in);

VehHeadBeamFn     g_origVehHeadBeam     = nullptr;
VehHeadReflSglFn  g_origVehHeadReflSgl  = nullptr;
VehHeadReflTwinFn g_origVehHeadReflTwin = nullptr;
StoreShadowVehFn  g_origStoreShadowVeh  = nullptr;
RenderStoredShdFn g_origRenderStoredShd = nullptr;
CalcScreenCoorsFn g_origCoronaCalcCoors = nullptr;
DrawCoronaSprFn   g_origCoronaDrawSpr   = nullptr;
RadarDrawFn       g_origRadarDrawMap    = nullptr;
RadarDrawFn       g_origRadarDrawBlips  = nullptr;
RadarDrawFn       g_origHudDraw         = nullptr;

bool QueryHudRadarGeomSeh(float &cx, float &cy, float &rx, float &ry)
{
	__try {
		if (IsSquareRadarActive() || *reinterpret_cast<const uint8_t *>(gta::kMenuDrawRadarOrMap) != 0u)
			return false;
		auto fnXform = reinterpret_cast<RadarToScreenFn>(gta::kRadarTransformToScreen);
		const rw::RwV2d p0{ 0.0f, 0.0f }, px{ 1.0f, 0.0f }, py{ 0.0f, 1.0f };
		rw::RwV2d s0{}, sx{}, sy{};
		fnXform(&s0, &p0);
		fnXform(&sx, &px);
		fnXform(&sy, &py);
		cx = s0.u;
		cy = s0.v;
		rx = fabsf(sx.u - s0.u);
		ry = fabsf(sy.v - s0.v);
		return isfinite(cx) && isfinite(cy) && rx > 10.0f && ry > 10.0f;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return false;
	}
}

void __cdecl hkRadarDrawMap()
{
	float cx = 0, cy = 0, rx = 1, ry = 1;
	const bool active = g_dev && IsSubTickInterpActive() && QueryHudRadarGeomSeh(cx, cy, rx, ry);
	if (active) g_dev->SetRadarTransform(cx, cy, rx, ry, 1u);
	g_origRadarDrawMap();
	if (active) g_dev->SetRadarTransform(0.0f, 0.0f, 1.0f, 1.0f, 0u);
}

void __cdecl hkRadarDrawBlips()
{
	float cx = 0, cy = 0, rx = 1, ry = 1;
	const bool active = g_dev && IsSubTickInterpActive() && QueryHudRadarGeomSeh(cx, cy, rx, ry);
	if (active) g_dev->SetRadarTransform(cx, cy, rx, ry, 2u); // mode 2: rotate blips without scissor-clipping border icons
	g_origRadarDrawBlips();
	if (active) g_dev->SetRadarTransform(0.0f, 0.0f, 1.0f, 1.0f, 0u);
}

void __cdecl hkHudDraw()
{
	const bool active = g_dev && IsSubTickInterpActive();
	if (active) g_dev->SetRadarTransform(0.0f, 0.0f, 1.0f, 1.0f, 0x10u); // suppress World2D/RHW reproj on vanilla 2D HUD (crosshair, bars, etc.)
	g_origHudDraw();
	if (active) g_dev->SetRadarTransform(0.0f, 0.0f, 1.0f, 1.0f, 0x11u);
}

rw::RwV3d g_corWorldPos{}, g_corRawWorldPos{};
float     g_corScaleX = 0.0f, g_corScaleY = 0.0f, g_corScreenZ = 0.0f, g_corRawScreenZ = 0.0f;
bool      g_corValid  = false, g_corRawValid = false;

void __fastcall hkVehDoHeadLightBeam(void *veh, void *edx, int dummy, void *mat, uint8_t isRight)
{
	const uint32_t prev = g_activeIm3DMotionId;
	if (veh && g_dev && IsSubTickInterpActive())
		g_activeIm3DMotionId = MotionTracker::Instance().TrackEntity(veh, g_dev->CurrentFrameId());
	g_origVehHeadBeam(veh, edx, dummy, mat, isRight);
	g_activeIm3DMotionId = prev;
}

void __fastcall hkVehDoHeadLightReflSingle(void *veh, void *edx, void *mat)
{
	const uint16_t before = *reinterpret_cast<const uint16_t *>(gta::kShadowsStoredCount);
	g_origVehHeadReflSgl(veh, edx, mat);
	if (veh && g_dev && IsSubTickInterpActive()) {
		const uint16_t after = *reinterpret_cast<const uint16_t *>(gta::kShadowsStoredCount);
		if (after > before) {
			const uint32_t mid = MotionTracker::Instance().TrackEntity(veh, g_dev->CurrentFrameId());
			for (uint16_t i = before; i < after && i < 64u; ++i)
				g_shadowSlotMotion[i] = mid;
		}
	}
}

void __fastcall hkVehDoHeadLightReflTwin(void *veh, void *edx, void *mat, uint32_t flags, uint8_t left, uint8_t right)
{
	const uint16_t before = *reinterpret_cast<const uint16_t *>(gta::kShadowsStoredCount);
	g_origVehHeadReflTwin(veh, edx, mat, flags, left, right);
	if (veh && g_dev && IsSubTickInterpActive()) {
		const uint16_t after = *reinterpret_cast<const uint16_t *>(gta::kShadowsStoredCount);
		if (after > before) {
			const uint32_t mid = MotionTracker::Instance().TrackEntity(veh, g_dev->CurrentFrameId());
			for (uint16_t i = before; i < after && i < 64u; ++i)
				g_shadowSlotMotion[i] = mid;
		}
	}
}

void __cdecl hkStoreShadowForVehicle(void *veh, int vehType)
{
	const uint16_t before = *reinterpret_cast<const uint16_t *>(gta::kShadowsStoredCount);
	g_origStoreShadowVeh(veh, vehType);
	if (veh && g_dev && IsSubTickInterpActive()) {
		const uint16_t after = *reinterpret_cast<const uint16_t *>(gta::kShadowsStoredCount);
		if (after > before) {
			const uint32_t mid = MotionTracker::Instance().TrackEntity(veh, g_dev->CurrentFrameId());
			for (uint16_t i = before; i < after && i < 64u; ++i)
				g_shadowSlotMotion[i] = mid;
		}
	}
}

void __cdecl hkRenderStoredShadows()
{
	BuildStoredShadowMotionBoxes(g_shadowSlotMotion, 64u);
	g_inRenderStoredShadows = true;
	g_origRenderStoredShd();
	g_inRenderStoredShadows = false;
	ClearStoredShadowMotionBoxes();
	memset(g_shadowSlotMotion, 0, sizeof(g_shadowSlotMotion));
}

uint32_t ResolveCoronaMotionIdSeh(const rw::RwV3d &worldPos)
{
	if (!g_dev || !IsSubTickInterpActive()) return 0u;
	struct CoronaPrev { uint32_t id = 0; uint64_t frame = 0; float pos[3]{}; };
	static constexpr uint32_t kCorPrevSize = 1024u;
	static constexpr uint32_t kCorPrevMask = kCorPrevSize - 1u;
	static CoronaPrev s_corPrev[kCorPrevSize]{};
	__try {
		const uint64_t fid = g_dev->CurrentFrameId();
		struct ActiveCor { float wx, wy, wz; const void *ent; uint32_t id; };
		static const uint8_t *s_corBase = nullptr;
		static uint32_t s_corMax = 0u;
		static uint64_t s_corCacheFid = UINT64_MAX;
		static ActiveCor s_activeCors[1024]{};
		static uint32_t s_activeCnt = 0u;
		static uint32_t s_corCursor = 0u;

		if (s_corBase == nullptr) {
			const uint8_t *base = reinterpret_cast<const uint8_t *>(gta::kCoronasArray);
			uint32_t maxCoronas = 64u;
			const auto *code = reinterpret_cast<const uint8_t *>(0x006FAF41u);
			if (code[0] == 0xBFu) {
				uintptr_t ptrPlus38 = 0;
				memcpy(&ptrPlus38, code + 1, 4);
				if (ptrPlus38 >= 0x10038u)
					base = reinterpret_cast<const uint8_t *>(ptrPlus38 - 0x38u);
			}
			if (code[5] == 0xC7u && code[6] == 0x44u && code[7] == 0x24u && code[8] == 0x58u) {
				uint32_t cnt = 0; memcpy(&cnt, code + 9, 4);
				if (cnt >= 1u) maxCoronas = (cnt <= 1024u) ? cnt : 1024u;
			} else if (base != reinterpret_cast<const uint8_t *>(gta::kCoronasArray)) {
				maxCoronas = 512u; // Limit adjuster relocated aCoronas with non-standard count opcode
			}
			s_corBase = base;
			s_corMax  = maxCoronas;
		}
		if (s_corCacheFid != fid) {
			s_corCacheFid = fid;
			s_activeCnt   = 0u;
			s_corCursor   = 0u;
			for (uint32_t i = 0; i < s_corMax && s_activeCnt < 1024u; ++i) {
				const uint8_t *c = s_corBase + static_cast<size_t>(i) * 0x3Cu;
				const uint32_t id = *reinterpret_cast<const uint32_t *>(c + 0x0Cu);
				if (id == 0u) continue;
				const uint8_t *ent = *reinterpret_cast<const uint8_t *const *>(c + 0x38u);
				const float lx = *reinterpret_cast<const float *>(c + 0x00u);
				const float ly = *reinterpret_cast<const float *>(c + 0x04u);
				const float lz = *reinterpret_cast<const float *>(c + 0x08u);
				float wx = lx, wy = ly, wz = lz;
				const void *validEnt = nullptr;
				if (ent && reinterpret_cast<uintptr_t>(ent) >= 0x10000u) {
					validEnt = ent;
					const uint8_t *mat = *reinterpret_cast<const uint8_t *const *>(ent + 0x14u);
					if (mat && reinterpret_cast<uintptr_t>(mat) >= 0x10000u) {
						const auto *m = reinterpret_cast<const rw::RwMatrix *>(mat);
						wx = lx * m->right.x + ly * m->up.x + lz * m->at.x + m->pos.x;
						wy = lx * m->right.y + ly * m->up.y + lz * m->at.y + m->pos.y;
						wz = lx * m->right.z + ly * m->up.z + lz * m->at.z + m->pos.z;
					} else {
						wx += *reinterpret_cast<const float *>(ent + 0x04u);
						wy += *reinterpret_cast<const float *>(ent + 0x08u);
						wz += *reinterpret_cast<const float *>(ent + 0x0Cu);
					}
				}
				s_activeCors[s_activeCnt++] = { wx, wy, wz, validEnt, id };
			}
		}

		const void *bestEnt = nullptr;
		uint32_t bestId = 0u;
		float bestPos[3]{};
		float bestD2 = 0.09f; // <= 0.30 m radius (tight match to avoid stealing motion from neighboring cars)
		bool foundAny = false;
		// Fast O(1) sequential cursor check (CCoronas::Render iterates aCoronas in order).
		for (uint32_t step = 0; step < 2u && (s_corCursor + step) < s_activeCnt; ++step) {
			const auto &ac = s_activeCors[s_corCursor + step];
			const float dx = ac.wx - worldPos.x, dy = ac.wy - worldPos.y, dz = ac.wz - worldPos.z;
			const float d2 = dx * dx + dy * dy + dz * dz;
			if (d2 < 0.04f) {
				bestD2 = d2; bestEnt = ac.ent; bestId = ac.id;
				bestPos[0] = ac.wx; bestPos[1] = ac.wy; bestPos[2] = ac.wz;
				foundAny = true;
				s_corCursor = s_corCursor + step + 1u;
				break;
			}
		}
		if (!foundAny) {
			for (uint32_t i = 0; i < s_activeCnt; ++i) {
				const auto &ac = s_activeCors[i];
				const float dx = ac.wx - worldPos.x, dy = ac.wy - worldPos.y, dz = ac.wz - worldPos.z;
				const float d2 = dx * dx + dy * dy + dz * dz;
				if (d2 < bestD2) {
					bestD2 = d2; bestEnt = ac.ent; bestId = ac.id;
					bestPos[0] = ac.wx; bestPos[1] = ac.wy; bestPos[2] = ac.wz;
					foundAny = true;
					s_corCursor = i + 1u;
				}
			}
		}
		if (foundAny && bestEnt)
			return MotionTracker::Instance().TrackEntity(bestEnt, fid);
		if (foundAny && bestId != 0u) {
			// Unattached corona (streetlamps, traffic lights, server neons have ent == NULL):
			// only allow nearest-vehicle motion if this corona's own ID moved and aligns with the vehicle velocity!
			bool moved = false;
			float corDx = 0.0f, corDy = 0.0f, corDz = 0.0f;
			const uint32_t h0 = (bestId * 2654435761u) & kCorPrevMask;
			int freeSlot = -1;
			int oldestSlot = static_cast<int>(h0);
			uint64_t oldestFrame = UINT64_MAX;
			for (uint32_t probe = 0; probe < 32u; ++probe) {
				const uint32_t slot = (h0 + probe) & kCorPrevMask;
				CoronaPrev &cp = s_corPrev[slot];
				if (cp.id == bestId) {
					if (cp.frame < fid && fid - cp.frame <= 2u) {
						const float invDt = (fid - cp.frame == 2u) ? 0.5f : 1.0f;
						corDx = (bestPos[0] - cp.pos[0]) * invDt;
						corDy = (bestPos[1] - cp.pos[1]) * invDt;
						corDz = (bestPos[2] - cp.pos[2]) * invDt;
						moved = (corDx * corDx + corDy * corDy + corDz * corDz) > 1e-4f;
					}
					cp.frame = fid;
					cp.pos[0] = bestPos[0]; cp.pos[1] = bestPos[1]; cp.pos[2] = bestPos[2];
					freeSlot = -2;
					break;
				}
				if (cp.id == 0u) {
					if (freeSlot < 0) freeSlot = static_cast<int>(slot);
					break;
				}
				if (freeSlot < 0 && cp.frame + 4u < fid)
					freeSlot = static_cast<int>(slot);
				if (cp.frame < oldestFrame) {
					oldestFrame = cp.frame;
					oldestSlot = static_cast<int>(slot);
				}
			}
			if (freeSlot >= 0) {
				s_corPrev[freeSlot] = { bestId, fid, { bestPos[0], bestPos[1], bestPos[2] } };
			} else if (freeSlot == -1) {
				s_corPrev[oldestSlot] = { bestId, fid, { bestPos[0], bestPos[1], bestPos[2] } };
			}
			if (!moved)
				return 0u;
			return MotionTracker::Instance().FindNearestMovingMotionIdByVelocity(
				bestPos[0], bestPos[1], bestPos[2], corDx, corDy, corDz, 16.0f);
		}
		return 0u;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		return 0u;
	}
}

uint8_t __cdecl hkCoronaCalcRawCoors(const rw::RwV3d *inPos, rw::RwV3d *outPos, float *outW, float *outH, uint8_t checkFar, uint8_t checkNear)
{
	const uint8_t ok = g_origCoronaCalcCoors(inPos, outPos, outW, outH, checkFar, checkNear);
	if (ok && inPos && outPos && outPos->z > 0.05f) { g_corRawWorldPos = *inPos; g_corRawScreenZ = outPos->z; g_corRawValid = true; }
	else g_corRawValid = false;
	return ok;
}

uint8_t __cdecl hkCoronaCalcScreenCoors(const rw::RwV3d *inPos, rw::RwV3d *outPos, float *outW, float *outH, uint8_t checkFar, uint8_t checkNear)
{
	const uint8_t ok = g_origCoronaCalcCoors(inPos, outPos, outW, outH, checkFar, checkNear);
	if (ok && inPos && outPos && outW && outH && *outW > 1e-4f && *outH > 1e-4f) {
		g_corWorldPos = *inPos; g_corScreenZ = outPos->z; g_corScaleX = *outW; g_corScaleY = *outH; g_corValid = true;
	} else g_corValid = false;
	return ok;
}

mc::gfx::D11Texture9 *ExtractStage0RwTexture();

uint16_t FloatToHalfIm3D(float f)
{
	uint32_t x = 0; memcpy(&x, &f, 4);
	const uint32_t sign = (x >> 16u) & 0x8000u;
	int32_t  exp  = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127;
	uint32_t mant = x & 0x007FFFFFu;
	if (exp == 128 && mant != 0u) return 0u;
	if (exp < -14) return static_cast<uint16_t>(sign);
	mant += 0x00001000u;
	if (mant & 0x00800000u) { mant = 0u; ++exp; }
	if (exp > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
	return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 15) << 10u) | (mant >> 13u));
}

void __cdecl hkCoronaDrawSprite(float sx, float sy, float sz, float halfW, float halfH,
                                uint8_t r, uint8_t g, uint8_t b, int16_t intensity, float rhw, float angle, uint8_t a)
{
	if (!g_dev || !g_cfg.retainedIm3D || !IsSubTickInterpActive() || !g_corValid ||
	    g_corScaleX <= 1e-4f || g_corScaleY <= 1e-4f ||
	    g_dev->HasCustomShadersBound() || !g_dev->IsRenderingToMainTarget() ||
	    g_verts.size() + 4u >= mc::gfx::RetainedGpuRenderer::kIm3DVbMaxVerts ||
	    g_indices.size() + 6u >= mc::gfx::RetainedGpuRenderer::kIm3DIbMaxIndices) {
		g_corValid = false; g_corRawValid = false;
		g_origCoronaDrawSpr(sx, sy, sz, halfW, halfH, r, g, b, intensity, rhw, angle, a);
		return;
	}
	if (halfW <= 0.0f || halfH <= 0.0f) { g_corValid = false; g_corRawValid = false; return; }

	// Match exact CSprite::RenderOneXLUSprite_Rotate_Aspect (0x70D490) near-clip fade & intensity modulation.
	int cr = r, cg = g, cb = b, ci = static_cast<int>(intensity);
	if (sz < 2.3f) {
		if (sz <= 1.3f) { g_corValid = false; return; }
		const int fade = static_cast<int>((sz - 1.3f) * 255.0f);
		cr = (cr * fade) >> 8; cg = (cg * fade) >> 8; cb = (cb * fade) >> 8; ci = (ci * fade) >> 8;
	}
	if (ci <= 0) { g_corValid = false; return; }
	cr = (std::clamp)((cr * ci) >> 8, 0, 255);
	cg = (std::clamp)((cg * ci) >> 8, 0, 255);
	cb = (std::clamp)((cb * ci) >> 8, 0, 255);

	FlushLeafCaptureRigidAndSkinned();
	if ((*reinterpret_cast<const uint32_t *>(gta::kRwD3D9DirtyRsCount) |
	     *reinterpret_cast<const uint32_t *>(gta::kRwD3D9DirtyTssCount)) != 0u) {
		reinterpret_cast<void(__cdecl *)()>(gta::kRwD3D9RenderStateFlush)();
	}
	const auto &rs = g_dev->SnapshotRetainedRenderStates();
	if (rs.alphaBlend && rs.dstBlend == D3DBLEND_ONE && (cr | cg | cb) == 0) { g_corValid = false; return; }
	const bool blendOk = !rs.alphaBlend || ((rs.blendOp == D3DBLENDOP_ADD || rs.blendOp == 0u) &&
		((rs.srcBlend == D3DBLEND_SRCALPHA && (rs.dstBlend == D3DBLEND_INVSRCALPHA || rs.dstBlend == D3DBLEND_ONE)) ||
		 (rs.srcBlend == D3DBLEND_ONE && rs.dstBlend == D3DBLEND_ONE) ||
		 (rs.srcBlend == D3DBLEND_ZERO && rs.dstBlend == D3DBLEND_ONE)));
	const bool zFuncOk = !rs.zEnable || rs.zFunc == D3DCMP_LESSEQUAL || rs.zFunc == D3DCMP_LESS || rs.zFunc == D3DCMP_ALWAYS;
	mc::gfx::D11Texture9 *pTex = ExtractStage0RwTexture();
	ID3D11ShaderResourceView *srv = pTex ? pTex->Srv() : nullptr;
	if (!srv || !blendOk || !zFuncOk || rs.stencilEnable || (rs.colorWriteMask & 0xFu) != 0xFu) {
		g_corValid = false;
		g_origCoronaDrawSpr(sx, sy, sz, halfW, halfH, r, g, b, intensity, rhw, angle, a);
		return;
	}
	g_dev->RetainTextureInCmd(pTex);

	const uint32_t bgra = (static_cast<uint32_t>(a) << 24u) | (static_cast<uint32_t>(cr) << 16u) |
	                      (static_cast<uint32_t>(cg) << 8u) | static_cast<uint32_t>(cb);
	const rw::RwV3d usePos = g_corRawValid ? g_corRawWorldPos : g_corWorldPos;
	const float useZ = (g_corRawValid && g_corRawScreenZ > 0.05f) ? g_corRawScreenZ : ((sz > 0.05f) ? sz : g_corScreenZ);
	float pxX = 0.0f, pxY = 0.0f; g_dev->GetCoronaProjScale(pxX, pxY);
	const float worldRx = (std::clamp)((pxX > 1.0f && useZ > 0.05f) ? (halfW * useZ / pxX) : (halfW / g_corScaleX), 0.005f, 60.0f);
	const float worldRy = (std::clamp)((pxY > 1.0f && useZ > 0.05f) ? (halfH * useZ / pxY) : (halfH / g_corScaleY), 0.005f, 60.0f);
	const float sa = sinf(angle), ca = cosf(angle);
	const uint32_t mid = ResolveCoronaMotionIdSeh(usePos);

	const uint32_t bv = static_cast<uint32_t>(g_verts.size()), bi = static_cast<uint32_t>(g_indices.size());
	static constexpr float uv[4][2] = { { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 1.0f, 1.0f }, { 0.0f, 1.0f } };
	for (int k = 0; k < 4; ++k) {
		const float rx = (uv[k][0] * 2.0f - 1.0f) * worldRx, ry = (uv[k][1] * 2.0f - 1.0f) * worldRy;
		const float dx = rx * ca + ry * sa, dy = -rx * sa + ry * ca;
		const uint32_t pk = static_cast<uint32_t>(FloatToHalfIm3D(dx)) | (static_cast<uint32_t>(FloatToHalfIm3D(dy)) << 16u);
		mc::gfx::WorldIm3DVertex v{};
		v.posW[0] = usePos.x; v.posW[1] = usePos.y; v.posW[2] = usePos.z;
		v.bgra = bgra; v.u = uv[k][0]; v.v = uv[k][1]; memcpy(&v.zBias, &pk, 4); v.motionId = mid;
		g_verts.push_back(v);
	}
	g_indices.push_back(bv + 0u); g_indices.push_back(bv + 1u); g_indices.push_back(bv + 2u);
	g_indices.push_back(bv + 0u); g_indices.push_back(bv + 2u); g_indices.push_back(bv + 3u);

	mc::gfx::Im3DDrawSubmit d{}; d.startIndex = bi; d.indexCount = 6u; d.srv = srv;
	uint32_t fl = 1u | 64u; // textured + 3D GPU billboard
	if (rs.alphaTest)            fl |= 8u;
	if (rs.fogEnable)            fl |= 16u;
	if (rs.stage0ClampUV)        fl |= 32u;
	if (rs.zEnable && g_corRawValid) {
		const float nc = (std::clamp)(g_corRawScreenZ - sz, 0.0f, 5.10f);
		const uint32_t ncQ = (std::min)(255u, static_cast<uint32_t>(nc * 50.0f + 0.5f));
		if (ncQ > 0u) fl |= 256u | (ncQ << 16u); // exact Z-only corona m_fNearClip bias (0.02m steps)
	}
	if (rs.alphaBlend && rs.dstBlend == D3DBLEND_ONE) fl |= 512u; // additive fog -> fade to black
	d.flags = fl; d.alphaRef = rs.alphaTest ? rs.alphaRefF : 0.0f;
	d.zEnable = rs.zEnable ? 1u : 0u; d.zWrite = 0u; d.zFunc = static_cast<uint8_t>(rs.zFunc & 0xFFu);
	d.alphaBlend = rs.alphaBlend ? 1u : 0u; d.srcBlend = static_cast<uint8_t>(rs.srcBlend & 0xFFu); d.dstBlend = static_cast<uint8_t>(rs.dstBlend & 0xFFu);
	d.cullMode = 1u; g_draws.push_back(d); g_corValid = false; g_corRawValid = false;
}

// RenderWare RwPrimitiveType values: 3=TRILIST, 4=TRISTRIP, 5=TRIFAN.
constexpr uint32_t kRwPrimTriList  = 3u;
constexpr uint32_t kRwPrimTriStrip = 4u;
constexpr uint32_t kRwPrimTriFan   = 5u;

bool IsSupportedIm3DState(const mc::gfx::ProxyD3D11Device9::RetainedRenderStates &rs, bool wantBlend, bool hasTex)
{
	if (rs.stencilEnable || rs.alphaFuncUnsupported || (rs.colorWriteMask & 0xFu) != 0xFu)
		return false;
	if (rs.zEnable && rs.zFunc != D3DCMP_LESSEQUAL && rs.zFunc != D3DCMP_LESS && rs.zFunc != D3DCMP_ALWAYS)
		return false;
	// Flat no-depth sky curtains (SkyGrad textured or vanilla CClouds::RenderSkyPolys opaque untextured)
	// stay on FFP 3D with simView so fast 1000Hz camera spins never rotate the sky off-screen into black bars.
	if (!rs.zEnable && !rs.zWrite && (hasTex || !rs.alphaBlend))
		return false;
	if (rs.stage1ColorOp > D3DTOP_DISABLE)
		return false;
	if (hasTex) {
		if (rs.stage0Ttf != D3DTTFF_DISABLE || (rs.stage0Tci & 0xFFFF0000u) != 0u)
			return false;
		// PsRetainedIm3D implements standard TEXTURE * DIFFUSE only; any custom op/arg (e.g. SkyGrad
		// D3DTA_TFACTOR grain dither or SELECTARG2) must fall back to full D3D9 FFP pixel shader.
		if (rs.stage0ColorOp != D3DTOP_MODULATE)
			return false;
		const uint32_t a1 = rs.stage0ColorArg1 & D3DTA_SELECTMASK;
		const uint32_t a2 = rs.stage0ColorArg2 & D3DTA_SELECTMASK;
		const bool stdMod = (a1 == D3DTA_TEXTURE && a2 == D3DTA_DIFFUSE) ||
		                    (a1 == D3DTA_DIFFUSE && a2 == D3DTA_TEXTURE);
		if (!stdMod || (rs.stage0ColorArg1 & ~D3DTA_SELECTMASK) != 0u ||
		    (rs.stage0ColorArg2 & ~D3DTA_SELECTMASK) != 0u) {
			return false;
		}
		const uint32_t aop = rs.stage0AlphaOp;
		if (aop != D3DTOP_MODULATE && (wantBlend || aop != D3DTOP_DISABLE))
			return false;
	}
	if (wantBlend) {
		if (rs.blendOp != D3DBLENDOP_ADD && rs.blendOp != 0u)
			return false;
		const bool okAlpha   = (rs.srcBlend == D3DBLEND_SRCALPHA && rs.dstBlend == D3DBLEND_INVSRCALPHA);
		const bool okAdd     = (rs.srcBlend == D3DBLEND_SRCALPHA && rs.dstBlend == D3DBLEND_ONE);
		const bool okAddOne  = (rs.srcBlend == D3DBLEND_ONE      && rs.dstBlend == D3DBLEND_ONE);
		const bool okNoColor = (rs.srcBlend == D3DBLEND_ZERO     && rs.dstBlend == D3DBLEND_ONE);
		if (!okAlpha && !okAdd && !okAddOne && !okNoColor)
			return false;
	}
	return true;
}

mc::gfx::D11Texture9 *ExtractStage0RwTexture()
{
	// Match vanilla rxD3D9SubmitNode (nodeD3D9SubmitNoLight.c:310): _rwD3D9RWGetRasterStage(0)
	// is the authoritative source for whether Im3D is textured. Reading RW's raster directly
	// makes Im3DCapture immune to external overlays (SAMPFUNCS console / mimgui / ID3DXSprite)
	// leaving a stale texture & COLOROP=MODULATE on D3D9 stage 0 while RW's cache holds NULL.
	auto fnGetRaster = reinterpret_cast<rw::RwRaster *(__cdecl *)(uint32_t)>(gta::kRwD3D9GetRasterStage);
	const rw::RwRaster *raster = fnGetRaster(0u);
	if (!raster || !g_dev || reinterpret_cast<uintptr_t>(raster) < 0x10000u)
		return nullptr;

	static int32_t s_extOff = 0;
	if (s_extOff <= 0) {
		SafeReadBytes(reinterpret_cast<const void *>(gta::kRwD3D9RasterExtOffset), &s_extOff, 4);
		if (s_extOff <= 0) return nullptr;
	}

	const auto *ext = reinterpret_cast<const rw::RwD3D9RasterExt *>(
		reinterpret_cast<const uint8_t *>(raster) + s_extOff);
	if (!ext->texture)
		return nullptr;

	IDirect3DDevice9 *rwDev = *reinterpret_cast<IDirect3DDevice9 * const *>(gta::kRwD3D9Device);
	bool swapped = false;
	return g_dev->ResolveExternalTexture(static_cast<IDirect3DTexture9 *>(ext->texture), rwDev, swapped);
}

void AppendDrawRecord(const mc::gfx::ProxyD3D11Device9::RetainedRenderStates &rs,
                      bool wantBlend, uint32_t idxStart, uint32_t idxCount)
{
	if (idxCount == 0 || !g_dev) return;

	mc::gfx::D11Texture9 *pTex = ((g_curFlags & rw::kIm3DVertexUv) != 0u) ? ExtractStage0RwTexture() : nullptr;
	ID3D11ShaderResourceView *srv = pTex ? pTex->Srv() : nullptr;
	const bool useTex = (srv != nullptr);
	if (useTex)
		g_dev->RetainTextureInCmd(pTex);

	mc::gfx::Im3DDrawSubmit d{};
	d.startIndex = idxStart;
	d.indexCount = idxCount;
	d.srv        = srv;
	uint32_t fl  = 0;
	if (useTex)                                   fl |= 1u;
	if (rs.alphaTest)                             fl |= 8u;
	if (rs.fogEnable)                             fl |= 16u;
	if (rs.stage0ClampUV)                         fl |= 32u;
	if (g_inRenderStoredShadows)                  fl |= 128u;
	if (wantBlend && rs.dstBlend == D3DBLEND_ONE) fl |= 512u; // additive blend -> fog fades to black, never fogColor
	d.flags      = fl;
	d.alphaRef   = rs.alphaRefF;
	d.zEnable    = rs.zEnable ? 1u : 0u;
	d.zWrite     = (rs.zEnable && rs.zWrite) ? 1u : 0u;
	d.zFunc      = static_cast<uint8_t>(rs.zFunc & 0xFFu);
	d.alphaBlend = wantBlend ? 1u : 0u;
	d.srcBlend   = static_cast<uint8_t>(rs.srcBlend & 0xFFu);
	d.dstBlend   = static_cast<uint8_t>(rs.dstBlend & 0xFFu);
	d.cullMode   = (rs.cullMode <= D3DCULL_NONE) ? 1u : ((rs.cullMode == D3DCULL_CW) ? 2u : 0u);
	g_draws.push_back(d);
	g_curBlockHasDraws = true;
}

bool FallbackToOrigIm3D()
{
	if (!g_curBlockHasDraws)
		g_verts.resize(g_curBaseVert);
	g_capturing        = false;
	g_curBlockHasDraws = false;
	FlushIm3DBatch();
	return g_origTransform(g_rawVerts, g_curNumVerts, g_rawLtm, g_curFlags) != nullptr;
}

void *__cdecl hkRwIm3DTransform(rw::RwIm3DVertex *verts, uint32_t numVerts, rw::RwMatrix *ltm, uint32_t flags)
{
	if (!g_dev || !g_cfg.retainedIm3D || SentinelLevel() < DegradeLevel::kL3CoupledRetained ||
	    !verts || numVerts == 0 || numVerts > 65536u ||
	    g_dev->HasCustomShadersBound() || !g_dev->IsRenderingToMainTarget()) {
		FlushLeafCaptureBatch();
		g_capturing = false;
		return g_origTransform(verts, numVerts, ltm, flags);
	}

	// Preserve exact draw order: flush any pending rigid/skinned world draws before starting Im3D (water/shadows/FX).
	FlushLeafCaptureRigidAndSkinned();

	if (g_verts.size() + numVerts >= mc::gfx::RetainedGpuRenderer::kIm3DVbMaxVerts)
		FlushIm3DBatch();

	if ((*reinterpret_cast<const uint32_t *>(gta::kRwD3D9DirtyRsCount) |
	     *reinterpret_cast<const uint32_t *>(gta::kRwD3D9DirtyTssCount)) != 0u) {
		reinterpret_cast<void(__cdecl *)()>(gta::kRwD3D9RenderStateFlush)();
	}
	const auto &rs = g_dev->SnapshotRetainedRenderStates();
	const uint32_t base = static_cast<uint32_t>(g_verts.size());
	g_verts.resize(base + numVerts);
	g_curBlockHasDraws = false;

	const float zBias = (rs.depthBias < 0.0f) ? (-rs.depthBias * 0.0002f) : 0.0f;
	const uint32_t activeMid = g_activeIm3DMotionId ? g_activeIm3DMotionId : g_dev->CurPassthroughMotionId();
	g_curAllowNearFx = (!g_inRenderStoredShadows && activeMid == 0u && numVerts <= 2048u &&
	                    rs.alphaBlend && !rs.zWrite &&
	                    (rs.dstBlend == D3DBLEND_ONE || rs.dstBlend == D3DBLEND_INVSRCALPHA) &&
	                    IsSubTickInterpActive());
	struct Im3DPackCtx {
		const rw::RwIm3DVertex   *src;
		mc::gfx::WorldIm3DVertex *dst;
		const rw::RwMatrix       *ltm;
		float                     zBias;
		uint32_t                  activeMid;
	} pctx{ verts, g_verts.data() + base, ltm, zBias, activeMid };
	JobSystem::Instance().ParallelFor(numVerts, 8192u, [](uint32_t begin, uint32_t end, void *p) {
		const auto &c = *static_cast<const Im3DPackCtx *>(p);
		if (c.ltm) {
			const rw::RwMatrix &m = *c.ltm;
			for (uint32_t i = begin; i < end; ++i) {
				const auto &s = c.src[i];
				auto &d = c.dst[i];
				d.posW[0]  = s.x * m.right.x + s.y * m.up.x + s.z * m.at.x + m.pos.x;
				d.posW[1]  = s.x * m.right.y + s.y * m.up.y + s.z * m.at.y + m.pos.y;
				d.posW[2]  = s.x * m.right.z + s.y * m.up.z + s.z * m.at.z + m.pos.z;
				d.bgra     = s.color;
				d.u        = s.u;
				d.v        = s.v;
				d.zBias    = c.zBias;
				d.motionId = c.activeMid;
			}
		} else {
			for (uint32_t i = begin; i < end; ++i) {
				const auto &s = c.src[i];
				auto &d = c.dst[i];
				d.posW[0]  = s.x; d.posW[1] = s.y; d.posW[2] = s.z;
				d.bgra     = s.color;
				d.u        = s.u;
				d.v        = s.v;
				d.zBias    = c.zBias;
				d.motionId = c.activeMid;
			}
		}
	}, &pctx);

	g_capturing   = true;
	g_curBaseVert = base;
	g_curNumVerts = numVerts;
	g_curFlags    = flags;
	g_rawVerts    = verts;
	g_rawLtm      = ltm;
	return verts;
}

int32_t __cdecl hkRwIm3DRenderIndexedPrimitive(uint32_t primType, uint16_t *indices, int32_t numIndices)
{
	if (!g_capturing)
		return g_origRenderIdx(primType, indices, numIndices);

	if (primType != kRwPrimTriList && primType != kRwPrimTriStrip && primType != kRwPrimTriFan) {
		// Fall back cleanly to RW for lines/points (ropes, laser beams) without dropping them.
		if (FallbackToOrigIm3D())
			return g_origRenderIdx(primType, indices, numIndices);
		return 0;
	}
	if (!indices || numIndices < 3)
		return 1;

	// Flush RW lazy state BEFORE appending indices so we can safely fall back if state is unsupported.
	if ((*reinterpret_cast<const uint32_t *>(gta::kRwD3D9DirtyRsCount) |
	     *reinterpret_cast<const uint32_t *>(gta::kRwD3D9DirtyTssCount)) != 0u) {
		g_inIm3DCapture = true;
		reinterpret_cast<void(__cdecl *)()>(gta::kRwD3D9RenderStateFlush)();
		g_inIm3DCapture = false;
	}
	const auto &rs = g_dev->SnapshotRetainedRenderStates();
	const bool wantBlend = rs.alphaBlend && ((g_curFlags & rw::kIm3DAllOpaque) == 0u);
	auto fnGetRaster = reinterpret_cast<rw::RwRaster *(__cdecl *)(uint32_t)>(gta::kRwD3D9GetRasterStage);
	const bool hasTex = ((g_curFlags & rw::kIm3DVertexUv) != 0u) && (fnGetRaster(0u) != nullptr);
	const uint32_t n = static_cast<uint32_t>(numIndices);
	const uint32_t estIndices = (primType == kRwPrimTriList) ? n : ((n >= 2u) ? (n - 2u) * 3u : 0u);
	if (g_dev->HasCustomShadersBound() || !IsSupportedIm3DState(rs, wantBlend, hasTex) ||
	    g_indices.size() + estIndices > mc::gfx::RetainedGpuRenderer::kIm3DIbMaxIndices) {
		if (FallbackToOrigIm3D())
			return g_origRenderIdx(primType, indices, numIndices);
		return 0;
	}

	const uint32_t idxStart = static_cast<uint32_t>(g_indices.size());
	if (primType == kRwPrimTriList) {
		if (g_inRenderStoredShadows && g_activeIm3DMotionId == 0u && HasActiveShadowMotionBoxes()) {
			ApplyStoredShadowMotionToMesh(g_verts.data() + g_curBaseVert, g_curNumVerts, indices, n);
		} else if (g_curAllowNearFx) {
			if (g_curNumVerts >= 4u && (g_curNumVerts & 3u) == 0u && n == (g_curNumVerts >> 2u) * 6u)
				ApplyVerifiedQuadParticleMotion(g_verts.data() + g_curBaseVert, g_curNumVerts, indices, n, g_dev->CurrentFrameId());
			else if (g_curNumVerts <= 16u && (n != g_curNumVerts || !ApplyUnindexedQuadParticleMotion(g_verts.data() + g_curBaseVert, g_curNumVerts, g_dev->CurrentFrameId())))
				ApplyIm3DStripParticleMotion(g_verts.data() + g_curBaseVert, g_curNumVerts, g_dev->CurrentFrameId());
		}
		for (uint32_t i = 0; i + 2u < n; i += 3u) {
			g_indices.push_back(g_curBaseVert + indices[i + 0u]);
			g_indices.push_back(g_curBaseVert + indices[i + 1u]);
			g_indices.push_back(g_curBaseVert + indices[i + 2u]);
		}
	} else if (primType == kRwPrimTriStrip) {
		if (g_curAllowNearFx && (primType != kRwPrimTriList || !ApplyUnindexedQuadParticleMotion(g_verts.data() + g_curBaseVert, g_curNumVerts, g_dev->CurrentFrameId())))
		ApplyIm3DStripParticleMotion(g_verts.data() + g_curBaseVert, g_curNumVerts, g_dev->CurrentFrameId());
		for (uint32_t i = 0; i + 2u < n; ++i) {
			const uint32_t i0 = indices[i], i1 = indices[i + 1], i2 = indices[i + 2];
			if (i0 == i1 || i1 == i2 || i0 == i2) continue;
			if ((i & 1u) == 0u) {
				g_indices.push_back(g_curBaseVert + i0);
				g_indices.push_back(g_curBaseVert + i1);
				g_indices.push_back(g_curBaseVert + i2);
			} else {
				g_indices.push_back(g_curBaseVert + i0);
				g_indices.push_back(g_curBaseVert + i2);
				g_indices.push_back(g_curBaseVert + i1);
			}
		}
	} else { // kRwPrimTriFan
		if (g_curAllowNearFx && (primType != kRwPrimTriList || !ApplyUnindexedQuadParticleMotion(g_verts.data() + g_curBaseVert, g_curNumVerts, g_dev->CurrentFrameId())))
		ApplyIm3DStripParticleMotion(g_verts.data() + g_curBaseVert, g_curNumVerts, g_dev->CurrentFrameId());
		const uint32_t r = g_curBaseVert + indices[0];
		for (uint32_t i = 1u; i + 1u < n; ++i) {
			g_indices.push_back(r);
			g_indices.push_back(g_curBaseVert + indices[i]);
			g_indices.push_back(g_curBaseVert + indices[i + 1u]);
		}
	}

	AppendDrawRecord(rs, wantBlend, idxStart, static_cast<uint32_t>(g_indices.size()) - idxStart);
	return 1;
}

int32_t __cdecl hkRwIm3DRenderPrimitive(uint32_t primType)
{
	if (!g_capturing)
		return g_origRenderPrim(primType);

	if (primType != kRwPrimTriList && primType != kRwPrimTriStrip && primType != kRwPrimTriFan) {
		if (FallbackToOrigIm3D())
			return g_origRenderPrim(primType);
		return 0;
	}
	if (g_curNumVerts < 3u)
		return 1;

	if ((*reinterpret_cast<const uint32_t *>(gta::kRwD3D9DirtyRsCount) |
	     *reinterpret_cast<const uint32_t *>(gta::kRwD3D9DirtyTssCount)) != 0u) {
		g_inIm3DCapture = true;
		reinterpret_cast<void(__cdecl *)()>(gta::kRwD3D9RenderStateFlush)();
		g_inIm3DCapture = false;
	}
	const auto rs = g_dev->SnapshotRetainedRenderStates();
	const bool wantBlend = rs.alphaBlend && ((g_curFlags & rw::kIm3DAllOpaque) == 0u);
	auto fnGetRaster = reinterpret_cast<rw::RwRaster *(__cdecl *)(uint32_t)>(gta::kRwD3D9GetRasterStage);
	const bool hasTex = ((g_curFlags & rw::kIm3DVertexUv) != 0u) && (fnGetRaster(0u) != nullptr);
	const uint32_t estIndices = (primType == kRwPrimTriList) ? g_curNumVerts : ((g_curNumVerts - 2u) * 3u);
	if (g_dev->HasCustomShadersBound() || !IsSupportedIm3DState(rs, wantBlend, hasTex) ||
	    g_indices.size() + estIndices > mc::gfx::RetainedGpuRenderer::kIm3DIbMaxIndices) {
		if (FallbackToOrigIm3D())
			return g_origRenderPrim(primType);
		return 0;
	}

	const uint32_t idxStart = static_cast<uint32_t>(g_indices.size());
	if (g_curAllowNearFx && (primType != kRwPrimTriList || !ApplyUnindexedQuadParticleMotion(g_verts.data() + g_curBaseVert, g_curNumVerts, g_dev->CurrentFrameId())))
		ApplyIm3DStripParticleMotion(g_verts.data() + g_curBaseVert, g_curNumVerts, g_dev->CurrentFrameId());
	if (primType == kRwPrimTriList) {
		for (uint32_t i = 0; i + 2u < g_curNumVerts; i += 3u) {
			g_indices.push_back(g_curBaseVert + i + 0u);
			g_indices.push_back(g_curBaseVert + i + 1u);
			g_indices.push_back(g_curBaseVert + i + 2u);
		}
	} else if (primType == kRwPrimTriStrip) {
		for (uint32_t i = 0; i + 2u < g_curNumVerts; ++i) {
			if ((i & 1u) == 0u) {
				g_indices.push_back(g_curBaseVert + i + 0u);
				g_indices.push_back(g_curBaseVert + i + 1u);
				g_indices.push_back(g_curBaseVert + i + 2u);
			} else {
				g_indices.push_back(g_curBaseVert + i + 0u);
				g_indices.push_back(g_curBaseVert + i + 2u);
				g_indices.push_back(g_curBaseVert + i + 1u);
			}
		}
	} else {
		for (uint32_t i = 1u; i + 1u < g_curNumVerts; ++i) {
			g_indices.push_back(g_curBaseVert);
			g_indices.push_back(g_curBaseVert + i);
			g_indices.push_back(g_curBaseVert + i + 1u);
		}
	}

	AppendDrawRecord(rs, wantBlend, idxStart, static_cast<uint32_t>(g_indices.size()) - idxStart);
	return 1;
}

int32_t __cdecl hkRwIm3DRenderLine(int32_t vert1, int32_t vert2)
{
	if (!g_capturing)
		return g_origRenderLine(vert1, vert2);
	if (FallbackToOrigIm3D())
		return g_origRenderLine(vert1, vert2);
	return 0;
}

int32_t __cdecl hkRwIm3DRenderTriangle(int32_t vert1, int32_t vert2, int32_t vert3)
{
	if (!g_capturing)
		return g_origRenderTri(vert1, vert2, vert3);
	if (FallbackToOrigIm3D())
		return g_origRenderTri(vert1, vert2, vert3);
	return 0;
}

int32_t __cdecl hkRwIm3DEnd()
{
	if (g_capturing) {
		g_capturing = false;
		return 1;
	}
	return g_origEnd();
}

} // namespace

void FlushIm3DBatch()
{
	if (!g_dev || g_draws.empty() || g_inIm3DCapture) return;
	MotionTracker::Instance().FlushToDevice(g_dev);
	mc::gfx::RetainedFrameEnv env{};
	g_dev->FillRetainedFrameEnv(env);
	g_dev->SubmitRetainedIm3DBatch(env, g_verts.data(), static_cast<uint32_t>(g_verts.size()),
	                               g_indices.data(), static_cast<uint32_t>(g_indices.size()),
	                               g_draws.data(), static_cast<uint32_t>(g_draws.size()));
	g_verts.clear();
	g_indices.clear();
	g_draws.clear();
	InvalidateRwVertexCache(true);
}

void ResetIm3DCapture()
{
	g_capturing = false;
	g_verts.clear();
	g_indices.clear();
	g_draws.clear();
	InvalidateRwVertexCache(true);
}

bool InstallIm3DCapture(mc::gfx::ProxyD3D11Device9 *dev)
{
	if (g_installed || !dev || !g_cfg.retainedIm3D || !IsGta10US() ||
	    SentinelLevel() < DegradeLevel::kL3CoupledRetained) {
		return false;
	}
	g_dev = dev;
	g_verts.reserve(16384);
	g_indices.reserve(32768);
	g_draws.reserve(512);

	static constexpr uint8_t kExpTransform[7] = { 0x8B, 0x44, 0x24, 0x08, 0x83, 0xEC, 0x08 };
	static constexpr uint8_t kExpIdx[5]       = { 0xA1, 0x78, 0xC0, 0xC9, 0x00 };
	static constexpr uint8_t kExpPrim[6]      = { 0x8B, 0x0D, 0x24, 0x7B, 0xC9, 0x00 };
	static constexpr uint8_t kExpLine[5]      = { 0x83, 0xEC, 0x08, 0x56, 0x57 };
	static constexpr uint8_t kExpTri[6]       = { 0x8B, 0x0D, 0x24, 0x7B, 0xC9, 0x00 };
	static constexpr uint8_t kExpEnd[6]       = { 0x8B, 0x15, 0x78, 0xC0, 0xC9, 0x00 };

	const bool okT = PatchTrampoline(gta::kRwIm3DTransform, 7, kExpTransform, reinterpret_cast<void *>(&hkRwIm3DTransform), reinterpret_cast<void **>(&g_origTransform));
	const bool okI = PatchTrampoline(gta::kRwIm3DRenderIndexedPrim, 5, kExpIdx, reinterpret_cast<void *>(&hkRwIm3DRenderIndexedPrimitive), reinterpret_cast<void **>(&g_origRenderIdx));
	const bool okP = PatchTrampoline(gta::kRwIm3DRenderPrim, 6, kExpPrim, reinterpret_cast<void *>(&hkRwIm3DRenderPrimitive), reinterpret_cast<void **>(&g_origRenderPrim));
	const bool okL = PatchTrampoline(gta::kRwIm3DRenderLine, 5, kExpLine, reinterpret_cast<void *>(&hkRwIm3DRenderLine), reinterpret_cast<void **>(&g_origRenderLine));
	const bool okR = PatchTrampoline(gta::kRwIm3DRenderTriangle, 6, kExpTri, reinterpret_cast<void *>(&hkRwIm3DRenderTriangle), reinterpret_cast<void **>(&g_origRenderTri));
	const bool okE = PatchTrampoline(gta::kRwIm3DEnd, 6, kExpEnd, reinterpret_cast<void *>(&hkRwIm3DEnd), reinterpret_cast<void **>(&g_origEnd));

	g_installed  = okT && okI && okP && okE;
	g_hasSkyGrad = (GetModuleHandleA("skygrad.asi") != nullptr);

	bool okBeam = false, okReflS = false, okReflT = false, okShdVeh = false, okRndShd = false, okCor = false;
	bool okRadMap = false, okRadBlips = false, okHud = false;
	if (g_installed) {
		static constexpr uint8_t kExpRadMap[6]   = { 0x83, 0xEC, 0x2C, 0x53, 0x55, 0x56 };
		static constexpr uint8_t kExpRadBlips[6] = { 0x55, 0x8B, 0xEC, 0x83, 0xE4, 0xF8 };
		static constexpr uint8_t kExpHudDraw[7]  = { 0x80, 0x3D, 0x88, 0x30, 0xA4, 0x00, 0x01 };
		okRadMap = PatchTrampoline(gta::kRadarDrawMap, 6, kExpRadMap, reinterpret_cast<void *>(&hkRadarDrawMap), reinterpret_cast<void **>(&g_origRadarDrawMap));
		// Check CHud::DrawRadar -> jmp CRadar::DrawBlips tail-jump first in case a mod redirected it away from 0x588050,
		// otherwise hook 0x588050 (chaining E9/EB-F9/push-ret/jmp-[mem]) and fall back to the tail-jump on exotic prologues.
		uint8_t curBlipJmp[5]{};
		uintptr_t tailTgt = 0;
		const bool hasTailJmp = SafeReadBytes(reinterpret_cast<const void *>(gta::kHudDrawRadarJmpBlips), curBlipJmp, 5) && curBlipJmp[0] == 0xE9u;
		if (hasTailJmp) {
			int32_t rel = 0; memcpy(&rel, curBlipJmp + 1, 4);
			tailTgt = gta::kHudDrawRadarJmpBlips + 5u + static_cast<intptr_t>(rel);
		}
		if (hasTailJmp && tailTgt != gta::kRadarDrawBlips && IsExecutableCodeAddr(tailTgt))
			okRadBlips = PatchTrampoline(gta::kHudDrawRadarJmpBlips, 5, nullptr, reinterpret_cast<void *>(&hkRadarDrawBlips), reinterpret_cast<void **>(&g_origRadarDrawBlips));
		if (!okRadBlips)
			okRadBlips = PatchTrampoline(gta::kRadarDrawBlips, 6, kExpRadBlips, reinterpret_cast<void *>(&hkRadarDrawBlips), reinterpret_cast<void **>(&g_origRadarDrawBlips));
		if (!okRadBlips && hasTailJmp && IsExecutableCodeAddr(tailTgt))
			okRadBlips = PatchTrampoline(gta::kHudDrawRadarJmpBlips, 5, nullptr, reinterpret_cast<void *>(&hkRadarDrawBlips), reinterpret_cast<void **>(&g_origRadarDrawBlips));
		uint8_t curHud[7]{};
		if (SafeReadBytes(reinterpret_cast<const void *>(gta::kHudDraw), curHud, 7) &&
		    (curHud[0] == 0xE9u || memcmp(curHud, kExpHudDraw, 7) == 0)) {
			okHud = PatchTrampoline(gta::kHudDraw, (curHud[0] == 0xE9u) ? 5u : 7u, (curHud[0] == 0xE9u) ? nullptr : kExpHudDraw,
			                        reinterpret_cast<void *>(&hkHudDraw), reinterpret_cast<void **>(&g_origHudDraw));
		}
		static constexpr uint8_t kExpBeam[6]    = { 0x81, 0xEC, 0x94, 0x00, 0x00, 0x00 };
		static constexpr uint8_t kExpReflT[5]   = { 0xF6, 0x44, 0x24, 0x08, 0x01 };
		static constexpr uint8_t kExpShdVeh[9]  = { 0x83, 0xEC, 0x44, 0x53, 0xE8, 0x07, 0x3C, 0x00, 0x00 };
		static constexpr uint8_t kExpRndShd[6]  = { 0x55, 0x8B, 0xEC, 0x83, 0xE4, 0xF8 };
		okBeam   = PatchTrampoline(gta::kVehDoHeadLightBeam, 6, kExpBeam, reinterpret_cast<void *>(&hkVehDoHeadLightBeam), reinterpret_cast<void **>(&g_origVehHeadBeam));
		uint8_t curReflS[7]{};
		if (SafeReadBytes(reinterpret_cast<const void *>(gta::kVehDoHeadLightReflSingle), curReflS, 7) &&
		    (curReflS[0] == 0xE9u || (curReflS[0] == 0x83u && curReflS[1] == 0xECu && curReflS[2] == 0x1Cu &&
		                              curReflS[3] == 0x0Fu && (curReflS[4] == 0xBFu || curReflS[4] == 0xB7u) &&
		                              curReflS[5] == 0x41u && curReflS[6] == 0x22u))) {
			okReflS = PatchTrampoline(gta::kVehDoHeadLightReflSingle, (curReflS[0] == 0xE9u) ? 5u : 7u,
			                          (curReflS[0] == 0xE9u) ? nullptr : curReflS,
			                          reinterpret_cast<void *>(&hkVehDoHeadLightReflSingle),
			                          reinterpret_cast<void **>(&g_origVehHeadReflSgl));
		}
		okReflT  = PatchTrampoline(gta::kVehDoHeadLightReflTwin, 5, kExpReflT, reinterpret_cast<void *>(&hkVehDoHeadLightReflTwin), reinterpret_cast<void **>(&g_origVehHeadReflTwin));
		uint8_t curShd[9]{};
		const bool shdMatch = SafeReadBytes(reinterpret_cast<const void *>(gta::kShadowsStoreForVehicle), curShd, 9) &&
		                      (curShd[0] == 0xE9u || memcmp(curShd, kExpShdVeh, 5) == 0);
		if (shdMatch) {
			okShdVeh = PatchTrampoline(gta::kShadowsStoreForVehicle, 9, (curShd[0] == 0xE9u) ? nullptr : curShd,
			                           reinterpret_cast<void *>(&hkStoreShadowForVehicle), reinterpret_cast<void **>(&g_origStoreShadowVeh));
			if (okShdVeh && g_origStoreShadowVeh && curShd[0] != 0xE9u) {
				auto *tramp = reinterpret_cast<uint8_t *>(g_origStoreShadowVeh);
				if (memcmp(tramp, curShd, 9) == 0 && tramp[4] == 0xE8u) {
					int32_t oldRel = 0; memcpy(&oldRel, curShd + 5, 4);
					const uintptr_t callTarget = (gta::kShadowsStoreForVehicle + 9u) + static_cast<intptr_t>(oldRel);
					const int32_t newRel = static_cast<int32_t>(callTarget - (reinterpret_cast<uintptr_t>(tramp) + 9u));
					memcpy(tramp + 5, &newRel, 4); FlushInstructionCache(GetCurrentProcess(), tramp, 16);
				}
			}
		}
		okRndShd = PatchTrampoline(gta::kShadowsRenderStored, 6, kExpRndShd,
		                           reinterpret_cast<void *>(&hkRenderStoredShadows),
		                           reinterpret_cast<void **>(&g_origRenderStoredShd));
		// Patch E8 call-sites inside CCoronas::Render (0x6FB009 raw pos, 0x6FB24E pulled pos, 0x6FB2E6 DrawSprite).
		uint8_t bRaw[5]{}, bCalc[5]{}, bDraw[5]{};
		if (SafeReadBytes(reinterpret_cast<const void *>(gta::kCoronasCallCalcCoors), bCalc, 5) && bCalc[0] == 0xE8u &&
		    SafeReadBytes(reinterpret_cast<const void *>(gta::kCoronasCallDrawSprite), bDraw, 5) && bDraw[0] == 0xE8u) {
			int32_t relC = 0, relD = 0; memcpy(&relC, bCalc + 1, 4); memcpy(&relD, bDraw + 1, 4);
			g_origCoronaCalcCoors = reinterpret_cast<CalcScreenCoorsFn>(static_cast<intptr_t>(gta::kCoronasCallCalcCoors + 5u) + relC);
			g_origCoronaDrawSpr   = reinterpret_cast<DrawCoronaSprFn>(static_cast<intptr_t>(gta::kCoronasCallDrawSprite + 5u) + relD);
			auto patchE8 = [](uintptr_t site, void *fn) {
				uint8_t p[5] = { 0xE8u }; const int32_t r = static_cast<int32_t>(reinterpret_cast<intptr_t>(fn) - static_cast<intptr_t>(site + 5u));
				memcpy(p + 1, &r, 4); return PatchBytes(site, nullptr, p, 5);
			};
			if (SafeReadBytes(reinterpret_cast<const void *>(gta::kCoronasCallCalcRawCoors), bRaw, 5) && bRaw[0] == 0xE8u)
				patchE8(gta::kCoronasCallCalcRawCoors, reinterpret_cast<void *>(&hkCoronaCalcRawCoors));
			okCor = patchE8(gta::kCoronasCallCalcCoors, reinterpret_cast<void *>(&hkCoronaCalcScreenCoors)) &&
			        patchE8(gta::kCoronasCallDrawSprite, reinterpret_cast<void *>(&hkCoronaDrawSprite));
		}
	}
	LogInfo("Im3DCapture: installed (Transform=%d Idx=%d Prim=%d Line=%d Tri=%d End=%d skygrad=%d beam=%d refl=%d/%d shd=%d/%d cor=%d rad=%d/%d hud=%d)",
	        okT ? 1 : 0, okI ? 1 : 0, okP ? 1 : 0, okL ? 1 : 0, okR ? 1 : 0, okE ? 1 : 0, g_hasSkyGrad ? 1 : 0,
	        okBeam ? 1 : 0, okReflS ? 1 : 0, okReflT ? 1 : 0, okShdVeh ? 1 : 0, okRndShd ? 1 : 0, okCor ? 1 : 0,
	        okRadMap ? 1 : 0, okRadBlips ? 1 : 0, okHud ? 1 : 0);
	return g_installed;
}

void ShutdownIm3DCapture()
{
	ResetIm3DCapture();
	g_dev       = nullptr;
	g_installed = false;
}

} // namespace mc::retained
