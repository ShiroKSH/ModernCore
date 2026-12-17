// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "camera_1000hz.h"
#include "raw_input_thread.h"
#include "../core/config.h"
#include "../core/debug_session.h"
#include "../core/debug_session_cam_deep.h"
#include "../core/gta_addrs.h"
#include "../core/patch.h"
#include "../core/rw_types.h"
#include "../core/samp_detect.h"
#include "../retained/local_live_pose.h"
#include "../sim/subtick_engine.h"

#include <algorithm>
#include <math.h>
#include <string.h>
#include <windows.h>

namespace mc::input {

namespace {

constexpr uintptr_t kOffTransitionState     = 0x058u;
constexpr uintptr_t kOffActiveCam           = 0x059u;
constexpr uintptr_t kOffTimeTransStart      = 0x078u;
constexpr uintptr_t kOffTransDuration       = 0x07Cu;
constexpr uintptr_t kOffTransDurTarget      = 0x080u;
constexpr uintptr_t kOffCamsArray           = 0x174u;
constexpr uintptr_t kCamStride              = 0x238u;
constexpr uintptr_t kOffSrcWhenInterPol     = 0x8D8u;
constexpr uintptr_t kOffTgtWhenInterPol     = 0x8E4u;
constexpr uintptr_t kOffCameraMatrix        = 0x974u; // CCamera::m_mCameraMatrix (right=+0, up/fwd=+0x10, at/up=+0x20, pos=+0x30)
constexpr uintptr_t kOffFracStopMoving      = 0xC10u;
constexpr uintptr_t kOffFracStopCatchUp     = 0xC14u;
constexpr uintptr_t kOffFracStopMovingTgt   = 0xC18u;
constexpr uintptr_t kOffFracStopCatchUpTgt  = 0xC1Cu;
constexpr uintptr_t kCamOffMode             = 0x00Cu;
constexpr uintptr_t kCamOffFov              = 0x0B4u;
constexpr uintptr_t kCamOffTgtFudgeInter    = 0x148u;
constexpr uintptr_t kCamOffSource           = 0x19Cu;
constexpr uintptr_t kCamOffTargetEnt        = 0x21Cu;
constexpr uintptr_t kEntityOffRwObject  = 0x018u;
constexpr uintptr_t kPlaceableOffMatPtr = 0x014u;
constexpr uintptr_t kPlaceableOffPos    = 0x004u;
constexpr uintptr_t kMatrixOffPos       = 0x030u;

constexpr float kPi    = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;

inline float WrapPiSub(float a)
{
	if (!isfinite(a)) return 0.0f;
	while (a >  kPi) a -= kTwoPi;
	while (a < -kPi) a += kTwoPi;
	return a;
}

inline float Fin0(float v) { return isfinite(v) ? v : 0.0f; }

inline void Norm3(float v[3])
{
	const float l = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
	if (l > 1e-6f) { const float inv = 1.0f / l; v[0] *= inv; v[1] *= inv; v[2] *= inv; }
}

struct SubCamProbe {
	bool     valid          = false;
	bool     inTransition   = false;
	int16_t  mode           = 0;
	uint32_t timeMs         = 0;
	float   fovScale            = 1.0f;
	float   transMouseGain      = 1.0f;
	float   transMouseGainPitch = 1.0f;
	float   yaw            = 0.0f;
	float   pitch          = 0.0f;
	float   roll           = 0.0f;
	float   camPos[3]{};
	float   targetPos[3]{};
	bool    hasLocalOff    = false;
	float   localOff[3]{};
	float   pivotZ         = 0.0f;
	Camera1000Hz::TransEvalParams tr{};
};

void ProbeSubtickCameraSeh(SubCamProbe &out, const void *expectedTargetEnt, float nextStepMs, bool preRender)
{
	__try {
		const uint8_t *camBase = reinterpret_cast<const uint8_t *>(gta::kTheCamera);
		const uint8_t active = camBase[kOffActiveCam];
		if (active >= 3u) return;
		const uint8_t *cam = camBase + kOffCamsArray + active * kCamStride;
		const int16_t mode = *reinterpret_cast<const int16_t *>(cam + kCamOffMode);
		if (mode != 3 && mode != 4 && mode != 18 && mode != 22 && mode != 53 && mode != 55 && mode != 65) return;
		const void *ent = *reinterpret_cast<const void *const *>(cam + kCamOffTargetEnt);
		if (expectedTargetEnt && ent != expectedTargetEnt) return;

		float fov = *reinterpret_cast<const float *>(cam + kCamOffFov);
		if (!isfinite(fov) || fov < 1.0f || fov > 170.0f) fov = 70.0f;
		out.mode           = mode;
		out.timeMs         = *reinterpret_cast<const uint32_t *>(gta::kTimerTimeMs);
		out.fovScale       = fov * 0.0125f;
		out.inTransition   = (camBase[kOffTransitionState] != 0);
		out.transMouseGain = Camera1000Hz::ComputeTransitionMouseGain(camBase, cam, nextStepMs, &out.transMouseGainPitch);
		if (out.inTransition) {
			const uint32_t stMs = *reinterpret_cast<const uint32_t *>(camBase + kOffTimeTransStart);
			const uint32_t dMs  = *reinterpret_cast<const uint32_t *>(camBase + kOffTransDuration);
			const uint32_t dTMs = *reinterpret_cast<const uint32_t *>(camBase + kOffTransDurTarget);
			const float sm  = *reinterpret_cast<const float *>(camBase + kOffFracStopMoving);
			const float sc  = *reinterpret_cast<const float *>(camBase + kOffFracStopCatchUp);
			const float smT = *reinterpret_cast<const float *>(camBase + kOffFracStopMovingTgt);
			const float scT = *reinterpret_cast<const float *>(camBase + kOffFracStopCatchUpTgt);
			const float *s0 = reinterpret_cast<const float *>(camBase + kOffSrcWhenInterPol);
			const float *t0 = reinterpret_cast<const float *>(camBase + kOffTgtWhenInterPol);
			const float *s1 = reinterpret_cast<const float *>(cam + kCamOffSource);
			const float *t1 = reinterpret_cast<const float *>(cam + kCamOffTgtFudgeInter);
			if (dMs > 0u && out.timeMs >= stMs && isfinite(sm) && isfinite(sc) && sc > 1e-4f &&
			    isfinite(s0[0]) && isfinite(s0[1]) && isfinite(s0[2]) && isfinite(t0[0]) && isfinite(t0[1]) && isfinite(t0[2]) &&
			    isfinite(s1[0]) && isfinite(s1[1]) && isfinite(s1[2]) && isfinite(t1[0]) && isfinite(t1[1]) && isfinite(t1[2])) {
				out.tr.startMs      = stMs;
				out.tr.durMs        = dMs;
				out.tr.durTgtMs     = dTMs;
				out.tr.elapsedMs    = static_cast<float>(out.timeMs - stMs);
				out.tr.stopMove     = sm;
				out.tr.stopCatch    = sc;
				out.tr.stopMoveTgt  = isfinite(smT) ? smT : sm;
				out.tr.stopCatchTgt = (isfinite(scT) && scT > 1e-4f) ? scT : sc;
				memcpy(out.tr.src0, s0, 12); memcpy(out.tr.tgt0, t0, 12);
				memcpy(out.tr.src1, s1, 12); memcpy(out.tr.tgt1, t1, 12);
				float by = 0.0f, bp = 0.0f, bw = 0.0f;
				if (Camera1000Hz::EvalGtaTransition(out.tr, 0.0f, 0.0f, 0.0f, by, bp, bw)) {
					out.tr.baseEvalYaw   = by;
					out.tr.baseEvalPitch = bp;
					out.tr.baseW         = bw;
					out.tr.active        = true;
				}
			}
		}

		// CCamera::m_mCameraMatrix: +0x10 = up (GTA Forward = D3D At), +0x20 = at (GTA Up = D3D Up), +0x30 = pos.
		const float *fwd = reinterpret_cast<const float *>(camBase + kOffCameraMatrix + 0x10u);
		const float *upv = reinterpret_cast<const float *>(camBase + kOffCameraMatrix + 0x20u);
		const float *pos = reinterpret_cast<const float *>(camBase + kOffCameraMatrix + 0x30u);
		if (!isfinite(fwd[0]) || !isfinite(fwd[1]) || !isfinite(fwd[2]) ||
		    !isfinite(upv[0]) || !isfinite(upv[1]) || !isfinite(upv[2]) ||
		    !isfinite(pos[0]) || !isfinite(pos[1]) || !isfinite(pos[2]))
			return;
		float c2[3] = { fwd[0], fwd[1], fwd[2] };
		float c1[3] = { upv[0], upv[1], upv[2] };
		Norm3(c2); Norm3(c1);
		const float horiz = sqrtf(c2[0] * c2[0] + c2[1] * c2[1]);
		out.pitch = atan2f(c2[2], horiz);
		if (horiz <= 1e-4f) return;
		out.yaw = atan2f(c2[1], c2[0]);
		const float sy = sinf(out.yaw), cy = cosf(out.yaw);
		const float right0[3] = { sy, -cy, 0.0f };
		float up0[3] = {
			right0[1] * c2[2] - right0[2] * c2[1],
			right0[2] * c2[0] - right0[0] * c2[2],
			right0[0] * c2[1] - right0[1] * c2[0]
		};
		Norm3(up0);
		out.roll = atan2f(c1[0] * right0[0] + c1[1] * right0[1] + c1[2] * right0[2],
		                  c1[0] * up0[0]    + c1[1] * up0[1]    + c1[2] * up0[2]);
		if (!isfinite(out.yaw) || !isfinite(out.pitch) || !isfinite(out.roll)) return;
		out.camPos[0] = pos[0]; out.camPos[1] = pos[1]; out.camPos[2] = pos[2];

		if (ent && reinterpret_cast<uintptr_t>(ent) >= 0x10000u) {
			const auto *e = static_cast<const uint8_t *>(ent);
			const float *tp = nullptr;
			(void)preRender;
			{
				const auto *rwObj = *reinterpret_cast<const rw::RwObject *const *>(e + kEntityOffRwObject);
				if (rwObj && reinterpret_cast<uintptr_t>(rwObj) >= 0x10000u &&
				    rwObj->parent && reinterpret_cast<uintptr_t>(rwObj->parent) >= 0x10000u) {
					const auto *fr = static_cast<const rw::RwFrame *>(rwObj->parent);
					const auto *root = (fr->root && reinterpret_cast<uintptr_t>(fr->root) >= 0x10000u) ? fr->root : fr;
					tp = ((root->object.privateFlags & 0x03u) != 0u) ? &root->modelling.pos.x : &root->ltm.pos.x;
				}
			}
			if (!tp) {
				const uint8_t *mat = *reinterpret_cast<const uint8_t *const *>(e + kPlaceableOffMatPtr);
				tp = (mat && reinterpret_cast<uintptr_t>(mat) >= 0x10000u)
					? reinterpret_cast<const float *>(mat + kMatrixOffPos)
					: reinterpret_cast<const float *>(e + kPlaceableOffPos);
			}
			if (tp && isfinite(tp[0]) && isfinite(tp[1]) && isfinite(tp[2])) {
				out.targetPos[0] = tp[0]; out.targetPos[1] = tp[1]; out.targetPos[2] = tp[2];
				const float *tf = reinterpret_cast<const float *>(cam + kCamOffTgtFudgeInter);
				if (isfinite(tf[2])) out.pivotZ = (std::clamp)(tf[2] - tp[2], -1.5f, 2.5f);
				const float wx = pos[0] - tp[0], wy = pos[1] - tp[1], wz = pos[2] - tp[2];
				out.localOff[0] =  wx * cy + wy * sy;
				out.localOff[1] = -wx * sy + wy * cy;
				out.localOff[2] =  wz;
				out.hasLocalOff = true;
			}
		}
		out.valid = true;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		out.valid = false;
	}
}

} // namespace

// Exact next-tick GTA:SA CCamera::Process transition cosine weight (pitch) & projected horizontal lever-arm ratio (yaw).
// Caller must invoke inside SEH __try with validated camBase/cam pointers.
float Camera1000Hz::ComputeTransitionMouseGain(const uint8_t *camBase, const uint8_t *cam, float stepMs, float *outPitchGain)
{
	if (outPitchGain) *outPitchGain = 1.0f;
	if (camBase[kOffTransitionState] == 0)
		return 1.0f;
	const uint32_t nowMs   = *reinterpret_cast<const uint32_t *>(gta::kTimerTimeMs);
	const uint32_t startMs = *reinterpret_cast<const uint32_t *>(camBase + kOffTimeTransStart);
	const uint32_t durMs   = *reinterpret_cast<const uint32_t *>(camBase + kOffTransDuration);
	const float stopMove   = *reinterpret_cast<const float *>(camBase + kOffFracStopMoving);
	const float stopCatch  = *reinterpret_cast<const float *>(camBase + kOffFracStopCatchUp);
	if (durMs == 0u || !isfinite(stopMove) || !isfinite(stopCatch) || stopCatch <= 1e-4f || nowMs < startMs) {
		if (outPitchGain) *outPitchGain = 0.0f;
		return 0.0f;
	}
	const float elapsedNext = static_cast<float>(nowMs - startMs) + (std::clamp)(stepMs, 0.0f, 55.0f);
	if (elapsedNext >= static_cast<float>(durMs))
		return 1.0f;
	const float frac = elapsedNext / static_cast<float>(durMs);
	if (frac <= stopMove) {
		if (outPitchGain) *outPitchGain = 0.0f;
		return 0.0f;
	}
	const float u = (std::clamp)((frac - stopMove) / stopCatch, 0.0f, 1.0f);
	const float w = 0.5f - 0.5f * cosf(u * kPi);

	float wTgt = w;
	const uint32_t durTgtMs  = *reinterpret_cast<const uint32_t *>(camBase + kOffTransDurTarget);
	const float stopMoveTgt  = *reinterpret_cast<const float *>(camBase + kOffFracStopMovingTgt);
	const float stopCatchTgt = *reinterpret_cast<const float *>(camBase + kOffFracStopCatchUpTgt);
	if (durTgtMs > 0u && isfinite(stopMoveTgt) && isfinite(stopCatchTgt) && stopCatchTgt > 1e-4f) {
		if (elapsedNext >= static_cast<float>(durTgtMs)) {
			wTgt = 1.0f;
		} else {
			const float fracT = elapsedNext / static_cast<float>(durTgtMs);
			wTgt = (fracT <= stopMoveTgt) ? 0.0f : (0.5f - 0.5f * cosf((std::clamp)((fracT - stopMoveTgt) / stopCatchTgt, 0.0f, 1.0f) * kPi));
		}
	}

	const float *src0 = reinterpret_cast<const float *>(camBase + kOffSrcWhenInterPol);
	const float *tgt0 = reinterpret_cast<const float *>(camBase + kOffTgtWhenInterPol);
	const float *src1 = reinterpret_cast<const float *>(cam + kCamOffSource);
	const float *tgt1 = reinterpret_cast<const float *>(cam + kCamOffTgtFudgeInter);
	float lever = 1.0f, leverP = 1.0f;
	if (isfinite(src0[0]) && isfinite(src0[1]) && isfinite(tgt0[0]) && isfinite(tgt0[1]) &&
	    isfinite(src1[0]) && isfinite(src1[1]) && isfinite(tgt1[0]) && isfinite(tgt1[1])) {
		const float ax = src1[0] - tgt1[0], ay = src1[1] - tgt1[1];
		const float nx = (src0[0] + w * (src1[0] - src0[0])) - (tgt0[0] + wTgt * (tgt1[0] - tgt0[0]));
		const float ny = (src0[1] + w * (src1[1] - src0[1])) - (tgt0[1] + wTgt * (tgt1[1] - tgt0[1]));
		const float dAct  = hypotf(ax, ay);
		const float lNext = hypotf(nx, ny);
		if (dAct > 0.25f && dAct < 50.0f && lNext > 0.25f && lNext < 50.0f) {
			const float cosD = (std::clamp)((ax * nx + ay * ny) / (dAct * lNext), 0.25f, 1.0f);
			lever  = (std::clamp)((dAct * cosD) / lNext, 0.45f, 1.80f);
			leverP = (std::clamp)(dAct / lNext, 0.45f, 1.80f);
		}
	}
	if (outPitchGain) *outPitchGain = w * leverP;
	return w * lever;
}

bool Camera1000Hz::EvalGtaTransition(const TransEvalParams &tr, float rawLiveDYaw, float rawLiveDPitch, float dtMs,
                                     float &outYaw, float &outPitch, float &outW)
{
	if (tr.durMs == 0u) return false;
	const float t = tr.elapsedMs + (std::clamp)(dtMs, 0.0f, 60.0f);
	float w = 1.0f;
	if (t < static_cast<float>(tr.durMs)) {
		const float frac = t / static_cast<float>(tr.durMs);
		w = (frac <= tr.stopMove) ? 0.0f : (0.5f - 0.5f * cosf((std::clamp)((frac - tr.stopMove) / tr.stopCatch, 0.0f, 1.0f) * kPi));
	}
	float wTgt = w;
	if (tr.durTgtMs > 0u) {
		if (t >= static_cast<float>(tr.durTgtMs)) {
			wTgt = 1.0f;
		} else {
			const float fracT = t / static_cast<float>(tr.durTgtMs);
			wTgt = (fracT <= tr.stopMoveTgt) ? 0.0f : (0.5f - 0.5f * cosf((std::clamp)((fracT - tr.stopMoveTgt) / tr.stopCatchTgt, 0.0f, 1.0f) * kPi));
		}
	}
	float s1[3] = { tr.src1[0], tr.src1[1], tr.src1[2] };
	if (fabsf(rawLiveDYaw) > 1e-6f || fabsf(rawLiveDPitch) > 1e-6f) {
		const float fx = tr.tgt1[0] - tr.src1[0], fy = tr.tgt1[1] - tr.src1[1], fz = tr.tgt1[2] - tr.src1[2];
		const float h1 = hypotf(fx, fy);
		const float r1 = sqrtf(h1 * h1 + fz * fz);
		if (h1 > 1e-3f && r1 > 0.05f) {
			const float ny = atan2f(fy, fx) + rawLiveDYaw;
			const float np = (std::clamp)(atan2f(fz, h1) + rawLiveDPitch, -1.42f, 1.42f);
			const float cp = cosf(np), sp = sinf(np);
			s1[0] = tr.tgt1[0] - r1 * cp * cosf(ny);
			s1[1] = tr.tgt1[1] - r1 * cp * sinf(ny);
			s1[2] = tr.tgt1[2] - r1 * sp;
		}
	}
	const float fsx = tr.src0[0] + w    * (s1[0]      - tr.src0[0]);
	const float fsy = tr.src0[1] + w    * (s1[1]      - tr.src0[1]);
	const float fsz = tr.src0[2] + w    * (s1[2]      - tr.src0[2]);
	const float ftx = tr.tgt0[0] + wTgt * (tr.tgt1[0] - tr.tgt0[0]);
	const float fty = tr.tgt0[1] + wTgt * (tr.tgt1[1] - tr.tgt0[1]);
	const float ftz = tr.tgt0[2] + wTgt * (tr.tgt1[2] - tr.tgt0[2]);
	const float dx = ftx - fsx, dy = fty - fsy, dz = ftz - fsz;
	const float fh = hypotf(dx, dy);
	if (fh < 1e-3f) return false;
	outYaw   = atan2f(dy, dx);
	outPitch = atan2f(dz, fh);
	outW     = w;
	return true;
}

bool Camera1000Hz::IsSimAimingYawLocked() const
{
	__try {
		const uint8_t *camBase = reinterpret_cast<const uint8_t *>(gta::kTheCamera);
		const uint8_t active = camBase[kOffActiveCam];
		if (active < 3u)
			return IsAimingYawLockMode(*reinterpret_cast<const int16_t *>(camBase + kOffCamsArray + active * kCamStride + kCamOffMode));
	} __except (EXCEPTION_EXECUTE_HANDLER) {
	}
	return IsAimingYawLockMode(m_lastMode);
}

void Camera1000Hz::PublishSubtickCamera(int64_t subtickPeriodQpc, bool preRender)
{
	if (!g_cfg.cameraInterp || !m_hasPrev || !m_lastAllowed || !m_camMatrixVerified || m_prevSnap.snapped)
		return;
	if (!m_prevSnap.hasTarget || m_prevSnap.isFirstPerson)
		return;

	LARGE_INTEGER nowLi{}, freqLi{};
	QueryPerformanceCounter(&nowLi);
	QueryPerformanceFrequency(&freqLi);
	if (freqLi.QuadPart > 0) m_qpcFreq = freqLi.QuadPart;
	const int64_t nomPer = (subtickPeriodQpc > 0) ? subtickPeriodQpc : 1;
	const SubCamState &prev = m_subLast;
	// Adaptive velocity-consistent subtick period (eliminates 2x playback -> freeze -> snap under heavy scenes).
	const int64_t onTargetHi = (nomPer * 27LL) / 25LL;
	const int64_t maxValidDt = (std::max)(nomPer * 6LL, freqLi.QuadPart / 4LL);
	int64_t realDt = nomPer;
	if (prev.valid && prev.publishQpc > 0) {
		const int64_t dt = nowLi.QuadPart - prev.publishQpc;
		realDt = (std::clamp)(dt, nomPer / 2, maxValidDt);
		if (!preRender && m_lastSubWasPreRender) {
			// Measure exact Scene3D+HUD+Subtick#1 gap separately so it never pollutes normal subtick EMA.
			const int64_t gapCl = (std::clamp)(dt, nomPer, nomPer * 4LL);
			m_preRenderGapEmaQpc = (m_preRenderGapEmaQpc > 0) ? ((m_preRenderGapEmaQpc * 3LL + gapCl) / 4LL) : gapCl;
		} else if (!preRender) {
			if (dt >= nomPer / 2 && dt <= onTargetHi) {
				m_subSlowStreak = 0;
				if (m_subEmaPeriodQpc <= 0 || m_subEmaPeriodQpc == nomPer) m_subEmaPeriodQpc = nomPer;
				else if (++m_subNomLockStreak >= 2u) { m_subEmaPeriodQpc = nomPer; m_subNomLockStreak = 0; }
				else m_subEmaPeriodQpc = (std::max)(nomPer, (m_subEmaPeriodQpc + dt) / 2);
			} else if (dt > onTargetHi && dt <= maxValidDt) {
				m_subNomLockStreak = 0; if (m_subSlowStreak < 255u) ++m_subSlowStreak;
				const int64_t dtCl = (m_subEmaPeriodQpc > 0) ? (std::min)(dt, (m_subEmaPeriodQpc * 3LL) / 2LL) : dt;
				if (m_subEmaPeriodQpc <= 0) m_subEmaPeriodQpc = dt;
				else if (dtCl > m_subEmaPeriodQpc) m_subEmaPeriodQpc = (m_subSlowStreak >= 2u) ? ((m_subEmaPeriodQpc + dtCl) / 2) : ((m_subEmaPeriodQpc * 3 + dtCl) / 4);
				else m_subEmaPeriodQpc = (std::max)(nomPer, (m_subEmaPeriodQpc * 3 + dtCl) / 4);
			}
		}
	} else {
		m_subEmaPeriodQpc = nomPer;
		m_subPrevSpanQpc  = nomPer;
		m_subNomLockStreak = m_subSlowStreak = 0;
	}
	int64_t usePer = (m_subEmaPeriodQpc > nomPer) ? m_subEmaPeriodQpc : nomPer;
	const int64_t baseSubPer = usePer;
	if (preRender && m_preRenderGapEmaQpc > usePer)
		usePer = (std::min)(m_preRenderGapEmaQpc, maxValidDt);
	const int64_t gainPredPer = preRender ? (std::max)(usePer, (baseSubPer * 3LL) / 2LL) : usePer;
	const float stepMs = (freqLi.QuadPart > 0) ? static_cast<float>(static_cast<double>(gainPredPer) * 1000.0 / static_cast<double>(freqLi.QuadPart)) : 2.0f;

	SubCamProbe p{};
	ProbeSubtickCameraSeh(p, m_prevTargetEnt, stepMs, preRender);
	if (!p.valid || !p.hasLocalOff) {
		if (IsDebugSessionActive()) {
			DebugDeepSubtickSample ds{}; ds.frameId = m_prevSnap.frameId; ds.rejectReason = 1u; ds.preRender = preRender;
			DebugDeepRecordSubtick(ds);
		}
		return;
	}

	float uPrev = 0.0f;
	if (prev.valid && prev.publishQpc > 0 && prev.periodQpc > 0) {
		const float prevA = MapSmoothAlpha(static_cast<float>(static_cast<double>(nowLi.QuadPart - prev.publishQpc) / static_cast<double>(prev.periodQpc)));
		uPrev = (std::clamp)(1.0f - prevA, -0.35f, 0.98f);
	}
	int64_t stepQpc = realDt;
	if (prev.valid && m_subPrevTimeMs > 0u && p.timeMs > m_subPrevTimeMs && (p.timeMs - m_subPrevTimeMs) <= 250u && freqLi.QuadPart > 0) {
		const int64_t dtGame      = (static_cast<int64_t>(p.timeMs - m_subPrevTimeMs) * freqLi.QuadPart) / 1000LL;
		const int64_t maxGameStep = (std::max)((realDt * 5LL) / 4LL, nomPer);
		stepQpc = (std::clamp)(dtGame, nomPer / 2, (std::min)(maxGameStep, maxValidDt));
	}
	const int64_t prevSpan = (m_subPrevSpanQpc > 0) ? m_subPrevSpanQpc : ((prev.valid && prev.periodQpc > 0) ? prev.periodQpc : nomPer);
	const int64_t maxSpan  = (std::min)(maxValidDt, (std::max)(usePer * 2LL, realDt * 2LL));
	const int64_t spanQpc  = (std::clamp)(stepQpc + static_cast<int64_t>(static_cast<double>(uPrev) * static_cast<double>(prevSpan)), nomPer / 2, maxSpan);
	if (usePer != nomPer || spanQpc > onTargetHi) {
		const int64_t minP = static_cast<int64_t>(static_cast<double>(spanQpc) / 1.15);
		if (minP > usePer) usePer = minP;
	}
	m_subPrevSpanQpc      = spanQpc;
	m_subPrevTimeMs       = p.timeMs;
	m_lastSubWasPreRender = preRender;

	const uint32_t mIdx = (p.mode >= 0 && p.mode < static_cast<int16_t>(kMaxCamMode)) ? static_cast<uint32_t>(p.mode) : 0u;
	CalibEntry &cal = m_calib[mIdx];
	const bool needEmp = (cal.yawHits == 0u && !cal.empSeeded) && ((p.mode != 4 && m_calib[4].yawHits >= 2u) || (p.mode != 53 && m_calib[53].yawHits >= 2u));
	if (!cal.seeded || needEmp) SeedModeCalibration(p.mode, cal);

	const int32_t subDx = m_tickBaseRawX - prev.baseRawX;
	const int32_t subDy = m_tickBaseRawY - prev.baseRawY;
	const float actualDYaw   = WrapPiSub(p.yaw - prev.currYaw);
	const float actualDPitch = p.pitch - prev.currPitch;
	const float actualDRoll  = WrapPiSub(p.roll - prev.currRoll);
	const float prevGainY = prev.mouseIgnored ? 0.0f : (prev.fovScale * prev.liveMouseGain);
	const float prevGainP = prev.mouseIgnored ? 0.0f : (prev.fovScale * prev.liveMouseGainPitch);
	float predDYaw   = (std::clamp)(static_cast<float>(subDx) * prev.scaleYaw   * prevGainY, -2.5f, 2.5f);
	float predDPitch = (std::clamp)(static_cast<float>(subDy) * prev.scalePitch * prevGainP, -0.9f, 0.9f);
	if ((prev.pitchClampDir > 0 && predDPitch > 0.0f) || (prev.pitchClampDir < 0 && predDPitch < 0.0f))
		predDPitch = 0.0f;
	const float realDtMs = (freqLi.QuadPart > 0) ? static_cast<float>(static_cast<double>(realDt) * 1000.0 / static_cast<double>(freqLi.QuadPart)) : 10.0f;
	float prevTrDY = 0.0f, prevTrDP = 0.0f, prevTrW = prev.tr.baseW;
	bool usedPrevTrEval = false;
	if (prev.tr.active) {
		const float rSubY = prev.mouseIgnored ? 0.0f : (std::clamp)(static_cast<float>(subDx) * prev.scaleYaw   * prev.fovScale, -2.5f, 2.5f);
		const float rSubP = prev.mouseIgnored ? 0.0f : (std::clamp)(static_cast<float>(subDy) * prev.scalePitch * prev.fovScale, -0.9f, 0.9f);
		float ey = 0.0f, ep = 0.0f, ew = 0.0f;
		if (EvalGtaTransition(prev.tr, rSubY, rSubP, realDtMs, ey, ep, ew)) {
			prevTrDY = WrapPiSub(ey - prev.tr.baseEvalYaw);
			prevTrDP = ep - prev.tr.baseEvalPitch;
			prevTrW  = ew;
			predDYaw = prevTrDY;
			predDPitch = prevTrDP;
			usedPrevTrEval = true;
		}
	}
	// Reject respawn teleports / camera cuts (speed-aware target jump, >2.5m orbit arm jump, >20m orbit arm, or >43 deg non-mouse cut).
	const float dpx = p.targetPos[0] - prev.currTargetPos[0];
	const float dpy = p.targetPos[1] - prev.currTargetPos[1];
	const float dpz = p.targetPos[2] - prev.currTargetPos[2];
	const float dlx = p.localOff[0]  - prev.localOffCurr[0];
	const float dly = p.localOff[1]  - prev.localOffCurr[1];
	const float dlz = p.localOff[2]  - prev.localOffCurr[2];
	const float armSq = p.localOff[0] * p.localOff[0] + p.localOff[1] * p.localOff[1] + p.localOff[2] * p.localOff[2];
	const float maxTgtD = (std::clamp)(0.25f * realDtMs, 12.0f, 60.0f);
	const uint8_t rejCode = ((dpx * dpx + dpy * dpy + dpz * dpz) > maxTgtD * maxTgtD) ? 2u
		: (((dlx * dlx + dly * dly + dlz * dlz) > 6.25f || armSq > 400.0f) ? 3u
		: ((fabsf(WrapPiSub(actualDYaw - predDYaw)) > 0.75f || fabsf(actualDPitch - predDPitch) > 0.75f) ? 4u : 0u));
	if (rejCode != 0u) {
		if (IsDebugSessionActive()) {
			constexpr float kR2D = 57.29577951308232f;
			DebugDeepSubtickSample ds{}; ds.frameId = m_prevSnap.frameId; ds.rejectReason = rejCode; ds.preRender = preRender;
			ds.inTrans = p.inTransition; ds.trAnalytic = p.tr.active; ds.mode = p.mode; ds.dtMs = realDtMs;
			ds.subDx = subDx; ds.subDy = subDy; ds.actYDeg = actualDYaw * kR2D; ds.predYDeg = predDYaw * kR2D;
			DebugDeepRecordSubtick(ds);
		}
		if (rejCode == 2u) {
			// Re-anchor subtick camera to jumped pose (snapped, zero carry) so stale m_subLast never cascades rej=2 or pulls camera backwards.
			SubCamState anc{};
			anc.baseFrameId = m_prevSnap.frameId; anc.publishQpc = nowLi.QuadPart; anc.periodQpc = usePer;
			anc.currYaw = p.yaw; anc.currPitch = p.pitch; anc.currRoll = p.roll; anc.tr = p.tr;
			anc.tr.entryYawOff = 0.0f; anc.tr.entryPitchOff = 0.0f; anc.pivotZ = p.pivotZ;
			memcpy(anc.currTargetPos, p.targetPos, 12u); memcpy(anc.prevTargetPos, p.targetPos, 12u);
			memcpy(anc.localOffCurr, p.localOff, 12u);   memcpy(anc.localOffPrev, p.localOff, 12u);
			anc.scaleYaw = cal.scaleYaw; anc.scalePitch = cal.scalePitch; anc.fovScale = p.fovScale; anc.prevFovScale = p.fovScale;
			anc.liveMouseGain = p.transMouseGain; anc.liveMouseGainPitch = p.transMouseGainPitch;
			anc.baseRawX = m_tickBaseRawX; anc.baseRawY = m_tickBaseRawY; anc.mode = p.mode; anc.valid = true; anc.snapped = true;
			anc.mouseIgnored = m_uiCursorActive.load(std::memory_order_relaxed) || m_padMouseBlocked.load(std::memory_order_relaxed) || mc::IsGtaInputLocked();
			m_subLast = anc; m_subCamUsed = true; m_preRenderSubPub = preRender;
			const uint32_t seq = m_subCamSeq.load(std::memory_order_relaxed);
			m_subCamSeq.store(seq + 1u, std::memory_order_release);
			std::atomic_thread_fence(std::memory_order_release);
			m_subCam = anc;
			m_subCamSeq.store(seq + 2u, std::memory_order_release);
		}
		return;
	}

	const bool explLock    = m_uiCursorActive.load(std::memory_order_relaxed) || m_padMouseBlocked.load(std::memory_order_relaxed) || mc::IsGtaInputLocked();
	const bool subCamMoved = (fabsf(actualDYaw) > 1e-4f || fabsf(actualDPitch) > 1e-4f);
	const bool subRawMoved = (abs(subDx) + ((prev.pitchClampDir != 0 && abs(subDx) < 2) ? 0 : abs(subDy))) >= 4;
	const bool nextIgnored = explLock || (!p.inTransition && prev.liveMouseGain >= 0.05f && subRawMoved && !subCamMoved);

	const bool  hitPitWall = !p.inTransition && !m_tickLmbHeld && !prev.mouseIgnored && (fabsf(p.pitch) > 0.35f) &&
	                         (fabsf(predDPitch) > 0.002f) && (fabsf(actualDPitch) < 0.0015f);
	int8_t      pitClampDir = 0;
	if (hitPitWall)
		pitClampDir = (predDPitch > 0.0f) ? 1 : -1;
	else if (fabsf(predDPitch) <= 0.002f && fabsf(actualDPitch) < 0.0015f)
		pitClampDir = prev.pitchClampDir;

	int32_t curRawX = m_tickBaseRawX, curRawY = m_tickBaseRawY;
	if (RawInputThread::Instance().IsRunning()) RawInputThread::Instance().ReadTotalRaw(curRawX, curRawY);
	const float nextEffGY = nextIgnored ? 0.0f : (cal.scaleYaw   * p.fovScale * p.transMouseGain);
	const float nextEffGP = nextIgnored ? 0.0f : (cal.scalePitch * p.fovScale * p.transMouseGainPitch);
	const float dGainY = (prev.scaleYaw * prevGainY) - nextEffGY;
	const float dGainP = (prev.scalePitch * prevGainP) - nextEffGP;
	const float gStepY = (prev.mouseIgnored == nextIgnored && fabsf(dGainY) > 1e-7f)
		? (std::clamp)(static_cast<float>(curRawX - m_tickBaseRawX) * dGainY, -0.5f, 0.5f) : 0.0f;
	const float gStepP = (prev.mouseIgnored == nextIgnored && pitClampDir == 0 && prev.pitchClampDir == 0 && fabsf(dGainP) > 1e-7f)
		? (std::clamp)(static_cast<float>(curRawY - m_tickBaseRawY) * dGainP, -0.4f, 0.4f) : 0.0f;

	SubCamState next{};
	next.baseFrameId    = m_prevSnap.frameId;
	next.publishQpc     = nowLi.QuadPart;
	next.periodQpc      = usePer;
	next.currYaw        = p.yaw;
	next.currPitch      = p.pitch;
	next.currRoll       = p.roll;
	next.tr             = p.tr;
	const float prevNmY = Fin0(prev.nonMouseDYaw), prevNmP = Fin0(prev.nonMouseDPitch), prevNmR = Fin0(prev.nonMouseDRoll);
	if (next.tr.active || prev.tr.active) {
		// Exact C0-continuous analytic transition handoff + zero-rewind entry offset (eliminates 4<->53 backwards snaps!).
		const int32_t uncDx = curRawX - m_tickBaseRawX, uncDy = curRawY - m_tickBaseRawY;
		float prevDispY = prev.currYaw - uPrev * prevNmY;
		float prevDispP = prev.currPitch - uPrev * prevNmP;
		if (prev.tr.active) {
			const float rCurY = prev.mouseIgnored ? 0.0f : (std::clamp)(static_cast<float>(curRawX - prev.baseRawX) * prev.scaleYaw * prev.fovScale, -2.5f, 2.5f);
			const float rCurP = prev.mouseIgnored ? 0.0f : (std::clamp)(static_cast<float>(curRawY - prev.baseRawY) * prev.scalePitch * prev.fovScale, -0.9f, 0.9f);
			float ey = 0.0f, ep = 0.0f, ew = prevTrW;
			if (EvalGtaTransition(prev.tr, rCurY, rCurP, realDtMs, ey, ep, ew)) {
				const float pDec = EvalTransitionEntryDecay(prev.tr, realDtMs, ew);
				prevDispY = WrapPiSub(prevDispY + WrapPiSub(ey - prev.tr.baseEvalYaw) + pDec * prev.tr.entryYawOff);
				prevDispP = prevDispP + (ep - prev.tr.baseEvalPitch) + pDec * prev.tr.entryPitchOff;
			}
		} else {
			const float pLiveY = (std::clamp)(static_cast<float>(curRawX - prev.baseRawX) * prev.scaleYaw * prevGainY, -2.5f, 2.5f);
			float pLiveP = (std::clamp)(static_cast<float>(curRawY - prev.baseRawY) * prev.scalePitch * prevGainP, -0.9f, 0.9f);
			if ((prev.pitchClampDir > 0 && pLiveP > 0.0f) || (prev.pitchClampDir < 0 && pLiveP < 0.0f)) pLiveP = 0.0f;
			prevDispY = WrapPiSub(prevDispY + pLiveY);
			prevDispP = prevDispP + pLiveP;
		}
		float nextUncY = 0.0f, nextUncP = 0.0f;
		if (next.tr.active) {
			const float nCurY = nextIgnored ? 0.0f : (std::clamp)(static_cast<float>(uncDx) * cal.scaleYaw * p.fovScale, -2.5f, 2.5f);
			const float nCurP = nextIgnored ? 0.0f : (std::clamp)(static_cast<float>(uncDy) * cal.scalePitch * p.fovScale, -0.9f, 0.9f);
			float ey = 0.0f, ep = 0.0f, ew = next.tr.baseW;
			if (EvalGtaTransition(next.tr, nCurY, nCurP, 0.0f, ey, ep, ew)) {
				nextUncY = WrapPiSub(ey - next.tr.baseEvalYaw);
				nextUncP = ep - next.tr.baseEvalPitch;
			}
			const bool sameTrans = prev.tr.active && (next.tr.startMs == prev.tr.startMs);
			const float nDec0    = EvalTransitionEntryDecay(next.tr, 0.0f, next.tr.baseW);
			if (sameTrans) {
				next.tr.entryYawOff   = prev.tr.entryYawOff;
				next.tr.entryPitchOff = prev.tr.entryPitchOff;
			} else if (nDec0 > 0.35f) {
				// Absorb full 1-tick transition entry delta with fast 55ms decay (0 wrong-way snapbacks AND 0 Mode 53 drift!).
				const float invD = 1.0f / nDec0;
				next.tr.entryYawOff   = (std::clamp)(WrapPiSub(prevDispY - (p.yaw + nextUncY)) * invD, -0.12f, 0.12f);
				next.tr.entryPitchOff = (std::clamp)((prevDispP - (p.pitch + nextUncP)) * invD, -0.06f, 0.06f);
			}
		} else {
			nextUncY = (std::clamp)(static_cast<float>(uncDx) * nextEffGY, -2.5f, 2.5f);
			nextUncP = (std::clamp)(static_cast<float>(uncDy) * nextEffGP, -0.9f, 0.9f);
		}
		const float nDec = next.tr.active ? EvalTransitionEntryDecay(next.tr, 0.0f, next.tr.baseW) : 0.0f;
		const float nextBaseY = WrapPiSub(p.yaw + nextUncY + nDec * next.tr.entryYawOff);
		const float nextBaseP = p.pitch + nextUncP + nDec * next.tr.entryPitchOff;
		next.nonMouseDYaw   = WrapPiSub(nextBaseY - prevDispY);
		next.nonMouseDPitch = (hitPitWall && prev.pitchClampDir != 0) ? 0.0f : (nextBaseP - prevDispP);
		(void)usedPrevTrEval;
	} else {
		next.nonMouseDYaw   = WrapPiSub(actualDYaw - predDYaw - gStepY + uPrev * prevNmY);
		next.nonMouseDPitch = Fin0((hitPitWall && prev.pitchClampDir != 0) ? 0.0f : (actualDPitch - predDPitch - gStepP + uPrev * prevNmP));
	}
	next.nonMouseDRoll  = WrapPiSub(actualDRoll + uPrev * prevNmR);
	next.pitchClampDir  = pitClampDir;
	next.pivotZ         = p.pivotZ;
	const float uPrevLoc = (std::clamp)(uPrev, -0.25f, 0.98f);
	for (int i = 0; i < 3; ++i) {
		next.currTargetPos[i] = p.targetPos[i];
		next.prevTargetPos[i] = prev.currTargetPos[i] + uPrev    * (prev.prevTargetPos[i] - prev.currTargetPos[i]);
		next.localOffCurr[i]  = p.localOff[i];
		next.localOffPrev[i]  = prev.localOffCurr[i]  + uPrevLoc * (prev.localOffPrev[i]  - prev.localOffCurr[i]);
	}
	if (fabsf(predDPitch) > 1e-5f) {
		const float cp = cosf(predDPitch), sp = sinf(predDPitch);
		const float lz = next.localOffPrev[2] - p.pivotZ;
		const float nx = next.localOffPrev[0] * cp - lz * sp;
		const float nz = next.localOffPrev[0] * sp + lz * cp + p.pivotZ;
		next.localOffPrev[0] = nx;
		next.localOffPrev[2] = nz;
	}
	next.scaleYaw           = cal.scaleYaw;
	next.scalePitch         = cal.scalePitch;
	next.fovScale           = p.fovScale;
	next.prevFovScale       = prev.valid ? (prev.fovScale + (std::clamp)(uPrev, 0.0f, 1.0f) * (prev.prevFovScale - prev.fovScale)) : p.fovScale;
	next.liveMouseGain      = p.transMouseGain;
	next.liveMouseGainPitch = p.transMouseGainPitch;
	next.baseRawX      = m_tickBaseRawX;
	next.baseRawY      = m_tickBaseRawY;
	next.mode          = p.mode;
	next.mouseIgnored  = nextIgnored;
	next.valid         = true;

	if (m_tickClickValid && !m_tickClickHasFire) {
		m_tickClickFireYaw = p.yaw;
		m_tickClickFirePit = p.pitch;
		m_tickClickHasFire = true;
		// Snapshot live camera angle at exact LMB click time using `prev` before subsequent subticks overwrite m_subLast.
		const bool usePrevSub = prev.valid && prev.publishQpc > 0 && prev.periodQpc > 0 && m_tickClickQpc >= prev.publishQpc;
		const int64_t refPub = usePrevSub ? prev.publishQpc : m_prevSnap.publishQpc;
		const int64_t refPer = usePrevSub ? prev.periodQpc  : m_prevSnap.simPeriodQpc;
		if (refPub > 0 && refPer > 0) {
			const float uClk = (!usePrevSub && m_prevSnap.snapped) ? 0.0f
				: (1.0f - MapSmoothAlpha(static_cast<float>(static_cast<double>(m_tickClickQpc - refPub) / static_cast<double>(refPer))));
			const int32_t cDx = m_tickClickRawX - (usePrevSub ? prev.baseRawX : m_prevSnap.baseRawX);
			const int32_t cDy = m_tickClickRawY - (usePrevSub ? prev.baseRawY : m_prevSnap.baseRawY);
			const float cGainY = usePrevSub ? (prev.mouseIgnored ? 0.0f : (prev.fovScale * prev.liveMouseGain))      : (m_prevSnap.fovScale * m_prevSnap.liveMouseGain);
			const float cGainP = usePrevSub ? (prev.mouseIgnored ? 0.0f : (prev.fovScale * prev.liveMouseGainPitch)) : (m_prevSnap.fovScale * m_prevSnap.liveMouseGainPitch);
			const float cScY   = usePrevSub ? prev.scaleYaw   : m_prevSnap.scaleYaw;
			const float cScP   = usePrevSub ? prev.scalePitch : m_prevSnap.scalePitch;
			float cTrAddY = (std::clamp)(static_cast<float>(cDx) * cScY * cGainY, -2.5f, 2.5f);
			float cTrAddP = (std::clamp)(static_cast<float>(cDy) * cScP * cGainP, -0.9f, 0.9f);
			if (usePrevSub && prev.tr.active) {
				const float clkAgeMs = (freqLi.QuadPart > 0) ? static_cast<float>(static_cast<double>(m_tickClickQpc - prev.publishQpc) * 1000.0 / static_cast<double>(freqLi.QuadPart)) : 0.0f;
				const float rCY = prev.mouseIgnored ? 0.0f : (std::clamp)(static_cast<float>(cDx) * cScY * prev.fovScale, -2.5f, 2.5f);
				const float rCP = prev.mouseIgnored ? 0.0f : (std::clamp)(static_cast<float>(cDy) * cScP * prev.fovScale, -0.9f, 0.9f);
				float ey = 0.0f, ep = 0.0f, ew = prev.tr.baseW;
				if (EvalGtaTransition(prev.tr, rCY, rCP, clkAgeMs, ey, ep, ew)) {
					const float cDec = EvalTransitionEntryDecay(prev.tr, clkAgeMs, ew);
					cTrAddY = WrapPiSub(ey - prev.tr.baseEvalYaw) + cDec * prev.tr.entryYawOff;
					cTrAddP = (ep - prev.tr.baseEvalPitch) + cDec * prev.tr.entryPitchOff;
				}
			}
			m_tickClickLiveYaw = WrapPiSub((usePrevSub ? prev.currYaw : m_prevSnap.currYaw) - uClk * (usePrevSub ? prev.nonMouseDYaw : m_prevSnap.nonMouseDYaw) + cTrAddY);
			m_tickClickLivePit = (std::clamp)((usePrevSub ? prev.currPitch : m_prevSnap.currPitch) - uClk * (usePrevSub ? prev.nonMouseDPitch : m_prevSnap.nonMouseDPitch) + cTrAddP, -1.45f, 1.45f);
			m_tickClickPostDrf = static_cast<float>(m_tickClickPostDx) * cScY * cGainY;
			m_tickClickHasLive = true;
		}
	}
	m_subLast         = next;
	m_subCamUsed      = true;
	m_preRenderSubPub = preRender;
	if (IsDebugSessionActive()) {
		constexpr float kR2D = 57.29577951308232f;
		const double qToMs = (freqLi.QuadPart > 0) ? (1000.0 / static_cast<double>(freqLi.QuadPart)) : 0.0001;
		DebugDeepSubtickSample ds{};
		ds.frameId = next.baseFrameId; ds.rejectReason = 0u; ds.preRender = preRender;
		ds.inTrans = p.inTransition; ds.trAnalytic = next.tr.active; ds.mouseIgn = next.mouseIgnored; ds.mode = p.mode;
		ds.trFrac = (next.tr.active && next.tr.durMs > 0u) ? (next.tr.elapsedMs / static_cast<float>(next.tr.durMs)) : 0.0f;
		ds.dtMs = realDtMs; ds.dtGameMs = static_cast<float>(static_cast<double>(stepQpc) * qToMs);
		ds.perMs = static_cast<float>(static_cast<double>(usePer) * qToMs); ds.uPrev = uPrev;
		ds.subDx = subDx; ds.subDy = subDy; ds.actYDeg = actualDYaw * kR2D; ds.predYDeg = predDYaw * kR2D;
		ds.nmYDeg = next.nonMouseDYaw * kR2D; ds.entOffYDeg = next.tr.entryYawOff * kR2D;
		ds.w = next.tr.active ? next.tr.baseW : 1.0f; ds.liveG = next.liveMouseGain;
		DebugDeepRecordSubtick(ds);
	}

	const uint32_t seq = m_subCamSeq.load(std::memory_order_relaxed);
	m_subCamSeq.store(seq + 1u, std::memory_order_release);
	std::atomic_thread_fence(std::memory_order_release);
	m_subCam = next;
	m_subCamSeq.store(seq + 2u, std::memory_order_release);
}

bool Camera1000Hz::ReadSubCamLockFree(SubCamState &out, int64_t latchLivePoseQpc) const
{
	for (int tries = 0; tries < 6; ++tries) {
		const uint32_t s0 = m_subCamSeq.load(std::memory_order_acquire);
		if (s0 & 1u) { YieldProcessor(); continue; }
		out = m_subCam;
		std::atomic_thread_fence(std::memory_order_acquire);
		if (s0 == m_subCamSeq.load(std::memory_order_relaxed)) {
			if (out.valid && latchLivePoseQpc > 0 && mc::retained::HasLocalLivePose())
				mc::retained::LatchRtLocalLivePose(latchLivePoseQpc);
			return out.valid;
		}
	}
	return false;
}

void Camera1000Hz::FinalizeSubtickHandoff(Snapshot &next, uint64_t frameId, int64_t originQpc, int64_t usePeriod, bool allow, bool inTransition, bool lmbHeld)
{
	if (!m_camMatrixVerified && allow && !next.snapped) {
		float mf[3]{};
		if (SafeReadBytes(reinterpret_cast<const void *>(gta::kTheCamera + kOffCameraMatrix + 0x10u), mf, sizeof(mf))) {
			const float h = sqrtf(mf[0] * mf[0] + mf[1] * mf[1]);
			if (h > 1e-3f) {
				const float my = atan2f(mf[1], mf[0]), mp = atan2f(mf[2], h);
				if (fabsf(WrapPiSub(my - next.currYaw)) < 0.03f && fabsf(mp - next.currPitch) < 0.03f)
					m_camMatrixVerified = true;
			}
		}
	}
	const bool subExiting = mc::sim::IsSubtickExiting();
	const bool prePublished = m_preRenderSubPub;
	m_preRenderSubPub = false;
	if (!subExiting && prePublished && m_subCamUsed && !next.snapped && allow && m_subLast.valid && m_subLast.publishQpc > 0 && m_subLast.periodQpc > 0) {
		// Pre-render subtick ALREADY published this exact CGame::Process() tick ~5-10ms earlier (zero Scene3D+HUD blackout!).
		// Promote m_subLast's baseFrameId to frameId so RenderThread stays on m_subCam continuously (0.0mm), while
		// keeping next.publishQpc/simPeriodQpc on the true full-Sim cadence so world MotionTracker alpha never saturates at 1.35!
		m_subLast.baseFrameId  = frameId;
		m_subLast.mouseIgnored = next.mouseIgnored;
		next.nonMouseDYaw     = Fin0(m_subLast.nonMouseDYaw);
		next.nonMouseDPitch   = Fin0(m_subLast.nonMouseDPitch);
		next.nonMouseDRoll    = Fin0(m_subLast.nonMouseDRoll);
		memcpy(next.prevTargetPos, m_subLast.prevTargetPos, sizeof(next.prevTargetPos));
		memcpy(next.localOffPrev,  m_subLast.localOffPrev,  sizeof(next.localOffPrev));
		const uint32_t seq = m_subCamSeq.load(std::memory_order_relaxed);
		m_subCamSeq.store(seq + 1u, std::memory_order_release);
		std::atomic_thread_fence(std::memory_order_release);
		m_subCam = m_subLast;
		m_subCamSeq.store(seq + 2u, std::memory_order_release);
		m_subCamUsed = false;
		return;
	}
	float prevSubFov = next.fovScale;
	int64_t handoffSubPeriod = 0;
	if (m_subCamUsed && !next.snapped && m_subLast.valid && m_subLast.publishQpc > 0 && m_subLast.periodQpc > 0) {
		const int64_t subDt = (std::max)(1LL, originQpc - m_subLast.publishQpc);
		const float prevSA = MapSmoothAlpha(static_cast<float>(static_cast<double>(subDt) / static_cast<double>(m_subLast.periodQpc)));
		const float uSub   = (std::clamp)(1.0f - prevSA, -0.35f, 0.98f);
		prevSubFov = m_subLast.fovScale + (std::clamp)(uSub, 0.0f, 1.0f) * (m_subLast.prevFovScale - m_subLast.fovScale);
		const int32_t sDx  = next.baseRawX - m_subLast.baseRawX, sDy = next.baseRawY - m_subLast.baseRawY;
		const float sGainY = m_subLast.mouseIgnored ? 0.0f : (m_subLast.fovScale * m_subLast.liveMouseGain);
		const float sGainP = m_subLast.mouseIgnored ? 0.0f : (m_subLast.fovScale * m_subLast.liveMouseGainPitch);
		const float sPredY = (std::clamp)(static_cast<float>(sDx) * m_subLast.scaleYaw   * sGainY, -2.5f, 2.5f);
		float       sPredP = (std::clamp)(static_cast<float>(sDy) * m_subLast.scalePitch * sGainP, -0.9f, 0.9f);
		if ((m_subLast.pitchClampDir > 0 && sPredP > 0.0f) || (m_subLast.pitchClampDir < 0 && sPredP < 0.0f))
			sPredP = 0.0f;
		const float sActP  = next.currPitch - m_subLast.currPitch;
		const bool  sWall  = !inTransition && !m_prevInTransition && !lmbHeld && !m_subLast.mouseIgnored && (fabsf(next.currPitch) > 0.35f) &&
		                     (fabsf(sPredP) > 0.002f) && (fabsf(sActP) < 0.0015f);
		int32_t curRawX = next.baseRawX, curRawY = next.baseRawY;
		if (RawInputThread::Instance().IsRunning()) RawInputThread::Instance().ReadTotalRaw(curRawX, curRawY);
		const float dGY = (m_subLast.scaleYaw * sGainY) - (next.mouseIgnored ? 0.0f : (next.scaleYaw * next.fovScale * next.liveMouseGain));
		const float dGP = (m_subLast.scalePitch * sGainP) - (next.mouseIgnored ? 0.0f : (next.scalePitch * next.fovScale * next.liveMouseGainPitch));
		const float gSY = (m_subLast.mouseIgnored == next.mouseIgnored && fabsf(dGY) > 1e-7f) ? (std::clamp)(static_cast<float>(curRawX - next.baseRawX) * dGY, -0.5f, 0.5f) : 0.0f;
		const float gSP = (m_subLast.mouseIgnored == next.mouseIgnored && !sWall && next.pitchClampDir == 0 && m_subLast.pitchClampDir == 0 && fabsf(dGP) > 1e-7f)
			? (std::clamp)(static_cast<float>(curRawY - next.baseRawY) * dGP, -0.4f, 0.4f) : 0.0f;
		next.nonMouseDYaw   = WrapPiSub(WrapPiSub(next.currYaw - m_subLast.currYaw) - sPredY - gSY + uSub * Fin0(m_subLast.nonMouseDYaw));
		next.nonMouseDPitch = Fin0(((sWall && m_subLast.pitchClampDir != 0) || next.pitchClampDir != 0) ? 0.0f : (sActP - sPredP - gSP + uSub * Fin0(m_subLast.nonMouseDPitch)));
		next.nonMouseDRoll  = WrapPiSub(WrapPiSub(next.currRoll - m_subLast.currRoll) + uSub * Fin0(m_subLast.nonMouseDRoll));
		if (sWall) next.pitchClampDir = (sPredP > 0.0f) ? 1 : -1;
		const float uSubLoc = (std::clamp)(uSub, -0.25f, 0.98f);
		for (int i = 0; i < 3; ++i) {
			next.prevTargetPos[i] = m_subLast.currTargetPos[i] + uSub    * (m_subLast.prevTargetPos[i] - m_subLast.currTargetPos[i]);
			next.localOffPrev[i]  = m_subLast.localOffCurr[i]  + uSubLoc * (m_subLast.localOffPrev[i]  - m_subLast.localOffCurr[i]);
		}
		if (fabsf(sPredP) > 1e-5f) {
			const float cp = cosf(sPredP), sp = sinf(sPredP);
			const float lz = next.localOffPrev[2] - next.pivotZ;
			const float nx = next.localOffPrev[0] * cp - lz * sp;
			const float nz = next.localOffPrev[0] * sp + lz * cp + next.pivotZ;
			next.localOffPrev[0] = nx;
			next.localOffPrev[2] = nz;
		}
		const int64_t prevSp = (m_subPrevSpanQpc > 0) ? m_subPrevSpanQpc : m_subLast.periodQpc;
		const int64_t hSpan  = (std::clamp)(subDt + static_cast<int64_t>(static_cast<double>(uSub) * static_cast<double>(prevSp)), m_subLast.periodQpc / 2, usePeriod);
		m_subPrevSpanQpc     = hSpan;
		handoffSubPeriod     = (std::max)(m_subLast.periodQpc, static_cast<int64_t>(static_cast<double>(hSpan) / 1.25));
	} else {
		m_subEmaPeriodQpc  = 0;
		m_subPrevSpanQpc   = usePeriod;
		m_subNomLockStreak = m_subSlowStreak = 0;
	}
	const int64_t prevSubPeriod = (handoffSubPeriod > 0) ? handoffSubPeriod : ((m_subCamUsed && m_subLast.valid && m_subLast.periodQpc > 0) ? m_subLast.periodQpc : 0);
	const bool keepSubTimeline = !subExiting && (prevSubPeriod > 0 && prevSubPeriod < usePeriod && allow && !next.snapped);
	m_subLast = SubCamState{};
	m_subLast.baseFrameId = frameId; m_subLast.publishQpc = originQpc;
	m_subLast.periodQpc = keepSubTimeline ? prevSubPeriod : usePeriod;
	m_subLast.currYaw = next.currYaw; m_subLast.currPitch = next.currPitch; m_subLast.currRoll = next.currRoll;
	m_subLast.nonMouseDYaw = next.nonMouseDYaw; m_subLast.nonMouseDPitch = next.nonMouseDPitch; m_subLast.nonMouseDRoll = next.nonMouseDRoll;
	memcpy(m_subLast.currTargetPos, next.currTargetPos, sizeof(m_subLast.currTargetPos));
	memcpy(m_subLast.prevTargetPos, next.prevTargetPos, sizeof(m_subLast.prevTargetPos));
	memcpy(m_subLast.localOffCurr, next.localOffCurr, sizeof(m_subLast.localOffCurr));
	memcpy(m_subLast.localOffPrev, next.localOffPrev, sizeof(m_subLast.localOffPrev));
	m_subLast.pivotZ = next.pivotZ;
	m_subLast.scaleYaw = next.scaleYaw; m_subLast.scalePitch = next.scalePitch;
	m_subLast.fovScale = next.fovScale;
	m_subLast.prevFovScale = prevSubFov;
	m_subLast.liveMouseGain = next.liveMouseGain; m_subLast.liveMouseGainPitch = next.liveMouseGainPitch;
	m_subLast.baseRawX = next.baseRawX; m_subLast.baseRawY = next.baseRawY;
	m_subLast.mode = next.mode; m_subLast.pitchClampDir = next.pitchClampDir; m_subLast.mouseIgnored = next.mouseIgnored; m_subLast.valid = !subExiting && allow && !next.snapped;
	if (keepSubTimeline || subExiting) {
		const uint32_t seq = m_subCamSeq.load(std::memory_order_relaxed);
		m_subCamSeq.store(seq + 1u, std::memory_order_release);
		std::atomic_thread_fence(std::memory_order_release);
		m_subCam = m_subLast;
		m_subCamSeq.store(seq + 2u, std::memory_order_release);
	}
	m_subCamUsed = false;
}

} // namespace mc::input
