// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "debug_session.h"

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace mc {

namespace {

constexpr float    kRadToDeg     = 57.29577951308232f;
constexpr float    kPi           = 3.14159265358979323846f;
constexpr float    kTwoPi        = 6.28318530717958647692f;
constexpr uint32_t kTopJumps     = 12u;
constexpr uint32_t kTopShots     = 12u;
constexpr uint32_t kSimRingSz    = 20u;
constexpr uint32_t kRndRingSz    = 24u;
constexpr uint32_t kModeHistSz   = 80u;

inline float WrapPiLocal(float a)
{
	while (a >  kPi) a -= kTwoPi;
	while (a < -kPi) a += kTwoPi;
	return a;
}

inline float ErrRadToCm30m(float errRad)
{
	const float clamped = (std::min)(fabsf(errRad), 1.45f);
	return 3000.0f * tanf(clamped);
}

struct JumpEvent {
	uint64_t frameId    = 0;
	int16_t  mode       = 0;
	bool     isNewSim   = false;
	bool     snapped    = false;
	bool     useSub     = false;
	bool     hasTarget  = false;
	float    aPrev      = 0.0f;
	float    aCur       = 0.0f;
	float    dYawDeg    = 0.0f;
	float    dPitDeg    = 0.0f;
	float    dPosCm     = 0.0f;
	int32_t  liveDx     = 0;
	int32_t  liveDy     = 0;
	int32_t  prevLiveDx = 0;
	int32_t  prevLiveDy = 0;
	float    liveYDeg   = 0.0f;
	float    livePDeg   = 0.0f;
	float    nmYawDeg   = 0.0f;
	float    nmPitDeg   = 0.0f;
	float    score      = 0.0f;
};

struct SimTraceRow {
	uint64_t fId = 0;
	int16_t  mode = 0;
	uint8_t  snapMask = 0;
	bool     allow = false, trans = false, fb = false, hasTgt = false, subUsed = false;
	float    dtMs = 0.0f, uPrev = 0.0f, fov = 0.0f;
	int32_t  rawDx = 0, rawDy = 0, consDx = 0, consDy = 0, lagX = 0, lagY = 0;
	float    gtaDx = 0.0f, gtaDy = 0.0f;
	float    actY = 0.0f, actP = 0.0f, predY = 0.0f, predP = 0.0f, nmY = 0.0f, nmP = 0.0f;
	float    simY = 0.0f, simP = 0.0f, camPos[3]{}, loc[3]{}, locPrev[3]{}, dCcam = 0.0f, dSrc = 0.0f, dTgt = 0.0f;
};

struct RndTraceRow {
	uint64_t fId = 0;
	int16_t  mode = 0;
	bool     isNew = false, snapped = false, useSub = false;
	float    alpha = 0.0f, uCam = 0.0f, outY = 0.0f, outP = 0.0f, simY = 0.0f, simP = 0.0f;
	float    dYaw = 0.0f, dPit = 0.0f, dPosCm = 0.0f, dTgtCm = 0.0f, dLocCm = 0.0f;
	float    liveY = 0.0f, liveP = 0.0f, nmY = 0.0f, nmP = 0.0f, orbP = 0.0f, projSc = 1.0f;
	float    locOut[3]{};
	int32_t  liveDx = 0, liveDy = 0;
};

struct ShotEvent {
	uint64_t frameId      = 0;
	int16_t  mode         = 0;
	bool     cbug         = false;
	float    clickToSimMs = 0.0f;
	float    errYawDeg    = 0.0f;
	float    errPitDeg    = 0.0f;
	float    totErrDeg    = 0.0f;
	float    miss30mCm    = 0.0f;
	float    driftDeg     = 0.0f;
	int32_t  postClickDx  = 0;
	float    predErrYaw   = 0.0f;
};

struct CamStats {
	// Sim-side aggregates (written only by SimThread under g_camLock)
	uint64_t simTicks       = 0;
	uint64_t cbugTicks      = 0;
	uint64_t transTicks     = 0;
	uint64_t lmbTicks       = 0;
	uint64_t rmbTicks       = 0;
	uint64_t mode4Ticks     = 0;
	uint64_t mode53Ticks    = 0;
	uint64_t modeOtherTicks = 0;
	uint32_t modeHist[kModeHistSz]{};
	uint64_t desyncTicks    = 0;
	uint64_t fallbackTicks  = 0;
	uint64_t gta0RawNZ      = 0;
	uint64_t raw0GtaNZ      = 0;
	int32_t  maxDesyncCnt   = 0;
	int32_t  maxBaseLagX    = 0;
	int32_t  maxBaseLagY    = 0;
	uint64_t snapTotal      = 0;
	uint32_t snapBits[8]{};
	float    simDtMin       = 1e9f;
	float    simDtMax       = 0.0f;
	double   simDtSum       = 0.0;
	uint64_t simDtCnt       = 0;
	uint64_t earlyTicks     = 0;
	uint64_t lateTicks      = 0;

	uint64_t predSamples    = 0;
	double   predErrYawSum  = 0.0;
	float    predErrYawMax  = 0.0f;
	uint64_t predPitSamples = 0;
	double   predErrPitSum  = 0.0;
	float    predErrPitMax  = 0.0f;
	uint64_t trPredSamples  = 0;
	double   trPredErrSum   = 0.0;
	float    trPredErrMax   = 0.0f;
	double   trGainRatioSum = 0.0;
	uint64_t trGainRatioCnt = 0;
	double   rawGtaRatioSum = 0.0;
	uint64_t rawGtaRatioCnt = 0;
	float    rawGtaRatioMin = 1e9f;
	float    rawGtaRatioMax = 0.0f;

	float    cal4Yaw = 0.0f, cal4Pit = 0.0f;
	uint32_t cal4Hits = 0;
	float    cal53Yaw = 0.0f, cal53Pit = 0.0f;
	uint32_t cal53Hits = 0;
	float    cal18Yaw = 0.0f, cal18Pit = 0.0f;
	uint32_t cal18Hits = 0;

	// Shot / bullet deviation forensics
	uint64_t clickTotal     = 0;
	uint64_t clickAim       = 0;
	double   shotErrDegSum  = 0.0;
	float    shotErrDegMax  = 0.0f;
	double   shotMissCmSum  = 0.0;
	float    shotMissCmMax  = 0.0f;
	double   shotDriftSum   = 0.0;
	float    shotDriftMax   = 0.0f;
	double   shotLatMsSum   = 0.0;
	float    shotLatMsMax   = 0.0f;
	uint32_t missLt5cm      = 0;
	uint32_t miss5to15cm    = 0;
	uint32_t miss15to30cm   = 0;
	uint32_t missGt30cm     = 0;
	ShotEvent topShots[kTopShots]{};
	uint32_t  topShotCnt    = 0;

	// Render-side aggregates (written only by RenderThread under g_camLock)
	uint64_t rndFrames      = 0;
	uint64_t handoffCnt     = 0;
	uint64_t alphaBackwards = 0;
	uint64_t alphaZero      = 0;
	uint64_t alphaExtrap    = 0;
	uint64_t pitReversals   = 0;
	uint64_t yawReversals   = 0;
	uint64_t posReversals   = 0;
	uint64_t subFrames      = 0;
	uint64_t subEnterCnt    = 0;
	uint64_t subExitCnt     = 0;
	uint64_t hoGt010        = 0;
	uint64_t hoGt025        = 0;
	uint64_t hoNoMouseGt025 = 0;
	uint64_t hoGt050        = 0;
	uint64_t hoGt100        = 0;
	float    hoMaxYawDeg    = 0.0f;
	float    hoMaxPitDeg    = 0.0f;
	float    hoMaxPosCm     = 0.0f;
	float    repMaxYawDeg   = 0.0f;
	float    repMaxPitDeg   = 0.0f;
	float    repMaxPosCm    = 0.0f;
	float    subMaxPosCm    = 0.0f;
	float    subExitMaxPos  = 0.0f;
	float    subExitMaxYaw  = 0.0f;
	float    subExitMaxPit  = 0.0f;
	float    maxTgtStepCm   = 0.0f;
	float    maxLocStepCm   = 0.0f;
	float    maxOrbitDPDeg  = 0.0f;
	float    maxProjScDelta = 0.0f;
	double   liveVsSimSum   = 0.0;
	float    liveVsSimMax   = 0.0f;
	uint64_t liveVsSimCnt   = 0;
	JumpEvent topJumps[kTopJumps]{};
	uint32_t  topJumpCnt    = 0;

	bool     hasPrevRnd     = false;
	bool     prevRndUseSub  = false;
	bool     prevRndHasTgt  = false;
	uint64_t prevRndFId     = 0;
	float    prevRndAlpha   = 0.0f;
	float    prevRndYaw     = 0.0f;
	float    prevRndPit     = 0.0f;
	float    prevRndPos[3]{};
	float    prevRndTgt[3]{};
	float    prevRndLoc[3]{};
	float    prevDPos[3]{};
	bool     hasPrevDPos    = false;
	float    prevDPitSign   = 0.0f;
	float    prevDYawSign   = 0.0f;
	uint8_t  posIdleFrames  = 0u;
	uint8_t  pitIdleFrames  = 0u;
	uint8_t  yawIdleFrames  = 0u;
	int32_t  prevLiveDx     = 0;
	int32_t  prevLiveDy     = 0;

	SimTraceRow simRing[kSimRingSz]{};
	uint32_t    simRingHead = 0, simRingCnt = 0;
	RndTraceRow rndRing[kRndRingSz]{};
	uint32_t    rndRingHead = 0, rndRingCnt = 0;
	float       bestTraceScore = 0.0f;
	uint64_t    bestTraceFId   = 0;
	SimTraceRow worstSim[kSimRingSz]{};
	uint32_t    worstSimCnt    = 0;
	RndTraceRow worstRnd[kRndRingSz]{};
	uint32_t    worstRndCnt    = 0;
	uint32_t    postJumpRemain = 0;

	float       bestPosScore     = 0.0f;
	uint64_t    bestPosFId       = 0;
	SimTraceRow worstPosSim[kSimRingSz]{};
	uint32_t    worstPosSimCnt   = 0;
	RndTraceRow worstPosRnd[kRndRingSz]{};
	uint32_t    worstPosRndCnt   = 0;
	uint32_t    postPosJumpRem   = 0;
};

SRWLOCK  g_camLock = SRWLOCK_INIT;
CamStats g_cs{};

bool IsAimMode(int16_t m)
{
	return m == 53 || m == 55 || m == 65 || m == 7 || m == 8 || m == 34 || m == 45 || m == 46 || m == 51;
}

} // namespace

void DebugSessionCamReset()
{
	AcquireSRWLockExclusive(&g_camLock);
	g_cs = CamStats{};
	ReleaseSRWLockExclusive(&g_camLock);
}

void DebugSessionRecordCamSim(const DebugCamSimSample &s)
{
	if (!IsDebugSessionActive())
		return;
	AcquireSRWLockExclusive(&g_camLock);
	auto &c = g_cs;
	++c.simTicks;
	if (s.cbugActive)   ++c.cbugTicks;
	if (s.inTransition) ++c.transTicks;
	if (s.lmbHeld)      ++c.lmbTicks;
	if (s.rmbHeld)      ++c.rmbTicks;
	if (s.mode == 4)       ++c.mode4Ticks;
	else if (s.mode == 53) ++c.mode53Ticks;
	else                   ++c.modeOtherTicks;
	if (s.mode >= 0 && static_cast<uint32_t>(s.mode) < kModeHistSz)
		++c.modeHist[static_cast<uint32_t>(s.mode)];

	const int32_t gxi = static_cast<int32_t>(lroundf(s.gtaDx)), gyi = static_cast<int32_t>(lroundf(s.gtaDy));
	const int32_t dsx = abs(gxi - s.rawDx);
	const int32_t dsyPos = abs(gyi - s.rawDy), dsyNeg = abs(gyi + s.rawDy);
	const int32_t dsy = (dsyNeg <= 1 && abs(s.rawDy) >= 1 && dsyNeg < dsyPos) ? dsyNeg : dsyPos;
	const int32_t dsm = (dsx > dsy) ? dsx : dsy;
	if (dsm > 0) ++c.desyncTicks;
	if (dsm > c.maxDesyncCnt) c.maxDesyncCnt = dsm;
	if (s.baseFallback) ++c.fallbackTicks;
	if (gxi == 0 && s.rawDx != 0) ++c.gta0RawNZ;
	if (s.rawDx == 0 && gxi != 0) ++c.raw0GtaNZ;
	if (abs(s.baseLagX) > c.maxBaseLagX) c.maxBaseLagX = abs(s.baseLagX);
	if (abs(s.baseLagY) > c.maxBaseLagY) c.maxBaseLagY = abs(s.baseLagY);

	SimTraceRow sr{};
	sr.fId = s.frameId; sr.mode = s.mode; sr.snapMask = s.snapMask; sr.allow = s.allow; sr.trans = s.inTransition;
	sr.fb = s.baseFallback; sr.hasTgt = s.hasTarget; sr.subUsed = s.subUsed; sr.dtMs = s.simDtMs; sr.uPrev = s.uPrev; sr.fov = s.fov;
	sr.rawDx = s.rawDx; sr.rawDy = s.rawDy; sr.consDx = s.consumedDx; sr.consDy = s.consumedDy;
	sr.lagX = s.baseLagX; sr.lagY = s.baseLagY; sr.gtaDx = s.gtaDx; sr.gtaDy = s.gtaDy;
	sr.actY = s.actualDYaw * kRadToDeg; sr.actP = s.actualDPitch * kRadToDeg;
	sr.predY = s.predDYaw * kRadToDeg; sr.predP = s.predDPitch * kRadToDeg;
	sr.nmY = s.nonMouseDYaw * kRadToDeg; sr.nmP = s.nonMouseDPitch * kRadToDeg;
	sr.simY = s.simYaw * kRadToDeg; sr.simP = s.simPitch * kRadToDeg;
	memcpy(sr.camPos, s.camPos, sizeof(sr.camPos)); memcpy(sr.loc, s.locCurr, sizeof(sr.loc)); memcpy(sr.locPrev, s.locPrev, sizeof(sr.locPrev));
	sr.dCcam = s.dCcam; sr.dSrc = s.dSrc; sr.dTgt = s.dTgtMat;
	c.simRing[c.simRingHead] = sr;
	c.simRingHead = (c.simRingHead + 1u) % kSimRingSz;
	if (c.simRingCnt < kSimRingSz) ++c.simRingCnt;

	if (s.snapped) {
		++c.snapTotal;
		for (int b = 0; b < 8; ++b)
			if (s.snapMask & (1u << b)) ++c.snapBits[b];
	}
	if (s.simDtMs > 0.01f && s.simDtMs < 500.0f) {
		if (s.simDtMs < c.simDtMin) c.simDtMin = s.simDtMs;
		if (s.simDtMs > c.simDtMax) c.simDtMax = s.simDtMs;
		c.simDtSum += static_cast<double>(s.simDtMs);
		++c.simDtCnt;
		if (s.periodMs > 0.5f) {
			if (s.simDtMs < s.periodMs * 0.80f) ++c.earlyTicks;
			if (s.simDtMs > s.periodMs * 1.20f) ++c.lateTicks;
		}
	}

	c.cal4Yaw = s.cal4Yaw;   c.cal4Pit = s.cal4Pit;   c.cal4Hits = s.cal4Hits;
	c.cal53Yaw = s.cal53Yaw; c.cal53Pit = s.cal53Pit; c.cal53Hits = s.cal53Hits;
	c.cal18Yaw = s.cal18Yaw; c.cal18Pit = s.cal18Pit; c.cal18Hits = s.cal18Hits;

	if (!s.snapped && !s.inTransition) {
		if (abs(s.consumedDx) >= 4) {
			const float errYawDeg = fabsf(WrapPiLocal(s.actualDYaw - s.predDYaw)) * kRadToDeg;
			c.predErrYawSum += static_cast<double>(errYawDeg);
			if (errYawDeg > c.predErrYawMax) c.predErrYawMax = errYawDeg;
			++c.predSamples;
			if (fabsf(s.gtaDx) > 0.5f) {
				const float ratio = fabsf(s.gtaDx / static_cast<float>(s.consumedDx));
				if (ratio > 0.05f && ratio < 20.0f) {
					c.rawGtaRatioSum += static_cast<double>(ratio);
					++c.rawGtaRatioCnt;
					if (ratio < c.rawGtaRatioMin) c.rawGtaRatioMin = ratio;
					if (ratio > c.rawGtaRatioMax) c.rawGtaRatioMax = ratio;
				}
			}
		}
		if (!s.lmbHeld && abs(s.consumedDy) >= 4) {
			const float errPitDeg = fabsf(s.actualDPitch - s.predDPitch) * kRadToDeg;
			c.predErrPitSum += static_cast<double>(errPitDeg);
			if (errPitDeg > c.predErrPitMax) c.predErrPitMax = errPitDeg;
			++c.predPitSamples;
		}
	} else if (!s.snapped && s.inTransition && abs(s.consumedDx) >= 4) {
		const float errYawDeg = fabsf(WrapPiLocal(s.actualDYaw - s.predDYaw)) * kRadToDeg;
		c.trPredErrSum += static_cast<double>(errYawDeg);
		if (errYawDeg > c.trPredErrMax) c.trPredErrMax = errYawDeg;
		++c.trPredSamples;
		if (fabsf(s.predDYaw) > 0.002f) {
			const float gr = s.actualDYaw / s.predDYaw;
			if (gr > -2.0f && gr < 4.0f) {
				c.trGainRatioSum += static_cast<double>(gr);
				++c.trGainRatioCnt;
			}
		}
	}

	if (s.hasClick && !s.snapped) {
		++c.clickTotal;
		if (IsAimMode(s.mode)) ++c.clickAim;
		const float eYawDeg  = s.bulletErrYaw * kRadToDeg;
		const float ePitDeg  = s.bulletErrPitch * kRadToDeg;
		const float totRad   = sqrtf(s.bulletErrYaw * s.bulletErrYaw + s.bulletErrPitch * s.bulletErrPitch);
		const float totDeg   = totRad * kRadToDeg;
		const float missCm   = ErrRadToCm30m(totRad);
		const float driftDeg = fabsf(s.postClickDrift) * kRadToDeg;
		c.shotErrDegSum += static_cast<double>(totDeg);
		if (totDeg > c.shotErrDegMax) c.shotErrDegMax = totDeg;
		c.shotMissCmSum += static_cast<double>(missCm);
		if (missCm > c.shotMissCmMax) c.shotMissCmMax = missCm;
		c.shotDriftSum  += static_cast<double>(driftDeg);
		if (driftDeg > c.shotDriftMax) c.shotDriftMax = driftDeg;
		c.shotLatMsSum  += static_cast<double>(s.clickToSimMs);
		if (s.clickToSimMs > c.shotLatMsMax) c.shotLatMsMax = s.clickToSimMs;
		if (missCm < 5.0f)       ++c.missLt5cm;
		else if (missCm < 15.0f) ++c.miss5to15cm;
		else if (missCm < 30.0f) ++c.miss15to30cm;
		else                     ++c.missGt30cm;

		ShotEvent ev{};
		ev.frameId      = s.frameId;
		ev.mode         = s.mode;
		ev.cbug         = s.cbugActive;
		ev.clickToSimMs = s.clickToSimMs;
		ev.errYawDeg    = eYawDeg;
		ev.errPitDeg    = ePitDeg;
		ev.totErrDeg    = totDeg;
		ev.miss30mCm    = missCm;
		ev.driftDeg     = driftDeg;
		ev.postClickDx  = s.postClickDx;
		ev.predErrYaw   = WrapPiLocal(s.actualDYaw - s.predDYaw) * kRadToDeg;

		if (c.topShotCnt < kTopShots) {
			c.topShots[c.topShotCnt++] = ev;
		} else {
			uint32_t worstIdx = 0;
			for (uint32_t i = 1; i < kTopShots; ++i)
				if (c.topShots[i].miss30mCm < c.topShots[worstIdx].miss30mCm) worstIdx = i;
			if (ev.miss30mCm > c.topShots[worstIdx].miss30mCm)
				c.topShots[worstIdx] = ev;
		}
	}
	ReleaseSRWLockExclusive(&g_camLock);
}

static std::atomic<bool> g_camRndDiagEnabled{ true };

void DebugSessionSetCamRenderDiagEnabled(bool en)
{
	g_camRndDiagEnabled.store(en, std::memory_order_relaxed);
}

void DebugSessionRecordCamRender(const DebugCamRenderSample &r)
{
	if (!IsDebugSessionActive() || !g_camRndDiagEnabled.load(std::memory_order_relaxed))
		return;
	AcquireSRWLockExclusive(&g_camLock);
	auto &c = g_cs;
	++c.rndFrames;
	if (r.useSub) ++c.subFrames;
	if (r.alpha <= 0.0001f) ++c.alphaZero;
	if (r.alpha > 1.0001f)  ++c.alphaExtrap;
	const float absOrbDeg = fabsf(r.orbitDPitch) * kRadToDeg;
	if (absOrbDeg > c.maxOrbitDPDeg) c.maxOrbitDPDeg = absOrbDeg;
	const float psDelta = fabsf(r.projScale - 1.0f);
	if (psDelta > c.maxProjScDelta) c.maxProjScDelta = psDelta;

	if (IsAimMode(r.mode)) {
		const float dy = WrapPiLocal(r.outYaw - r.simYaw);
		const float dp = r.outPitch - r.simPitch;
		const float cm = ErrRadToCm30m(sqrtf(dy * dy + dp * dp));
		c.liveVsSimSum += static_cast<double>(cm);
		if (cm > c.liveVsSimMax) c.liveVsSimMax = cm;
		++c.liveVsSimCnt;
	}

	float dYawDeg = 0.0f, dPitDeg = 0.0f, dPosCm = 0.0f, dTgtCm = 0.0f, dLocCm = 0.0f;
	bool isNewSim = false;
	if (c.hasPrevRnd) {
		isNewSim = (r.frameId != c.prevRndFId);
		if (!isNewSim && r.alpha < c.prevRndAlpha - 0.001f)
			++c.alphaBackwards;
		if (!c.prevRndUseSub && r.useSub) ++c.subEnterCnt;
		const bool isSubExit = (c.prevRndUseSub && !r.useSub);
		if (isSubExit) ++c.subExitCnt;

		dYawDeg = WrapPiLocal(r.outYaw - c.prevRndYaw) * kRadToDeg;
		dPitDeg = (r.outPitch - c.prevRndPit) * kRadToDeg;
		const float dx = r.outPos[0] - c.prevRndPos[0];
		const float dy = r.outPos[1] - c.prevRndPos[1];
		const float dz = r.outPos[2] - c.prevRndPos[2];
		dPosCm  = sqrtf(dx * dx + dy * dy + dz * dz) * 100.0f;
		if (r.hasTarget && c.prevRndHasTgt) {
			const float tx = r.tgtPos[0] - c.prevRndTgt[0], ty = r.tgtPos[1] - c.prevRndTgt[1], tz = r.tgtPos[2] - c.prevRndTgt[2];
			const float lx = r.locOut[0] - c.prevRndLoc[0], ly = r.locOut[1] - c.prevRndLoc[1], lz = r.locOut[2] - c.prevRndLoc[2];
			dTgtCm = sqrtf(tx * tx + ty * ty + tz * tz) * 100.0f;
			dLocCm = sqrtf(lx * lx + ly * ly + lz * lz) * 100.0f;
			if (!r.snapped) {
				if (dTgtCm > c.maxTgtStepCm) c.maxTgtStepCm = dTgtCm;
				if (dLocCm > c.maxLocStepCm) c.maxLocStepCm = dLocCm;
			}
		}
		if (!r.snapped && dPosCm > 1.5f) {
			const float invL = 100.0f / dPosCm;
			const float nx = dx * invL, ny = dy * invL, nz = dz * invL;
			if (c.hasPrevDPos && (nx * c.prevDPos[0] + ny * c.prevDPos[1] + nz * c.prevDPos[2]) < -0.5f)
				++c.posReversals;
			c.prevDPos[0] = nx; c.prevDPos[1] = ny; c.prevDPos[2] = nz;
			c.hasPrevDPos = true; c.posIdleFrames = 0u;
		} else if (r.snapped || (dPosCm < 0.25f && ++c.posIdleFrames >= 4u)) {
			c.hasPrevDPos = false;
		}
		const float absYaw  = fabsf(dYawDeg);
		const float absPit  = fabsf(dPitDeg);
		const float absAng  = (absYaw > absPit) ? absYaw : absPit;

		if (absPit > 0.25f) {
			const float sgn = (dPitDeg > 0.0f) ? 1.0f : -1.0f;
			if (c.prevDPitSign != 0.0f && sgn != c.prevDPitSign)
				++c.pitReversals;
			c.prevDPitSign = sgn; c.pitIdleFrames = 0u;
		} else if (r.snapped || (absPit < 0.05f && ++c.pitIdleFrames >= 4u)) {
			c.prevDPitSign = 0.0f;
		}
		if (absYaw > 0.25f) {
			const float sgn = (dYawDeg > 0.0f) ? 1.0f : -1.0f;
			if (c.prevDYawSign != 0.0f && sgn != c.prevDYawSign)
				++c.yawReversals;
			c.prevDYawSign = sgn; c.yawIdleFrames = 0u;
		} else if (r.snapped || (absYaw < 0.05f && ++c.yawIdleFrames >= 4u)) {
			c.prevDYawSign = 0.0f;
		}

		if (isNewSim) {
			++c.handoffCnt;
			if (!r.snapped) {
				if (absYaw > c.hoMaxYawDeg) c.hoMaxYawDeg = absYaw;
				if (absPit > c.hoMaxPitDeg) c.hoMaxPitDeg = absPit;
				if (dPosCm > c.hoMaxPosCm)  c.hoMaxPosCm  = dPosCm;
				if (absAng > 0.10f) ++c.hoGt010;
				if (absAng > 0.25f) {
					++c.hoGt025;
					if (r.liveDx == 0 && r.liveDy == 0) ++c.hoNoMouseGt025;
				}
				if (absAng > 0.50f) ++c.hoGt050;
				if (absAng > 1.00f) ++c.hoGt100;
			}
		} else if (!r.snapped) {
			if (absYaw > c.repMaxYawDeg) c.repMaxYawDeg = absYaw;
			if (absPit > c.repMaxPitDeg) c.repMaxPitDeg = absPit;
			if (dPosCm > c.repMaxPosCm)  c.repMaxPosCm  = dPosCm;
			if (r.useSub && dPosCm > c.subMaxPosCm) c.subMaxPosCm = dPosCm;
		}
		if (isSubExit && !r.snapped) {
			if (dPosCm > c.subExitMaxPos) c.subExitMaxPos = dPosCm;
			if (absYaw > c.subExitMaxYaw) c.subExitMaxYaw = absYaw;
			if (absPit > c.subExitMaxPit) c.subExitMaxPit = absPit;
		}

		if (!r.snapped && dPosCm > 3.5f && dPosCm > c.bestPosScore) {
			c.bestPosScore   = dPosCm;
			c.bestPosFId     = r.frameId;
			c.worstPosSimCnt = c.simRingCnt;
			for (uint32_t i = 0; i < c.simRingCnt; ++i)
				c.worstPosSim[i] = c.simRing[(c.simRingHead + kSimRingSz - c.simRingCnt + i) % kSimRingSz];
			const uint32_t keepPre = (c.rndRingCnt > (kRndRingSz - 5u)) ? (kRndRingSz - 5u) : c.rndRingCnt;
			c.worstPosRndCnt = keepPre;
			for (uint32_t i = 0; i < keepPre; ++i)
				c.worstPosRnd[i] = c.rndRing[(c.rndRingHead + kRndRingSz - keepPre + i) % kRndRingSz];
			c.postPosJumpRem = 5u;
		}

		if (!r.snapped && (absAng > 0.20f || dPosCm > 3.0f)) {
			const float score = absYaw + absPit * 1.5f + dPosCm * 0.15f;
			JumpEvent ev{};
			ev.frameId    = r.frameId;
			ev.mode       = r.mode;
			ev.isNewSim   = isNewSim;
			ev.snapped    = r.snapped;
			ev.useSub     = r.useSub;
			ev.hasTarget  = r.hasTarget;
			ev.aPrev      = c.prevRndAlpha;
			ev.aCur       = r.alpha;
			ev.dYawDeg    = dYawDeg;
			ev.dPitDeg    = dPitDeg;
			ev.dPosCm     = dPosCm;
			ev.liveDx     = r.liveDx;
			ev.liveDy     = r.liveDy;
			ev.prevLiveDx = c.prevLiveDx;
			ev.prevLiveDy = c.prevLiveDy;
			ev.liveYDeg   = r.liveDYaw * kRadToDeg;
			ev.livePDeg   = r.liveDPitch * kRadToDeg;
			ev.nmYawDeg   = r.nonMouseDYaw * kRadToDeg;
			ev.nmPitDeg   = r.nonMouseDPitch * kRadToDeg;
			ev.score      = score;
			if (c.topJumpCnt < kTopJumps) {
				c.topJumps[c.topJumpCnt++] = ev;
			} else {
				uint32_t worstIdx = 0;
				for (uint32_t i = 1; i < kTopJumps; ++i)
					if (c.topJumps[i].score < c.topJumps[worstIdx].score) worstIdx = i;
				if (score > c.topJumps[worstIdx].score)
					c.topJumps[worstIdx] = ev;
			}
			if (score > c.bestTraceScore) {
				c.bestTraceScore = score;
				c.bestTraceFId   = r.frameId;
				c.worstSimCnt    = c.simRingCnt;
				for (uint32_t i = 0; i < c.simRingCnt; ++i)
					c.worstSim[i] = c.simRing[(c.simRingHead + kSimRingSz - c.simRingCnt + i) % kSimRingSz];
				const uint32_t keepPre = (c.rndRingCnt > (kRndRingSz - 5u)) ? (kRndRingSz - 5u) : c.rndRingCnt;
				c.worstRndCnt = keepPre;
				for (uint32_t i = 0; i < keepPre; ++i)
					c.worstRnd[i] = c.rndRing[(c.rndRingHead + kRndRingSz - keepPre + i) % kRndRingSz];
				c.postJumpRemain = 5u; // current jump + 4 post frames
			}
		}
	}

	RndTraceRow rr{};
	rr.fId = r.frameId; rr.mode = r.mode; rr.isNew = isNewSim; rr.snapped = r.snapped; rr.useSub = r.useSub;
	rr.alpha = r.alpha; rr.uCam = r.uCam; rr.outY = r.outYaw * kRadToDeg; rr.outP = r.outPitch * kRadToDeg;
	rr.simY = r.simYaw * kRadToDeg; rr.simP = r.simPitch * kRadToDeg;
	rr.dYaw = dYawDeg; rr.dPit = dPitDeg; rr.dPosCm = dPosCm; rr.dTgtCm = dTgtCm; rr.dLocCm = dLocCm;
	rr.liveY = r.liveDYaw * kRadToDeg; rr.liveP = r.liveDPitch * kRadToDeg;
	rr.nmY = r.nonMouseDYaw * kRadToDeg; rr.nmP = r.nonMouseDPitch * kRadToDeg;
	rr.orbP = r.orbitDPitch * kRadToDeg; rr.projSc = r.projScale;
	memcpy(rr.locOut, r.locOut, sizeof(rr.locOut));
	rr.liveDx = r.liveDx; rr.liveDy = r.liveDy;
	c.rndRing[c.rndRingHead] = rr;
	c.rndRingHead = (c.rndRingHead + 1u) % kRndRingSz;
	if (c.rndRingCnt < kRndRingSz) ++c.rndRingCnt;
	if (c.postJumpRemain > 0u && c.worstRndCnt < kRndRingSz) {
		c.worstRnd[c.worstRndCnt++] = rr;
		--c.postJumpRemain;
	}
	if (c.postPosJumpRem > 0u && c.worstPosRndCnt < kRndRingSz) {
		c.worstPosRnd[c.worstPosRndCnt++] = rr;
		--c.postPosJumpRem;
	}

	c.hasPrevRnd    = true;
	c.prevRndUseSub = r.useSub;
	c.prevRndHasTgt = r.hasTarget;
	c.prevRndFId    = r.frameId;
	c.prevRndAlpha  = r.alpha;
	c.prevRndYaw    = r.outYaw;
	c.prevRndPit    = r.outPitch;
	memcpy(c.prevRndPos, r.outPos, sizeof(c.prevRndPos));
	memcpy(c.prevRndTgt, r.tgtPos, sizeof(c.prevRndTgt));
	memcpy(c.prevRndLoc, r.locOut, sizeof(c.prevRndLoc));
	c.prevLiveDx    = r.liveDx;
	c.prevLiveDy    = r.liveDy;
	ReleaseSRWLockExclusive(&g_camLock);
}

void DebugSessionCamAppendFlags(std::string &out, int &flags)
{
	CamStats c{};
	AcquireSRWLockShared(&g_camLock);
	c = g_cs;
	ReleaseSRWLockShared(&g_camLock);
	if (c.simTicks == 0 && c.rndFrames == 0)
		return;

	char line[256]{};
	if (c.alphaBackwards > 0 || c.hoNoMouseGt025 > 10) {
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  [CAM-JITTER] alphaBackwards=%llu, noMouseHandoff>0.25deg=%llu (all=%llu maxYaw=%.2fdeg maxPit=%.2fdeg maxPos=%.1fcm)\n",
		            static_cast<unsigned long long>(c.alphaBackwards),
		            static_cast<unsigned long long>(c.hoNoMouseGt025),
		            static_cast<unsigned long long>(c.hoGt025),
		            c.hoMaxYawDeg, c.hoMaxPitDeg, c.hoMaxPosCm);
		out += line;
		++flags;
	}
	if (c.clickTotal > 0) {
		const float avgMiss = static_cast<float>(c.shotMissCmSum / static_cast<double>(c.clickTotal));
		if (avgMiss > 12.0f || c.shotMissCmMax > 40.0f) {
			_snprintf_s(line, sizeof(line), _TRUNCATE,
			            "  [AIM-BULLET-DRIFT] clicks=%llu: avgMiss@30m=%.1fcm max=%.1fcm (avgErr=%.2fdeg max=%.2fdeg)\n",
			            static_cast<unsigned long long>(c.clickTotal),
			            avgMiss, c.shotMissCmMax,
			            static_cast<float>(c.shotErrDegSum / static_cast<double>(c.clickTotal)),
			            c.shotErrDegMax);
			out += line;
			++flags;
		}
	}
	if (c.posReversals > 15 || c.hoMaxPosCm > 8.0f || c.subExitMaxPos > 6.0f) {
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  [CAM-SHAKE] posRev(>1.5cm)=%llu hoMaxPos=%.1fcm subExitMaxPos=%.1fcm maxTgt=%.1fcm maxLoc=%.1fcm\n",
		            static_cast<unsigned long long>(c.posReversals), c.hoMaxPosCm, c.subExitMaxPos,
		            c.maxTgtStepCm, c.maxLocStepCm);
		out += line;
		++flags;
	}
	if (c.predSamples >= 20) {
		const float avgPred = static_cast<float>(c.predErrYawSum / static_cast<double>(c.predSamples));
		if (avgPred > 0.20f) {
			_snprintf_s(line, sizeof(line), _TRUNCATE,
			            "  [CAM-CALIB-DRIFT] predErrYaw avg=%.3fdeg max=%.2fdeg over %llu moving ticks\n",
			            avgPred, c.predErrYawMax, static_cast<unsigned long long>(c.predSamples));
			out += line;
			++flags;
		}
	}
}

void DebugSessionCamAppendReport(std::string &out)
{
	CamStats c{};
	AcquireSRWLockShared(&g_camLock);
	c = g_cs;
	ReleaseSRWLockShared(&g_camLock);
	if (c.simTicks == 0 && c.rndFrames == 0)
		return;

	char line[448]{};
	out += "[7c. CAMERA & AIM/BULLET FORENSICS]\n";
	const float avgDt = (c.simDtCnt > 0) ? static_cast<float>(c.simDtSum / static_cast<double>(c.simDtCnt)) : 0.0f;
	const float minDt = (c.simDtCnt > 0) ? c.simDtMin : 0.0f;
	_snprintf_s(line, sizeof(line), _TRUNCATE,
	            "  SimCam: ticks=%llu (cbug=%llu trans=%llu lmb=%llu rmb=%llu) | modes: m4=%llu m53=%llu other=%llu\n",
	            static_cast<unsigned long long>(c.simTicks), static_cast<unsigned long long>(c.cbugTicks),
	            static_cast<unsigned long long>(c.transTicks), static_cast<unsigned long long>(c.lmbTicks),
	            static_cast<unsigned long long>(c.rmbTicks), static_cast<unsigned long long>(c.mode4Ticks),
	            static_cast<unsigned long long>(c.mode53Ticks), static_cast<unsigned long long>(c.modeOtherTicks));
	out += line;
	_snprintf_s(line, sizeof(line), _TRUNCATE,
	            "  SimPacing: dt min=%.2fms avg=%.2fms max=%.2fms | early(<0.8T)=%llu late(>1.2T)=%llu | snaps=%llu [D=%u Y=%u P=%u F=%u JW=%u M=%u T=%u I=%u]\n",
	            minDt, avgDt, c.simDtMax, static_cast<unsigned long long>(c.earlyTicks),
	            static_cast<unsigned long long>(c.lateTicks), static_cast<unsigned long long>(c.snapTotal),
	            c.snapBits[0], c.snapBits[1], c.snapBits[2], c.snapBits[3],
	            c.snapBits[4], c.snapBits[5], c.snapBits[6], c.snapBits[7]);
	out += line;

	const float avgPredY = (c.predSamples > 0) ? static_cast<float>(c.predErrYawSum / static_cast<double>(c.predSamples)) : 0.0f;
	const float avgPredP = (c.predPitSamples > 0) ? static_cast<float>(c.predErrPitSum / static_cast<double>(c.predPitSamples)) : 0.0f;
	const float avgTrErr = (c.trPredSamples > 0) ? static_cast<float>(c.trPredErrSum / static_cast<double>(c.trPredSamples)) : 0.0f;
	const float avgTrG   = (c.trGainRatioCnt > 0) ? static_cast<float>(c.trGainRatioSum / static_cast<double>(c.trGainRatioCnt)) : 0.0f;
	const float avgRatio = (c.rawGtaRatioCnt > 0) ? static_cast<float>(c.rawGtaRatioSum / static_cast<double>(c.rawGtaRatioCnt)) : 0.0f;
	_snprintf_s(line, sizeof(line), _TRUNCATE,
	            "  Calib & Mouse: m4(y=%.6f p=%.6f h=%u) m53(y=%.6f p=%.6f h=%u) m18(y=%.6f p=%.6f h=%u) | predErrYaw=%.3f(max=%.2f)deg predErrPit=%.3f(max=%.2f)deg | transErrYaw=%.3f(max=%.2f)deg transGain=%.3f(n=%llu) | gta/raw=%.3f[%.2f..%.2f]\n",
	            c.cal4Yaw, c.cal4Pit, c.cal4Hits, c.cal53Yaw, c.cal53Pit, c.cal53Hits, c.cal18Yaw, c.cal18Pit, c.cal18Hits,
	            avgPredY, c.predErrYawMax, avgPredP, c.predErrPitMax,
	            avgTrErr, c.trPredErrMax, avgTrG, static_cast<unsigned long long>(c.trGainRatioCnt),
	            avgRatio, (c.rawGtaRatioCnt > 0) ? c.rawGtaRatioMin : 0.0f, c.rawGtaRatioMax);
	out += line;

	_snprintf_s(line, sizeof(line), _TRUNCATE,
	            "  MouseStream: desync=%llu fallback(>8)=%llu gta0RawNZ=%llu raw0GtaNZ=%llu maxDesync=%d maxBaseLag=(%d,%d)\n",
	            static_cast<unsigned long long>(c.desyncTicks), static_cast<unsigned long long>(c.fallbackTicks),
	            static_cast<unsigned long long>(c.gta0RawNZ), static_cast<unsigned long long>(c.raw0GtaNZ),
	            c.maxDesyncCnt, c.maxBaseLagX, c.maxBaseLagY);
	out += line;
	{
		std::string mh = "  ModeHist:";
		for (uint32_t m = 0; m < kModeHistSz; ++m) {
			if (c.modeHist[m] > 0u) {
				_snprintf_s(line, sizeof(line), _TRUNCATE, " m%u=%u", m, c.modeHist[m]);
				mh += line;
			}
		}
		mh += "\n";
		out += mh;
	}

	_snprintf_s(line, sizeof(line), _TRUNCATE,
	            "  RenderCam: frames=%llu handoffs=%llu subFrames=%llu(in=%llu out=%llu) | alphaBackwards=%llu alpha0=%llu alphaExtrap=%llu | rev(pit=%llu yaw=%llu pos=%llu)\n",
	            static_cast<unsigned long long>(c.rndFrames), static_cast<unsigned long long>(c.handoffCnt),
	            static_cast<unsigned long long>(c.subFrames), static_cast<unsigned long long>(c.subEnterCnt),
	            static_cast<unsigned long long>(c.subExitCnt), static_cast<unsigned long long>(c.alphaBackwards),
	            static_cast<unsigned long long>(c.alphaZero), static_cast<unsigned long long>(c.alphaExtrap),
	            static_cast<unsigned long long>(c.pitReversals), static_cast<unsigned long long>(c.yawReversals),
	            static_cast<unsigned long long>(c.posReversals));
	out += line;
	_snprintf_s(line, sizeof(line), _TRUNCATE,
	            "  Continuity: Handoff maxYaw=%.2fdeg maxPit=%.2fdeg maxPos=%.1fcm (>0.1=%llu >0.25=%llu >0.5=%llu >1.0=%llu) | Replay maxYaw=%.2fdeg maxPit=%.2fdeg maxPos=%.1fcm\n",
	            c.hoMaxYawDeg, c.hoMaxPitDeg, c.hoMaxPosCm,
	            static_cast<unsigned long long>(c.hoGt010), static_cast<unsigned long long>(c.hoGt025),
	            static_cast<unsigned long long>(c.hoGt050), static_cast<unsigned long long>(c.hoGt100),
	            c.repMaxYawDeg, c.repMaxPitDeg, c.repMaxPosCm);
	out += line;
	_snprintf_s(line, sizeof(line), _TRUNCATE,
	            "  Orbit/Sub: subMaxPos=%.1fcm subExitMax=(%.2fdeg,%.2fdeg,%.1fcm) | maxTgtStep=%.1fcm maxLocStep=%.1fcm maxOrbP=%.2fdeg maxProjDelta=%.4f\n",
	            c.subMaxPosCm, c.subExitMaxYaw, c.subExitMaxPit, c.subExitMaxPos,
	            c.maxTgtStepCm, c.maxLocStepCm, c.maxOrbitDPDeg, c.maxProjScDelta);
	out += line;

	if (c.liveVsSimCnt > 0) {
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  AimLiveVsSim (while aiming, %llu frames): avgOffset@30m=%.1fcm max=%.1fcm\n",
		            static_cast<unsigned long long>(c.liveVsSimCnt),
		            static_cast<float>(c.liveVsSimSum / static_cast<double>(c.liveVsSimCnt)), c.liveVsSimMax);
		out += line;
	}

	if (c.clickTotal > 0) {
		const double inv = 1.0 / static_cast<double>(c.clickTotal);
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  BULLET DEVIATION (LiveCrosshair@LMB_Click vs RealSimFire, %llu clicks, %llu aim): avgErr=%.2fdeg(max=%.2fdeg) avgMiss@30m=%.1fcm(max=%.1fcm) | postClickDrift=%.2fdeg(max=%.2fdeg) clickToSim=%.2fms(max=%.2fms)\n",
		            static_cast<unsigned long long>(c.clickTotal), static_cast<unsigned long long>(c.clickAim),
		            static_cast<float>(c.shotErrDegSum * inv), c.shotErrDegMax,
		            static_cast<float>(c.shotMissCmSum * inv), c.shotMissCmMax,
		            static_cast<float>(c.shotDriftSum * inv), c.shotDriftMax,
		            static_cast<float>(c.shotLatMsSum * inv), c.shotLatMsMax);
		out += line;
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  Bullet Miss@30m Buckets: <5cm=%u | 5-15cm=%u | 15-30cm=%u | >30cm=%u\n",
		            c.missLt5cm, c.miss5to15cm, c.miss15to30cm, c.missGt30cm);
		out += line;

		std::sort(c.topShots, c.topShots + c.topShotCnt,
		          [](const ShotEvent &a, const ShotEvent &b) { return a.miss30mCm > b.miss30mCm; });
		out += "  Worst Shots (Live@Click vs SimFire):\n";
		for (uint32_t i = 0; i < c.topShotCnt; ++i) {
			const auto &e = c.topShots[i];
			_snprintf_s(line, sizeof(line), _TRUNCATE,
			            "    #%02u f=%llu m=%d cbug=%d lat=%.2fms | err=(%+.2f,%+.2f)deg tot=%.2fdeg -> miss@30m=%.1fcm | postClickDrift=%.2fdeg(dx=%d) predErrY=%+.2fdeg\n",
			            i + 1u, static_cast<unsigned long long>(e.frameId), static_cast<int>(e.mode),
			            e.cbug ? 1 : 0, e.clickToSimMs, e.errYawDeg, e.errPitDeg, e.totErrDeg,
			            e.miss30mCm, e.driftDeg, e.postClickDx, e.predErrYaw);
			out += line;
		}
	}

	if (c.topJumpCnt > 0) {
		std::sort(c.topJumps, c.topJumps + c.topJumpCnt,
		          [](const JumpEvent &a, const JumpEvent &b) { return a.score > b.score; });
		out += "  Worst Camera Jumps:\n";
		for (uint32_t i = 0; i < c.topJumpCnt; ++i) {
			const auto &j = c.topJumps[i];
			_snprintf_s(line, sizeof(line), _TRUNCATE,
			            "    #%02u f=%llu(%s) m=%d a=%.3f->%.3f | dYaw=%+.2fdeg dPit=%+.2fdeg dPos=%.1fcm | live=(%d,%d) prevL=(%d,%d) lAng=(%+.2f,%+.2f) nm=(%+.2f,%+.2f) sub=%d tgt=%d\n",
			            i + 1u, static_cast<unsigned long long>(j.frameId), j.isNewSim ? "NEW_SIM" : "REPLAY",
			            static_cast<int>(j.mode), j.aPrev, j.aCur, j.dYawDeg, j.dPitDeg, j.dPosCm,
			            j.liveDx, j.liveDy, j.prevLiveDx, j.prevLiveDy, j.liveYDeg, j.livePDeg,
			            j.nmYawDeg, j.nmPitDeg, j.useSub ? 1 : 0, j.hasTarget ? 1 : 0);
			out += line;
		}
	}
	if (c.worstSimCnt > 0u || c.worstRndCnt > 0u) {
		_snprintf_s(line, sizeof(line), _TRUNCATE, "  [7c-TRACE] Around Worst Jump f=%llu (score=%.2f):\n",
		            static_cast<unsigned long long>(c.bestTraceFId), c.bestTraceScore);
		out += line;
		out += "    SIM_RING (f | m dt uP | raw gta cons lag fb | actY/P predY/P nmY/P | simY/P loc dC/dS/dT):\n";
		for (uint32_t i = 0; i < c.worstSimCnt; ++i) {
			const auto &s = c.worstSim[i];
			_snprintf_s(line, sizeof(line), _TRUNCATE,
			            "      f=%llu m=%d dt=%.1f uP=%.2f sub=%d fov=%.1f | raw=(%d,%d) gta=(%.0f,%.0f) cons=(%d,%d) lag=(%d,%d) fb=%d | act=(%+.2f,%+.2f) pred=(%+.2f,%+.2f) nm=(%+.2f,%+.2f) | y=%.1f p=%.1f loc=(%.2f,%.2f,%.2f) lp=(%.2f,%.2f,%.2f) d=(%.2f,%.2f,%.2f) sm=0x%02X\n",
			            static_cast<unsigned long long>(s.fId), static_cast<int>(s.mode), s.dtMs, s.uPrev, s.subUsed ? 1 : 0, s.fov,
			            s.rawDx, s.rawDy, s.gtaDx, s.gtaDy, s.consDx, s.consDy, s.lagX, s.lagY, s.fb ? 1 : 0,
			            s.actY, s.actP, s.predY, s.predP, s.nmY, s.nmP, s.simY, s.simP, s.loc[0], s.loc[1], s.loc[2],
			            s.locPrev[0], s.locPrev[1], s.locPrev[2], s.dCcam, s.dSrc, s.dTgt, static_cast<unsigned>(s.snapMask));
			out += line;
		}
		out += "    RND_RING (f new a uC | outY/P simY/P | l lA orbP | dY dP dPos dTgt dLoc | loc nm sub pSc):\n";
		for (uint32_t i = 0; i < c.worstRndCnt; ++i) {
			const auto &r = c.worstRnd[i];
			_snprintf_s(line, sizeof(line), _TRUNCATE,
			            "      f=%llu %s a=%.3f uC=%.2f | out=(%.2f,%.2f) sim=(%.2f,%.2f) | l=(%d,%d) lA=(%+.2f,%+.2f) orb=%+.2f | d=(%+.2f,%+.2f,%.1fcm T=%.1f L=%.1f) loc=(%.2f,%.2f,%.2f) nm=(%+.2f,%+.2f) sub=%d pS=%.3f\n",
			            static_cast<unsigned long long>(r.fId), r.isNew ? "NEW" : "REP", r.alpha, r.uCam,
			            r.outY, r.outP, r.simY, r.simP, r.liveDx, r.liveDy, r.liveY, r.liveP, r.orbP,
			            r.dYaw, r.dPit, r.dPosCm, r.dTgtCm, r.dLocCm, r.locOut[0], r.locOut[1], r.locOut[2],
			            r.nmY, r.nmP, r.useSub ? 1 : 0, r.projSc);
			out += line;
		}
	}
	if ((c.worstPosSimCnt > 0u || c.worstPosRndCnt > 0u) && c.bestPosFId != c.bestTraceFId) {
		_snprintf_s(line, sizeof(line), _TRUNCATE, "  [7c-POS-TRACE] Around Worst Pos Jump f=%llu (dPos=%.1fcm):\n",
		            static_cast<unsigned long long>(c.bestPosFId), c.bestPosScore);
		out += line;
		for (uint32_t i = 0; i < c.worstPosSimCnt; ++i) {
			const auto &s = c.worstPosSim[i];
			_snprintf_s(line, sizeof(line), _TRUNCATE,
			            "      SIM f=%llu m=%d dt=%.1f uP=%.2f sub=%d | raw=(%d,%d) act=(%+.2f,%+.2f) pred=(%+.2f,%+.2f) nm=(%+.2f,%+.2f) | loc=(%.2f,%.2f,%.2f) lp=(%.2f,%.2f,%.2f) dT=%.2f sm=0x%02X\n",
			            static_cast<unsigned long long>(s.fId), static_cast<int>(s.mode), s.dtMs, s.uPrev, s.subUsed ? 1 : 0,
			            s.rawDx, s.rawDy, s.actY, s.actP, s.predY, s.predP, s.nmY, s.nmP,
			            s.loc[0], s.loc[1], s.loc[2], s.locPrev[0], s.locPrev[1], s.locPrev[2], s.dTgt, static_cast<unsigned>(s.snapMask));
			out += line;
		}
		for (uint32_t i = 0; i < c.worstPosRndCnt; ++i) {
			const auto &r = c.worstPosRnd[i];
			_snprintf_s(line, sizeof(line), _TRUNCATE,
			            "      RND f=%llu %s a=%.3f uC=%.2f | out=(%.2f,%.2f) orb=%+.2f | d=(%+.2f,%+.2f,%.1fcm T=%.1f L=%.1f) loc=(%.2f,%.2f,%.2f) l=(%d,%d) sub=%d pS=%.3f\n",
			            static_cast<unsigned long long>(r.fId), r.isNew ? "NEW" : "REP", r.alpha, r.uCam,
			            r.outY, r.outP, r.orbP, r.dYaw, r.dPit, r.dPosCm, r.dTgtCm, r.dLocCm,
			            r.locOut[0], r.locOut[1], r.locOut[2], r.liveDx, r.liveDy, r.useSub ? 1 : 0, r.projSc);
			out += line;
		}
	}
	out += "\n";
}

} // namespace mc
