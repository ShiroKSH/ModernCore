// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <atomic>
#include <stdint.h>
#include <string>

namespace mc {

extern std::atomic<bool> g_debugSessionActive;

inline bool IsDebugSessionActive() noexcept
{
	return g_debugSessionActive.load(std::memory_order_relaxed);
}

// Starts a timed comprehensive forensic debug session (3..120 seconds, default 15s).
// Collects per-second telemetry, latency histograms, spikes, ColourFilter/flicker transitions,
// ReplayCL invalidations, 1-frame dump, and auto-uploads the full report + screenshot to the server.
void DebugSessionStart(uint32_t seconds, const char *noteAnsi, bool silent = false);

// Stops an active debug session early and immediately saves + uploads the report.
void DebugSessionStopNow();

// Polled on SimThread (TickOverlayController): records 1-second snapshots & finalizes when timer expires.
void DebugSessionPollTick();

// Called once at D3D11Presenter::Init / Reset to store swapchain configuration.
void DebugSessionRecordSwapMeta(uint32_t w, uint32_t h, uint32_t bufCnt, uint32_t maxLat,
                                bool tearing, bool fse, bool waitable, bool virtGpu, bool gpuPace);

// Hot-path hooks (call only when IsDebugSessionActive() is true; < 1 us overhead).
void DebugSessionRecordSimTick(float simDtMs, float texCrMs, float texUpMs, float presMs,
                               uint32_t texCrCnt, uint32_t dRb, uint32_t dFnt);

void DebugSessionRecordRenderFrame(bool isReplay, float frameDtMs, float execMs, float presMs,
                                   float gpuMs, bool wsd, uint32_t cmdBytes);

struct DebugExecSnapshot {
	uint32_t frameSeq            = 0;
	uint32_t hudSpans            = 0;
	uint32_t passDraws           = 0;
	uint32_t rtW                 = 0;
	uint32_t rtH                 = 0;
	float    cfKRgb[3]           = {};
	uint8_t  cfMode              = 0; // 0=none, 1=folded-pass, 2=in-shader
	bool     isReplay            = false;
	bool     cfValid             = false;
	bool     cfInShaderOk        = false;
	bool     useInShaderCf       = false;
	bool     directToBb          = false;
	bool     reusesOffscreenRt   = false;
	bool     bindsMainAsSrv      = false;
	bool     overwritesMainFirst = false;
	bool     clRecord            = false;
	bool     clExec              = false;
	bool     clAbort             = false;
	const char *clAbortReason    = nullptr;
};

void DebugSessionRecordExecInfo(const DebugExecSnapshot &snap);
void DebugSessionRecordClInvalidation(uint32_t frameSeq, const char *reason);
void DebugSessionRecordCfReject(uint32_t frameSeq, const char *reason);
void DebugSessionRecordReadback(const char *reason, uint32_t w, uint32_t h, uint32_t fmt, uint32_t pool);
void DebugSessionRecordFontFallback(const char *reason, uint32_t fmtFlags);
void DebugSessionRecordTexCreate(uint32_t w, uint32_t h, uint32_t fmt, uint32_t mips, float ms);
void DebugSessionRecordPassthrough(bool isRhw, bool hasCustShader, bool hasTex1, bool isStrip, bool isOffRt);
void DebugSessionRecordExecSlow(uint32_t frameSeq, bool isReplay, float totMs, float upBufMs, uint32_t cUpBuf,
                                float upTexMs, uint32_t cUpTex, float retUpMs, uint32_t cRetUp,
                                float retRMs, float retSMs, float retIMs, float retWMs,
                                uint32_t passDraws, uint32_t arenaKB);
void DebugSessionExtraReset(bool enableSampler = true);
void DebugSessionExtraAppendFlags(std::string &out, int &flags);
void DebugSessionExtraAppendReport(std::string &out);
// Pose/skin/weapon/vehicle glitch forensics (kind: 0=PED, 1=SKIN, 2=WEAP, 3=VEH) & World2D/HUD reproj forensics (evKind: 0=supHud, 1=xhairGuard, 2=clOverflow, 3=tagged).
void DebugSessionRecordPoseGlitch(uint8_t kind, float dtMs, float alpha, float ageMs, float dPosCm, float dDeg,
                                  uint8_t boneIdx, bool isRev, bool isFlip, float extraCm);
void DebugSessionRecordW2dEvent(uint8_t evKind, bool isRhw, bool isVertsOnly, float minX, float minY,
                                float maxX, float maxY, uint32_t prims, uint32_t ancKind, uint32_t ancId);
void DebugSessionRecordWeaponScroll(uint8_t evKind, int8_t prevSlot, int8_t newSlot, bool inSubtick,
                                    bool padDisabled, bool wheelUp, bool wheelDn, bool cycL, bool cycR);

struct DebugSimCpuSample {
	uint64_t frameId    = 0;
	float    workMs     = 0.0f;
	float    paceMs     = 0.0f;
	float    gameMs     = 0.0f;
	float    scanSecMs  = 0.0f;
	float    sceneMs    = 0.0f;
	float    endToPreMs = 0.0f;
	float    presentMs  = 0.0f;
	float    waitSlotMs = 0.0f;
	float    texCrMs    = 0.0f;
	float    texUpMs    = 0.0f;
	uint32_t rigid      = 0;
	uint32_t pass       = 0;
};
void DebugSessionRecordSimCpu(const DebugSimCpuSample &s);
void DebugSessionRecordMotionFrame(uint32_t movingCnt, uint32_t wheelFb, uint32_t snaps,
                                   float uPrev, float maxCarryCm, float maxCarryDeg);
// World / Texture / Hi-Z integrity forensics (zero overhead when debug session is inactive).
void DebugSessionRecordHiZCullSample(uint32_t submitted, uint32_t drawn, float cullPct, bool twoPhase);
void DebugSessionRecordCpuHiZDepth(float minZ, float avgZ, float maxZ, float nonZeroPct, float ge099Pct, uint32_t nanCnt);
void DebugSessionRecordSbExec(uint8_t hiZPath, bool isReplay, bool fastCam, bool visPrevCleared, uint32_t cpuHiZCutCulled);
void DebugSessionRecordTexPoolEvent(uint8_t kind); // 0=hit,1=promote,2=revUpd,3=mipMig,4=evict,5=budgetSkip,6=unbucket,7=allocFail
void DebugSessionRecordTexUploadPath(uint8_t kind); // 0=staticZC,1=detachZC,2=arena
extern std::atomic<bool> g_simInPaceSleep;

struct DebugCamSimSample {
	uint64_t frameId        = 0;
	int16_t  mode           = 0;
	uint8_t  snapMask       = 0;
	bool     snapped        = false;
	bool     inTransition   = false;
	bool     cbugActive     = false;
	bool     lmbHeld        = false;
	bool     rmbHeld        = false;
	float    simDtMs        = 0.0f;
	float    periodMs       = 0.0f;
	int32_t  consumedDx     = 0;
	int32_t  consumedDy     = 0;
	int32_t  rawDx          = 0;
	int32_t  rawDy          = 0;
	int32_t  baseLagX       = 0;
	int32_t  baseLagY       = 0;
	bool     baseFallback   = false;
	bool     allow          = false;
	bool     hasTarget      = false;
	float    gtaDx          = 0.0f;
	float    gtaDy          = 0.0f;
	float    simYaw         = 0.0f;
	float    simPitch       = 0.0f;
	float    uPrev          = 0.0f;
	float    camPos[3]      = {};
	float    tgtPos[3]      = {};
	float    locCurr[3]     = {};
	float    locPrev[3]     = {};
	float    fov            = 0.0f;
	bool     subUsed        = false;
	float    dCcam          = 0.0f;
	float    dSrc           = 0.0f;
	float    dTgtMat        = 0.0f;
	float    actualDYaw     = 0.0f;
	float    actualDPitch   = 0.0f;
	float    predDYaw       = 0.0f;
	float    predDPitch     = 0.0f;
	float    nonMouseDYaw   = 0.0f;
	float    nonMouseDPitch = 0.0f;
	float    cal4Yaw        = 0.0f;
	float    cal4Pit        = 0.0f;
	uint32_t cal4Hits       = 0;
	float    cal53Yaw       = 0.0f;
	float    cal53Pit       = 0.0f;
	uint32_t cal53Hits      = 0;
	float    cal18Yaw       = 0.0f;
	float    cal18Pit       = 0.0f;
	uint32_t cal18Hits      = 0;
	bool     hasClick       = false;
	float    clickToSimMs   = 0.0f;
	float    bulletErrYaw   = 0.0f;
	float    bulletErrPitch = 0.0f;
	float    postClickDrift = 0.0f;
	int32_t  postClickDx    = 0;
};

struct DebugCamRenderSample {
	uint64_t frameId        = 0;
	int16_t  mode           = 0;
	bool     snapped        = false;
	float    alpha          = 0.0f;
	float    outYaw         = 0.0f;
	float    outPitch       = 0.0f;
	float    simYaw         = 0.0f;
	float    simPitch       = 0.0f;
	float    outPos[3]      = {};
	int32_t  liveDx         = 0;
	int32_t  liveDy         = 0;
	float    liveDYaw       = 0.0f;
	float    liveDPitch     = 0.0f;
	float    nonMouseDYaw   = 0.0f;
	float    nonMouseDPitch = 0.0f;
	bool     useSub         = false;
	bool     hasTarget      = false;
	float    uCam           = 0.0f;
	float    outRoll        = 0.0f;
	float    orbitDPitch    = 0.0f;
	float    projScale      = 1.0f;
	float    baseSimPitch   = 0.0f;
	float    tgtPos[3]      = {};
	float    locOut[3]      = {};
};

void DebugSessionCamReset();
void DebugSessionSetCamRenderDiagEnabled(bool en);
void DebugSessionRecordCamSim(const DebugCamSimSample &s);
void DebugSessionRecordCamRender(const DebugCamRenderSample &r);
void DebugSessionCamAppendFlags(std::string &out, int &flags);
void DebugSessionCamAppendReport(std::string &out);

} // namespace mc
