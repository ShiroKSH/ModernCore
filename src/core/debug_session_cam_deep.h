// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <stdint.h>
#include <string>

namespace mc {

struct DebugDeepSubtickSample {
	uint64_t frameId      = 0;
	uint8_t  rejectReason = 0; // 0=ok, 1=probeInvalid, 2=posJump, 3=armJump, 4=angleCut
	bool     preRender    = false;
	bool     inTrans      = false;
	bool     trAnalytic   = false;
	bool     mouseIgn     = false;
	int16_t  mode         = 0;
	float    trFrac       = 0.0f;
	float    dtMs         = 0.0f;
	float    dtGameMs     = 0.0f;
	float    perMs        = 0.0f;
	float    uPrev        = 0.0f;
	int32_t  subDx        = 0;
	int32_t  subDy        = 0;
	float    actYDeg      = 0.0f;
	float    predYDeg     = 0.0f;
	float    nmYDeg       = 0.0f;
	float    entOffYDeg   = 0.0f;
	float    w            = 1.0f;
	float    liveG        = 1.0f;
};

struct DebugDeepRenderCamSample {
	uint64_t frameId      = 0;
	int64_t  evalQpc      = 0;
	int64_t  subPubQpc    = 0;
	int16_t  mode         = 0;
	bool     snapped      = false;
	bool     useSub       = false;
	bool     inTrans      = false;
	bool     trAnalytic   = false;
	bool     mouseIgn     = false;
	float    alpha        = 0.0f;
	float    uCam         = 0.0f;
	float    outYaw       = 0.0f;
	float    outPitch     = 0.0f;
	int32_t  liveDx       = 0;
	int32_t  liveDy       = 0;
	float    scYawSign    = -1.0f;
	float    liveYDeg     = 0.0f;
	float    nmYDeg       = 0.0f;
	float    entOffYDeg   = 0.0f;
	float    outPos[3]{};
	float    pedDriftCm   = -1.0f;
};

struct DebugDeepPresentSample {
	bool    isSim      = false;
	int64_t evalQpc    = 0;
	int64_t presEndQpc = 0;
	float   execMs     = 0.0f;
	float   presMs     = 0.0f;
	float   gpuMs      = 0.0f;
};

void DebugDeepReset();
void DebugDeepRecordSubtick(const DebugDeepSubtickSample &s);
void DebugDeepRecordRenderCam(const DebugDeepRenderCamSample &r);
void DebugDeepRecordPresent(const DebugDeepPresentSample &p);
void DebugDeepRecordRawPacket(int64_t qpcNow, int32_t dx, int32_t dy);
void DebugDeepRecordClSkip(uint8_t reason);   // 0=noDef,1=seq0,2=failed,3=noRtv,4=dump/rdbg,5=hudCap,6=wideGuard
void DebugDeepRecordLeafReject(uint8_t reason); // 0=noPrelit,1=geomCache,2=rsGate,3=unmatchedPipe,4=geomFlags
void DebugDeepAppendReport(std::string &out);

} // namespace mc
