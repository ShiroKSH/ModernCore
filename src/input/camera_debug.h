// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <stdint.h>

namespace mc::input {

struct CamDbgSimSample {
	int64_t  qpc            = 0;
	int64_t  publishQpc     = 0;
	int64_t  simPeriodQpc   = 1;
	float    simDtMs        = 0.0f;
	uint64_t frameId        = 0;
	uint8_t  activeCam      = 0;
	int16_t  mode           = 0;
	int16_t  prevMode       = 0;
	int16_t  cam0Mode       = 0;
	int16_t  cam1Mode       = 0;
	uint8_t  justSwitched   = 0;
	uint8_t  smoothAim      = 0;
	uint8_t  snapped        = 0;
	uint8_t  snapMask       = 0;
	uint8_t  allow          = 0;
	uint8_t  hasTarget      = 0;
	uint8_t  flipRight      = 0;
	uint8_t  lmbHeld        = 0;
	uint8_t  rmbHeld        = 0;
	uint32_t targetEntLow   = 0;
	int32_t  consDx         = 0;
	int32_t  consDy         = 0;
	float    gtaDx          = 0.0f;
	float    gtaDy          = 0.0f;
	int32_t  baseRawX       = 0;
	int32_t  baseRawY       = 0;
	float    scaleYaw       = 0.0f;
	float    scalePitch     = 0.0f;
	uint32_t yawHits        = 0;
	uint32_t pitchHits      = 0;
	float    fov            = 70.0f;
	float    fovScale       = 1.0f;
	float    currProjY      = 0.0f;
	float    prevProjY      = 0.0f;
	float    currYaw        = 0.0f;
	float    currPitch      = 0.0f;
	float    currRoll       = 0.0f;
	float    actDYaw        = 0.0f;
	float    actDPitch      = 0.0f;
	float    predDYaw       = 0.0f;
	float    predDPitch     = 0.0f;
	float    nonMouseDYaw   = 0.0f;
	float    nonMouseDPitch = 0.0f;
	float    camPos[3]      = {};
	float    tgtPos[3]      = {};
	float    locCurr[3]     = {};
	float    locPrev[3]     = {};
};

struct CamDbgRndSample {
	int64_t  nowQpc        = 0;
	int64_t  publishQpc    = 0;
	int64_t  simPeriodQpc  = 1;
	uint64_t frameId       = 0;
	int16_t  mode          = 0;
	uint8_t  snapped       = 0;
	uint8_t  hasTarget     = 0;
	float    alpha         = 0.0f;
	float    u             = 0.0f;
	int32_t  liveDx        = 0;
	int32_t  liveDy        = 0;
	float    liveDYaw      = 0.0f;
	float    liveDPitch    = 0.0f;
	float    effLiveDPitch = 0.0f;
	float    nonMouseDPit  = 0.0f;
	float    outYaw        = 0.0f;
	float    outPitch      = 0.0f;
	float    outRoll       = 0.0f;
	float    outPos[3]     = {};
	float    projScale     = 1.0f;
	float    radarDYaw     = 0.0f;
};

struct CamDbgHeaderInfo {
	bool    yPatchedToX = false;
	float   accelH      = 0.0f;
	float   accelV      = 0.0f;
	uint8_t xInv        = 0;
	uint8_t yInv        = 1;
	float   cal4Yaw     = 0.0f;
	float   cal4Pitch   = 0.0f;
	uint32_t cal4YH     = 0;
	uint32_t cal4PH     = 0;
	float   cal53Yaw    = 0.0f;
	float   cal53Pitch  = 0.0f;
	uint32_t cal53YH    = 0;
	uint32_t cal53PH    = 0;
};

// Fast single-atomic check for hot paths (zero cost when idle).
bool IsCameraDebugRecording();

// [SimThread] Start or stop capture (/mc debug [sec]). Returns true if capture is now active, false if stopped & flushed.
bool CameraDebugToggle(uint32_t durationSec, const CamDbgHeaderInfo &hdr);

// [SimThread] Record one PublishSimView tick when recording is active.
void CameraDebugRecordSim(const CamDbgSimSample &sample);

// [RenderThread] Record one BuildLiveView evaluation when recording is active (lock-free, zero alloc).
void CameraDebugRecordRender(const CamDbgRndSample &sample);

// [SimThread] Called from TickOverlayController: auto-flushes when duration expires or ring fills and posts chat status.
void CameraDebugPoll(const CamDbgHeaderInfo &hdr);

} // namespace mc::input
