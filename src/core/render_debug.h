// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <stdint.h>

namespace mc {

struct RndDbgCapturedItem {
	uint64_t simFrameId  = 0;
	uint32_t batchIdx    = 0;
	uint32_t sortOrder   = 0;
	uint32_t flags       = 0;
	uint32_t matColor    = 0;
	uint32_t baseVertex  = 0;
	uint32_t indexStart  = 0;
	uint32_t indexCount  = 0;
	uint32_t motionId    = 0;
	uint32_t persistSlot = 0;
	uint32_t atomicLow   = 0;
	uint64_t texKey      = 0;
	uint32_t texRev      = 0;
	float    alphaRef    = 0.0f;
	float    sphere[4]   = {};
	float    worldPos[3] = {};
	uint8_t  pass        = 0; // 0=Opaque, 1=Cutout, 2=Trans
	uint8_t  pipe        = 0; // 0=Def, 1=Bld, 2=DN, 3=Car
	uint8_t  cullMode    = 0;
	uint8_t  texMips     = 0;
	uint8_t  rsBits      = 0; // bit0=zWrite, bit1=alphaBlend, bit2=texAlpha, bit3=vertAlpha, bit4=hasDN, bit5=hasNorm
	uint8_t  pad[3]      = {};
	char     texName[24] = {};
};

struct RndDbgRejectedItem {
	uint64_t simFrameId  = 0;
	uint32_t atomicLow   = 0;
	uint32_t numMeshes   = 0;
	uint32_t extraCode   = 0; // specMask / alphaFunc / stage1Op / flags
	float    worldPos[3] = {};
	uint8_t  reason      = 0; // 1=matfx, 2=noPrelitNorm, 3=geomCache, 4=rsState, 5=texSwap, 6=notMain/ps
	uint8_t  pipe        = 0; // 0=Def, 1=Bld, 2=DN, 3=Car
	uint8_t  zWrite      = 0;
	uint8_t  alphaBlend  = 0;
	uint8_t  cullMode    = 0;
	uint8_t  alphaRef    = 0;
	uint8_t  pad[2]      = {};
	char     texName[24] = {};
};

struct RndDbgBatchExec {
	int64_t  qpc            = 0;
	uint32_t frameSeq       = 0;
	uint32_t cmdOff         = 0;
	uint32_t drawCount[3]   = {};
	uint32_t sbCount[2]     = {};
	uint32_t sbTotalIdx[2]  = {};
	uint32_t lastDrawCalls  = 0;
	uint32_t texPoolEpoch   = 0;
	uint8_t  isReplay       = 0;
	uint8_t  hiZPath        = 0; // 0=Direct, 1=SameViewSB, 2=ReuseHiZ, 3=TwoPhaseHiZ, 4=SinglePhaseHiZ, 5=Fallback
	uint8_t  directP0       = 0;
	uint8_t  directP1       = 0;
	uint8_t  sameView       = 0;
	uint8_t  hiZValid       = 0;
	uint8_t  hiZBuiltBefore = 0;
	uint8_t  ringIdx        = 0;
	float    dnBalance      = 0.0f;
	float    subTickBack    = 0.0f;
	float    fogStart       = 0.0f;
	float    fogEnd         = 0.0f;
	float    proj11         = 0.0f;
	float    proj33         = 0.0f;
	float    proj43         = 0.0f;
	float    camPos[3]      = {};
	float    camFwd[3]      = {};
};

struct RndDbgPoolEvent {
	int64_t  qpc    = 0;
	uint64_t key    = 0;
	uint32_t a      = 0;
	uint32_t b      = 0;
	uint32_t c      = 0;
	uint8_t  kind   = 0; // 1=TexGrow, 2=TexMigrateMip, 3=TexRevUp, 4=TexEvict, 5=TexTrim, 6=GeomEvict, 7=HiZClear
	uint8_t  pad[3] = {};
};

// Single relaxed-atomic fast check (zero overhead when idle).
bool IsRenderDebugRecording();

// Start / stop detailed render+scene capture (synchronized with /mc debug).
void RenderDebugStart(int64_t startQpc, int64_t qpcFreq);
void RenderDebugStopAndFlush();

// [SimThread] Record current Sim camera position for distance filtering & overlap analysis.
void RenderDebugRecordSimCam(uint64_t simFrameId, const float camPos[3], const float camFwd[3]);

// [SimThread] Record captured retained submesh / rejected atomic / batch boundary.
void RenderDebugRecordCaptured(const RndDbgCapturedItem &item);
void RenderDebugRecordRejected(const RndDbgRejectedItem &item);
void RenderDebugNotifyBatchFlush(uint64_t simFrameId, uint32_t batchIdx, uint32_t itemCount, float dnBalance, float fogStart, float fogEnd);

// [RenderThread] Lock-free recording of every Executed RetainedBatch & pool/HiZ events.
void RenderDebugRecordBatchExec(const RndDbgBatchExec &ev);
void RenderDebugRecordPoolEvent(const RndDbgPoolEvent &ev);

} // namespace mc
