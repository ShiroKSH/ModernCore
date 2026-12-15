// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <stdint.h>

namespace mc::sim {

// Replaces GTA:SA 1.0 US hottest x87 collision & matrix/anim math with exact SSE2:
// - ColTriSSE  (ProcessLineTriangle, TestSphereTriangle, ProcessSphereTriangle)
// - ColBoxSSE  (TestSphereBox, CEntity::GetIsTouching, vehicle sphere pair filter)
// - CMatrixSSE (SetRotateX/Y/Z[Only], operator*, MulMatVec, Invert, CrossProduct)
// - AnimMathSSE (CQuaternion::Slerp polynomial sin, RpHAnimIDGetIndex O(1) cache)
void InstallMathSse2();

// Internal split installers called by InstallMathSse2().
void InstallColSse2();
void InstallMatAnimSse2();
void __cdecl ProcessLineOfSightTriLoop(const uint8_t *colData, const void *linePtr,
                                       float *maxTouchDist, void *colPointPtr, uint32_t bCheckSeeThrough);
void __cdecl ProcessLineOfSightFullTriLoop(const uint8_t *colData, const void *linePtr,
                                           float *maxTouchDist, void *colPointPtr,
                                           uint32_t bCheckSeeThrough, uint32_t bCheckShootThrough);
int32_t __cdecl ProcessColModelsSphereTriLoop(const uint8_t *colData, const void *sphPtr, int32_t curCnt);

} // namespace mc::sim
