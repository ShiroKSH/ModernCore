// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <stdint.h>

namespace mc::sim {

struct LosRayInput {
	float target[3];
	bool  testLos;
};

// Pure read-only parallel Line-of-Sight raycaster against GTA:SA's static world sectors
// (CWorld::ms_aSectors buildings + dummies, and CWorld::ms_aRepeatSectors objects).
// NEVER mutates 0x9659B0 (ms_nCurrentScanCode) or entity scan codes, NEVER calls CEntity::GetMatrix().
// FLA-safe (uses ProbeModelInfoTable()) and SEH-guarded per worker job.
void PureStaticLosQueryBatch(const float eyePos[3], const LosRayInput *rays, uint32_t count,
                             uint8_t *outVisible);

} // namespace mc::sim
