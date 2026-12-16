// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <stdint.h>

namespace mc::sim {

// Installs SSE2 CCamera::IsSphereVisible, FLA-safe fused CEntity::GetIsOnScreen,
// prefetched trig-free CRenderer::ScanSectorList / ScanBigBuildingList / SetupBigBuildingVisibility,
// and finger-indexed CLinkList<AlphaObjectInfo>::InsertSorted (0x733910).
void  InstallRendererOpt(bool retainedReady = true);
void  SetRendererOptWidePhase(bool active);
int   InstallRendererPreAndInsertOpt(uintptr_t modelInfoPtrs, bool unsignedId, void *insertSortedFn);
void *GrowAlphaLinkFreeList(void *listVoid);

} // namespace mc::sim
