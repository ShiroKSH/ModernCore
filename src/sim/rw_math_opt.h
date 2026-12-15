// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

namespace mc::sim {

// Installs SSE2 RenderWare math (RwV3dTransformPoint/Points/Vector/Vectors, RwV3dLength, RwV2dLength,
// _rwSqrt, _rwInvSqrt, RwMatrixMultiply, iterative _rwFrameSyncHierarchyLTM) and CCollision::TestLineSphere.
void InstallRwMathOpt();

} // namespace mc::sim
