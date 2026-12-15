// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

namespace mc::gfx { class ProxyD3D11Device9; }

namespace mc::retained {

// Captures RenderWare World-Space RwIm3D (Water, Shadows, Coronas, Sky, Grass, FX Particles)
// and submits batched GPU-reprojected world-space vertices on the Render Thread.
bool InstallIm3DCapture(mc::gfx::ProxyD3D11Device9 *dev);
void ShutdownIm3DCapture();
void FlushIm3DBatch();
void ResetIm3DCapture();

} // namespace mc::retained
