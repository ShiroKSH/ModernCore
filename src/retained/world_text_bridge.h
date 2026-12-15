// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

namespace mc::gfx {
class ProxyD3D11Device9;
}

namespace mc::retained {

// Activates Tier-2 SA-MP 3D Text & Nametag GPU-reprojection + parallel PureStaticLosQuery (L5).
// Safe to call repeatedly (idempotent; defers cleanly until samp.dll is loaded).
bool TryActivateWorldTextL5(gfx::ProxyD3D11Device9 *dev);
void PatchWorldTextHandoffUPrev(gfx::ProxyD3D11Device9 *dev, float uPrev);
void ShutdownWorldTextL5();

} // namespace mc::retained
