// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

namespace mc::gfx { class ProxyD3D11Device9; }

namespace mc::retained {

// Installs RenderWare leaf hooks (0x5D6480, 0x5D77D0, 0x74CCC0) for Retained Static World capture.
bool InstallLeafCapture(mc::gfx::ProxyD3D11Device9 *dev);
void ShutdownLeafCapture();
void FlushLeafCaptureBatch();
void FlushLeafCaptureRigidAndSkinned();
void OnRetainedDeviceReset();
// True when LeafCapture actively owns vanilla CCustomBuildingDNPipeline::CustomPipeRenderCB (0x5D6480).
bool IsBuildingDnRetainedActive();

} // namespace mc::retained
