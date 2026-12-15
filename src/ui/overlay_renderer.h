// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <d3d11.h>
#include <windows.h>

namespace mc::ui {

// Native D3D11 single-draw-call Telemetry HUD & Settings Overlay.
// Invoked strictly on [RenderThread] via D3D11Presenter overlay callback.
void RenderOverlayOnRenderThread(ID3D11Device *dev, ID3D11DeviceContext *ctx,
                                 ID3D11RenderTargetView *bbRtv, UINT w, UINT h);
void ShutdownOverlayOnRenderThread();

} // namespace mc::ui
