// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <windows.h>

namespace mc::gfx {

class ProxyD3D11Device9;
using DeviceReadyFn   = void (*)(ProxyD3D11Device9 *dev);
using WndProcFilterFn = bool (*)(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);

void SetDeviceReadyCallback(DeviceReadyFn fn);
void SetWndProcFilter(WndProcFilterFn fn);
bool InstallD3D9Bridge();
void ShutdownD3D9Bridge();

// Called when a d3dx9_*.dll module is loaded (by bridge watcher or at startup).
void OnD3DX9ModuleLoaded(HMODULE hD3DX);

// True if OBS graphics-hook32.dll has detoured `fn` (e.g. d3d9!Present); skipping it lets OBS
// capture ModernCore cleanly via our native D3D11/DXGI swapchain instead of crashing on D3D9 internals.
bool IsObsD3D9Detour(void *fn);
bool InvokeD3D9ResetDetourSafe(void *detourFn, void *dev, void *pPP, HRESULT &outHr);

} // namespace mc::gfx
