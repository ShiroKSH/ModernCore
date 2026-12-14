// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

namespace mc::sim {

// Arizona RP ONLY: atomic main-thread caches for GetModuleHandleA/W, GetFileAttributesA/W,
// GetKeyboardLayout (50 ms TTL), and same-SimFrame-only GetAsyncKeyState (exact bit-0 parity).
void InstallArizonaApiCaches();
void NotifyArizonaApiNewFrame();
void NotifyArizonaApiKeyEvent();

} // namespace mc::sim
