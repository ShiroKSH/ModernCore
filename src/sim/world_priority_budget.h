// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <stdint.h>

namespace mc::sim {

// Priority-budgeted CWorld::Process + hardened settled-vehicle sleep:
// - Priority 0 (local ped, local vehicle, nearby entities < 24m, active drivers/burning cars): ALWAYS 100% every tick.
// - Priority 1 (settled STATUS_ABANDONED/STATUS_WRECKED cars): sets bIsInSafePosition=true after SkipPhysics to skip
//   7x O(N^2) collision/shift passes while remaining in ms_listMovingEntityPtrs (preserves damage/explosions/SA-MP sync).
// - Priority 2 (world overload > 3.5 ms, e.g. 2,000 falling /zveh cars): round-robin time-slices non-local distant
//   entities so CWorld::Process always finishes in <= 4-5 ms and SimHz stays locked at >= 100 Hz.
void InstallWorldPriorityBudget();
void ShutdownWorldPriorityBudget();

// Returns true if the last CWorld::Process hit the overload budget (signals SubtickEngine to hold 100 Hz floor).
bool WasWorldBudgetClampedRecently();

} // namespace mc::sim
