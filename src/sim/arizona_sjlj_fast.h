// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

namespace mc::sim {

// Arizona RP ONLY: routes MinGW SJLJ winpthreads fc_key through a lock-free native Windows TEB TLS slot
// in vorbisFile.dll, crashlog.dll, and AZVoice.asi (-25-32% frame time on Arizona).
void InstallArizonaSjljFast();

// Retries late-loaded AZVoice.asi for the first 20 frames on Arizona RP.
void TickArizonaSjljFast();

} // namespace mc::sim
