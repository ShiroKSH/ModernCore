// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

namespace mc::sim {

// Caches empty CShadows::StoreStaticShadow (0x70BA00) results (up to -60% CPU in heavy mapping).
bool InstallStaticShadowCache();

// Disables GTA:SA 2004 PS2 CPU software occlusion (0x7201C0) + early-outs CEntity::IsEntityOccluded (0x71FAE0).
bool InstallOcclusionOff();

// Skips redundant CPU day/night vertex color blending (0x5D6850) for Retained GPU buildings & SSE2-accelerates MatFX fallback.
bool InstallBuildingDnVertColOpt(bool retainedGpuActive = true);
// True when an external lighting/color mod patched 0x5D6850 (UpdateAtomicVertCols).
bool IsBuildingDnExternalMod();
void RefreshBuildingDnExternalMod();

// Replaces GTA:SA's O(N) CModelInfo::GetModelInfo linear scans (0x4C5A20, 0x4C59B0) with an O(1) FLA-safe hash index.
bool InstallModelInfoHashOpt();

// Caches Windows DSOUND.dll's uncached HKLM\SOFTWARE\Microsoft\APL RegOpenKeyExA check (~0.70ms/tick saved in crowds).
bool InstallDsoundAplCache();

// Caches unchanged CVehicleModelInfo::SetEnvMapCoeff (0x4C9800) calls to skip per-frame clump/material callback walks.
bool InstallVehEnvMapCoeffCache();

// Caches CAETrackLoader::GetBeatInfo (0x4E0A70) to eliminate Rockstar's per-frame CreateFileA/ReadFile/CloseHandle spam
// when FrameLimiter=0 (~2.6%+ SimThread + Defender AV hitches), and skips empty FxPrimBP_c::Render (0x4A2C40) emitters.
bool InstallBeatInfoAndFxOpt();

} // namespace mc::sim
