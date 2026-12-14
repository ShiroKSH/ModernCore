// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace mc {

struct SampInfo {
	void     *moduleHandle      = nullptr;
	bool      detected          = false;

	// CInput::AddCommand (for /mc and /fpslimit)
	void    **pInputPtr         = nullptr;
	uintptr_t fnInputAddCmd     = 0;
	uintptr_t fnCmdFpsLimit     = 0;

	// CChat::AddInfoMessage
	void    **pChatPtr          = nullptr;
	uintptr_t fnChatAddInfo     = 0;

	// Tier-2 CLabel (3D Text Labels: CLabelPool::Draw -> CLabel::Begin/Draw/End)
	bool      hasLabelHooks     = false;
	uintptr_t fnLabelBegin      = 0;
	uintptr_t fnLabelEnd        = 0;
	uintptr_t fnLabelDraw       = 0;
	uint8_t   labelDrawPrologue[8] = {};
	size_t    labelDrawPatchLen    = 0;

	// Tier-2 CPlayerTags (Player Nametags: BeginLabel/EndLabel/DrawLabel + HealthBar)
	bool      hasNameTagHooks   = false;
	uintptr_t fnTagBegin        = 0;
	uintptr_t fnTagEnd          = 0;
	uintptr_t fnTagDraw         = 0;
	uint8_t   tagDrawPrologue[8]   = {};
	size_t    tagDrawPatchLen      = 0;
	bool      hasHealthBarHooks    = false;
	uintptr_t fnTagHealthBar       = 0;
	uintptr_t fnTagHealthBarEnd    = 0;
	uint8_t   hpBarPrologue[8]     = {};
	size_t    hpBarPatchLen        = 0;
	uint8_t   hpBarEndPrologue[8]  = {};
	size_t    hpBarEndPatchLen     = 0;
};

// Version-agnostic SEH-guarded scanner for samp.dll (zero hardcoded RVAs).
// Safe to call repeatedly; caches scan per HMODULE.
const SampInfo &ScanSampModule();

// Registers a chat command via CInput::AddCommand once *pInputPtr is initialized.
// Returns true on success (or if already registered).
bool RegisterSampCommand(const char *name, void(__cdecl *handler)(const char *));

// Re-registers all ModernCore commands if samp.dll or *pInputPtr was recreated (e.g. Radmir/reconnect).
void EnsureSampCommandsRegistered();

// Prints an info line to SA-MP chat if CChat is initialized (auto-defers to SimThread if called from a worker thread).
void SendSampChatInfo(const char *msg);

// Must be called on SimThread once per frame to bind SimThread ID and drain worker-queued chat messages safely.
void FlushPendingSampChatOnSimThread();

// Direct zero-D3D9 CLocalPlayer::Process() sync for high-tickrate subticks (R1/R3-1/R5-1/DL/azmp).
bool SampSyncLocalPlayer();

// Adjusts SA-MP CPlayerPed::m_iDrunkLevel decrement rate according to INI-only g_cfg.serverFps
// (0 = vanilla SimHz, -1 = real RenderFPS, 1..10000 = custom FPS).
void SampTickServerFps(float measuredRenderFps);

// True while SA-MP/azmp cursor mode, chat input, dialog/CEF focus, or scoreboard is active.
bool SampIsUiActive();

// True while GTA:SA menu, CPad::bDisablePlayerControls, SA-MP/mod mouse/key locks, or SA-MP UI are active.
bool IsGtaInputLocked();

} // namespace mc
