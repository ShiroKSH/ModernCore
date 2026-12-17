// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "overlay_controller.h"
#include "overlay_model.h"
#include "../core/config.h"
#include "../core/debug_diag.h"
#include "../core/debug_session.h"
#include "../core/issue_reporter.h"
#include "../core/log.h"
#include "../core/patch.h"
#include "../core/samp_detect.h"
#include "../core/telemetry.h"
#include "../input/camera_1000hz.h"

#include <atomic>
#include <math.h>
#include <shellapi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windowsx.h>

namespace mc::ui {

namespace {

static constexpr const char kTgUrl[] = "https://t.me/softik_inquisitor";
static constexpr const char *const kSocialUrls[4] = {
	"https://t.me/softik_inquisitor",
	"https://www.youtube.com/@softikq",
	"https://www.tiktok.com/@softik_inquisitor",
	"https://discord.gg/jhhMMRGEu",
};

using D3DCursorVisFn = bool (*)();

HWND                   g_gameHwnd          = nullptr;
D3DCursorVisFn         g_extD3dCursorVisFn = nullptr;
HHOOK                  g_getMsgHook        = nullptr;
bool                   g_cmdRegDone        = false;
bool                   g_welcomeSent       = false;
ULONGLONG              g_spawnedAtMs       = 0;
ULONGLONG              g_lastToggleMs      = 0;
ULONGLONG              g_swallowEscUntilMs = 0;

DrawerRenderState      g_st{};
bool                   g_f12PollWasDown    = false;

// Balanced, CEF/SA-MP-safe cursor & GTA mouse lock state (MainThread only).
bool                   g_cursorLocked      = false;
bool                   g_patchedGtaMouse   = false;
int                    g_cursorShowAdds    = 0;
int                    g_hideCursorFrames  = 0;
uint8_t                g_orig541DF5[5]     = {};
uint8_t                g_orig53F417[5]     = {};
uint8_t                g_orig53F41F[4]     = {};
uint8_t                g_orig6194A0[1]     = {};

std::atomic<int32_t>   g_hudTgX0{ 0 }, g_hudTgY0{ 0 }, g_hudTgX1{ 0 }, g_hudTgY1{ 0 }, g_hudTgSw{ 0 }, g_hudTgSh{ 0 };
std::atomic<bool>      g_hudTgHovered{ false };
std::atomic<ULONGLONG> g_lastTgOpenMs{ 0 };
std::atomic<bool>      g_debugHud{ false };

void PublishState()
{
	g_st.hudVisible = UiIsHudVisible();
	g_st.debugHud   = g_debugHud.load(std::memory_order_relaxed);
	PublishDrawerRenderState(g_st);
}

bool IsOwnForeground()
{
	HWND fg = GetForegroundWindow();
	DWORD fgPid = 0;
	if (fg) GetWindowThreadProcessId(fg, &fgPid);
	return fgPid == GetCurrentProcessId();
}

bool IsExternalUiActive()
{
	if (SampIsUiActive()) return true;
	if (g_extD3dCursorVisFn && g_extD3dCursorVisFn()) return true;
	return false;
}

bool IsCursorVisibleNow()
{
	if (UiIsMenuOpen()) return true;
	if (IsExternalUiActive()) return true;
	CURSORINFO ci{};
	ci.cbSize = sizeof(ci);
	return GetCursorInfo(&ci) && ((ci.flags & CURSOR_SHOWING) != 0) && (ci.hCursor != nullptr);
}

void SetDiMouseAcquired(bool acquire)
{
	__try {
		auto *psGlobal = *reinterpret_cast<uint8_t *const *>(0x00C17054u);
		if (!psGlobal) return;
		void *mouse = *reinterpret_cast<void *const *>(psGlobal + 0x1Cu);
		if (!mouse) return;
		void **vt = *reinterpret_cast<void ***>(mouse);
		const int slot = acquire ? (0x1C / 4) : (0x20 / 4); // Acquire / Unacquire
		if (!vt || !vt[slot]) return;
		reinterpret_cast<HRESULT(STDMETHODCALLTYPE *)(void *)>(vt[slot])(mouse);
	} __except (EXCEPTION_EXECUTE_HANDLER) {
	}
}

void EnsureCursorVisibleBalanced()
{
	g_hideCursorFrames = 0;
	CURSORINFO ci{};
	ci.cbSize = sizeof(ci);
	const bool alreadyVis = GetCursorInfo(&ci) && ((ci.flags & CURSOR_SHOWING) != 0);
	if (!alreadyVis) {
		for (int i = 0; i < 16; ++i) {
			const int cnt = ShowCursor(TRUE);
			++g_cursorShowAdds;
			if (cnt >= 0) break;
		}
	}
}

void RestoreCursorVisibilityBalanced(bool extUiNow)
{
	if (extUiNow) {
		// External UI (SA-MP chat/dialog, Amazing/Arizona CEF, ImGui) needs cursor visible -> never hide it.
		g_cursorShowAdds   = 0;
		g_hideCursorFrames = 0;
		return;
	}
	while (g_cursorShowAdds > 0) {
		ShowCursor(FALSE);
		--g_cursorShowAdds;
	}
	CURSORINFO ci{};
	ci.cbSize = sizeof(ci);
	if (GetCursorInfo(&ci) && ((ci.flags & CURSOR_SHOWING) != 0)) {
		for (int i = 0; i < 8; ++i) {
			if (ShowCursor(FALSE) < 0) break;
		}
	}
	SetCursor(nullptr);
	g_hideCursorFrames = 4;
}

HCURSOR PickMenuCursor()
{
	static HCURSOR s_arrow = LoadCursorA(nullptr, IDC_ARROW);
	static HCURSOR s_hand  = LoadCursorA(nullptr, IDC_HAND);
	static HCURSOR s_ibeam = LoadCursorA(nullptr, IDC_IBEAM);
	if (g_st.editRow >= 0 && g_st.hoverInputRow == g_st.editRow)
		return s_ibeam;
	if (g_st.hoverInputRow >= 0)
		return s_ibeam;
	if (g_st.dragRow >= 0 || g_st.hoverInfoRow >= 0 || g_st.hoverSocialIdx >= 0 || g_st.hoverRow >= 0)
		return s_hand;
	if (g_hudTgHovered.load(std::memory_order_relaxed))
		return s_hand;
	return s_arrow;
}

void RestoreGtaMousePatches()
{
	static constexpr uint8_t kNop5[5]  = { 0x90, 0x90, 0x90, 0x90, 0x90 };
	static constexpr uint8_t kSkip4[4] = { 0x33, 0xC0, 0x0F, 0x84 };
	static constexpr uint8_t kRet1[1]  = { 0xC3 };
	// Only overwrite sites that still hold our injected bytes (never clobber SA-MP/CEF patches).
	PatchBytes(0x00541DF5u, kNop5, g_orig541DF5, 5);
	PatchBytes(0x0053F417u, kNop5, g_orig53F417, 5);
	PatchBytes(0x0053F41Fu, kSkip4, g_orig53F41F, 4);
	PatchBytes(0x006194A0u, kRet1, g_orig6194A0, 1);
	__try {
		*reinterpret_cast<uint32_t *>(0x00B73424u) = 0;
		*reinterpret_cast<uint32_t *>(0x00B73428u) = 0;
		reinterpret_cast<void(__cdecl *)()>(0x00541BD0u)();
	} __except (EXCEPTION_EXECUTE_HANDLER) {
	}
	SetDiMouseAcquired(true);
	g_patchedGtaMouse = false;
}

void ApplyMenuCursorLock(bool lock)
{
	if (lock == g_cursorLocked) {
		if (lock) {
			ClipCursor(nullptr);
			SetCursor(PickMenuCursor());
		} else {
			if (g_patchedGtaMouse && IsGta10US() && !IsExternalUiActive())
				RestoreGtaMousePatches();
			if (g_hideCursorFrames > 0) {
				--g_hideCursorFrames;
				if (!IsExternalUiActive())
					SetCursor(nullptr);
				else
					g_hideCursorFrames = 0;
			}
		}
		return;
	}

	mc::input::Camera1000Hz::Instance().SetUiCursorActive(lock);

	if (lock) {
		const bool extUiNow = IsExternalUiActive();
		if (!g_patchedGtaMouse && IsGta10US() && !extUiNow) {
			uint8_t cur541DF5[5]{}, cur53F417[5]{}, cur53F41F[4]{}, cur6194A0[1]{};
			if (SafeReadBytes(reinterpret_cast<const void *>(0x00541DF5u), cur541DF5, 5) &&
			    SafeReadBytes(reinterpret_cast<const void *>(0x0053F417u), cur53F417, 5) &&
			    SafeReadBytes(reinterpret_cast<const void *>(0x0053F41Fu), cur53F41F, 4) &&
			    SafeReadBytes(reinterpret_cast<const void *>(0x006194A0u), cur6194A0, 1)) {
				// Only patch GTA mouse lock when SA-MP / CEF hasn't already NOPed 0x53F417.
				const bool alreadyLockedByMod = (cur53F417[0] == 0x90u || cur541DF5[0] == 0x90u);
				if (!alreadyLockedByMod) {
					memcpy(g_orig541DF5, cur541DF5, 5);
					memcpy(g_orig53F417, cur53F417, 5);
					memcpy(g_orig53F41F, cur53F41F, 4);
					memcpy(g_orig6194A0, cur6194A0, 1);

					static constexpr uint8_t kNop5[5]  = { 0x90, 0x90, 0x90, 0x90, 0x90 };
					static constexpr uint8_t kSkip4[4] = { 0x33, 0xC0, 0x0F, 0x84 };
					static constexpr uint8_t kRet1[1]  = { 0xC3 };
					PatchBytes(0x00541DF5u, nullptr, kNop5, 5);
					PatchBytes(0x0053F417u, nullptr, kNop5, 5);
					PatchBytes(0x0053F41Fu, nullptr, kSkip4, 4);
					PatchBytes(0x006194A0u, nullptr, kRet1, 1);
					__try {
						*reinterpret_cast<uint32_t *>(0x00B73424u) = 0;
						*reinterpret_cast<uint32_t *>(0x00B73428u) = 0;
						reinterpret_cast<void(__cdecl *)()>(0x00541BD0u)(); // CPad::ClearMouseHistory
					} __except (EXCEPTION_EXECUTE_HANDLER) {
					}
					SetDiMouseAcquired(false);
					g_patchedGtaMouse = true;
				}
			}
		}
		ClipCursor(nullptr);
		EnsureCursorVisibleBalanced();
		SetCursor(PickMenuCursor());
	} else {
		if (g_gameHwnd && GetCapture() == g_gameHwnd)
			ReleaseCapture();
		const bool extUiNow = IsExternalUiActive();
		if (g_patchedGtaMouse && IsGta10US() && !extUiNow) {
			RestoreGtaMousePatches();
		}
		RestoreCursorVisibilityBalanced(extUiNow);
	}
	g_cursorLocked = lock;
}

bool IsLocalPlayerSpawned()
{
	if (!IsGta10US()) return true;
	__try {
		if (*reinterpret_cast<const int *>(0x00C8D4C0u) != 9 || *reinterpret_cast<const uint8_t *>(0x00BA67A4u) != 0) return false;
		const auto *ped = *reinterpret_cast<const uint8_t *const *>(0x00B7CD98u);
		if (!ped || *reinterpret_cast<const float *>(ped + 0x540u) <= 0.0f) return false;
		const auto *cObj = reinterpret_cast<const uint8_t *>(0x00B6F028u);
		if (cObj[0x03Du] != 0) return false;
		const uint8_t *cam = cObj + 0x174u + static_cast<size_t>((cObj[0x059u] < 3u) ? cObj[0x059u] : 0u) * 0x238u;
		const int16_t mode = *reinterpret_cast<const int16_t *>(cam + 0x00Cu);
		return mode != 0 && mode != 15 && *reinterpret_cast<const void *const *>(cam + 0x21Cu) != nullptr;
	} __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

void TryOpenUrl(const char *url)
{
	if (!url || !url[0]) return;
	const ULONGLONG now  = GetTickCount64();
	const ULONGLONG prev = g_lastTgOpenMs.load(std::memory_order_relaxed);
	if (prev != 0u && (now - prev) < 600u) return;
	g_lastTgOpenMs.store(now, std::memory_order_relaxed);
	ShellExecuteA(nullptr, "open", url, nullptr, nullptr, SW_SHOWNORMAL);
}

void TryOpenTgUrl()
{
	TryOpenUrl(kTgUrl);
}

bool MapClientToSwap(HWND hwnd, int32_t cx, int32_t cy, float &outX, float &outY, uint32_t &outSw, uint32_t &outSh)
{
	RECT rc{};
	if (!hwnd || !GetClientRect(hwnd, &rc)) return false;
	const int32_t cw = rc.right - rc.left;
	const int32_t ch = rc.bottom - rc.top;
	if (cw <= 0 || ch <= 0) return false;
	GetOverlaySwapSize(outSw, outSh);
	if (outSw == 0u || outSh == 0u) {
		outSw = static_cast<uint32_t>(cw);
		outSh = static_cast<uint32_t>(ch);
	}
	outX = static_cast<float>(cx) * (static_cast<float>(outSw) / static_cast<float>(cw));
	outY = static_cast<float>(cy) * (static_cast<float>(outSh) / static_cast<float>(ch));
	return true;
}

bool BuildCurrentLayout(uint32_t sw, uint32_t sh, DrawerLayout &lo)
{
	if (sw < 64u || sh < 64u) return false;
	float lblW[kSettingCount]{};
	const bool hasLbl = GetOverlayLabelWidths(lblW, sw, sh);
	ComputeDrawerLayout(sw, sh, lo, hasLbl ? lblW : nullptr);
	return true;
}

bool HitTestHudTg(HWND hwnd, int32_t cx, int32_t cy)
{
	if (!UiIsHudVisible() && !g_debugHud.load(std::memory_order_relaxed)) return false;
	const int32_t x0 = g_hudTgX0.load(std::memory_order_relaxed);
	const int32_t y0 = g_hudTgY0.load(std::memory_order_relaxed);
	const int32_t x1 = g_hudTgX1.load(std::memory_order_relaxed);
	const int32_t y1 = g_hudTgY1.load(std::memory_order_relaxed);
	const int32_t sw = g_hudTgSw.load(std::memory_order_relaxed);
	const int32_t sh = g_hudTgSh.load(std::memory_order_relaxed);
	if (x1 <= x0 || y1 <= y0 || sw <= 0 || sh <= 0) return false;
	int32_t mx = cx, my = cy;
	RECT rc{};
	if (hwnd && GetClientRect(hwnd, &rc)) {
		const int32_t cw = rc.right - rc.left;
		const int32_t ch = rc.bottom - rc.top;
		if (cw > 0 && ch > 0 && (cw != sw || ch != sh)) {
			mx = static_cast<int32_t>((static_cast<int64_t>(cx) * sw) / cw);
			my = static_cast<int32_t>((static_cast<int64_t>(cy) * sh) / ch);
		}
	}
	return mx >= (x0 - 4) && mx <= (x1 + 4) && my >= (y0 - 5) && my <= (y1 + 8);
}

void CommitActiveEdit(bool saveNow)
{
	if (g_st.editRow < 0) return;
	const int32_t row = g_st.editRow;
	g_st.editRow = -1;
	g_st.editSelectAll = false;
	if (g_st.editLen > 0) {
		CommitSettingNumericText(row, g_st.editBuf, saveNow);
	}
	g_st.editBuf[0] = '\0';
	g_st.editLen = 0;
}

void CancelActiveEdit()
{
	g_st.editRow       = -1;
	g_st.editSelectAll = false;
	g_st.editBuf[0]    = '\0';
	g_st.editLen       = 0;
}

void BeginEditRow(int32_t row)
{
	if (row < 0 || row >= kSettingCount || GetSettingDesc(row).kind != ControlKind::SliderInt)
		return;
	g_st.editRow = row;
	FormatSettingNumericEditSeed(row, g_st.editBuf, sizeof(g_st.editBuf));
	g_st.editLen = static_cast<int32_t>(strlen(g_st.editBuf));
	g_st.editSelectAll = true;
	g_st.editCaretTickMs = GetTickCount64();
}

bool IsBindableMenuVk(uint32_t vk)
{
	if ((vk >= VK_F1 && vk <= VK_F24 && vk != VK_F9) ||
	    (vk >= 'A' && vk <= 'Z') || (vk >= '0' && vk <= '9') ||
	    (vk >= VK_NUMPAD0 && vk <= VK_NUMPAD9))
		return true;
	switch (vk) {
	case VK_INSERT: case VK_DELETE: case VK_HOME: case VK_END:
	case VK_PRIOR: case VK_NEXT: case VK_PAUSE: case VK_SCROLL:
	case VK_OEM_3: case VK_OEM_MINUS: case VK_OEM_PLUS:
	case VK_MULTIPLY: case VK_ADD: case VK_SUBTRACT: case VK_DECIMAL: case VK_DIVIDE:
		return true;
	default:
		return false;
	}
}

void SetMenuOpen(bool open)
{
	const bool prev = UiIsMenuOpen();
	if (prev == open) return;
	const ULONGLONG now = GetTickCount64();
	g_lastToggleMs = now;
	if (!open) {
		CommitActiveEdit(true);
		g_st.bindingKey = false;
		if (g_st.dragRow >= 0) {
			g_st.dragRow = -1;
			SaveConfig();
		}
		g_st.hoverRow       = -1;
		g_st.hoverInfoRow   = -1;
		g_st.hoverInputRow  = -1;
		g_st.hoverSegIdx    = -1;
		g_st.hoverSocialIdx = -1;
		g_st.resetConfirmUntilMs = 0u;
	} else {
		// Seed mouse position immediately so hover state is crisp on the very first frame.
		HWND hwnd = (g_gameHwnd && IsWindow(g_gameHwnd)) ? g_gameHwnd : GetForegroundWindow();
		POINT pt{};
		if (hwnd && GetCursorPos(&pt) && ScreenToClient(hwnd, &pt)) {
			uint32_t sw = 0u, sh = 0u;
			MapClientToSwap(hwnd, pt.x, pt.y, g_st.mouseX, g_st.mouseY, sw, sh);
		}
	}
	g_st.menuOpen = open;
	g_st.openToggleTickMs = now;
	UiSetMenuOpen(open);
	ApplyMenuCursorLock(open);
	PublishState();
	LogInfo("OverlayMenu: %s (%s)", open ? "opened" : "closed", g_cfg.hudToggleKeyName);
}

void UpdateHoverAt(const DrawerLayout &lo, float mx, float my)
{
	g_st.mouseX         = mx;
	g_st.mouseY         = my;
	g_st.hoverRow       = -1;
	g_st.hoverInfoRow   = -1;
	g_st.hoverInputRow  = -1;
	g_st.hoverSegIdx    = -1;
	g_st.hoverSocialIdx = -1;
	for (int32_t s = 0; s < 4; ++s) {
		if (lo.socialRect[s].Contains(mx, my)) {
			g_st.hoverSocialIdx = s;
			return;
		}
	}

	for (int32_t i = 0; i < kSettingCount; ++i) {
		const RowLayout &rl = lo.rows[i];
		if (!rl.rowRect.Contains(mx, my)) continue;
		g_st.hoverRow = i;
		const SettingDescriptor &d = GetSettingDesc(i);
		// Generous 4px halo around the circular (i) badge so hovering feels effortless.
		UiRect infoHit{ rl.infoRect.x - 4.0f, rl.infoRect.y - 4.0f, rl.infoRect.w + 8.0f, rl.infoRect.h + 8.0f };
		if (rl.infoRect.w > 0.0f && infoHit.Contains(mx, my)) {
			g_st.hoverInfoRow = i;
			return;
		}
		if (d.kind == ControlKind::SliderInt && rl.inputRect.Contains(mx, my)) {
			g_st.hoverInputRow = i;
			return;
		}
		if (d.kind == ControlKind::Segment3 || d.kind == ControlKind::Segment2) {
			const int32_t cnt = (d.kind == ControlKind::Segment3) ? 3 : 2;
			for (int32_t k = 0; k < cnt; ++k) {
				if (rl.segRect[k].Contains(mx, my)) {
					g_st.hoverSegIdx = k;
					return;
				}
			}
		}
		return;
	}
}

void ApplySliderAtX(int32_t row, const DrawerLayout &lo, float mx, bool persistNow)
{
	if (row < 0 || row >= kSettingCount) return;
	const UiRect &tr = lo.rows[row].trackRect;
	if (tr.w <= 1.0f) return;
	float frac = (mx - tr.x) / tr.w;
	if (frac < 0.0f) frac = 0.0f;
	if (frac > 1.0f) frac = 1.0f;
	const uint32_t val = SettingSliderFracToValue(row, frac);
	ApplySettingUint(row, val, persistNow);
}

bool HandleMenuMouseMsg(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp)
{
	float mx = 0.0f, my = 0.0f;
	uint32_t sw = 0u, sh = 0u;
	if (msg == WM_MOUSEWHEEL) {
		POINT pt{ GET_X_LPARAM(lp), GET_Y_LPARAM(lp) };
		ScreenToClient(hwnd, &pt);
		if (!MapClientToSwap(hwnd, pt.x, pt.y, mx, my, sw, sh)) return true;
	} else {
		if (!MapClientToSwap(hwnd, GET_X_LPARAM(lp), GET_Y_LPARAM(lp), mx, my, sw, sh)) return true;
	}
	DrawerLayout lo{};
	if (!BuildCurrentLayout(sw, sh, lo)) return true;

	if (msg == WM_MOUSEMOVE) {
		g_hudTgHovered.store(HitTestHudTg(hwnd, GET_X_LPARAM(lp), GET_Y_LPARAM(lp)), std::memory_order_relaxed);
		UpdateHoverAt(lo, mx, my);
		if (g_st.dragRow >= 0) {
			ApplySliderAtX(g_st.dragRow, lo, mx, false);
		}
		SetCursor(PickMenuCursor());
		PublishState();
		return true;
	}

	if (msg == WM_LBUTTONDOWN || msg == WM_LBUTTONDBLCLK) {
		UpdateHoverAt(lo, mx, my);
		if (HitTestHudTg(hwnd, GET_X_LPARAM(lp), GET_Y_LPARAM(lp))) {
			TryOpenTgUrl();
			return true;
		}
		for (int32_t s = 0; s < 4; ++s) {
			if (lo.socialRect[s].Contains(mx, my)) {
				TryOpenUrl(kSocialUrls[s]);
				return true;
			}
		}
		if (!lo.panelRect.Contains(mx, my)) {
			if (g_st.bindingKey) {
				g_st.bindingKey = false;
				PublishState();
			} else if (g_st.editRow >= 0) {
				CommitActiveEdit(true);
				PublishState();
			} else {
				SetMenuOpen(false);
			}
			return true;
		}

		// Check if user clicked into a numeric input box.
		for (int32_t i = 0; i < kSettingCount; ++i) {
			const SettingDescriptor &d = GetSettingDesc(i);
			const RowLayout &rl = lo.rows[i];
			if (d.kind == ControlKind::SliderInt && rl.inputRect.Contains(mx, my)) {
				if (g_st.editRow != i) {
					CommitActiveEdit(true);
					BeginEditRow(i);
				} else {
					g_st.editSelectAll = true;
					g_st.editCaretTickMs = GetTickCount64();
				}
				PublishState();
				return true;
			}
		}

		// Clicking anywhere else inside the drawer commits an active numeric edit / cancels keybind first.
		if (g_st.editRow >= 0)
			CommitActiveEdit(true);
		const bool wasBinding = g_st.bindingKey;
		g_st.bindingKey = false;

		for (int32_t i = 0; i < kSettingCount; ++i) {
			const RowLayout &rl = lo.rows[i];
			if (!rl.rowRect.Contains(mx, my)) continue;
			const SettingDescriptor &d = GetSettingDesc(i);
			// Clicking (i) itself does not accidentally toggle the setting.
			UiRect infoHit{ rl.infoRect.x - 4.0f, rl.infoRect.y - 4.0f, rl.infoRect.w + 8.0f, rl.infoRect.h + 8.0f };
			if (rl.infoRect.w > 0.0f && infoHit.Contains(mx, my)) {
				PublishState();
				return true;
			}

			if (d.kind == ControlKind::Keybind) {
				if (rl.toggleRect.Contains(mx, my))
					g_st.bindingKey = !wasBinding;
			} else if (d.kind == ControlKind::Toggle) {
				ApplySettingToggle(i, true);
			} else if (d.kind == ControlKind::SliderInt) {
				if (rl.trackHitRect.Contains(mx, my)) {
					g_st.dragRow = i;
					SetCapture(hwnd);
					ApplySliderAtX(i, lo, mx, false);
				}
			} else if (d.kind == ControlKind::Segment3 || d.kind == ControlKind::Segment2) {
				const int32_t cnt = (d.kind == ControlKind::Segment3) ? 3 : 2;
				int32_t picked = -1;
				for (int32_t k = 0; k < cnt; ++k) {
					if (rl.segRect[k].Contains(mx, my)) { picked = k; break; }
				}
				if (picked < 0)
					picked = (GetSettingSegmentIndex(i) + 1) % cnt;
				ApplySettingSegment(i, picked, true);
			} else if (d.kind == ControlKind::ActionReset && rl.actionRect.Contains(mx, my)) {
				const ULONGLONG now = GetTickCount64();
				if (g_st.resetConfirmUntilMs > now) {
					g_st.resetConfirmUntilMs = 0u;
					ResetConfigDefaults();
					UiSetHudVisible(g_cfg.hudEnabled);
					LogInfo("OverlayMenu: settings reset to defaults");
				} else {
					g_st.resetConfirmUntilMs = now + 5000u;
				}
			}
			PublishState();
			return true;
		}
		PublishState();
		return true;
	}

	if (msg == WM_LBUTTONUP) {
		if (g_st.dragRow >= 0) {
			const int32_t row = g_st.dragRow;
			g_st.dragRow = -1;
			if (GetCapture() == hwnd) ReleaseCapture();
			ApplySliderAtX(row, lo, mx, true);
			PublishState();
		}
		return true;
	}

	if (msg == WM_MOUSEWHEEL) {
		UpdateHoverAt(lo, mx, my);
		const int16_t delta = GET_WHEEL_DELTA_WPARAM(wp);
		const int32_t steps = (delta > 0) ? 1 : ((delta < 0) ? -1 : 0);
		if (steps != 0 && g_st.hoverRow >= 0 && GetSettingDesc(g_st.hoverRow).kind == ControlKind::SliderInt) {
			if (g_st.editRow == g_st.hoverRow) CancelActiveEdit();
			StepSettingWheel(g_st.hoverRow, steps, true);
			PublishState();
		}
		return true;
	}

	return true;
}

bool HandleMenuKeyMsg(UINT msg, WPARAM wp, LPARAM lp)
{
	const bool open = UiIsMenuOpen();
	const ULONGLONG now = GetTickCount64();

	if (g_swallowEscUntilMs > now && wp == VK_ESCAPE &&
	    (msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN || msg == WM_KEYUP || msg == WM_SYSKEYUP || msg == WM_CHAR)) {
		return true;
	}

	if (msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN) {
		if (open && g_st.bindingKey) {
			const uint32_t vk = static_cast<uint32_t>(wp);
			if (vk == VK_ESCAPE) {
				g_st.bindingKey = false;
				g_swallowEscUntilMs = now + 220u;
				PublishState();
			} else if (IsBindableMenuVk(vk)) {
				g_cfg.hudToggleVk = vk;
				FormatVkName(vk, g_cfg.hudToggleKeyName, sizeof(g_cfg.hudToggleKeyName));
				SaveConfig();
				g_st.bindingKey = false;
				g_f12PollWasDown = true;
				g_lastToggleMs = now;
				PublishState();
				LogInfo("OverlayMenu: MenuHotkey=%s (0x%02X)", g_cfg.hudToggleKeyName, vk);
			}
			return true;
		}
		if (wp == VK_F9) return true;
		if (g_cfg.hudToggleVk != 0u && wp == static_cast<WPARAM>(g_cfg.hudToggleVk) && !(lp & (1 << 29))) {
			if (!(lp & (1 << 30)) && (now - g_lastToggleMs) >= 180u) {
				SetMenuOpen(!open);
				g_f12PollWasDown = true;
			}
			return true;
		}
		if (!open) return false;

		if (wp == VK_ESCAPE) {
			if (g_st.editRow >= 0) {
				CancelActiveEdit();
				g_swallowEscUntilMs = now + 220u;
				PublishState();
			} else {
				g_swallowEscUntilMs = now + 250u;
				if (!(lp & (1 << 30))) SetMenuOpen(false);
			}
			return true;
		}

		if (g_st.editRow >= 0) {
			g_st.editCaretTickMs = now;
			if (wp == VK_RETURN) {
				CommitActiveEdit(true);
				PublishState();
				return true;
			}
			if (wp == VK_BACK) {
				if (g_st.editSelectAll) {
					g_st.editBuf[0] = '\0';
					g_st.editLen = 0;
					g_st.editSelectAll = false;
				} else if (g_st.editLen > 0) {
					g_st.editBuf[--g_st.editLen] = '\0';
				}
				PublishState();
				return true;
			}
			if (wp == VK_DELETE) {
				g_st.editBuf[0] = '\0';
				g_st.editLen = 0;
				g_st.editSelectAll = false;
				PublishState();
				return true;
			}
			if (wp == 'A' && (GetKeyState(VK_CONTROL) & 0x8000) != 0) {
				g_st.editSelectAll = true;
				PublishState();
				return true;
			}
			char digit = 0;
			const bool mods = ((GetKeyState(VK_CONTROL) & 0x8000) != 0) ||
			                  ((GetKeyState(VK_MENU) & 0x8000) != 0) ||
			                  ((GetKeyState(VK_SHIFT) & 0x8000) != 0);
			if (!mods && wp >= '0' && wp <= '9')
				digit = static_cast<char>(wp);
			else if (!mods && wp >= VK_NUMPAD0 && wp <= VK_NUMPAD9)
				digit = static_cast<char>('0' + (wp - VK_NUMPAD0));
			if (digit != 0) {
				if (g_st.editSelectAll) {
					g_st.editLen = 0;
					g_st.editSelectAll = false;
				}
				if (g_st.editLen < 5) {
					g_st.editBuf[g_st.editLen++] = digit;
					g_st.editBuf[g_st.editLen]   = '\0';
				}
				PublishState();
			}
			return true;
		}
		// Swallow all key-downs while drawer is open so GTA/SA-MP/CEF shortcuts don't trigger behind the panel.
		return true;
	}

	if (msg == WM_CHAR) {
		return open;
	}

	if (msg == WM_KEYUP || msg == WM_SYSKEYUP) {
		if (wp == VK_F9) return true;
		if (g_cfg.hudToggleVk != 0u && wp == static_cast<WPARAM>(g_cfg.hudToggleVk) && !(lp & (1 << 29)))
			return true;
		// Always pass other key-ups through so held movement keys (WASD) never stick!
		return false;
	}

	return false;
}

bool FilterQueuedInputMessage(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp)
{
	if (msg >= WM_KEYFIRST && msg <= WM_KEYLAST)
		return HandleMenuKeyMsg(msg, wp, lp);

	if (msg >= WM_MOUSEFIRST && msg <= WM_MOUSELAST) {
		if (UiIsMenuOpen())
			return HandleMenuMouseMsg(hwnd, msg, wp, lp);
		if (msg == WM_MOUSEMOVE) {
			const bool hit = (UiIsHudVisible() || g_debugHud.load(std::memory_order_relaxed)) &&
			                 HitTestHudTg(hwnd, GET_X_LPARAM(lp), GET_Y_LPARAM(lp));
			g_hudTgHovered.store(hit && IsCursorVisibleNow(), std::memory_order_relaxed);
		} else if (msg == WM_LBUTTONDOWN) {
			if ((UiIsHudVisible() || g_debugHud.load(std::memory_order_relaxed)) &&
			    HitTestHudTg(hwnd, GET_X_LPARAM(lp), GET_Y_LPARAM(lp)) && IsCursorVisibleNow()) {
				TryOpenTgUrl();
				return true;
			}
		}
	}
	return false;
}

LRESULT CALLBACK MenuGetMsgHook(int code, WPARAM wp, LPARAM lp)
{
	if (code == HC_ACTION && wp == PM_REMOVE && lp && g_gameHwnd) {
		auto *msg = reinterpret_cast<MSG *>(lp);
		if (msg->hwnd == g_gameHwnd || IsChild(g_gameHwnd, msg->hwnd)) {
			// Swallow WM_SYSCHAR/WM_SYSDEADCHAR above all GWLP_WNDPROC subclasses (SAMPFUNCS/samp) so Alt+WASD never triggers MessageBeep.
			if (msg->message == WM_SYSCHAR || msg->message == WM_SYSDEADCHAR ||
			    FilterQueuedInputMessage(msg->hwnd, msg->message, msg->wParam, msg->lParam)) {
				msg->message = WM_NULL;
			}
		}
	}
	return CallNextHookEx(g_getMsgHook, code, wp, lp);
}

} // namespace

void ToggleOverlayMenu()
{
	SetMenuOpen(!UiIsMenuOpen());
}

void InitOverlayController()
{
	g_st          = DrawerRenderState{};
	g_cmdRegDone  = false;
	g_welcomeSent = false;
	g_spawnedAtMs = 0;
	g_lastToggleMs = 0;
	g_swallowEscUntilMs = 0;
	UiSetHudVisible(g_cfg.hudEnabled);
	UiSetMenuOpen(false);
	PublishState();
}

void SetOverlayCursorContext(HWND hwnd, bool (*extD3dCursorVisFn)())
{
	g_gameHwnd          = hwnd;
	g_extD3dCursorVisFn = extD3dCursorVisFn;
}

void TickOverlayController()
{
	if (!g_getMsgHook && g_gameHwnd && IsWindow(g_gameHwnd)) {
		const DWORD tid = GetCurrentThreadId();
		g_getMsgHook = IsWindowUnicode(g_gameHwnd)
			? SetWindowsHookExW(WH_GETMESSAGE, &MenuGetMsgHook, nullptr, tid)
			: SetWindowsHookExA(WH_GETMESSAGE, &MenuGetMsgHook, nullptr, tid);
	}

	if (!g_cmdRegDone) {
		if (TryRegisterMcCommand())
			g_cmdRegDone = true;
	} else {
		static uint32_t s_cmdCheckTick = 0;
		if ((++s_cmdCheckTick & 63u) == 0u)
			EnsureSampCommandsRegistered();
		if (!g_welcomeSent) {
			if (IsLocalPlayerSpawned()) {
				const ULONGLONG now = GetTickCount64();
				if (g_spawnedAtMs == 0) g_spawnedAtMs = now;
				if (now - g_spawnedAtMs >= 1000u) {
					g_welcomeSent = true;
					char wmsg[256]{};
					_snprintf_s(wmsg, sizeof(wmsg), _TRUNCATE,
					            "{FF6EC7}<ModernCore 1.3 beta unstable> {FFFFFF}by {FF6EC7}Softik Inquisitor {FFFFFF}loaded! %s | /mc | tg: @softik_inquisitor",
					            g_cfg.hudToggleKeyName);
					SendSampChatInfo(wmsg);
				}
			} else {
				g_spawnedAtMs = 0;
			}
		}
	}

	IssueReportPollChatStatus();
	DebugSessionPollTick();

	// Throttled (~60 Hz) rising-edge fallback for F9 & Menu key (F12) in case a 3rd-party hook eats WM_KEYDOWN.
	static DWORD s_lastKeyPollMs = 0;
	static bool  s_f9Down        = false;
	const DWORD nowKeyMs = GetTickCount();
	if ((nowKeyMs - s_lastKeyPollMs) >= 16u) {
		s_lastKeyPollMs = nowKeyMs;
		const bool fgOk   = IsOwnForeground();
		const bool altDn  = (GetAsyncKeyState(VK_MENU) & 0x8000) != 0;
		const bool nowF9  = (GetAsyncKeyState(VK_F9) & 0x8000) != 0;
		const bool nowF12 = !altDn && (g_cfg.hudToggleVk != 0u) &&
		                    ((GetAsyncKeyState(static_cast<int>(g_cfg.hudToggleVk)) & 0x8000) != 0);

		if (nowF9 && !s_f9Down && fgOk && !g_st.bindingKey) {
			RequestFrameDump();
			SendSampChatInfo("{FF6EC7}<ModernCore> {FFFFFF}1-frame dump armed {CCCCCC}(F9 -> ModernCore_dump.log)");
		}
		if (nowF12 && !g_f12PollWasDown && fgOk && !g_st.bindingKey) {
			const ULONGLONG now64 = GetTickCount64();
			if ((now64 - g_lastToggleMs) >= 180u) {
				SetMenuOpen(!UiIsMenuOpen());
			}
		}
		s_f9Down         = nowF9;
		g_f12PollWasDown = nowF12;

		// Poll HUD Telegram link hover & click while menu is closed.
		if (!UiIsMenuOpen()) {
			static bool s_lbtnDown = false;
			const int primBtn = GetSystemMetrics(SM_SWAPBUTTON) ? VK_RBUTTON : VK_LBUTTON;
			const bool nowLbtn = (GetAsyncKeyState(primBtn) & 0x8000) != 0;
			const HWND hwnd = (g_gameHwnd && IsWindow(g_gameHwnd)) ? g_gameHwnd : GetForegroundWindow();
			bool tgHov = false;
			if (fgOk && hwnd && IsCursorVisibleNow()) {
				POINT pt{};
				if (GetCursorPos(&pt) && ScreenToClient(hwnd, &pt))
					tgHov = HitTestHudTg(hwnd, pt.x, pt.y);
			}
			g_hudTgHovered.store(tgHov, std::memory_order_relaxed);
			if (tgHov && nowLbtn && !s_lbtnDown)
				TryOpenTgUrl();
			s_lbtnDown = nowLbtn;
		}
	}

	ApplyMenuCursorLock(UiIsMenuOpen());
}

void ShutdownOverlayController()
{
	if (g_getMsgHook) {
		UnhookWindowsHookEx(g_getMsgHook);
		g_getMsgHook = nullptr;
	}
	ApplyMenuCursorLock(false);
	g_gameHwnd          = nullptr;
	g_extD3dCursorVisFn = nullptr;
	g_hudTgHovered.store(false, std::memory_order_relaxed);
	g_st = DrawerRenderState{};
	UiSetMenuOpen(false);
	UiSetHudVisible(false);
	PublishState();
}

bool HandleOverlayWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam)
{
	if (msg == WM_ACTIVATEAPP && wParam == FALSE) {
		if (g_st.dragRow >= 0) {
			g_st.dragRow = -1;
			if (GetCapture() == hwnd) ReleaseCapture();
			SaveConfig();
		}
		if (g_st.editRow >= 0) CommitActiveEdit(true);
		g_st.bindingKey = false;
		PublishState();
		return false;
	}
	if (msg == WM_CAPTURECHANGED && g_st.dragRow >= 0) {
		g_st.dragRow = -1;
		SaveConfig();
		PublishState();
		return false;
	}

	if (msg == WM_SETCURSOR && LOWORD(lParam) == HTCLIENT) {
		if (UiIsMenuOpen()) {
			SetCursor(PickMenuCursor());
			return true;
		}
		if (g_hideCursorFrames > 0 && !IsExternalUiActive()) {
			SetCursor(nullptr);
			return true;
		}
		if (g_hudTgHovered.load(std::memory_order_relaxed) && IsCursorVisibleNow()) {
			static HCURSOR s_hand = LoadCursorA(nullptr, IDC_HAND);
			SetCursor(s_hand);
			return true;
		}
		return false;
	}

	// Fallback path if a message bypassed WH_GETMESSAGE (e.g. SendMessage).
	if ((msg >= WM_KEYFIRST && msg <= WM_KEYLAST) || (msg >= WM_MOUSEFIRST && msg <= WM_MOUSELAST)) {
		return FilterQueuedInputMessage(hwnd, msg, wParam, lParam);
	}
	return false;
}

void SetHudTgLinkRect(int32_t x0, int32_t y0, int32_t x1, int32_t y1, int32_t sw, int32_t sh)
{
	g_hudTgX0.store(x0, std::memory_order_relaxed);
	g_hudTgY0.store(y0, std::memory_order_relaxed);
	g_hudTgX1.store(x1, std::memory_order_relaxed);
	g_hudTgY1.store(y1, std::memory_order_relaxed);
	g_hudTgSw.store(sw, std::memory_order_relaxed);
	g_hudTgSh.store(sh, std::memory_order_relaxed);
}

bool IsHudTgLinkHovered()
{
	return g_hudTgHovered.load(std::memory_order_relaxed);
}

bool UiIsDebugHud()
{
	return g_debugHud.load(std::memory_order_relaxed);
}

void UiSetDebugHud(bool on)
{
	g_debugHud.store(on, std::memory_order_relaxed);
}

} // namespace mc::ui
