// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_device9.h"
#include "../core/config.h"
#include "../core/debug_diag.h"
#include "../core/log.h"
#include "../core/sentinel.h"

#include <algorithm>
#include <shobjidl.h>
#include <string.h>

namespace mc::gfx {

bool ProxyD3D11Device9::OnSetRenderTargetOffscreen(D11Surface9 *newRt)
{
	const uint64_t fid = m_frameId.load(std::memory_order_relaxed);
	if (newRt && newRt != m_mainColor) {
		const bool noIso = newRt->m_noOffscreenIso ||
		                   (newRt->OwnerTex() && newRt->OwnerTex()->m_noOffscreenIso);
		const bool dsHaz = m_curDS && (m_curDS->m_mainCmdWriteFrame == fid ||
		                   (m_curDS->OwnerTex() && m_curDS->OwnerTex()->m_mainCmdWriteFrame == fid));
		const bool haz = noIso || dsHaz || (newRt->m_mainCmdWriteFrame == fid) ||
		                 (newRt->OwnerTex() && (newRt->OwnerTex()->m_mainCmdWriteFrame == fid ||
		                                        newRt->OwnerTex()->m_mainCmdReadFrame == fid));
		if (!m_savedMainCmd) {
			if (!haz && m_curCmd && m_mainColorDirtyThisFrame) {
				m_savedMainCmd = m_curCmd;
				m_curCmd       = &m_offscreenCmd;
				if (!m_offscreenDirty)
					m_offscreenCmd.Reset(0x80000000u | (++m_offscreenSeq));
				EmitTargets();
				m_needPodSync = true;
				ReplayAllStateToCmd();
				return true;
			}
			return false;
		}
		if (haz) {
			AbortOffscreenIsoToMain();
			return true;
		}
		return false;
	}
	if (m_savedMainCmd) {
		ExitOffscreenIso();
		return true;
	}
	return false;
}

void ProxyD3D11Device9::ExitOffscreenIso()
{
	if (!m_savedMainCmd)
		return;
	if (m_offscreenCmd.CmdBytes() > 0u)
		m_offscreenDirty = true;
	m_curCmd       = m_savedMainCmd;
	m_savedMainCmd = nullptr;
	EmitTargets();
	m_needPodSync = true;
	ReplayAllStateToCmd();
}

void ProxyD3D11Device9::FlushOffscreenCmdIfDirty()
{
	if (m_savedMainCmd)
		ExitOffscreenIso();
	if (!m_offscreenDirty)
		return;
	if (m_offscreenCmd.CmdBytes() > 0u)
		m_presenter.ExecuteOffscreenCmdSync(m_offscreenCmd, m_mainColor ? m_mainColor->Rtv() : nullptr);
	m_offscreenCmd.Reset(0u);
	m_offscreenDirty = false;
}

void ProxyD3D11Device9::AbortOffscreenIsoToMain()
{
	if (!m_savedMainCmd)
		return;
	if (m_curRT && m_curRT != m_mainColor) {
		m_curRT->m_noOffscreenIso = true;
		if (m_curRT->OwnerTex()) m_curRT->OwnerTex()->m_noOffscreenIso = true;
	}
	m_curCmd       = m_savedMainCmd;
	m_savedMainCmd = nullptr;
	FlushRetainedIfPending();
	if (m_curCmd && m_curCmd->CmdBytes() > 0u && m_curSlot >= 0) {
		SyncHeldDeviceRefs();
		m_presenter.BeginSubmitSlotWithSync(
			m_curSlot, m_mainColor ? m_mainColor->Rtv() : nullptr, &m_deferQueue,
			m_frameId.load(std::memory_order_relaxed), false,
			[](void *, ID3D11Device *, ID3D11DeviceContext *) {}, nullptr);
		m_curCmd = &m_presenter.AcquireWriteSlot(m_curSlot);
		m_suppressReplayThisFrame = true;
		m_presenter.WaitSyncDone();
	}
	if (m_offscreenCmd.CmdBytes() > 0u)
		m_presenter.ExecuteOffscreenCmdSync(m_offscreenCmd, m_mainColor ? m_mainColor->Rtv() : nullptr);
	m_offscreenCmd.Reset(0u);
	m_offscreenDirty = false;
	EmitTargets();
	m_needPodSync = true;
	ReplayAllStateToCmd();
}

void ProxyD3D11Device9::CheckOffscreenDrawHazard(bool usesVb, bool usesIb)
{
	if (!m_savedMainCmd)
		return;
	const uint64_t fid = m_frameId.load(std::memory_order_relaxed);
	if (m_curDS && (m_curDS->m_mainCmdWriteFrame == fid || (m_curDS->OwnerTex() && m_curDS->OwnerTex()->m_mainCmdWriteFrame == fid))) {
		AbortOffscreenIsoToMain();
		return;
	}
	const void *const tex2dVt = D11Texture9::StaticVtbl();
	for (int i = 0; i < 8; ++i) {
		if (!m_tex[i]) continue;
		if (tex2dVt && *reinterpret_cast<const void * const *>(m_tex[i]) == tex2dVt) {
			if (static_cast<D11Texture9 *>(m_tex[i])->m_mainCmdWriteFrame == fid) {
				AbortOffscreenIsoToMain();
				return;
			}
		}
	}
	if (usesVb) {
		for (int i = 0; i < 4; ++i) {
			if (m_vb[i] && m_vb[i]->m_mainCmdWriteFrame == fid) {
				AbortOffscreenIsoToMain();
				return;
			}
		}
	}
	if (usesIb && m_ib && m_ib->m_mainCmdWriteFrame == fid)
		AbortOffscreenIsoToMain();
}

bool ProxyD3D11Device9::CheckOffscreenStretchRect(D11Surface9 *src, D11Surface9 *dst, FrameCmdBuffer *&outCmd)
{
	const uint64_t fid = m_frameId.load(std::memory_order_relaxed);
	if (src == m_mainColor) {
		m_mainColorCopied = true;
		if (m_savedMainCmd)
			AbortOffscreenIsoToMain();
		outCmd = &Cmd();
		return false;
	}
	if (!m_savedMainCmd && m_offscreenDirty && src && src->m_offCmdWriteFrame == fid && dst != m_mainColor) {
		if (dst) {
			dst->MarkGpuWritten();
			dst->m_offCmdWriteFrame = fid;
		}
		outCmd = &m_offscreenCmd;
		return true;
	}
	if (m_savedMainCmd && src &&
	    (src->m_mainCmdWriteFrame == fid || (src->OwnerTex() && src->OwnerTex()->m_mainCmdWriteFrame == fid))) {
		AbortOffscreenIsoToMain();
	}
	outCmd = &Cmd();
	return false;
}

bool ProxyD3D11Device9::TryReadbackFromOffscreenIso(D11Surface9 *surf, uint32_t w, uint32_t h,
                                                    uint32_t rbPitch, uint8_t *rbDst, bool &outOk)
{
	const uint64_t fid = m_frameId.load(std::memory_order_relaxed);
	if (!surf || surf == m_mainColor || surf->m_offCmdWriteFrame != fid)
		return false;
	if (!m_savedMainCmd && !m_offscreenDirty)
		return false;
	struct OffRbCtx {
		D3D11Presenter  *pres;
		ID3D11Texture2D *tex;
		uint32_t         subres, w, h, dstPitch;
		uint8_t         *dst;
		bool             ok;
	} rctx{ &m_presenter, surf->D3DTex(), surf->Subresource(), w, h, rbPitch, rbDst, false };
	m_presenter.ExecuteOffscreenCmdSync(
		m_offscreenCmd, m_mainColor ? m_mainColor->Rtv() : nullptr,
		[](void *u, ID3D11Device *dev, ID3D11DeviceContext *dctx) {
			auto *c = static_cast<OffRbCtx *>(u);
			c->ok = c->pres->ExecuteReadbackNow(dev, dctx, c->tex, c->subres, c->w, c->h, c->dst, c->dstPitch);
		}, &rctx);
	m_offscreenCmd.Reset(0x80000000u | (++m_offscreenSeq));
	m_offscreenDirty = false;
	if (m_savedMainCmd) {
		EmitTargets();
		m_needPodSync = true;
		ReplayAllStateToCmd();
	}
	outOk = rctx.ok;
	return true;
}

namespace {

bool HasCmdFlag(const char *cmd, const char *flag)
{
	if (!cmd || !flag || !flag[0]) return false;
	const size_t flen = strlen(flag);
	for (const char *p = cmd; *p; ++p) {
		if (_strnicmp(p, flag, flen) != 0) continue;
		const bool leftOk  = (p == cmd || p[-1] == ' ' || p[-1] == '\t' || p[-1] == '"');
		const char next    = p[flen];
		const bool rightOk = (next == '\0' || next == ' ' || next == '\t' || next == '"' || next == '=');
		if (leftOk && rightOk) return true;
	}
	return false;
}

} // namespace

void ProxyD3D11Device9::PlaceUserWindow()
{
	if (!m_hwnd || !IsWindow(m_hwnd) || IsIconic(m_hwnd))
		return;

	RECT cr{};
	const bool gotCr = GetClientRect(m_hwnd, &cr) != FALSE;
	const UINT curW  = gotCr ? static_cast<UINT>((std::max)(0L, cr.right - cr.left)) : 0u;
	const UINT curH  = gotCr ? static_cast<UINT>((std::max)(0L, cr.bottom - cr.top)) : 0u;
	const bool collapsed = (curW < 64u || curH < 64u);

	if (!m_userWindowed) {
		// Rescue non-minimized 0x0 collapsed startup/borderless windows (e.g. Arizona -window / -old_window).
		if (!collapsed) return;
		ApplyWindowModeForPP(m_pp);
		if (GetClientRect(m_hwnd, &cr) && (cr.right - cr.left) >= 64 && (cr.bottom - cr.top) >= 64)
			m_presenter.ResizeSwapChain(static_cast<UINT>(cr.right - cr.left), static_cast<UINT>(cr.bottom - cr.top));
		return;
	}

	const UINT clientW = (m_userWinW >= 320u) ? m_userWinW : (std::max)(640u, m_pp.BackBufferWidth);
	const UINT clientH = (m_userWinH >= 240u) ? m_userWinH : (std::max)(480u, m_pp.BackBufferHeight);
	if (m_userWindowPlaced && !collapsed && (GetWindowLongA(m_hwnd, GWL_STYLE) & WS_THICKFRAME) == 0 &&
	    curW == clientW && curH == clientH) {
		return; // Already placed cleanly; keep the user's dragged position.
	}

	MONITORINFO mi{ sizeof(mi) };
	if (!GetMonitorInfoA(MonitorFromWindow(m_hwnd, MONITOR_DEFAULTTONEAREST), &mi))
		return;
	LONG style         = static_cast<LONG>(WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_VISIBLE | WS_CLIPSIBLINGS);
	const LONG exStyle = (GetWindowLongA(m_hwnd, GWL_EXSTYLE) & ~(WS_EX_TOPMOST | WS_EX_TOOLWINDOW)) | WS_EX_APPWINDOW;
	RECT wr{ 0, 0, static_cast<LONG>(clientW), static_cast<LONG>(clientH) };
	AdjustWindowRectEx(&wr, static_cast<DWORD>(style), FALSE, static_cast<DWORD>(exStyle));
	int ww = wr.right - wr.left;
	int wh = wr.bottom - wr.top;
	const int workW = mi.rcWork.right - mi.rcWork.left;
	const int workH = mi.rcWork.bottom - mi.rcWork.top;
	const bool framed = (ww <= workW && wh <= workH);
	int wx = mi.rcWork.left + (workW - ww) / 2;
	int wy = mi.rcWork.top  + (workH - wh) / 2;
	if (!framed) {
		style = static_cast<LONG>(WS_POPUP | WS_SYSMENU | WS_MINIMIZEBOX | WS_VISIBLE | WS_CLIPSIBLINGS);
		ww = static_cast<int>(clientW);
		wh = static_cast<int>(clientH);
		wx = mi.rcMonitor.left;
		wy = mi.rcMonitor.top;
	}
	SetWindowLongA(m_hwnd, GWL_STYLE, style);
	SetWindowLongA(m_hwnd, GWL_EXSTYLE, exStyle);
	SetWindowPos(m_hwnd, HWND_NOTOPMOST, wx, wy, ww, wh, SWP_FRAMECHANGED | SWP_SHOWWINDOW);
	m_userWindowPlaced = true;
	ClipCursor(nullptr);
	m_presenter.ResizeSwapChain(clientW, clientH);
	LogInfo("DisplayMode: windowed %ux%u (%s)", clientW, clientH, framed ? "framed" : "frameless");
}

void ProxyD3D11Device9::ApplyWindowModeForPP(const D3DPRESENT_PARAMETERS &pp)
{
	if (!m_hwnd || !IsWindow(m_hwnd))
		return;
	if (IsIconic(m_hwnd)) ShowWindow(m_hwnd, SW_RESTORE);
	HMONITOR hMon = MonitorFromWindow(m_hwnd, MONITOR_DEFAULTTONEAREST);
	MONITORINFOEXA mi{};
	mi.cbSize = sizeof(mi);
	RECT monRc{ 0, 0, GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN) };
	RECT workRc = monRc;
	char devName[32] = {};
	if (hMon && GetMonitorInfoA(hMon, reinterpret_cast<LPMONITORINFO>(&mi))) {
		monRc  = mi.rcMonitor;
		workRc = mi.rcWork;
		memcpy(devName, mi.szDevice, sizeof(devName) - 1);
	}
	UINT monW        = static_cast<UINT>((std::max)(64L, monRc.right - monRc.left));
	UINT monH        = static_cast<UINT>((std::max)(64L, monRc.bottom - monRc.top));
	const UINT baseW = (pp.BackBufferWidth  >= 64u) ? pp.BackBufferWidth  : monW;
	const UINT baseH = (pp.BackBufferHeight >= 64u) ? pp.BackBufferHeight : monH;

	const char *cmdLine          = GetCommandLineA();
	const bool hasOldWindow      = HasCmdFlag(cmdLine, "-old_window");
	const bool hasBorderlessFlag = HasCmdFlag(cmdLine, "-window");
	const bool extWindowed       = (pp.Windowed != FALSE) || hasOldWindow || hasBorderlessFlag;
	const bool wasWindowed       = m_hasInitWindowMode ? m_wasWindowedPP : extWindowed;
	const bool enterWindowed     = m_hasInitWindowMode && !wasWindowed && extWindowed;
	m_hasInitWindowMode          = true;
	m_wasWindowedPP              = extWindowed;
	m_extWindowed                = extWindowed;

	if (!extWindowed) {
		m_userWindowed     = false;
		m_userWindowPlaced = false;
	} else if (enterWindowed) {
		m_userWindowed     = true;
		m_userWindowPlaced = false;
	}
	// Borderless windowed startup (-window on Arizona, or full-monitor wmode.asi/crashes.asi without -old_window)
	// must stay frameless WS_POPUP rather than injecting WS_CAPTION (which overflows 1936x1119 off-screen).
	const bool startupBorderlessWin = extWindowed && !m_userWindowed && !hasOldWindow &&
	                                  (hasBorderlessFlag || (baseW >= monW && baseH >= monH));
	// Allow /mc fse and classic fullscreen Alt+Tab minimize on full-monitor borderless startup (Arizona/crashes.asi
	// forcing pp.Windowed=TRUE) while still protecting real framed windows (-old_window / Alt+Enter / smaller windows).
	const bool realWindowed = m_userWindowed || hasOldWindow || (extWindowed && !startupBorderlessWin);
	m_presenter.SetUserWindowed(realWindowed);
	if (m_userWindowed) {
		if (enterWindowed || (baseW >= 320u && baseH >= 240u)) {
			m_userWinW = baseW;
			m_userWinH = baseH;
		}
		PostMessageA(m_hwnd, kMsgDeferUserWindow, 0, 0);
	}

	const bool borderless = (!extWindowed) || (g_cfg.borderless && !m_userWindowed) || startupBorderlessWin;
	// Radmir clientside.dll owns its borderless window lifecycle and boots unfocused; do not auto-minimize it.
	const bool radmirBorderless = extWindowed && (GetModuleHandleA("clientside.dll") != nullptr);
	m_fullscreenEmulated = (!realWindowed) && !g_cfg.borderless &&
	                       (!hasBorderlessFlag || g_cfg.exclusiveFullscreen) && !radmirBorderless;
	if (m_pp.Windowed != FALSE || extWindowed || m_userWindowed)
		ResetGammaRampToIdentity();

	const bool winFocused = !IsIconic(m_hwnd) && (GetForegroundWindow() == m_hwnd || m_frameId == 0u);
	if (m_fullscreenEmulated && !g_cfg.exclusiveFullscreen && (baseW != monW || baseH != monH)) {
		memcpy(m_dispDevice, devName, sizeof(m_dispDevice));
		m_dispW = baseW;
		m_dispH = baseH;
		if (winFocused) {
			DEVMODEA dm{};
			dm.dmSize       = sizeof(dm);
			dm.dmFields     = DM_PELSWIDTH | DM_PELSHEIGHT | DM_BITSPERPEL;
			dm.dmPelsWidth  = baseW;
			dm.dmPelsHeight = baseH;
			dm.dmBitsPerPel = 32;
			const char *targetDev = devName[0] ? devName : nullptr;
			if (ChangeDisplaySettingsExA(targetDev, &dm, nullptr, CDS_FULLSCREEN, nullptr) == DISP_CHANGE_SUCCESSFUL) {
				m_displayModeChanged = true;
				if (hMon && GetMonitorInfoA(hMon, reinterpret_cast<LPMONITORINFO>(&mi)))
					monRc = mi.rcMonitor;
				else
					monRc = RECT{ 0, 0, static_cast<LONG>(baseW), static_cast<LONG>(baseH) };
				monW = static_cast<UINT>((std::max)(64L, monRc.right - monRc.left));
				monH = static_cast<UINT>((std::max)(64L, monRc.bottom - monRc.top));
				LogInfo("DisplayMode: switched to %ux%u (CDS_FULLSCREEN)", monW, monH);
			}
		} else {
			m_displayModeChanged = true;
		}
	} else if (!m_fullscreenEmulated && m_displayModeChanged) {
		RestoreDisplayModeIfNeeded();
		if (hMon && GetMonitorInfoA(hMon, reinterpret_cast<LPMONITORINFO>(&mi))) {
			monRc  = mi.rcMonitor;
			workRc = mi.rcWork;
			monW   = static_cast<UINT>((std::max)(64L, monRc.right - monRc.left));
			monH   = static_cast<UINT>((std::max)(64L, monRc.bottom - monRc.top));
		}
	}

	LONG style   = GetWindowLongA(m_hwnd, GWL_STYLE);
	LONG exStyle = GetWindowLongA(m_hwnd, GWL_EXSTYLE);
	if (borderless) {
		style &= ~(WS_CAPTION | WS_THICKFRAME | WS_MAXIMIZEBOX | WS_SYSMENU);
		style |= WS_POPUP | WS_MINIMIZEBOX | WS_VISIBLE;
		exStyle = (exStyle & ~(WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_DLGMODALFRAME | WS_EX_WINDOWEDGE | WS_EX_CLIENTEDGE | WS_EX_STATICEDGE)) | WS_EX_APPWINDOW;
		SetWindowLongA(m_hwnd, GWL_STYLE, style);
		SetWindowLongA(m_hwnd, GWL_EXSTYLE, exStyle);
		if (!IsIconic(m_hwnd)) {
			SetWindowPos(m_hwnd, HWND_NOTOPMOST, monRc.left, monRc.top,
			             static_cast<int>(monW), static_cast<int>(monH),
			             winFocused ? (SWP_FRAMECHANGED | SWP_SHOWWINDOW) : (SWP_FRAMECHANGED | SWP_NOACTIVATE));
		}
	} else if (!m_userWindowed) {
		// Preserve launcher/mod-owned windowed styles when already sized; only rescue unsized 0x0 HWNDs.
		RECT curCr{};
		const bool hasValidClient = GetClientRect(m_hwnd, &curCr) &&
		                            (curCr.right - curCr.left) >= 64 && (curCr.bottom - curCr.top) >= 64;
		if (!hasValidClient) {
			LONG winStyle = static_cast<LONG>(WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_VISIBLE | WS_CLIPSIBLINGS);
			exStyle &= ~WS_EX_TOPMOST;
			RECT wr{ 0, 0, static_cast<LONG>(baseW), static_cast<LONG>(baseH) };
			AdjustWindowRectEx(&wr, static_cast<DWORD>(winStyle), FALSE, static_cast<DWORD>(exStyle));
			int ww = wr.right - wr.left;
			int wh = wr.bottom - wr.top;
			const int workW = workRc.right - workRc.left;
			const int workH = workRc.bottom - workRc.top;
			int wx = workRc.left + (workW - ww) / 2;
			int wy = workRc.top  + (workH - wh) / 2;
			if (ww > workW || wh > workH) {
				winStyle = static_cast<LONG>(WS_POPUP | WS_SYSMENU | WS_MINIMIZEBOX | WS_VISIBLE | WS_CLIPSIBLINGS);
				ww = static_cast<int>(baseW);
				wh = static_cast<int>(baseH);
				wx = monRc.left;
				wy = monRc.top;
			}
			SetWindowLongA(m_hwnd, GWL_STYLE, winStyle);
			SetWindowLongA(m_hwnd, GWL_EXSTYLE, exStyle);
			SetWindowPos(m_hwnd, HWND_NOTOPMOST, wx, wy, ww, wh, SWP_FRAMECHANGED | SWP_SHOWWINDOW);
		}
	}
	if (!IsWindowVisible(m_hwnd) && !IsIconic(m_hwnd)) ShowWindow(m_hwnd, SW_SHOW);
}

void ProxyD3D11Device9::EnsureTaskbarTab(HWND hwnd, const char *reason, bool logDiag)
{
	if (!hwnd || !IsWindow(hwnd)) return;
	const LONG st   = GetWindowLongA(hwnd, GWL_STYLE);
	const LONG exSt = GetWindowLongA(hwnd, GWL_EXSTYLE);
	if ((exSt & WS_EX_APPWINDOW) == 0 || (exSt & WS_EX_TOOLWINDOW) != 0)
		SetWindowLongA(hwnd, GWL_EXSTYLE, (exSt & ~WS_EX_TOOLWINDOW) | WS_EX_APPWINDOW);
	// Run ITaskbarList::AddTab on a tiny 1-shot STA worker so we NEVER initialize/change COM apartment
	// or pump re-entrant STA messages inside GTA's main thread / WndProc (protects CEF & Radmir).
	static std::atomic<bool> s_tabBusy{ false };
	if (!s_tabBusy.exchange(true, std::memory_order_acq_rel)) {
		HANDLE hTh = CreateThread(nullptr, 65536u, [](LPVOID p) -> DWORD {
			HWND target = reinterpret_cast<HWND>(p);
			static const CLSID kClsidTaskbarList = { 0x56FDF344u, 0xFD6Du, 0x11D0u, { 0x95u, 0x8Au, 0x00u, 0x60u, 0x97u, 0xC9u, 0xA0u, 0x90u } };
			static const IID   kIidTaskbarList   = { 0x56FDF342u, 0xFD6Du, 0x11D0u, { 0x95u, 0x8Au, 0x00u, 0x60u, 0x97u, 0xC9u, 0xA0u, 0x90u } };
			using CoCreateFn = HRESULT(WINAPI *)(REFCLSID, LPUNKNOWN, DWORD, REFIID, LPVOID *);
			using CoInitFn   = HRESULT(WINAPI *)(LPVOID, DWORD);
			using CoUninitFn = void(WINAPI *)();
			if (HMODULE hOle = LoadLibraryA("ole32.dll")) {
				auto pInit   = reinterpret_cast<CoInitFn>(GetProcAddress(hOle, "CoInitializeEx"));
				auto pUninit = reinterpret_cast<CoUninitFn>(GetProcAddress(hOle, "CoUninitialize"));
				auto pCreate = reinterpret_cast<CoCreateFn>(GetProcAddress(hOle, "CoCreateInstance"));
				if (pInit && pCreate) {
					const HRESULT hrInit = pInit(nullptr, COINIT_APARTMENTTHREADED);
					if (SUCCEEDED(hrInit)) {
						ITaskbarList *tb = nullptr;
						if (SUCCEEDED(pCreate(kClsidTaskbarList, nullptr, CLSCTX_INPROC_SERVER, kIidTaskbarList, reinterpret_cast<void **>(&tb))) && tb) {
							if (SUCCEEDED(tb->HrInit()) && IsWindow(target)) tb->AddTab(target);
							tb->Release();
						}
						if (pUninit) pUninit();
					}
				}
				FreeLibrary(hOle);
			}
			s_tabBusy.store(false, std::memory_order_release);
			return 0;
		}, reinterpret_cast<LPVOID>(hwnd), 0u, nullptr);
		if (hTh) CloseHandle(hTh);
		else     s_tabBusy.store(false, std::memory_order_release);
	}
	if (logDiag) {
		static uint32_t s_logCnt = 0u;
		if (s_logCnt < 12u) {
			++s_logCnt;
			LogInfo("WindowTaskbar[%s]: hwnd=%p st=0x%08lX ex=0x%08lX vis=%d iconic=%d owner=%p bdl=%d fsEmu=%d fse=%d",
			        reason ? reason : "-", hwnd, static_cast<unsigned long>(st), static_cast<unsigned long>(exSt),
			        IsWindowVisible(hwnd) ? 1 : 0, IsIconic(hwnd) ? 1 : 0, GetWindow(hwnd, GW_OWNER),
			        g_cfg.borderless ? 1 : 0, m_fullscreenEmulated ? 1 : 0, m_presenter.IsExclusiveFullscreen() ? 1 : 0);
		}
	}
}

HRESULT STDMETHODCALLTYPE ProxyD3D11Device9::GetFrontBufferData(UINT, IDirect3DSurface9 *dst)
{
	if (!dst || !m_mainColor) return D3DERR_INVALIDCALL;
	auto *d = static_cast<D11Surface9 *>(dst);
	if (d->Desc().Pool != D3DPOOL_SYSTEMMEM && d->Desc().Pool != D3DPOOL_SCRATCH) return D3DERR_INVALIDCALL;
	ApiLockGuard lock(&m_apiLock);
	if (!ReadbackSurfaceToCpu(m_mainColor, "GetFrontBuf", true)) return E_FAIL;
	d->EnsureCpuBuf();
	uint32_t dstOffX = 0u, dstOffY = 0u;
	if (m_hwnd && (d->Desc().Width > m_mainColor->Desc().Width || d->Desc().Height > m_mainColor->Desc().Height)) {
		POINT pt{ 0, 0 };
		if (ClientToScreen(m_hwnd, &pt) && pt.x >= 0 && pt.y >= 0) {
			if (static_cast<uint32_t>(pt.x) < d->Desc().Width)  dstOffX = static_cast<uint32_t>(pt.x);
			if (static_cast<uint32_t>(pt.y) < d->Desc().Height) dstOffY = static_cast<uint32_t>(pt.y);
		}
	}
	const uint32_t copyW = (std::min)(m_mainColor->Desc().Width, d->Desc().Width - dstOffX);
	const uint32_t copyH = (std::min)(m_mainColor->Desc().Height, d->Desc().Height - dstOffY);
	const uint32_t row   = (std::min)(copyW * 4u, static_cast<uint32_t>(m_mainColor->CpuPitch()));
	const uint32_t dstRowCap = static_cast<uint32_t>(d->CpuPitch()) - (std::min)(dstOffX * 4u, static_cast<uint32_t>(d->CpuPitch()));
	const uint32_t copyRow = (std::min)(row, dstRowCap);
	for (uint32_t y = 0; y < copyH; ++y)
		memcpy(d->CpuBuf().data() + static_cast<size_t>(dstOffY + y) * d->CpuPitch() + static_cast<size_t>(dstOffX) * 4u,
		       m_mainColor->CpuBuf().data() + static_cast<size_t>(y) * m_mainColor->CpuPitch(), copyRow);
	d->ClearGpuWritten();
	return D3D_OK;
}

ID3D11Texture2D *D3D11Presenter::ResolveMainReadbackTex(ID3D11Texture2D *fallbackTex, uint32_t w, uint32_t h) const
{
	if (ID3D11Texture2D *res = m_exec.LastResolvedMainTex()) {
		D3D11_TEXTURE2D_DESC td{};
		res->GetDesc(&td);
		if (td.Width == w && td.Height == h) return res;
	}
	return fallbackTex;
}

bool D3D11Presenter::ReadbackFrontBufferToCpu(ID3D11Texture2D *mainColorTex, uint32_t subres, uint32_t w, uint32_t h,
                                              uint8_t *dst, uint32_t dstPitch)
{
	if (!mainColorTex || !dst || w == 0 || h == 0) return false;
	struct FbCtx {
		D3D11Presenter  *self;
		ID3D11Texture2D *mainTex;
		uint32_t         subres, w, h, dstPitch;
		uint8_t         *dst;
		bool             ok;
	} ctx{ this, mainColorTex, subres, w, h, dstPitch, dst, false };

	RunSyncOnRenderThread([](void *u, ID3D11Device *dev, ID3D11DeviceContext *dctx) {
		auto *c = static_cast<FbCtx *>(u);
		auto *self = c->self;
		ID3D11Texture2D *srcTex = c->mainTex;
		uint32_t srcSub = c->subres;
		if (self->m_lastPresentDirectBb) {
			if (self->m_replaySlot >= 0 && self->m_replayMainRtv) {
				self->m_exec.Execute(self->m_cmdBufs[self->m_replaySlot], true, nullptr,
				                     self->m_replayMainRtv, nullptr, nullptr, 1.0f, false, 1.0f, 0.0f);
				srcTex = self->ResolveMainReadbackTex(c->mainTex, c->w, c->h);
				if (srcTex != c->mainTex) srcSub = 0u;
			} else if (self->m_bbTex && self->m_swapW == c->w && self->m_swapH == c->h) {
				srcTex = self->m_bbTex;
				srcSub = 0u;
			}
		} else {
			srcTex = self->ResolveMainReadbackTex(c->mainTex, c->w, c->h);
			if (srcTex != c->mainTex) srcSub = 0u;
		}
		c->ok = self->ExecuteReadbackNow(dev, dctx, srcTex, srcSub, c->w, c->h, c->dst, c->dstPitch);
	}, &ctx, true);
	return ctx.ok;
}

bool ProxyD3D11Device9::ReadbackBufferToCpu(ID3D11Buffer *buf, uint32_t size, const uint64_t *pMainCmdWriteFrame,
                                            std::vector<uint8_t> &outCpu)
{
	outCpu.resize(size, 0u);
	if (!buf || size == 0u) return false;
	ApiLockGuard lock(&m_apiLock);
	const bool isSim = (__readfsdword(0x24u) == m_simThreadId);
	if (isSim) {
		DrainAsyncUploads();
		if (m_savedMainCmd || m_offscreenDirty) AbortOffscreenIsoToMain();
	}
	Diag().readbackCnt.fetch_add(1u, std::memory_order_relaxed);

	struct BufRbCtx {
		ID3D11Buffer *src;
		uint32_t      size;
		uint8_t      *dst;
		bool          ok;
	} rctx{ buf, size, outCpu.data(), false };

	auto doCopy = [](void *u, ID3D11Device *dev, ID3D11DeviceContext *dctx) {
		auto *c = static_cast<BufRbCtx *>(u);
		if (!dev || !dctx || !c->src || !c->dst || c->size == 0u) return;
		D3D11_BUFFER_DESC srcDesc{};
		c->src->GetDesc(&srcDesc);
		const uint32_t copyBytes = (std::min)(c->size, srcDesc.ByteWidth);
		if (copyBytes == 0u) return;
		// Match srcDesc.ByteWidth (16-byte rounded) and copy explicit [0..copyBytes) via CopySubresourceRegion:
		// D3D11 CopyResource silently NO-OPs when staging ByteWidth != src ByteWidth, returning VRAM garbage!
		D3D11_BUFFER_DESC bd{};
		bd.ByteWidth      = (copyBytes + 15u) & ~15u;
		bd.Usage          = D3D11_USAGE_STAGING;
		bd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
		ID3D11Buffer *stg = nullptr;
		if (FAILED(dev->CreateBuffer(&bd, nullptr, &stg)) || !stg) return;
		D3D11_BOX srcBox{ 0u, 0u, 0u, copyBytes, 1u, 1u };
		dctx->CopySubresourceRegion(stg, 0u, 0u, 0u, 0u, c->src, 0u, &srcBox);
		D3D11_MAPPED_SUBRESOURCE ms{};
		if (SUCCEEDED(dctx->Map(stg, 0, D3D11_MAP_READ, 0, &ms)) && ms.pData) {
			memcpy(c->dst, ms.pData, copyBytes);
			dctx->Unmap(stg, 0);
			c->ok = true;
		}
		stg->Release();
	};

	const uint64_t curFrame = m_frameId.load(std::memory_order_relaxed);
	const uint64_t writeFrm = pMainCmdWriteFrame ? *pMainCmdWriteFrame : curFrame;
	const bool needFlush = isSim && !m_savedMainCmd && (writeFrm == curFrame) &&
	                       m_curCmd && m_curCmd->CmdBytes() > 0u && m_curSlot >= 0;
	if (needFlush) {
		const bool canPreserve = !m_mainColorDirtyThisFrame && !m_emittedRetainedThisFrame;
		SyncHeldDeviceRefs();
		m_presenter.BeginSubmitSlotWithSync(
			m_curSlot, m_mainColor ? m_mainColor->Rtv() : nullptr, &m_deferQueue,
			curFrame, canPreserve, doCopy, &rctx);
		m_curCmd = &m_presenter.AcquireWriteSlot(m_curSlot);
		EmitTargets();
		ReplayAllStateToCmd();
		if (!canPreserve) m_suppressReplayThisFrame = true;
		m_presenter.WaitSyncDone();
	} else {
		m_presenter.RunSyncOnRenderThread(doCopy, &rctx, true);
	}
	return rctx.ok;
}

bool ProxyD3D11Device9::TryRenameTexForMidFrameOverwrite(D11Surface9 *owner, ID3D11Texture2D *&tex, uint32_t subres,
                                                         uint32_t x, uint32_t y, uint32_t w, uint32_t h)
{
	ApiLockGuard lock(&m_apiLock);
	if (!owner || !owner->OwnerTex() || !m_curCmd || m_savedMainCmd || subres != 0u) return false;
	D11Texture9 *const t = owner->OwnerTex();
	if (t->D3DTex() != tex || !t->IsPoolable() || t->IsDepth() || t->ValidMipCount() != 1u ||
	    (t->Usage() & D3DUSAGE_RENDERTARGET) != 0u || owner->Rtv() != nullptr || owner->Dsv() != nullptr)
		return false;
	ID3D11Device *const d3dDev = m_presenter.Device();
	if (!d3dDev) return false;
	const Tex2DPoolKey pk{ t->Width(), t->Height(), t->Levels(), t->DxgiTexFmt(), t->DxgiSrvFmt(),
	                       t->BindFlags(), t->MiscFlags(), t->HasSrvMip0() };
	ID3D11Texture2D *newTex = nullptr;
	ID3D11ShaderResourceView *newSrv = nullptr, *newSrvMip0 = nullptr;
	if (!AcquirePooledTex(pk, newTex, newSrv, newSrvMip0)) {
		D3D11_TEXTURE2D_DESC td{};
		td.Width = pk.w; td.Height = pk.h; td.MipLevels = pk.mips; td.ArraySize = 1u; td.Format = pk.texFmt;
		td.SampleDesc = { 1u, 0u }; td.Usage = D3D11_USAGE_DEFAULT; td.BindFlags = pk.bindFlags; td.MiscFlags = pk.miscFlags;
		if (FAILED(d3dDev->CreateTexture2D(&td, nullptr, &newTex)) || !newTex) return false;
		D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
		sd.Format = pk.srvFmt; sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D; sd.Texture2D.MipLevels = pk.mips;
		if (FAILED(d3dDev->CreateShaderResourceView(newTex, &sd, &newSrv)) || !newSrv) { newTex->Release(); return false; }
		if (pk.hasMip0) {
			sd.Texture2D.MipLevels = 1u;
			if (FAILED(d3dDev->CreateShaderResourceView(newTex, &sd, &newSrvMip0)) || !newSrvMip0) {
				newSrv->Release(); newTex->Release(); return false;
			}
		}
	}
	ID3D11Texture2D *oldTex = nullptr;
	ID3D11ShaderResourceView *oldSrv = nullptr, *oldSrvMip0 = nullptr;
	t->SwapBacking(newTex, newSrv, newSrvMip0, oldTex, oldSrv, oldSrvMip0);
	auto relUnk = [](void *p) { static_cast<IUnknown *>(p)->Release(); };
	auto &cmd = Cmd();
	if (oldTex)     { oldTex->AddRef();     cmd.RetainCustom(oldTex, relUnk); }
	if (oldSrv)     { oldSrv->AddRef();     cmd.RetainCustom(oldSrv, relUnk); }
	if (oldSrvMip0) { oldSrvMip0->AddRef(); cmd.RetainCustom(oldSrvMip0, relUnk); }
	if (!(x == 0u && y == 0u && w == owner->Desc().Width && h == owner->Desc().Height) && oldTex) {
		CmdStretchRect sr{};
		sr.srcTex = oldTex; sr.srcSrv = oldSrv; sr.srcSubres = 0u; sr.srcW = pk.w; sr.srcH = pk.h;
		sr.dstTex = newTex; sr.dstSubres = 0u; sr.dstW = pk.w; sr.dstH = pk.h;
		cmd.Emit(CmdOp::StretchRect, sr);
	}
	RecyclePooledTex(pk, oldTex, oldSrv, oldSrvMip0);
	t->m_noArrayPool = true;
	t->m_lastRetainFrame = 0u;
	ID3D11ShaderResourceView *const curSrv = t->Srv();
	for (uint32_t s = 0u; s < 8u; ++s) {
		if (m_tex[s] == t) cmd.Emit(CmdOp::SetTexture, CmdSetTexture{ s, curSrv, newTex, 0u });
	}
	tex = newTex;
	return true;
}

} // namespace mc::gfx
