// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "overlay_model.h"
#include "../core/config.h"
#include "../core/log.h"
#include "../core/telemetry.h"

#include <algorithm>
#include <atomic>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace mc::ui {

namespace {

static constexpr SettingDescriptor kSettings[kSettingCount] = {
	// 0: HUD (first setting at the top, ON by default)
	{
		SettingId::HudEnabled,
		ControlKind::Toggle,
		"ИНТЕРФЕЙС", "INTERFACE", "界面",
		"HUD телеметрии", "Telemetry HUD", "性能监控 HUD",
		"HUD телеметрии", "Telemetry HUD", "性能监控 HUD",
		"Строка внизу экрана: FPS, время кадра, тики мира (SIM) и педа (PED), CPU/GPU и память (VA). По умолчанию включена.",
		"Bottom strip with FPS, frame time, world (SIM) and ped (PED) ticks, CPU/GPU and free VA memory. Enabled by default.",
		"屏幕底部状态栏：显示 FPS、帧时间、世界 (SIM) 与角色 (PED) 频率、CPU/GPU 耗时及可用内存 (VA)。默认开启。",
		"/mc hud", "/mc hud", "/mc hud",
		0u, 1u, 1u
	},
	// 1: Max FPS
	{
		SettingId::MaxFps,
		ControlKind::SliderInt,
		"ПРОИЗВОДИТЕЛЬНОСТЬ И ФИЗИКА", "PERFORMANCE & PHYSICS", "性能与物理",
		"Лимит FPS", "FPS Limit", "帧率上限 (FPS)",
		"Лимит FPS", "FPS Limit", "帧率上限",
		"Ограничение кадров рендера. 0 (∞) убирает лимит для минимальной задержки. Двигай полосу или кликни по числу справа и впиши своё.",
		"Caps render FPS. 0 (∞) removes the limit for lowest latency. Drag the bar or click the box on the right to type a number.",
		"限制渲染帧率。设为 0 (∞) 可解除上限获得最低延迟。拖动滑块或点击右侧数字框直接输入数值。",
		"0 или 10-10000  |  /mc fps", "0 or 10-10000  |  /mc fps", "0 或 10-10000  |  /mc fps",
		10u, 10000u, 10u
	},
	// 2: Sim Hz
	{
		SettingId::SimHz,
		ControlKind::SliderInt,
		nullptr, nullptr, nullptr,
		"Тикрейт мира (Sim Hz)", "World Tickrate (Sim Hz)", "世界刷新率 (Sim Hz)",
		"Тикрейт мира", "World Tickrate", "世界刷新率",
		"Частота логики и физики мира GTA:SA. 100 Гц по умолчанию, для PvP и каптов лучше 60-100 Гц (ниже 60 замедляет анимации других игроков). 0 ставит 1:1 с FPS.",
		"GTA:SA world physics tickrate. 100 Hz default, 60-100 Hz is best for PvP (below 60 slows other players' animations). 0 locks 1:1 to FPS.",
		"GTA:SA 世界逻辑与物理频率。默认 100 Hz，PvP 建议 60-100 Hz（低于 60 会让其他玩家动作变慢）。0 表示与 FPS 1:1 同步。",
		"Дефолт: 100  |  0 или 20-1000  |  /mc tick", "Default: 100  |  0 or 20-1000  |  /mc tick", "默认: 100  |  0 或 20-1000  |  /mc tick",
		20u, 1000u, 5u
	},
	// 3: PedTick
	{
		SettingId::PedTickHz,
		ControlKind::SliderInt,
		nullptr, nullptr, nullptr,
		"Тикрейт педа (PedTick)", "Ped Tickrate (PedTick)", "角色物理率 (PedTick)",
		"Тикрейт педа", "Ped Tickrate", "角色物理率",
		"Отдельная физика твоего персонажа и авто: бег, прыжки, +C и управление. 100 Гц держит чёткий отклик, даже если мир просел или стоит низкий Sim Hz. 0 отключает.",
		"Separate physics rate for your character and car: running, jumping, +C and driving. 100 Hz keeps response crisp even at lower Sim Hz. 0 turns it off.",
		"独立的本地角色与载具物理频率：奔跑、跳跃、+C 射击与驾驶手感。100 Hz 可在低 Sim Hz 下保持跟手。0 为关闭。",
		"Дефолт: 100  |  0 или 20-1000  |  /mc pedtick", "Default: 100  |  0 or 20-1000  |  /mc pedtick", "默认: 100  |  0 或 20-1000  |  /mc pedtick",
		20u, 1000u, 10u
	},
	// 4: CameraInterp / True-3D Reprojection
	{
		SettingId::CameraInterp,
		ControlKind::Toggle,
		nullptr, nullptr, nullptr,
		"3D-репроекция (0ms камера)", "True-3D Reprojection", "3D 重投影 (0ms 视角)",
		"3D-репроекция", "True-3D Reprojection", "3D 重投影",
		"Вращает камеру напрямую с RawInput мыши без задержки и плавно дорисовывает авто и педов на GPU между тиками Sim Hz. Если выключить, картинка пойдёт 1:1 с Sim Hz.",
		"Rotates camera directly from RawInput with zero lag and interpolates cars and peds on GPU between Sim ticks. Turning off locks frames 1:1 to Sim Hz.",
		"通过鼠标 RawInput 零延迟旋转视角，并在 Sim 帧之间由 GPU 平滑插值车辆与人物。关闭后画面将与 Sim Hz 1:1 锁定。",
		"Лучше держать вкл  |  /mc cam", "Recommended: On  |  /mc cam", "建议开启  |  /mc cam",
		0u, 1u, 1u
	},
	// 5: HBAO+ Ambient Occlusion
	{
		SettingId::AmbientOcclusion,
		ControlKind::Segment3,
		"ЭКРАН И ГРАФИКА", "DISPLAY & GRAPHICS", "显示与画质",
		"Затенение (HBAO+)", "Ambient Occlusion", "环境光遮蔽 (HBAO+)",
		"Затенение HBAO+", "HBAO+ Occlusion", "HBAO+ 环境光遮蔽",
		"Объёмные тени в углах зданий, под авто и у бордюров (как NVIDIA Inspector AO). Среднее почти не ест FPS, высокое даёт более глубокие тени.",
		"Contact shadows in building corners, under cars and curbs (NVIDIA Inspector AO look). Medium is light on GPU, High adds deeper shading.",
		"建筑墙角、车底与路缘的立体接触阴影（类 NVIDIA Inspector AO 效果）。中等几乎不掉帧，高画质阴影更深。",
		"/mc ao <0|1|2>", "/mc ao <0|1|2>", "/mc ao <0|1|2>",
		0u, 2u, 1u
	},
	// 6: Exclusive Fullscreen
	{
		SettingId::ExclusiveFullscreen,
		ControlKind::Toggle,
		nullptr, nullptr, nullptr,
		"Exclusive Fullscreen (FSE)", "Exclusive Fullscreen (FSE)", "独占全屏 (FSE)",
		"Exclusive Fullscreen", "Exclusive Fullscreen", "独占全屏模式",
		"Полноэкранный режим DXGI в обход DWM Windows. Убирает лимит DWM и снижает задержку вывода кадра.",
		"True DXGI fullscreen bypassing Windows DWM. Removes DWM ceiling and lowers display latency.",
		"绕过 Windows DWM 合成器的原生 DXGI 独占全屏。可解除 DWM 帧率限制并降低显示延迟。",
		"/mc fse", "/mc fse", "/mc fse",
		0u, 1u, 1u
	},
	// 7: Language
	{
		SettingId::Language,
		ControlKind::Segment3,
		"СИСТЕМА", "SYSTEM", "系统",
		"Язык интерфейса", "Interface Language", "界面语言",
		"Язык", "Language", "界面语言",
		"Сразу меняет язык этого меню, сообщений в чате и комментариев в ModernCore.ini.",
		"Switches the language of this menu, chat messages and ModernCore.ini comments right away.",
		"立即切换本菜单、聊天提示和 ModernCore.ini 的界面语言（支持俄语、英语和简体中文）。",
		"/mc lang <ru|en|zh>", "/mc lang <ru|en|zh>", "/mc lang <ru|en|zh>",
		0u, 2u, 1u
	},
	// 8: Menu Hotkey
	{
		SettingId::MenuHotkey,
		ControlKind::Keybind,
		nullptr, nullptr, nullptr,
		"Клавиша меню", "Menu Hotkey", "菜单快捷键",
		"Клавиша открытия меню", "Menu Hotkey", "菜单快捷键",
		"Кликни по кнопке справа и нажми любую клавишу на клавиатуре (по умолчанию F12). ESC отменяет выбор.",
		"Click the button on the right and press any keyboard key to rebind (F12 by default). ESC cancels.",
		"点击右侧按钮后按下任意键盘按键即可绑定（默认 F12）。按 ESC 取消。",
		"", "", "",
		0u, 0u, 0u
	},
	// 9: Telemetry
	{
		SettingId::Telemetry,
		ControlKind::Toggle,
		nullptr, nullptr, nullptr,
		"Телеметрия", "Telemetry", "自动遥测",
		"Авто-телеметрия", "Auto Telemetry", "自动遥测诊断",
		"На сервер уходят исключительно логи производительности, FPS и краши, чтобы быстрее чинить баги. Никакие пароли, ники, IP и личные данные не собираются и не хранятся. Ручной /mc debug работает всегда.",
		"Only performance metrics, FPS and crash logs are sent to fix bugs faster. No passwords, nicknames, tokens or personal data are ever collected or stored. Manual /mc debug always works.",
		"仅发送性能、FPS 与崩溃日志以帮助更快修复问题。绝不收集或存储任何密码、昵称或个人隐私数据。手动 /mc debug 始终可用。",
		"Telemetry в ModernCore.ini", "Telemetry in ModernCore.ini", "ModernCore.ini 中的 Telemetry",
		0u, 1u, 1u
	},
	// 9: Reset defaults
	{
		SettingId::ResetDefaults,
		ControlKind::ActionReset,
		nullptr, nullptr, nullptr,
		"Сбросить настройки", "Reset Settings", "重置设置",
		"Сброс настроек", "Reset Settings", "重置默认设置",
		"Вернёт стандартные значения ModernCore: HUD вкл, FPS без лимита, Sim 100, PedTick 100, 3D-репроекция вкл.",
		"Restores ModernCore defaults: HUD on, unlimited FPS, Sim 100, PedTick 100, True-3D on.",
		"恢复 ModernCore 默认参数：开启 HUD、不限 FPS、Sim 100、PedTick 100、开启 3D 重投影。",
		"/mc reset", "/mc reset", "/mc reset",
		0u, 0u, 0u
	},
};

// Piecewise control points for ergonomic slider feel (common targets sit nicely spaced across the track).
struct SliderStop {
	float    t;
	uint32_t v;
};

static constexpr SliderStop kFpsStops[] = {
	{ 0.00f,    0u },
	{ 0.08f,   30u },
	{ 0.24f,  100u },
	{ 0.42f,  165u },
	{ 0.60f,  240u },
	{ 0.78f,  400u },
	{ 1.00f, 1000u },
};

static constexpr SliderStop kSimStops[] = {
	{ 0.00f,   0u },
	{ 0.09f,  20u },
	{ 0.28f,  60u },
	{ 0.50f, 100u },
	{ 0.70f, 165u },
	{ 0.86f, 250u },
	{ 1.00f, 500u },
};

static constexpr SliderStop kPedStops[] = {
	{ 0.00f,    0u },
	{ 0.09f,   20u },
	{ 0.26f,   60u },
	{ 0.46f,  100u },
	{ 0.66f,  240u },
	{ 0.84f,  500u },
	{ 1.00f, 1000u },
};

float MapValToStops(uint32_t val, const SliderStop *stops, size_t n)
{
	if (val == 0u) return 0.0f;
	if (val <= stops[1].v) return stops[1].t;
	if (val >= stops[n - 1].v) return 1.0f;
	for (size_t i = 1; i + 1 < n; ++i) {
		if (val <= stops[i + 1].v) {
			const float span = static_cast<float>(stops[i + 1].v - stops[i].v);
			const float f    = (span > 0.0f) ? (static_cast<float>(val - stops[i].v) / span) : 0.0f;
			return stops[i].t + f * (stops[i + 1].t - stops[i].t);
		}
	}
	return 1.0f;
}

uint32_t MapStopsToVal(float frac, const SliderStop *stops, size_t n, uint32_t step)
{
	if (frac < stops[1].t * 0.55f) return 0u;
	if (frac <= stops[1].t) return stops[1].v;
	if (frac >= 1.0f) return stops[n - 1].v;
	for (size_t i = 1; i + 1 < n; ++i) {
		if (frac <= stops[i + 1].t) {
			const float tSpan = stops[i + 1].t - stops[i].t;
			const float f     = (tSpan > 0.0f) ? ((frac - stops[i].t) / tSpan) : 0.0f;
			const float raw   = static_cast<float>(stops[i].v) + f * static_cast<float>(stops[i + 1].v - stops[i].v);
			uint32_t v = static_cast<uint32_t>(floorf(raw + 0.5f));
			// Soft-snap to common clean milestones when close (5px feel).
			const uint32_t q = (v >= 200u) ? (step * 2u) : step;
			if (q > 1u) {
				v = ((v + q / 2u) / q) * q;
			}
			if (v < stops[1].v) v = stops[1].v;
			if (v > stops[n - 1].v) v = stops[n - 1].v;
			return v;
		}
	}
	return stops[n - 1].v;
}

SRWLOCK           g_stateLock = SRWLOCK_INIT;
DrawerRenderState g_renderState{};

std::atomic<uint32_t> g_swapW{ 0u };
std::atomic<uint32_t> g_swapH{ 0u };

SRWLOCK  g_lblLock = SRWLOCK_INIT;
float    g_lblWidths[kSettingCount]{};
uint32_t g_lblSw = 0u;
uint32_t g_lblSh = 0u;

float Sc(float px, float scale)
{
	return floorf(px * scale + 0.5f);
}

} // namespace

float ComputeDrawerScale(uint32_t sw, uint32_t sh)
{
	if (sw == 0u || sh == 0u) return 1.0f;
	// Base design fits cleanly in ~740px tall at scale=1.0 (1080p), gracefully scales down on 720p/800x600.
	const float shScale = static_cast<float>(sh) / 920.0f;
	const float swScale = static_cast<float>(sw) / 1380.0f;
	float s = (shScale < swScale) ? shScale : swScale;
	if (s < 0.72f) s = 0.72f;
	if (s > 1.15f) s = 1.15f;
	// Guarantee vertical fit inside viewport with breathing room.
	const float maxFitScale = (static_cast<float>(sh) - 12.0f) / 920.0f;
	if (maxFitScale > 0.58f && s > maxFitScale)
		s = maxFitScale;
	return s;
}

void ComputeDrawerLayout(uint32_t sw, uint32_t sh, DrawerLayout &out, const float *labelWidths)
{
	out = DrawerLayout{};
	const float fsw = static_cast<float>(sw);
	const float fsh = static_cast<float>(sh);
	const float s   = ComputeDrawerScale(sw, sh);
	out.scale = s;
	out.padX  = Sc(26.0f, s);

	float panelW = Sc(520.0f, s);
	const float maxW = floorf(fsw * 0.48f);
	if (panelW > maxW && maxW >= 360.0f) panelW = maxW;
	if (panelW > fsw) panelW = fsw;
	const float panelX = floorf(fsw - panelW);

	out.panelRect  = { panelX, 0.0f, panelW, fsh };
	const float headerH = Sc(60.0f, s);
	out.headerRect = { panelX, 0.0f, panelW, headerH };
	out.footerRect = { panelX, fsh, panelW, 0.0f };

	const float innerX = panelX + out.padX;
	const float innerW = panelW - out.padX * 2.0f;
	const float infoSz = Sc(17.0f, s);
	const float ctrlColW = Sc(204.0f, s);

	// Bottom-anchored "Подпишись на автора" block with clean bottom margin (zero dividers, pure whitespace rhythm).
	const float socBtnH = Sc(36.0f, s);
	const float socGap  = Sc(8.0f, s);
	const float socHdrH = Sc(26.0f, s);
	const float socPadB = Sc(22.0f, s);
	const float socBlockH = socHdrH + socBtnH + socGap + socBtnH + socPadB;
	out.socialSecY = fsh - socBlockH;

	const float row1Y = out.socialSecY + socHdrH;
	const float colW  = floorf((innerW - socGap * 2.0f) / 3.0f);
	out.socialRect[0] = { innerX, row1Y, colW, socBtnH };
	out.socialRect[1] = { innerX + colW + socGap, row1Y, colW, socBtnH };
	out.socialRect[2] = { innerX + (colW + socGap) * 2.0f, row1Y, innerW - (colW + socGap) * 2.0f, socBtnH };
	out.socialRect[3] = { innerX, row1Y + socBtnH + socGap, innerW, socBtnH };

	float curY = headerH + Sc(8.0f, s);
	for (int32_t i = 0; i < kSettingCount; ++i) {
		const SettingDescriptor &d = kSettings[i];
		RowLayout &rl = out.rows[i];

		if (d.sectionRu != nullptr) {
			if (i > 0) curY += Sc(18.0f, s);
			rl.hasSectionBefore = true;
			rl.sectionY = curY;
			curY += Sc(24.0f, s);
		}

		float rowH = Sc(42.0f, s);
		if (d.kind == ControlKind::SliderInt)   rowH = Sc(58.0f, s);
		else if (d.kind == ControlKind::Segment3 || d.kind == ControlKind::Segment2) rowH = Sc(42.0f, s);
		else if (d.kind == ControlKind::ActionReset) {
			curY += Sc(12.0f, s);
			rowH = Sc(38.0f, s);
		}

		rl.rowRect = { panelX + Sc(10.0f, s), curY, panelW - Sc(20.0f, s), rowH };
		rl.labelX  = innerX;

		const float fallbackW = Sc(190.0f, s);
		const float lblW = (labelWidths && labelWidths[i] > 4.0f) ? labelWidths[i] : fallbackW;

		if (d.kind == ControlKind::Toggle || d.kind == ControlKind::Keybind) {
			rl.labelY = curY + Sc(11.0f, s);
			const float togW = Sc(136.0f, s);
			const float togH = Sc(28.0f, s);
			rl.toggleRect = {
				innerX + innerW - togW,
				curY + floorf((rowH - togH) * 0.5f),
				togW, togH
			};
			const float maxInfoX = rl.toggleRect.x - infoSz - Sc(10.0f, s);
			float ix = innerX + lblW + Sc(9.0f, s);
			if (ix > maxInfoX) ix = maxInfoX;
			rl.infoRect = { ix, curY + floorf((rowH - infoSz) * 0.5f), infoSz, infoSz };
		} else if (d.kind == ControlKind::SliderInt) {
			rl.labelY = curY + Sc(6.0f, s);
			const float inpW = Sc(74.0f, s);
			const float inpH = Sc(26.0f, s);
			rl.inputRect = {
				innerX + innerW - inpW,
				curY + Sc(4.0f, s),
				inpW, inpH
			};
			const float maxInfoX = rl.inputRect.x - infoSz - Sc(10.0f, s);
			float ix = innerX + lblW + Sc(9.0f, s);
			if (ix > maxInfoX) ix = maxInfoX;
			rl.infoRect = { ix, rl.inputRect.y + floorf((inpH - infoSz) * 0.5f), infoSz, infoSz };

			const float trackH = Sc(6.0f, s);
			const float trackY = curY + Sc(40.0f, s);
			rl.trackRect    = { innerX, trackY, innerW, trackH };
			rl.trackHitRect = { innerX - Sc(4.0f, s), curY + Sc(30.0f, s), innerW + Sc(8.0f, s), Sc(26.0f, s) };
		} else if (d.kind == ControlKind::Segment3 || d.kind == ControlKind::Segment2) {
			rl.labelY = curY + Sc(11.0f, s);
			const int32_t segCount = (d.kind == ControlKind::Segment3) ? 3 : 2;
			const float grpW = (segCount == 3) ? ctrlColW : Sc(136.0f, s);
			const float grpH = Sc(28.0f, s);
			rl.segGroupRect = {
				innerX + innerW - grpW,
				curY + floorf((rowH - grpH) * 0.5f),
				grpW, grpH
			};
			const float segW = grpW / static_cast<float>(segCount);
			for (int32_t k = 0; k < segCount; ++k) {
				rl.segRect[k] = {
					rl.segGroupRect.x + segW * static_cast<float>(k),
					rl.segGroupRect.y,
					segW,
					grpH
				};
			}
			const float maxInfoX = rl.segGroupRect.x - infoSz - Sc(10.0f, s);
			float ix = innerX + lblW + Sc(8.0f, s);
			if (ix > maxInfoX) ix = maxInfoX;
			rl.infoRect = { ix, curY + floorf((rowH - infoSz) * 0.5f), infoSz, infoSz };
		} else if (d.kind == ControlKind::ActionReset) {
			rl.actionRect = { innerX, curY, innerW, rowH };
			rl.labelY = curY + Sc(9.0f, s);
			rl.infoRect = { 0.0f, 0.0f, 0.0f, 0.0f };
		}

		curY += rowH + Sc(2.0f, s);
	}
}

const SettingDescriptor &GetSettingDesc(int32_t row)
{
	if (row < 0 || row >= kSettingCount) return kSettings[0];
	return kSettings[row];
}

const char *GetSegmentLabel(int32_t row, int32_t segIdx, uint8_t lang)
{
	if (row == static_cast<int32_t>(SettingId::AmbientOcclusion)) {
		if (segIdx == 0) return PickLang(lang, "Выкл", "Off", "关");
		if (segIdx == 1) return PickLang(lang, "Сред.", "Med", "中");
		return PickLang(lang, "Высок.", "High", "高");
	}
	if (row == static_cast<int32_t>(SettingId::Language)) {
		return (segIdx == 0) ? "RU" : ((segIdx == 1) ? "EN" : "ZH");
	}
	return "";
}

bool GetSettingBool(int32_t row)
{
	switch (static_cast<SettingId>(row)) {
	case SettingId::HudEnabled:          return g_cfg.hudEnabled;
	case SettingId::CameraInterp:        return g_cfg.cameraInterp;
	case SettingId::ExclusiveFullscreen: return g_cfg.exclusiveFullscreen;
	case SettingId::Telemetry:           return g_cfg.telemetry;
	default:                             return false;
	}
}

uint32_t GetSettingUint(int32_t row)
{
	switch (static_cast<SettingId>(row)) {
	case SettingId::MaxFps:    return GetMaxFps();
	case SettingId::SimHz:     return g_cfg.simHz;
	case SettingId::PedTickHz: return g_cfg.pedTickHz;
	default:                   return 0u;
	}
}

int32_t GetSettingSegmentIndex(int32_t row)
{
	if (row == static_cast<int32_t>(SettingId::AmbientOcclusion))
		return static_cast<int32_t>((g_cfg.ambientOcclusion <= 2u) ? g_cfg.ambientOcclusion : 2u);
	if (row == static_cast<int32_t>(SettingId::Language))
		return static_cast<int32_t>((g_cfg.language <= 2u) ? g_cfg.language : 0u);
	return 0;
}

void FormatSettingNumericDisplay(int32_t row, char *out, size_t cap, uint8_t lang)
{
	if (!out || cap == 0u) return;
	const uint32_t v = GetSettingUint(row);
	switch (static_cast<SettingId>(row)) {
	case SettingId::MaxFps:
		if (v == 0u) _snprintf_s(out, cap, _TRUNCATE, "%s", "∞");
		else         _snprintf_s(out, cap, _TRUNCATE, "%u", v);
		return;
	case SettingId::SimHz:
		if (v == 0u) _snprintf_s(out, cap, _TRUNCATE, "1:1");
		else         _snprintf_s(out, cap, _TRUNCATE, "%u", v);
		return;
	case SettingId::PedTickHz:
		if (v == 0u) _snprintf_s(out, cap, _TRUNCATE, "%s", PickLang(lang, "Выкл", "Off", "关闭"));
		else         _snprintf_s(out, cap, _TRUNCATE, "%u", v);
		return;
	default:
		out[0] = '\0';
		return;
	}
}

void FormatSettingNumericEditSeed(int32_t row, char *out, size_t cap)
{
	if (!out || cap == 0u) return;
	_snprintf_s(out, cap, _TRUNCATE, "%u", GetSettingUint(row));
}

float SettingValueToSliderFrac(int32_t row, uint32_t val)
{
	switch (static_cast<SettingId>(row)) {
	case SettingId::MaxFps:    return MapValToStops(val, kFpsStops, sizeof(kFpsStops) / sizeof(kFpsStops[0]));
	case SettingId::SimHz:     return MapValToStops(val, kSimStops, sizeof(kSimStops) / sizeof(kSimStops[0]));
	case SettingId::PedTickHz: return MapValToStops(val, kPedStops, sizeof(kPedStops) / sizeof(kPedStops[0]));
	default:                   return 0.0f;
	}
}

uint32_t SettingSliderFracToValue(int32_t row, float frac)
{
	if (frac < 0.0f) frac = 0.0f;
	if (frac > 1.0f) frac = 1.0f;
	switch (static_cast<SettingId>(row)) {
	case SettingId::MaxFps:    return MapStopsToVal(frac, kFpsStops, sizeof(kFpsStops) / sizeof(kFpsStops[0]), 5u);
	case SettingId::SimHz:     return MapStopsToVal(frac, kSimStops, sizeof(kSimStops) / sizeof(kSimStops[0]), 5u);
	case SettingId::PedTickHz: return MapStopsToVal(frac, kPedStops, sizeof(kPedStops) / sizeof(kPedStops[0]), 5u);
	default:                   return 0u;
	}
}

void ApplySettingToggle(int32_t row, bool persistNow)
{
	switch (static_cast<SettingId>(row)) {
	case SettingId::HudEnabled:
		g_cfg.hudEnabled = !g_cfg.hudEnabled;
		UiSetHudVisible(g_cfg.hudEnabled);
		LogInfo("OverlayMenu: HudEnabled=%d", g_cfg.hudEnabled ? 1 : 0);
		break;
	case SettingId::CameraInterp:
		g_cfg.cameraInterp = !g_cfg.cameraInterp;
		LogInfo("OverlayMenu: CameraInterp=%d", g_cfg.cameraInterp ? 1 : 0);
		break;
	case SettingId::ExclusiveFullscreen:
		g_cfg.exclusiveFullscreen = !g_cfg.exclusiveFullscreen;
		if (g_cfg.exclusiveFullscreen) g_cfg.borderless = false;
		LogInfo("OverlayMenu: ExclusiveFullscreen=%d", g_cfg.exclusiveFullscreen ? 1 : 0);
		break;
	case SettingId::Telemetry:
		g_cfg.telemetry = !g_cfg.telemetry;
		g_cfg.autoHitchReport = g_cfg.telemetry;
		LogInfo("OverlayMenu: Telemetry=%d", g_cfg.telemetry ? 1 : 0);
		break;
	default:
		return;
	}
	if (persistNow) SaveConfig();
}

void ApplySettingSegment(int32_t row, int32_t segIdx, bool persistNow)
{
	if (row == static_cast<int32_t>(SettingId::AmbientOcclusion)) {
		if (segIdx < 0) segIdx = 0;
		if (segIdx > 2) segIdx = 2;
		g_cfg.ambientOcclusion = static_cast<uint32_t>(segIdx);
		LogInfo("OverlayMenu: AmbientOcclusion=%u", g_cfg.ambientOcclusion);
		if (persistNow) SaveConfig();
	} else if (row == static_cast<int32_t>(SettingId::Language)) {
		if (segIdx < 0) segIdx = 0;
		if (segIdx > 2) segIdx = 2;
		g_cfg.language = static_cast<uint8_t>(segIdx);
		g_cfg.english  = (g_cfg.language == 1u);
		LogInfo("OverlayMenu: Language=%s", (g_cfg.language == 2u) ? "ZH" : (g_cfg.language == 1u ? "EN" : "RU"));
		if (persistNow) SaveConfig();
	}
}

void ApplySettingUint(int32_t row, uint32_t val, bool persistNow)
{
	const SettingDescriptor &d = GetSettingDesc(row);
	if (val != 0u) {
		if (val < d.minNonZero) val = d.minNonZero;
		if (val > d.maxVal)     val = d.maxVal;
	}
	switch (static_cast<SettingId>(row)) {
	case SettingId::MaxFps:
		SetMaxFps(val, persistNow);
		if (persistNow) LogInfo("OverlayMenu: MaxFps=%u", val);
		break;
	case SettingId::SimHz:
		g_cfg.simHz = val;
		if (persistNow) {
			SaveConfig();
			LogInfo("OverlayMenu: SimHz=%u", val);
		}
		break;
	case SettingId::PedTickHz:
		g_cfg.pedTickHz = val;
		if (persistNow) {
			SaveConfig();
			LogInfo("OverlayMenu: PedTick=%u", val);
		}
		break;
	default:
		break;
	}
}

bool CommitSettingNumericText(int32_t row, const char *text, bool persistNow)
{
	if (!text || !text[0]) return false;
	char *end = nullptr;
	const unsigned long raw = strtoul(text, &end, 10);
	if (end == text) return false;
	uint32_t val = static_cast<uint32_t>((raw > 100000ul) ? 100000ul : raw);
	ApplySettingUint(row, val, persistNow);
	return true;
}

void StepSettingWheel(int32_t row, int32_t wheelDeltaSteps, bool persistNow)
{
	if (wheelDeltaSteps == 0) return;
	const SettingDescriptor &d = GetSettingDesc(row);
	if (d.kind != ControlKind::SliderInt) return;
	const uint32_t cur = GetSettingUint(row);
	const int32_t step = static_cast<int32_t>(d.wheelStep);
	int32_t next = static_cast<int32_t>(cur);
	if (cur == 0u) {
		next = (wheelDeltaSteps > 0) ? static_cast<int32_t>(d.minNonZero) : 0;
	} else {
		next += wheelDeltaSteps * step;
		if (next < static_cast<int32_t>(d.minNonZero)) next = 0;
		else if (next > static_cast<int32_t>(d.maxVal)) next = static_cast<int32_t>(d.maxVal);
	}
	ApplySettingUint(row, static_cast<uint32_t>(next), persistNow);
}

void PublishDrawerRenderState(const DrawerRenderState &st)
{
	AcquireSRWLockExclusive(&g_stateLock);
	g_renderState = st;
	ReleaseSRWLockExclusive(&g_stateLock);
}

void ReadDrawerRenderState(DrawerRenderState &out)
{
	AcquireSRWLockShared(&g_stateLock);
	out = g_renderState;
	ReleaseSRWLockShared(&g_stateLock);
}

void SetOverlaySwapSize(uint32_t sw, uint32_t sh)
{
	g_swapW.store(sw, std::memory_order_relaxed);
	g_swapH.store(sh, std::memory_order_relaxed);
}

void GetOverlaySwapSize(uint32_t &sw, uint32_t &sh)
{
	sw = g_swapW.load(std::memory_order_relaxed);
	sh = g_swapH.load(std::memory_order_relaxed);
}

void SetOverlayLabelWidths(const float widths[kSettingCount], uint32_t sw, uint32_t sh)
{
	AcquireSRWLockExclusive(&g_lblLock);
	memcpy(g_lblWidths, widths, sizeof(g_lblWidths));
	g_lblSw = sw;
	g_lblSh = sh;
	ReleaseSRWLockExclusive(&g_lblLock);
}

bool GetOverlayLabelWidths(float outWidths[kSettingCount], uint32_t sw, uint32_t sh)
{
	AcquireSRWLockShared(&g_lblLock);
	const bool ok = (g_lblSw == sw && g_lblSh == sh && g_lblSw > 0u);
	if (ok) memcpy(outWidths, g_lblWidths, sizeof(g_lblWidths));
	ReleaseSRWLockShared(&g_lblLock);
	return ok;
}

} // namespace mc::ui
