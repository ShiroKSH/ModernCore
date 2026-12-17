// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "overlay_renderer_internal.h"
#include "../core/config.h"

#include <algorithm>
#include <math.h>
#include <stdio.h>
#include <string>
#include <vector>

namespace mc::ui::detail {

namespace {

void PushFlatBorder(NativeUiRenderer &r, float x, float y, float w, float h, uint32_t col)
{
	r.PushRect(x, y, w, 1.0f, col);
	r.PushRect(x, y + h - 1.0f, w, 1.0f, col);
	r.PushRect(x, y + 1.0f, 1.0f, h - 2.0f, col);
	r.PushRect(x + w - 1.0f, y + 1.0f, 1.0f, h - 2.0f, col);
}

bool PointInTri(float px, float py, float ax, float ay, float bx, float by, float cx, float cy)
{
	const float d1 = (px - bx) * (ay - by) - (ax - bx) * (py - by);
	const float d2 = (px - cx) * (by - cy) - (bx - cx) * (py - cy);
	const float d3 = (px - ax) * (cy - ay) - (cx - ax) * (py - ay);
	const bool hasNeg = (d1 < 0.0f) || (d2 < 0.0f) || (d3 < 0.0f);
	const bool hasPos = (d1 > 0.0f) || (d2 > 0.0f) || (d3 > 0.0f);
	return !(hasNeg && hasPos);
}

float RoundBoxSdf(float px, float py, float cx, float cy, float hx, float hy, float r)
{
	const float qx = fabsf(px - cx) - (hx - r);
	const float qy = fabsf(py - cy) - (hy - r);
	const float mx = (qx > 0.0f) ? qx : 0.0f;
	const float my = (qy > 0.0f) ? qy : 0.0f;
	const float in = (qx > qy) ? qx : qy;
	return sqrtf(mx * mx + my * my) + ((in < 0.0f) ? in : 0.0f) - r;
}

bool SampleSocialIcon(int iconIdx, float u, float v)
{
	if (iconIdx == 0) {
		const bool upper = PointInTri(u, v, 0.05f, 0.47f, 0.94f, 0.13f, 0.38f, 0.59f);
		const bool lower = PointInTri(u, v, 0.48f, 0.65f, 0.94f, 0.13f, 0.76f, 0.87f);
		const bool tail  = PointInTri(u, v, 0.37f, 0.58f, 0.52f, 0.67f, 0.42f, 0.85f);
		const float dx = 0.83f - 0.37f, dy = 0.22f - 0.59f;
		const float t = ((u - 0.37f) * dx + (v - 0.59f) * dy) / (dx * dx + dy * dy);
		bool slit = false;
		if (t >= 0.0f && t <= 1.0f) {
			const float sx = 0.37f + t * dx - u, sy = 0.59f + t * dy - v;
			slit = (sx * sx + sy * sy) < (0.024f * 0.024f);
		}
		return (upper || lower || tail) && !slit;
	}
	if (iconIdx == 1) {
		const bool body = RoundBoxSdf(u, v, 0.50f, 0.50f, 0.45f, 0.32f, 0.13f) <= 0.0f;
		const bool play = PointInTri(u, v, 0.40f, 0.34f, 0.40f, 0.66f, 0.67f, 0.50f);
		return body && !play;
	}
	if (iconIdx == 2) {
		const float dx = u - 0.39f, dy = v - 0.68f, r = sqrtf(dx * dx + dy * dy);
		const bool loop = (r >= 0.105f && r <= 0.235f) && !(u > 0.47f && v < 0.66f);
		const bool stem = (u >= 0.495f && u <= 0.625f && v >= 0.10f && v <= 0.68f);
		const float fx = u - 0.83f, fy = v - 0.10f, fr = sqrtf(fx * fx + fy * fy);
		const bool flag = (u >= 0.54f && u <= 0.86f && v >= 0.10f && v <= 0.40f && fr >= 0.175f && fr <= 0.305f);
		return loop || stem || flag;
	}
	if (iconIdx == 3) {
		const float t = (v < 0.18f) ? 0.0f : ((v > 0.82f) ? 1.0f : ((v - 0.18f) / 0.64f));
		const bool outer = RoundBoxSdf(u, v, 0.50f, 0.51f, 0.34f + 0.10f * t, 0.33f, 0.14f) <= 0.0f;
		const bool topDip = (fabsf(u - 0.50f) < 0.15f) && (v < 0.235f);
		const bool botDip = (fabsf(u - 0.50f) < 0.17f) && (v > 0.745f);
		const float e1x = u - 0.365f, e1y = v - 0.535f, e2x = u - 0.635f, e2y = v - 0.535f;
		return outer && !topDip && !botDip && (e1x * e1x + e1y * e1y >= 0.088f * 0.088f) && (e2x * e2x + e2y * e2y >= 0.088f * 0.088f);
	}
	return false;
}

bool PointInStar5(float u, float v, float cx, float cy, float rOuter, float rotRad)
{
	const float ax = (u - cx) * 1.5f, ay = (v - cy), r = sqrtf(ax * ax + ay * ay);
	if (r > rOuter) return false;
	const float rInner = rOuter * 0.382f;
	if (r <= rInner) return true;
	constexpr float kPi = 3.14159265f;
	float ang = fmodf(atan2f(ay, ax) - rotRad + 8.0f * kPi, 2.0f * kPi);
	const float sector = 2.0f * kPi / 5.0f;
	float local = fmodf(ang, sector);
	if (local > sector * 0.5f) local = sector - local;
	const float halfSec = sector * 0.5f;
	const float denom = rInner * sinf(halfSec) * cosf(local) + (rOuter - rInner * cosf(halfSec)) * sinf(local);
	return r <= ((denom > 1e-5f) ? (rOuter * rInner * sinf(halfSec) / denom) : rInner);
}

void SampleFlagRgb(int flagIdx, float u, float v, float &r, float &g, float &b)
{
	if (flagIdx == 0) {
		if (v < (1.0f / 3.0f))      { r = 246.0f; g = 246.0f; b = 248.0f; }
		else if (v < (2.0f / 3.0f)) { r =   0.0f; g =  82.0f; b = 180.0f; }
		else                        { r = 213.0f; g =  43.0f; b =  30.0f; }
		return;
	}
	if (flagIdx == 1) {
		if (u < 0.44f && v < (7.0f / 13.0f)) {
			r = 24.0f; g = 52.0f; b = 108.0f;
			const float gx = u / 0.44f, gy = v / (7.0f / 13.0f);
			for (int row = 0; row < 5; ++row) {
				const float sy = (static_cast<float>(row) + 0.5f) / 5.0f;
				const int cols = (row & 1) ? 3 : 4;
				for (int col = 0; col < cols; ++col) {
					const float sx = (static_cast<float>(col) + ((row & 1) ? 1.0f : 0.5f)) / 4.0f;
					const float dx = (gx - sx) * 1.3f, dy = gy - sy;
					if (dx * dx + dy * dy < 0.0055f) { r = 246.0f; g = 246.0f; b = 248.0f; return; }
				}
			}
			return;
		}
		if ((static_cast<int>(floorf(v * 13.0f)) & 1) == 0) { r = 187.0f; g =  30.0f; b =  52.0f; }
		else                                                { r = 246.0f; g = 246.0f; b = 248.0f; }
		return;
	}
	r = 222.0f; g = 41.0f; b = 16.0f;
	constexpr float kTop = -1.5707963f;
	const bool star = PointInStar5(u, v, 0.17f, 0.27f, 0.135f, kTop) ||
	                  PointInStar5(u, v, 0.34f, 0.11f, 0.048f, kTop + 0.4f) ||
	                  PointInStar5(u, v, 0.41f, 0.21f, 0.048f, kTop + 0.8f) ||
	                  PointInStar5(u, v, 0.41f, 0.35f, 0.048f, kTop + 1.1f) ||
	                  PointInStar5(u, v, 0.34f, 0.45f, 0.048f, kTop + 1.5f);
	if (star) { r = 255.0f; g = 222.0f; b = 0.0f; }
}

} // namespace

void BakeAtlasIconsAndFlags(std::vector<uint8_t> &atlasCpu)
{
	for (int icon = 0; icon < 4; ++icon) {
		const uint32_t bx = kSocialIconAtlasX + static_cast<uint32_t>(icon) * kSocialIconStride;
		for (uint32_t py = 0; py < kSocialIconSize; ++py) {
			for (uint32_t px = 0; px < kSocialIconSize; ++px) {
				uint32_t hits = 0u;
				for (uint32_t sy = 0; sy < 4u; ++sy)
					for (uint32_t sx = 0; sx < 4u; ++sx)
						if (SampleSocialIcon(icon, (static_cast<float>(px) + (static_cast<float>(sx) + 0.5f) * 0.25f) / static_cast<float>(kSocialIconSize),
						                     (static_cast<float>(py) + (static_cast<float>(sy) + 0.5f) * 0.25f) / static_cast<float>(kSocialIconSize))) ++hits;
				const size_t idx = (static_cast<size_t>(kSocialIconAtlasY + py) * kAtlasW + (bx + px)) * 4u;
				atlasCpu[idx + 0] = atlasCpu[idx + 1] = atlasCpu[idx + 2] = 255u;
				atlasCpu[idx + 3] = static_cast<uint8_t>((hits * 255u + 8u) / 16u);
			}
		}
	}
	for (int fl = 0; fl < 3; ++fl) {
		const uint32_t bx = kFlagAtlasX + static_cast<uint32_t>(fl) * kFlagStride;
		for (uint32_t py = 0; py < kFlagH; ++py) {
			for (uint32_t px = 0; px < kFlagW; ++px) {
				float sr = 0.0f, sg = 0.0f, sb = 0.0f;
				for (uint32_t sy = 0; sy < 4u; ++sy) {
					for (uint32_t sx = 0; sx < 4u; ++sx) {
						float r = 0.0f, g = 0.0f, b = 0.0f;
						SampleFlagRgb(fl, (static_cast<float>(px) + (static_cast<float>(sx) + 0.5f) * 0.25f) / static_cast<float>(kFlagW),
						              (static_cast<float>(py) + (static_cast<float>(sy) + 0.5f) * 0.25f) / static_cast<float>(kFlagH), r, g, b);
						sr += r; sg += g; sb += b;
					}
				}
				const size_t idx = (static_cast<size_t>(kFlagAtlasY + py) * kAtlasW + (bx + px)) * 4u;
				atlasCpu[idx + 0] = static_cast<uint8_t>((std::min)(255.0f, floorf(sr / 16.0f + 0.5f)));
				atlasCpu[idx + 1] = static_cast<uint8_t>((std::min)(255.0f, floorf(sg / 16.0f + 0.5f)));
				atlasCpu[idx + 2] = static_cast<uint8_t>((std::min)(255.0f, floorf(sb / 16.0f + 0.5f)));
				atlasCpu[idx + 3] = 255u;
			}
		}
	}
}

namespace {

bool IsPedTickBelowWorld(uint32_t &outWorldHz)
{
	if (g_cfg.pedTickHz == 0u) return false;
	const uint32_t cap = GetMaxFps();
	const uint32_t worldHz = (g_cfg.simHz > 0u) ? g_cfg.simHz : ((cap > 0u) ? cap : 100u);
	outWorldHz = worldHz;
	return g_cfg.pedTickHz < worldHz;
}

} // namespace

void NativeUiRenderer::DrawInfoIcon(const UiRect &r, bool hovered, bool warn, float alpha)
{
	if (r.w <= 0.0f) return;
	const float x = floorf(r.x);
	const float y = floorf(r.y);
	const float w = floorf(r.w);
	const float h = floorf(r.h);
	if (warn) {
		PushRect(x, y, w, h, ScaleAlpha(hovered ? 0x424AC2FFu : kColWarnTint, alpha));
		PushFlatBorder(*this, x, y, w, h, ScaleAlpha(hovered ? kColWarn : kColWarnEdge, alpha));
	} else if (hovered) {
		PushRect(x, y, w, h, ScaleAlpha(kColAccentTint, alpha));
		PushFlatBorder(*this, x, y, w, h, ScaleAlpha(kColAccent, alpha));
	} else {
		PushFlatBorder(*this, x, y, w, h, ScaleAlpha(0x32FFFFFFu, alpha));
	}
	const GlyphMetric &ig = GetGlyph(4, L'i');
	if (ig.hasBmp) {
		const float gx = floorf(x + (w - ig.w) * 0.5f + 0.5f);
		const float gy = floorf(y + (h - ig.h) * 0.5f + 0.5f);
		const uint32_t icCol = warn ? kColWarn : (hovered ? kColAccent : kColTextSecondary);
		PushAtlasQuad(gx, gy, ig.w, ig.h, ig.u0, ig.v0, ig.u1, ig.v1, ScaleAlpha(icCol, alpha));
	}
}

void NativeUiRenderer::DrawFloatingTooltip(UINT sw, UINT sh, const DrawerLayout &lo, int32_t row, float slideX, float alpha)
{
	if (row < 0 || row >= kSettingCount) return;
	const SettingDescriptor &d = GetSettingDesc(row);
	const uint8_t lang = g_cfg.language;
	const char *title = PickLang(lang, d.tipTitleRu, d.tipTitleEn, d.tipTitleZh);
	const char *body  = PickLang(lang, d.tipBodyRu,  d.tipBodyEn,  d.tipBodyZh);
	const float s = lo.scale;

	char warnBuf[280]{};
	uint32_t worldHz = 0u;
	const bool showPedWarn = (row == static_cast<int32_t>(SettingId::PedTickHz)) && IsPedTickBelowWorld(worldHz);
	if (showPedWarn) {
		const char *fmt = PickLang(
			lang,
			"Сейчас не влияет: PedTick (%u Гц) ниже Sim Hz (%u Гц). Он работает только когда выше тикрейта мира (или при просадках CPU). Для физики %u Гц снизь Sim Hz и поставь PedTick = 0.",
			"No effect right now: PedTick (%u Hz) is below Sim Hz (%u Hz). It only boosts physics above world tickrate (or on CPU drops). For %u Hz physics, lower Sim Hz and set PedTick to 0.",
			"当前未生效：PedTick (%u Hz) 低于 Sim Hz (%u Hz)。仅在高于世界刷新率（或 CPU 掉帧）时加速物理。如需 %u Hz 物理手感，请降低 Sim Hz 并将 PedTick 设为 0。");
		_snprintf_s(warnBuf, sizeof(warnBuf), _TRUNCATE, fmt, g_cfg.pedTickHz, worldHz, g_cfg.pedTickHz);
	}

	const float availLeft = (std::max)(220.0f, lo.panelRect.x - floorf(20.0f * s));
	const float tipW  = (std::min)(floorf(380.0f * s), availLeft);
	const float padX  = floorf(18.0f * s);
	const float padY  = floorf(14.0f * s);
	const float textW = tipW - padX * 2.0f;

	std::vector<std::string> titleLines, bodyLines, warnLines;
	WrapTextLines(2, title, textW, titleLines);
	WrapTextLines(1, body,  textW, bodyLines);
	if (showPedWarn) WrapTextLines(1, warnBuf, textW, warnLines);

	const float titleStep = floorf(LineH(2) * 1.15f);
	const float bodyStep  = floorf(LineH(1) * 1.26f);
	const float titleH    = static_cast<float>(titleLines.size()) * titleStep;
	const float bodyH     = static_cast<float>(bodyLines.size()) * bodyStep;
	const float warnGap   = warnLines.empty() ? 0.0f : floorf(10.0f * s);
	const float warnH     = static_cast<float>(warnLines.size()) * bodyStep;
	const float tipH      = padY * 2.0f + titleH + floorf(6.0f * s) + bodyH + warnGap + warnH;

	// Architectural flat inspector wing docked flush to the left edge of the panel (0px radius).
	float tipX = floorf(lo.panelRect.x + slideX - tipW);
	if (tipX < 8.0f) tipX = 8.0f;
	const RowLayout &rl = lo.rows[row];
	float tipY = floorf(rl.rowRect.y);
	const float minY = floorf(lo.headerRect.h);
	const float maxY = static_cast<float>(sh) - tipH - 8.0f;
	if (tipY < minY) tipY = minY;
	if (tipY > maxY) tipY = (maxY > minY) ? maxY : minY;
	(void)sw;

	PushRect(tipX, tipY, tipW, tipH, ScaleAlpha(kColPanelBg, alpha));
	PushFlatBorder(*this, tipX, tipY, tipW, tipH, ScaleAlpha(showPedWarn ? kColWarnEdge : kColPanelEdge, alpha));

	float y = tipY + padY;
	for (const std::string &ln : titleLines) {
		PushText(2, tipX + padX, y, ln.c_str(), ScaleAlpha(kColTextPrimary, alpha));
		y += titleStep;
	}
	y += floorf(6.0f * s);

	for (const std::string &ln : bodyLines) {
		PushText(1, tipX + padX, y, ln.c_str(), ScaleAlpha(kColTipBody, alpha));
		y += bodyStep;
	}
	if (!warnLines.empty()) {
		y += warnGap;
		for (const std::string &ln : warnLines) {
			PushText(1, tipX + padX, y, ln.c_str(), ScaleAlpha(kColWarn, alpha));
			y += bodyStep;
		}
	}
}

void NativeUiRenderer::RenderDrawer(UINT sw, UINT sh, const TelemetrySnapshot &t, const DrawerRenderState &st)
{
	const float scale = ComputeDrawerScale(sw, sh);
	if (fabsf(scale - FontScale()) > 0.03f) {
		ResetAtlasAndFonts(scale);
	}

	const uint8_t lang = g_cfg.language;
	float lblW[kSettingCount]{};
	for (int32_t i = 0; i < kSettingCount; ++i) {
		const SettingDescriptor &d = GetSettingDesc(i);
		lblW[i] = MeasureText(2, PickLang(lang, d.labelRu, d.labelEn, d.labelZh));
	}
	SetOverlayLabelWidths(lblW, sw, sh);

	DrawerLayout lo{};
	ComputeDrawerLayout(sw, sh, lo, lblW);

	const ULONGLONG now = GetTickCount64();
	float anim = 1.0f;
	if (st.openToggleTickMs > 0u && now >= st.openToggleTickMs) {
		const float dt = static_cast<float>(now - st.openToggleTickMs) / 140.0f;
		if (dt < 1.0f) {
			const float inv = 1.0f - dt;
			anim = 1.0f - inv * inv * inv;
		}
	}
	const float slideX = floorf((1.0f - anim) * 20.0f * scale);
	const float alpha  = anim;

	const float px   = lo.panelRect.x + slideX;
	const float pw   = lo.panelRect.w;
	const float ph   = lo.panelRect.h;
	const float padX = lo.padX;

	// Full-height architectural right panel (0px rounding, crisp 1px left edge like ModernDisplay / CS2).
	const float shW = floorf(16.0f * scale);
	PushHorizShadow(px - shW, 0.0f, shW, ph, ScaleAlpha(kColShadow, alpha));
	PushRect(px, 0.0f, pw, ph, ScaleAlpha(kColPanelBg, alpha));
	PushRect(px, 0.0f, 1.0f, ph, ScaleAlpha(kColPanelEdge, alpha));

	// ---------------- Header: clean "ModernCore 1.3 beta unstable"
	{
		const float hdrH = lo.headerRect.h;
		const float titleY = CenteredTextY(3, 0.0f, hdrH);
		PushText(3, px + padX, titleY, "ModernCore 1.3 beta unstable", ScaleAlpha(kColTextPrimary, alpha));
	}

	// ---------------- Settings Rows (clean whitespace rhythm, zero horizontal separator clutter)
	for (int32_t i = 0; i < kSettingCount; ++i) {
		const SettingDescriptor &d = GetSettingDesc(i);
		const RowLayout &rl = lo.rows[i];

		if (rl.hasSectionBefore) {
			const char *sec = PickLang(lang, d.sectionRu, d.sectionEn, d.sectionZh);
			PushText(1, px + padX, rl.sectionY + floorf(2.0f * scale), sec, ScaleAlpha(kColTextDim, alpha));
		}

		const bool rowHov = (st.hoverRow == i || st.dragRow == i || st.editRow == i);
		if (rowHov && d.kind != ControlKind::ActionReset) {
			PushRect(rl.rowRect.x + slideX, rl.rowRect.y, rl.rowRect.w, rl.rowRect.h, ScaleAlpha(kColRowHover, alpha));
		}

		const char *label = PickLang(lang, d.labelRu, d.labelEn, d.labelZh);
		UiRect infoR = rl.infoRect;
		infoR.x += slideX;
		uint32_t tmpWorldHz = 0u;
		const bool infoWarn = (i == static_cast<int32_t>(SettingId::PedTickHz)) && IsPedTickBelowWorld(tmpWorldHz);

		if (d.kind == ControlKind::Toggle) {
			PushText(2, rl.labelX + slideX, CenteredTextY(2, rl.rowRect.y, rl.rowRect.h),
			         label, ScaleAlpha(kColTextPrimary, alpha));
			DrawInfoIcon(infoR, st.hoverInfoRow == i, infoWarn, alpha);

			// Flat 2-cell native game switch: [ ВЫКЛ | ВКЛ ] (0px radius, zero iOS pills)
			const bool on = GetSettingBool(i);
			UiRect tr = rl.toggleRect;
			tr.x += slideX;
			const float halfW = floorf(tr.w * 0.5f);
			PushRect(tr.x, tr.y, tr.w, tr.h, ScaleAlpha(kColControlBg, alpha));
			PushFlatBorder(*this, tr.x, tr.y, tr.w, tr.h, ScaleAlpha(rowHov ? kColControlEdgeHi : kColControlEdge, alpha));

			const float actX = on ? (tr.x + halfW) : tr.x;
			const float actW = on ? (tr.w - halfW) : halfW;
			PushRect(actX, tr.y, actW, tr.h, ScaleAlpha(kColPillActiveBg, alpha));
			if (on) {
				PushRect(actX, tr.y + tr.h - 2.0f, actW, 2.0f, ScaleAlpha(kColAccent, alpha));
			}

			const char *offLbl = PickLang(lang, "ВЫКЛ", "OFF", "关");
			const char *onLbl  = PickLang(lang, "ВКЛ",  "ON",  "开");
			const float offW = MeasureText(1, offLbl);
			const float onW  = MeasureText(1, onLbl);
			PushText(1, floorf(tr.x + (halfW - offW) * 0.5f), CenteredTextY(1, tr.y, tr.h),
			         offLbl, ScaleAlpha(!on ? kColDarkInk : kColTextDim, alpha));
			PushText(1, floorf(tr.x + halfW + (tr.w - halfW - onW) * 0.5f), CenteredTextY(1, tr.y, tr.h),
			         onLbl, ScaleAlpha(on ? kColDarkInk : kColTextDim, alpha));
		} else if (d.kind == ControlKind::SliderInt) {
			PushText(2, rl.labelX + slideX, CenteredTextY(2, rl.inputRect.y, rl.inputRect.h),
			         label, ScaleAlpha(kColTextPrimary, alpha));
			DrawInfoIcon(infoR, st.hoverInfoRow == i, infoWarn, alpha);

			// Flat numeric input box (click to type exact value)
			UiRect ir = rl.inputRect;
			ir.x += slideX;
			const bool editing = (st.editRow == i);
			const bool inpHov  = (st.hoverInputRow == i);
			PushRect(ir.x, ir.y, ir.w, ir.h,
			         ScaleAlpha(editing ? kColAccentTint : (inpHov ? kColControlHover : kColControlBg), alpha));
			PushFlatBorder(*this, ir.x, ir.y, ir.w, ir.h,
			               ScaleAlpha(editing ? kColAccent : (inpHov ? kColControlEdgeHi : kColControlEdge), alpha));

			char valBuf[24]{};
			if (editing) _snprintf_s(valBuf, sizeof(valBuf), _TRUNCATE, "%s", st.editBuf);
			else         FormatSettingNumericDisplay(i, valBuf, sizeof(valBuf), lang);

			const bool isInfGlyph = (!editing && strcmp(valBuf, "∞") == 0);
			const uint32_t vCol = editing ? kColTextPrimary
			                              : (GetSettingUint(i) == 0u ? kColTextSecondary : kColTextPrimary);
			if (isInfGlyph) {
				const GlyphMetric &ig = GetGlyph(2, L'\u221E');
				if (ig.hasBmp) {
					const float gx = floorf(ir.x + (ir.w - ig.w) * 0.5f + 0.5f);
					const float gy = floorf(ir.y + (ir.h - ig.h) * 0.5f + 0.5f);
					PushAtlasQuad(gx, gy, ig.w, ig.h, ig.u0, ig.v0, ig.u1, ig.v1, ScaleAlpha(vCol, alpha));
				}
			} else {
				const int valFont = 0;
				const float vw = MeasureText(valFont, valBuf);
				const float vx = floorf(ir.x + (ir.w - vw) * 0.5f);
				const float vy = CenteredTextY(valFont, ir.y, ir.h);
				const float capTop = floorf(vy + Ascent(valFont) - CapH(valFont));
				const float capH   = floorf(CapH(valFont) + 2.0f);

				if (editing && st.editSelectAll && vw > 1.0f) {
					PushRect(vx - 3.0f, capTop - 1.0f, vw + 6.0f, capH + 2.0f, ScaleAlpha(kColAccentSel, alpha));
				}
				PushText(valFont, vx, vy, valBuf, ScaleAlpha(vCol, alpha));

				if (editing && !st.editSelectAll) {
					const bool caretOn = (((now - st.editCaretTickMs) / 500u) & 1u) == 0u;
					if (caretOn) {
						PushRect(vx + vw + 1.0f, capTop - 1.0f, 1.0f, capH + 1.0f, ScaleAlpha(kColAccent, alpha));
					}
				}
			}

			// Sharp rectangular CS2 / GTA V progress bar + 2px vertical tick (zero rounded balls)
			UiRect tr = rl.trackRect;
			tr.x += slideX;
			const float frac = SettingValueToSliderFrac(i, GetSettingUint(i));
			const bool lit   = (st.dragRow == i || rowHov);
			PushRect(tr.x, tr.y, tr.w, tr.h, ScaleAlpha(kColTrackBg, alpha));
			const float fillW = floorf(tr.w * frac + 0.5f);
			const uint32_t barCol = (st.dragRow == i) ? kColAccent : (lit ? kColAccent : kColPillActiveBg);
			if (fillW > 0.5f) {
				PushRect(tr.x, tr.y, fillW, tr.h, ScaleAlpha(barCol, alpha));
			}
			const float tickX = floorf(tr.x + tr.w * frac);
			const float tickOver = floorf(3.0f * scale);
			PushRect(tickX - 1.0f, tr.y - tickOver, 2.0f, tr.h + tickOver * 2.0f,
			         ScaleAlpha(lit ? kColTextPrimary : kColPillActiveBg, alpha));
		} else if (d.kind == ControlKind::Segment3 || d.kind == ControlKind::Segment2) {
			PushText(2, rl.labelX + slideX, CenteredTextY(2, rl.rowRect.y, rl.rowRect.h),
			         label, ScaleAlpha(kColTextPrimary, alpha));
			DrawInfoIcon(infoR, st.hoverInfoRow == i, infoWarn, alpha);

			UiRect gr = rl.segGroupRect;
			gr.x += slideX;
			PushRect(gr.x, gr.y, gr.w, gr.h, ScaleAlpha(kColControlBg, alpha));
			PushFlatBorder(*this, gr.x, gr.y, gr.w, gr.h, ScaleAlpha(rowHov ? kColControlEdgeHi : kColControlEdge, alpha));

			const int32_t cnt = (d.kind == ControlKind::Segment3) ? 3 : 2;
			const int32_t cur = GetSettingSegmentIndex(i);
			for (int32_t k = 0; k < cnt; ++k) {
				UiRect sr = rl.segRect[k];
				sr.x += slideX;
				const bool active = (k == cur);
				const bool hov    = (st.hoverRow == i && st.hoverSegIdx == k);
				if (active) {
					PushRect(sr.x, sr.y, sr.w, sr.h, ScaleAlpha(kColPillActiveBg, alpha));
					if (k > 0 || i == static_cast<int32_t>(SettingId::Language)) {
						PushRect(sr.x, sr.y + sr.h - 2.0f, sr.w, 2.0f, ScaleAlpha(kColAccent, alpha));
					}
				} else if (hov) {
					PushRect(sr.x, sr.y, sr.w, sr.h, ScaleAlpha(kColControlHover, alpha));
				}
				if (k > 0 && !active && (k - 1) != cur) {
					PushRect(sr.x, sr.y + 1.0f, 1.0f, sr.h - 2.0f, ScaleAlpha(kColHairline, alpha));
				}
				if (i == static_cast<int32_t>(SettingId::Language)) {
					const float fw = static_cast<float>(kFlagW);
					const float fh = static_cast<float>(kFlagH);
					const float fx = floorf(sr.x + (sr.w - fw) * 0.5f);
					const float fy = floorf(sr.y + (sr.h - fh) * 0.5f);
					const uint32_t flagCol = active ? 0xFFFFFFFFu : (hov ? 0xFFF2F2F2u : 0xFFD4D4D4u);
					PushFlagIcon(k, fx, fy, fw, fh, ScaleAlpha(flagCol, alpha));
					PushFlatBorder(*this, fx - 1.0f, fy - 1.0f, fw + 2.0f, fh + 2.0f,
					               ScaleAlpha(active ? 0x58000000u : 0x40000000u, alpha));
				} else {
					const char *sl = GetSegmentLabel(i, k, lang);
					const float swTxt = MeasureText(1, sl);
					const uint32_t tc = active ? kColDarkInk : (hov ? kColTextPrimary : kColTextSecondary);
					PushText(1, floorf(sr.x + (sr.w - swTxt) * 0.5f), CenteredTextY(1, sr.y, sr.h), sl, ScaleAlpha(tc, alpha));
				}
			}
		} else if (d.kind == ControlKind::Keybind) {
			PushText(2, rl.labelX + slideX, CenteredTextY(2, rl.rowRect.y, rl.rowRect.h),
			         label, ScaleAlpha(kColTextPrimary, alpha));
			DrawInfoIcon(infoR, st.hoverInfoRow == i, infoWarn, alpha);

			UiRect kr = rl.toggleRect;
			kr.x += slideX;
			const bool listening = st.bindingKey;
			PushRect(kr.x, kr.y, kr.w, kr.h,
			         ScaleAlpha(listening ? kColAccentTint : (rowHov ? kColControlHover : kColControlBg), alpha));
			PushFlatBorder(*this, kr.x, kr.y, kr.w, kr.h,
			               ScaleAlpha(listening ? kColAccent : (rowHov ? kColControlEdgeHi : kColControlEdge), alpha));
			const char *kTxt = listening
				? PickLang(lang, "Нажми...", "Press key...", "请按键...")
				: g_cfg.hudToggleKeyName;
			const int kFont = listening ? 1 : 0;
			const float kw = MeasureText(kFont, kTxt);
			PushText(kFont, floorf(kr.x + (kr.w - kw) * 0.5f), CenteredTextY(kFont, kr.y, kr.h),
			         kTxt, ScaleAlpha(listening ? kColAccent : kColTextPrimary, alpha));
		} else if (d.kind == ControlKind::ActionReset) {
			UiRect ar = rl.actionRect;
			ar.x += slideX;
			const bool confirm = (st.resetConfirmUntilMs > now);
			const bool hov     = (st.hoverRow == i);
			PushRect(ar.x, ar.y, ar.w, ar.h,
			         ScaleAlpha(confirm ? (hov ? 0x406454FFu : kColDangerTint) : (hov ? kColPillActiveBg : kColControlBg), alpha));
			PushFlatBorder(*this, ar.x, ar.y, ar.w, ar.h,
			               ScaleAlpha(confirm ? kColDangerEdge : (hov ? kColPillActiveBg : kColControlEdge), alpha));
			const char *btnTxt = confirm
				? PickLang(lang, "ВЫ УВЕРЕНЫ?", "ARE YOU SURE?", "确定重置？")
				: label;
			const float bw = MeasureText(1, btnTxt);
			PushText(1, floorf(ar.x + (ar.w - bw) * 0.5f), CenteredTextY(1, ar.y, ar.h),
			         btnTxt, ScaleAlpha(confirm ? kColDanger : (hov ? kColDarkInk : kColTextSecondary), alpha));
		}
	}

	// ---------------- Social block: "ПОДПИШИСЬ НА АВТОРА" (Telegram / YouTube / TikTok + Discord)
	{
		const char *socHdr = PickLang(lang, "ПОДПИШИСЬ НА АВТОРА", "FOLLOW THE AUTHOR", "关注作者");
		PushText(1, px + padX, lo.socialSecY + floorf(2.0f * scale), socHdr, ScaleAlpha(kColTextDim, alpha));

		const char *socLbls[4] = {
			"Telegram",
			"YouTube",
			"TikTok",
			PickLang(lang, "Discord: баги и предложения", "Discord: bugs & suggestions", "Discord: 反馈与建议"),
		};
		static constexpr uint32_t kBrandCols[4] = { kColBrandTg, kColBrandYt, kColBrandTt, kColBrandDc };
		const float iconSz = static_cast<float>(kSocialIconSize);
		const float iconGap = floorf(7.0f * scale);

		for (int32_t s = 0; s < 4; ++s) {
			UiRect r = lo.socialRect[s];
			r.x += slideX;
			const bool hov = (st.hoverSocialIdx == s);
			PushRect(r.x, r.y, r.w, r.h, ScaleAlpha(hov ? kColPillActiveBg : kColControlBg, alpha));
			if (!hov) {
				PushFlatBorder(*this, r.x, r.y, r.w, r.h, ScaleAlpha(kColControlEdge, alpha));
			} else {
				PushRect(r.x, r.y + r.h - 2.0f, r.w, 2.0f, ScaleAlpha(kBrandCols[s], alpha));
			}
			const float tw = MeasureText(1, socLbls[s]);
			const float totalW = iconSz + iconGap + tw;
			const float startX = floorf(r.x + (r.w - totalW) * 0.5f);
			const float iconY  = floorf(r.y + (r.h - iconSz) * 0.5f);
			PushSocialIcon(s, startX, iconY, iconSz, ScaleAlpha(hov ? kBrandCols[s] : kColTextPrimary, alpha));
			PushText(1, startX + iconSz + iconGap, CenteredTextY(1, r.y, r.h),
			         socLbls[s], ScaleAlpha(hov ? kColDarkInk : kColTextPrimary, alpha));
		}
		(void)t;
	}

	// ---------------- Architectural Inspector Wing on (i) hover
	if (st.hoverInfoRow >= 0 && st.hoverInfoRow < kSettingCount && st.dragRow < 0) {
		DrawFloatingTooltip(sw, sh, lo, st.hoverInfoRow, slideX, alpha);
	}
}

} // namespace mc::ui::detail
