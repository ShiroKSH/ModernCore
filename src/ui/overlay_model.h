// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <windows.h>

namespace mc::ui {

enum class ControlKind : uint8_t {
	Toggle = 0,
	SliderInt,
	Segment3,
	Segment2,
	Keybind,
	ActionReset,
};

enum class SettingId : int32_t {
	HudEnabled = 0,
	MaxFps,
	SimHz,
	PedTickHz,
	CameraInterp,
	AmbientOcclusion,
	ExclusiveFullscreen,
	Language,
	MenuHotkey,
	Telemetry,
	ResetDefaults,
	Count
};

static constexpr int32_t kSettingCount = static_cast<int32_t>(SettingId::Count);

struct UiRect {
	float x = 0.0f;
	float y = 0.0f;
	float w = 0.0f;
	float h = 0.0f;

	bool Contains(float px, float py) const
	{
		return w > 0.0f && h > 0.0f && px >= x && px < (x + w) && py >= y && py < (y + h);
	}
};

struct RowLayout {
	UiRect rowRect{};
	UiRect infoRect{};     // circular (i) button right next to label
	UiRect toggleRect{};   // pill toggle (Toggle)
	UiRect trackRect{};    // slider track (SliderInt)
	UiRect trackHitRect{}; // generous vertical hit rect for slider dragging
	UiRect inputRect{};    // clickable inline numeric box (SliderInt)
	UiRect segGroupRect{}; // segmented bar outer rect (Segment2 / Segment3)
	UiRect segRect[3]{};   // individual segment hit rects
	UiRect actionRect{};   // full-width action button (ActionReset)
	float  labelX   = 0.0f;
	float  labelY   = 0.0f;
	bool   hasSectionBefore = false;
	float  sectionY = 0.0f;
};

struct DrawerLayout {
	float     scale      = 1.0f;
	float     padX       = 22.0f;
	UiRect    panelRect{};
	UiRect    headerRect{};
	UiRect    footerRect{};
	float     socialSecY = 0.0f;
	UiRect    socialRect[4]{}; // 0=Telegram, 1=YouTube, 2=TikTok, 3=Discord
	RowLayout rows[kSettingCount]{};
};

struct DrawerRenderState {
	bool      menuOpen            = false;
	bool      hudVisible          = true;
	bool      debugHud            = false;
	float     mouseX              = 0.0f;
	float     mouseY              = 0.0f;
	int32_t   hoverRow            = -1;
	int32_t   hoverInfoRow        = -1;
	int32_t   hoverInputRow       = -1;
	int32_t   hoverSegIdx         = -1;
	int32_t   hoverSocialIdx      = -1; // -1 none, 0..3 social button
	int32_t   dragRow             = -1;
	int32_t   editRow             = -1;
	bool      editSelectAll       = false;
	bool      bindingKey          = false;
	char      editBuf[12]         = {};
	int32_t   editLen             = 0;
	ULONGLONG editCaretTickMs     = 0;
	ULONGLONG resetConfirmUntilMs = 0;
	ULONGLONG openToggleTickMs    = 0;
};

struct SettingDescriptor {
	SettingId   id;
	ControlKind kind;
	const char *sectionRu; // nullptr if no section header above this row
	const char *sectionEn;
	const char *sectionZh;
	const char *labelRu;
	const char *labelEn;
	const char *labelZh;
	const char *tipTitleRu;
	const char *tipTitleEn;
	const char *tipTitleZh;
	const char *tipBodyRu;
	const char *tipBodyEn;
	const char *tipBodyZh;
	const char *tipHintRu;
	const char *tipHintEn;
	const char *tipHintZh;
	uint32_t    minNonZero;
	uint32_t    maxVal;
	uint32_t    wheelStep;
};

inline const char *PickLang(uint8_t lang, const char *ru, const char *en, const char *zh)
{
	return (lang == 2u) ? zh : ((lang == 1u) ? en : ru);
}

float ComputeDrawerScale(uint32_t sw, uint32_t sh);
void  ComputeDrawerLayout(uint32_t sw, uint32_t sh, DrawerLayout &out, const float *labelWidths = nullptr);

const SettingDescriptor &GetSettingDesc(int32_t row);
const char *GetSegmentLabel(int32_t row, int32_t segIdx, uint8_t lang);

bool     GetSettingBool(int32_t row);
uint32_t GetSettingUint(int32_t row);
int32_t  GetSettingSegmentIndex(int32_t row);

void FormatSettingNumericDisplay(int32_t row, char *out, size_t cap, uint8_t lang);
void FormatSettingNumericEditSeed(int32_t row, char *out, size_t cap);

float    SettingValueToSliderFrac(int32_t row, uint32_t val);
uint32_t SettingSliderFracToValue(int32_t row, float frac);

// Applies a change live to g_cfg (and calls SaveConfig when persistNow is true).
void ApplySettingToggle(int32_t row, bool persistNow);
void ApplySettingSegment(int32_t row, int32_t segIdx, bool persistNow);
void ApplySettingUint(int32_t row, uint32_t val, bool persistNow);
bool CommitSettingNumericText(int32_t row, const char *text, bool persistNow);
void StepSettingWheel(int32_t row, int32_t wheelDeltaSteps, bool persistNow);

// Thread-safe render state snapshot shared between controller (MainThread) and renderer (RenderThread).
void PublishDrawerRenderState(const DrawerRenderState &st);
void ReadDrawerRenderState(DrawerRenderState &out);

// Swapchain backbuffer dimensions published by RenderThread for exact client->swapchain mouse mapping.
void SetOverlaySwapSize(uint32_t sw, uint32_t sh);
void GetOverlaySwapSize(uint32_t &sw, uint32_t &sh);

// Label widths (measured in RenderThread with exact GDI metrics) so (i) icon sits right beside each label!
void SetOverlayLabelWidths(const float widths[kSettingCount], uint32_t sw, uint32_t sh);
bool GetOverlayLabelWidths(float outWidths[kSettingCount], uint32_t sw, uint32_t sh);

} // namespace mc::ui
