// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "world_text_bridge.h"
#include "../core/config.h"
#include "../core/log.h"
#include "../core/patch.h"
#include "../core/samp_detect.h"
#include "../core/sentinel.h"
#include "../gfx/d3d11_device9.h"
#include "../gfx/world_text_gpu.h"
#include "../sim/static_los.h"

#include <math.h>
#include <string.h>
#include <windows.h>

namespace mc::retained {

namespace {

constexpr uint32_t kMaxAnchors = 2048u;

using VoidThisFn     = void(__fastcall *)(void *self, void *edx);
using LabelDrawFn    = void(__fastcall *)(void *self, void *edx, const float *pos, const char *text,
                                          uint32_t color, int shadow, uint8_t testLos);
using NameTagDrawFn  = void(__fastcall *)(void *self, void *edx, const float *pos, const char *text,
                                          uint32_t color, float dist, int bDrawStatus, int status);
using HealthBarDrawFn = void(__fastcall *)(void *self, void *edx, const float *pos, float health, float armor, float dist);

gfx::ProxyD3D11Device9 *g_dev            = nullptr;
bool                    g_installed      = false;
bool                    g_scanAttempted  = false;
bool                    g_hasNameTags    = false;
bool                    g_hasHealthBars  = false;

VoidThisFn              g_origLabelBegin = nullptr;
VoidThisFn              g_origLabelEnd   = nullptr;
LabelDrawFn             g_origLabelDraw  = nullptr;

VoidThisFn              g_origTagBegin      = nullptr;
VoidThisFn              g_origTagEnd        = nullptr;
NameTagDrawFn           g_origTagDraw       = nullptr;
HealthBarDrawFn         g_origHealthBarDraw = nullptr;
VoidThisFn              g_origHealthBarEnd  = nullptr;

// Pre-allocated flat staging buffers (zero per-frame heap allocations on SimThread).
gfx::WorldTextAnchor    g_labelStaged[kMaxAnchors]{};
sim::LosRayInput        g_labelRays[kMaxAnchors]{};
uint8_t                 g_labelVis[kMaxAnchors]{};
uint32_t                g_labelCount     = 0;
bool                    g_inLabelPass    = false;

gfx::WorldTextAnchor    g_tagStaged[kMaxAnchors]{};
uint32_t                g_tagCount       = 0;
bool                    g_inTagPass      = false;

gfx::WorldTextAnchor    g_hpStaged[kMaxAnchors]{};
uint32_t                g_hpCount        = 0;

struct RecentTagMotion {
	float pos[3]{};
	float negDelta[3]{};
	float prevNegDelta[3]{};
	bool  hasPrevDelta = false;
};
RecentTagMotion         g_recentTags[kMaxAnchors]{};
uint32_t                g_recentTagCount = 0;
uint64_t                g_recentTagFrame = UINT64_MAX;

struct HpTrackPos {
	float    pos[3]{};
	float    prevNegDelta[3]{};
	uint64_t frameId      = UINT64_MAX;
	bool     used         = false;
	bool     hasPrevDelta = false;
};
HpTrackPos              g_hpPrev[256]{};
uint32_t                g_hpPrevCount = 0;
uint64_t                g_hpPrevFrame = UINT64_MAX;
HpTrackPos              g_hpCurr[256]{};
uint32_t                g_hpCurrCount = 0;
uint64_t                g_hpCurrFrame = UINT64_MAX;

struct AnchorPrevEntry {
	uint64_t hash  = 0;
	uint32_t color = 0;
	float    pos[3]{};
	float    prevNegDelta[3]{};
	bool     used         = false;
	bool     hasPrevDelta = false;
};
AnchorPrevEntry         g_prevLabels[kMaxAnchors]{};
uint32_t                g_prevLabelCount = 0;
uint64_t                g_prevLabelFrame = UINT64_MAX;
AnchorPrevEntry         g_currLabels[kMaxAnchors]{};
uint32_t                g_currLabelCount = 0;
uint64_t                g_currLabelFrame = UINT64_MAX;

AnchorPrevEntry         g_prevTags[kMaxAnchors]{};
uint32_t                g_prevTagCount   = 0;
uint64_t                g_prevTagFrame   = UINT64_MAX;
AnchorPrevEntry         g_currTags[kMaxAnchors]{};
uint32_t                g_currTagCount   = 0;
uint64_t                g_currTagFrame   = UINT64_MAX;

uint64_t                g_tmpHashes[kMaxAnchors]{};
uint8_t                 g_tmpMatched[kMaxAnchors]{};

struct AnchorCarryMeta {
	float    prevNegDelta[3]{};
	uint16_t currIdx      = 0xFFFFu;
	uint8_t  streamKind   = 0; // 0=label, 1=tag, 2=hp
	uint8_t  hasPrevDelta = 0;
};
struct SubmittedWtBatch {
	uint32_t sliceIdx = UINT32_MAX;
	uint32_t metaOff  = 0;
	uint32_t count    = 0;
};
constexpr uint32_t      kMaxFrameWtBatches = 64u;
constexpr uint32_t      kMaxFrameWtMetas   = 4096u;
AnchorCarryMeta         g_tmpCarry[kMaxAnchors]{};
SubmittedWtBatch        g_wtFrameBatches[kMaxFrameWtBatches]{};
uint32_t                g_wtFrameBatchCount = 0;
AnchorCarryMeta         g_wtFrameMetas[kMaxFrameWtMetas]{};
uint32_t                g_wtFrameMetaCount  = 0;
uint64_t                g_wtFramePatchId    = UINT64_MAX;

void RecordSubmittedWtBatch(uint64_t cf, uint32_t sliceIdx, const AnchorCarryMeta *meta, uint32_t count)
{
	if (sliceIdx == UINT32_MAX || count == 0u) return;
	if (g_wtFramePatchId != cf) {
		g_wtFramePatchId    = cf;
		g_wtFrameBatchCount = 0u;
		g_wtFrameMetaCount  = 0u;
	}
	if (g_wtFrameBatchCount < kMaxFrameWtBatches && g_wtFrameMetaCount + count <= kMaxFrameWtMetas) {
		const uint32_t off = g_wtFrameMetaCount;
		memcpy(&g_wtFrameMetas[off], meta, sizeof(AnchorCarryMeta) * count);
		g_wtFrameMetaCount += count;
		g_wtFrameBatches[g_wtFrameBatchCount++] = { sliceIdx, off, count };
	}
}

uint64_t HashAnchorKey(const char *text, bool isTag)
{
	uint64_t h = isTag ? 14695981039346656037ull : 1099511628211ull;
	for (const unsigned char *p = reinterpret_cast<const unsigned char *>(text); *p; ++p) {
		h ^= static_cast<uint64_t>(*p);
		h *= 1099511628211ull;
	}
	return h ? h : 1ull;
}

// Two-pass 1-to-1 bijective motion matcher:
// Prevents duplicate 3D text labels (e.g. multiple simultaneous "47" damage informers) from colliding on a single
// text-hash slot and teleporting/slingshotting across each other at 20 Hz!
void MatchBatchAnchorMotion(gfx::WorldTextAnchor *anchors, uint32_t count, bool isTag,
                            AnchorPrevEntry *prevArr, uint32_t &prevCount, uint64_t &prevFrame,
                            AnchorPrevEntry *currArr, uint32_t &currCount, uint64_t &currFrame)
{
	const uint64_t curFrame = g_dev ? g_dev->CurrentFrameId() : UINT64_MAX;
	// Rotate curr -> prev strictly ONCE per SimFrame so multiple Begin/End passes in the same frame
	// (e.g. CText3DLabels + CChatBubble + standalone CLabel::Draw) never clobber prevArr or disable interp!
	if (curFrame != UINT64_MAX && currFrame != curFrame) {
		if (currFrame + 1u == curFrame) {
			prevCount = currCount;
			prevFrame = currFrame;
			if (prevCount > 0u) {
				memcpy(prevArr, currArr, sizeof(AnchorPrevEntry) * prevCount);
				for (uint32_t j = 0; j < prevCount; ++j)
					prevArr[j].used = false;
			}
		} else {
			prevCount = 0u;
			prevFrame = UINT64_MAX;
		}
		currCount = 0u;
		currFrame = curFrame;
	}
	for (uint32_t i = 0; i < count; ++i) {
		anchors[i].negDeltaPos[0] = 0.0f;
		anchors[i].negDeltaPos[1] = 0.0f;
		anchors[i].negDeltaPos[2] = 0.0f;
		g_tmpHashes[i]  = HashAnchorKey(anchors[i].text, isTag);
		g_tmpMatched[i] = 0u;
		g_tmpCarry[i]   = AnchorCarryMeta{};
		g_tmpCarry[i].streamKind = isTag ? 1u : 0u;
	}

	if (IsSubTickInterpActive() && g_dev && prevFrame + 1u == curFrame && prevCount > 0u) {

		// Pass 1: lock exact stationary labels (<= 1 mm) 1-to-1 so static duplicates (e.g. "47") never get stolen.
		for (uint32_t i = 0; i < count; ++i) {
			const uint64_t h = g_tmpHashes[i];
			const uint32_t c = anchors[i].color;
			int bestJ = -1;
			float bestD2 = 1e-6f;
			for (uint32_t j = 0; j < prevCount; ++j) {
				if (prevArr[j].used || prevArr[j].hash != h || prevArr[j].color != c) continue;
				const float dx = prevArr[j].pos[0] - anchors[i].pos[0];
				const float dy = prevArr[j].pos[1] - anchors[i].pos[1];
				const float dz = prevArr[j].pos[2] - anchors[i].pos[2];
				const float d2 = dx * dx + dy * dy + dz * dz;
				if (d2 <= bestD2) { bestD2 = d2; bestJ = static_cast<int>(j); }
			}
			if (bestJ >= 0) {
				prevArr[bestJ].used = true;
				g_tmpMatched[i]     = 1u;
			}
		}

		// Pass 2: bijective nearest-neighbor for moving labels (tight 0.8 m cap on duplicate texts; 12 m on unique tags/labels).
		for (uint32_t i = 0; i < count; ++i) {
			if (g_tmpMatched[i]) continue;
			const uint64_t h = g_tmpHashes[i];
			const uint32_t c = anchors[i].color;
			uint32_t dupCnt = 0u;
			for (uint32_t k = 0; k < count; ++k) {
				if (g_tmpHashes[k] == h && ++dupCnt > 1u) break;
			}
			if (dupCnt <= 1u) {
				uint32_t prevDup = 0u;
				for (uint32_t j = 0; j < prevCount; ++j) {
					if (prevArr[j].hash == h && ++prevDup > 1u) { dupCnt = 2u; break; }
				}
			}
			const bool isDup = (dupCnt > 1u);
			float bestD2 = isDup ? 0.64f : 144.0f;
			int bestJ = -1;
			for (uint32_t j = 0; j < prevCount; ++j) {
				if (prevArr[j].used || prevArr[j].hash != h) continue;
				if (isDup && prevArr[j].color != c) continue;
				const float dx = prevArr[j].pos[0] - anchors[i].pos[0];
				const float dy = prevArr[j].pos[1] - anchors[i].pos[1];
				const float dz = prevArr[j].pos[2] - anchors[i].pos[2];
				const float d2 = dx * dx + dy * dy + dz * dz;
				if (d2 < bestD2) { bestD2 = d2; bestJ = static_cast<int>(j); }
			}
			if (bestJ >= 0) {
				prevArr[bestJ].used = true;
				g_tmpMatched[i]     = 1u;
				if (bestD2 > 1e-6f) {
					anchors[i].negDeltaPos[0] = prevArr[bestJ].pos[0] - anchors[i].pos[0];
					anchors[i].negDeltaPos[1] = prevArr[bestJ].pos[1] - anchors[i].pos[1];
					anchors[i].negDeltaPos[2] = prevArr[bestJ].pos[2] - anchors[i].pos[2];
					if (prevArr[bestJ].hasPrevDelta) {
						g_tmpCarry[i].prevNegDelta[0] = prevArr[bestJ].prevNegDelta[0];
						g_tmpCarry[i].prevNegDelta[1] = prevArr[bestJ].prevNegDelta[1];
						g_tmpCarry[i].prevNegDelta[2] = prevArr[bestJ].prevNegDelta[2];
						g_tmpCarry[i].hasPrevDelta    = 1u;
					}
				}
			}
		}
	}

	if (curFrame != UINT64_MAX) {
		for (uint32_t i = 0; i < count && currCount < kMaxAnchors; ++i) {
			const uint32_t ci = currCount++;
			auto &dst  = currArr[ci];
			dst.hash   = g_tmpHashes[i];
			dst.color  = anchors[i].color;
			dst.pos[0] = anchors[i].pos[0];
			dst.pos[1] = anchors[i].pos[1];
			dst.pos[2] = anchors[i].pos[2];
			dst.prevNegDelta[0] = anchors[i].negDeltaPos[0];
			dst.prevNegDelta[1] = anchors[i].negDeltaPos[1];
			dst.prevNegDelta[2] = anchors[i].negDeltaPos[2];
			const float nd2 = dst.prevNegDelta[0] * dst.prevNegDelta[0] +
			                  dst.prevNegDelta[1] * dst.prevNegDelta[1] +
			                  dst.prevNegDelta[2] * dst.prevNegDelta[2];
			dst.hasPrevDelta = (nd2 > 1e-12f);
			dst.used         = false;
			g_tmpCarry[i].currIdx = static_cast<uint16_t>(ci);
		}
	}
}

bool IsL5Active()
{
	return g_installed && g_dev != nullptr && g_cfg.worldTextGpu &&
	       SentinelLevel() >= DegradeLevel::kL5FullUltra &&
	       g_dev->IsRenderingToMainTarget();
}

void CopyAnchorText(char dst[160], const char *src)
{
	size_t i = 0;
	for (; i < 159u && src[i] != '\0'; ++i)
		dst[i] = src[i];
	dst[i] = '\0';
}

void StageLabelSeh(const float *pos, const char *text, uint32_t color, int shadow, uint8_t testLos)
{
	__try {
		if (!pos || !text || text[0] == '\0' || g_labelCount >= kMaxAnchors) return;
		gfx::WorldTextAnchor &a = g_labelStaged[g_labelCount];
		a.pos[0] = pos[0];
		a.pos[1] = pos[1];
		a.pos[2] = pos[2];
		a.color  = ((color & 0xFF000000u) == 0u) ? (color | 0xFF000000u) : color;
		a.flags  = shadow ? gfx::kWorldTextFlagShadow : 0u;
		CopyAnchorText(a.text, text);

		sim::LosRayInput &ray = g_labelRays[g_labelCount];
		ray.target[0] = pos[0];
		ray.target[1] = pos[1];
		ray.target[2] = pos[2];
		ray.testLos   = (testLos != 0);
		++g_labelCount;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		SentinelStepDown("WorldTextBridge label stage fault");
	}
}

void FlushLabelsSeh()
{
	__try {
		if (g_labelCount == 0 || !g_dev) return;
		MatchBatchAnchorMotion(g_labelStaged, g_labelCount, false,
		                       g_prevLabels, g_prevLabelCount, g_prevLabelFrame,
		                       g_currLabels, g_currLabelCount, g_currLabelFrame);
		float eye[3]{};
		if (!g_dev->GetLast3DEyePos(eye)) return;

		sim::PureStaticLosQueryBatch(eye, g_labelRays, g_labelCount, g_labelVis);

		uint32_t outCnt = 0;
		for (uint32_t i = 0; i < g_labelCount; ++i) {
			if (g_labelVis[i]) {
				if (outCnt != i) {
					g_labelStaged[outCnt] = g_labelStaged[i];
					g_tmpCarry[outCnt]    = g_tmpCarry[i];
				}
				++outCnt;
			}
		}
		if (outCnt > 0) {
			const uint32_t sIdx = g_dev->SubmitWorldTextBatch(g_labelStaged, outCnt);
			RecordSubmittedWtBatch(g_dev->CurrentFrameId(), sIdx, g_tmpCarry, outCnt);
		}
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		SentinelStepDown("WorldTextBridge label flush fault");
	}
}

void StageTagSeh(const float *pos, const char *text, uint32_t color, float dist)
{
	__try {
		if (!pos || !text || text[0] == '\0' || g_tagCount >= kMaxAnchors) return;
		gfx::WorldTextAnchor &a = g_tagStaged[g_tagCount];
		a.pos[0] = pos[0];
		a.pos[1] = pos[1];
		// Exact samp.dll CPlayerTags::DrawLabel & DrawHealthBar world-Z anchor (0x686D6/0x686F7 & 0x689CE/0x689F1).
		a.pos[2] = pos[2] + 0.20f + dist * 0.0475f;
		a.color  = ((color & 0xFF000000u) == 0u) ? (color | 0xFF000000u) : color;
		a.flags  = gfx::kWorldTextFlagShadow | gfx::kWorldTextFlagNameTag;
		CopyAnchorText(a.text, text);
		++g_tagCount;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		SentinelStepDown("WorldTextBridge nametag stage fault");
	}
}

void StageHealthBarSeh(const float *pos, float health, float armor, float dist)
{
	__try {
		if (!pos || health <= 0.0f || g_hpCount >= kMaxAnchors) return;
		gfx::WorldTextAnchor &a = g_hpStaged[g_hpCount];
		a.pos[0] = pos[0];
		a.pos[1] = pos[1];
		a.pos[2] = pos[2] + 0.20f + dist * 0.0475f;
		a.negDeltaPos[0] = a.negDeltaPos[1] = a.negDeltaPos[2] = 0.0f;
		a.color   = 0xFFFFFFFFu;
		a.flags   = gfx::kWorldTextFlagHealthBar;
		a.health  = health;
		a.armor   = armor;
		a.text[0] = '\0';
		++g_hpCount;
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		SentinelStepDown("WorldTextBridge healthbar stage fault");
	}
}

void FlushHealthBarsSeh()
{
	__try {
		if (g_hpCount == 0 || !g_dev) return;
		if (IsSubTickInterpActive()) {
			const uint64_t cf = g_dev->CurrentFrameId();
			if (cf != g_hpCurrFrame) {
				if (g_hpCurrFrame + 1u == cf) {
					g_hpPrevCount = g_hpCurrCount;
					g_hpPrevFrame = g_hpCurrFrame;
					for (uint32_t i = 0; i < g_hpPrevCount; ++i) {
						g_hpPrev[i]      = g_hpCurr[i];
						g_hpPrev[i].used = false;
					}
				} else {
					g_hpPrevCount = 0;
					g_hpPrevFrame = UINT64_MAX;
				}
				g_hpCurrCount = 0;
				g_hpCurrFrame = cf;
			}
			for (uint32_t hi = 0; hi < g_hpCount; ++hi) {
				auto &a = g_hpStaged[hi];
				g_tmpCarry[hi] = AnchorCarryMeta{};
				g_tmpCarry[hi].streamKind = 2u;
				bool matched = false;
				if (cf == g_recentTagFrame) {
					for (uint32_t i = 0; i < g_recentTagCount; ++i) {
						const auto &rt = g_recentTags[i];
						const float dx = rt.pos[0] - a.pos[0];
						const float dy = rt.pos[1] - a.pos[1];
						const float dz = rt.pos[2] - a.pos[2];
						if (dx * dx + dy * dy + dz * dz < 1e-4f) {
							a.negDeltaPos[0] = rt.negDelta[0];
							a.negDeltaPos[1] = rt.negDelta[1];
							a.negDeltaPos[2] = rt.negDelta[2];
							if (rt.hasPrevDelta) {
								g_tmpCarry[hi].prevNegDelta[0] = rt.prevNegDelta[0];
								g_tmpCarry[hi].prevNegDelta[1] = rt.prevNegDelta[1];
								g_tmpCarry[hi].prevNegDelta[2] = rt.prevNegDelta[2];
								g_tmpCarry[hi].hasPrevDelta    = 1u;
							}
							matched = true;
							break;
						}
					}
				}
				if (!matched && g_hpPrevFrame + 1u == cf) {
					int bestIdx = -1;
					float bestD2 = 16.0f;
					for (uint32_t i = 0; i < g_hpPrevCount; ++i) {
						if (g_hpPrev[i].used) continue;
						const float dx = g_hpPrev[i].pos[0] - a.pos[0];
						const float dy = g_hpPrev[i].pos[1] - a.pos[1];
						const float dz = g_hpPrev[i].pos[2] - a.pos[2];
						const float d2 = dx * dx + dy * dy + dz * dz;
						if (d2 < bestD2) { bestD2 = d2; bestIdx = static_cast<int>(i); }
					}
					if (bestIdx >= 0) {
						g_hpPrev[bestIdx].used = true;
						a.negDeltaPos[0] = g_hpPrev[bestIdx].pos[0] - a.pos[0];
						a.negDeltaPos[1] = g_hpPrev[bestIdx].pos[1] - a.pos[1];
						a.negDeltaPos[2] = g_hpPrev[bestIdx].pos[2] - a.pos[2];
						if (g_hpPrev[bestIdx].hasPrevDelta) {
							g_tmpCarry[hi].prevNegDelta[0] = g_hpPrev[bestIdx].prevNegDelta[0];
							g_tmpCarry[hi].prevNegDelta[1] = g_hpPrev[bestIdx].prevNegDelta[1];
							g_tmpCarry[hi].prevNegDelta[2] = g_hpPrev[bestIdx].prevNegDelta[2];
							g_tmpCarry[hi].hasPrevDelta    = 1u;
						}
					}
				}
				if (g_hpCurrCount < 256u) {
					const uint32_t ci = g_hpCurrCount++;
					auto &c = g_hpCurr[ci];
					c.pos[0] = a.pos[0]; c.pos[1] = a.pos[1]; c.pos[2] = a.pos[2];
					c.prevNegDelta[0] = a.negDeltaPos[0];
					c.prevNegDelta[1] = a.negDeltaPos[1];
					c.prevNegDelta[2] = a.negDeltaPos[2];
					c.hasPrevDelta    = (a.negDeltaPos[0] * a.negDeltaPos[0] +
					                     a.negDeltaPos[1] * a.negDeltaPos[1] +
					                     a.negDeltaPos[2] * a.negDeltaPos[2]) > 1e-12f;
					c.frameId = cf; c.used = false;
					g_tmpCarry[hi].currIdx = static_cast<uint16_t>(ci);
				}
			}
		}
		const uint32_t sIdx = g_dev->SubmitWorldTextBatch(g_hpStaged, g_hpCount);
		if (IsSubTickInterpActive())
			RecordSubmittedWtBatch(g_dev->CurrentFrameId(), sIdx, g_tmpCarry, g_hpCount);
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		SentinelStepDown("WorldTextBridge healthbar flush fault");
	}
}

void FlushTagsSeh()
{
	__try {
		if (g_tagCount == 0 || !g_dev) return;
		MatchBatchAnchorMotion(g_tagStaged, g_tagCount, true,
		                       g_prevTags, g_prevTagCount, g_prevTagFrame,
		                       g_currTags, g_currTagCount, g_currTagFrame);
		const uint64_t cf = g_dev->CurrentFrameId();
		g_recentTagFrame = cf;
		g_recentTagCount = (g_tagCount < kMaxAnchors) ? g_tagCount : kMaxAnchors;
		for (uint32_t i = 0; i < g_recentTagCount; ++i) {
			auto &rt = g_recentTags[i];
			const auto &a = g_tagStaged[i];
			rt.pos[0] = a.pos[0]; rt.pos[1] = a.pos[1]; rt.pos[2] = a.pos[2];
			rt.negDelta[0] = a.negDeltaPos[0]; rt.negDelta[1] = a.negDeltaPos[1]; rt.negDelta[2] = a.negDeltaPos[2];
			rt.prevNegDelta[0] = g_tmpCarry[i].prevNegDelta[0];
			rt.prevNegDelta[1] = g_tmpCarry[i].prevNegDelta[1];
			rt.prevNegDelta[2] = g_tmpCarry[i].prevNegDelta[2];
			rt.hasPrevDelta    = (g_tmpCarry[i].hasPrevDelta != 0u);
		}
		const uint32_t sIdx = g_dev->SubmitWorldTextBatch(g_tagStaged, g_tagCount);
		RecordSubmittedWtBatch(cf, sIdx, g_tmpCarry, g_tagCount);
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		SentinelStepDown("WorldTextBridge nametag flush fault");
	}
}

void __fastcall hkLabelBegin(void *self, void *edx)
{
	if (IsL5Active()) {
		g_labelCount  = 0;
		g_inLabelPass = true;
		return;
	}
	g_inLabelPass = false;
	g_origLabelBegin(self, edx);
}

void __fastcall hkLabelDraw(void *self, void *edx, const float *pos, const char *text,
                            uint32_t color, int shadow, uint8_t testLos)
{
	if (g_inLabelPass) {
		if (IsL5Active())
			StageLabelSeh(pos, text, color, shadow, testLos);
		return;
	}
	if (IsL5Active()) {
		// Standalone CLabel::Draw outside Begin/End (e.g. CChatBubble on some SA-MP versions):
		// route through GPU WorldTextBatch so chat bubbles interpolate smoothly at 3000 FPS instead of 2D 100 Hz!
		g_labelCount = 0;
		StageLabelSeh(pos, text, color, shadow, testLos);
		FlushLabelsSeh();
		g_labelCount = 0;
		return;
	}
	g_origLabelDraw(self, edx, pos, text, color, shadow, testLos);
}

void __fastcall hkLabelEnd(void *self, void *edx)
{
	if (g_inLabelPass) {
		g_inLabelPass = false;
		if (IsL5Active())
			FlushLabelsSeh();
		g_labelCount = 0;
		return;
	}
	g_origLabelEnd(self, edx);
}

void __fastcall hkTagBegin(void *self, void *edx)
{
	if (IsL5Active()) {
		g_tagCount  = 0;
		g_inTagPass = true;
		return;
	}
	g_inTagPass = false;
	g_origTagBegin(self, edx);
}

void __fastcall hkTagDraw(void *self, void *edx, const float *pos, const char *text,
                          uint32_t color, float dist, int bDrawStatus, int status)
{
	if (g_inTagPass) {
		if (IsL5Active())
			StageTagSeh(pos, text, color, dist);
		return;
	}
	g_origTagDraw(self, edx, pos, text, color, dist, bDrawStatus, status);
}

void __fastcall hkTagEnd(void *self, void *edx)
{
	if (g_inTagPass) {
		g_inTagPass = false;
		if (IsL5Active())
			FlushTagsSeh();
		g_tagCount = 0;
		return;
	}
	g_origTagEnd(self, edx);
}

void __fastcall hkHealthBarDraw(void *self, void *edx, const float *pos, float health, float armor, float dist)
{
	if (IsL5Active()) {
		StageHealthBarSeh(pos, health, armor, dist);
		return;
	}
	g_origHealthBarDraw(self, edx, pos, health, armor, dist);
}

void __fastcall hkHealthBarEnd(void *self, void *edx)
{
	if (g_origHealthBarEnd)
		g_origHealthBarEnd(self, edx);
	if (g_hpCount > 0) {
		if (IsL5Active())
			FlushHealthBarsSeh();
		g_hpCount = 0;
	}
}

} // namespace

bool TryActivateWorldTextL5(gfx::ProxyD3D11Device9 *dev)
{
	if (g_installed) return true;
	if (!dev || !g_cfg.worldTextGpu) return false;
	if (GetModuleHandleA("clientside.dll") != nullptr) {
		if (!g_scanAttempted) {
			g_scanAttempted = true;
			LogInfo("WorldTextL5: Radmir clientside.dll detected (hooks CLabel::Begin/Draw) -> staying at L4");
		}
		return false;
	}
	if (SentinelLevel() < DegradeLevel::kL4UniversalUltra) return false;
	if (g_scanAttempted && !GetModuleHandleA("samp.dll") && !GetModuleHandleA("azmp.dll")) return false;

	const SampInfo &si = ScanSampModule();
	if (!si.detected) return false;
	if (g_scanAttempted) return false;
	g_scanAttempted = true;

	if (!si.hasLabelHooks || si.labelDrawPatchLen < 5) {
		LogInfo("WorldTextL5: samp.dll Tier-2 label pattern not matched -> staying at L4");
		return false;
	}

	g_dev = dev;
	const uint8_t expBegin[5] = { 0x8B, 0x41, 0x04, 0x85, 0xC0 };
	const uint8_t expEnd[5]   = { 0x8B, 0x41, 0x04, 0x85, 0xC0 };
	if (!PatchTrampoline(si.fnLabelBegin, 5, expBegin, reinterpret_cast<void *>(&hkLabelBegin),
	                     reinterpret_cast<void **>(&g_origLabelBegin)) ||
	    !PatchTrampoline(si.fnLabelEnd, 5, expEnd, reinterpret_cast<void *>(&hkLabelEnd),
	                     reinterpret_cast<void **>(&g_origLabelEnd)) ||
	    !PatchTrampoline(si.fnLabelDraw, si.labelDrawPatchLen, si.labelDrawPrologue,
	                     reinterpret_cast<void *>(&hkLabelDraw),
	                     reinterpret_cast<void **>(&g_origLabelDraw))) {
		LogWarn("WorldTextL5: failed to patch CLabel trampolines -> staying at L4");
		return false;
	}

	if (si.hasNameTagHooks && si.tagDrawPatchLen >= 5) {
		const uint8_t expTBegin[5] = { 0x8B, 0x41, 0x08, 0x85, 0xC0 };
		const uint8_t expTEnd[5]   = { 0x8B, 0x41, 0x08, 0x85, 0xC0 };
		if (PatchTrampoline(si.fnTagBegin, 5, expTBegin, reinterpret_cast<void *>(&hkTagBegin),
		                    reinterpret_cast<void **>(&g_origTagBegin)) &&
		    PatchTrampoline(si.fnTagEnd, 5, expTEnd, reinterpret_cast<void *>(&hkTagEnd),
		                    reinterpret_cast<void **>(&g_origTagEnd)) &&
		    PatchTrampoline(si.fnTagDraw, si.tagDrawPatchLen, si.tagDrawPrologue,
		                    reinterpret_cast<void *>(&hkTagDraw),
		                    reinterpret_cast<void **>(&g_origTagDraw))) {
			g_hasNameTags = true;
		}
	}

	if (si.hasHealthBarHooks && si.hpBarPatchLen >= 5 && si.hpBarEndPatchLen >= 5) {
		if (PatchTrampoline(si.fnTagHealthBar, si.hpBarPatchLen, si.hpBarPrologue,
		                    reinterpret_cast<void *>(&hkHealthBarDraw),
		                    reinterpret_cast<void **>(&g_origHealthBarDraw)) &&
		    PatchTrampoline(si.fnTagHealthBarEnd, si.hpBarEndPatchLen, si.hpBarEndPrologue,
		                    reinterpret_cast<void *>(&hkHealthBarEnd),
		                    reinterpret_cast<void **>(&g_origHealthBarEnd))) {
			g_hasHealthBars = true;
		}
	}

	g_installed = true;
	SentinelPromoteToL5();
	LogInfo("WorldTextL5: active (3DLabels=1 NameTags=%d HealthBars=%d ParallelLOS=%d FLA=%d)",
	        g_hasNameTags ? 1 : 0, g_hasHealthBars ? 1 : 0, SentinelEnv().hasFLA ? 0 : 1, SentinelEnv().hasFLA ? 1 : 0);
	return true;
}

void PatchWorldTextHandoffUPrev(gfx::ProxyD3D11Device9 *dev, float uPrev)
{
	if (!dev || !g_installed || g_wtFramePatchId != dev->CurrentFrameId() || g_wtFrameBatchCount == 0u)
		return;
	const bool applyCarry = (fabsf(uPrev) > 1e-4f);
	for (uint32_t bi = 0; bi < g_wtFrameBatchCount; ++bi) {
		const auto &b = g_wtFrameBatches[bi];
		uint32_t cnt = 0;
		gfx::WorldTextAnchor *anchors = dev->GetSubmittedWorldTextSlice(b.sliceIdx, cnt);
		if (!anchors) continue;
		const uint32_t n = (cnt < b.count) ? cnt : b.count;
		for (uint32_t i = 0; i < n; ++i) {
			auto &a = anchors[i];
			const auto &m = g_wtFrameMetas[b.metaOff + i];
			const float d2 = a.negDeltaPos[0] * a.negDeltaPos[0] +
			                 a.negDeltaPos[1] * a.negDeltaPos[1] +
			                 a.negDeltaPos[2] * a.negDeltaPos[2];
			const bool moved = (d2 > 1e-12f);
			if (moved && applyCarry && m.hasPrevDelta) {
				a.negDeltaPos[0] += uPrev * m.prevNegDelta[0];
				a.negDeltaPos[1] += uPrev * m.prevNegDelta[1];
				a.negDeltaPos[2] += uPrev * m.prevNegDelta[2];
			}
			if (m.currIdx != 0xFFFFu) {
				if (m.streamKind == 0u && m.currIdx < g_currLabelCount) {
					auto &dst = g_currLabels[m.currIdx];
					dst.prevNegDelta[0] = a.negDeltaPos[0]; dst.prevNegDelta[1] = a.negDeltaPos[1]; dst.prevNegDelta[2] = a.negDeltaPos[2];
					dst.hasPrevDelta = moved;
				} else if (m.streamKind == 1u && m.currIdx < g_currTagCount) {
					auto &dst = g_currTags[m.currIdx];
					dst.prevNegDelta[0] = a.negDeltaPos[0]; dst.prevNegDelta[1] = a.negDeltaPos[1]; dst.prevNegDelta[2] = a.negDeltaPos[2];
					dst.hasPrevDelta = moved;
				} else if (m.streamKind == 2u && m.currIdx < g_hpCurrCount) {
					auto &dst = g_hpCurr[m.currIdx];
					dst.prevNegDelta[0] = a.negDeltaPos[0]; dst.prevNegDelta[1] = a.negDeltaPos[1]; dst.prevNegDelta[2] = a.negDeltaPos[2];
					dst.hasPrevDelta = moved;
				}
			}
		}
	}
	g_wtFrameBatchCount = 0u;
	g_wtFrameMetaCount  = 0u;
}

void ShutdownWorldTextL5()
{
	g_installed         = false;
	g_dev               = nullptr;
	g_wtFrameBatchCount = 0u;
	g_wtFrameMetaCount  = 0u;
	g_wtFramePatchId    = UINT64_MAX;
}

} // namespace mc::retained
