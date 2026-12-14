// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "debug_session.h"
#include "../retained/local_live_pose.h"
#include "debug_cpu_profiler.h"

#include <windows.h>

#include <atomic>
#include <cstdio>
#include <cstring>

namespace mc {

namespace {

static constexpr uint32_t kMaxBuckets    = 16u;
static constexpr uint32_t kMaxExecSpikes = 24u;
static constexpr uint32_t kMaxSimCpuTop  = 10u;

struct BucketEntry {
	char     key[44]{};
	uint32_t count = 0;
	float    sumMs = 0.0f;
	float    maxMs = 0.0f;
};

struct ExecSlowEntry {
	uint32_t frameSeq  = 0;
	bool     isReplay  = false;
	float    totMs     = 0.0f;
	float    upBufMs   = 0.0f;
	uint32_t cUpBuf    = 0;
	float    upTexMs   = 0.0f;
	uint32_t cUpTex    = 0;
	float    retUpMs   = 0.0f;
	uint32_t cRetUp    = 0;
	float    retRMs    = 0.0f;
	float    retSMs    = 0.0f;
	float    retIMs    = 0.0f;
	float    retWMs    = 0.0f;
	uint32_t passDraws = 0;
	uint32_t arenaKB   = 0;
};

SRWLOCK       g_extraLock = SRWLOCK_INIT;
BucketEntry   g_fontBuckets[kMaxBuckets]{};
uint32_t      g_fontBucketCnt = 0;
BucketEntry   g_texBuckets[kMaxBuckets]{};
uint32_t      g_texBucketCnt = 0;
uint32_t      g_texTotalCnt  = 0;
float         g_texTotalMs   = 0.0f;
float         g_texMaxMs     = 0.0f;
ExecSlowEntry g_execSpikes[kMaxExecSpikes]{};
uint32_t      g_execSpikeCnt = 0;
uint32_t      g_execSpikeTot = 0;

std::atomic<uint64_t> g_passTot{ 0 }, g_passRhw{ 0 }, g_passStrip{ 0 };
std::atomic<uint64_t> g_passTex1{ 0 }, g_passCust{ 0 }, g_passOff{ 0 }, g_passOther{ 0 };

struct SimCpuAgg {
	uint32_t n = 0;
	double   workSum = 0, paceSum = 0, gameSum = 0, sceneSum = 0, endPreSum = 0, presSum = 0, waitSum = 0, texCrSum = 0, texUpSum = 0;
	float    workMax = 0, gameMax = 0, sceneMax = 0, endPreMax = 0, presMax = 0, waitMax = 0;
	uint32_t over4ms = 0, over8ms = 0, waitOver1ms = 0;
	DebugSimCpuSample top[kMaxSimCpuTop]{};
	uint32_t topCnt = 0;
};
SimCpuAgg g_simCpu{};

struct MotionAgg {
	uint32_t frames = 0;
	uint64_t movingSum = 0;
	uint32_t movingMax = 0, wheelFbTot = 0, snapsTot = 0, carryFrames = 0;
	double   uPrevAbsSum = 0.0;
	float    uPrevMin = 10.0f, uPrevMax = -10.0f;
	float    maxCarryCm = 0.0f, maxCarryDeg = 0.0f;
};
MotionAgg g_motionAgg{};

struct HiZCullSample {
	uint32_t submitted = 0;
	uint32_t drawn     = 0;
	float    cullPct   = 0.0f;
	bool     twoPhase  = false;
};
struct WorldTexIntegrityAgg {
	uint32_t      cullN = 0, cullGe80 = 0, cullGe80Big = 0;
	double        cullPctSum = 0.0;
	float         cullPctMax = 0.0f;
	HiZCullSample worstCull[6]{};
	uint32_t      worstCullCnt = 0;
	uint32_t      cpuHiZN = 0, cpuHiZNan = 0;
	float         cpuMinZ = 2.0f, cpuMaxZ = -1.0f;
	double        cpuAvgZSum = 0.0, cpuNzSum = 0.0, cpuGe99Sum = 0.0;
	uint64_t      sbPath[5]{};
	uint64_t      sbReplay = 0, fastCam = 0, visPrevClr = 0, cpuCutCulled = 0;
};
WorldTexIntegrityAgg g_wtiAgg{};
std::atomic<uint64_t> g_texPoolEvt[8]{};
std::atomic<uint64_t> g_texUpPath[3]{};
std::atomic<uint64_t> g_sbPath[5]{};
std::atomic<uint64_t> g_sbReplay{ 0 }, g_sbFastCam{ 0 }, g_sbVisPrevClr{ 0 }, g_sbCpuCutCulled{ 0 };

struct PoseGlitchSample {
	uint8_t kind = 0; // 0=PED, 1=SKIN, 2=WEAP, 3=VEH
	uint8_t boneIdx = 0;
	bool    isRev = false, isFlip = false;
	float   dtMs = 0.0f, alpha = 0.0f, ageMs = 0.0f, dPosCm = 0.0f, dDeg = 0.0f, extraCm = 0.0f;
	float   score = 0.0f;
};
struct W2dTagSample {
	bool     isRhw = false, isVertsOnly = false;
	float    minX = 0, minY = 0, maxX = 0, maxY = 0;
	uint32_t prims = 0, ancKind = 0, ancId = 0, hits = 0;
};
struct WeaponScrollSample {
	uint8_t evKind = 0; // 0=defer, 1=inject, 2=slotChange
	int8_t  prevSlot = -1, newSlot = -1;
	bool    inSub = false, padDis = false, wUp = false, wDn = false, cL = false, cR = false;
};
struct WeaponScrollAgg {
	uint32_t           deferCnt = 0, injectCnt = 0, slotOrig = 0, slotSub = 0, padDisCnt = 0;
	uint32_t           wUpCnt = 0, wDnCnt = 0, cLCnt = 0, cRCnt = 0;
	WeaponScrollSample samples[16]{};
	uint32_t           sampleCnt = 0;
};
WeaponScrollAgg g_scrollAgg{};
struct PoseW2dAgg {
	uint32_t         glitchTot[4]{};
	PoseGlitchSample worstGlitch[8]{};
	uint32_t         worstGlitchCnt = 0;
	uint64_t         w2dSupHud = 0, w2dXhairGuard = 0, w2dClOverflow = 0;
	uint64_t         w2dTagRhw = 0, w2dTagVOnly = 0, w2dTagOrtho = 0;
	uint64_t         w2dTagByKind[5]{};
	W2dTagSample     w2dSamples[8]{};
	uint32_t         w2dSampleCnt = 0;
};
PoseW2dAgg g_pwAgg{};

void AddBucketLocked(BucketEntry *arr, uint32_t &cnt, const char *key, float ms)
{
	if (!key || !key[0]) key = "?";
	for (uint32_t i = 0; i < cnt; ++i) {
		if (strcmp(arr[i].key, key) == 0) {
			++arr[i].count;
			arr[i].sumMs += ms;
			if (ms > arr[i].maxMs) arr[i].maxMs = ms;
			return;
		}
	}
	if (cnt < kMaxBuckets) {
		auto &e = arr[cnt++];
		_snprintf_s(e.key, sizeof(e.key), _TRUNCATE, "%s", key);
		e.count = 1u;
		e.sumMs = ms;
		e.maxMs = ms;
	}
}

} // namespace

std::atomic<bool> g_simInPaceSleep{ false };

void DebugSessionExtraReset(bool enableSampler)
{
	AcquireSRWLockExclusive(&g_extraLock);
	g_fontBucketCnt = 0;
	g_texBucketCnt  = 0;
	g_texTotalCnt   = 0;
	g_texTotalMs    = 0.0f;
	g_texMaxMs      = 0.0f;
	g_execSpikeCnt  = 0;
	g_execSpikeTot  = 0;
	g_simCpu        = {};
	g_motionAgg     = {};
	g_wtiAgg        = {};
	g_pwAgg         = {};
	g_scrollAgg     = {};
	ReleaseSRWLockExclusive(&g_extraLock);
	mc::retained::ResetLocalLivePoseStats();
	for (auto &a : g_texPoolEvt) a.store(0, std::memory_order_relaxed);
	for (auto &a : g_texUpPath)  a.store(0, std::memory_order_relaxed);
	for (auto &a : g_sbPath)     a.store(0, std::memory_order_relaxed);
	g_sbReplay.store(0, std::memory_order_relaxed);
	g_sbFastCam.store(0, std::memory_order_relaxed);
	g_sbVisPrevClr.store(0, std::memory_order_relaxed);
	g_sbCpuCutCulled.store(0, std::memory_order_relaxed);
	if (enableSampler) StartCpuProfiler(GetCurrentThreadId());
	else               StopCpuProfiler();
	g_passTot.store(0, std::memory_order_relaxed);
	g_passRhw.store(0, std::memory_order_relaxed);
	g_passStrip.store(0, std::memory_order_relaxed);
	g_passTex1.store(0, std::memory_order_relaxed);
	g_passCust.store(0, std::memory_order_relaxed);
	g_passOff.store(0, std::memory_order_relaxed);
	g_passOther.store(0, std::memory_order_relaxed);
}

void DebugSessionRecordFontFallback(const char *reason, uint32_t fmtFlags)
{
	if (!IsDebugSessionActive())
		return;
	char key[44]{};
	if (fmtFlags != 0u)
		_snprintf_s(key, sizeof(key), _TRUNCATE, "%s(0x%X)", reason ? reason : "?", fmtFlags);
	else
		_snprintf_s(key, sizeof(key), _TRUNCATE, "%s", reason ? reason : "?");
	AcquireSRWLockExclusive(&g_extraLock);
	AddBucketLocked(g_fontBuckets, g_fontBucketCnt, key, 0.0f);
	ReleaseSRWLockExclusive(&g_extraLock);
}

void DebugSessionRecordTexCreate(uint32_t w, uint32_t h, uint32_t fmt, uint32_t mips, float ms)
{
	if (!IsDebugSessionActive())
		return;
	char key[44]{};
	_snprintf_s(key, sizeof(key), _TRUNCATE, "%ux%u_0x%X_m%u", w, h, fmt, mips);
	AcquireSRWLockExclusive(&g_extraLock);
	++g_texTotalCnt;
	g_texTotalMs += ms;
	if (ms > g_texMaxMs) g_texMaxMs = ms;
	AddBucketLocked(g_texBuckets, g_texBucketCnt, key, ms);
	ReleaseSRWLockExclusive(&g_extraLock);
}

void DebugSessionRecordPassthrough(bool isRhw, bool hasCustShader, bool hasTex1, bool isStrip, bool isOffRt)
{
	if (!IsDebugSessionActive())
		return;
	g_passTot.fetch_add(1u, std::memory_order_relaxed);
	if (isOffRt)            g_passOff.fetch_add(1u, std::memory_order_relaxed);
	else if (isRhw)         g_passRhw.fetch_add(1u, std::memory_order_relaxed);
	else if (hasCustShader) g_passCust.fetch_add(1u, std::memory_order_relaxed);
	else if (hasTex1)       g_passTex1.fetch_add(1u, std::memory_order_relaxed);
	else if (isStrip)       g_passStrip.fetch_add(1u, std::memory_order_relaxed);
	else                    g_passOther.fetch_add(1u, std::memory_order_relaxed);
}

void DebugSessionRecordExecSlow(uint32_t frameSeq, bool isReplay, float totMs, float upBufMs, uint32_t cUpBuf,
                                float upTexMs, uint32_t cUpTex, float retUpMs, uint32_t cRetUp,
                                float retRMs, float retSMs, float retIMs, float retWMs,
                                uint32_t passDraws, uint32_t arenaKB)
{
	if (!IsDebugSessionActive())
		return;
	AcquireSRWLockExclusive(&g_extraLock);
	++g_execSpikeTot;
	if (g_execSpikeCnt < kMaxExecSpikes) {
		g_execSpikes[g_execSpikeCnt++] = {
			frameSeq, isReplay, totMs, upBufMs, cUpBuf, upTexMs, cUpTex,
			retUpMs, cRetUp, retRMs, retSMs, retIMs, retWMs, passDraws, arenaKB
		};
	}
	ReleaseSRWLockExclusive(&g_extraLock);
}

void DebugSessionRecordSimCpu(const DebugSimCpuSample &s)
{
	if (!IsDebugSessionActive()) return;
	AcquireSRWLockExclusive(&g_extraLock);
	auto &a = g_simCpu;
	++a.n;
	a.workSum   += s.workMs;     a.paceSum  += s.paceMs;
	a.gameSum   += s.gameMs;     a.sceneSum += s.sceneMs;
	a.endPreSum += s.endToPreMs; a.presSum  += s.presentMs;
	a.waitSum   += s.waitSlotMs; a.texCrSum += s.texCrMs; a.texUpSum += s.texUpMs;
	if (s.workMs     > a.workMax)   a.workMax   = s.workMs;
	if (s.gameMs     > a.gameMax)   a.gameMax   = s.gameMs;
	if (s.sceneMs    > a.sceneMax)  a.sceneMax  = s.sceneMs;
	if (s.endToPreMs > a.endPreMax) a.endPreMax = s.endToPreMs;
	if (s.presentMs  > a.presMax)   a.presMax   = s.presentMs;
	if (s.waitSlotMs > a.waitMax)   a.waitMax   = s.waitSlotMs;
	if (s.workMs     >= 4.0f) ++a.over4ms;
	if (s.workMs     >= 8.0f) ++a.over8ms;
	if (s.waitSlotMs >= 1.0f) ++a.waitOver1ms;
	if (a.topCnt < kMaxSimCpuTop) {
		a.top[a.topCnt++] = s;
	} else {
		uint32_t minIdx = 0u;
		for (uint32_t i = 1u; i < kMaxSimCpuTop; ++i)
			if (a.top[i].workMs < a.top[minIdx].workMs) minIdx = i;
		if (s.workMs > a.top[minIdx].workMs) a.top[minIdx] = s;
	}
	ReleaseSRWLockExclusive(&g_extraLock);
}

void DebugSessionRecordMotionFrame(uint32_t movingCnt, uint32_t wheelFb, uint32_t snaps,
                                   float uPrev, float maxCarryCm, float maxCarryDeg)
{
	if (!IsDebugSessionActive()) return;
	AcquireSRWLockExclusive(&g_extraLock);
	auto &m = g_motionAgg;
	++m.frames;
	m.movingSum  += movingCnt;
	if (movingCnt > m.movingMax) m.movingMax = movingCnt;
	m.wheelFbTot += wheelFb;
	m.snapsTot   += snaps;
	if (uPrev < m.uPrevMin) m.uPrevMin = uPrev;
	if (uPrev > m.uPrevMax) m.uPrevMax = uPrev;
	const float au = (uPrev < 0.0f) ? -uPrev : uPrev;
	m.uPrevAbsSum += au;
	if (au > 1e-4f && movingCnt > 0u) ++m.carryFrames;
	if (maxCarryCm  > m.maxCarryCm)  m.maxCarryCm  = maxCarryCm;
	if (maxCarryDeg > m.maxCarryDeg) m.maxCarryDeg = maxCarryDeg;
	ReleaseSRWLockExclusive(&g_extraLock);
}

void DebugSessionRecordHiZCullSample(uint32_t submitted, uint32_t drawn, float cullPct, bool twoPhase)
{
	if (!IsDebugSessionActive()) return;
	AcquireSRWLockExclusive(&g_extraLock);
	++g_wtiAgg.cullN;
	g_wtiAgg.cullPctSum += cullPct;
	if (cullPct > g_wtiAgg.cullPctMax) g_wtiAgg.cullPctMax = cullPct;
	if (cullPct >= 80.0f) {
		++g_wtiAgg.cullGe80;
		if (submitted >= 64u) ++g_wtiAgg.cullGe80Big;
	}
	const HiZCullSample s{ submitted, drawn, cullPct, twoPhase };
	if (g_wtiAgg.worstCullCnt < 6u) {
		g_wtiAgg.worstCull[g_wtiAgg.worstCullCnt++] = s;
	} else {
		uint32_t minIdx = 0;
		for (uint32_t i = 1; i < 6u; ++i)
			if (g_wtiAgg.worstCull[i].cullPct < g_wtiAgg.worstCull[minIdx].cullPct) minIdx = i;
		if (cullPct > g_wtiAgg.worstCull[minIdx].cullPct) g_wtiAgg.worstCull[minIdx] = s;
	}
	ReleaseSRWLockExclusive(&g_extraLock);
}

void DebugSessionRecordCpuHiZDepth(float minZ, float avgZ, float maxZ, float nonZeroPct, float ge099Pct, uint32_t nanCnt)
{
	if (!IsDebugSessionActive()) return;
	AcquireSRWLockExclusive(&g_extraLock);
	++g_wtiAgg.cpuHiZN;
	g_wtiAgg.cpuHiZNan += nanCnt;
	if (minZ < g_wtiAgg.cpuMinZ) g_wtiAgg.cpuMinZ = minZ;
	if (maxZ > g_wtiAgg.cpuMaxZ) g_wtiAgg.cpuMaxZ = maxZ;
	g_wtiAgg.cpuAvgZSum += avgZ;
	g_wtiAgg.cpuNzSum   += nonZeroPct;
	g_wtiAgg.cpuGe99Sum += ge099Pct;
	ReleaseSRWLockExclusive(&g_extraLock);
}

void DebugSessionRecordSbExec(uint8_t hiZPath, bool isReplay, bool fastCam, bool visPrevCleared, uint32_t cpuHiZCutCulled)
{
	if (!IsDebugSessionActive()) return;
	if (hiZPath < 5u) g_sbPath[hiZPath].fetch_add(1u, std::memory_order_relaxed);
	if (isReplay) g_sbReplay.fetch_add(1u, std::memory_order_relaxed);
	if (fastCam) g_sbFastCam.fetch_add(1u, std::memory_order_relaxed);
	if (visPrevCleared) g_sbVisPrevClr.fetch_add(1u, std::memory_order_relaxed);
	if (cpuHiZCutCulled) g_sbCpuCutCulled.fetch_add(cpuHiZCutCulled, std::memory_order_relaxed);
}

void DebugSessionRecordWeaponScroll(uint8_t evKind, int8_t prevSlot, int8_t newSlot, bool inSubtick,
                                    bool padDisabled, bool wheelUp, bool wheelDn, bool cycL, bool cycR)
{
	if (!IsDebugSessionActive()) return;
	AcquireSRWLockExclusive(&g_extraLock);
	auto &s = g_scrollAgg;
	if (evKind == 0u) ++s.deferCnt;
	else if (evKind == 1u) ++s.injectCnt;
	else if (evKind == 2u) { if (inSubtick) ++s.slotSub; else ++s.slotOrig; }
	if (padDisabled) ++s.padDisCnt;
	if (wheelUp) ++s.wUpCnt;
	if (wheelDn) ++s.wDnCnt;
	if (cycL) ++s.cLCnt;
	if (cycR) ++s.cRCnt;
	if (s.sampleCnt < 16u)
		s.samples[s.sampleCnt++] = { evKind, prevSlot, newSlot, inSubtick, padDisabled, wheelUp, wheelDn, cycL, cycR };
	ReleaseSRWLockExclusive(&g_extraLock);
}

void DebugSessionRecordTexPoolEvent(uint8_t kind)
{
	if (!IsDebugSessionActive() || kind >= 8u) return;
	g_texPoolEvt[kind].fetch_add(1, std::memory_order_relaxed);
}

void DebugSessionRecordTexUploadPath(uint8_t kind)
{
	if (!IsDebugSessionActive() || kind >= 3u) return;
	g_texUpPath[kind].fetch_add(1, std::memory_order_relaxed);
}

void DebugSessionRecordPoseGlitch(uint8_t kind, float dtMs, float alpha, float ageMs, float dPosCm, float dDeg,
                                  uint8_t boneIdx, bool isRev, bool isFlip, float extraCm)
{
	if (!IsDebugSessionActive() || kind >= 4u) return;
	const float score = dPosCm * 3.0f + dDeg * 1.5f + extraCm * 5.0f + (isRev ? 40.0f : 0.0f) + (isFlip ? 50.0f : 0.0f);
	const PoseGlitchSample s{ kind, boneIdx, isRev, isFlip, dtMs, alpha, ageMs, dPosCm, dDeg, extraCm, score };
	AcquireSRWLockExclusive(&g_extraLock);
	++g_pwAgg.glitchTot[kind];
	if (g_pwAgg.worstGlitchCnt < 8u) {
		g_pwAgg.worstGlitch[g_pwAgg.worstGlitchCnt++] = s;
	} else {
		uint32_t minIdx = 0u;
		for (uint32_t i = 1u; i < 8u; ++i)
			if (g_pwAgg.worstGlitch[i].score < g_pwAgg.worstGlitch[minIdx].score) minIdx = i;
		if (score > g_pwAgg.worstGlitch[minIdx].score) g_pwAgg.worstGlitch[minIdx] = s;
	}
	ReleaseSRWLockExclusive(&g_extraLock);
}

void DebugSessionRecordW2dEvent(uint8_t evKind, bool isRhw, bool isVertsOnly, float minX, float minY,
                                float maxX, float maxY, uint32_t prims, uint32_t ancKind, uint32_t ancId)
{
	if (!IsDebugSessionActive()) return;
	AcquireSRWLockExclusive(&g_extraLock);
	if (evKind == 0u) ++g_pwAgg.w2dSupHud;
	else if (evKind == 1u) ++g_pwAgg.w2dXhairGuard;
	else if (evKind == 2u) ++g_pwAgg.w2dClOverflow;
	else if (evKind == 3u) {
		if (isRhw) ++g_pwAgg.w2dTagRhw;
		else if (isVertsOnly) ++g_pwAgg.w2dTagVOnly;
		else ++g_pwAgg.w2dTagOrtho;
		if (ancKind < 5u) ++g_pwAgg.w2dTagByKind[ancKind];
		if (isRhw || isVertsOnly) {
			bool merged = false;
			for (uint32_t i = 0u; i < g_pwAgg.w2dSampleCnt; ++i) {
				auto &sm = g_pwAgg.w2dSamples[i];
				if (sm.isRhw == isRhw && sm.isVertsOnly == isVertsOnly && sm.ancKind == ancKind &&
				    sm.minX - 24.0f <= minX && sm.maxX + 24.0f >= maxX &&
				    sm.minY - 24.0f <= minY && sm.maxY + 24.0f >= maxY) {
					++sm.hits; merged = true; break;
				}
			}
			if (!merged && g_pwAgg.w2dSampleCnt < 8u)
				g_pwAgg.w2dSamples[g_pwAgg.w2dSampleCnt++] = { isRhw, isVertsOnly, minX, minY, maxX, maxY, prims, ancKind, ancId, 1u };
		}
	}
	ReleaseSRWLockExclusive(&g_extraLock);
}

void DebugSessionExtraAppendFlags(std::string &out, int &flags)
{
	const auto lp = mc::retained::ReadLocalLivePoseStats();
	PoseW2dAgg pw{};
	AcquireSRWLockShared(&g_extraLock);
	pw = g_pwAgg;
	ReleaseSRWLockShared(&g_extraLock);
	char line[256]{};
	if (lp.pedPosRev > 0u || lp.pedBoneRev > 3u || lp.pedFlipSnaps > 0u || lp.pedMaxBoneDeg >= 25.0f) {
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  [PED-SKIN-JITTER] posRev=%u boneRev=%u flipSnaps=%u maxJump=%.1fcm maxBone=%.1fdeg bone>=8=%u stale=%.1fms\n",
		            lp.pedPosRev, lp.pedBoneRev, lp.pedFlipSnaps, lp.pedMaxJumpCm, lp.pedMaxBoneDeg, lp.pedBoneJumpGe8, lp.pedMaxStaleMs);
		out += line; ++flags;
	}
	if (lp.weapHandMaxDriftCm >= 2.0f || lp.weapSeqMisses > 0u || lp.weapPosRev > 0u) {
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  [WEAP-DETACH] handDrift=%.1fcm posRev=%u seqMiss=%u maxJump=%.1fcm maxAng=%.1fdeg\n",
		            lp.weapHandMaxDriftCm, lp.weapPosRev, lp.weapSeqMisses, lp.weapMaxJumpCm, lp.weapMaxAngDeg);
		out += line; ++flags;
	}
	if (lp.vehPosRev > 0u || lp.vehAngRev > 0u || lp.vehSeqMisses > 0u) {
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  [VEH-JITTER] posRev=%u angRev=%u seqMiss=%u maxJump=%.1fcm maxAng=%.1fdeg\n",
		            lp.vehPosRev, lp.vehAngRev, lp.vehSeqMisses, lp.vehMaxJumpCm, lp.vehMaxAngDeg);
		out += line; ++flags;
	}
	if (pw.w2dClOverflow > 0u || pw.w2dTagRhw > 50u) {
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  [W2D-HUD-TAG] rhwTagged=%llu vOnlyTagged=%llu clOverflow=%llu xhairGuarded=%llu supHud=%llu\n",
		            static_cast<unsigned long long>(pw.w2dTagRhw), static_cast<unsigned long long>(pw.w2dTagVOnly),
		            static_cast<unsigned long long>(pw.w2dClOverflow), static_cast<unsigned long long>(pw.w2dXhairGuard),
		            static_cast<unsigned long long>(pw.w2dSupHud));
		out += line; ++flags;
	}
}

void DebugSessionExtraAppendReport(std::string &out)
{
	BucketEntry   fnt[kMaxBuckets]{}, tex[kMaxBuckets]{};
	uint32_t      fntCnt = 0, texCnt = 0, texTot = 0;
	float         texTotMs = 0.0f, texMaxMs = 0.0f;
	ExecSlowEntry spk[kMaxExecSpikes]{};
	uint32_t      spkCnt = 0, spkTot = 0;

	SimCpuAgg simCpu{};
	MotionAgg motAgg{};
	WorldTexIntegrityAgg wti{};
	PoseW2dAgg pw{};
	WeaponScrollAgg sc{};
	AcquireSRWLockShared(&g_extraLock);
	fntCnt = g_fontBucketCnt; memcpy(fnt, g_fontBuckets, sizeof(BucketEntry) * fntCnt);
	texCnt = g_texBucketCnt;  memcpy(tex, g_texBuckets,  sizeof(BucketEntry) * texCnt);
	texTot = g_texTotalCnt; texTotMs = g_texTotalMs; texMaxMs = g_texMaxMs;
	spkCnt = g_execSpikeCnt; spkTot = g_execSpikeTot; memcpy(spk, g_execSpikes, sizeof(ExecSlowEntry) * spkCnt);
	simCpu = g_simCpu;
	motAgg = g_motionAgg;
	wti    = g_wtiAgg;
	pw     = g_pwAgg;
	sc     = g_scrollAgg;
	ReleaseSRWLockShared(&g_extraLock);

	const uint64_t pTot   = g_passTot.load(std::memory_order_relaxed);
	const uint64_t pOff   = g_passOff.load(std::memory_order_relaxed);
	const uint64_t pRhw   = g_passRhw.load(std::memory_order_relaxed);
	const uint64_t pCust  = g_passCust.load(std::memory_order_relaxed);
	const uint64_t pTex1  = g_passTex1.load(std::memory_order_relaxed);
	const uint64_t pStrip = g_passStrip.load(std::memory_order_relaxed);
	const uint64_t pOther = g_passOther.load(std::memory_order_relaxed);

	char line[320]{};
	out += "[7b. DEEP BOTTLENECK BREAKDOWN]\n";
	if (pTot > 0) {
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  Passthrough (Sim): total=%llu | 2D_RHW=%llu | 3D_Tex1/Env=%llu | 3D_Strip=%llu | 3D_CustShd=%llu | 3D_Other=%llu | OffRT=%llu\n",
		            static_cast<unsigned long long>(pTot), static_cast<unsigned long long>(pRhw),
		            static_cast<unsigned long long>(pTex1), static_cast<unsigned long long>(pStrip),
		            static_cast<unsigned long long>(pCust), static_cast<unsigned long long>(pOther),
		            static_cast<unsigned long long>(pOff));
		out += line;
	}
	if (fntCnt > 0) {
		out += "  FontAtlas GDI fallbacks:";
		for (uint32_t i = 0; i < fntCnt; ++i) {
			_snprintf_s(line, sizeof(line), _TRUNCATE, " %s=%u", fnt[i].key, fnt[i].count);
			out += line;
		}
		out += "\n";
	}
	if (texTot > 0) {
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  CreateTexture2D (Sim): total=%u sum=%.1fms max=%.2fms |",
		            texTot, texTotMs, texMaxMs);
		out += line;
		for (uint32_t i = 0; i < texCnt; ++i) {
			_snprintf_s(line, sizeof(line), _TRUNCATE, " %s=%u(%.1fms)", tex[i].key, tex[i].count, tex[i].sumMs);
			out += line;
		}
		out += "\n";
	}
	if (spkTot > 0) {
		_snprintf_s(line, sizeof(line), _TRUNCATE, "  ExecSlow (>5ms, %u logged / %u total):\n", spkCnt, spkTot);
		out += line;
		for (uint32_t i = 0; i < spkCnt; ++i) {
			const auto &e = spk[i];
			const float retDr = e.retRMs + e.retSMs + e.retIMs + e.retWMs;
			const float other = e.totMs - (e.upBufMs + e.upTexMs + e.retUpMs + retDr);
			_snprintf_s(line, sizeof(line), _TRUNCATE,
			            "    seq=%u rep=%d tot=%.1fms | upBuf=%.1f(%u) upTex=%.1f(%u) retUp=%.1f(%u) retDr=%.1f(r=%.1f s=%.1f i=%.1f w=%.1f) other=%.1f | pass=%u arena=%uKB\n",
			            e.frameSeq, e.isReplay ? 1 : 0, e.totMs, e.upBufMs, e.cUpBuf, e.upTexMs, e.cUpTex,
			            e.retUpMs, e.cRetUp, retDr, e.retRMs, e.retSMs, e.retIMs, e.retWMs, other, e.passDraws, e.arenaKB);
			out += line;
		}
	}
	if (simCpu.n > 0u) {
		const double invN = 1.0 / static_cast<double>(simCpu.n);
		out += "\n[7d. SIM CPU PHASE BREAKDOWN]\n";
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  Ticks=%u | Work=%.2fms (max=%.2f >=4ms:%u >=8ms:%u) | PaceSleep=%.2fms | WaitSlot=%.2fms (max=%.2f >=1ms:%u)\n",
		            simCpu.n, simCpu.workSum * invN, simCpu.workMax, simCpu.over4ms, simCpu.over8ms,
		            simCpu.paceSum * invN, simCpu.waitSum * invN, simCpu.waitMax, simCpu.waitOver1ms);
		out += line;
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  Phases(avg/max ms): Game+List=%.2f/%.2f | Scene3D+HUD=%.2f/%.2f | End->Pres=%.2f/%.2f | Present=%.2f/%.2f | TexCr=%.2f TexUp=%.2f\n",
		            simCpu.gameSum * invN, simCpu.gameMax, simCpu.sceneSum * invN, simCpu.sceneMax,
		            simCpu.endPreSum * invN, simCpu.endPreMax, simCpu.presSum * invN, simCpu.presMax,
		            simCpu.texCrSum * invN, simCpu.texUpSum * invN);
		out += line;
		for (uint32_t i = 0; i < simCpu.topCnt; ++i) {
			for (uint32_t j = i + 1u; j < simCpu.topCnt; ++j)
				if (simCpu.top[j].workMs > simCpu.top[i].workMs) { const auto t = simCpu.top[i]; simCpu.top[i] = simCpu.top[j]; simCpu.top[j] = t; }
		}
		if (simCpu.topCnt > 0u) {
			out += "  Worst Sim CPU Ticks (by active WorkMs):\n";
			for (uint32_t i = 0; i < simCpu.topCnt; ++i) {
				const auto &t = simCpu.top[i];
				_snprintf_s(line, sizeof(line), _TRUNCATE,
				            "    #%02u f=%llu work=%.2fms (pace=%.1f) | game=%.2f scene=%.2f end2pre=%.2f pres=%.2f wait=%.2f texCr=%.2f texUp=%.2f | r=%u p=%u\n",
				            i + 1u, static_cast<unsigned long long>(t.frameId), t.workMs, t.paceMs,
				            t.gameMs, t.sceneMs, t.endToPreMs, t.presentMs, t.waitSlotMs, t.texCrMs, t.texUpMs, t.rigid, t.pass);
				out += line;
			}
		}
	}
	if (motAgg.frames > 0u) {
		const double invM = 1.0 / static_cast<double>(motAgg.frames);
		out += "\n[7e. MOTION / VEHICLE INTERP FORENSICS]\n";
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  Frames=%u | Moving(avg=%.1f max=%u) | WheelParentFB=%u Snaps=%u | C0CarryFrames=%u | uPrev(min=%.3f avgAbs=%.3f max=%.3f) | MaxCarry=%.2fcm / %.2fdeg\n",
		            motAgg.frames, static_cast<double>(motAgg.movingSum) * invM, motAgg.movingMax,
		            motAgg.wheelFbTot, motAgg.snapsTot, motAgg.carryFrames,
		            motAgg.uPrevMin, motAgg.uPrevAbsSum * invM, motAgg.uPrevMax,
		            motAgg.maxCarryCm, motAgg.maxCarryDeg);
		out += line;
	}
	const double avgWorkMs = (simCpu.n > 0u) ? (simCpu.workSum / static_cast<double>(simCpu.n)) : 0.0;
	AppendCpuProfilerReport(out, avgWorkMs);

	const uint64_t tpHit = g_texPoolEvt[0].load(std::memory_order_relaxed);
	const uint64_t tpPro = g_texPoolEvt[1].load(std::memory_order_relaxed);
	const uint64_t tpRev = g_texPoolEvt[2].load(std::memory_order_relaxed);
	const uint64_t tpMip = g_texPoolEvt[3].load(std::memory_order_relaxed);
	const uint64_t tpEvi = g_texPoolEvt[4].load(std::memory_order_relaxed);
	const uint64_t tpBud = g_texPoolEvt[5].load(std::memory_order_relaxed);
	const uint64_t tpUnb = g_texPoolEvt[6].load(std::memory_order_relaxed);
	const uint64_t tpFai = g_texPoolEvt[7].load(std::memory_order_relaxed);
	const uint64_t tuStZ = g_texUpPath[0].load(std::memory_order_relaxed);
	const uint64_t tuDtZ = g_texUpPath[1].load(std::memory_order_relaxed);
	const uint64_t tuArn = g_texUpPath[2].load(std::memory_order_relaxed);
	if (wti.cullN > 0u || wti.cpuHiZN > 0u || tpHit > 0u || tuStZ + tuDtZ + tuArn > 0u) {
		out += "\n[7j. WORLD / TEXTURE / HIZ INTEGRITY FORENSICS]\n";
		if (wti.cullN > 0u) {
			_snprintf_s(line, sizeof(line), _TRUNCATE,
			            "  HiZCull: n=%u avg=%.1f%% max=%.1f%% >=80%%=%u (big>=64:%u) | worst:",
			            wti.cullN, wti.cullPctSum / static_cast<double>(wti.cullN), wti.cullPctMax,
			            wti.cullGe80, wti.cullGe80Big);
			out += line;
			for (uint32_t i = 0; i < wti.worstCullCnt; ++i) {
				const auto &s = wti.worstCull[i];
				_snprintf_s(line, sizeof(line), _TRUNCATE, " [%u/%u=%.0f%% %s]",
				            s.drawn, s.submitted, s.cullPct, s.twoPhase ? "2P" : "1P");
				out += line;
			}
			out += "\n";
		}
		if (wti.cpuHiZN > 0u) {
			const double invH = 1.0 / static_cast<double>(wti.cpuHiZN);
			_snprintf_s(line, sizeof(line), _TRUNCATE,
			            "  CpuHiZDepth: n=%u min=%.4f avg=%.4f max=%.4f nonZero=%.1f%% >=0.99=%.1f%% NaN=%u | cutCulled=%llu\n",
			            wti.cpuHiZN, wti.cpuMinZ, wti.cpuAvgZSum * invH, wti.cpuMaxZ,
			            wti.cpuNzSum * invH, wti.cpuGe99Sum * invH, wti.cpuHiZNan,
			            static_cast<unsigned long long>(g_sbCpuCutCulled.load(std::memory_order_relaxed)));
			out += line;
		}
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  SbPaths(Dir/Reuse/Flick/2P/1P)=%llu/%llu/%llu/%llu/%llu rep=%llu fastCam=%llu visPrevClr=%llu\n",
		            static_cast<unsigned long long>(g_sbPath[0].load(std::memory_order_relaxed)),
		            static_cast<unsigned long long>(g_sbPath[1].load(std::memory_order_relaxed)),
		            static_cast<unsigned long long>(g_sbPath[2].load(std::memory_order_relaxed)),
		            static_cast<unsigned long long>(g_sbPath[3].load(std::memory_order_relaxed)),
		            static_cast<unsigned long long>(g_sbPath[4].load(std::memory_order_relaxed)),
		            static_cast<unsigned long long>(g_sbReplay.load(std::memory_order_relaxed)),
		            static_cast<unsigned long long>(g_sbFastCam.load(std::memory_order_relaxed)),
		            static_cast<unsigned long long>(g_sbVisPrevClr.load(std::memory_order_relaxed)));
		out += line;
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  TexArrayPool: hit=%llu promote=%llu revUpd=%llu mipMig=%llu evict=%llu budgetSkip=%llu unbucket=%llu fail=%llu | TexUp(stZC/detZC/arena)=%llu/%llu/%llu\n",
		            static_cast<unsigned long long>(tpHit), static_cast<unsigned long long>(tpPro),
		            static_cast<unsigned long long>(tpRev), static_cast<unsigned long long>(tpMip),
		            static_cast<unsigned long long>(tpEvi), static_cast<unsigned long long>(tpBud),
		            static_cast<unsigned long long>(tpUnb), static_cast<unsigned long long>(tpFai),
		            static_cast<unsigned long long>(tuStZ), static_cast<unsigned long long>(tuDtZ),
		            static_cast<unsigned long long>(tuArn));
		out += line;
	}
	{
		const auto lp = mc::retained::ReadLocalLivePoseStats();
		if (lp.origSyncs > 0u || lp.subPublishes > 0u || lp.pedHits > 0u || lp.vehHits > 0u) {
			_snprintf_s(line, sizeof(line), _TRUNCATE,
			            "\n[7k. LOCAL LIVE POSE (100Hz SUBTICK) FORENSICS]\n"
			            "  Syncs: orig=%u subPub=%u | Ped(hit=%u miss=%u maxJump=%.1fcm >=3cm:%u posRev=%u extrap=%u maxStale=%.1fms)\n",
			            lp.origSyncs, lp.subPublishes, lp.pedHits, lp.pedMisses, lp.pedMaxJumpCm,
			            lp.pedJumpGe3cm, lp.pedPosRev, lp.pedExtrapCnt, lp.pedMaxStaleMs);
			out += line;
			_snprintf_s(line, sizeof(line), _TRUNCATE,
			            "  SkinBones: maxDeg=%.1fdeg >=8deg:%u boneRev=%u flipSnaps=%u | "
			            "Weap(hit=%u seqMiss=%u slots=%u maxJump=%.1fcm maxAng=%.1fdeg posRev=%u handDrift=%.1fcm)\n",
			            lp.pedMaxBoneDeg, lp.pedBoneJumpGe8, lp.pedBoneRev, lp.pedFlipSnaps,
			            lp.weapHits, lp.weapSeqMisses, lp.weapSlotsMax, lp.weapMaxJumpCm,
			            lp.weapMaxAngDeg, lp.weapPosRev, lp.weapHandMaxDriftCm);
			out += line;
			_snprintf_s(line, sizeof(line), _TRUNCATE,
			            "  Veh(hit=%u seqMiss=%u slots=%u maxJump=%.1fcm maxAng=%.1fdeg posRev=%u angRev=%u) | GlitchTot(PED/SKIN/WEAP/VEH)=%u/%u/%u/%u\n",
			            lp.vehHits, lp.vehSeqMisses, lp.vehSlotsMax, lp.vehMaxJumpCm, lp.vehMaxAngDeg, lp.vehPosRev, lp.vehAngRev,
			            pw.glitchTot[0], pw.glitchTot[1], pw.glitchTot[2], pw.glitchTot[3]);
			out += line;
			for (uint32_t i = 0u; i < pw.worstGlitchCnt; ++i)
				for (uint32_t j = i + 1u; j < pw.worstGlitchCnt; ++j)
					if (pw.worstGlitch[j].score > pw.worstGlitch[i].score) { const auto t = pw.worstGlitch[i]; pw.worstGlitch[i] = pw.worstGlitch[j]; pw.worstGlitch[j] = t; }
			if (pw.worstGlitchCnt > 0u) {
				static constexpr const char *kKindNames[4] = { "PED", "SKIN", "WEAP", "VEH" };
				out += "  Worst Pose/Skin/Veh Glitches:\n";
				for (uint32_t i = 0u; i < pw.worstGlitchCnt; ++i) {
					const auto &g = pw.worstGlitch[i];
					_snprintf_s(line, sizeof(line), _TRUNCATE,
					            "    #%02u %-4s dt=%.2fms a=%.2f age=%.1fms dPos=%.1fcm dDeg=%.1fdeg b=%u rev=%d flip=%d handDrift=%.1fcm\n",
					            i + 1u, kKindNames[g.kind & 3u], g.dtMs, g.alpha, g.ageMs, g.dPosCm, g.dDeg,
					            static_cast<unsigned>(g.boneIdx), g.isRev ? 1 : 0, g.isFlip ? 1 : 0, g.extraCm);
					out += line;
				}
			}
		}
	}
	if (pw.w2dSupHud > 0u || pw.w2dXhairGuard > 0u || pw.w2dClOverflow > 0u ||
	    pw.w2dTagRhw > 0u || pw.w2dTagVOnly > 0u || pw.w2dTagOrtho > 0u) {
		out += "\n[7l. WORLD2D / HUD REPROJ FORENSICS]\n";
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  Guards: supHud=%llu xhairGuarded=%llu clOverflow=%llu | Tagged: RHW=%llu vOnly=%llu Ortho=%llu | AncKind(0/Calc/Ped/Veh/Epi)=%llu/%llu/%llu/%llu/%llu\n",
		            static_cast<unsigned long long>(pw.w2dSupHud), static_cast<unsigned long long>(pw.w2dXhairGuard),
		            static_cast<unsigned long long>(pw.w2dClOverflow), static_cast<unsigned long long>(pw.w2dTagRhw),
		            static_cast<unsigned long long>(pw.w2dTagVOnly), static_cast<unsigned long long>(pw.w2dTagOrtho),
		            static_cast<unsigned long long>(pw.w2dTagByKind[0]), static_cast<unsigned long long>(pw.w2dTagByKind[1]),
		            static_cast<unsigned long long>(pw.w2dTagByKind[2]), static_cast<unsigned long long>(pw.w2dTagByKind[3]),
		            static_cast<unsigned long long>(pw.w2dTagByKind[4]));
		out += line;
		if (pw.w2dSampleCnt > 0u) {
			out += "  Sample Tagged RHW/vOnly Clusters:\n";
			for (uint32_t i = 0u; i < pw.w2dSampleCnt; ++i) {
				const auto &sm = pw.w2dSamples[i];
				_snprintf_s(line, sizeof(line), _TRUNCATE,
				            "    [%u] %s box=(%.0f..%.0f,%.0f..%.0f) p=%u ancK=%u ancId=%u hits=%u\n",
				            i, sm.isRhw ? "RHW" : "vOnly", sm.minX, sm.maxX, sm.minY, sm.maxY,
				            sm.prims, sm.ancKind, sm.ancId, sm.hits);
				out += line;
			}
		}
	}
	if (sc.deferCnt > 0u || sc.injectCnt > 0u || sc.slotOrig > 0u || sc.slotSub > 0u || sc.padDisCnt > 0u) {
		out += "\n[7m. WEAPON SCROLL / SUBTICK INPUT FORENSICS]\n";
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  Scroll: defer=%u inject=%u slotChg(orig=%u sub=%u) padDis=%u | Inputs(wUp/wDn/cycL/cycR)=%u/%u/%u/%u\n",
		            sc.deferCnt, sc.injectCnt, sc.slotOrig, sc.slotSub, sc.padDisCnt,
		            sc.wUpCnt, sc.wDnCnt, sc.cLCnt, sc.cRCnt);
		out += line;
		static constexpr const char *kEvNames[3] = { "DEFER", "INJECT", "SLOT" };
		for (uint32_t i = 0u; i < sc.sampleCnt; ++i) {
			const auto &e = sc.samples[i];
			_snprintf_s(line, sizeof(line), _TRUNCATE,
			            "    [%02u] %-6s slot=%d->%d sub=%d padDis=%d w=%d/%d cyc=%d/%d\n",
			            i + 1u, kEvNames[(e.evKind < 3u) ? e.evKind : 0u],
			            static_cast<int>(e.prevSlot), static_cast<int>(e.newSlot),
			            e.inSub ? 1 : 0, e.padDis ? 1 : 0, e.wUp ? 1 : 0, e.wDn ? 1 : 0,
			            e.cL ? 1 : 0, e.cR ? 1 : 0);
			out += line;
		}
	}
	out += "\n";
}

} // namespace mc
