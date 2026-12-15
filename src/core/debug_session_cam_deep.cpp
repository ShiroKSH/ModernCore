// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "debug_session_cam_deep.h"
#include "debug_session.h"

#include <atomic>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <windows.h>

namespace mc {

namespace {

constexpr float kPi       = 3.14159265358979323846f;
constexpr float kTwoPi    = 6.28318530717958647692f;
constexpr float kRadToDeg = 57.29577951308232f;
constexpr uint32_t kSubRingSz = 24u;
constexpr uint32_t kJudRingSz = 24u;

inline float WrapPiD(float a)
{
	while (a >  kPi) a -= kTwoPi;
	while (a < -kPi) a += kTwoPi;
	return a;
}

struct SubRow {
	uint64_t fId = 0;
	uint8_t  rej = 0;
	bool     preR = false, inTr = false, trA = false, ign = false;
	int16_t  mode = 0;
	float    trFrac = 0, dtMs = 0, dtG = 0, perMs = 0, uP = 0;
	int32_t  dx = 0, dy = 0;
	float    actY = 0, predY = 0, nmY = 0, entY = 0, w = 1, liveG = 1;
};

struct JudRow {
	uint64_t fId = 0;
	uint8_t  tag = 0; // 0=REP, 1=SUB, 2=SIM
	int16_t  mode = 0;
	bool     inTr = false, trA = false, ign = false;
	float    dEvalMs = 0, a = 0, uC = 0, dYaw = 0, velErr = 0, dPos = 0, pedDrf = -1;
	int32_t  dLx = 0, lDx = 0;
	float    lAng = 0, nmY = 0, entY = 0;
};

struct BucketAgg {
	uint64_t cnt = 0, velGt025 = 0, velGt050 = 0;
	float    maxDYaw = 0, maxVelErr = 0, maxDPos = 0;
};

struct PaceSlotAgg {
	uint64_t cnt = 0;
	double   dEvalSum = 0, dPresSum = 0, leadSum = 0, execSum = 0, presSum = 0, gpuSum = 0;
	float    dEvalMax = 0, dPresMax = 0, leadMin = 1e9f, leadMax = -1e9f, maxPhaseDiff = 0;
};

struct DeepState {
	int64_t  qpcFreq = 10000000LL;

	// Subtick stats
	uint64_t subCalls = 0, subPreCalls = 0, subOk = 0, subRej[5]{};
	uint64_t subTrTicks = 0, subTrAnalytic = 0, subEntOffCnt = 0, subIgnCnt = 0;
	double   subDtSum = 0, subDtGSum = 0, subPerSum = 0, subUPrevSum = 0, preGapSum = 0;
	uint64_t subDtCnt = 0, preGapCnt = 0;
	float    subDtMin = 1e9f, subDtMax = 0, subDtGMin = 1e9f, subDtGMax = 0, preGapMax = 0;
	float    subPerMax = 0, subUPrevMin = 1e9f, subUPrevMax = -1e9f;
	float    maxNmSteady = 0, maxNmTrans = 0, maxResidYaw = 0, maxEntOff = 0;
	SubRow   subRing[kSubRingSz]{};
	uint32_t subHead = 0, subCnt = 0;
	SubRow   worstSub[kSubRingSz]{};
	uint32_t worstSubCnt = 0, worstSubPost = 0;
	float    bestSubScore = 0.0f;

	// Render cam continuity / judder stats
	BucketAgg bkt[6]{}; // 0=SIM_st,1=SIM_tr,2=SUB_st,3=SUB_tr,4=REP_st,5=REP_tr
	uint64_t wrongWayCnt = 0, pedDriftCnt = 0, pedDriftGe2 = 0;
	double   pedDriftSum = 0;
	float    pedDriftMax = 0;
	bool     hasPrevR = false;
	uint64_t prevFId = 0;
	int64_t  prevEvalQpc = 0, prevSubPubQpc = 0;
	float    prevYaw = 0, prevPos[3]{}, prevVelYaw = 0;
	int32_t  prevLiveDx = 0, prevDLx = 0;
	bool     hasPrevVel = false;
	JudRow   judRing[kJudRingSz]{};
	uint32_t judHead = 0, judCnt = 0;
	JudRow   worstJud[kJudRingSz]{};
	uint32_t worstJudCnt = 0, worstJudPost = 0;
	float    bestJudScore = 0.0f;
	JudRow   worstWw[kJudRingSz]{};
	uint32_t worstWwCnt = 0, worstWwPost = 0;
	float    bestWwScore = 0.0f;

	// Present / frame-pacing phase profile (0=NEW_SIM, 1=REP#1, 2=REP#2, 3=REP#3, 4=REP#4+)
	PaceSlotAgg pace[5]{};
	uint32_t    repAfterSim = 0;
	int64_t     prevPresEvalQpc = 0, prevPresEndQpc = 0;
};

SRWLOCK   g_deepLock = SRWLOCK_INIT;
DeepState g_ds{};

// Lock-free atomics for high-frequency RawInput / ReplayCL / LeafCapture counters
std::atomic<uint64_t> g_rawPktTot{ 0 };
std::atomic<uint64_t> g_rawHist[5]{}; // <0.5, 0.5-1.5, 1.5-3, 3-6, >6ms
std::atomic<int64_t>  g_rawPrevQpc{ 0 };
std::atomic<uint32_t> g_rawMaxGapUs{ 0 };
std::atomic<uint32_t> g_rawMaxBurst{ 0 };
std::atomic<uint64_t> g_clSkip[7]{};
std::atomic<uint64_t> g_leafRej[8]{};

inline void AtomicMaxU32(std::atomic<uint32_t> &dst, uint32_t v)
{
	uint32_t cur = dst.load(std::memory_order_relaxed);
	while (v > cur && !dst.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
}

} // namespace

void DebugDeepReset()
{
	LARGE_INTEGER fq{};
	QueryPerformanceFrequency(&fq);
	AcquireSRWLockExclusive(&g_deepLock);
	g_ds = DeepState{};
	if (fq.QuadPart > 0) g_ds.qpcFreq = fq.QuadPart;
	ReleaseSRWLockExclusive(&g_deepLock);
	g_rawPktTot.store(0, std::memory_order_relaxed);
	for (auto &a : g_rawHist) a.store(0, std::memory_order_relaxed);
	g_rawPrevQpc.store(0, std::memory_order_relaxed);
	g_rawMaxGapUs.store(0, std::memory_order_relaxed);
	g_rawMaxBurst.store(0, std::memory_order_relaxed);
	for (auto &a : g_clSkip) a.store(0, std::memory_order_relaxed);
	for (auto &a : g_leafRej) a.store(0, std::memory_order_relaxed);
}

void DebugDeepRecordSubtick(const DebugDeepSubtickSample &s)
{
	if (!IsDebugSessionActive()) return;
	AcquireSRWLockExclusive(&g_deepLock);
	auto &d = g_ds;
	++d.subCalls;
	if (s.preRender) ++d.subPreCalls;
	if (s.rejectReason < 5u) ++d.subRej[s.rejectReason];
	if (s.rejectReason == 0u) {
		++d.subOk;
		if (s.inTrans) ++d.subTrTicks;
		if (s.trAnalytic) ++d.subTrAnalytic;
		if (fabsf(s.entOffYDeg) > 0.05f) ++d.subEntOffCnt;
		if (s.mouseIgn) ++d.subIgnCnt;
		if (s.dtMs > 0.01f) {
			d.subDtSum += s.dtMs; ++d.subDtCnt;
			if (s.dtMs < d.subDtMin) d.subDtMin = s.dtMs;
			if (s.dtMs > d.subDtMax) d.subDtMax = s.dtMs;
			if (!s.preRender && d.subCnt > 0u && d.subRing[(d.subHead + kSubRingSz - 1u) % kSubRingSz].preR) {
				d.preGapSum += s.dtMs; ++d.preGapCnt;
				if (s.dtMs > d.preGapMax) d.preGapMax = s.dtMs;
			}
		}
		if (s.dtGameMs > 0.01f) {
			d.subDtGSum += s.dtGameMs;
			if (s.dtGameMs < d.subDtGMin) d.subDtGMin = s.dtGameMs;
			if (s.dtGameMs > d.subDtGMax) d.subDtGMax = s.dtGameMs;
		}
		d.subPerSum += s.perMs; if (s.perMs > d.subPerMax) d.subPerMax = s.perMs;
		d.subUPrevSum += s.uPrev;
		if (s.uPrev < d.subUPrevMin) d.subUPrevMin = s.uPrev;
		if (s.uPrev > d.subUPrevMax) d.subUPrevMax = s.uPrev;
		const float absNm = fabsf(s.nmYDeg);
		const float resid = fabsf(s.actYDeg - s.predYDeg);
		if (s.inTrans) { if (absNm > d.maxNmTrans) d.maxNmTrans = absNm; }
		else           { if (absNm > d.maxNmSteady) d.maxNmSteady = absNm; }
		if (resid > d.maxResidYaw) d.maxResidYaw = resid;
		if (fabsf(s.entOffYDeg) > d.maxEntOff) d.maxEntOff = fabsf(s.entOffYDeg);
	}
	SubRow row{ s.frameId, s.rejectReason, s.preRender, s.inTrans, s.trAnalytic, s.mouseIgn, s.mode,
	            s.trFrac, s.dtMs, s.dtGameMs, s.perMs, s.uPrev, s.subDx, s.subDy,
	            s.actYDeg, s.predYDeg, s.nmYDeg, s.entOffYDeg, s.w, s.liveG };
	d.subRing[d.subHead] = row;
	d.subHead = (d.subHead + 1u) % kSubRingSz;
	if (d.subCnt < kSubRingSz) ++d.subCnt;

	if (d.worstSubPost > 0u && d.worstSubCnt < kSubRingSz) {
		d.worstSub[d.worstSubCnt++] = row;
		--d.worstSubPost;
	}
	const float score = (s.rejectReason >= 2u) ? 50.0f : (fabsf(s.nmYDeg) + fabsf(s.actYDeg - s.predYDeg) * 0.5f);
	if (score > 0.35f && score > d.bestSubScore) {
		d.bestSubScore = score;
		const uint32_t keep = (d.subCnt > (kSubRingSz - 5u)) ? (kSubRingSz - 5u) : d.subCnt;
		d.worstSubCnt = keep;
		for (uint32_t i = 0; i < keep; ++i)
			d.worstSub[i] = d.subRing[(d.subHead + kSubRingSz - keep + i) % kSubRingSz];
		d.worstSubPost = kSubRingSz - keep;
	}
	ReleaseSRWLockExclusive(&g_deepLock);
}

void DebugDeepRecordRenderCam(const DebugDeepRenderCamSample &r)
{
	if (!IsDebugSessionActive()) return;
	AcquireSRWLockExclusive(&g_deepLock);
	auto &d = g_ds;
	const double qToMs = (d.qpcFreq > 0) ? (1000.0 / static_cast<double>(d.qpcFreq)) : 0.0001;
	if (r.pedDriftCm >= 0.0f && r.pedDriftCm < 5000.0f) {
		d.pedDriftSum += r.pedDriftCm; ++d.pedDriftCnt;
		if (r.pedDriftCm > d.pedDriftMax) d.pedDriftMax = r.pedDriftCm;
		if (r.pedDriftCm >= 2.0f) ++d.pedDriftGe2;
	}
	float dEvalMs = 0.0f, dYaw = 0.0f, velErr = 0.0f, dPosCm = 0.0f;
	int32_t dLx = 0;
	uint8_t tag = 0u;
	bool isWrongWay = false;
	if (d.hasPrevR) {
		const bool isSim = (r.frameId != d.prevFId);
		const bool isSub = !isSim && r.useSub && (r.subPubQpc != d.prevSubPubQpc);
		tag = isSim ? 2u : (isSub ? 1u : 0u);
		dEvalMs = static_cast<float>(static_cast<double>(r.evalQpc - d.prevEvalQpc) * qToMs);
		dYaw    = WrapPiD(r.outYaw - d.prevYaw) * kRadToDeg;
		const float dx = r.outPos[0] - d.prevPos[0], dy = r.outPos[1] - d.prevPos[1], dz = r.outPos[2] - d.prevPos[2];
		dPosCm = sqrtf(dx * dx + dy * dy + dz * dz) * 100.0f;
		if (!isSim && !isSub) dLx = r.liveDx - d.prevLiveDx;
		if (!r.snapped && dEvalMs > 0.05f && dEvalMs < 40.0f) {
			if (d.hasPrevVel) velErr = dYaw - d.prevVelYaw * dEvalMs;
			d.prevVelYaw = dYaw / dEvalMs;
			d.hasPrevVel = true;
			const uint32_t bi = (isSim ? 0u : (isSub ? 2u : 4u)) + (r.inTrans ? 1u : 0u);
			auto &bk = d.bkt[bi];
			++bk.cnt;
			const float ay = fabsf(dYaw), av = fabsf(velErr);
			if (ay > bk.maxDYaw) bk.maxDYaw = ay;
			if (av > bk.maxVelErr) bk.maxVelErr = av;
			if (dPosCm > bk.maxDPos) bk.maxDPos = dPosCm;
			if (av > 0.25f) ++bk.velGt025;
			if (av > 0.50f) ++bk.velGt050;
			if (!r.mouseIgn && abs(dLx) >= 4) {
				const float expSign = (static_cast<float>(dLx) * r.scYawSign >= 0.0f) ? 1.0f : -1.0f;
				if (dYaw * expSign < -0.10f) { isWrongWay = true; ++d.wrongWayCnt; }
			}
		} else {
			d.hasPrevVel = false;
		}
	}
	JudRow jr{ r.frameId, tag, r.mode, r.inTrans, r.trAnalytic, r.mouseIgn, dEvalMs, r.alpha, r.uCam,
	           dYaw, velErr, dPosCm, r.pedDriftCm, dLx, r.liveDx, r.liveYDeg, r.nmYDeg, r.entOffYDeg };
	d.judRing[d.judHead] = jr;
	d.judHead = (d.judHead + 1u) % kJudRingSz;
	if (d.judCnt < kJudRingSz) ++d.judCnt;
	if (d.worstJudPost > 0u && d.worstJudCnt < kJudRingSz) { d.worstJud[d.worstJudCnt++] = jr; --d.worstJudPost; }
	if (d.worstWwPost  > 0u && d.worstWwCnt  < kJudRingSz) { d.worstWw[d.worstWwCnt++]   = jr; --d.worstWwPost; }

	const bool usbZeroQuant = (tag == 0u) && ((dLx == 0 && d.prevDLx != 0) || (dLx != 0 && d.prevDLx == 0));
	const float jScore = (!r.snapped && d.hasPrevR && !usbZeroQuant) ? fabsf(velErr) : 0.0f;
	if (jScore > 0.30f && jScore > d.bestJudScore) {
		d.bestJudScore = jScore;
		const uint32_t keep = (d.judCnt > (kJudRingSz - 5u)) ? (kJudRingSz - 5u) : d.judCnt;
		d.worstJudCnt = keep;
		for (uint32_t i = 0; i < keep; ++i)
			d.worstJud[i] = d.judRing[(d.judHead + kJudRingSz - keep + i) % kJudRingSz];
		d.worstJudPost = kJudRingSz - keep;
	}
	if (isWrongWay && fabsf(dYaw) > d.bestWwScore) {
		d.bestWwScore = fabsf(dYaw);
		const uint32_t keep = (d.judCnt > (kJudRingSz - 5u)) ? (kJudRingSz - 5u) : d.judCnt;
		d.worstWwCnt = keep;
		for (uint32_t i = 0; i < keep; ++i)
			d.worstWw[i] = d.judRing[(d.judHead + kJudRingSz - keep + i) % kJudRingSz];
		d.worstWwPost = kJudRingSz - keep;
	}
	d.hasPrevR = true; d.prevFId = r.frameId; d.prevEvalQpc = r.evalQpc; d.prevSubPubQpc = r.subPubQpc;
	d.prevYaw = r.outYaw; d.prevLiveDx = r.liveDx; d.prevDLx = dLx;
	memcpy(d.prevPos, r.outPos, sizeof(d.prevPos));
	ReleaseSRWLockExclusive(&g_deepLock);
}

void DebugDeepRecordPresent(const DebugDeepPresentSample &p)
{
	if (!IsDebugSessionActive()) return;
	AcquireSRWLockExclusive(&g_deepLock);
	auto &d = g_ds;
	const double qToMs = (d.qpcFreq > 0) ? (1000.0 / static_cast<double>(d.qpcFreq)) : 0.0001;
	if (p.isSim) d.repAfterSim = 0u;
	else if (d.repAfterSim < 4u) ++d.repAfterSim;
	const uint32_t si = p.isSim ? 0u : d.repAfterSim;
	auto &a = d.pace[si];
	if (d.prevPresEndQpc > 0 && p.presEndQpc > d.prevPresEndQpc && p.evalQpc > 0) {
		const float dPres = static_cast<float>(static_cast<double>(p.presEndQpc - d.prevPresEndQpc) * qToMs);
		const float dEval = (d.prevPresEvalQpc > 0) ? static_cast<float>(static_cast<double>(p.evalQpc - d.prevPresEvalQpc) * qToMs) : dPres;
		const float lead  = static_cast<float>(static_cast<double>(p.presEndQpc - p.evalQpc) * qToMs);
		const float phDif = fabsf(dEval - dPres);
		if (dPres < 100.0f) {
			++a.cnt;
			a.dEvalSum += dEval; a.dPresSum += dPres; a.leadSum += lead;
			a.execSum += p.execMs; a.presSum += p.presMs; a.gpuSum += p.gpuMs;
			if (dEval > a.dEvalMax) a.dEvalMax = dEval;
			if (dPres > a.dPresMax) a.dPresMax = dPres;
			if (lead  < a.leadMin)  a.leadMin  = lead;
			if (lead  > a.leadMax)  a.leadMax  = lead;
			if (phDif > a.maxPhaseDiff) a.maxPhaseDiff = phDif;
		}
	}
	if (p.evalQpc > 0) d.prevPresEvalQpc = p.evalQpc;
	if (p.presEndQpc > 0) d.prevPresEndQpc = p.presEndQpc;
	ReleaseSRWLockExclusive(&g_deepLock);
}

void DebugDeepRecordRawPacket(int64_t qpcNow, int32_t dx, int32_t dy)
{
	if (!IsDebugSessionActive()) return;
	g_rawPktTot.fetch_add(1u, std::memory_order_relaxed);
	const uint32_t burst = static_cast<uint32_t>((dx < 0 ? -dx : dx) + (dy < 0 ? -dy : dy));
	if (burst > 0u) AtomicMaxU32(g_rawMaxBurst, burst);
	const int64_t prev = g_rawPrevQpc.exchange(qpcNow, std::memory_order_relaxed);
	if (prev > 0 && qpcNow > prev) {
		const int64_t fq = g_ds.qpcFreq;
		const uint32_t us = (fq > 0) ? static_cast<uint32_t>(((qpcNow - prev) * 1000000LL) / fq) : 0u;
		if (us < 50000u) {
			AtomicMaxU32(g_rawMaxGapUs, us);
			const uint32_t bi = (us < 500u) ? 0u : ((us < 1500u) ? 1u : ((us < 3000u) ? 2u : ((us < 6000u) ? 3u : 4u)));
			g_rawHist[bi].fetch_add(1u, std::memory_order_relaxed);
		}
	}
}

void DebugDeepRecordClSkip(uint8_t reason)
{
	if (!IsDebugSessionActive() || reason >= 7u) return;
	g_clSkip[reason].fetch_add(1u, std::memory_order_relaxed);
}

void DebugDeepRecordLeafReject(uint8_t reason)
{
	if (!IsDebugSessionActive() || reason >= 8u) return;
	g_leafRej[reason].fetch_add(1u, std::memory_order_relaxed);
}

void DebugDeepAppendReport(std::string &out)
{
	DeepState d{};
	AcquireSRWLockShared(&g_deepLock);
	d = g_ds;
	ReleaseSRWLockShared(&g_deepLock);

	char ln[512]{};
	out += "\n[7m. ULTRA-DEEP CAMERA / SUBTICK / PACING / INPUT FORENSICS]\n";

	// 1. Subtick Camera Summary
	const double invOk = (d.subOk > 0u) ? (1.0 / static_cast<double>(d.subOk)) : 0.0;
	const double invDt = (d.subDtCnt > 0u) ? (1.0 / static_cast<double>(d.subDtCnt)) : 0.0;
	const double invPg = (d.preGapCnt > 0u) ? (1.0 / static_cast<double>(d.preGapCnt)) : 0.0;
	_snprintf_s(ln, sizeof(ln), _TRUNCATE,
	            "  SubCam: calls=%llu (preR=%llu) ok=%llu rej(prb/pos/arm/cut)=%llu/%llu/%llu/%llu | tr=%llu(ana=%llu entOff=%llu max=%.2fdeg) ign=%llu\n",
	            static_cast<unsigned long long>(d.subCalls), static_cast<unsigned long long>(d.subPreCalls),
	            static_cast<unsigned long long>(d.subOk),
	            static_cast<unsigned long long>(d.subRej[1]), static_cast<unsigned long long>(d.subRej[2]),
	            static_cast<unsigned long long>(d.subRej[3]), static_cast<unsigned long long>(d.subRej[4]),
	            static_cast<unsigned long long>(d.subTrTicks), static_cast<unsigned long long>(d.subTrAnalytic),
	            static_cast<unsigned long long>(d.subEntOffCnt), d.maxEntOff,
	            static_cast<unsigned long long>(d.subIgnCnt));
	out += ln;
	if (d.subOk > 0u) {
		_snprintf_s(ln, sizeof(ln), _TRUNCATE,
		            "  SubTiming: dt=%.2f/%.2f/%.2fms dtGame=%.1f/%.1f/%.1fms preGap=%.2f/%.2fms per=%.2f/%.2fms uP=%.2f/%.2f/%.2f | maxNm(st/tr)=%.2f/%.2fdeg maxRes=%.2fdeg\n",
		            (d.subDtMin < 1e8f) ? d.subDtMin : 0.0f, d.subDtSum * invDt, d.subDtMax,
		            (d.subDtGMin < 1e8f) ? d.subDtGMin : 0.0f, d.subDtGSum * invOk, d.subDtGMax,
		            d.preGapSum * invPg, d.preGapMax, d.subPerSum * invOk, d.subPerMax,
		            (d.subUPrevMin < 1e8f) ? d.subUPrevMin : 0.0f, d.subUPrevSum * invOk, (d.subUPrevMax > -1e8f) ? d.subUPrevMax : 0.0f,
		            d.maxNmSteady, d.maxNmTrans, d.maxResidYaw);
		out += ln;
	}

	// 2. 6-Bucket True Velocity Jerk & Wrong-Way Reversals
	static const char *const kBktNames[6] = { "NEW_SIM(st)", "NEW_SIM(tr)", "SUB_PUB(st)", "SUB_PUB(tr)", "PURE_REP(st)", "PURE_REP(tr)" };
	out += "  CamContinuityByEvent (cnt | maxDYaw | maxVelJerk >0.25 >0.50 | maxDPos):\n";
	for (int i = 0; i < 6; ++i) {
		const auto &b = d.bkt[i];
		if (b.cnt == 0u) continue;
		_snprintf_s(ln, sizeof(ln), _TRUNCATE,
		            "    %-12s n=%6llu | maxDYaw=%5.2fdeg | maxJerk=%5.2fdeg (>0.25:%4llu >0.50:%4llu) | maxPos=%4.1fcm\n",
		            kBktNames[i], static_cast<unsigned long long>(b.cnt), b.maxDYaw, b.maxVelErr,
		            static_cast<unsigned long long>(b.velGt025), static_cast<unsigned long long>(b.velGt050), b.maxDPos);
		out += ln;
	}
	_snprintf_s(ln, sizeof(ln), _TRUNCATE,
	            "  WrongWayMouseReversals=%llu | CamTgtVsPedRoot(n=%llu avg=%.2fcm max=%.2fcm >=2cm:%llu)\n",
	            static_cast<unsigned long long>(d.wrongWayCnt), static_cast<unsigned long long>(d.pedDriftCnt),
	            d.pedDriftCnt ? (d.pedDriftSum / static_cast<double>(d.pedDriftCnt)) : 0.0, d.pedDriftMax,
	            static_cast<unsigned long long>(d.pedDriftGe2));
	out += ln;

	// 3. Present / Phase Profile after Sim
	static const char *const kSlotNames[5] = { "NEW_SIM", "REP#1  ", "REP#2  ", "REP#3  ", "REP#4+ " };
	out += "  PresentPhaseProfile (n | dEval avg/max | dPres avg/max | eval->Pres min/avg/max | max|dE-dP| | exec/pres/gpu):\n";
	for (int i = 0; i < 5; ++i) {
		const auto &a = d.pace[i];
		if (a.cnt == 0u) continue;
		const double inv = 1.0 / static_cast<double>(a.cnt);
		_snprintf_s(ln, sizeof(ln), _TRUNCATE,
		            "    %s n=%5llu | dE=%4.2f/%4.2f dP=%4.2f/%4.2f | lead=%+5.2f/%+5.2f/%+5.2f | phDiff=%4.2f | ex=%.2f pr=%.2f g=%.2f\n",
		            kSlotNames[i], static_cast<unsigned long long>(a.cnt),
		            a.dEvalSum * inv, a.dEvalMax, a.dPresSum * inv, a.dPresMax,
		            (a.leadMin < 1e8f) ? a.leadMin : 0.0f, a.leadSum * inv, (a.leadMax > -1e8f) ? a.leadMax : 0.0f,
		            a.maxPhaseDiff, a.execSum * inv, a.presSum * inv, a.gpuSum * inv);
		out += ln;
	}

	// 4. RawInput / ReplayCL Skip / LeafCapture Rejects
	_snprintf_s(ln, sizeof(ln), _TRUNCATE,
	            "  RawInput: pkts=%llu maxGap=%.2fms maxBurst=%u | gapHist(<0.5/0.5-1.5/1.5-3/3-6/>6ms)=%llu/%llu/%llu/%llu/%llu\n",
	            static_cast<unsigned long long>(g_rawPktTot.load(std::memory_order_relaxed)),
	            static_cast<double>(g_rawMaxGapUs.load(std::memory_order_relaxed)) / 1000.0,
	            g_rawMaxBurst.load(std::memory_order_relaxed),
	            static_cast<unsigned long long>(g_rawHist[0].load(std::memory_order_relaxed)),
	            static_cast<unsigned long long>(g_rawHist[1].load(std::memory_order_relaxed)),
	            static_cast<unsigned long long>(g_rawHist[2].load(std::memory_order_relaxed)),
	            static_cast<unsigned long long>(g_rawHist[3].load(std::memory_order_relaxed)),
	            static_cast<unsigned long long>(g_rawHist[4].load(std::memory_order_relaxed)));
	out += ln;
	_snprintf_s(ln, sizeof(ln), _TRUNCATE,
	            "  ReplayCL_Skip(noDef/seq0/fail/noRtv/dump/hud/wideG)=%llu/%llu/%llu/%llu/%llu/%llu/%llu | LeafRej(noPN/gCache/rs/pipe/gFlg/mfx/tex/env)=%llu/%llu/%llu/%llu/%llu/%llu/%llu/%llu\n",
	            static_cast<unsigned long long>(g_clSkip[0].load(std::memory_order_relaxed)),
	            static_cast<unsigned long long>(g_clSkip[1].load(std::memory_order_relaxed)),
	            static_cast<unsigned long long>(g_clSkip[2].load(std::memory_order_relaxed)),
	            static_cast<unsigned long long>(g_clSkip[3].load(std::memory_order_relaxed)),
	            static_cast<unsigned long long>(g_clSkip[4].load(std::memory_order_relaxed)),
	            static_cast<unsigned long long>(g_clSkip[5].load(std::memory_order_relaxed)),
	            static_cast<unsigned long long>(g_clSkip[6].load(std::memory_order_relaxed)),
	            static_cast<unsigned long long>(g_leafRej[0].load(std::memory_order_relaxed)),
	            static_cast<unsigned long long>(g_leafRej[1].load(std::memory_order_relaxed)),
	            static_cast<unsigned long long>(g_leafRej[2].load(std::memory_order_relaxed)),
	            static_cast<unsigned long long>(g_leafRej[3].load(std::memory_order_relaxed)),
	            static_cast<unsigned long long>(g_leafRej[4].load(std::memory_order_relaxed)),
	            static_cast<unsigned long long>(g_leafRej[5].load(std::memory_order_relaxed)),
	            static_cast<unsigned long long>(g_leafRej[6].load(std::memory_order_relaxed)),
	            static_cast<unsigned long long>(g_leafRej[7].load(std::memory_order_relaxed)));
	out += ln;

	// 5. 24-Row Traces
	if (d.worstSubCnt > 0u) {
		_snprintf_s(ln, sizeof(ln), _TRUNCATE, "  [SUB_RING] Around Worst Subtick (score=%.2f):\n", d.bestSubScore);
		out += ln;
		for (uint32_t i = 0; i < d.worstSubCnt; ++i) {
			const auto &r = d.worstSub[i];
			_snprintf_s(ln, sizeof(ln), _TRUNCATE,
			            "    f=%llu %s m=%2d tr=%d%s(%.2f) rej=%u dt=%4.1f g=%4.1f per=%4.1f uP=%+5.2f d=(%4d,%3d) act=%+6.2f pred=%+6.2f nm=%+6.2f ent=%+5.2f w=%.2f gY=%.2f ign=%d\n",
			            static_cast<unsigned long long>(r.fId), r.preR ? "PRE" : "SUB", static_cast<int>(r.mode),
			            r.inTr ? 1 : 0, r.trA ? "A" : " ", r.trFrac, r.rej, r.dtMs, r.dtG, r.perMs, r.uP,
			            r.dx, r.dy, r.actY, r.predY, r.nmY, r.entY, r.w, r.liveG, r.ign ? 1 : 0);
			out += ln;
		}
	}
	auto dumpJud = [&](const char *title, float sc, const JudRow *arr, uint32_t cnt) {
		if (cnt == 0u) return;
		_snprintf_s(ln, sizeof(ln), _TRUNCATE, "  [%s] (score=%.2f):\n", title, sc);
		out += ln;
		for (uint32_t i = 0; i < cnt; ++i) {
			const auto &r = arr[i];
			const char *tg = (r.tag == 2u) ? "SIM" : ((r.tag == 1u) ? "SUB" : "REP");
			_snprintf_s(ln, sizeof(ln), _TRUNCATE,
			            "    f=%llu %s m=%2d tr=%d%s dE=%4.2f a=%.3f uC=%+5.2f dY=%+6.2f jerk=%+6.2f pos=%4.1fcm pedD=%4.1f dLx=%4d lDx=%4d lA=%+6.2f nm=%+6.2f ent=%+5.2f ign=%d\n",
			            static_cast<unsigned long long>(r.fId), tg, static_cast<int>(r.mode),
			            r.inTr ? 1 : 0, r.trA ? "A" : " ", r.dEvalMs, r.a, r.uC, r.dYaw, r.velErr, r.dPos,
			            (r.pedDrf >= 0.0f) ? r.pedDrf : 0.0f, r.dLx, r.lDx, r.lAng, r.nmY, r.entY, r.ign ? 1 : 0);
			out += ln;
		}
	};
	dumpJud("JUDDER_RING Worst True Jerk", d.bestJudScore, d.worstJud, d.worstJudCnt);
	dumpJud("WRONGWAY_RING Worst Opposite-Mouse Reversal", d.bestWwScore, d.worstWw, d.worstWwCnt);
}

} // namespace mc
