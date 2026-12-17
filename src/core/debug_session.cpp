// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "debug_session.h"
#include "debug_session_cam_deep.h"
#include "config.h"
#include "debug_diag.h"
#include "issue_reporter.h"
#include "log.h"
#include "samp_detect.h"
#include "telemetry.h"

#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <string>
#include <vector>

namespace mc {

std::atomic<bool> g_debugSessionActive{ false };

namespace {

constexpr uint32_t kMaxSeconds    = 120u;
constexpr uint32_t kMaxAnomalies  = 160u;
constexpr uint32_t kMaxSpikes     = 32u;
constexpr uint32_t kMaxClReasons  = 12u;
constexpr uint32_t kMaxCfReasons  = 12u;

struct SwapMeta {
	uint32_t w        = 0;
	uint32_t h        = 0;
	uint32_t bufCnt   = 0;
	uint32_t maxLat   = 0;
	bool     tearing  = false;
	bool     fse      = false;
	bool     waitable = false;
	bool     virtGpu  = false;
	bool     gpuPace  = false;
};

struct SecRow {
	uint32_t secIdx      = 0;
	float    renderFps   = 0.0f;
	float    fps1Low     = 0.0f;
	float    fps01Low    = 0.0f;
	float    renderMs    = 0.0f;
	float    gpuMs       = 0.0f;
	float    simHz       = 0.0f;
	float    simMs       = 0.0f;
	float    hiZCull     = 0.0f;
	uint32_t freeVaMB    = 0;
	uint32_t wsMB        = 0;
	uint32_t drawsRigid  = 0;
	uint32_t drawsSkin   = 0;
	uint32_t drawsIm3D   = 0;
	uint32_t drawsPass   = 0;
	uint32_t drawsWt     = 0;
	uint32_t dRb         = 0;
	uint32_t dFull       = 0;
	uint32_t dNoow       = 0;
	uint32_t dFntFast    = 0;
	uint32_t dFntReal    = 0;
	uint32_t dCamApp     = 0;
	uint32_t dCamSnap    = 0;
	uint32_t dCamMis     = 0;
	bool     focused     = false;
	bool     menuOpen    = false;
};

struct AnomalyEntry {
	uint32_t elapsedMs = 0;
	uint32_t frameSeq  = 0;
	char     text[148] = {};
};

struct SimSpikeEntry {
	uint32_t elapsedMs = 0;
	float    simDtMs   = 0.0f;
	float    texCrMs   = 0.0f;
	float    texUpMs   = 0.0f;
	float    presMs    = 0.0f;
	uint32_t texCrCnt  = 0;
	uint32_t dRb       = 0;
	uint32_t dFnt      = 0;
};

struct RtSpikeEntry {
	uint32_t elapsedMs = 0;
	bool     isReplay  = false;
	float    dtMs      = 0.0f;
	float    execMs    = 0.0f;
	float    presMs    = 0.0f;
	float    gpuMs     = 0.0f;
	uint32_t cmdBytes  = 0;
};

struct ReasonCount {
	char     name[32] = {};
	uint32_t count    = 0;
};

struct Hist8 {
	uint64_t b[9] = {};
	double   sum  = 0.0;
	float    maxV = 0.0f;
	uint64_t cnt  = 0;
};

void HistAdd(Hist8 &h, float v, const float edges[8])
{
	if (v < 0.0f) v = 0.0f;
	++h.cnt;
	h.sum += static_cast<double>(v);
	if (v > h.maxV) h.maxV = v;
	uint32_t idx = 8u;
	for (uint32_t i = 0; i < 8u; ++i) {
		if (v < edges[i]) { idx = i; break; }
	}
	++h.b[idx];
}

struct SessionState {
	ULONGLONG startMs      = 0;
	ULONGLONG lastSecMs    = 0;
	uint32_t  targetSec    = 15u;
	bool      silent       = false;
	char      noteAnsi[160] = {};

	// Start diag snapshot for end deltas
	uint32_t startIlFail = 0, startShdFail = 0, startTexFail = 0, startHaz = 0;
	uint32_t startRb = 0, startArenaFail = 0, startDxgiErr = 0;
	uint32_t startFntFast = 0, startFntReal = 0, startFntErr = 0;
	uint32_t startFan = 0, startClipClr = 0, startScaledStr = 0;
	uint32_t startCamApp = 0, startCamSnap = 0, startCamMis = 0;
	uint32_t startFull = 0, startNoow = 0;

	// Prev-second diag snapshot for per-second deltas
	uint32_t prevRb = 0, prevFull = 0, prevNoow = 0;
	uint32_t prevFntFast = 0, prevFntReal = 0;
	uint32_t prevCamApp = 0, prevCamSnap = 0, prevCamMis = 0;

	// Histograms
	Hist8 hRenderDt{};
	Hist8 hPresentMs{};
	Hist8 hSimExecMs{};
	Hist8 hRepExecMs{};
	Hist8 hSimDtMs{};
	Hist8 hGpuMs{};

	// Frame & pipeline counters
	uint64_t simFrames       = 0;
	uint64_t repFrames       = 0;
	uint64_t wsdCount        = 0;
	uint64_t simCfMode[3]    = {};
	uint64_t repCfMode[3]    = {};
	uint64_t dBbCnt[2]       = {};
	uint64_t reuseOffCnt     = 0;
	uint64_t bindsMainCnt    = 0;
	uint64_t noOverwriteCnt  = 0;
	uint64_t clExecCnt       = 0;
	uint64_t clRecordCnt     = 0;
	uint64_t clAbortCnt      = 0;
	uint64_t cfDropCount     = 0;
	uint64_t cfJumpCount     = 0;
	uint64_t dBbFlipCount    = 0;

	// State-change trackers (for flicker / artifact detection)
	bool     hasPrevSimExec  = false;
	uint8_t  prevSimCfMode   = 0;
	float    prevSimKRgb[3]  = {};
	bool     hasPrevRepExec  = false;
	uint8_t  prevRepCfMode   = 0;
	bool     prevRepDBb      = false;
	float    minKRgb[3]      = { 99.0f, 99.0f, 99.0f };
	float    maxKRgb[3]      = { 0.0f, 0.0f, 0.0f };
	bool     haveKRgb        = false;
	bool     armedAnomalyDump = false;

	uint32_t minFreeVaMB     = 0xFFFFFFFFu;
	uint32_t maxWsMB         = 0;

	SecRow        secRows[kMaxSeconds]{};
	uint32_t      secCount = 0;
	AnomalyEntry  anomalies[kMaxAnomalies]{};
	uint32_t      anomalyCount = 0;
	uint32_t      anomalyDropped = 0;
	SimSpikeEntry simSpikes[kMaxSpikes]{};
	uint32_t      simSpikeCount = 0;
	RtSpikeEntry  rtSpikes[kMaxSpikes]{};
	uint32_t      rtSpikeCount = 0;
	ReasonCount   clReasons[kMaxClReasons]{};
	uint32_t      clReasonCount = 0;
	ReasonCount   clAbortReasons[kMaxClReasons]{};
	uint32_t      clAbortReasonCount = 0;
	ReasonCount   cfReasons[kMaxCfReasons]{};
	uint32_t      cfReasonCount = 0;
	ReasonCount   rbReasons[kMaxClReasons]{};
	uint32_t      rbReasonCount = 0;
	uint32_t      clAbortLogged = 0;
};

SRWLOCK      g_lock     = SRWLOCK_INIT;
SwapMeta     g_swapMeta{};
SessionState g_sess{};

static constexpr float kRenderDtEdges[8]  = { 0.25f, 0.5f, 1.0f, 2.0f, 4.0f, 8.0f, 16.0f, 33.0f };
static constexpr float kPresentEdges[8]   = { 0.1f,  0.2f, 0.5f, 1.0f, 2.0f, 5.0f, 10.0f, 20.0f };
static constexpr float kSimExecEdges[8]   = { 0.25f, 0.5f, 1.0f, 2.0f, 4.0f, 8.0f, 12.0f, 20.0f };
static constexpr float kRepExecEdges[8]   = { 0.1f,  0.25f, 0.5f, 1.0f, 2.0f, 4.0f, 8.0f, 16.0f };
static constexpr float kSimDtEdges[8]     = { 5.0f, 10.5f, 13.0f, 16.7f, 25.0f, 50.0f, 100.0f, 250.0f };
static constexpr float kGpuEdges[8]       = { 0.1f, 0.25f, 0.5f, 1.0f, 2.0f, 4.0f, 8.0f, 16.0f };

void AddReasonLocked(ReasonCount *arr, uint32_t &cnt, uint32_t cap, const char *reason)
{
	if (!reason || !reason[0]) return;
	for (uint32_t i = 0; i < cnt; ++i) {
		if (_stricmp(arr[i].name, reason) == 0) {
			++arr[i].count;
			return;
		}
	}
	if (cnt < cap) {
		_snprintf_s(arr[cnt].name, sizeof(arr[cnt].name), _TRUNCATE, "%s", reason);
		arr[cnt].count = 1u;
		++cnt;
	}
}

void PushAnomalyLocked(uint32_t frameSeq, const char *msg)
{
	if (g_sess.anomalyCount >= kMaxAnomalies) {
		++g_sess.anomalyDropped;
		return;
	}
	auto &e = g_sess.anomalies[g_sess.anomalyCount++];
	const ULONGLONG now = GetTickCount64();
	e.elapsedMs = (now >= g_sess.startMs) ? static_cast<uint32_t>(now - g_sess.startMs) : 0u;
	e.frameSeq  = frameSeq;
	_snprintf_s(e.text, sizeof(e.text), _TRUNCATE, "%s", msg ? msg : "");
}

uint32_t QueryWorkingSetMB()
{
	PROCESS_MEMORY_COUNTERS pmc{};
	pmc.cb = sizeof(pmc);
	if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
		return static_cast<uint32_t>(pmc.WorkingSetSize / (1024u * 1024u));
	return 0u;
}

std::string FormatHistLine(const char *label, const Hist8 &h, const char *const labels[9])
{
	char buf[512]{};
	const double avg = (h.cnt > 0) ? (h.sum / static_cast<double>(h.cnt)) : 0.0;
	_snprintf_s(buf, sizeof(buf), _TRUNCATE,
	            "  %-10s n=%llu avg=%.2fms max=%.2fms | %s:%llu %s:%llu %s:%llu %s:%llu %s:%llu %s:%llu %s:%llu %s:%llu %s:%llu\n",
	            label, static_cast<unsigned long long>(h.cnt), avg, h.maxV,
	            labels[0], static_cast<unsigned long long>(h.b[0]),
	            labels[1], static_cast<unsigned long long>(h.b[1]),
	            labels[2], static_cast<unsigned long long>(h.b[2]),
	            labels[3], static_cast<unsigned long long>(h.b[3]),
	            labels[4], static_cast<unsigned long long>(h.b[4]),
	            labels[5], static_cast<unsigned long long>(h.b[5]),
	            labels[6], static_cast<unsigned long long>(h.b[6]),
	            labels[7], static_cast<unsigned long long>(h.b[7]),
	            labels[8], static_cast<unsigned long long>(h.b[8]));
	return buf;
}

std::atomic<bool> g_finalizing{ false };
struct FinalizeArgs { SessionState snap; SwapMeta sw; ULONGLONG nowMs; };

DWORD WINAPI FinalizeSessionWorkerProc(LPVOID param)
{
	auto *fa = static_cast<FinalizeArgs *>(param);
	if (!fa) { g_finalizing.store(false, std::memory_order_release); return 0; }
	const SessionState &snap = fa->snap;
	const SwapMeta &sw       = fa->sw;
	const ULONGLONG nowMs    = fa->nowMs;
	const double durSec = (nowMs > snap.startMs) ? (static_cast<double>(nowMs - snap.startMs) / 1000.0) : 0.001;

	auto &d = Diag();
	const uint32_t dIl    = d.ilFail.load(std::memory_order_relaxed)         - snap.startIlFail,    dShd   = d.shaderFail.load(std::memory_order_relaxed)     - snap.startShdFail;
	const uint32_t dTex   = d.texCreateFail.load(std::memory_order_relaxed)  - snap.startTexFail,   dHaz   = d.rtvSrvHazard.load(std::memory_order_relaxed)   - snap.startHaz;
	const uint32_t dRb    = d.readbackCnt.load(std::memory_order_relaxed)    - snap.startRb,        dArena = d.arenaFail.load(std::memory_order_relaxed)      - snap.startArenaFail;
	const uint32_t dDxgi  = d.dxgiErr.load(std::memory_order_relaxed)        - snap.startDxgiErr,   dFntF  = d.fontFast.load(std::memory_order_relaxed)       - snap.startFntFast;
	const uint32_t dFntR  = d.fontReal.load(std::memory_order_relaxed)       - snap.startFntReal,   dFntE  = d.fontGdiErr.load(std::memory_order_relaxed)     - snap.startFntErr;
	const uint32_t dFan   = d.fanExpand.load(std::memory_order_relaxed)      - snap.startFan,       dClip  = d.clippedClear.load(std::memory_order_relaxed)   - snap.startClipClr;
	const uint32_t dStr   = d.scaledStretch.load(std::memory_order_relaxed)  - snap.startScaledStr, dCamA  = d.camApplied.load(std::memory_order_relaxed)     - snap.startCamApp;
	const uint32_t dCamS  = d.camSnaps.load(std::memory_order_relaxed)       - snap.startCamSnap,   dCamM  = d.camMismatch.load(std::memory_order_relaxed)    - snap.startCamMis;
	const uint32_t dFull  = d.dynFullUploads.load(std::memory_order_relaxed) - snap.startFull,      dNoow  = d.dynNoOverwrite.load(std::memory_order_relaxed) - snap.startNoow;

	const double avgRenderDt  = snap.hRenderDt.cnt  ? (snap.hRenderDt.sum  / static_cast<double>(snap.hRenderDt.cnt))  : 0.0;
	const double avgPresentMs = snap.hPresentMs.cnt ? (snap.hPresentMs.sum / static_cast<double>(snap.hPresentMs.cnt)) : 0.0;
	const double avgSimExecMs = snap.hSimExecMs.cnt ? (snap.hSimExecMs.sum / static_cast<double>(snap.hSimExecMs.cnt)) : 0.0;
	const double avgRepExecMs = snap.hRepExecMs.cnt ? (snap.hRepExecMs.sum / static_cast<double>(snap.hRepExecMs.cnt)) : 0.0;
	const double avgSimDtMs   = snap.hSimDtMs.cnt   ? (snap.hSimDtMs.sum   / static_cast<double>(snap.hSimDtMs.cnt))   : 0.0;
	const double avgGpuMs     = snap.hGpuMs.cnt     ? (snap.hGpuMs.sum     / static_cast<double>(snap.hGpuMs.cnt))     : 0.0;
	const double avgFps       = (avgRenderDt > 1e-4) ? (1000.0 / avgRenderDt) : 0.0;
	const double avgSimHz     = (avgSimDtMs > 1e-4)  ? (1000.0 / avgSimDtMs)  : 0.0;
	const double presPct      = (avgRenderDt > 1e-4) ? (100.0 * avgPresentMs / avgRenderDt) : 0.0;

	std::string out;
	out.reserve(48u * 1024u);
	char line[512]{};

	out += "================================================================================\n";
	_snprintf_s(line, sizeof(line), _TRUNCATE,
	            "ModernCore 1.3 beta unstable Forensic Debug Session (%.2fs / target %us) | Build %s %s\n",
	            durSec, snap.targetSec, __DATE__, __TIME__);
	out += line;
	if (snap.noteAnsi[0]) {
		_snprintf_s(line, sizeof(line), _TRUNCATE, "User Note: %s\n", snap.noteAnsi);
		out += line;
	}
	out += "================================================================================\n\n";

	// 1. Auto-Diagnosis Summary
	out += "[1. AUTO-DIAGNOSIS FLAGS]\n";
	int flags = 0;
	if (snap.cfDropCount > 0 || snap.cfJumpCount > 0 || snap.dBbFlipCount > 0) {
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  [FLICKER/CF] cfDrops=%llu cfKRgbJumps=%llu dBbFlips=%llu (Sim cf0/1/2=%llu/%llu/%llu, Rep cf0/1/2=%llu/%llu/%llu)\n",
		            static_cast<unsigned long long>(snap.cfDropCount),
		            static_cast<unsigned long long>(snap.cfJumpCount),
		            static_cast<unsigned long long>(snap.dBbFlipCount),
		            static_cast<unsigned long long>(snap.simCfMode[0]),
		            static_cast<unsigned long long>(snap.simCfMode[1]),
		            static_cast<unsigned long long>(snap.simCfMode[2]),
		            static_cast<unsigned long long>(snap.repCfMode[0]),
		            static_cast<unsigned long long>(snap.repCfMode[1]),
		            static_cast<unsigned long long>(snap.repCfMode[2]));
		out += line;
		++flags;
	}
	if (avgPresentMs > 0.15 && presPct >= 50.0) {
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  [PRESENT-BOUND] DXGI Present=%.2fms (%.1f%% of %.2fms frame, max=%.2fms, RepExec=%.2fms, WSD=%llu)\n",
		            avgPresentMs, presPct, avgRenderDt, snap.hPresentMs.maxV, avgRepExecMs,
		            static_cast<unsigned long long>(snap.wsdCount));
		out += line;
		++flags;
	}
	if (g_cfg.simHz > 0u && avgSimHz > 1.0 && avgSimHz < static_cast<double>(g_cfg.simHz) * 0.88) {
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  [SIM-CPU-BOUND] SimHz=%.1f (target=%u Hz), avgSimDt=%.2fms max=%.2fms spikes(>15ms)=%u\n",
		            avgSimHz, g_cfg.simHz, avgSimDtMs, snap.hSimDtMs.maxV, snap.simSpikeCount);
		out += line;
		++flags;
	}
	if (snap.wsdCount > 0) {
		_snprintf_s(line, sizeof(line), _TRUNCATE, "  [WSD-STALLS] DXGI_ERROR_WAS_STILL_DRAWING=%llu\n",
		            static_cast<unsigned long long>(snap.wsdCount));
		out += line;
		++flags;
	}
	if (dRb > 0) {
		_snprintf_s(line, sizeof(line), _TRUNCATE, "  [GPU-READBACK] ReadbackSurfaceToCpu=%u during session\n", dRb);
		out += line;
		++flags;
	}
	if (dIl || dShd || dTex || dHaz || dArena || dDxgi || dFntE) {
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  [ERRORS] il=%u shd=%u tex=%u haz=%u oom=%u dxgi=%u gdiErr=%u\n",
		            dIl, dShd, dTex, dHaz, dArena, dDxgi, dFntE);
		out += line;
		++flags;
	}
	if (snap.minFreeVaMB < 600u) {
		_snprintf_s(line, sizeof(line), _TRUNCATE, "  [VA-PRESSURE] minFreeVA=%u MB, peakWorkingSet=%u MB\n",
		            snap.minFreeVaMB, snap.maxWsMB);
		out += line;
		++flags;
	}
	if (dFntR > 20u) {
		_snprintf_s(line, sizeof(line), _TRUNCATE, "  [FONT-FALLBACK] FontAtlas real GDI fallback=%u (fast=%u)\n", dFntR, dFntF);
		out += line;
		++flags;
	}
	if (snap.clAbortCnt > 10u) {
		const char *topR = (snap.clAbortReasonCount > 0) ? snap.clAbortReasons[0].name : "unknown";
		uint32_t topC = (snap.clAbortReasonCount > 0) ? snap.clAbortReasons[0].count : 0u;
		for (uint32_t i = 1; i < snap.clAbortReasonCount; ++i)
			if (snap.clAbortReasons[i].count > topC) { topC = snap.clAbortReasons[i].count; topR = snap.clAbortReasons[i].name; }
		_snprintf_s(line, sizeof(line), _TRUNCATE, "  [REPLAY-CL-ABORT] aborts=%llu (top: %s=%u)\n",
		            static_cast<unsigned long long>(snap.clAbortCnt), topR, topC);
		out += line;
		++flags;
	}
	DebugSessionCamAppendFlags(out, flags);
	DebugSessionExtraAppendFlags(out, flags);
	if (flags == 0)
		out += "  [CLEAN] No critical anomalies triggered.\n";
	out += "\n";

	// 2. Config & SwapChain
	out += "[2. CONFIG & DXGI SWAPCHAIN]\n";
	_snprintf_s(line, sizeof(line), _TRUNCATE,
	            "  SwapChain: %ux%u bufs=%u maxLat=%u tearing=%d fse=%d waitable=%d virtGpu=%d gpuPace=%d\n",
	            sw.w, sw.h, sw.bufCnt, sw.maxLat, sw.tearing ? 1 : 0, sw.fse ? 1 : 0,
	            sw.waitable ? 1 : 0, sw.virtGpu ? 1 : 0, sw.gpuPace ? 1 : 0);
	out += line;
	_snprintf_s(line, sizeof(line), _TRUNCATE,
	            "  Config: SimHz=%u MaxFps=%u PedTick=%u AO=%u CamInterp=%d Raw1000=%d Decoupled=%d Borderless=%d FSE=%d Tear=%d\n",
	            g_cfg.simHz, GetMaxFps(), g_cfg.pedTickHz, g_cfg.ambientOcclusion,
	            g_cfg.cameraInterp ? 1 : 0, g_cfg.rawInput1000Hz ? 1 : 0,
	            g_cfg.decoupledTick ? 1 : 0, g_cfg.borderless ? 1 : 0,
	            g_cfg.exclusiveFullscreen ? 1 : 0, g_cfg.allowTearing ? 1 : 0);
	out += line;
	_snprintf_s(line, sizeof(line), _TRUNCATE,
	            "  Totals: SimFrames=%llu RepFrames=%llu AvgFPS=%.1f AvgSimHz=%.1f SimExec=%.2fms RepExec=%.2fms Pres=%.2fms AvgGpu=%.2fms MinFreeVA=%uMB PeakWS=%uMB\n",
	            static_cast<unsigned long long>(snap.simFrames), static_cast<unsigned long long>(snap.repFrames),
	            avgFps, avgSimHz, avgSimExecMs, avgRepExecMs, avgPresentMs, avgGpuMs,
	            (snap.minFreeVaMB == 0xFFFFFFFFu) ? 0u : snap.minFreeVaMB, snap.maxWsMB);
	out += line;
	_snprintf_s(line, sizeof(line), _TRUNCATE,
	            "  Deltas: dFull=%u dNoow=%u dFan=%u dClipClr=%u dScaledStr=%u dRB=%u | Font(fast=%u real=%u err=%u) | Cam(app=%u snap=%u mis=%u)\n\n",
	            dFull, dNoow, dFan, dClip, dStr, dRb, dFntF, dFntR, dFntE, dCamA, dCamS, dCamM);
	out += line;

	// 3. Histograms
	out += "[3. LATENCY HISTOGRAMS (ms)]\n";
	static const char *const kRdLbl[9]  = { "<0.25", "0.25-0.5", "0.5-1", "1-2", "2-4", "4-8", "8-16", "16-33", ">33" };
	static const char *const kPrLbl[9]  = { "<0.1", "0.1-0.2", "0.2-0.5", "0.5-1", "1-2", "2-5", "5-10", "10-20", ">20" };
	static const char *const kSeLbl[9]  = { "<0.25", "0.25-0.5", "0.5-1", "1-2", "2-4", "4-8", "8-12", "12-20", ">20" };
	static const char *const kReLbl[9]  = { "<0.1", "0.1-0.25", "0.25-0.5", "0.5-1", "1-2", "2-4", "4-8", "8-16", ">16" };
	static const char *const kSdLbl[9]  = { "<5", "5-10.5", "10.5-13", "13-16.7", "16.7-25", "25-50", "50-100", "100-250", ">250" };
	static const char *const kGpLbl[9]  = { "<0.1", "0.1-0.25", "0.25-0.5", "0.5-1", "1-2", "2-4", "4-8", "8-16", ">16" };
	out += FormatHistLine("RenderDt", snap.hRenderDt, kRdLbl);
	out += FormatHistLine("Present",  snap.hPresentMs, kPrLbl);
	out += FormatHistLine("SimExec",  snap.hSimExecMs, kSeLbl);
	out += FormatHistLine("RepExec",  snap.hRepExecMs, kReLbl);
	out += FormatHistLine("SimDt",    snap.hSimDtMs, kSdLbl);
	out += FormatHistLine("GpuMs",    snap.hGpuMs, kGpLbl);
	out += "\n";

	// 4. ColourFilter / DirectBB / ReplayCL Forensics
	out += "[4. COLOURFILTER / DIRECT-BB / REPLAY-CL FORENSICS]\n";
	_snprintf_s(line, sizeof(line), _TRUNCATE,
	            "  Sim cfMode(0/1/2)=%llu/%llu/%llu | Rep cfMode(0/1/2)=%llu/%llu/%llu | cfDrops=%llu cfKRgbJumps=%llu\n",
	            static_cast<unsigned long long>(snap.simCfMode[0]),
	            static_cast<unsigned long long>(snap.simCfMode[1]),
	            static_cast<unsigned long long>(snap.simCfMode[2]),
	            static_cast<unsigned long long>(snap.repCfMode[0]),
	            static_cast<unsigned long long>(snap.repCfMode[1]),
	            static_cast<unsigned long long>(snap.repCfMode[2]),
	            static_cast<unsigned long long>(snap.cfDropCount),
	            static_cast<unsigned long long>(snap.cfJumpCount));
	out += line;
	if (snap.haveKRgb) {
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  cfKRgb range: min=(%.3f,%.3f,%.3f) max=(%.3f,%.3f,%.3f)\n",
		            snap.minKRgb[0], snap.minKRgb[1], snap.minKRgb[2],
		            snap.maxKRgb[0], snap.maxKRgb[1], snap.maxKRgb[2]);
		out += line;
	}
	_snprintf_s(line, sizeof(line), _TRUNCATE,
	            "  DirectBB(0/1)=%llu/%llu dBbFlips=%llu | reusesOffRT=%llu bindsMainSrv=%llu noOverwriteFirst=%llu\n",
	            static_cast<unsigned long long>(snap.dBbCnt[0]), static_cast<unsigned long long>(snap.dBbCnt[1]),
	            static_cast<unsigned long long>(snap.dBbFlipCount),
	            static_cast<unsigned long long>(snap.reuseOffCnt),
	            static_cast<unsigned long long>(snap.bindsMainCnt),
	            static_cast<unsigned long long>(snap.noOverwriteCnt));
	out += line;
	_snprintf_s(line, sizeof(line), _TRUNCATE,
	            "  ReplayCL: exec=%llu record=%llu abort=%llu\n",
	            static_cast<unsigned long long>(snap.clExecCnt),
	            static_cast<unsigned long long>(snap.clRecordCnt),
	            static_cast<unsigned long long>(snap.clAbortCnt));
	out += line;
	if (snap.clReasonCount > 0) {
		out += "  ReplayCL invalidations:";
		for (uint32_t i = 0; i < snap.clReasonCount; ++i) {
			_snprintf_s(line, sizeof(line), _TRUNCATE, " %s=%u", snap.clReasons[i].name, snap.clReasons[i].count);
			out += line;
		}
		out += "\n";
	}
	if (snap.clAbortReasonCount > 0) {
		out += "  ReplayCL abort reasons:";
		for (uint32_t i = 0; i < snap.clAbortReasonCount; ++i) {
			_snprintf_s(line, sizeof(line), _TRUNCATE, " %s=%u", snap.clAbortReasons[i].name, snap.clAbortReasons[i].count);
			out += line;
		}
		out += "\n";
	}
	if (snap.rbReasonCount > 0) {
		out += "  Readback breakdown:";
		for (uint32_t i = 0; i < snap.rbReasonCount; ++i) {
			_snprintf_s(line, sizeof(line), _TRUNCATE, " %s=%u", snap.rbReasons[i].name, snap.rbReasons[i].count);
			out += line;
		}
		out += "\n";
	}
	if (snap.cfReasonCount > 0) {
		out += "  ColourFilter rejects/demotes:";
		for (uint32_t i = 0; i < snap.cfReasonCount; ++i) {
			_snprintf_s(line, sizeof(line), _TRUNCATE, " %s=%u", snap.cfReasons[i].name, snap.cfReasons[i].count);
			out += line;
		}
		out += "\n";
	}
	out += "\n";

	// 5. Per-Second Time-Series
	out += "[5. PER-SECOND TIME SERIES]\n";
	out += "  sec |   FPS  1%Low 0.1%L | SimHz SimMs | GpuMs HiZ% | Rigid Skin Im3D Pass WT | dRB dFull dFntR CamS/M | FreeVA  WS | Foc\n";
	for (uint32_t i = 0; i < snap.secCount; ++i) {
		const auto &r = snap.secRows[i];
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  %3us | %5.0f  %5.0f %5.0f | %5.1f %5.2f | %5.2f %3.0f%% | %5u %4u %4u %4u %2u | %3u %5u %5u %4u/%u | %4uMB %3u | %d/%d\n",
		            r.secIdx, r.renderFps, r.fps1Low, r.fps01Low, r.simHz, r.simMs, r.gpuMs, r.hiZCull,
		            r.drawsRigid, r.drawsSkin, r.drawsIm3D, r.drawsPass, r.drawsWt,
		            r.dRb, r.dFull, r.dFntReal, r.dCamSnap, r.dCamMis,
		            r.freeVaMB, r.wsMB, r.focused ? 1 : 0, r.menuOpen ? 1 : 0);
		out += line;
	}
	out += "\n";

	// 6. Anomalies (Flicker / CF / dBb / CL events)
	_snprintf_s(line, sizeof(line), _TRUNCATE, "[6. ANOMALY TIMELINE (%u logged, %u dropped)]\n",
	            snap.anomalyCount, snap.anomalyDropped);
	out += line;
	for (uint32_t i = 0; i < snap.anomalyCount; ++i) {
		const auto &a = snap.anomalies[i];
		_snprintf_s(line, sizeof(line), _TRUNCATE, "  +%6ums seq=%-6u %s\n", a.elapsedMs, a.frameSeq, a.text);
		out += line;
	}
	out += "\n";

	// 7. Spikes
	_snprintf_s(line, sizeof(line), _TRUNCATE, "[7. SIM SPIKES >15ms (%u) & RENDER SPIKES >12ms (%u)]\n",
	            snap.simSpikeCount, snap.rtSpikeCount);
	out += line;
	for (uint32_t i = 0; i < snap.simSpikeCount; ++i) {
		const auto &s = snap.simSpikes[i];
		const float gtaMs = (std::max)(0.0f, s.simDtMs - s.texCrMs - s.texUpMs - s.presMs);
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  SIM +%6ums dt=%.1fms [texCr=%.1fms(%u) texUp=%.1fms pres=%.1fms gta=%.1fms] dRB=%u dFnt=%u\n",
		            s.elapsedMs, s.simDtMs, s.texCrMs, s.texCrCnt, s.texUpMs, s.presMs, gtaMs, s.dRb, s.dFnt);
		out += line;
	}
	for (uint32_t i = 0; i < snap.rtSpikeCount; ++i) {
		const auto &r = snap.rtSpikes[i];
		_snprintf_s(line, sizeof(line), _TRUNCATE,
		            "  RT  +%6ums rep=%d dt=%.1fms exec=%.1fms pres=%.1fms gpu=%.1fms cmd=%uKB\n",
		            r.elapsedMs, r.isReplay ? 1 : 0, r.dtMs, r.execMs, r.presMs, r.gpuMs, r.cmdBytes / 1024u);
		out += line;
	}
	out += "\n";
	DebugSessionExtraAppendReport(out);
	DebugSessionCamAppendReport(out);
	DebugDeepAppendReport(out);

	char dumpPath[MAX_PATH]{}, tmpDir[MAX_PATH]{};
	if (GetTempPathA(sizeof(tmpDir), tmpDir) > 0)
		_snprintf_s(dumpPath, sizeof(dumpPath), _TRUNCATE, "%sModernCore_dump.tmp", tmpDir);
	else
		_snprintf_s(dumpPath, sizeof(dumpPath), _TRUNCATE, "%s\\ModernCore_dump.tmp", PluginDir());
	HANDLE hfIn = CreateFileA(dumpPath, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
	if (hfIn != INVALID_HANDLE_VALUE) {
		LARGE_INTEGER sz{};
		if (GetFileSizeEx(hfIn, &sz) && sz.QuadPart > 0) {
			const DWORD want = static_cast<DWORD>((std::min)(static_cast<LONGLONG>(65536), sz.QuadPart));
			if (sz.QuadPart > want) { LARGE_INTEGER pos{}; pos.QuadPart = sz.QuadPart - want; SetFilePointerEx(hfIn, pos, nullptr, FILE_BEGIN); }
			std::string tail(want, '\0');
			DWORD rd = 0;
			if (ReadFile(hfIn, &tail[0], want, &rd, nullptr) && rd > 0) {
				tail.resize(rd);
				out += "[8. EMBEDDED 1-FRAME DUMP]\n"; out += tail; out += "\n";
			}
		}
		CloseHandle(hfIn);
		DeleteFileA(dumpPath);
	}

	char autoTmp[MAX_PATH]{};
	const char *outPath = LogPath();
	if (snap.silent) {
		if (GetTempPathA(sizeof(tmpDir), tmpDir) > 0) _snprintf_s(autoTmp, sizeof(autoTmp), _TRUNCATE, "%sModernCore_autodebug.tmp", tmpDir);
		else _snprintf_s(autoTmp, sizeof(autoTmp), _TRUNCATE, "%s\\ModernCore_autodebug.tmp", PluginDir());
		outPath = autoTmp;
	}
	HANDLE hf = CreateFileA(outPath, snap.silent ? GENERIC_WRITE : FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE,
	                        nullptr, snap.silent ? CREATE_ALWAYS : OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
	if (hf != INVALID_HANDLE_VALUE) {
		DWORD wr = 0;
		if (!snap.silent) { SetFilePointer(hf, 0, nullptr, FILE_END); WriteFile(hf, "\r\n", 2u, &wr, nullptr); }
		WriteFile(hf, out.data(), static_cast<DWORD>(out.size()), &wr, nullptr);
		CloseHandle(hf);
	}
	if (!snap.silent) {
		LogInfo("DebugSession: finished (%.1fs, sim=%llu rep=%llu fps=%.1f pres=%.2fms cfDrops=%llu anom=%u) -> %s",
		        durSec, static_cast<unsigned long long>(snap.simFrames), static_cast<unsigned long long>(snap.repFrames),
		        avgFps, avgPresentMs, static_cast<unsigned long long>(snap.cfDropCount), snap.anomalyCount, outPath);
	}
	char desc[256]{};
	if (snap.silent) {
		_snprintf_s(desc, sizeof(desc), _TRUNCATE, "[AUTO-DEBUG %us] FPS=%.0f Sim=%.0fHz Pres=%.2fms cfDrop=%llu wsd=%llu",
		            snap.targetSec, avgFps, avgSimHz, avgPresentMs,
		            static_cast<unsigned long long>(snap.cfDropCount), static_cast<unsigned long long>(snap.wsdCount));
	} else if (snap.noteAnsi[0]) {
		_snprintf_s(desc, sizeof(desc), _TRUNCATE, "[DEBUG %us] %s (FPS=%.0f Sim=%.0fHz Pres=%.2fms cfDrop=%llu)",
		            snap.targetSec, snap.noteAnsi, avgFps, avgSimHz, avgPresentMs, static_cast<unsigned long long>(snap.cfDropCount));
	} else {
		_snprintf_s(desc, sizeof(desc), _TRUNCATE, "[DEBUG %us] FPS=%.0f Sim=%.0fHz Pres=%.2fms cfDrop=%llu wsd=%llu",
		            snap.targetSec, avgFps, avgSimHz, avgPresentMs,
		            static_cast<unsigned long long>(snap.cfDropCount), static_cast<unsigned long long>(snap.wsdCount));
	}
	IssueReportSubmitWithDumpAsync(desc, outPath, snap.silent);
	delete fa;
	g_finalizing.store(false, std::memory_order_release);
	return 0;
}

void FinalizeAndUploadSession()
{
	auto *fa = new (std::nothrow) FinalizeArgs{};
	AcquireSRWLockExclusive(&g_lock);
	if (!g_debugSessionActive.exchange(false, std::memory_order_acq_rel)) {
		ReleaseSRWLockExclusive(&g_lock);
		delete fa;
		return;
	}
	if (fa) { fa->snap = g_sess; fa->sw = g_swapMeta; fa->nowMs = GetTickCount64(); }
	ReleaseSRWLockExclusive(&g_lock);
	if (!fa) return;
	if (g_finalizing.exchange(true, std::memory_order_acq_rel)) { delete fa; return; }
	HANDLE th = CreateThread(nullptr, 0, &FinalizeSessionWorkerProc, fa, 0, nullptr);
	if (th) { SetThreadPriority(th, THREAD_PRIORITY_BELOW_NORMAL); CloseHandle(th); }
	else    { FinalizeSessionWorkerProc(fa); }
}

} // namespace

void DebugSessionRecordSwapMeta(uint32_t w, uint32_t h, uint32_t bufCnt, uint32_t maxLat,
                                bool tearing, bool fse, bool waitable, bool virtGpu, bool gpuPace)
{
	AcquireSRWLockExclusive(&g_lock);
	g_swapMeta = { w, h, bufCnt, maxLat, tearing, fse, waitable, virtGpu, gpuPace };
	ReleaseSRWLockExclusive(&g_lock);
}

void DebugSessionStart(uint32_t seconds, const char *noteAnsi, bool silent)
{
	if (g_finalizing.load(std::memory_order_acquire)) {
		if (silent) return;
		SendSampChatInfo("{FF6EC7}<ModernCore> {FFFFFF}Previous debug report is finishing, try again in 1s.");
		return;
	}
	if (g_debugSessionActive.load(std::memory_order_acquire)) {
		if (silent) return;
		AcquireSRWLockExclusive(&g_lock);
		const bool wasSilent = g_sess.silent;
		if (wasSilent) g_debugSessionActive.store(false, std::memory_order_release);
		ReleaseSRWLockExclusive(&g_lock);
		if (!wasSilent) {
			SendSampChatInfo("{FF6EC7}<ModernCore> {FFFFFF}Debug already running! Use {A8FFB0}/mc debug stop {FFFFFF}to finish early.");
			return;
		}
	}
	if (seconds < 3u) seconds = 3u;
	if (seconds > kMaxSeconds) seconds = kMaxSeconds;

	auto &d = Diag();
	const ULONGLONG now = GetTickCount64();

	AcquireSRWLockExclusive(&g_lock);
	g_sess = SessionState{};
	DebugSessionExtraReset(!silent);
	DebugSessionCamReset();
	DebugDeepReset();
	g_sess.startMs   = now;
	g_sess.lastSecMs = now;
	g_sess.targetSec = seconds;
	g_sess.silent    = silent;
	if (noteAnsi && noteAnsi[0])
		_snprintf_s(g_sess.noteAnsi, sizeof(g_sess.noteAnsi), _TRUNCATE, "%s", noteAnsi);

	g_sess.startIlFail    = d.ilFail.load(std::memory_order_relaxed);      g_sess.startShdFail   = d.shaderFail.load(std::memory_order_relaxed);
	g_sess.startTexFail   = d.texCreateFail.load(std::memory_order_relaxed); g_sess.startHaz     = d.rtvSrvHazard.load(std::memory_order_relaxed);
	g_sess.startRb        = d.readbackCnt.load(std::memory_order_relaxed); g_sess.startArenaFail = d.arenaFail.load(std::memory_order_relaxed);
	g_sess.startDxgiErr   = d.dxgiErr.load(std::memory_order_relaxed);     g_sess.startFntFast   = d.fontFast.load(std::memory_order_relaxed);
	g_sess.startFntReal   = d.fontReal.load(std::memory_order_relaxed);    g_sess.startFntErr    = d.fontGdiErr.load(std::memory_order_relaxed);
	g_sess.startFan       = d.fanExpand.load(std::memory_order_relaxed);   g_sess.startClipClr   = d.clippedClear.load(std::memory_order_relaxed);
	g_sess.startScaledStr = d.scaledStretch.load(std::memory_order_relaxed); g_sess.startCamApp  = d.camApplied.load(std::memory_order_relaxed);
	g_sess.startCamSnap   = d.camSnaps.load(std::memory_order_relaxed);    g_sess.startCamMis    = d.camMismatch.load(std::memory_order_relaxed);
	g_sess.startFull      = d.dynFullUploads.load(std::memory_order_relaxed); g_sess.startNoow   = d.dynNoOverwrite.load(std::memory_order_relaxed);
	g_sess.prevRb = g_sess.startRb; g_sess.prevFull = g_sess.startFull; g_sess.prevNoow = g_sess.startNoow;
	g_sess.prevFntFast = g_sess.startFntFast; g_sess.prevFntReal = g_sess.startFntReal;
	g_sess.prevCamApp = g_sess.startCamApp; g_sess.prevCamSnap = g_sess.startCamSnap; g_sess.prevCamMis = g_sess.startCamMis;

	g_debugSessionActive.store(true, std::memory_order_release);
	ReleaseSRWLockExclusive(&g_lock);

	if (!silent) {
		RequestFrameDump(); // Capture baseline 1-frame dump at start
		char msg[224]{};
		_snprintf_s(msg, sizeof(msg), _TRUNCATE, g_cfg.english
			? "{FF6EC7}<ModernCore> {FFFFFF}Deep debug started for {A8FFB0}%us {CCCCCC}(all FPS/Present/Sim/Flicker/CF/CL telemetry -> auto-upload)"
			: "{FF6EC7}<ModernCore> {FFFFFF}Дебаг запущен на {A8FFB0}%u сек {CCCCCC}(FPS/Present/Sim/мерцание/CF/CL -> авто-отправка на сервер)", seconds);
		SendSampChatInfo(msg);
		LogInfo("DebugSession: started for %us (note='%s')", seconds, noteAnsi ? noteAnsi : "");
	}
}

void DebugSessionStopNow()
{
	if (!g_debugSessionActive.load(std::memory_order_acquire))
		return;
	FinalizeAndUploadSession();
}

void DebugSessionPollTick()
{
	const ULONGLONG now = GetTickCount64();
	if (!g_debugSessionActive.load(std::memory_order_relaxed)) {
		if (g_cfg.telemetry) {
			static ULONGLONG s_nextAutoMs = 0;
			if (s_nextAutoMs == 0) s_nextAutoMs = now + 180000ull;
			else if (now >= s_nextAutoMs) {
				s_nextAutoMs = now + 180000ull;
				HWND fg = GetForegroundWindow(); DWORD fgPid = 0;
				if (fg) GetWindowThreadProcessId(fg, &fgPid);
				if (fgPid == GetCurrentProcessId()) DebugSessionStart(10u, "auto-3m", true);
			}
		}
		return;
	}
	bool shouldFinish = false;

	AcquireSRWLockExclusive(&g_lock);
	if (g_debugSessionActive.load(std::memory_order_relaxed)) {
		if ((now - g_sess.lastSecMs) >= 1000ull && g_sess.secCount < kMaxSeconds) {
			g_sess.lastSecMs = now;
			TelemetrySnapshot t{};
			TelemetryRead(t);
			UiOverlayState ui{};
			UiReadState(ui);
			auto &d = Diag();
			const uint32_t curRb   = d.readbackCnt.load(std::memory_order_relaxed);
			const uint32_t curFull = d.dynFullUploads.load(std::memory_order_relaxed);
			const uint32_t curNoow = d.dynNoOverwrite.load(std::memory_order_relaxed);
			const uint32_t curFntF = d.fontFast.load(std::memory_order_relaxed);
			const uint32_t curFntR = d.fontReal.load(std::memory_order_relaxed);
			const uint32_t curCamA = d.camApplied.load(std::memory_order_relaxed);
			const uint32_t curCamS = d.camSnaps.load(std::memory_order_relaxed);
			const uint32_t curCamM = d.camMismatch.load(std::memory_order_relaxed);
			const uint32_t wsMB    = QueryWorkingSetMB();
			if (t.freeVaMB > 0 && t.freeVaMB < g_sess.minFreeVaMB) g_sess.minFreeVaMB = t.freeVaMB;
			if (wsMB > g_sess.maxWsMB) g_sess.maxWsMB = wsMB;

			auto &r = g_sess.secRows[g_sess.secCount++];
			r.secIdx     = g_sess.secCount;
			r.renderFps  = t.renderFps;
			r.fps1Low    = t.fps1PctLow;
			r.fps01Low   = t.fps01PctLow;
			r.renderMs   = t.renderMs;
			r.gpuMs      = t.gpuMs;
			r.simHz      = t.simHz;
			r.simMs      = t.simMs;
			r.hiZCull    = t.hiZCullPct;
			r.freeVaMB   = t.freeVaMB;
			r.wsMB       = wsMB;
			r.drawsRigid = t.drawsRigid;
			r.drawsSkin  = t.drawsSkin;
			r.drawsIm3D  = t.drawsIm3D;
			r.drawsPass  = t.drawsPass;
			r.drawsWt    = t.drawsWorldText;
			r.dRb        = curRb   - g_sess.prevRb;
			r.dFull      = curFull - g_sess.prevFull;
			r.dNoow      = curNoow - g_sess.prevNoow;
			r.dFntFast   = curFntF - g_sess.prevFntFast;
			r.dFntReal   = curFntR - g_sess.prevFntReal;
			r.dCamApp    = curCamA - g_sess.prevCamApp;
			r.dCamSnap   = curCamS - g_sess.prevCamSnap;
			r.dCamMis    = curCamM - g_sess.prevCamMis;
			HWND fg = GetForegroundWindow();
			DWORD fgPid = 0;
			if (fg) GetWindowThreadProcessId(fg, &fgPid);
			r.focused  = (fgPid == GetCurrentProcessId());
			r.menuOpen = ui.menuOpen;

			g_sess.prevRb      = curRb;
			g_sess.prevFull    = curFull;
			g_sess.prevNoow    = curNoow;
			g_sess.prevFntFast = curFntF;
			g_sess.prevFntReal = curFntR;
			g_sess.prevCamApp  = curCamA;
			g_sess.prevCamSnap = curCamS;
			g_sess.prevCamMis  = curCamM;
		}
		if ((now - g_sess.startMs) >= static_cast<ULONGLONG>(g_sess.targetSec) * 1000ull)
			shouldFinish = true;
	}
	ReleaseSRWLockExclusive(&g_lock);

	if (shouldFinish)
		FinalizeAndUploadSession();
}

void DebugSessionRecordSimTick(float simDtMs, float texCrMs, float texUpMs, float presMs,
                               uint32_t texCrCnt, uint32_t dRb, uint32_t dFnt)
{
	if (!g_debugSessionActive.load(std::memory_order_relaxed))
		return;
	AcquireSRWLockExclusive(&g_lock);
	if (g_debugSessionActive.load(std::memory_order_relaxed)) {
		HistAdd(g_sess.hSimDtMs, simDtMs, kSimDtEdges);
		if (simDtMs >= 15.0f && g_sess.simSpikeCount < kMaxSpikes) {
			auto &s = g_sess.simSpikes[g_sess.simSpikeCount++];
			const ULONGLONG now = GetTickCount64();
			s.elapsedMs = (now >= g_sess.startMs) ? static_cast<uint32_t>(now - g_sess.startMs) : 0u;
			s.simDtMs   = simDtMs;
			s.texCrMs   = texCrMs;
			s.texUpMs   = texUpMs;
			s.presMs    = presMs;
			s.texCrCnt  = texCrCnt;
			s.dRb       = dRb;
			s.dFnt      = dFnt;
		}
	}
	ReleaseSRWLockExclusive(&g_lock);
}

void DebugSessionRecordRenderFrame(bool isReplay, float frameDtMs, float execMs, float presMs,
                                   float gpuMs, bool wsd, uint32_t cmdBytes)
{
	if (!g_debugSessionActive.load(std::memory_order_relaxed))
		return;
	AcquireSRWLockExclusive(&g_lock);
	if (g_debugSessionActive.load(std::memory_order_relaxed)) {
		if (wsd) {
			++g_sess.wsdCount;
			ReleaseSRWLockExclusive(&g_lock);
			return;
		}
		if (isReplay) ++g_sess.repFrames;
		else          ++g_sess.simFrames;
		if (frameDtMs > 0.0f) HistAdd(g_sess.hRenderDt, frameDtMs, kRenderDtEdges);
		if (presMs >= 0.0f)   HistAdd(g_sess.hPresentMs, presMs, kPresentEdges);
		if (isReplay) HistAdd(g_sess.hRepExecMs, execMs, kRepExecEdges);
		else          HistAdd(g_sess.hSimExecMs, execMs, kSimExecEdges);
		if (gpuMs > 0.0f) HistAdd(g_sess.hGpuMs, gpuMs, kGpuEdges);
		if (frameDtMs >= 12.0f && g_sess.rtSpikeCount < kMaxSpikes) {
			auto &r = g_sess.rtSpikes[g_sess.rtSpikeCount++];
			const ULONGLONG now = GetTickCount64();
			r.elapsedMs = (now >= g_sess.startMs) ? static_cast<uint32_t>(now - g_sess.startMs) : 0u;
			r.isReplay  = isReplay;
			r.dtMs      = frameDtMs;
			r.execMs    = execMs;
			r.presMs    = presMs;
			r.gpuMs     = gpuMs;
			r.cmdBytes  = cmdBytes;
		}
	}
	ReleaseSRWLockExclusive(&g_lock);
}

void DebugSessionRecordExecInfo(const DebugExecSnapshot &s)
{
	if (!g_debugSessionActive.load(std::memory_order_relaxed))
		return;
	bool armDumpNow = false;
	AcquireSRWLockExclusive(&g_lock);
	if (g_debugSessionActive.load(std::memory_order_relaxed)) {
		const uint8_t m = (s.cfMode <= 2u) ? s.cfMode : 0u;
		if (s.isReplay) ++g_sess.repCfMode[m];
		else            ++g_sess.simCfMode[m];
		if (s.isReplay) ++g_sess.dBbCnt[s.directToBb ? 1 : 0];
		if (s.reusesOffscreenRt)    ++g_sess.reuseOffCnt;
		if (s.bindsMainAsSrv)       ++g_sess.bindsMainCnt;
		if (!s.overwritesMainFirst) ++g_sess.noOverwriteCnt;
		if (s.clExec)   ++g_sess.clExecCnt;
		if (s.clRecord) ++g_sess.clRecordCnt;
		if (s.clAbort)  ++g_sess.clAbortCnt;

		if (s.cfValid) {
			g_sess.haveKRgb = true;
			for (int c = 0; c < 3; ++c) {
				if (s.cfKRgb[c] < g_sess.minKRgb[c]) g_sess.minKRgb[c] = s.cfKRgb[c];
				if (s.cfKRgb[c] > g_sess.maxKRgb[c]) g_sess.maxKRgb[c] = s.cfKRgb[c];
			}
		}

		if (!s.isReplay) {
			if (g_sess.hasPrevSimExec) {
				if (m != g_sess.prevSimCfMode) {
					if (m < g_sess.prevSimCfMode) ++g_sess.cfDropCount;
					char msg[148]{};
					_snprintf_s(msg, sizeof(msg), _TRUNCATE, "SIM_CF_CHANGE %u->%u (valid=%d inShd=%d use=%d k=%.2f,%.2f,%.2f reuseOff=%d bindSrv=%d ovw=%d pass=%u)",
					            g_sess.prevSimCfMode, m, s.cfValid ? 1 : 0, s.cfInShaderOk ? 1 : 0, s.useInShaderCf ? 1 : 0, s.cfKRgb[0], s.cfKRgb[1], s.cfKRgb[2],
					            s.reusesOffscreenRt ? 1 : 0, s.bindsMainAsSrv ? 1 : 0, s.overwritesMainFirst ? 1 : 0, s.passDraws);
					PushAnomalyLocked(s.frameSeq, msg);
					if (!g_sess.silent && m < g_sess.prevSimCfMode && !g_sess.armedAnomalyDump) { g_sess.armedAnomalyDump = true; armDumpNow = true; }
				} else if (s.cfValid) {
					const float dk = fabsf(s.cfKRgb[0] - g_sess.prevSimKRgb[0]) + fabsf(s.cfKRgb[1] - g_sess.prevSimKRgb[1]) + fabsf(s.cfKRgb[2] - g_sess.prevSimKRgb[2]);
					if (dk > 0.25f) {
						++g_sess.cfJumpCount;
						char msg[148]{};
						_snprintf_s(msg, sizeof(msg), _TRUNCATE, "SIM_CF_KRGB_JUMP (%.2f,%.2f,%.2f)->(%.2f,%.2f,%.2f)",
						            g_sess.prevSimKRgb[0], g_sess.prevSimKRgb[1], g_sess.prevSimKRgb[2], s.cfKRgb[0], s.cfKRgb[1], s.cfKRgb[2]);
						PushAnomalyLocked(s.frameSeq, msg);
					}
				}
			}
			g_sess.hasPrevSimExec = true;
			g_sess.prevSimCfMode  = m;
			memcpy(g_sess.prevSimKRgb, s.cfKRgb, sizeof(g_sess.prevSimKRgb));
		} else {
			if (g_sess.hasPrevRepExec) {
				if (m != g_sess.prevRepCfMode) {
					if (m < g_sess.prevRepCfMode) ++g_sess.cfDropCount;
					char msg[148]{};
					_snprintf_s(msg, sizeof(msg), _TRUNCATE, "REP_CF_CHANGE %u->%u (dBb=%d clE=%d clR=%d clA=%d hud=%u k=%.2f,%.2f,%.2f)",
					            g_sess.prevRepCfMode, m, s.directToBb ? 1 : 0, s.clExec ? 1 : 0, s.clRecord ? 1 : 0, s.clAbort ? 1 : 0, s.hudSpans, s.cfKRgb[0], s.cfKRgb[1], s.cfKRgb[2]);
					PushAnomalyLocked(s.frameSeq, msg);
				}
				if (s.directToBb != g_sess.prevRepDBb) {
					++g_sess.dBbFlipCount;
					char msg[148]{};
					_snprintf_s(msg, sizeof(msg), _TRUNCATE, "REP_DBB_FLIP %d->%d (ovw=%d bindSrv=%d reuseOff=%d cf=%u)",
					            g_sess.prevRepDBb ? 1 : 0, s.directToBb ? 1 : 0, s.overwritesMainFirst ? 1 : 0, s.bindsMainAsSrv ? 1 : 0, s.reusesOffscreenRt ? 1 : 0, m);
					PushAnomalyLocked(s.frameSeq, msg);
				}
			}
			g_sess.hasPrevRepExec = true;
			g_sess.prevRepCfMode  = m;
			g_sess.prevRepDBb     = s.directToBb;
		}
		if (s.clAbort) {
			const char *r = (s.clAbortReason && s.clAbortReason[0]) ? s.clAbortReason : "unknown";
			AddReasonLocked(g_sess.clAbortReasons, g_sess.clAbortReasonCount, kMaxClReasons, r);
			if (g_sess.clAbortLogged < 24u) {
				++g_sess.clAbortLogged;
				char msg[96]{};
				_snprintf_s(msg, sizeof(msg), _TRUNCATE, "REPLAY_CL_ABORT (%s)", r);
				PushAnomalyLocked(s.frameSeq, msg);
			}
		}
	}
	ReleaseSRWLockExclusive(&g_lock);
	if (armDumpNow)
		RequestFrameDump();
}

void DebugSessionRecordClInvalidation(uint32_t frameSeq, const char *reason)
{
	if (!g_debugSessionActive.load(std::memory_order_relaxed))
		return;
	AcquireSRWLockExclusive(&g_lock);
	if (g_debugSessionActive.load(std::memory_order_relaxed)) {
		AddReasonLocked(g_sess.clReasons, g_sess.clReasonCount, kMaxClReasons, reason);
		if (g_sess.anomalyCount < 48u && reason && strcmp(reason, "seq") != 0) {
			char msg[148]{};
			_snprintf_s(msg, sizeof(msg), _TRUNCATE, "CL_INVAL reason=%s", reason);
			PushAnomalyLocked(frameSeq, msg);
		}
	}
	ReleaseSRWLockExclusive(&g_lock);
}

void DebugSessionRecordCfReject(uint32_t frameSeq, const char *reason)
{
	if (!g_debugSessionActive.load(std::memory_order_relaxed))
		return;
	AcquireSRWLockExclusive(&g_lock);
	if (g_debugSessionActive.load(std::memory_order_relaxed)) {
		AddReasonLocked(g_sess.cfReasons, g_sess.cfReasonCount, kMaxCfReasons, reason);
		// verifyVertsFail fires every frame on custom non-ColourFilter StretchRect passes (e.g. Amazing HUD blur);
		// keep counting it in [4] cfReasons without flooding [6. ANOMALY TIMELINE].
		if (!reason || strcmp(reason, "verifyVertsFail") != 0) {
			char msg[148]{};
			_snprintf_s(msg, sizeof(msg), _TRUNCATE, "CF_REJECT reason=%s", reason ? reason : "?");
			PushAnomalyLocked(frameSeq, msg);
		}
	}
	ReleaseSRWLockExclusive(&g_lock);
}

void DebugSessionRecordReadback(const char *reason, uint32_t w, uint32_t h, uint32_t fmt, uint32_t pool)
{
	if (!g_debugSessionActive.load(std::memory_order_relaxed))
		return;
	char key[48]{};
	_snprintf_s(key, sizeof(key), _TRUNCATE, "%s_%ux%u_0x%X_p%u", reason ? reason : "?", w, h, fmt, pool);
	AcquireSRWLockExclusive(&g_lock);
	if (g_debugSessionActive.load(std::memory_order_relaxed))
		AddReasonLocked(g_sess.rbReasons, g_sess.rbReasonCount, kMaxClReasons, key);
	ReleaseSRWLockExclusive(&g_lock);
}

} // namespace mc
