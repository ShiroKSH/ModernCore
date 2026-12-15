// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "camera_debug.h"
#include "../core/config.h"
#include "../core/log.h"
#include "../core/render_debug.h"
#include "../core/samp_detect.h"
#include "../sim/subtick_engine.h"

#include <atomic>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <windows.h>

namespace mc::input {

namespace {

constexpr uint32_t kMaxSimSamples = 2048u;
constexpr uint32_t kMaxRndSamples = 8192u;
constexpr float    kRadToDeg      = 57.29577951308232f;

enum : uint32_t {
	kStateIdle      = 0u,
	kStateRecording = 1u,
	kStateFlushing  = 2u,
};

struct CamDbgBuffers {
	CamDbgSimSample sim[kMaxSimSamples]{};
	CamDbgRndSample rnd[kMaxRndSamples]{};
};

std::atomic<uint32_t> g_state{ kStateIdle };
std::atomic<int32_t>  g_rndInFlight{ 0 };
std::atomic<uint32_t> g_simCount{ 0u };
std::atomic<uint32_t> g_rndCount{ 0u };

CamDbgBuffers   *g_buf         = nullptr;
int64_t          g_startQpc    = 0;
int64_t          g_endQpc      = 0;
int64_t          g_qpcFreq     = 1;
uint32_t         g_durationSec = 8u;
CamDbgHeaderInfo g_startHdr{};

double QpcToMs(int64_t delta)
{
	return (g_qpcFreq > 0) ? (static_cast<double>(delta) * 1000.0 / static_cast<double>(g_qpcFreq)) : 0.0;
}

void FormatSnapMask(uint8_t mask, char *out, size_t cap)
{
	if (mask == 0u) {
		_snprintf_s(out, cap, _TRUNCATE, "-");
		return;
	}
	char tmp[64]{};
	size_t n = 0;
	auto add = [&](const char *s) {
		if (n > 0 && n + 1 < sizeof(tmp)) tmp[n++] = '|';
		while (*s && n + 1 < sizeof(tmp)) tmp[n++] = *s++;
		tmp[n] = '\0';
	};
	if (mask & 0x01u) add("DIST");
	if (mask & 0x02u) add("DYAW");
	if (mask & 0x04u) add("DPIT");
	if (mask & 0x08u) add("FLIP");
	if (mask & 0x10u) add("JUSW");
	if (mask & 0x20u) add("MODE");
	if (mask & 0x40u) add("TGT");
	if (mask & 0x80u) add("INIT");
	_snprintf_s(out, cap, _TRUNCATE, "%s", tmp);
}

void FlushAndFree(const CamDbgHeaderInfo &endHdr)
{
	// Transition Recording -> Flushing and wait for any in-flight RenderThread write to exit.
	g_state.store(kStateFlushing, std::memory_order_seq_cst);
	for (int spin = 0; spin < 50000 && g_rndInFlight.load(std::memory_order_seq_cst) > 0; ++spin) {
		YieldProcessor();
		if ((spin & 1023) == 1023) Sleep(1);
	}

	CamDbgBuffers *buf = g_buf;
	const uint32_t simN = g_simCount.load(std::memory_order_acquire);
	const uint32_t rndN = g_rndCount.load(std::memory_order_acquire);

	char outPath[MAX_PATH]{};
	_snprintf_s(outPath, sizeof(outPath), _TRUNCATE, "%s\\ModernCore_camdebug.log", PluginDir());

	uint32_t snapTotal = 0u, snapMaskCounts[8] = {};
	uint32_t modeTransitions = 0u, aimEnter = 0u, aimExit = 0u;
	float    maxSimDPitDeg = 0.0f, maxSimNonMPitDeg = 0.0f;
	float    maxRndDPitDeg = 0.0f, maxRndDPosZ = 0.0f;
	uint32_t pitReversals = 0u;

	struct JumpInfo {
		uint32_t rndIdx    = 0;
		float    dPitDeg   = 0.0f;
		float    dPosZ     = 0.0f;
		bool     isFirst   = false;
	};
	constexpr int kTopJumps = 16;
	JumpInfo topJumps[kTopJumps]{};
	int numTop = 0;

	if (buf) {
		for (uint32_t i = 0; i < simN; ++i) {
			const auto &s = buf->sim[i];
			if (s.snapped) {
				++snapTotal;
				for (int b = 0; b < 8; ++b) {
					if (s.snapMask & (1u << b)) ++snapMaskCounts[b];
				}
			}
			if (s.mode != s.prevMode) {
				++modeTransitions;
				if (s.prevMode == 4 && s.mode == 53) ++aimEnter;
				if (s.prevMode == 53 && s.mode == 4) ++aimExit;
			}
			const float ap = fabsf(s.actDPitch * kRadToDeg);
			const float np = fabsf(s.nonMouseDPitch * kRadToDeg);
			if (ap > maxSimDPitDeg) maxSimDPitDeg = ap;
			if (np > maxSimNonMPitDeg) maxSimNonMPitDeg = np;
		}

		float prevDPitSign = 0.0f;
		for (uint32_t i = 1; i < rndN; ++i) {
			const auto &cur  = buf->rnd[i];
			const auto &prev = buf->rnd[i - 1u];
			const float dPitDeg = (cur.outPitch - prev.outPitch) * kRadToDeg;
			const float dPosZ   = cur.outPos[2] - prev.outPos[2];
			const float absDPit = fabsf(dPitDeg);
			const float absDZ   = fabsf(dPosZ);
			if (absDPit > maxRndDPitDeg) maxRndDPitDeg = absDPit;
			if (absDZ > maxRndDPosZ) maxRndDPosZ = absDZ;
			if (absDPit > 0.35f) {
				const float sgn = (dPitDeg > 0.0f) ? 1.0f : -1.0f;
				if (prevDPitSign != 0.0f && sgn != prevDPitSign)
					++pitReversals;
				prevDPitSign = sgn;
			}
			const bool isFirst = (cur.frameId != prev.frameId);
			if (absDPit > 0.25f || absDZ > 0.04f) {
				const float score = absDPit + absDZ * 20.0f;
				int worst = -1;
				float worstScore = 1e30f;
				if (numTop < kTopJumps) {
					worst = numTop++;
					worstScore = -1.0f;
				} else {
					for (int k = 0; k < kTopJumps; ++k) {
						const float sc = fabsf(topJumps[k].dPitDeg) + fabsf(topJumps[k].dPosZ) * 20.0f;
						if (sc < worstScore) { worstScore = sc; worst = k; }
					}
				}
				if (worst >= 0 && score > worstScore) {
					topJumps[worst] = { i, dPitDeg, dPosZ, isFirst };
				}
			}
		}
		// Sort top jumps by descending |dPitDeg| + 20*|dPosZ|.
		for (int a = 0; a < numTop; ++a) {
			for (int b = a + 1; b < numTop; ++b) {
				const float sa = fabsf(topJumps[a].dPitDeg) + fabsf(topJumps[a].dPosZ) * 20.0f;
				const float sb = fabsf(topJumps[b].dPitDeg) + fabsf(topJumps[b].dPosZ) * 20.0f;
				if (sb > sa) {
					const JumpInfo tmp = topJumps[a];
					topJumps[a] = topJumps[b];
					topJumps[b] = tmp;
				}
			}
		}

		FILE *f = nullptr;
		fopen_s(&f, outPath, "wb");
		if (f) {
			LARGE_INTEGER nowLi{};
			QueryPerformanceCounter(&nowLi);
			const double durSec = QpcToMs(nowLi.QuadPart - g_startQpc) / 1000.0;

			fprintf(f, "========================================================================\n");
			fprintf(f, "ModernCore Camera1000Hz Diagnostic Trace (/mc debug)\n");
			fprintf(f, "========================================================================\n");
			fprintf(f, "Duration=%.2fs SimSamples=%u/%u RndSamples=%u/%u\n",
			        durSec, simN, kMaxSimSamples, rndN, kMaxRndSamples);
			fprintf(f, "Config: SimHz=%u PedTick=%u MaxFps=%u CamInterp=%d Raw1000=%d Decoupled=%d SubtickAct=%d SubtickDS=%d\n",
			        g_cfg.simHz, g_cfg.pedTickHz, GetMaxFps(),
			        g_cfg.cameraInterp ? 1 : 0, g_cfg.rawInput1000Hz ? 1 : 0, g_cfg.decoupledTick ? 1 : 0,
			        mc::sim::IsSubtickEngineActive() ? 1 : 0, mc::sim::IsSubtickDownsampleActive() ? 1 : 0);
			fprintf(f, "Mouse: YPatchedToX=%d accelH=%.6f accelV=%.6f xInv=%u yInv=%u\n",
			        endHdr.yPatchedToX ? 1 : 0, endHdr.accelH, endHdr.accelV,
			        static_cast<unsigned>(endHdr.xInv), static_cast<unsigned>(endHdr.yInv));
			fprintf(f, "Calib[4]  start=(yaw=%.6f[%u] pit=%.6f[%u]) end=(yaw=%.6f[%u] pit=%.6f[%u])\n",
			        g_startHdr.cal4Yaw, g_startHdr.cal4YH, g_startHdr.cal4Pitch, g_startHdr.cal4PH,
			        endHdr.cal4Yaw, endHdr.cal4YH, endHdr.cal4Pitch, endHdr.cal4PH);
			fprintf(f, "Calib[53] start=(yaw=%.6f[%u] pit=%.6f[%u]) end=(yaw=%.6f[%u] pit=%.6f[%u])\n",
			        g_startHdr.cal53Yaw, g_startHdr.cal53YH, g_startHdr.cal53Pitch, g_startHdr.cal53PH,
			        endHdr.cal53Yaw, endHdr.cal53YH, endHdr.cal53Pitch, endHdr.cal53PH);
			fprintf(f, "\n--- SUMMARY ---\n");
			fprintf(f, "ModeTransitions=%u (4->53: %u, 53->4: %u) Snaps=%u [DIST=%u DYAW=%u DPIT=%u FLIP=%u JUSW=%u MODE=%u TGT=%u INIT=%u]\n",
			        modeTransitions, aimEnter, aimExit, snapTotal,
			        snapMaskCounts[0], snapMaskCounts[1], snapMaskCounts[2], snapMaskCounts[3],
			        snapMaskCounts[4], snapMaskCounts[5], snapMaskCounts[6], snapMaskCounts[7]);
			fprintf(f, "MaxSim|actDPit|=%.2fdeg MaxSim|nonMPit|=%.2fdeg | MaxRnd|dPit|=%.2fdeg MaxRnd|dPosZ|=%.3fm PitReversals(>0.35deg)=%u\n",
			        maxSimDPitDeg, maxSimNonMPitDeg, maxRndDPitDeg, maxRndDPosZ, pitReversals);

			if (numTop > 0) {
				fprintf(f, "\n--- TOP VERTICAL RENDER JUMPS ---\n");
				for (int k = 0; k < numTop; ++k) {
					const auto &j = topJumps[k];
					const auto &r = buf->rnd[j.rndIdx];
					const auto &p = buf->rnd[j.rndIdx - 1u];
					fprintf(f, "  #%02d t=%.2fms f=%llu(%s) mode=%d->%d snap=%u->%u a=%.3f->%.3f dPit=%+.2fdeg (pit=%.2f->%.2f) dPosZ=%+.3fm liveDy=%d->%d liveDPit=%+.2fdeg nonMPit=%+.2fdeg projS=%.4f->%.4f\n",
					        k + 1, QpcToMs(r.nowQpc - g_startQpc), static_cast<unsigned long long>(r.frameId),
					        j.isFirst ? "NEW_SIM" : "REPLAY",
					        static_cast<int>(p.mode), static_cast<int>(r.mode),
					        static_cast<unsigned>(p.snapped), static_cast<unsigned>(r.snapped),
					        p.alpha, r.alpha, j.dPitDeg, p.outPitch * kRadToDeg, r.outPitch * kRadToDeg,
					        j.dPosZ, p.liveDy, r.liveDy, r.effLiveDPitch * kRadToDeg, r.nonMouseDPit * kRadToDeg,
					        p.projScale, r.projScale);
				}
			}

			fprintf(f, "\n--- SIM TICKS (%u) ---\n", simN);
			fprintf(f, "tMs,fId,dtMs,perMs,origErrMs,actC,mode,prevM,c0M,c1M,jSw,smAim,snap,mask,lmb,rmb,rawDx,rawDy,gtaDx,gtaDy,scY,scP,fov,pY,prevPY,yawD,pitD,actDYD,actDPD,predDPD,nmDPD,camX,camY,camZ,tgtZ,locX,locY,locZ,locPrevZ\n");
			for (uint32_t i = 0; i < simN; ++i) {
				const auto &s = buf->sim[i];
				char mStr[64]{};
				FormatSnapMask(s.snapMask, mStr, sizeof(mStr));
				fprintf(f, "%.2f,%llu,%.2f,%.2f,%+.2f,%u,%d,%d,%d,%d,%u,%u,%u,%s,%u,%u,%d,%d,%.1f,%.1f,%.6f,%.6f,%.1f,%.4f,%.4f,%.2f,%.2f,%+.2f,%+.2f,%+.2f,%+.2f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
				        QpcToMs(s.qpc - g_startQpc), static_cast<unsigned long long>(s.frameId),
				        s.simDtMs, QpcToMs(s.simPeriodQpc), QpcToMs(s.qpc - s.publishQpc),
				        static_cast<unsigned>(s.activeCam),
				        static_cast<int>(s.mode), static_cast<int>(s.prevMode),
				        static_cast<int>(s.cam0Mode), static_cast<int>(s.cam1Mode),
				        static_cast<unsigned>(s.justSwitched), static_cast<unsigned>(s.smoothAim),
				        static_cast<unsigned>(s.snapped), mStr,
				        static_cast<unsigned>(s.lmbHeld), static_cast<unsigned>(s.rmbHeld),
				        s.consDx, s.consDy, s.gtaDx, s.gtaDy,
				        s.scaleYaw, s.scalePitch, s.fov, s.currProjY, s.prevProjY,
				        s.currYaw * kRadToDeg, s.currPitch * kRadToDeg,
				        s.actDYaw * kRadToDeg, s.actDPitch * kRadToDeg,
				        s.predDPitch * kRadToDeg, s.nonMouseDPitch * kRadToDeg,
				        s.camPos[0], s.camPos[1], s.camPos[2], s.tgtPos[2],
				        s.locCurr[0], s.locCurr[1], s.locCurr[2], s.locPrev[2]);
			}

			fprintf(f, "\n--- RENDER FRAMES (%u) ---\n", rndN);
			fprintf(f, "tMs,fId,kind,evalOffMs,mode,snap,a,u,liveDx,liveDy,liveDYD,liveDPD,nmDPD,outYawD,outPitD,dPitD,outX,outY,outZ,dZ,projS,radDYD\n");
			for (uint32_t i = 0; i < rndN; ++i) {
				const auto &r = buf->rnd[i];
				const bool isFirst = (i == 0u) || (r.frameId != buf->rnd[i - 1u].frameId);
				const float dPitD  = (i > 0u) ? ((r.outPitch - buf->rnd[i - 1u].outPitch) * kRadToDeg) : 0.0f;
				const float dZ     = (i > 0u) ? (r.outPos[2] - buf->rnd[i - 1u].outPos[2]) : 0.0f;
				fprintf(f, "%.2f,%llu,%s,%+.2f,%d,%u,%.3f,%.3f,%d,%d,%+.2f,%+.2f,%+.2f,%.2f,%.2f,%+.2f,%.3f,%.3f,%.3f,%+.3f,%.4f,%+.2f\n",
				        QpcToMs(r.nowQpc - g_startQpc), static_cast<unsigned long long>(r.frameId),
				        isFirst ? "SIM" : "REP", QpcToMs(r.nowQpc - r.publishQpc),
				        static_cast<int>(r.mode), static_cast<unsigned>(r.snapped),
				        r.alpha, r.u, r.liveDx, r.liveDy,
				        r.liveDYaw * kRadToDeg, r.effLiveDPitch * kRadToDeg, r.nonMouseDPit * kRadToDeg,
				        r.outYaw * kRadToDeg, r.outPitch * kRadToDeg, dPitD,
				        r.outPos[0], r.outPos[1], r.outPos[2], dZ,
				        r.projScale, r.radarDYaw * kRadToDeg);
			}

			fclose(f);
			LogInfo("CamDebug: saved %s (sim=%u rnd=%u snaps=%u maxRndDPit=%.2fdeg rev=%u)",
			        outPath, simN, rndN, snapTotal, maxRndDPitDeg, pitReversals);
		} else {
			LogWarn("CamDebug: failed to open %s for writing", outPath);
		}
	}

	g_buf = nullptr;
	delete buf;
	g_simCount.store(0u, std::memory_order_relaxed);
	g_rndCount.store(0u, std::memory_order_relaxed);
	g_state.store(kStateIdle, std::memory_order_release);
	mc::RenderDebugStopAndFlush();

	char chat[256]{};
	_snprintf_s(chat, sizeof(chat), _TRUNCATE,
	            "{FF6EC7}<ModernCore> {FFFFFF}Debug saved {A8FFB0}camdebug + renderdebug.log {CCCCCC}(sim=%u rnd=%u snaps=%u maxPit=%.1fdeg)",
	            simN, rndN, snapTotal, maxRndDPitDeg);
	SendSampChatInfo(chat);
}

} // namespace

bool IsCameraDebugRecording()
{
	return g_state.load(std::memory_order_relaxed) == kStateRecording;
}

bool CameraDebugToggle(uint32_t durationSec, const CamDbgHeaderInfo &hdr)
{
	if (g_state.load(std::memory_order_acquire) == kStateRecording) {
		FlushAndFree(hdr);
		return false;
	}
	if (g_state.load(std::memory_order_acquire) != kStateIdle)
		return false;

	LARGE_INTEGER freq{}, now{};
	QueryPerformanceFrequency(&freq);
	QueryPerformanceCounter(&now);
	g_qpcFreq     = (freq.QuadPart > 0) ? freq.QuadPart : 1;
	g_durationSec = (durationSec >= 1u && durationSec <= 30u) ? durationSec : 8u;
	g_startQpc    = now.QuadPart;
	g_endQpc      = now.QuadPart + static_cast<int64_t>(g_durationSec) * g_qpcFreq;
	g_startHdr    = hdr;

	g_buf = new CamDbgBuffers();
	g_simCount.store(0u, std::memory_order_relaxed);
	g_rndCount.store(0u, std::memory_order_relaxed);
	g_state.store(kStateRecording, std::memory_order_release);
	mc::RenderDebugStart(g_startQpc, g_qpcFreq);

	LogInfo("CamDebug: recording started (%us, SimHz=%u PedTick=%u MaxFps=%u)",
	        g_durationSec, g_cfg.simHz, g_cfg.pedTickHz, GetMaxFps());
	char chat[224]{};
	_snprintf_s(chat, sizeof(chat), _TRUNCATE,
	            "{FF6EC7}<ModernCore> {FFFFFF}Full Debug {A8FFB0}REC %us {CCCCCC}(rotate camera / look at flicker; /mc debug to stop)",
	            g_durationSec);
	SendSampChatInfo(chat);
	return true;
}

void CameraDebugRecordSim(const CamDbgSimSample &sample)
{
	if (g_state.load(std::memory_order_acquire) != kStateRecording || !g_buf)
		return;
	const uint32_t idx = g_simCount.load(std::memory_order_relaxed);
	if (idx < kMaxSimSamples) {
		g_buf->sim[idx] = sample;
		g_simCount.store(idx + 1u, std::memory_order_release);
	}
	if (mc::IsRenderDebugRecording()) {
		const float cp = cosf(sample.currPitch);
		const float fwd[3] = { sinf(sample.currYaw) * cp, cosf(sample.currYaw) * cp, sinf(sample.currPitch) };
		mc::RenderDebugRecordSimCam(sample.frameId, sample.camPos, fwd);
	}
}

void CameraDebugRecordRender(const CamDbgRndSample &sample)
{
	if (g_state.load(std::memory_order_relaxed) != kStateRecording)
		return;
	g_rndInFlight.fetch_add(1, std::memory_order_seq_cst);
	if (g_state.load(std::memory_order_seq_cst) == kStateRecording && g_buf) {
		const uint32_t idx = g_rndCount.load(std::memory_order_relaxed);
		if (idx < kMaxRndSamples) {
			g_buf->rnd[idx] = sample;
			g_rndCount.store(idx + 1u, std::memory_order_release);
		}
	}
	g_rndInFlight.fetch_sub(1, std::memory_order_seq_cst);
}

void CameraDebugPoll(const CamDbgHeaderInfo &hdr)
{
	if (g_state.load(std::memory_order_acquire) != kStateRecording)
		return;
	LARGE_INTEGER now{};
	QueryPerformanceCounter(&now);
	const uint32_t simN = g_simCount.load(std::memory_order_relaxed);
	const uint32_t rndN = g_rndCount.load(std::memory_order_relaxed);
	if (now.QuadPart >= g_endQpc || simN >= kMaxSimSamples || rndN >= kMaxRndSamples) {
		FlushAndFree(hdr);
	}
}

} // namespace mc::input
