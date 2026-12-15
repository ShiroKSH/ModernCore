// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "render_debug.h"
#include "config.h"
#include "log.h"
#include "sentinel.h"

#include <algorithm>
#include <atomic>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unordered_map>
#include <vector>
#include <windows.h>

namespace mc {

namespace {

constexpr uint32_t kMaxCaptured   = 24576u; // ~16 Sim frames x 1500 draws
constexpr uint32_t kMaxRejected   = 4096u;
constexpr uint32_t kMaxBatchExec  = 4096u;
constexpr uint32_t kMaxPoolEvents = 1024u;
constexpr uint32_t kMaxSimCams    = 256u;
constexpr uint32_t kMaxSimFlushes = 512u;

enum : uint32_t {
	kStateIdle      = 0u,
	kStateRecording = 1u,
	kStateFlushing  = 2u,
};

struct SimCamSnap {
	uint64_t simFrameId = 0;
	float    pos[3]     = {};
	float    fwd[3]     = {};
};

struct SimFlushSnap {
	uint64_t simFrameId = 0;
	uint32_t batchIdx   = 0;
	uint32_t itemCount  = 0;
	float    dnBalance  = 0.0f;
	float    fogStart   = 0.0f;
	float    fogEnd     = 0.0f;
};

struct RndDbgBuffers {
	RndDbgCapturedItem captured[kMaxCaptured]{};
	RndDbgRejectedItem rejected[kMaxRejected]{};
	RndDbgBatchExec    execs[kMaxBatchExec]{};
	RndDbgPoolEvent    events[kMaxPoolEvents]{};
	SimCamSnap         simCams[kMaxSimCams]{};
	SimFlushSnap       flushes[kMaxSimFlushes]{};
};

std::atomic<uint32_t> g_state{ kStateIdle };
std::atomic<int32_t>  g_inFlight{ 0 };
std::atomic<uint32_t> g_capCnt{ 0u };
std::atomic<uint32_t> g_rejCnt{ 0u };
std::atomic<uint32_t> g_execCnt{ 0u };
std::atomic<uint32_t> g_evCnt{ 0u };
std::atomic<uint32_t> g_camCnt{ 0u };
std::atomic<uint32_t> g_flushCnt{ 0u };

RndDbgBuffers *g_buf      = nullptr;
int64_t        g_startQpc = 0;
int64_t        g_qpcFreq  = 1;

double QpcToMs(int64_t delta)
{
	return (g_qpcFreq > 0) ? (static_cast<double>(delta) * 1000.0 / static_cast<double>(g_qpcFreq)) : 0.0;
}

const char *PassName(uint8_t p)
{
	switch (p) {
	case 0: return "Opaque";
	case 1: return "Cutout";
	case 2: return "Trans";
	default: return "?";
	}
}

const char *PipeName(uint8_t p)
{
	switch (p) {
	case 0: return "Def";
	case 1: return "Bld";
	case 2: return "DN";
	case 3: return "Car";
	default: return "?";
	}
}

const char *RejName(uint8_t r)
{
	switch (r) {
	case 1: return "matfx";
	case 2: return "noPrelitNorm";
	case 3: return "geomCache";
	case 4: return "rsState";
	case 5: return "texSwap";
	case 6: return "notMainOrPS";
	default: return "?";
	}
}

const char *HiZPathName(uint8_t p)
{
	switch (p) {
	case 0: return "Direct";
	case 1: return "SameViewSB";
	case 2: return "ReuseHiZ";
	case 3: return "TwoPhaseHiZ";
	case 4: return "SinglePhase";
	case 5: return "FallbackGrp";
	default: return "?";
	}
}

const char *PoolEvName(uint8_t k)
{
	switch (k) {
	case 1: return "TexGrow";
	case 2: return "TexMigrateMip";
	case 3: return "TexRevUp";
	case 4: return "TexEvict";
	case 5: return "TexTrim";
	case 6: return "GeomEvict";
	case 7: return "HiZClear";
	default: return "?";
	}
}

bool FindSimCam(const RndDbgBuffers *buf, uint32_t camN, uint64_t frameId, float outPos[3], float outFwd[3])
{
	for (uint32_t i = 0; i < camN; ++i) {
		if (buf->simCams[i].simFrameId == frameId) {
			memcpy(outPos, buf->simCams[i].pos, 12);
			memcpy(outFwd, buf->simCams[i].fwd, 12);
			return true;
		}
	}
	if (camN > 0) {
		memcpy(outPos, buf->simCams[0].pos, 12);
		memcpy(outFwd, buf->simCams[0].fwd, 12);
		return true;
	}
	return false;
}

float Dist3(const float a[3], const float b[3])
{
	const float dx = a[0] - b[0];
	const float dy = a[1] - b[1];
	const float dz = a[2] - b[2];
	return sqrtf(dx * dx + dy * dy + dz * dz);
}

uint64_t MakeDrawIdent(const RndDbgCapturedItem &it)
{
	return (static_cast<uint64_t>(it.atomicLow) << 32u) ^
	       (static_cast<uint64_t>(it.baseVertex) << 16u) ^
	       static_cast<uint64_t>(it.indexStart);
}

} // namespace

bool IsRenderDebugRecording()
{
	return g_state.load(std::memory_order_relaxed) == kStateRecording;
}

void RenderDebugStart(int64_t startQpc, int64_t qpcFreq)
{
	if (g_state.load(std::memory_order_acquire) != kStateIdle)
		return;
	g_startQpc = startQpc;
	g_qpcFreq  = (qpcFreq > 0) ? qpcFreq : 1;
	g_buf      = new RndDbgBuffers();
	g_capCnt.store(0u, std::memory_order_relaxed);
	g_rejCnt.store(0u, std::memory_order_relaxed);
	g_execCnt.store(0u, std::memory_order_relaxed);
	g_evCnt.store(0u, std::memory_order_relaxed);
	g_camCnt.store(0u, std::memory_order_relaxed);
	g_flushCnt.store(0u, std::memory_order_relaxed);
	g_state.store(kStateRecording, std::memory_order_release);
}

void RenderDebugRecordSimCam(uint64_t simFrameId, const float camPos[3], const float camFwd[3])
{
	if (g_state.load(std::memory_order_relaxed) != kStateRecording)
		return;
	g_inFlight.fetch_add(1, std::memory_order_seq_cst);
	if (g_state.load(std::memory_order_seq_cst) == kStateRecording && g_buf) {
		const uint32_t idx = g_camCnt.fetch_add(1u, std::memory_order_relaxed);
		if (idx < kMaxSimCams) {
			auto &s = g_buf->simCams[idx];
			s.simFrameId = simFrameId;
			memcpy(s.pos, camPos, 12);
			memcpy(s.fwd, camFwd, 12);
		}
	}
	g_inFlight.fetch_sub(1, std::memory_order_seq_cst);
}

void RenderDebugRecordCaptured(const RndDbgCapturedItem &item)
{
	if (g_state.load(std::memory_order_relaxed) != kStateRecording)
		return;
	g_inFlight.fetch_add(1, std::memory_order_seq_cst);
	if (g_state.load(std::memory_order_seq_cst) == kStateRecording && g_buf) {
		const uint32_t idx = g_capCnt.fetch_add(1u, std::memory_order_relaxed);
		if (idx < kMaxCaptured)
			g_buf->captured[idx] = item;
	}
	g_inFlight.fetch_sub(1, std::memory_order_seq_cst);
}

void RenderDebugRecordRejected(const RndDbgRejectedItem &item)
{
	if (g_state.load(std::memory_order_relaxed) != kStateRecording)
		return;
	g_inFlight.fetch_add(1, std::memory_order_seq_cst);
	if (g_state.load(std::memory_order_seq_cst) == kStateRecording && g_buf) {
		const uint32_t idx = g_rejCnt.fetch_add(1u, std::memory_order_relaxed);
		if (idx < kMaxRejected)
			g_buf->rejected[idx] = item;
	}
	g_inFlight.fetch_sub(1, std::memory_order_seq_cst);
}

void RenderDebugNotifyBatchFlush(uint64_t simFrameId, uint32_t batchIdx, uint32_t itemCount,
                                 float dnBalance, float fogStart, float fogEnd)
{
	if (g_state.load(std::memory_order_relaxed) != kStateRecording)
		return;
	g_inFlight.fetch_add(1, std::memory_order_seq_cst);
	if (g_state.load(std::memory_order_seq_cst) == kStateRecording && g_buf) {
		const uint32_t idx = g_flushCnt.fetch_add(1u, std::memory_order_relaxed);
		if (idx < kMaxSimFlushes) {
			g_buf->flushes[idx] = { simFrameId, batchIdx, itemCount, dnBalance, fogStart, fogEnd };
		}
	}
	g_inFlight.fetch_sub(1, std::memory_order_seq_cst);
}

void RenderDebugRecordBatchExec(const RndDbgBatchExec &ev)
{
	if (g_state.load(std::memory_order_relaxed) != kStateRecording)
		return;
	// Subsample stationary same-view replay batches (1/16) so 2000+ FPS replays never exhaust the
	// 4096-entry log buffer before the user starts rotating the camera!
	if (ev.isReplay && ev.sameView && (ev.frameSeq & 15u) != 0u)
		return;
	g_inFlight.fetch_add(1, std::memory_order_seq_cst);
	if (g_state.load(std::memory_order_seq_cst) == kStateRecording && g_buf) {
		const uint32_t idx = g_execCnt.fetch_add(1u, std::memory_order_relaxed);
		if (idx < kMaxBatchExec)
			g_buf->execs[idx] = ev;
	}
	g_inFlight.fetch_sub(1, std::memory_order_seq_cst);
}

void RenderDebugRecordPoolEvent(const RndDbgPoolEvent &ev)
{
	if (g_state.load(std::memory_order_relaxed) != kStateRecording)
		return;
	g_inFlight.fetch_add(1, std::memory_order_seq_cst);
	if (g_state.load(std::memory_order_seq_cst) == kStateRecording && g_buf) {
		const uint32_t idx = g_evCnt.fetch_add(1u, std::memory_order_relaxed);
		if (idx < kMaxPoolEvents)
			g_buf->events[idx] = ev;
	}
	g_inFlight.fetch_sub(1, std::memory_order_seq_cst);
}

void RenderDebugStopAndFlush()
{
	if (g_state.load(std::memory_order_acquire) != kStateRecording)
		return;
	g_state.store(kStateFlushing, std::memory_order_seq_cst);
	for (int spin = 0; spin < 50000 && g_inFlight.load(std::memory_order_seq_cst) > 0; ++spin) {
		YieldProcessor();
		if ((spin & 1023) == 1023) Sleep(1);
	}

	RndDbgBuffers *buf = g_buf;
	const uint32_t capN   = (std::min)(g_capCnt.load(std::memory_order_acquire),   kMaxCaptured);
	const uint32_t rejN   = (std::min)(g_rejCnt.load(std::memory_order_acquire),   kMaxRejected);
	const uint32_t execN  = (std::min)(g_execCnt.load(std::memory_order_acquire),  kMaxBatchExec);
	const uint32_t evN    = (std::min)(g_evCnt.load(std::memory_order_acquire),    kMaxPoolEvents);
	const uint32_t camN   = (std::min)(g_camCnt.load(std::memory_order_acquire),   kMaxSimCams);
	const uint32_t flushN = (std::min)(g_flushCnt.load(std::memory_order_acquire), kMaxSimFlushes);

	char outPath[MAX_PATH]{};
	_snprintf_s(outPath, sizeof(outPath), _TRUNCATE, "%s\\ModernCore_renderdebug.log", PluginDir());

	if (buf) {
		FILE *f = nullptr;
		fopen_s(&f, outPath, "wb");
		if (f) {
			fprintf(f, "========================================================================\n");
			fprintf(f, "ModernCore Detailed Render & Flicker Diagnostic (/mc debug)\n");
			fprintf(f, "========================================================================\n");
			fprintf(f, "Config: L=L%u SimHz=%u PedTick=%u Cap=%u HiZ=%d Ret=%d/%d/%d CamInterp=%d Tear=%d\n",
			        static_cast<unsigned>(SentinelLevel()), g_cfg.simHz, g_cfg.pedTickHz, GetMaxFps(),
			        g_cfg.hiZCulling ? 1 : 0, g_cfg.retainedStatic ? 1 : 0,
			        g_cfg.retainedDynamic ? 1 : 0, g_cfg.retainedIm3D ? 1 : 0,
			        g_cfg.cameraInterp ? 1 : 0, g_cfg.allowTearing ? 1 : 0);
			fprintf(f, "Captured=%u/%u Rejected=%u/%u BatchExecs=%u/%u PoolEvents=%u/%u SimCams=%u Flushes=%u\n",
			        capN, kMaxCaptured, rejN, kMaxRejected, execN, kMaxBatchExec, evN, kMaxPoolEvents, camN, flushN);

			// Collect unique Sim frame IDs seen in captured items.
			std::vector<uint64_t> simFrames;
			for (uint32_t i = 0; i < capN; ++i) {
				const uint64_t fid = buf->captured[i].simFrameId;
				if (simFrames.empty() || simFrames.back() != fid) {
					if (std::find(simFrames.begin(), simFrames.end(), fid) == simFrames.end())
						simFrames.push_back(fid);
				}
			}
			std::sort(simFrames.begin(), simFrames.end());

			// 1. RenderThread execution summary & anomaly scan
			uint32_t pathCounts[6] = {};
			uint32_t replayCnt = 0, simExecCnt = 0, sameViewCnt = 0;
			uint32_t epochChanges = 0, projChanges = 0;
			uint32_t lastEpoch = execN ? buf->execs[0].texPoolEpoch : 0u;
			float    lastProj33 = execN ? buf->execs[0].proj33 : 0.0f;
			float    lastProj43 = execN ? buf->execs[0].proj43 : 0.0f;
			for (uint32_t i = 0; i < execN; ++i) {
				const auto &e = buf->execs[i];
				if (e.hiZPath < 6u) ++pathCounts[e.hiZPath];
				if (e.isReplay) ++replayCnt; else ++simExecCnt;
				if (e.sameView) ++sameViewCnt;
				if (e.texPoolEpoch != lastEpoch) { ++epochChanges; lastEpoch = e.texPoolEpoch; }
				if (fabsf(e.proj33 - lastProj33) > 1e-5f || fabsf(e.proj43 - lastProj43) > 1e-4f) {
					++projChanges;
					lastProj33 = e.proj33;
					lastProj43 = e.proj43;
				}
			}
			fprintf(f, "\n--- RENDER EXEC SUMMARY ---\n");
			fprintf(f, "SimExec=%u ReplayExec=%u SameView=%u | Paths: Direct=%u SameViewSB=%u ReuseHiZ=%u TwoPhase=%u SinglePhase=%u Fallback=%u\n",
			        simExecCnt, replayCnt, sameViewCnt,
			        pathCounts[0], pathCounts[1], pathCounts[2], pathCounts[3], pathCounts[4], pathCounts[5]);
			fprintf(f, "TexPoolEpochChanges=%u Proj33/43Changes=%u SimFramesCaptured=%zu\n",
			        epochChanges, projChanges, simFrames.size());

			// 2. Pool / Hi-Z / Eviction events
			if (evN > 0) {
				fprintf(f, "\n--- POOL / HIZ / EVICTION EVENTS (%u) ---\n", evN);
				for (uint32_t i = 0; i < evN && i < 128u; ++i) {
					const auto &e = buf->events[i];
					fprintf(f, "  t=%.2fms %-13s key=0x%llX a=%u b=%u c=%u\n",
					        QpcToMs(e.qpc - g_startQpc), PoolEvName(e.kind),
					        static_cast<unsigned long long>(e.key), e.a, e.b, e.c);
				}
			}

			// 3. Sim batch flush sequence (first 6 Sim frames)
			if (flushN > 0) {
				fprintf(f, "\n--- SIM BATCH FLUSHES (first 48) ---\n");
				for (uint32_t i = 0; i < flushN && i < 48u; ++i) {
					const auto &fl = buf->flushes[i];
					fprintf(f, "  f=%llu batch=%u items=%u dn=%.4f fog=%.1f..%.1f\n",
					        static_cast<unsigned long long>(fl.simFrameId), fl.batchIdx, fl.itemCount,
					        fl.dnBalance, fl.fogStart, fl.fogEnd);
				}
			}

			// 4. First Sim frame: ALL near-camera draws (<= 35m) + overlapping/coplanar pair detector!
			if (!simFrames.empty()) {
				const uint64_t f0 = simFrames[0];
				float camP[3] = {}, camF[3] = { 0, 1, 0 };
				FindSimCam(buf, camN, f0, camP, camF);

				struct NearRef { uint32_t idx; float dist; float fwdDot; };
				std::vector<NearRef> nearDraws;
				for (uint32_t i = 0; i < capN; ++i) {
					const auto &it = buf->captured[i];
					if (it.simFrameId != f0) continue;
					const float d = Dist3(it.sphere, camP);
					if (d - it.sphere[3] <= 35.0f) {
						const float dx = it.sphere[0] - camP[0];
						const float dy = it.sphere[1] - camP[1];
						const float dz = it.sphere[2] - camP[2];
						const float fd = dx * camF[0] + dy * camF[1] + dz * camF[2];
						if (fd + it.sphere[3] >= -2.0f)
							nearDraws.push_back({ i, d, fd });
					}
				}
				std::sort(nearDraws.begin(), nearDraws.end(), [](const NearRef &a, const NearRef &b) {
					return a.dist < b.dist;
				});

				fprintf(f, "\n--- NEAR-CAMERA RETAINED DRAWS (f=%llu cam=(%.2f,%.2f,%.2f) fwd=(%.2f,%.2f,%.2f) count=%zu) ---\n",
				        static_cast<unsigned long long>(f0), camP[0], camP[1], camP[2], camF[0], camF[1], camF[2], nearDraws.size());
				fprintf(f, "dist,pass,pipe,batch,sort,flags,aRef,cull,rsBits,matCol,texName,texMips,baseV,idxSt,idxCnt,motId,atm,sphX,sphY,sphZ,sphR\n");
				const size_t maxNearPrint = (std::min)(nearDraws.size(), static_cast<size_t>(220));
				for (size_t k = 0; k < maxNearPrint; ++k) {
					const auto &it = buf->captured[nearDraws[k].idx];
					fprintf(f, "%.2f,%s,%s,%u,%u,0x%02X,%.3f,%u,0x%02X,0x%08X,%s,%u,%u,%u,%u,%u,0x%08X,%.2f,%.2f,%.2f,%.2f\n",
					        nearDraws[k].dist, PassName(it.pass), PipeName(it.pipe),
					        it.batchIdx, it.sortOrder, it.flags, it.alphaRef,
					        static_cast<unsigned>(it.cullMode), static_cast<unsigned>(it.rsBits),
					        it.matColor, it.texName[0] ? it.texName : "(none)",
					        static_cast<unsigned>(it.texMips), it.baseVertex, it.indexStart, it.indexCount,
					        it.motionId, it.atomicLow, it.sphere[0], it.sphere[1], it.sphere[2], it.sphere[3]);
				}

				// Overlapping / coplanar draw pair scan among closest 120 draws
				fprintf(f, "\n--- OVERLAPPING NEAR-CAMERA DRAW PAIRS (closest 100 draws, same-side / potential Z-fight) ---\n");
				const size_t scanN = (std::min)(nearDraws.size(), static_cast<size_t>(100));
				uint32_t pairPrinted = 0u;
				for (size_t a = 0; a < scanN && pairPrinted < 160u; ++a) {
					const auto &ia = buf->captured[nearDraws[a].idx];
					for (size_t b = a + 1; b < scanN && pairPrinted < 160u; ++b) {
						const auto &ib = buf->captured[nearDraws[b].idx];
						if (ia.atomicLow == ib.atomicLow && ia.indexStart == ib.indexStart) continue;
						const float cd = Dist3(ia.sphere, ib.sphere);
						const float rSum = ia.sphere[3] + ib.sphere[3];
						if (cd <= rSum + 0.10f) {
							// Focus on cross-pass overlaps, same-model overlaps, or very close centers (<= 3m)
							const bool interesting = (ia.pass != ib.pass) || (cd <= 3.0f) ||
							                         (ia.baseVertex == ib.baseVertex && ia.indexStart == ib.indexStart) ||
							                         (ia.atomicLow == ib.atomicLow && (ia.pass != 0 || ib.pass != 0));
							if (!interesting) continue;
							fprintf(f, "  PAIR cDist=%.2fm (rA=%.1f rB=%.1f) | A:[%s %s b=%u s=%u fl=0x%02X aRef=%.2f tex=%s atm=0x%08X] vs B:[%s %s b=%u s=%u fl=0x%02X aRef=%.2f tex=%s atm=0x%08X]\n",
							        cd, ia.sphere[3], ib.sphere[3],
							        PassName(ia.pass), PipeName(ia.pipe), ia.batchIdx, ia.sortOrder, ia.flags, ia.alphaRef,
							        ia.texName[0] ? ia.texName : "(none)", ia.atomicLow,
							        PassName(ib.pass), PipeName(ib.pipe), ib.batchIdx, ib.sortOrder, ib.flags, ib.alphaRef,
							        ib.texName[0] ? ib.texName : "(none)", ib.atomicLow);
							++pairPrinted;
						}
					}
				}
			}

			// 5. Multi-frame instability / A-B-A flicker detector across captured Sim frames!
			if (simFrames.size() >= 3) {
				struct TrackState {
					uint32_t seenMask     = 0;
					uint32_t firstIdx     = 0;
					uint32_t stateFlips   = 0;
					uint32_t batchFlips   = 0;
					uint8_t  lastPass     = 0;
					uint32_t lastFlags    = 0;
					uint32_t lastBatch    = 0;
					uint8_t  lastCull     = 0;
					uint8_t  lastMips     = 0;
					float    lastAlphaRef = 0.0f;
					bool     init         = false;
				};
				std::unordered_map<uint64_t, TrackState> trk;
				const size_t nFrames = (std::min)(simFrames.size(), static_cast<size_t>(32));
				for (uint32_t i = 0; i < capN; ++i) {
					const auto &it = buf->captured[i];
					auto fit = std::lower_bound(simFrames.begin(), simFrames.begin() + static_cast<ptrdiff_t>(nFrames), it.simFrameId);
					if (fit == simFrames.begin() + static_cast<ptrdiff_t>(nFrames) || *fit != it.simFrameId) continue;
					const uint32_t fi = static_cast<uint32_t>(fit - simFrames.begin());
					const uint64_t id = MakeDrawIdent(it);
					auto &st = trk[id];
					if (!st.init) {
						st.firstIdx     = i;
						st.lastPass     = it.pass;
						st.lastFlags    = it.flags;
						st.lastBatch    = it.batchIdx;
						st.lastCull     = it.cullMode;
						st.lastMips     = it.texMips;
						st.lastAlphaRef = it.alphaRef;
						st.init         = true;
					} else {
						if (st.lastPass != it.pass || st.lastFlags != it.flags || st.lastCull != it.cullMode ||
						    st.lastMips != it.texMips || fabsf(st.lastAlphaRef - it.alphaRef) > 1e-4f) {
							++st.stateFlips;
							st.lastPass = it.pass; st.lastFlags = it.flags; st.lastCull = it.cullMode;
							st.lastMips = it.texMips; st.lastAlphaRef = it.alphaRef;
						}
						if (st.lastBatch != it.batchIdx) {
							++st.batchFlips;
							st.lastBatch = it.batchIdx;
						}
					}
					st.seenMask |= (1u << fi);
				}

				fprintf(f, "\n--- MULTI-FRAME INSTABILITY / FLICKER SCAN (%zu Sim frames) ---\n", nFrames);
				float cam0[3] = {}, fwd0[3] = { 0, 1, 0 };
				FindSimCam(buf, camN, simFrames[0], cam0, fwd0);
				uint32_t instPrinted = 0u;
				for (const auto &kv : trk) {
					const auto &st = kv.second;
					// Detect A-B-A presence gap (1 -> 0 -> 1 transitions in seenMask) or state/batch flips!
					uint32_t gaps = 0;
					bool seenOne = false, seenZeroAfterOne = false;
					for (uint32_t bit = 0; bit < nFrames; ++bit) {
						const bool on = (st.seenMask & (1u << bit)) != 0u;
						if (on) {
							if (seenZeroAfterOne) { ++gaps; seenZeroAfterOne = false; }
							seenOne = true;
						} else if (seenOne) {
							seenZeroAfterOne = true;
						}
					}
					if (gaps > 0 || st.stateFlips > 0 || st.batchFlips > 0) {
						const auto &it = buf->captured[st.firstIdx];
						const float d = Dist3(it.sphere, cam0);
						if (d <= 80.0f && instPrinted < 120u) {
							fprintf(f, "  INSTAB d=%.1fm gaps=%u stateFlips=%u batchFlips=%u mask=0x%08X [%s %s b=%u fl=0x%02X aRef=%.2f tex=%s atm=0x%08X]\n",
							        d, gaps, st.stateFlips, st.batchFlips, st.seenMask,
							        PassName(it.pass), PipeName(it.pipe), it.batchIdx, it.flags, it.alphaRef,
							        it.texName[0] ? it.texName : "(none)", it.atomicLow);
							++instPrinted;
						}
					}
				}
				if (instPrinted == 0u)
					fprintf(f, "  (0 intermittent gaps or state/batch flips detected within 80m)\n");
			}

			// 6. Rejected / Passthrough atomics (first 80 unique on first 3 Sim frames)
			if (rejN > 0) {
				fprintf(f, "\n--- REJECTED / PASSTHROUGH ATOMICS (total=%u, first 80) ---\n", rejN);
				fprintf(f, "fId,reason,pipe,meshes,extra,zW,AB,cull,aRef,texName,atm,posX,posY,posZ\n");
				const uint32_t maxRej = (std::min)(rejN, 80u);
				for (uint32_t i = 0; i < maxRej; ++i) {
					const auto &r = buf->rejected[i];
					fprintf(f, "%llu,%s,%s,%u,0x%X,%u,%u,%u,%u,%s,0x%08X,%.2f,%.2f,%.2f\n",
					        static_cast<unsigned long long>(r.simFrameId), RejName(r.reason), PipeName(r.pipe),
					        r.numMeshes, r.extraCode,
					        static_cast<unsigned>(r.zWrite), static_cast<unsigned>(r.alphaBlend),
					        static_cast<unsigned>(r.cullMode), static_cast<unsigned>(r.alphaRef),
					        r.texName[0] ? r.texName : "(none)", r.atomicLow,
					        r.worldPos[0], r.worldPos[1], r.worldPos[2]);
				}
			}

			// 7. RenderThread per-batch execution log (first 240 entries)
			fprintf(f, "\n--- RENDER THREAD BATCH EXECUTIONS (total=%u, first 240) ---\n", execN);
			fprintf(f, "tMs,fSeq,cmdOff,rep,path,sameV,hiZV,hiZB,ring,ep,dP0,dP1,c0,c1,c2,sb0,sb1,dc,dn,backA,p11,p33,p43,camX,camY,camZ\n");
			const uint32_t maxEx = (std::min)(execN, 240u);
			for (uint32_t i = 0; i < maxEx; ++i) {
				const auto &e = buf->execs[i];
				fprintf(f, "%.2f,%u,%u,%u,%s,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%.4f,%.3f,%.4f,%.6f,%.4f,%.2f,%.2f,%.2f\n",
				        QpcToMs(e.qpc - g_startQpc), e.frameSeq, e.cmdOff,
				        static_cast<unsigned>(e.isReplay), HiZPathName(e.hiZPath),
				        static_cast<unsigned>(e.sameView), static_cast<unsigned>(e.hiZValid),
				        static_cast<unsigned>(e.hiZBuiltBefore), static_cast<unsigned>(e.ringIdx),
				        e.texPoolEpoch, static_cast<unsigned>(e.directP0), static_cast<unsigned>(e.directP1),
				        e.drawCount[0], e.drawCount[1], e.drawCount[2],
				        e.sbCount[0], e.sbCount[1], e.lastDrawCalls,
				        e.dnBalance, e.subTickBack, e.proj11, e.proj33, e.proj43,
				        e.camPos[0], e.camPos[1], e.camPos[2]);
			}

			fclose(f);
			LogInfo("RenderDebug: saved %s (cap=%u rej=%u exec=%u ev=%u)", outPath, capN, rejN, execN, evN);
		}
	}

	g_buf = nullptr;
	delete buf;
	g_capCnt.store(0u, std::memory_order_relaxed);
	g_rejCnt.store(0u, std::memory_order_relaxed);
	g_execCnt.store(0u, std::memory_order_relaxed);
	g_evCnt.store(0u, std::memory_order_relaxed);
	g_camCnt.store(0u, std::memory_order_relaxed);
	g_flushCnt.store(0u, std::memory_order_relaxed);
	g_state.store(kStateIdle, std::memory_order_release);
}

} // namespace mc
