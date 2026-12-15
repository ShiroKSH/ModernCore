// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <stdint.h>

namespace mc::retained {

// [SimThread] Tracks world-space Im3D FX particle quads (tire/exhaust smoke, sparks, fire, blood, splash)
// across consecutive Sim ticks via spatial-hashed prev -> curr matching so particles interpolate smoothly
// at 1000+ FPS on GPU even at SimHz=20..60 without detaching from moving vehicles.
class ParticleMotionTracker {
public:
	static ParticleMotionTracker &Instance();

	// Matches a particle quad center (cx, cy, cz) and squared diagonal size against the previous Sim tick
	// and returns a GpuMotionDelta motionId (0 if static/unmatched and not near a moving emitter).
	uint32_t TrackQuad(uint64_t frameId, float cx, float cy, float cz, float sizeSq);

	void ResetAll();

private:
	struct ParticleRec {
		float    pos[3]     = {};
		float    predPos[3] = {};
		float    vel[3]     = {};
		float    sizeSq     = 0.0f;
		int32_t  nextInCell = -1;
		bool     used       = false;
	};

	static constexpr uint32_t kMaxParticles = 512u;
	static constexpr uint32_t kGridBuckets  = 256u;
	static constexpr uint32_t kGridMask     = kGridBuckets - 1u;

	void BeginFrameIfNeeded(uint64_t frameId);
	static uint32_t HashCell(int32_t gx, int32_t gy, int32_t gz);

	ParticleRec m_buf[2][kMaxParticles]{};
	uint32_t    m_cnt[2] = { 0u, 0u };
	uint32_t    m_curIdx = 0u;
	int32_t     m_gridHead[kGridBuckets]{};
	uint64_t    m_curFrameId = UINT64_MAX;
};

} // namespace mc::retained
