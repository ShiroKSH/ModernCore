// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "particle_motion.h"
#include "motion_tracker.h"

#include <math.h>
#include <string.h>

namespace mc::retained {

ParticleMotionTracker &ParticleMotionTracker::Instance()
{
	static ParticleMotionTracker s_inst;
	return s_inst;
}

uint32_t ParticleMotionTracker::HashCell(int32_t gx, int32_t gy, int32_t gz)
{
	const uint32_t h = static_cast<uint32_t>(gx) * 73856093u ^
	                   static_cast<uint32_t>(gy) * 19349663u ^
	                   static_cast<uint32_t>(gz) * 83492791u;
	return h & kGridMask;
}

void ParticleMotionTracker::ResetAll()
{
	m_cnt[0]     = 0u;
	m_cnt[1]     = 0u;
	m_curIdx     = 0u;
	m_curFrameId = UINT64_MAX;
}

void ParticleMotionTracker::BeginFrameIfNeeded(uint64_t frameId)
{
	if (m_curFrameId == frameId)
		return;

	const bool consecutive = (m_curFrameId != UINT64_MAX) && (frameId == m_curFrameId + 1u);
	m_curFrameId = frameId;

	if (!consecutive) {
		m_cnt[0] = 0u;
		m_cnt[1] = 0u;
		m_curIdx = 0u;
		memset(m_gridHead, 0xFF, sizeof(m_gridHead));
		return;
	}

	const uint32_t prevIdx = m_curIdx;
	m_curIdx               = m_curIdx ^ 1u;
	m_cnt[m_curIdx]        = 0u;
	memset(m_gridHead, 0xFF, sizeof(m_gridHead));

	const uint32_t prevCnt = m_cnt[prevIdx];
	auto *prevArr          = m_buf[prevIdx];
	for (uint32_t i = 0u; i < prevCnt; ++i) {
		ParticleRec &p = prevArr[i];
		p.used       = false;
		p.predPos[0] = p.pos[0] + p.vel[0];
		p.predPos[1] = p.pos[1] + p.vel[1];
		p.predPos[2] = p.pos[2] + p.vel[2];
		const int32_t gx = static_cast<int32_t>(floorf(p.predPos[0] * 0.5f));
		const int32_t gy = static_cast<int32_t>(floorf(p.predPos[1] * 0.5f));
		const int32_t gz = static_cast<int32_t>(floorf(p.predPos[2] * 0.5f));
		const uint32_t b = HashCell(gx, gy, gz);
		p.nextInCell     = m_gridHead[b];
		m_gridHead[b]    = static_cast<int32_t>(i);
	}
}

uint32_t ParticleMotionTracker::TrackQuad(uint64_t frameId, float cx, float cy, float cz, float sizeSq)
{
	if (!isfinite(cx) || !isfinite(cy) || !isfinite(cz) || !(sizeSq > 1e-6f))
		return 0u;

	BeginFrameIfNeeded(frameId);

	const uint32_t prevIdx = m_curIdx ^ 1u;
	const uint32_t prevCnt = m_cnt[prevIdx];
	auto *prevArr          = m_buf[prevIdx];

	int32_t bestIdx = -1;
	float   bestD2  = 2.56f; // 1.6 m max prediction error per tick (covers fast sparks/exhaust even at 30 Hz)

	if (prevCnt > 0u) {
		const int32_t gx0 = static_cast<int32_t>(floorf(cx * 0.5f));
		const int32_t gy0 = static_cast<int32_t>(floorf(cy * 0.5f));
		const int32_t gz0 = static_cast<int32_t>(floorf(cz * 0.5f));
		for (int32_t dz = -1; dz <= 1; ++dz) {
			for (int32_t dy = -1; dy <= 1; ++dy) {
				for (int32_t dx = -1; dx <= 1; ++dx) {
					int32_t idx = m_gridHead[HashCell(gx0 + dx, gy0 + dy, gz0 + dz)];
					while (idx >= 0) {
						const ParticleRec &p = prevArr[idx];
						if (!p.used && sizeSq >= p.sizeSq * 0.25f && sizeSq <= p.sizeSq * 4.0f) {
							const float px = cx - p.predPos[0];
							const float py = cy - p.predPos[1];
							const float pz = cz - p.predPos[2];
							const float d2 = px * px + py * py + pz * pz;
							if (d2 < bestD2) {
								bestD2  = d2;
								bestIdx = idx;
							}
						}
						idx = p.nextInCell;
					}
				}
			}
		}
	}

	uint32_t mid = 0u;
	float vx = 0.0f, vy = 0.0f, vz = 0.0f;
	if (bestIdx >= 0) {
		ParticleRec &p = prevArr[bestIdx];
		p.used         = true;
		const float dx = cx - p.pos[0];
		const float dy = cy - p.pos[1];
		const float dz = cz - p.pos[2];
		const float d2 = dx * dx + dy * dy + dz * dz;
		if (d2 > 1e-5f && d2 <= 9.0f) {
			vx = dx;
			vy = dy;
			vz = dz;
			const float currPos[3]  = { cx, cy, cz };
			const float negDelta[3] = { -dx, -dy, -dz };
			mid = MotionTracker::Instance().AddTranslationMotion(frameId, currPos, negDelta);
		}
	} else if (MotionTracker::Instance().HasMovingEntities()) {
		// Newly spawned particle (age 0): inherit nearby moving vehicle/ped motion for its first tick so fresh
		// tire/exhaust smoke spawns locked to the wheel/tailpipe instead of popping ahead on alpha=0!
		mid = MotionTracker::Instance().FindNearestMovingMotionId(cx, cy, cz, 6.25f);
	}

	if (m_cnt[m_curIdx] < kMaxParticles) {
		ParticleRec &dst = m_buf[m_curIdx][m_cnt[m_curIdx]++];
		dst.pos[0]       = cx;
		dst.pos[1]       = cy;
		dst.pos[2]       = cz;
		dst.vel[0]       = vx;
		dst.vel[1]       = vy;
		dst.vel[2]       = vz;
		dst.sizeSq       = sizeSq;
		dst.nextInCell   = -1;
		dst.used         = false;
	}
	return mid;
}

} // namespace mc::retained
