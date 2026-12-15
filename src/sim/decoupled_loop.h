// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <stdint.h>

namespace mc::sim {

// QPC fixed-timestep Sim pacer (60 / 90 / 100 Hz presets, Bresenham integer-ms dithering,
// CREATE_WAITABLE_TIMER_HIGH_RESOLUTION + <0.5ms spin-wait, MAX_CATCHUP_TICKS=2 anti-spiral).
class DecoupledLoop {
public:
	static DecoupledLoop &Instance();

	bool Install();
	void Shutdown();
	bool InstallSampFpsLimitHook();

	int64_t  QpcNow() const;
	int64_t  SimPeriodQpc() const { return m_targetPeriodQpc; }
	int64_t  LastSimTickQpc() const { return m_lastTickQpc; }
	float    MeasuredSimHz() const { return m_measuredSimHz; }
	float    LastPaceMs() const { return m_lastPaceMs; }
	bool     IsActive() const { return m_installed; }
	void     PaceBeforeTimerUpdate();

private:
	DecoupledLoop() = default;
	~DecoupledLoop() { Shutdown(); }

	bool     m_installed       = false;
	void    *m_waitTimer       = nullptr;
	int64_t  m_qpcFreq         = 1;
	int64_t  m_targetPeriodQpc = 1;
	int64_t  m_nextTickQpc     = 0;
	int64_t  m_lastTickQpc     = 0;

	// Bresenham integer-ms accumulator for exact 60/90 Hz wall-clock lock (zero CTimer drift).
	uint32_t m_bresAccum       = 0;

	// Rolling Sim Hz & Sim CPU work ms telemetry
	int64_t  m_fpsWindowQpc    = 0;
	uint32_t m_fpsTicks        = 0;
	float    m_measuredSimHz   = 0.0f;
	float    m_simWorkMsAccum  = 0.0f;
	uint32_t m_simWorkSamples  = 0;
	float    m_measuredSimMs   = 0.0f;
	float    m_lastPaceMs      = 0.0f;
};

} // namespace mc::sim
