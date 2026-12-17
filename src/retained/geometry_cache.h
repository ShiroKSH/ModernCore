// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include "../core/rw_types.h"
#include "../gfx/retained_gpu.h"

#include <stdint.h>
#include <vector>

namespace mc::gfx { class ProxyD3D11Device9; }

namespace mc::retained {

struct CachedSubmesh {
	uint32_t indexStart     = 0;
	uint32_t indexCount     = 0;
	float    localSphere[4] = {}; // cx, cy, cz, r
	bool     hasVertexAlpha = false;
};

enum class PrelightMode : uint8_t { Standard, DayNight, Live };

struct CachedGeometry {
	const rw::RpGeometry      *geomKey          = nullptr;
	uint32_t                   baseVertex       = 0;
	uint32_t                   vertCount        = 0;
	uint32_t                   firstIndex       = 0;
	uint32_t                   totalIndices     = 0;
	uint32_t                   totalRawIdx      = 0;
	uint64_t                   dataHash         = 0;
	uint64_t                   lastRelockFid    = 0;
	uint64_t                   lastUsedFid      = 0;
	uint64_t                   lastPrelitCheckFid = 0;
	uint16_t                   meshSerial       = 0;
	uint16_t                   numMeshes        = 0;
	uint8_t                    relockStreak     = 0;
	bool                       isDynamicBypass  = false;
	bool                       hasDayNight      = false;
	PrelightMode               prelightMode     = PrelightMode::Standard;
	bool                       hasNormals       = false;
	std::vector<CachedSubmesh> submeshes;
};

// [SimThread] Direct RpGeometry -> 32B CanonicalRigidVertex + 32-bit Mega-IB extractor & flat open-addressed cache.
class GeometryCache {
public:
	GeometryCache();

	const CachedGeometry *PeekCached(const rw::RpGeometry *geom, uint64_t curFid, bool allowDayNight);
	const CachedGeometry *GetOrExtract(mc::gfx::ProxyD3D11Device9 *dev, const rw::RpGeometry *geom, bool allowDayNight = true);
	void                  Evict(const rw::RpGeometry *geom);
	void                  Clear();

	uint32_t CachedCount() const { return m_count; }

private:
	struct Span {
		uint32_t offset;
		uint32_t count;
	};
	struct DeferredSpan {
		uint32_t offset;
		uint32_t count;
		uint64_t readyFid;
	};
	static constexpr uint64_t kRetireDelayFrames = 16u;
	struct Slot {
		const rw::RpGeometry *key      = nullptr;
		uint32_t              entryIdx = 0;
	};

	static size_t HashGeom(const rw::RpGeometry *geom)
	{
		uint32_t h = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(geom) >> 4u);
		h ^= h >> 16u;
		h *= 0x85EBCA6Bu;
		h ^= h >> 13u;
		return static_cast<size_t>(h);
	}
	Slot           *FindSlot(const rw::RpGeometry *geom);
	void            Rehash(size_t newCap);
	CachedGeometry *InsertEntry(const rw::RpGeometry *geom, CachedGeometry &&entry);

	bool AllocSpan(std::vector<Span> &freeList, uint32_t count, uint32_t &outOffset);
	void FreeSpan(std::vector<Span> &freeList, uint32_t offset, uint32_t count);
	void RetireSpan(std::vector<Span> &freeList, std::vector<DeferredSpan> &deferred,
	                uint32_t offset, uint32_t count, uint64_t lastUsedFid, uint64_t curFid);
	void DrainDeferred(uint64_t curFid);
	bool EvictLruForSpace(uint64_t curFid, uint32_t needVerts, uint32_t needIndices);

	std::vector<Span>                          m_vbFree;
	std::vector<Span>                          m_ibFree;
	std::vector<DeferredSpan>                  m_vbDeferred;
	std::vector<DeferredSpan>                  m_ibDeferred;
	std::vector<Slot>                          m_slots;
	std::vector<CachedGeometry>                m_entries;
	std::vector<uint32_t>                      m_freeEntries;
	uint32_t                                   m_count           = 0;
	uint32_t                                   m_used            = 0;
	uint64_t                                   m_lastCurFid      = 0;
	uint64_t                                   m_lastEvictFailFid = 0;
	uint64_t                                   m_budgetFrameId   = 0;
	uint32_t                                   m_frameNewGeoms   = 0;
	uint32_t                                   m_frameNewVerts   = 0;
	uint32_t                                   m_totalExtracted  = 0;
	std::vector<mc::gfx::CanonicalRigidVertex> m_scratchVerts;
	std::vector<uint32_t>                      m_scratchIndices;
};

} // namespace mc::retained
