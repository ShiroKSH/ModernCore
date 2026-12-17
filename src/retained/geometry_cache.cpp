// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "geometry_cache.h"
#include "leaf_capture.h"
#include "../core/gta_addrs.h"
#include "../core/job_system.h"
#include "../core/patch.h"
#include "../sim/cpu_opt_gta.h"
#include "../gfx/d3d11_device9.h"

#include <algorithm>
#include <math.h>
#include <string.h>
#include <xmmintrin.h>

namespace mc::retained {

namespace {

PrelightMode GetPrelightMode(const rw::RpGeometry *geom, bool allowDayNight)
{
	if (!allowDayNight) return PrelightMode::Standard;
	if (!mc::sim::IsBuildingDnExternalMod()) return PrelightMode::DayNight;
	return geom->preLitLum ? PrelightMode::Live : PrelightMode::Standard;
}

bool CanReuse(const CachedGeometry &cg, const rw::RpGeometry *geom, uint64_t curFid, PrelightMode mode)
{
	return !cg.isDynamicBypass && cg.meshSerial == geom->mesh->serialNum &&
	       cg.prelightMode == mode && (mode != PrelightMode::Live || curFid < cg.lastPrelitCheckFid + 4u);
}

uint32_t PackSnorm10(float x, float y, float z)
{
	auto enc = [](float v) -> uint32_t {
		if (v < -1.0f) v = -1.0f;
		if (v >  1.0f) v =  1.0f;
		const int32_t q = static_cast<int32_t>(v * 511.0f + (v >= 0.0f ? 0.5f : -0.5f));
		return static_cast<uint32_t>(q) & 0x3FFu;
	};
	return enc(x) | (enc(y) << 10u) | (enc(z) << 20u);
}

uint32_t PackRgba(const rw::RwRGBA &c)
{
	return static_cast<uint32_t>(c.r) |
	       (static_cast<uint32_t>(c.g) << 8u) |
	       (static_cast<uint32_t>(c.b) << 16u) |
	       (static_cast<uint32_t>(c.a) << 24u);
}

uint16_t FloatToHalfGc(float f)
{
	uint32_t x = 0;
	memcpy(&x, &f, 4);
	const uint32_t sign = (x >> 16u) & 0x8000u;
	int32_t  exp  = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127;
	uint32_t mant = x & 0x007FFFFFu;
	if (exp == 128 && mant != 0u) return 0u;
	if (exp < -14) return static_cast<uint16_t>(sign);
	mant += 0x00001000u;
	if (mant & 0x00800000u) { mant = 0u; ++exp; }
	if (exp > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
	return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 15) << 10u) | (mant >> 13u));
}

struct VertexPackCtx {
	const rw::RwV3d  *verts;
	const rw::RwV3d  *normals;
	const rw::RwRGBA *dayCols;
	const rw::RwRGBA *nightCols;
	const rw::RwV2d  *uv0;
	const rw::RwV2d  *uv1;
	mc::gfx::CanonicalRigidVertex *out;
};

void PackVertRange(uint32_t begin, uint32_t end, void *rawCtx)
{
	const auto *c = static_cast<const VertexPackCtx *>(rawCtx);
	for (uint32_t i = begin; i < end; ++i) {
		auto &v = c->out[i];
		v.pos[0] = c->verts[i].x;
		v.pos[1] = c->verts[i].y;
		v.pos[2] = c->verts[i].z;
		v.packedNormal = c->normals
			? PackSnorm10(c->normals[i].x, c->normals[i].y, c->normals[i].z)
			: 0u;
		v.dayCol   = c->dayCols   ? PackRgba(c->dayCols[i])   : 0xFFFFFFFFu;
		v.nightCol = c->nightCols
			? PackRgba(c->nightCols[i])
			: (c->uv1 ? (static_cast<uint32_t>(FloatToHalfGc(c->uv1[i].u)) | (static_cast<uint32_t>(FloatToHalfGc(c->uv1[i].v)) << 16u)) : v.dayCol);
		v.uv0[0]   = c->uv0 ? c->uv0[i].u : 0.0f;
		v.uv0[1]   = c->uv0 ? c->uv0[i].v : 0.0f;
	}
}

void ComputeSubmeshBounds(const rw::RwV3d *verts, uint32_t numVerts,
                          const uint32_t *idx, uint32_t idxCount,
                          const rw::RwRGBA *dayCols, const rw::RwRGBA *nightCols,
                          float outSphere[4], bool &outVertexAlpha)
{
	outVertexAlpha = false;
	if (!verts || !idx || idxCount == 0) {
		outSphere[0] = outSphere[1] = outSphere[2] = 0.0f;
		outSphere[3] = 1.0f;
		return;
	}
	__m128 vMin = _mm_set1_ps(1e30f), vMax = _mm_set1_ps(-1e30f);
	uint8_t minA = 255u;
	for (uint32_t i = 0; i < idxCount; ++i) {
		const uint32_t vi = idx[i];
		if (vi >= numVerts) continue;
		const auto &p = verts[vi];
		const __m128 vp = _mm_set_ps(0.0f, p.z, p.y, p.x);
		vMin = _mm_min_ps(vMin, vp);
		vMax = _mm_max_ps(vMax, vp);
		if (dayCols) minA = (dayCols[vi].a < minA) ? dayCols[vi].a : minA;
	}
	(void)nightCols;
	outVertexAlpha = (minA < 255u);
	alignas(16) float c4[4], e4[4];
	const __m128 vC = _mm_mul_ps(_mm_add_ps(vMin, vMax), _mm_set1_ps(0.5f));
	const __m128 vE = _mm_mul_ps(_mm_sub_ps(vMax, vMin), _mm_set1_ps(0.5f));
	_mm_store_ps(c4, vC); _mm_store_ps(e4, vE);
	float maxR2 = 0.0f;
	if (idxCount <= 256u) {
		for (uint32_t i = 0; i < idxCount; ++i) {
			const uint32_t vi = idx[i];
			if (vi >= numVerts) continue;
			const float dx = verts[vi].x - c4[0], dy = verts[vi].y - c4[1], dz = verts[vi].z - c4[2];
			const float d2 = dx * dx + dy * dy + dz * dz;
			if (d2 > maxR2) maxR2 = d2;
		}
	} else {
		// Exact AABB circumsphere (conservative bound, 0 second-pass vertex scan on high-poly 10K-30K meshes!).
		maxR2 = e4[0] * e4[0] + e4[1] * e4[1] + e4[2] * e4[2];
	}
	outSphere[0] = c4[0]; outSphere[1] = c4[1]; outSphere[2] = c4[2];
	outSphere[3] = sqrtf(maxR2) + 0.05f;
}

const rw::RpGeometry *TombstoneKey()
{
	return reinterpret_cast<const rw::RpGeometry *>(static_cast<uintptr_t>(1u));
}

uint64_t ComputeFastGeomHash(const rw::RwV3d *verts, const rw::RwRGBA *dayCols,
                             const rw::RwRGBA *nightCols, const rw::RwV2d *uv0, uint32_t nVerts)
{
	uint64_t h = 14695981039346656037ull ^ nVerts;
	const uint32_t step = (nVerts > 32u) ? (nVerts >> 5u) : 1u;
	auto mix = [&](uint32_t v) { h ^= v; h *= 1099511628211ull; };
	auto fbits = [](float f) -> uint32_t { uint32_t u = 0; memcpy(&u, &f, 4); return u; };
	auto rgbaBits = [](const rw::RwRGBA &c) -> uint32_t {
		uint32_t u = 0; memcpy(&u, &c, 4); return u;
	};
	for (uint32_t i = 0; i < nVerts; i += step) {
		mix(fbits(verts[i].x)); mix(fbits(verts[i].y)); mix(fbits(verts[i].z));
		if (dayCols)   mix(rgbaBits(dayCols[i]));
		if (nightCols) mix(rgbaBits(nightCols[i]));
		if (uv0)       { mix(fbits(uv0[i].u)); mix(fbits(uv0[i].v)); }
	}
	const uint32_t last = nVerts - 1u;
	mix(fbits(verts[last].x)); mix(fbits(verts[last].y)); mix(fbits(verts[last].z));
	if (dayCols)   mix(rgbaBits(dayCols[last]));
	if (nightCols) mix(rgbaBits(nightCols[last]));
	if (uv0)       { mix(fbits(uv0[last].u)); mix(fbits(uv0[last].v)); }
	return h;
}

} // namespace

GeometryCache::GeometryCache()
{
	Clear();
}

void GeometryCache::Clear()
{
	m_slots.assign(2048u, Slot{});
	m_entries.clear();
	m_freeEntries.clear();
	m_count = 0;
	m_used  = 0;
	m_lastCurFid     = 0;
	m_budgetFrameId  = 0;
	m_frameNewGeoms  = 0;
	m_frameNewVerts  = 0;
	m_totalExtracted = 0;
	m_vbFree.clear();
	m_ibFree.clear();
	m_vbDeferred.clear();
	m_ibDeferred.clear();
	m_vbFree.push_back({ 0u, mc::gfx::RetainedGpuRenderer::kMegaVbMaxVerts });
	m_ibFree.push_back({ 0u, mc::gfx::RetainedGpuRenderer::kMegaIbMaxIndices });
}

GeometryCache::Slot *GeometryCache::FindSlot(const rw::RpGeometry *geom)
{
	const size_t mask = m_slots.size() - 1u;
	size_t idx = HashGeom(geom) & mask;
	for (;;) {
		Slot &s = m_slots[idx];
		if (s.key == geom) return &s;
		if (s.key == nullptr) return nullptr;
		idx = (idx + 1u) & mask;
	}
}

void GeometryCache::Rehash(size_t newCap)
{
	std::vector<Slot> next(newCap, Slot{});
	const size_t mask = newCap - 1u;
	const auto *tomb = TombstoneKey();
	for (const Slot &s : m_slots) {
		if (!s.key || s.key == tomb) continue;
		size_t idx = HashGeom(s.key) & mask;
		while (next[idx].key != nullptr)
			idx = (idx + 1u) & mask;
		next[idx] = s;
	}
	m_slots.swap(next);
	m_used = m_count;
}

CachedGeometry *GeometryCache::InsertEntry(const rw::RpGeometry *geom, CachedGeometry &&entry)
{
	if ((static_cast<size_t>(m_used) + 1u) * 10u >= m_slots.size() * 7u) {
		const size_t nextCap = (static_cast<size_t>(m_count) * 2u >= m_slots.size())
			? (m_slots.size() * 2u) : m_slots.size();
		Rehash(nextCap);
	}
	uint32_t eIdx = 0;
	if (!m_freeEntries.empty()) {
		eIdx = m_freeEntries.back();
		m_freeEntries.pop_back();
		m_entries[eIdx] = std::move(entry);
	} else {
		eIdx = static_cast<uint32_t>(m_entries.size());
		m_entries.push_back(std::move(entry));
	}
	const size_t mask = m_slots.size() - 1u;
	const auto *tomb = TombstoneKey();
	size_t idx = HashGeom(geom) & mask;
	size_t firstTomb = SIZE_MAX;
	for (;;) {
		Slot &s = m_slots[idx];
		if (s.key == nullptr) {
			if (firstTomb != SIZE_MAX) {
				m_slots[firstTomb] = { geom, eIdx };
			} else {
				s = { geom, eIdx };
				++m_used;
			}
			++m_count;
			return &m_entries[eIdx];
		}
		if (s.key == tomb && firstTomb == SIZE_MAX)
			firstTomb = idx;
		idx = (idx + 1u) & mask;
	}
}

bool GeometryCache::AllocSpan(std::vector<Span> &freeList, uint32_t count, uint32_t &outOffset)
{
	for (size_t i = 0; i < freeList.size(); ++i) {
		if (freeList[i].count >= count) {
			outOffset = freeList[i].offset;
			freeList[i].offset += count;
			freeList[i].count  -= count;
			if (freeList[i].count == 0)
				freeList.erase(freeList.begin() + static_cast<ptrdiff_t>(i));
			return true;
		}
	}
	return false;
}

void GeometryCache::FreeSpan(std::vector<Span> &freeList, uint32_t offset, uint32_t count)
{
	if (count == 0) return;
	auto it = std::lower_bound(freeList.begin(), freeList.end(), offset,
	                           [](const Span &s, uint32_t off) { return s.offset < off; });
	it = freeList.insert(it, { offset, count });
	// Coalesce with next span.
	if (it + 1 != freeList.end() && it->offset + it->count == (it + 1)->offset) {
		it->count += (it + 1)->count;
		freeList.erase(it + 1);
	}
	// Coalesce with previous span.
	if (it != freeList.begin() && (it - 1)->offset + (it - 1)->count == it->offset) {
		(it - 1)->count += it->count;
		freeList.erase(it);
	}
}

void GeometryCache::RetireSpan(std::vector<Span> &freeList, std::vector<DeferredSpan> &deferred,
                               uint32_t offset, uint32_t count, uint64_t lastUsedFid, uint64_t curFid)
{
	if (count == 0u) return;
	if (curFid >= lastUsedFid + kRetireDelayFrames) {
		FreeSpan(freeList, offset, count);
	} else {
		deferred.push_back({ offset, count, lastUsedFid + kRetireDelayFrames });
	}
}

void GeometryCache::DrainDeferred(uint64_t curFid)
{
	auto drain = [&](std::vector<Span> &fl, std::vector<DeferredSpan> &def) {
		size_t w = 0;
		for (size_t i = 0; i < def.size(); ++i) {
			if (curFid >= def[i].readyFid)
				FreeSpan(fl, def[i].offset, def[i].count);
			else
				def[w++] = def[i];
		}
		def.resize(w);
	};
	if (!m_vbDeferred.empty()) drain(m_vbFree, m_vbDeferred);
	if (!m_ibDeferred.empty()) drain(m_ibFree, m_ibDeferred);
}

bool GeometryCache::EvictLruForSpace(uint64_t curFid, uint32_t needVerts, uint32_t needIndices)
{
	DrainDeferred(curFid);
	auto hasSpace = [&]() -> bool {
		bool vbOk = (needVerts == 0u), ibOk = (needIndices == 0u);
		if (!vbOk) { for (const auto &s : m_vbFree) if (s.count >= needVerts) { vbOk = true; break; } }
		if (!ibOk) { for (const auto &s : m_ibFree) if (s.count >= needIndices) { ibOk = true; break; } }
		return vbOk && ibOk;
	};
	if (hasSpace()) return true;
	// Avoid re-scanning all m_entries 3x every SimFrame when Mega-VB/IB is saturated by active scene meshes.
	if (m_lastEvictFailFid != 0u && curFid < m_lastEvictFailFid + 16u)
		return false;

	// Evict cold entries strictly older than kRetireDelayFrames (16 Sim frames -> 0% chance of
	// being referenced by current FrameCmdBuffer, isReplay, ReplayCL, or any kRingCount=6 GPU frame).
	static constexpr uint64_t kAgePasses[3] = { 256u, 64u, kRetireDelayFrames };
	for (uint64_t minAge : kAgePasses) {
		if (curFid < minAge) continue;
		const uint64_t cutoff = curFid - minAge;
		for (size_t eIdx = 0; eIdx < m_entries.size(); ++eIdx) {
			CachedGeometry &cg = m_entries[eIdx];
			if (!cg.geomKey || cg.isDynamicBypass || cg.vertCount == 0u || cg.lastUsedFid > cutoff)
				continue;
			if (Slot *slot = FindSlot(cg.geomKey)) {
				slot->key = TombstoneKey();
				--m_count;
			}
			FreeSpan(m_vbFree, cg.baseVertex, cg.vertCount);
			FreeSpan(m_ibFree, cg.firstIndex, cg.totalIndices);
			cg.geomKey = nullptr; cg.baseVertex = 0u; cg.vertCount = 0u;
			cg.firstIndex = 0u; cg.totalIndices = 0u; cg.submeshes.clear();
			m_freeEntries.push_back(static_cast<uint32_t>(eIdx));
			if (hasSpace()) return true;
		}
	}
	const bool ok = hasSpace();
	if (!ok) m_lastEvictFailFid = curFid;
	return ok;
}

void GeometryCache::Evict(const rw::RpGeometry *geom)
{
	if (!geom || m_slots.empty()) return;
	Slot *slot = FindSlot(geom);
	if (!slot)
		return;
	CachedGeometry &cg = m_entries[slot->entryIdx];
	if (cg.vertCount > 0u) {
		const uint64_t usedFid = (cg.lastUsedFid > 0u) ? cg.lastUsedFid : m_lastCurFid;
		RetireSpan(m_vbFree, m_vbDeferred, cg.baseVertex, cg.vertCount, usedFid, m_lastCurFid);
		RetireSpan(m_ibFree, m_ibDeferred, cg.firstIndex, cg.totalIndices, usedFid, m_lastCurFid);
	}
	cg.geomKey = nullptr; cg.vertCount = 0u; cg.totalIndices = 0u;
	cg.submeshes.clear();
	m_freeEntries.push_back(slot->entryIdx);
	slot->key = TombstoneKey();
	--m_count;
}

const CachedGeometry *GeometryCache::PeekCached(const rw::RpGeometry *geom, uint64_t curFid, bool allowDayNight)
{
	if (!geom || !geom->mesh || geom->lockedSinceLastInst != 0) return nullptr;
	Slot *const s = FindSlot(geom);
	if (!s) return nullptr;
	CachedGeometry &cg = m_entries[s->entryIdx];
	if (!CanReuse(cg, geom, curFid, GetPrelightMode(geom, allowDayNight))) return nullptr;
	cg.lastUsedFid = curFid;
	m_lastCurFid   = curFid;
	return &cg;
}

const CachedGeometry *GeometryCache::GetOrExtract(mc::gfx::ProxyD3D11Device9 *dev, const rw::RpGeometry *geom, bool allowDayNight)
{
	if (!dev || !geom || geom->numVertices <= 0 || geom->numVertices > 65535 ||
	    !geom->morphTarget || !geom->morphTarget[0].verts || !geom->mesh || geom->mesh->numMeshes == 0) {
		return nullptr;
	}

	const uint64_t curFid = dev->CurrentFrameId();
	m_lastCurFid = curFid;
	const PrelightMode mode = GetPrelightMode(geom, allowDayNight);
	const rw::RpMeshHeader *mh = geom->mesh;
	Slot *const fastSlot = FindSlot(geom);
	if (fastSlot) {
		CachedGeometry &cg = m_entries[fastSlot->entryIdx];
		if (cg.isDynamicBypass) {
			if (geom->lockedSinceLastInst != 0 || cg.meshSerial != mh->serialNum) {
				cg.meshSerial    = mh->serialNum;
				cg.lastRelockFid = curFid;
				return nullptr;
			}
			// Re-admit settled damaged/deformed car meshes back into Retained Mega-VB/IB once deformation stops!
			if (curFid <= cg.lastRelockFid + 45u)
				return nullptr;
			cg.isDynamicBypass = false;
			cg.relockStreak    = 0u;
		} else if (geom->lockedSinceLastInst == 0 && CanReuse(cg, geom, curFid, mode)) {
			cg.lastUsedFid = curFid;
			return &cg;
		}
	}

	const uint32_t nVerts = static_cast<uint32_t>(geom->numVertices);

	// Resolve extra day/night vertex color tables ONLY when no external lighting mod hooked 0x5D6850
	// and BOTH tables are present (matching vanilla 0x5D6850; avoids zeroed single-table custom DFFs).
	const rw::RwRGBA *dayCols   = geom->preLitLum;
	const rw::RwRGBA *nightCols = nullptr;
	static int32_t s_extraOff = -1;
	if (s_extraOff < 0) {
		int32_t off = 0;
		s_extraOff = (SafeReadBytes(reinterpret_cast<const void *>(gta::kExtraVertColPluginOff), &off, 4) && off > 0) ? off : 0;
	}
	if (mode == PrelightMode::DayNight && s_extraOff > 0) {
		const auto *ext = reinterpret_cast<const rw::CDNGeomExtension *>(
			reinterpret_cast<const uint8_t *>(geom) + s_extraOff);
		if (ext->dayColTable && ext->nightColTable) {
			auto hasNonZero = [nVerts](const rw::RwRGBA *tbl) -> bool {
				const auto *p = reinterpret_cast<const uint32_t *>(tbl);
				for (uint32_t i = 0; i < nVerts; ++i) if (p[i] != 0u) return true;
				return false;
			};
			const bool hasDay   = hasNonZero(ext->dayColTable);
			const bool hasNight = hasNonZero(ext->nightColTable);
			if (hasDay && hasNight) {
				dayCols   = ext->dayColTable;
				nightCols = ext->nightColTable;
			} else if (hasDay) {
				dayCols   = ext->dayColTable;
				nightCols = nullptr;
			}
		}
	}

	bool wasCached = false;
	uint8_t prevStreak = 0u;
	uint64_t prevRelockFid = 0u;
	uint64_t curHash = 0u;
	bool haveCurHash = false;
	if (fastSlot) {
		CachedGeometry &cg = m_entries[fastSlot->entryIdx];
		const uint32_t lockBits = static_cast<uint32_t>(geom->lockedSinceLastInst);
		const bool sameTopo = (cg.vertCount == nVerts && cg.numMeshes == mh->numMeshes &&
		                       cg.totalRawIdx == mh->totalIndicesInMesh);
		// A day-only fallback can have the same colors as preLitLum but requires a different refresh policy.
		const bool sameMode = cg.prelightMode == mode;
		if (sameMode && sameTopo) {
			// GPU shader interpolates dayCols/nightCols directly: ignore redundant CPU prelight-only locks!
			if (cg.hasDayNight && lockBits != 0u && (lockBits & ~0x08u) == 0u) {
				cg.meshSerial  = mh->serialNum;
				cg.lastUsedFid = curFid;
				return &cg;
			}
			// Fast sample hash: RpGeometryUnlock bumps mesh->serialNum even when vertices/colors/UVs didn't change!
			curHash = ComputeFastGeomHash(geom->morphTarget[0].verts, dayCols, nightCols, geom->texCoords[0], nVerts);
			haveCurHash = true;
			if (curHash == cg.dataHash) {
				cg.meshSerial         = mh->serialNum;
				cg.lastPrelitCheckFid = curFid;
				cg.lastUsedFid        = curFid;
				return &cg;
			}
			// In-place Mega-VB vertex refresh when external 0x5D6850 lighting mod (e.g. GameTweaker World Ambient) updates preLitLum.
			if (mode == PrelightMode::Live) {
				m_scratchVerts.resize(nVerts);
				VertexPackCtx vctxInPlace{
					geom->morphTarget[0].verts,
					(geom->flags & rw::kRpGeomNormals) ? geom->morphTarget[0].normals : nullptr,
					dayCols, nullptr, geom->texCoords[0],
					(geom->flags & rw::kRpGeomTextured2) ? geom->texCoords[1] : nullptr,
					m_scratchVerts.data()
				};
				JobSystem::Instance().ParallelFor(nVerts, 4096u, &PackVertRange, &vctxInPlace);
				FlushLeafCaptureBatch();
				if (dev->RecordRetainedUploadMesh(cg.baseVertex, m_scratchVerts.data(), nVerts, 0u, nullptr, 0u)) {
					cg.dataHash           = curHash;
					cg.meshSerial         = mh->serialNum;
					cg.lastPrelitCheckFid = curFid;
					cg.lastUsedFid        = curFid;
					return &cg;
				}
			}
		}
		if (sameMode) {
			prevStreak = (cg.lastRelockFid != 0u && curFid <= cg.lastRelockFid + 2u)
				? static_cast<uint8_t>((cg.relockStreak < 255u) ? (cg.relockStreak + 1u) : 255u) : 1u;
			prevRelockFid = curFid;
		}
		// Flush pending draws referencing the old Mega-VB/IB span before retiring it.
		FlushLeafCaptureBatch();
		if (prevStreak >= 3u) {
			// Truly per-frame CPU-mutated mesh: stop thrashing static Mega-VB/IB and let passthrough render it.
			const uint64_t usedFid = (cg.lastUsedFid > 0u) ? cg.lastUsedFid : curFid;
			RetireSpan(m_vbFree, m_vbDeferred, cg.baseVertex, cg.vertCount, usedFid, curFid);
			RetireSpan(m_ibFree, m_ibDeferred, cg.firstIndex, cg.totalIndices, usedFid, curFid);
			cg.baseVertex = 0u; cg.vertCount = 0u; cg.firstIndex = 0u; cg.totalIndices = 0u;
			cg.submeshes.clear();
			cg.meshSerial      = mh->serialNum;
			cg.lastRelockFid   = curFid;
			cg.isDynamicBypass = true;
			return nullptr;
		}
		Evict(geom);
		wasCached = true;
	}

	// Anti-stutter streaming upload budget: after initial scene warm-up, cap brand-new Mega-VB/IB
	// uploads per Sim frame so driving into crowded CR/AB spreads 50+ newly streamed models across
	// 2-3 frames (excess models render seamlessly via passthrough on frame 0 with 0 pop-in!).
	if (curFid != m_budgetFrameId) {
		m_budgetFrameId = curFid;
		m_frameNewGeoms = 0;
		m_frameNewVerts = 0;
		DrainDeferred(curFid);
	}
	if (!wasCached && m_totalExtracted >= 128u &&
	    (m_frameNewGeoms >= 16u || (m_frameNewVerts > 0u && m_frameNewVerts + nVerts > 49152u))) {
		return nullptr;
	}
	// Only handle triangle lists/strips/fans in Retained Static World.
	if ((mh->flags & rw::kRpMeshHeaderLinelist) != 0)
		return nullptr;

	// Reserve Mega-VB span BEFORE packing vertices / expanding indices / computing bounds;
	// if Mega-VB is full, safely evict cold (>16 frames unused) LRU entries first.
	uint32_t baseV = 0, firstI = 0;
	if (!AllocSpan(m_vbFree, nVerts, baseV)) {
		if (!EvictLruForSpace(curFid, nVerts, 0u) || !AllocSpan(m_vbFree, nVerts, baseV))
			return nullptr;
	}

	if (!haveCurHash)
		curHash = ComputeFastGeomHash(geom->morphTarget[0].verts, dayCols, nightCols, geom->texCoords[0], nVerts);

	m_scratchVerts.resize(nVerts);
	VertexPackCtx vctx{
		geom->morphTarget[0].verts,
		(geom->flags & rw::kRpGeomNormals) ? geom->morphTarget[0].normals : nullptr,
		dayCols,
		nightCols,
		geom->texCoords[0],
		(!nightCols && (geom->flags & rw::kRpGeomTextured2)) ? geom->texCoords[1] : nullptr,
		m_scratchVerts.data()
	};
	JobSystem::Instance().ParallelFor(nVerts, 4096u, &PackVertRange, &vctx);

	// Expand all submeshes into a single contiguous 32-bit triangle-list index slice via direct pointer writes.
	const rw::RpMesh *meshes = rw::FirstMesh(mh);
	const bool isStrip = (mh->flags & rw::kRpMeshHeaderTristrip) != 0;
	const bool isFan   = (mh->flags & rw::kRpMeshHeaderTrifan) != 0;
	const size_t maxExpanded = (isStrip || isFan)
		? (static_cast<size_t>(mh->totalIndicesInMesh) * 3u)
		: static_cast<size_t>(mh->totalIndicesInMesh);
	m_scratchIndices.resize(maxExpanded);
	uint32_t *const idxBase = m_scratchIndices.data();
	uint32_t *idxOut = idxBase;

	CachedGeometry entry{};
	entry.vertCount     = nVerts;
	entry.totalRawIdx   = mh->totalIndicesInMesh;
	entry.dataHash      = curHash;
	entry.lastRelockFid = prevRelockFid;
	entry.meshSerial    = mh->serialNum;
	entry.numMeshes     = mh->numMeshes;
	entry.relockStreak  = prevStreak;
	entry.hasDayNight        = (dayCols != nullptr && nightCols != nullptr);
	entry.prelightMode       = mode;
	entry.lastPrelitCheckFid = curFid;
	entry.hasNormals         = (vctx.normals != nullptr);
	entry.submeshes.resize(mh->numMeshes);

	for (uint16_t m = 0; m < mh->numMeshes; ++m) {
		const rw::RpMesh &rm = meshes[m];
		auto &cs = entry.submeshes[m];
		cs.indexStart = static_cast<uint32_t>(idxOut - idxBase);

		if (rm.indices && rm.numIndices >= 3u) {
			const uint16_t *src = rm.indices;
			const uint32_t  nIn = rm.numIndices;
			if (isStrip) {
				for (uint32_t k = 0; k + 2u < nIn; ++k) {
					const uint16_t i0 = src[k], i1 = src[k + 1u], i2 = src[k + 2u];
					if (i0 == i1 || i1 == i2 || i0 == i2) continue;
					if ((k & 1u) == 0u) { idxOut[0] = i0; idxOut[1] = i1; idxOut[2] = i2; }
					else                { idxOut[0] = i0; idxOut[1] = i2; idxOut[2] = i1; }
					idxOut += 3;
				}
			} else if (isFan) {
				const uint16_t root = src[0];
				for (uint32_t k = 1u; k + 1u < nIn; ++k) {
					const uint16_t i1 = src[k], i2 = src[k + 1u];
					if (root == i1 || i1 == i2 || root == i2) continue;
					idxOut[0] = root; idxOut[1] = i1; idxOut[2] = i2;
					idxOut += 3;
				}
			} else {
				for (uint32_t k = 0; k + 2u < nIn; k += 3u) {
					const uint16_t i0 = src[k], i1 = src[k + 1u], i2 = src[k + 2u];
					if (i0 == i1 || i1 == i2 || i0 == i2) continue;
					idxOut[0] = i0; idxOut[1] = i1; idxOut[2] = i2;
					idxOut += 3;
				}
			}
		}

		cs.indexCount = static_cast<uint32_t>(idxOut - idxBase) - cs.indexStart;
		if (cs.indexCount > 0) {
			ComputeSubmeshBounds(vctx.verts, nVerts, idxBase + cs.indexStart,
			                     cs.indexCount, dayCols, nightCols, cs.localSphere, cs.hasVertexAlpha);
		}
	}

	const uint32_t totalIdx = static_cast<uint32_t>(idxOut - idxBase);
	m_scratchIndices.resize(totalIdx);
	if (totalIdx == 0) {
		FreeSpan(m_vbFree, baseV, nVerts);
		return nullptr;
	}
	if (!AllocSpan(m_ibFree, totalIdx, firstI)) {
		if (!EvictLruForSpace(curFid, 0u, totalIdx) || !AllocSpan(m_ibFree, totalIdx, firstI)) {
			FreeSpan(m_vbFree, baseV, nVerts);
			return nullptr;
		}
	}

	entry.geomKey      = geom;
	entry.lastUsedFid  = curFid;
	entry.baseVertex   = baseV;
	entry.firstIndex   = firstI;
	entry.totalIndices = totalIdx;
	for (auto &cs : entry.submeshes)
		cs.indexStart += firstI;

	if (!dev->RecordRetainedUploadMesh(baseV, m_scratchVerts.data(), nVerts,
	                                   firstI, m_scratchIndices.data(), totalIdx)) {
		FreeSpan(m_vbFree, baseV, nVerts);
		FreeSpan(m_ibFree, firstI, totalIdx);
		return nullptr;
	}
	if (!wasCached) {
		++m_frameNewGeoms;
		m_frameNewVerts += nVerts;
		++m_totalExtracted;
	}
	return InsertEntry(geom, std::move(entry));
}

} // namespace mc::retained
