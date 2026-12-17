// Standalone x86 test. From the repo root in an MSVC Native Tools prompt, run
// cl /std:c++20 /EHsc /O2 /W4 /WX /DNOMINMAX /Isrc tests\geometry_prelight.cpp && geometry_prelight.exe
#ifdef NDEBUG
#error This test requires assertions
#endif
#include "gfx/d3d11_device9.h"

#include <cassert>

namespace mc::gfx {
class MeshRecorder {
public:
	uint64_t frame = 1;
	uint32_t uploads = 0;
	CanonicalRigidVertex vertex{};

	uint64_t CurrentFrameId() const { return frame; }
	bool RecordRetainedUploadMesh(uint32_t, const CanonicalRigidVertex *data, uint32_t count,
	                              uint32_t, const uint32_t *, uint32_t)
	{
		assert(data && count == 3);
		vertex = data[0];
		++uploads;
		return true;
	}
};
}

// Substitute only the device at the cache boundary. No game or presentation thread required.
#define ProxyD3D11Device9 MeshRecorder
#include "retained/geometry_cache.cpp"
#undef ProxyD3D11Device9

namespace mc {
struct Building {
	rw::RpGeometry geom{};
	rw::CDNGeomExtension colors{};
};

bool externalLighting = false;

bool SafeReadBytes(const void *src, void *dst, size_t size)
{
	if (src != reinterpret_cast<const void *>(gta::kExtraVertColPluginOff) || size != sizeof(int32_t)) return false;
	const int32_t offset = offsetof(Building, colors);
	memcpy(dst, &offset, size);
	return true;
}

bool sim::IsBuildingDnExternalMod() { return externalLighting; }
void retained::FlushLeafCaptureBatch() {}
JobSystem &JobSystem::Instance() { static JobSystem pool; return pool; }
void JobSystem::Shutdown() {}
void JobSystem::ParallelFor(uint32_t count, uint32_t, RangeFn fn, void *ctx) { fn(0, count, ctx); }
}

int main()
{
	using namespace mc;
	uint16_t indices[] = {0, 1, 2};
	struct { rw::RpMeshHeader header; rw::RpMesh mesh; } meshes{{0, 1, 1, 3, 0}, {indices, 3, nullptr}};
	rw::RwV3d positions[] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
	rw::RpMorphTarget morph{};
	morph.verts = positions;
	rw::RwRGBA live[3]{}, day[3]{}, night[3]{};
	live[0] = {16, 16, 16, 255};
	day[0] = {224, 224, 224, 255};
	night[0] = {64, 64, 64, 255};
	Building building;
	auto &geom = building.geom;
	geom.mesh = &meshes.header;
	geom.morphTarget = &morph;
	geom.flags = rw::kRpGeomPrelit;
	geom.numVertices = 3;
	geom.preLitLum = live;
	building.colors.dayColTable = day;
	building.colors.nightColTable = night;

	gfx::MeshRecorder dev;
	retained::GeometryCache cache;
	auto check = [&](bool dn, bool hasNight, uint32_t red) {
		const auto *cg = cache.GetOrExtract(&dev, &geom, dn);
		assert(cg && cg->hasDayNight == hasNight);
		assert((dev.vertex.dayCol & 255u) == red);
		if (hasNight) assert((dev.vertex.nightCol & 255u) == 64);
		assert(!cache.PeekCached(&geom, dev.frame, !dn));
		++dev.frame;
	};
	check(false, false, 16);
	assert(cache.PeekCached(&geom, dev.frame, false));
	check(false, false, 16);
	assert(dev.uploads == 1);
	for (int i = 0; i < 5; ++i) {
		check(true, true, 224);
		geom.lockedSinceLastInst = (i % 2) ? 8 : 0;
		check(false, false, 16);
		geom.lockedSinceLastInst = 0;
	}

	// A zeroed night table still selects the day table. A late mod must switch to live colors
	// even if those initially match the day table and the mesh serial never changes.
	night[0] = {};
	check(true, false, 224);
	externalLighting = true;
	live[0] = day[0];
	assert(!cache.PeekCached(&geom, dev.frame, true));
	check(true, false, 224);
	live[0].r = 192;
	dev.frame += 3;
	assert(!cache.PeekCached(&geom, dev.frame, true));
	check(true, false, 192);
}
