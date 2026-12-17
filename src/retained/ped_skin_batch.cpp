// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "ped_skin_batch.h"
#include "local_live_pose.h"
#include "../input/camera_1000hz.h"
#include "motion_tracker.h"
#include "im3d_shadow_motion.h"
#include "world2d_anchors.h"
#include "../core/config.h"
#include "../core/gta_addrs.h"
#include "../core/job_system.h"
#include "../core/patch.h"
#include "../gfx/d3d11_device9.h"

#include <algorithm>
#include <math.h>
#include <string.h>
#include <xmmintrin.h>

namespace mc::retained {

namespace {

using FrameGetLtmFn = rw::RwMatrix *(__cdecl *)(rw::RwFrame *frame);

uint32_t PackSnorm10Sk(float x, float y, float z)
{
	auto enc = [](float v) -> uint32_t {
		if (v < -1.0f) v = -1.0f;
		if (v >  1.0f) v =  1.0f;
		const int32_t q = static_cast<int32_t>(v * 511.0f + (v >= 0.0f ? 0.5f : -0.5f));
		return static_cast<uint32_t>(q) & 0x3FFu;
	};
	return enc(x) | (enc(y) << 10u) | (enc(z) << 20u);
}

uint32_t PackUnorm8x4(float w0, float w1, float w2, float w3)
{
	auto q = [](float w) -> uint32_t {
		if (!(w > 0.0f)) return 0u;
		if (w >= 1.0f) return 255u;
		return static_cast<uint32_t>(w * 255.0f + 0.5f) & 0xFFu;
	};
	return q(w0) | (q(w1) << 8u) | (q(w2) << 16u) | (q(w3) << 24u);
}

// SSE2 affine 4x3 RwMatrix multiply: out = a * b (zero STLF full 16B loads/stores).
__forceinline void MulRwMatrixSse2(const rw::RwMatrix &a, const rw::RwMatrix &b, rw::RwMatrix &out) noexcept
{
	const __m128 br = _mm_loadu_ps(&b.right.x);
	const __m128 bu = _mm_loadu_ps(&b.up.x);
	const __m128 ba = _mm_loadu_ps(&b.at.x);
	const __m128 bp = _mm_loadu_ps(&b.pos.x);
	const __m128 a0 = _mm_loadu_ps(&a.right.x);
	const __m128 a1 = _mm_loadu_ps(&a.up.x);
	const __m128 a2 = _mm_loadu_ps(&a.at.x);
	const __m128 a3 = _mm_loadu_ps(&a.pos.x);
	const __m128 r0 = _mm_add_ps(_mm_add_ps(_mm_mul_ps(_mm_shuffle_ps(a0, a0, 0x00), br),
	                                        _mm_mul_ps(_mm_shuffle_ps(a0, a0, 0x55), bu)),
	                             _mm_mul_ps(_mm_shuffle_ps(a0, a0, 0xAA), ba));
	const __m128 r1 = _mm_add_ps(_mm_add_ps(_mm_mul_ps(_mm_shuffle_ps(a1, a1, 0x00), br),
	                                        _mm_mul_ps(_mm_shuffle_ps(a1, a1, 0x55), bu)),
	                             _mm_mul_ps(_mm_shuffle_ps(a1, a1, 0xAA), ba));
	const __m128 r2 = _mm_add_ps(_mm_add_ps(_mm_mul_ps(_mm_shuffle_ps(a2, a2, 0x00), br),
	                                        _mm_mul_ps(_mm_shuffle_ps(a2, a2, 0x55), bu)),
	                             _mm_mul_ps(_mm_shuffle_ps(a2, a2, 0xAA), ba));
	const __m128 r3 = _mm_add_ps(_mm_add_ps(_mm_mul_ps(_mm_shuffle_ps(a3, a3, 0x00), br),
	                                        _mm_mul_ps(_mm_shuffle_ps(a3, a3, 0x55), bu)),
	                             _mm_add_ps(_mm_mul_ps(_mm_shuffle_ps(a3, a3, 0xAA), ba), bp));
	_mm_storeu_ps(&out.right.x, r0);
	_mm_storeu_ps(&out.up.x,    r1);
	_mm_storeu_ps(&out.at.x,    r2);
	_mm_storeu_ps(&out.pos.x,   r3);
}

__forceinline void StoreBoneTransposed3x4(const rw::RwMatrix &m, float *dst12) noexcept
{
	__m128 r0 = _mm_loadu_ps(&m.right.x);
	__m128 r1 = _mm_loadu_ps(&m.up.x);
	__m128 r2 = _mm_loadu_ps(&m.at.x);
	__m128 r3 = _mm_loadu_ps(&m.pos.x);
	_MM_TRANSPOSE4_PS(r0, r1, r2, r3);
	_mm_storeu_ps(dst12 + 0, r0);
	_mm_storeu_ps(dst12 + 4, r1);
	_mm_storeu_ps(dst12 + 8, r2);
}

void Vec3NormSk(float v[3])
{
	const float l = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
	if (l > 1e-6f) { const float inv = 1.0f / l; v[0] *= inv; v[1] *= inv; v[2] *= inv; }
}

void BasisToQuatSk(const float c0[3], const float c1[3], const float c2[3], float q[4])
{
	const float m00 = c0[0], m01 = c1[0], m02 = c2[0];
	const float m10 = c0[1], m11 = c1[1], m12 = c2[1];
	const float m20 = c0[2], m21 = c1[2], m22 = c2[2];
	const float tr = m00 + m11 + m22;
	if (tr > 0.0f) {
		const float s = sqrtf(tr + 1.0f) * 2.0f;
		q[3] = 0.25f * s; q[0] = (m21 - m12) / s; q[1] = (m02 - m20) / s; q[2] = (m10 - m01) / s;
	} else if (m00 > m11 && m00 > m22) {
		const float s = sqrtf(1.0f + m00 - m11 - m22) * 2.0f;
		q[3] = (m21 - m12) / s; q[0] = 0.25f * s; q[1] = (m01 + m10) / s; q[2] = (m02 + m20) / s;
	} else if (m11 > m22) {
		const float s = sqrtf(1.0f + m11 - m00 - m22) * 2.0f;
		q[3] = (m02 - m20) / s; q[0] = (m01 + m10) / s; q[1] = 0.25f * s; q[2] = (m12 + m21) / s;
	} else {
		const float s = sqrtf(1.0f + m22 - m00 - m11) * 2.0f;
		q[3] = (m10 - m01) / s; q[0] = (m02 + m20) / s; q[1] = (m12 + m21) / s; q[2] = 0.25f * s;
	}
	const float n = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
	if (n > 1e-6f) { const float inv = 1.0f / n; q[0] *= inv; q[1] *= inv; q[2] *= inv; q[3] *= inv; }
	else { q[0] = q[1] = q[2] = 0.0f; q[3] = 1.0f; }
}

void QuatMulConjBSk(const float a[4], const float b[4], float out[4])
{
	const float bx = -b[0], by = -b[1], bz = -b[2], bw = b[3];
	out[0] = a[3] * bx + a[0] * bw + a[1] * bz - a[2] * by;
	out[1] = a[3] * by - a[0] * bz + a[1] * bw + a[2] * bx;
	out[2] = a[3] * bz + a[0] * by - a[1] * bx + a[2] * bw;
	out[3] = a[3] * bw - a[0] * bx - a[1] * by - a[2] * bz;
	if (out[3] < 0.0f) { out[0] = -out[0]; out[1] = -out[1]; out[2] = -out[2]; out[3] = -out[3]; }
	const float n = sqrtf(out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]);
	if (n > 1e-6f) { const float inv = 1.0f / n; out[0] *= inv; out[1] *= inv; out[2] *= inv; out[3] *= inv; }
	else { out[0] = out[1] = out[2] = 0.0f; out[3] = 1.0f; }
}

void QuatMulSk(const float a[4], const float b[4], float out[4])
{
	out[0] = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
	out[1] = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
	out[2] = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
	out[3] = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
	if (out[3] < 0.0f) { out[0] = -out[0]; out[1] = -out[1]; out[2] = -out[2]; out[3] = -out[3]; }
	const float n = sqrtf(out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]);
	if (n > 1e-6f) { const float inv = 1.0f / n; out[0] *= inv; out[1] *= inv; out[2] *= inv; out[3] *= inv; }
	else { out[0] = out[1] = out[2] = 0.0f; out[3] = 1.0f; }
}

void ExtractNodePoseSk(const rw::RwMatrix &m, float outPos[3], float outQuat[4], uint8_t &outFlipped)
{
	float c0[3] = { m.right.x, m.right.y, m.right.z };
	float c1[3] = { m.up.x,    m.up.y,    m.up.z };
	float c2[3] = { m.at.x,    m.at.y,    m.at.z };
	Vec3NormSk(c0); Vec3NormSk(c1); Vec3NormSk(c2);
	const float cr[3] = {
		c0[1] * c1[2] - c0[2] * c1[1],
		c0[2] * c1[0] - c0[0] * c1[2],
		c0[0] * c1[1] - c0[1] * c1[0]
	};
	const bool flipped = (cr[0] * c2[0] + cr[1] * c2[1] + cr[2] * c2[2]) < 0.0f;
	if (flipped) { c0[0] = -c0[0]; c0[1] = -c0[1]; c0[2] = -c0[2]; }
	BasisToQuatSk(c0, c1, c2, outQuat);
	outPos[0] = m.pos.x; outPos[1] = m.pos.y; outPos[2] = m.pos.z;
	outFlipped = flipped ? 1u : 0u;
}

mc::gfx::D11Texture9 *ExtractSkinTex(mc::gfx::ProxyD3D11Device9 *dev, const rw::RwTexture *rwTex,
                                     bool &outHasAlpha, bool &outSwapped)
{
	outHasAlpha = false;
	outSwapped  = false;
	if (!dev || !rwTex || !rwTex->raster || reinterpret_cast<uintptr_t>(rwTex->raster) < 0x10000u)
		return nullptr;
	static int32_t s_extOff = 0;
	if (s_extOff <= 0) {
		SafeReadBytes(reinterpret_cast<const void *>(gta::kRwD3D9RasterExtOffset), &s_extOff, 4);
		if (s_extOff <= 0) return nullptr;
	}
	const auto *ext = reinterpret_cast<const rw::RwD3D9RasterExt *>(
		reinterpret_cast<const uint8_t *>(rwTex->raster) + s_extOff);
	if (!ext->texture)
		return nullptr;
	outHasAlpha = (ext->alpha != 0);
	IDirect3DDevice9 *rwDev = *reinterpret_cast<IDirect3DDevice9 * const *>(gta::kRwD3D9Device);
	return dev->ResolveExternalTexture(static_cast<IDirect3DTexture9 *>(ext->texture), rwDev, outSwapped, true);
}

} // namespace

PedSkinBatcher &PedSkinBatcher::Instance()
{
	static PedSkinBatcher s_inst;
	return s_inst;
}

PedSkinBatcher::PedSkinBatcher()
{
	m_vbFree.push_back({ 0u, mc::gfx::RetainedGpuRenderer::kSkinVbMaxVerts });
	m_ibFree.push_back({ 0u, mc::gfx::RetainedGpuRenderer::kSkinIbMaxIndices });
	m_draws.reserve(512);
	m_jobs.reserve(256);
	m_snapMats.reserve(8192);
	m_boneFloat4s.reserve(8192 * 3 * 4);
}

bool PedSkinBatcher::AllocSpan(std::vector<Span> &freeList, uint32_t count, uint32_t &outOffset)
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

void PedSkinBatcher::FreeSpan(std::vector<Span> &freeList, uint32_t offset, uint32_t count)
{
	if (count == 0) return;
	auto it = std::lower_bound(freeList.begin(), freeList.end(), offset,
	                           [](const Span &s, uint32_t off) { return s.offset < off; });
	it = freeList.insert(it, { offset, count });
	if (it + 1 != freeList.end() && it->offset + it->count == (it + 1)->offset) {
		it->count += (it + 1)->count;
		freeList.erase(it + 1);
	}
	if (it != freeList.begin() && (it - 1)->offset + (it - 1)->count == it->offset) {
		(it - 1)->count += it->count;
		freeList.erase(it);
	}
}

void PedSkinBatcher::DrainDeferred(uint64_t curFid)
{
	auto drain = [&](std::vector<DeferredSpan> &q, std::vector<Span> &fl) {
		size_t w = 0;
		for (size_t i = 0; i < q.size(); ++i) {
			if (curFid >= q[i].retireFid) FreeSpan(fl, q[i].offset, q[i].count);
			else q[w++] = q[i];
		}
		q.resize(w);
	};
	if (!m_vbDeferred.empty()) drain(m_vbDeferred, m_vbFree);
	if (!m_ibDeferred.empty()) drain(m_ibDeferred, m_ibFree);
}

void PedSkinBatcher::EvictGeometry(const rw::RpGeometry *geom)
{
	auto &fs = m_geomFast[(reinterpret_cast<uintptr_t>(geom) >> 4u) & kGeomFastMask];
	if (fs.geom == geom) { fs.geom = nullptr; fs.cg = nullptr; }
	auto it = m_cache.find(geom);
	if (it == m_cache.end()) return;
	const uint64_t retireAt = m_lastFid + kRetireDelayFrames;
	m_vbDeferred.push_back({ it->second.baseVertex, it->second.vertCount, retireAt });
	m_ibDeferred.push_back({ it->second.firstIndex, it->second.totalIndices, retireAt });
	m_cache.erase(it);
}

void PedSkinBatcher::ClearCache()
{
	m_cache.clear();
	memset(m_geomFast, 0, sizeof(m_geomFast));
	m_prevBones.clear();
	m_posesBuf[0].clear(); m_posesBuf[1].clear();
	m_posesFrameId[0] = m_posesFrameId[1] = UINT64_MAX;
	m_framePatchJobs.clear();
	m_frameDeltas.clear();
	m_framePatchId = UINT64_MAX;
	m_vbFree.clear(); m_ibFree.clear(); m_vbDeferred.clear(); m_ibDeferred.clear();
	m_vbFree.push_back({ 0u, mc::gfx::RetainedGpuRenderer::kSkinVbMaxVerts });
	m_ibFree.push_back({ 0u, mc::gfx::RetainedGpuRenderer::kSkinIbMaxIndices });
	ResetFrame();
}

void PedSkinBatcher::ResetFrame()
{
	m_draws.clear();
	m_jobs.clear();
	m_snapMats.clear();
	m_totalBones = 0;
}

const CachedSkinnedGeometry *PedSkinBatcher::GetOrExtract(mc::gfx::ProxyD3D11Device9 *dev,
                                                          const rw::RpGeometry *geom, const rw::RpSkin *skin)
{
	if (!dev || !geom || !skin || geom->numVertices <= 0 || geom->numVertices > 65535 ||
	    !geom->morphTarget || !geom->morphTarget[0].verts || !geom->mesh || geom->mesh->numMeshes == 0 ||
	    !skin->vertexMaps.matrixIndices || !skin->vertexMaps.matrixWeights ||
	    !skin->boneData.invBoneToSkinMat ||
	    skin->boneData.numBones == 0 || skin->boneData.numBones > 256u) {
		return nullptr;
	}

	// O(1) direct-mapped fast path (hits ~99% of active ped skins without unordered_map bucket chasing).
	auto &fs = m_geomFast[(reinterpret_cast<uintptr_t>(geom) >> 4u) & kGeomFastMask];
	if (geom->lockedSinceLastInst == 0 && fs.geom == geom && fs.cg && fs.cg->meshSerial == geom->mesh->serialNum)
		return fs.cg;

	if (geom->lockedSinceLastInst != 0) {
		if (HasPending())
			Flush(dev);
		EvictGeometry(geom);
		if (geom->repEntry != nullptr)
			return nullptr;
	}

	auto it = m_cache.find(geom);
	if (it != m_cache.end()) {
		if (it->second.meshSerial == geom->mesh->serialNum) {
			fs.geom = geom; fs.cg = &it->second;
			return &it->second;
		}
		if (HasPending())
			Flush(dev);
		EvictGeometry(geom);
	}

	const uint32_t nVerts = static_cast<uint32_t>(geom->numVertices);
	const uint32_t nSkinBones = skin->boneData.numBones;
	const rw::RpMeshHeader *mh = geom->mesh;
	if ((mh->flags & rw::kRpMeshHeaderLinelist) != 0)
		return nullptr;

	const rw::RwV3d  *pos   = geom->morphTarget[0].verts;
	const rw::RwV3d  *norms = (geom->flags & rw::kRpGeomNormals) ? geom->morphTarget[0].normals : nullptr;
	const rw::RwRGBA *cols  = (geom->flags & rw::kRpGeomPrelit) ? geom->preLitLum : nullptr;
	const rw::RwV2d  *uv0   = geom->texCoords[0];
	const uint32_t   *bIdx  = skin->vertexMaps.matrixIndices;
	const float      *bWts  = skin->vertexMaps.matrixWeights;
	const uint32_t    maxW  = skin->vertexMaps.maxWeights;

	struct SkinVertPackCtx {
		const rw::RwV3d  *pos;
		const rw::RwV3d  *norms;
		const rw::RwRGBA *cols;
		const rw::RwV2d  *uv0;
		const uint32_t   *bIdx;
		const float      *bWts;
		uint32_t          maxW;
		uint32_t          nSkinBones;
		mc::gfx::CanonicalSkinnedVertex *dst;
	};
	m_scratchVerts.resize(nVerts);
	SkinVertPackCtx vctx{ pos, norms, cols, uv0, bIdx, bWts, maxW, nSkinBones, m_scratchVerts.data() };
	JobSystem::Instance().ParallelFor(nVerts, 1024u, [](uint32_t begin, uint32_t end, void *p) {
		const auto &c = *static_cast<const SkinVertPackCtx *>(p);
		for (uint32_t i = begin; i < end; ++i) {
			auto &v = c.dst[i];
			v.base.pos[0] = c.pos[i].x;
			v.base.pos[1] = c.pos[i].y;
			v.base.pos[2] = c.pos[i].z;
			v.base.packedNormal = c.norms ? PackSnorm10Sk(c.norms[i].x, c.norms[i].y, c.norms[i].z)
			                              : PackSnorm10Sk(0.0f, 0.0f, 1.0f);
			const uint32_t col = c.cols
				? (static_cast<uint32_t>(c.cols[i].r) | (static_cast<uint32_t>(c.cols[i].g) << 8u) |
				   (static_cast<uint32_t>(c.cols[i].b) << 16u) | (static_cast<uint32_t>(c.cols[i].a) << 24u))
				: 0xFFFFFFFFu;
			v.base.dayCol   = col;
			v.base.nightCol = col;
			v.base.uv0[0]   = c.uv0 ? c.uv0[i].u : 0.0f;
			v.base.uv0[1]   = c.uv0 ? c.uv0[i].v : 0.0f;

			float w[4] = { c.bWts[i * 4 + 0], c.bWts[i * 4 + 1], c.bWts[i * 4 + 2], c.bWts[i * 4 + 3] };
			const uint32_t rawIdx = c.bIdx[i];
			uint32_t bi[4] = {
				(rawIdx >>  0u) & 0xFFu,
				(rawIdx >>  8u) & 0xFFu,
				(rawIdx >> 16u) & 0xFFu,
				(rawIdx >> 24u) & 0xFFu,
			};
			if (c.maxW == 1u || (w[0] >= 1.0f && !(w[1] > 0.0f))) {
				w[0] = 1.0f; w[1] = w[2] = w[3] = 0.0f;
				bi[1] = bi[2] = bi[3] = 0u;
			}
			float sum = 0.0f;
			for (int k = 0; k < 4; ++k) {
				if (!(w[k] > 0.0f) || bi[k] >= c.nSkinBones) {
					w[k]  = 0.0f;
					bi[k] = 0u;
				} else {
					sum += w[k];
				}
			}
			if (sum > 1e-6f) {
				const float inv = 1.0f / sum;
				w[0] *= inv; w[1] *= inv; w[2] *= inv; w[3] *= inv;
			} else {
				w[0] = 1.0f; w[1] = w[2] = w[3] = 0.0f;
				bi[0] = (bi[0] < c.nSkinBones) ? bi[0] : 0u;
				bi[1] = bi[2] = bi[3] = 0u;
			}
			v.packedWeights = PackUnorm8x4(w[0], w[1], w[2], w[3]);
			v.packedBones   = bi[0] | (bi[1] << 8u) | (bi[2] << 16u) | (bi[3] << 24u);
		}
	}, &vctx);

	m_scratchIndices.clear();
	const rw::RpMesh *rwMeshes = rw::FirstMesh(mh);
	const bool isStrip = (mh->flags & rw::kRpMeshHeaderTristrip) != 0;
	const bool isFan   = (mh->flags & rw::kRpMeshHeaderTrifan) != 0;

	CachedSkinnedGeometry entry{};
	entry.vertCount  = nVerts;
	entry.meshSerial = mh->serialNum;
	entry.numBones   = nSkinBones;
	entry.hasNormals = (norms != nullptr);
	entry.invBind.assign(skin->boneData.invBoneToSkinMat, skin->boneData.invBoneToSkinMat + nSkinBones);
	entry.submeshes.resize(mh->numMeshes);

	for (uint16_t m = 0; m < mh->numMeshes; ++m) {
		const rw::RpMesh &rm = rwMeshes[m];
		auto &cs = entry.submeshes[m];
		cs.indexStart = static_cast<uint32_t>(m_scratchIndices.size());
		if (rm.indices && rm.numIndices >= 3u) {
			if (isStrip) {
				for (uint32_t k = 0; k + 2u < rm.numIndices; ++k) {
					const uint16_t i0 = rm.indices[k], i1 = rm.indices[k + 1], i2 = rm.indices[k + 2];
					if (i0 == i1 || i1 == i2 || i0 == i2) continue;
					if ((k & 1u) == 0u) {
						m_scratchIndices.push_back(i0); m_scratchIndices.push_back(i1); m_scratchIndices.push_back(i2);
					} else {
						m_scratchIndices.push_back(i0); m_scratchIndices.push_back(i2); m_scratchIndices.push_back(i1);
					}
				}
			} else if (isFan) {
				const uint16_t i0 = rm.indices[0];
				for (uint32_t k = 1u; k + 1u < rm.numIndices; ++k) {
					const uint16_t i1 = rm.indices[k], i2 = rm.indices[k + 1];
					if (i0 == i1 || i1 == i2 || i0 == i2) continue;
					m_scratchIndices.push_back(i0); m_scratchIndices.push_back(i1); m_scratchIndices.push_back(i2);
				}
			} else {
				for (uint32_t k = 0; k + 2u < rm.numIndices; k += 3u) {
					const uint16_t i0 = rm.indices[k], i1 = rm.indices[k + 1], i2 = rm.indices[k + 2];
					if (i0 == i1 || i1 == i2 || i0 == i2) continue;
					m_scratchIndices.push_back(i0); m_scratchIndices.push_back(i1); m_scratchIndices.push_back(i2);
				}
			}
		}
		cs.indexCount = static_cast<uint32_t>(m_scratchIndices.size()) - cs.indexStart;
		if (cols) {
			for (uint32_t k = 0; k < cs.indexCount; ++k) {
				const uint32_t vi = m_scratchIndices[cs.indexStart + k];
				if (vi < nVerts && cols[vi].a < 255u) { cs.hasVertexAlpha = true; break; }
			}
		}
	}

	const uint32_t totalIdx = static_cast<uint32_t>(m_scratchIndices.size());
	if (totalIdx == 0) return nullptr;

	const uint64_t curFid = dev->CurrentFrameId();
	if (curFid != m_lastFid) { m_lastFid = curFid; DrainDeferred(curFid); }
	uint32_t baseV = 0, firstI = 0;
	if (!AllocSpan(m_vbFree, nVerts, baseV)) return nullptr;
	if (!AllocSpan(m_ibFree, totalIdx, firstI)) {
		FreeSpan(m_vbFree, baseV, nVerts);
		return nullptr;
	}

	entry.baseVertex   = baseV;
	entry.firstIndex   = firstI;
	entry.totalIndices = totalIdx;
	for (auto &cs : entry.submeshes)
		cs.indexStart += firstI;

	if (!dev->RecordRetainedUploadSkinnedMesh(baseV, m_scratchVerts.data(), nVerts,
	                                          firstI, m_scratchIndices.data(), totalIdx)) {
		FreeSpan(m_vbFree, baseV, nVerts);
		FreeSpan(m_ibFree, firstI, totalIdx);
		return nullptr;
	}
	if (geom->lockedSinceLastInst != 0)
		const_cast<rw::RpGeometry *>(geom)->lockedSinceLastInst = 0;
	auto res = m_cache.emplace(geom, std::move(entry));
	fs.geom = geom; fs.cg = &res.first->second;
	return &res.first->second;
}

bool PedSkinBatcher::CaptureSkinnedAtomic(mc::gfx::ProxyD3D11Device9 *dev, rw::RpAtomic *atomic,
                                          const rw::RpSkin *skin, const rw::RpHAnimHierarchy *hier)
{
	if (!dev || !atomic || !atomic->geometry || !atomic->object.object.parent || !skin || !hier ||
	    !skin->boneData.invBoneToSkinMat || hier->numNodes <= 0 || hier->numNodes > 256) {
		return false;
	}

	const CachedSkinnedGeometry *cg = GetOrExtract(dev, atomic->geometry, skin);
	if (!cg || cg->submeshes.size() != atomic->geometry->mesh->numMeshes ||
	    static_cast<uint32_t>(hier->numNodes) < cg->numBones || cg->invBind.size() < cg->numBones) {
		return false;
	}

	const uint32_t nBones = cg->numBones;
	if (nBones == 0) return false;
	// Reserve 2x3 = 6 float4s/bone so curr+prev bone palettes fit cleanly in one batch.
	if ((m_totalBones + nBones) * 6u > mc::gfx::RetainedGpuRenderer::kMaxBoneFloat4s ||
	    m_draws.size() + atomic->geometry->mesh->numMeshes > mc::gfx::RetainedGpuRenderer::kMaxDrawsPerBatch) {
		Flush(dev);
	}

	auto fnGetLtm = reinterpret_cast<FrameGetLtmFn>(gta::kRwFrameGetLtm);
	auto *atmFr = static_cast<rw::RwFrame *>(atomic->object.object.parent);
	const rw::RwMatrix *atmLtm = ((atmFr->object.privateFlags & 0x03u) == 0u) ? &atmFr->ltm : fnGetLtm(atmFr);
	if (!atmLtm) return false;

	const uint32_t srcMatOff = static_cast<uint32_t>(m_snapMats.size());
	const bool noMats = (hier->flags & rw::kHAnimNoMatrices) != 0;
	const bool localSpace = !noMats && ((hier->flags & rw::kHAnimLocalSpaceMat) != 0);

	m_snapMats.resize(srcMatOff + nBones);
	if (noMats) {
		if (!hier->pNodeInfo) { m_snapMats.resize(srcMatOff); return false; }
		for (uint32_t b = 0; b < nBones; ++b) {
			const rw::RwMatrix *ltm = hier->pNodeInfo[b].pFrame ? fnGetLtm(hier->pNodeInfo[b].pFrame) : atmLtm;
			m_snapMats[srcMatOff + b] = ltm ? *ltm : *atmLtm;
		}
	} else {
		if (!hier->pMatrixArray) { m_snapMats.resize(srcMatOff); return false; }
		memcpy(&m_snapMats[srcMatOff], hier->pMatrixArray, nBones * sizeof(rw::RwMatrix));
	}

	// Compute conservative world bounding sphere enclosing all live bone positions (+1.5m padding for limbs/accessories).
	float pedSphere[4] = { atmLtm->pos.x, atmLtm->pos.y, atmLtm->pos.z, 2.0f };
	float headPos[3]   = { atmLtm->pos.x, atmLtm->pos.y, atmLtm->pos.z };
	float headOffsetZ  = 0.95f;
	{
		float minX = 1e30f, minY = 1e30f, minZ = 1e30f;
		float maxX = -1e30f, maxY = -1e30f, maxZ = -1e30f;
		float topX = atmLtm->pos.x, topY = atmLtm->pos.y, topZ = atmLtm->pos.z;
		for (uint32_t b = 0; b < nBones; ++b) {
			const rw::RwV3d &p = m_snapMats[srcMatOff + b].pos;
			float wx = p.x, wy = p.y, wz = p.z;
			if (localSpace) {
				wx = p.x * atmLtm->right.x + p.y * atmLtm->up.x + p.z * atmLtm->at.x + atmLtm->pos.x;
				wy = p.x * atmLtm->right.y + p.y * atmLtm->up.y + p.z * atmLtm->at.y + atmLtm->pos.y;
				wz = p.x * atmLtm->right.z + p.y * atmLtm->up.z + p.z * atmLtm->at.z + atmLtm->pos.z;
			}
			if (wx < minX) minX = wx;
			if (wy < minY) minY = wy;
			if (wz < minZ) minZ = wz;
			if (wx > maxX) maxX = wx;
			if (wy > maxY) maxY = wy;
			if (wz > maxZ) { maxZ = wz; topX = wx; topY = wy; topZ = wz; }
		}
		if (minX <= maxX) {
			pedSphere[0] = 0.5f * (minX + maxX);
			pedSphere[1] = 0.5f * (minY + maxY);
			pedSphere[2] = 0.5f * (minZ + maxZ);
			const float hx = 0.5f * (maxX - minX);
			const float hy = 0.5f * (maxY - minY);
			const float hz = 0.5f * (maxZ - minZ);
			pedSphere[3] = sqrtf(hx * hx + hy * hy + hz * hz) + 1.5f;
			headPos[0]   = topX;
			headPos[1]   = topY;
			headPos[2]   = topZ;
			headOffsetZ  = 0.25f;
		}
	}

	const uint32_t boneOffset = m_totalBones;
	const size_t drawStart = m_draws.size();
	const rw::RpMesh *rwMeshes = rw::FirstMesh(atomic->geometry->mesh);
	if ((*reinterpret_cast<const uint32_t *>(gta::kRwD3D9DirtyRsCount) |
	     *reinterpret_cast<const uint32_t *>(gta::kRwD3D9DirtyTssCount)) != 0u) {
		reinterpret_cast<void(__cdecl *)()>(gta::kRwD3D9RenderStateFlush)();
	}
	const auto &rs = dev->SnapshotRetainedRenderStates();
	const uint32_t geomFlags = atomic->geometry->flags;
	const bool modMatCol = (geomFlags & rw::kRpGeomModulateMatCol) != 0;
	const bool hasPrelit = (geomFlags & rw::kRpGeomPrelit) != 0;

	// Sample live RenderWare pAmbient & pDirect set by CPed::SetupLighting() (runs inside TryCaptureSkinnedSeh's
	// __try/__except boundary — zero VirtualQuery syscalls per ped).
	float ambRgb[3] = { 0.45f, 0.45f, 0.45f };
	float sunRgb[3] = { 0.0f,  0.0f,  0.0f  };
	float sunDir[3] = { 0.0f,  0.0f, -1.0f  };
	const rw::RpLight *pAmb = *reinterpret_cast<const rw::RpLight *const *>(gta::kLightAmbient);
	const rw::RpLight *pDir = *reinterpret_cast<const rw::RpLight *const *>(gta::kLightDirect);
	if (pAmb && reinterpret_cast<uintptr_t>(pAmb) >= 0x10000u) {
		if (pAmb->object.object.flags & rw::kRpLightAtomicsFlag) {
			ambRgb[0] = pAmb->color.r;
			ambRgb[1] = pAmb->color.g;
			ambRgb[2] = pAmb->color.b;
		} else {
			ambRgb[0] = ambRgb[1] = ambRgb[2] = 0.0f;
		}
	}
	if (pDir && reinterpret_cast<uintptr_t>(pDir) >= 0x10000u &&
	    (pDir->object.object.flags & rw::kRpLightAtomicsFlag)) {
		sunRgb[0] = pDir->color.r;
		sunRgb[1] = pDir->color.g;
		sunRgb[2] = pDir->color.b;
		if (pDir->object.object.parent) {
			auto *lFr = static_cast<rw::RwFrame *>(pDir->object.object.parent);
			const rw::RwMatrix *lLtm = ((lFr->object.privateFlags & 0x03u) == 0u) ? &lFr->ltm : fnGetLtm(lFr);
			if (lLtm) {
				sunDir[0] = lLtm->at.x;
				sunDir[1] = lLtm->at.y;
				sunDir[2] = lLtm->at.z;
			}
		}
	}

	for (uint16_t m = 0; m < atomic->geometry->mesh->numMeshes; ++m) {
		const auto &cs = cg->submeshes[m];
		if (cs.indexCount == 0) continue;
		const rw::RpMaterial *mat = rwMeshes[m].material;
		const rw::RwRGBA mCol = (mat && modMatCol) ? mat->color : rw::RwRGBA{ 255, 255, 255, 255 };
		if (modMatCol && mCol.a == 0) continue;

		bool texHasAlpha = false, swapped = false;
		const bool hasSkinUv = (atomic->geometry->flags & (rw::kRpGeomTextured | rw::kRpGeomTextured2)) != 0;
		const rw::RwTexture *skinTex = (hasSkinUv && mat) ? mat->texture : nullptr;
		mc::gfx::D11Texture9 *pTex = skinTex ? ExtractSkinTex(dev, skinTex, texHasAlpha, swapped) : nullptr;
		if ((skinTex && (!pTex || !pTex->Srv())) || (swapped && dev->HasCustomPixelShaderBound())) {
			m_draws.resize(drawStart);
			m_snapMats.resize(srcMatOff);
			return false;
		}

		const float ambS  = (mat && mat->surfaceProps.ambient > 0.0f) ? mat->surfaceProps.ambient : 1.0f;
		const float diffS = (mat && mat->surfaceProps.diffuse > 0.0f) ? mat->surfaceProps.diffuse : 1.0f;

		mc::gfx::SkinnedDrawSubmit sd{};
		memcpy(sd.boundSphere, pedSphere, 16);
		sd.indexStart     = cs.indexStart;
		sd.indexCount     = cs.indexCount;
		sd.baseVertex     = cg->baseVertex;
		sd.boneOffset     = boneOffset;
		sd.prevBoneOffset = boneOffset;
		sd.matColor   = static_cast<uint32_t>(mCol.r) | (static_cast<uint32_t>(mCol.g) << 8u) |
		                (static_cast<uint32_t>(mCol.b) << 16u) | (static_cast<uint32_t>(mCol.a) << 24u);
		sd.ambientRgb[0]  = ambRgb[0] * ambS;
		sd.ambientRgb[1]  = ambRgb[1] * ambS;
		sd.ambientRgb[2]  = ambRgb[2] * ambS;
		sd.sunColorRgb[0] = sunRgb[0] * diffS;
		sd.sunColorRgb[1] = sunRgb[1] * diffS;
		sd.sunColorRgb[2] = sunRgb[2] * diffS;
		sd.sunDir[0]      = sunDir[0];
		sd.sunDir[1]      = sunDir[1];
		sd.sunDir[2]      = sunDir[2];
		const bool isTranslucent = texHasAlpha || cs.hasVertexAlpha || (mCol.a < 255u);
		const bool rwAlphaTest   = isTranslucent && rs.alphaFuncActive;
		uint32_t flags = 0;
		if (pTex) flags |= 1u;
		if (cg->hasNormals && (geomFlags & rw::kRpGeomLight)) flags |= 4u;
		if (rwAlphaTest) flags |= 8u;
		if (rs.fogEnable) flags |= 16u;
		if (hasPrelit) flags |= 32u;
		sd.flags      = flags;
		sd.alphaRef   = rs.alphaRefF;
		sd.alphaBlend = (!rs.zWrite || isTranslucent) ? 1u : 0u;
		sd.zWrite     = (!rs.zWrite || (mCol.a < 255u && rs.alphaRef == 0u)) ? 0u : 1u;
		sd.cullMode   = (rs.cullMode <= D3DCULL_NONE) ? 1u : ((rs.cullMode == D3DCULL_CW) ? 2u : 0u);
		if (pTex) {
			dev->RetainTextureInCmd(pTex);
			sd.srcTex       = pTex->D3DTex();
			sd.srcSrv       = pTex->Srv();
			sd.texKey       = pTex->UniqueId();
			sd.texRev       = pTex->ContentRevision();
			sd.texValidMips = static_cast<uint8_t>(pTex->ValidMipCount());
		}
		m_draws.push_back(sd);
	}

	if (m_draws.size() == drawStart) {
		m_snapMats.resize(srcMatOff);
		return true;
	}

	const uint32_t drawCnt = static_cast<uint32_t>(m_draws.size() - drawStart);
	const uint64_t curFid = dev->CurrentFrameId();
	static uint64_t s_plRootFid = 0u;
	static const void *s_plRoot = nullptr;
	if (s_plRootFid != curFid) {
		s_plRootFid = curFid;
		s_plRoot    = nullptr;
		const auto *pPlayer = *reinterpret_cast<const uint8_t *const *>(0x00B6F5F0u);
		if (pPlayer && reinterpret_cast<uintptr_t>(pPlayer) >= 0x10000u) {
			const auto *rwObj = *reinterpret_cast<const rw::RwObject *const *>(pPlayer + 0x18u);
			if (rwObj && reinterpret_cast<uintptr_t>(rwObj) >= 0x10000u &&
			    rwObj->parent && reinterpret_cast<uintptr_t>(rwObj->parent) >= 0x10000u) {
				const auto *plFr = static_cast<const rw::RwFrame *>(rwObj->parent);
				s_plRoot = (plFr->root && reinterpret_cast<uintptr_t>(plFr->root) >= 0x10000u)
					? static_cast<const void *>(plFr->root) : static_cast<const void *>(plFr);
			}
		}
	}
	const void *atmRoot = nullptr;
	if (atomic->object.object.parent) {
		const auto *atmFr2 = static_cast<const rw::RwFrame *>(atomic->object.object.parent);
		atmRoot = (atmFr2->root && reinterpret_cast<uintptr_t>(atmFr2->root) >= 0x10000u)
			? static_cast<const void *>(atmFr2->root) : static_cast<const void *>(atmFr2);
	}
	const bool isLocalPlayer = (s_plRoot && atmRoot == s_plRoot);
	if (isLocalPlayer) {
		const auto *pPlayer = *reinterpret_cast<const uint8_t *const *>(0x00B6F5F0u);
		const void *clump = pPlayer ? *reinterpret_cast<const void *const *>(pPlayer + 0x18u) : nullptr;
		if (RegisterLocalPedSkeleton(clump, hier, static_cast<const rw::RwFrame *>(atomic->object.object.parent),
		                             cg->invBind.data(), nBones, localSpace, noMats, curFid))
			for (size_t di = drawStart; di < m_draws.size(); ++di) m_draws[di].flags |= 0x00100000u;
	}
	m_jobs.push_back({ cg->invBind.data(), reinterpret_cast<uintptr_t>(atomic), srcMatOff, nBones,
	                   boneOffset, static_cast<uint32_t>(drawStart), drawCnt, *atmLtm, localSpace, isLocalPlayer });
	m_totalBones += nBones;
	if (IsSubTickInterpActive()) {
		float pedDispPad = 0.0f;
		const uint32_t pedMotionId = MotionTracker::Instance().TrackAtomic(atomic, dev->CurrentFrameId(), pedDispPad, false, atmLtm);
		if (pedMotionId != 0u) RecordRenderedPedMotion(pedSphere, pedMotionId);
		if (!isLocalPlayer && pedMotionId != 0u && IsLocalVehOccupantRoot(static_cast<const rw::RwFrame *>(atmRoot)))
			for (size_t di = drawStart; di < m_draws.size(); ++di) { m_draws[di].motionId = pedMotionId; m_draws[di].boundSphere[3] += 6.0f; }
		World2DAnchorCollector::Instance().RecordPedAnchor(headPos, headOffsetZ, pedMotionId);
	}
	return true;
}

void PedSkinBatcher::SolveBoneJobsRange(uint32_t begin, uint32_t end, void *ctx)
{
	auto *self = static_cast<PedSkinBatcher *>(ctx);
	const bool doSubTick = self->m_solveSubTick;
	for (uint32_t j = begin; j < end; ++j) {
		const BoneJob &job = self->m_jobs[j];
		const rw::RwMatrix *invBind = job.invBind;
		BonePose *currPoses = doSubTick ? (self->m_posesBuf[self->m_solvePoseBuf].data() + self->m_solvePoseBase + job.dstBoneOffset) : nullptr;
		const BoneJobOut &inOut = self->m_jobOut[j];
		const bool computeDelta = doSubTick && (inOut.deltaBoneOff != 0xFFFFFFFFu) && inOut.prevSnap && inOut.prevPoses;
		bool anyMoved = false;
		float maxBd2 = 0.0f;

		for (uint32_t b = 0; b < job.boneCount; ++b) {
			const rw::RwMatrix &srcMat = self->m_snapMats[job.srcMatOffset + b];
			rw::RwMatrix tmp{}, worldM{};
			MulRwMatrixSse2(invBind[b], srcMat, tmp);
			if (job.localSpace)
				MulRwMatrixSse2(tmp, job.atomicLtm, worldM);
			else
				worldM = tmp;
			StoreBoneTransposed3x4(worldM, &self->m_solveBonesDst[(job.dstBoneOffset + b) * 12u]);

			if (currPoses) {
				rw::RwMatrix nodeWorld{};
				if (job.localSpace)
					MulRwMatrixSse2(srcMat, job.atomicLtm, nodeWorld);
				else
					nodeWorld = srcMat;
				BonePose &curr = currPoses[b];
				ExtractNodePoseSk(nodeWorld, curr.pos, curr.quat, curr.flipped);

				if (computeDelta) {
					float *dst = self->m_solveBonesDst + static_cast<size_t>(inOut.deltaBoneOff + b) * 12u;
					const BonePose &prev = inOut.prevPoses[b];
					const bool aimLock = job.isLocalPlayer && self->m_solveLocalAiming;
					const float ndx = aimLock ? (inOut.prevSnap->rootPos[0] - job.atomicLtm.pos.x) : (prev.pos[0] - curr.pos[0]);
					const float ndy = aimLock ? (inOut.prevSnap->rootPos[1] - job.atomicLtm.pos.y) : (prev.pos[1] - curr.pos[1]);
					const float ndz = aimLock ? (inOut.prevSnap->rootPos[2] - job.atomicLtm.pos.z) : (prev.pos[2] - curr.pos[2]);
					const float bd2 = ndx * ndx + ndy * ndy + ndz * ndz;
					float backQ[4];
					if (aimLock) {
						backQ[0] = 0.0f; backQ[1] = 0.0f; backQ[2] = 0.0f; backQ[3] = 1.0f;
					} else {
						QuatMulConjBSk(prev.quat, curr.quat, backQ);
					}
					if (prev.flipped == curr.flipped && bd2 <= self->m_solveMaxDistSq && backQ[3] >= 0.258f &&
					    (bd2 > 1e-8f || backQ[3] < 0.9999995f)) {
						dst[0] = curr.pos[0]; dst[1] = curr.pos[1]; dst[2] = curr.pos[2]; dst[3] = 0.0f;
						dst[4] = ndx;         dst[5] = ndy;         dst[6] = ndz;         dst[7] = 0.0f;
						dst[8] = backQ[0];    dst[9] = backQ[1];    dst[10] = backQ[2];   dst[11] = backQ[3];
						anyMoved = true;
						if (bd2 > maxBd2) maxBd2 = bd2;
					} else {
						dst[0] = 0.0f; dst[1] = 0.0f; dst[2]  = 0.0f; dst[3]  = 0.0f;
						dst[4] = 0.0f; dst[5] = 0.0f; dst[6]  = 0.0f; dst[7]  = 0.0f;
						dst[8] = 0.0f; dst[9] = 0.0f; dst[10] = 0.0f; dst[11] = 1.0f;
					}
				}
			}
		}

		if (doSubTick) {
			self->m_jobOut[j].anyMoved = anyMoved;
			self->m_jobOut[j].dispPad  = anyMoved ? sqrtf(maxBd2) : 0.0f;
		}
	}
}

void PedSkinBatcher::Flush(mc::gfx::ProxyD3D11Device9 *dev)
{
	if (!dev || m_draws.empty() || m_jobs.empty() || m_totalBones == 0) {
		ResetFrame();
		return;
	}

	const uint32_t nJobs = static_cast<uint32_t>(m_jobs.size());
	const bool subTick = IsSubTickInterpActive();
	const bool localAiming = subTick && mc::input::Camera1000Hz::Instance().IsSimAimingYawLocked();
	m_solveSubTick     = subTick;
	m_solveLocalAiming = localAiming;
	m_solveMaxDistSq   = subTick ? MotionTracker::Instance().FrameMaxDistSq() : 144.0f;
	uint32_t totalBonesUploaded = m_totalBones;

	uint32_t boneArenaOff = UINT32_MAX;
	auto acquireBoneDst = [&](uint32_t bones) -> float * {
		if (float *p = dev->AllocRetainedSkinnedBones(bones * 3u, boneArenaOff))
			return p;
		m_boneFloat4s.resize(static_cast<size_t>(bones) * 12u);
		return m_boneFloat4s.data();
	};

	if (subTick) {
		const uint64_t curFrame = dev->CurrentFrameId();
		const uint32_t maxBones = mc::gfx::RetainedGpuRenderer::kMaxBoneFloat4s / 3u;
		const uint8_t curBuf = static_cast<uint8_t>(curFrame & 1u);
		if (m_posesFrameId[curBuf] != curFrame) {
			m_posesBuf[curBuf].clear();
			m_posesFrameId[curBuf] = curFrame;
		}
		const uint32_t batchPoseBase = static_cast<uint32_t>(m_posesBuf[curBuf].size());
		m_posesBuf[curBuf].resize(batchPoseBase + m_totalBones);
		m_solvePoseBuf  = curBuf;
		m_solvePoseBase = batchPoseBase;
		m_jobOut.resize(nJobs);
		// Pre-resolve map entries & assign disjoint delta slots BEFORE ParallelFor (zero map mutation on workers!).
		for (uint32_t j = 0; j < nJobs; ++j) {
			const BoneJob &job = m_jobs[j];
			PrevBoneSnap &snap = m_prevBones[job.atomicKey];
			BoneJobOut &jo = m_jobOut[j];
			jo.mutSnap      = &snap;
			jo.prevSnap     = nullptr;
			jo.prevPoses    = nullptr;
			jo.deltaBoneOff = 0xFFFFFFFFu;
			jo.dispPad      = 0.0f;
			jo.anyMoved     = false;

			const uint8_t pb = snap.poseBuf & 1u;
			if (snap.frameId + 1u == curFrame && snap.boneCount == job.boneCount &&
			    pb != curBuf && m_posesFrameId[pb] == snap.frameId &&
			    snap.poseOff + snap.boneCount <= m_posesBuf[pb].size() &&
			    totalBonesUploaded + job.boneCount <= maxBones) {
				const float rdx = snap.rootPos[0] - job.atomicLtm.pos.x;
				const float rdy = snap.rootPos[1] - job.atomicLtm.pos.y;
				const float rdz = snap.rootPos[2] - job.atomicLtm.pos.z;
				if (rdx * rdx + rdy * rdy + rdz * rdz <= m_solveMaxDistSq) {
					jo.prevSnap     = &snap;
					jo.prevPoses    = m_posesBuf[pb].data() + snap.poseOff;
					jo.deltaBoneOff = totalBonesUploaded;
					totalBonesUploaded += job.boneCount;
				}
			}
		}
		m_solveBonesDst = acquireBoneDst(totalBonesUploaded);
		JobSystem::Instance().ParallelFor(nJobs, 12u, &SolveBoneJobsRange, this);

		for (uint32_t j = 0; j < nJobs; ++j) {
			const BoneJob &job = m_jobs[j];
			const BoneJobOut &jo = m_jobOut[j];
			const uint32_t prevOff = (jo.anyMoved && jo.deltaBoneOff != 0xFFFFFFFFu)
				? jo.deltaBoneOff : job.dstBoneOffset;
			for (uint32_t di = 0; di < job.drawCount; ++di) {
				auto &d = m_draws[job.drawStart + di];
				d.prevBoneOffset  = prevOff;
				d.boundSphere[3] += jo.dispPad;
				if (job.isLocalPlayer && localAiming)
					d.flags |= 65536u;
			}
			PrevBoneSnap &snap = *jo.mutSnap;
			snap.frameId    = curFrame;
			snap.boneCount  = job.boneCount;
			snap.poseOff    = batchPoseBase + job.dstBoneOffset;
			snap.poseBuf    = curBuf;
			snap.rootPos[0] = job.atomicLtm.pos.x;
			snap.rootPos[1] = job.atomicLtm.pos.y;
			snap.rootPos[2] = job.atomicLtm.pos.z;
		}
		if ((curFrame & 0xFFu) == 0u) {
			for (auto it = m_prevBones.begin(); it != m_prevBones.end(); ) {
				if (curFrame > it->second.frameId + 64u) it = m_prevBones.erase(it);
				else ++it;
			}
		}
	} else {
		m_solveBonesDst = acquireBoneDst(m_totalBones);
		JobSystem::Instance().ParallelFor(nJobs, 12u, &SolveBoneJobsRange, this);
	}

	size_t patchJobStart = m_framePatchJobs.size();
	if (subTick) {
		const uint64_t curFrame = dev->CurrentFrameId();
		if (m_framePatchId != curFrame) {
			m_framePatchJobs.clear();
			m_frameDeltas.clear();
			m_framePatchId = curFrame;
		}
		patchJobStart = m_framePatchJobs.size();
		for (uint32_t j = 0; j < nJobs; ++j) {
			const BoneJob &job = m_jobs[j];
			const BoneJobOut &jo = m_jobOut[j];
			if (jo.anyMoved && jo.deltaBoneOff != 0xFFFFFFFFu) {
				const uint32_t dataOff = static_cast<uint32_t>(m_frameDeltas.size());
				const size_t nFloats = static_cast<size_t>(job.boneCount) * 12u;
				const float *src = m_solveBonesDst + static_cast<size_t>(jo.deltaBoneOff) * 12u;
				m_frameDeltas.resize(dataOff + nFloats);
				memcpy(m_frameDeltas.data() + dataOff, src, nFloats * sizeof(float));
				m_framePatchJobs.push_back({ job.atomicKey, UINT32_MAX, jo.deltaBoneOff, job.boneCount, dataOff, job.isLocalPlayer });
			} else if (jo.mutSnap) {
				for (auto &pd : jo.mutSnap->prevDeltas) pd.hasPrev = 0u;
			}
		}
	}

	mc::gfx::RetainedFrameEnv env{};
	dev->FillRetainedFrameEnv(env);
	const uint32_t sliceIdx = (boneArenaOff != UINT32_MAX)
		? dev->SubmitRetainedSkinnedBatchPrealloc(env, m_draws.data(), static_cast<uint32_t>(m_draws.size()),
		                                          boneArenaOff, totalBonesUploaded * 3u)
		: dev->SubmitRetainedSkinnedBatch(env, m_draws.data(), static_cast<uint32_t>(m_draws.size()),
		                                  m_solveBonesDst, totalBonesUploaded * 3u);
	m_solveBonesDst = nullptr;
	if (subTick) {
		if (sliceIdx != UINT32_MAX) {
			for (size_t k = patchJobStart; k < m_framePatchJobs.size(); ++k)
				m_framePatchJobs[k].sliceIdx = sliceIdx;
		} else {
			m_framePatchJobs.resize(patchJobStart);
		}
	}
	ResetFrame();
}

void PedSkinBatcher::ClearLocalPedExitCarry(mc::gfx::ProxyD3D11Device9 *dev)
{
	if (!dev || m_framePatchId != dev->CurrentFrameId() || m_framePatchJobs.empty()) return;
	for (const auto &pj : m_framePatchJobs) {
		if (!pj.isLocalPlayer) continue;
		auto it = m_prevBones.find(pj.atomicKey);
		if (it != m_prevBones.end()) {
			for (auto &pd : it->second.prevDeltas) pd.hasPrev = 0u;
		}
		float *raw = m_frameDeltas.data() + pj.deltaDataOff;
		for (uint32_t b = 0; b < pj.boneCount; ++b) {
			float *dst = raw + static_cast<size_t>(b) * 12u;
			dst[4] = dst[5] = dst[6] = 0.0f;
			dst[8] = dst[9] = dst[10] = 0.0f; dst[11] = 1.0f;
		}
		dev->PatchSubmittedSkinnedDeltas(pj.sliceIdx, pj.deltaBoneOff * 3u, raw, pj.boneCount * 3u);
	}
}

void PedSkinBatcher::PatchHandoffUPrev(mc::gfx::ProxyD3D11Device9 *dev, float uPrev)
{
	if (!dev || m_framePatchId != dev->CurrentFrameId() || m_framePatchJobs.empty())
		return;
	const bool spikeClear = (uPrev < 0.0f);
	const float effU = spikeClear ? 0.0f : ((uPrev > 0.98f) ? 0.98f : uPrev);
	const bool applyCarry = (effU > 1e-4f);
	for (const auto &pj : m_framePatchJobs) {
		auto it = m_prevBones.find(pj.atomicKey);
		if (it == m_prevBones.end() || it->second.boneCount != pj.boneCount)
			continue;
		PrevBoneSnap &snap = it->second;
		if (snap.prevDeltas.size() != pj.boneCount)
			snap.prevDeltas.assign(pj.boneCount, BonePrevDelta{});
		float *raw = m_frameDeltas.data() + pj.deltaDataOff;
		bool jobPatched = false;
		for (uint32_t b = 0; b < pj.boneCount; ++b) {
			float *dst = raw + static_cast<size_t>(b) * 12u;
			BonePrevDelta &pd = snap.prevDeltas[b];
			const float bd2 = dst[4] * dst[4] + dst[5] * dst[5] + dst[6] * dst[6];
			const bool boneMoved = (bd2 > 1e-12f || dst[11] < 0.9999999f);
			if (boneMoved) {
				if (pd.hasPrev && applyCarry) {
					dst[4] += effU * pd.negDelta[0]; dst[5] += effU * pd.negDelta[1]; dst[6] += effU * pd.negDelta[2];
					float qc[4] = { pd.backQuat[0] * effU, pd.backQuat[1] * effU, pd.backQuat[2] * effU, (1.0f - effU) + pd.backQuat[3] * effU };
					const float qn = sqrtf(qc[0] * qc[0] + qc[1] * qc[1] + qc[2] * qc[2] + qc[3] * qc[3]);
					if (qn > 1e-6f) { const float inv = 1.0f / qn; qc[0] *= inv; qc[1] *= inv; qc[2] *= inv; qc[3] *= inv; }
					else            { qc[0] = qc[1] = qc[2] = 0.0f; qc[3] = 1.0f; }
					float rawQ[4] = { dst[8], dst[9], dst[10], dst[11] };
					QuatMulSk(qc, rawQ, dst + 8);
					jobPatched = true;
				}
				pd.negDelta[0] = dst[4]; pd.negDelta[1] = dst[5]; pd.negDelta[2] = dst[6];
				memcpy(pd.backQuat, dst + 8, 16);
				pd.hasPrev = spikeClear ? 0u : 1u;
			} else {
				pd.hasPrev = 0u;
			}
		}
		if (jobPatched)
			dev->PatchSubmittedSkinnedDeltas(pj.sliceIdx, pj.deltaBoneOff * 3u, raw, pj.boneCount * 3u);
	}
	m_framePatchJobs.clear();
	m_frameDeltas.clear();
}

} // namespace mc::retained
