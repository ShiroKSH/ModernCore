// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "tex_array_pool.h"
#include "../core/debug_session.h"
#include "../core/log.h"
#include "../core/render_debug.h"

#include <algorithm>

namespace mc::gfx {

void TexArrayPool::Init(ID3D11Device *dev, ID3D11DeviceContext *ctx, bool compact)
{
	m_dev     = dev;
	m_ctx     = ctx;
	m_compact = compact;
}

void TexArrayPool::Shutdown()
{
	for (auto &b : m_buckets) {
		if (b.srv) { b.srv->Release(); b.srv = nullptr; }
		if (b.tex) { b.tex->Release(); b.tex = nullptr; }
	}
	m_buckets.clear();
	m_entrySlots.clear();
	m_entryUsed = m_entryTombs = 0;
	m_lastKey = 0; m_lastHandle = {};
	m_dev = nullptr;
	m_ctx = nullptr;
}

void TexArrayPool::BeginFrame()
{
	m_framePromotions = 0;
	m_frameGrows      = 0;
	++m_frameNum;
}

void TexArrayPool::TrimUnused()
{
	m_entrySlots.clear();
	m_entryUsed = m_entryTombs = 0;
	m_lastKey = 0; m_lastHandle = {};
	for (auto &b : m_buckets) {
		if (b.srv) { b.srv->Release(); b.srv = nullptr; }
		if (b.tex) { b.tex->Release(); b.tex = nullptr; }
	}
	m_buckets.clear();
	// Switch permanently to compact bucket sizing and keep the 1-grow/frame budget active
	// so VA Guard never triggers an immediate multi-bucket 32-bit VA spike on iGPUs.
	m_compact  = true;
	m_frameNum = 5u;
	++m_epoch;
	if (mc::IsRenderDebugRecording()) {
		LARGE_INTEGER q{}; QueryPerformanceCounter(&q);
		mc::RenderDebugRecordPoolEvent({ q.QuadPart, 0u, m_epoch, 0u, 0u, 5u });
	}
}

bool TexArrayPool::IsBucketable(const D3D11_TEXTURE2D_DESC &d)
{
	if (d.ArraySize != 1u || d.SampleDesc.Count != 1u)
		return false;
	// Render targets and dynamic textures change frequently -> route to direct SRV fallback bucket.
	if ((d.BindFlags & D3D11_BIND_RENDER_TARGET) != 0 || d.Usage == D3D11_USAGE_DYNAMIC)
		return false;
	if (d.Width < 4u || d.Height < 4u || d.Width > 1024u || d.Height > 1024u)
		return false;
	const bool isPow2 = ((d.Width & (d.Width - 1u)) == 0) && ((d.Height & (d.Height - 1u)) == 0);
	switch (d.Format) {
	case DXGI_FORMAT_BC1_UNORM:
	case DXGI_FORMAT_BC2_UNORM:
	case DXGI_FORMAT_BC3_UNORM:
		// Allow all 4px-aligned BC sizes up to 1024x1024 (including 8x32 and custom 768x768 server textures).
		return (d.Width & 3u) == 0u && (d.Height & 3u) == 0u;
	case DXGI_FORMAT_B8G8R8A8_UNORM:
	case DXGI_FORMAT_R8G8B8A8_UNORM:
		// Keep uncompressed >512x512 textures in direct SRV fallback to avoid >100 MB 32-bit VA array spikes.
		return isPow2 && d.Width >= 16u && d.Height >= 16u && d.Width <= 512u && d.Height <= 512u;
	default:
		return false;
	}
}

bool TexArrayPool::AllocBucket(Bucket &b)
{
	if (!m_dev || !m_ctx)
		return false;
	const bool isBC = (b.key.fmt == DXGI_FORMAT_BC1_UNORM || b.key.fmt == DXGI_FORMAT_BC2_UNORM ||
	                   b.key.fmt == DXGI_FORMAT_BC3_UNORM);
	// Fixed-capacity sibling buckets: NEVER reallocate or copy 512-1024 slices mid-frame (eliminates 60-3100ms
	// AMD/iGPU WDDM VRAM defrag stalls caused by 2048..8192 CopySubresourceRegion calls in a single frame).
	uint32_t cap = 16u;
	if (isBC) {
		const bool isBc1 = (b.key.fmt == DXGI_FORMAT_BC1_UNORM);
		if (b.key.w <= 128u && b.key.h <= 128u)      cap = m_compact ? 256u : 512u;
		else if (b.key.w <= 256u && b.key.h <= 256u) cap = m_compact ? 128u : 256u;
		else if (b.key.w <= 512u && b.key.h <= 512u) cap = m_compact ? 32u  : (isBc1 ? 128u : 64u);
		else                                         cap = (!m_compact && isBc1) ? 32u : 16u;
	} else {
		cap = (b.key.w <= 256u && b.key.h <= 256u) ? (m_compact ? 32u : 64u) : 16u;
	}

	LARGE_INTEGER t0{}, t1{}, fq{};
	QueryPerformanceCounter(&t0);

	D3D11_TEXTURE2D_DESC td{};
	td.Width      = b.key.w;
	td.Height     = b.key.h;
	td.MipLevels  = b.key.mips;
	td.ArraySize  = cap;
	td.Format     = b.key.fmt;
	td.SampleDesc = { 1, 0 };
	td.Usage      = D3D11_USAGE_DEFAULT;
	td.BindFlags  = D3D11_BIND_SHADER_RESOURCE;

	ID3D11Texture2D *newTex = nullptr;
	if (FAILED(m_dev->CreateTexture2D(&td, nullptr, &newTex)) || !newTex)
		return false;

	D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
	sd.Format                         = b.key.fmt;
	sd.ViewDimension                  = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
	sd.Texture2DArray.MostDetailedMip = 0;
	sd.Texture2DArray.MipLevels       = b.key.mips;
	sd.Texture2DArray.FirstArraySlice = 0;
	sd.Texture2DArray.ArraySize       = cap;

	ID3D11ShaderResourceView *newSrv = nullptr;
	if (FAILED(m_dev->CreateShaderResourceView(newTex, &sd, &newSrv)) || !newSrv) {
		newTex->Release();
		return false;
	}

	b.tex      = newTex;
	b.srv      = newSrv;
	b.capacity = cap;
	if (mc::IsRenderDebugRecording()) {
		LARGE_INTEGER q{}; QueryPerformanceCounter(&q);
		mc::RenderDebugRecordPoolEvent({ q.QuadPart, 0u, b.key.w, b.key.h, cap, 1u });
	}
	QueryPerformanceCounter(&t1);
	QueryPerformanceFrequency(&fq);
	if (fq.QuadPart > 0) {
		const float ms = static_cast<float>(static_cast<double>(t1.QuadPart - t0.QuadPart) * 1000.0 /
		                                    static_cast<double>(fq.QuadPart));
		if (ms >= 3.0f) {
			LogInfo("TexArrayPool::AllocBucket: %ux%u mips=%u fmt=%u cap=%u took %.1fms",
			        b.key.w, b.key.h, b.key.mips, static_cast<unsigned>(b.key.fmt), cap, ms);
		}
	}
	return true;
}

void TexArrayPool::CopyMipsToSlice(const Bucket &b, uint16_t slice, ID3D11Texture2D *srcTex)
{
	if (!b.tex || !srcTex || !m_ctx)
		return;
	for (uint32_t mip = 0; mip < b.key.mips; ++mip) {
		const UINT dstSub = D3D11CalcSubresource(mip, slice, b.key.mips);
		m_ctx->CopySubresourceRegion(b.tex, dstSub, 0, 0, 0, srcTex, mip, nullptr);
	}
}

TexArrayPool::EntrySlot *TexArrayPool::FindSlot(uint64_t key)
{
	if (m_entrySlots.empty()) return nullptr;
	const size_t mask = m_entrySlots.size() - 1u;
	size_t idx = HashKey(key) & mask;
	for (;;) {
		EntrySlot &s = m_entrySlots[idx];
		if (s.state == 0u) return nullptr;
		if (s.state == 1u && s.key == key) return &s;
		idx = (idx + 1u) & mask;
	}
}

void TexArrayPool::RehashEntries(size_t newCap)
{
	std::vector<EntrySlot> next(newCap);
	const size_t mask = newCap - 1u;
	for (const auto &s : m_entrySlots) {
		if (s.state != 1u) continue;
		size_t idx = HashKey(s.key) & mask;
		while (next[idx].state == 1u) idx = (idx + 1u) & mask;
		next[idx] = s;
	}
	m_entrySlots.swap(next);
	m_entryTombs = 0u;
}

void TexArrayPool::InsertEntry(uint64_t key, const Entry &e)
{
	if (m_entrySlots.empty()) {
		m_entrySlots.resize(1024u);
	} else if ((m_entryUsed + m_entryTombs + 1u) * 2u >= m_entrySlots.size()) {
		size_t nc = 1024u;
		const size_t minCap = static_cast<size_t>(m_entryUsed + 1u) * 3u;
		while (nc < minCap) nc <<= 1u;
		RehashEntries(nc);
	}
	const size_t mask = m_entrySlots.size() - 1u;
	size_t idx = HashKey(key) & mask, firstTomb = SIZE_MAX;
	for (;;) {
		EntrySlot &s = m_entrySlots[idx];
		if (s.state == 0u) {
			EntrySlot &dst = (firstTomb != SIZE_MAX) ? m_entrySlots[firstTomb] : s;
			if (firstTomb != SIZE_MAX) --m_entryTombs;
			dst.key = key; dst.val = e; dst.state = 1u;
			++m_entryUsed;
			return;
		}
		if (s.state == 1u && s.key == key) { s.val = e; return; }
		if (s.state == 2u && firstTomb == SIZE_MAX) firstTomb = idx;
		idx = (idx + 1u) & mask;
	}
}

void TexArrayPool::EraseSlot(EntrySlot *s)
{
	if (!s || s->state != 1u) return;
	if (s->key == m_lastKey) { m_lastKey = 0; m_lastHandle = {}; }
	s->state = 2u;
	--m_entryUsed;
	++m_entryTombs;
}

TexArrayHandle TexArrayPool::ResolveOrUpload(ID3D11Texture2D *srcTex, uint64_t uniqueKey, uint32_t contentRev, uint32_t validMips)
{
	if (!srcTex || !m_dev || !m_ctx)
		return {};

	// 1-entry MRU fast-path: consecutive submeshes of the same building/ped/car share the same texture.
	if (uniqueKey != 0u && uniqueKey == m_lastKey && contentRev == m_lastRev && validMips == m_lastValidMips && m_lastHandle.Valid()) {
		mc::DebugSessionRecordTexPoolEvent(0u);
		return m_lastHandle;
	}

	// Fast path: flat open-addressing cache BEFORE srcTex->GetDesc(&td) (~0 pointer-chasing!).
	if (EntrySlot *slot = FindSlot(uniqueKey)) {
		Entry &ent = slot->val;
		if (ent.handle.Valid() && ent.handle.bucketId < m_buckets.size()) {
			const uint16_t cachedMips = ent.texMips;
			const uint16_t useMips = (validMips > 0u && validMips < cachedMips)
				? static_cast<uint16_t>(validMips)
				: cachedMips;
			if (m_buckets[ent.handle.bucketId].key.mips != useMips) {
				if (mc::IsRenderDebugRecording()) {
					LARGE_INTEGER q{}; QueryPerformanceCounter(&q);
					mc::RenderDebugRecordPoolEvent({ q.QuadPart, uniqueKey, m_buckets[ent.handle.bucketId].key.mips, useMips, 0u, 2u });
				}
				auto &oldB = m_buckets[ent.handle.bucketId];
				oldB.freeSlices.push_back(ent.handle.sliceIdx);
				if (oldB.used > 0u && oldB.freeSlices.size() >= oldB.used) oldB.emptySinceFrame = m_frameNum;
				EraseSlot(slot);
				++m_epoch;
				mc::DebugSessionRecordTexPoolEvent(3u);
			} else {
				if (ent.rev != contentRev) {
					if (mc::IsRenderDebugRecording()) {
						LARGE_INTEGER q{}; QueryPerformanceCounter(&q);
						mc::RenderDebugRecordPoolEvent({ q.QuadPart, uniqueKey, ent.rev, contentRev, 0u, 3u });
					}
					CopyMipsToSlice(m_buckets[ent.handle.bucketId], ent.handle.sliceIdx, srcTex);
					ent.rev = contentRev;
					mc::DebugSessionRecordTexPoolEvent(2u);
				} else {
					mc::DebugSessionRecordTexPoolEvent(0u);
				}
				m_lastKey = uniqueKey; m_lastRev = contentRev; m_lastValidMips = validMips; m_lastHandle = ent.handle;
				return ent.handle;
			}
		} else {
			return ent.handle;
		}
	}

	static constexpr uint32_t kMaxPromotionsPerFrame = 24u;
	static constexpr uint32_t kMaxGrowsPerFrame      = 1u;
	const bool enforceBudget = (m_frameNum > 4u);
	if (enforceBudget && m_framePromotions >= kMaxPromotionsPerFrame) {
		mc::DebugSessionRecordTexPoolEvent(5u);
		return {};
	}

	D3D11_TEXTURE2D_DESC td{};
	srcTex->GetDesc(&td);
	const uint16_t texMips = static_cast<uint16_t>(td.MipLevels);
	const uint16_t useMips = (validMips > 0u && validMips < td.MipLevels)
		? static_cast<uint16_t>(validMips)
		: texMips;

	if (!IsBucketable(td)) {
		InsertEntry(uniqueKey, { {}, contentRev, texMips, 0 });
		mc::DebugSessionRecordTexPoolEvent(6u);
		return {};
	}

	const BucketKey bk{ td.Format, static_cast<uint16_t>(td.Width),
	                    static_cast<uint16_t>(td.Height), useMips, 0 };

	uint16_t bucketId = TexArrayHandle::kInvalidBucket;
	for (size_t i = 0; i < m_buckets.size(); ++i) {
		if (m_buckets[i].key == bk && (!m_buckets[i].freeSlices.empty() || m_buckets[i].used < m_buckets[i].capacity)) {
			bucketId = static_cast<uint16_t>(i);
			break;
		}
	}
	if (bucketId == TexArrayHandle::kInvalidBucket) {
		const uint32_t maxBuckets = m_compact ? kMaxBucketsCompact : kMaxBuckets;
		if (enforceBudget && m_frameGrows >= kMaxGrowsPerFrame) {
			mc::DebugSessionRecordTexPoolEvent(5u);
			return {};
		}
		// Recycle an idle empty bucket (>=8 frames unused) before growing m_buckets or hitting the cap.
		uint16_t recycleIdx = TexArrayHandle::kInvalidBucket;
		for (size_t i = 0; i < m_buckets.size(); ++i) {
			const auto &cb = m_buckets[i];
			if (cb.emptySinceFrame != 0u && cb.used > 0u && cb.freeSlices.size() >= cb.used &&
			    m_frameNum >= cb.emptySinceFrame + 8u) {
				recycleIdx = static_cast<uint16_t>(i);
				break;
			}
		}
		if (recycleIdx != TexArrayHandle::kInvalidBucket) {
			Bucket &rb = m_buckets[recycleIdx];
			Bucket fresh{};
			fresh.key = bk;
			if (!AllocBucket(fresh)) {
				mc::DebugSessionRecordTexPoolEvent(7u);
				return {};
			}
			if (rb.srv) rb.srv->Release();
			if (rb.tex) rb.tex->Release();
			rb = std::move(fresh);
			++m_frameGrows;
			bucketId = recycleIdx;
		} else {
			if (m_buckets.size() >= maxBuckets) {
				mc::DebugSessionRecordTexPoolEvent(5u);
				return {};
			}
			Bucket nb{};
			nb.key = bk;
			if (!AllocBucket(nb)) {
				mc::DebugSessionRecordTexPoolEvent(7u);
				return {};
			}
			++m_frameGrows;
			bucketId = static_cast<uint16_t>(m_buckets.size());
			m_buckets.push_back(std::move(nb));
		}
	}

	Bucket &b = m_buckets[bucketId];
	b.emptySinceFrame = 0u;
	uint16_t slice = 0;
	if (!b.freeSlices.empty()) {
		slice = b.freeSlices.back();
		b.freeSlices.pop_back();
	} else {
		slice = static_cast<uint16_t>(b.used++);
	}

	CopyMipsToSlice(b, slice, srcTex);
	++m_framePromotions;
	mc::DebugSessionRecordTexPoolEvent(1u);
	const TexArrayHandle h{ bucketId, slice };
	InsertEntry(uniqueKey, { h, contentRev, texMips, 0 });
	return h;
}

void TexArrayPool::Evict(uint64_t uniqueKey)
{
	EntrySlot *slot = FindSlot(uniqueKey);
	if (!slot)
		return;
	if (slot->val.handle.Valid() && slot->val.handle.bucketId < m_buckets.size()) {
		auto &b = m_buckets[slot->val.handle.bucketId];
		b.freeSlices.push_back(slot->val.handle.sliceIdx);
		if (b.used > 0u && b.freeSlices.size() >= b.used) b.emptySinceFrame = m_frameNum;
	}
	EraseSlot(slot);
	++m_epoch;
	mc::DebugSessionRecordTexPoolEvent(4u);
	if (mc::IsRenderDebugRecording()) {
		LARGE_INTEGER q{}; QueryPerformanceCounter(&q);
		mc::RenderDebugRecordPoolEvent({ q.QuadPart, uniqueKey, m_epoch, 0u, 0u, 4u });
	}
}

ID3D11ShaderResourceView *TexArrayPool::BucketSrv(uint32_t bucketId) const
{
	return (bucketId < m_buckets.size()) ? m_buckets[bucketId].srv : nullptr;
}

uint32_t TexArrayPool::TotalSlicesUsed() const
{
	uint32_t total = 0;
	for (const auto &b : m_buckets)
		total += b.used - static_cast<uint32_t>(b.freeSlices.size());
	return total;
}

} // namespace mc::gfx
