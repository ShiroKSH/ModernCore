// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_cmd_stream.h"
#include "../core/log.h"

#include <algorithm>
#include <atomic>
#include <string.h>

namespace mc::gfx {

namespace {
std::atomic<bool> g_nvMapFaultTripped{ false };

bool TryMemcpySeh(void *dst, const void *src, size_t bytes, uintptr_t &outFaultAddr)
{
	outFaultAddr = 0u;
	__try {
		memcpy(dst, src, bytes);
		return true;
	} __except ((GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION)
	                ? (outFaultAddr = static_cast<uintptr_t>(GetExceptionInformation()->ExceptionRecord->ExceptionInformation[1]), EXCEPTION_EXECUTE_HANDLER)
	                : EXCEPTION_CONTINUE_SEARCH) {
		return false;
	}
}
} // namespace

bool NvMapFaultTripped()
{
	return g_nvMapFaultTripped.load(std::memory_order_relaxed);
}

bool SafeMapWriteBuf(ID3D11DeviceContext *ctx, ID3D11Buffer *buf, D3D11_MAP mt,
                     uint32_t dstOff, const void *src, size_t size, const char *site)
{
	if (!ctx || !buf || !src || size == 0u) return false;
	D3D11_MAPPED_SUBRESOURCE ms{};
	if (FAILED(ctx->Map(buf, 0, mt, 0, &ms))) return false;
	if (!ms.pData) { ctx->Unmap(buf, 0); return false; }
	uintptr_t faultAddr = 0u;
	const bool ok = TryMemcpySeh(static_cast<uint8_t *>(ms.pData) + dstOff, src, size, faultAddr);
	ctx->Unmap(buf, 0);
	if (ok) return true;
	D3D11_BUFFER_DESC bd{}; buf->GetDesc(&bd);
	static std::atomic<uint32_t> s_faultLogs{ 0u };
	if (s_faultLogs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
		LogWarn("NV_MAP_FAULT[%s]: mt=%u off=%u sz=%u cap=%u pData=%p fault=%p -> disabling DriverCL",
		        site ? site : "?", static_cast<unsigned>(mt), dstOff, static_cast<unsigned>(size),
		        bd.ByteWidth, ms.pData, reinterpret_cast<void *>(faultAddr));
	}
	g_nvMapFaultTripped.store(true, std::memory_order_relaxed);
	ctx->Flush();
	if (mt == D3D11_MAP_WRITE_DISCARD && static_cast<uint64_t>(dstOff) + size <= bd.ByteWidth) {
		D3D11_MAPPED_SUBRESOURCE ms2{};
		if (SUCCEEDED(ctx->Map(buf, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms2))) {
			bool ok2 = false;
			if (ms2.pData) ok2 = TryMemcpySeh(static_cast<uint8_t *>(ms2.pData) + dstOff, src, size, faultAddr);
			ctx->Unmap(buf, 0);
			return ok2;
		}
	}
	return false;
}

namespace {

constexpr uint32_t kMaxShadowBufBytes = 16u * 1024u * 1024u;
constexpr uint32_t kMaxFanTris        = 16384u;

D3D11_PRIMITIVE_TOPOLOGY MapTopology(D3DPRIMITIVETYPE pt)
{
	switch (pt) {
	case D3DPT_POINTLIST:     return D3D11_PRIMITIVE_TOPOLOGY_POINTLIST;
	case D3DPT_LINELIST:      return D3D11_PRIMITIVE_TOPOLOGY_LINELIST;
	case D3DPT_LINESTRIP:     return D3D11_PRIMITIVE_TOPOLOGY_LINESTRIP;
	case D3DPT_TRIANGLESTRIP: return D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP;
	default:                  return D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
	}
}

void MergeValidSpan(std::vector<BufValidSpan> &spans, uint32_t s, uint32_t e)
{
	if (e <= s) return;
	for (auto &sp : spans) {
		if (e >= sp.start && s <= sp.end) {
			if (s < sp.start) sp.start = s;
			if (e > sp.end)   sp.end   = e;
			// Collapse any newly touching/overlapping spans.
			for (size_t i = 0; i < spans.size(); ++i) {
				for (size_t j = i + 1; j < spans.size();) {
					if (spans[j].start <= spans[i].end && spans[j].end >= spans[i].start) {
						if (spans[j].start < spans[i].start) spans[i].start = spans[j].start;
						if (spans[j].end   > spans[i].end)   spans[i].end   = spans[j].end;
						spans.erase(spans.begin() + static_cast<ptrdiff_t>(j));
					} else {
						++j;
					}
				}
			}
			return;
		}
	}
	spans.push_back({ s, e });
}

void UpdateBufShadow(DynBufReplayInfo &info, uint32_t dstOff, const uint8_t *src, uint32_t size, bool isDiscard)
{
	if (isDiscard) {
		++info.gen;
		info.validSpans.clear();
		info.cachedSlices.clear();
	}
	if (!src || size == 0u) return;
	const uint64_t endOff = static_cast<uint64_t>(dstOff) + static_cast<uint64_t>(size);
	if (endOff > kMaxShadowBufBytes) return;
	if (info.shadowCpu.size() < endOff)
		info.shadowCpu.resize(static_cast<size_t>(endOff));
	memcpy(info.shadowCpu.data() + dstOff, src, size);
	MergeValidSpan(info.validSpans, dstOff, static_cast<uint32_t>(endOff));
	if (!isDiscard && !info.cachedSlices.empty()) {
		for (size_t i = 0; i < info.cachedSlices.size();) {
			const auto &sl = info.cachedSlices[i];
			if (sl.srcEnd > dstOff && sl.srcStart < endOff)
				info.cachedSlices.erase(info.cachedSlices.begin() + static_cast<ptrdiff_t>(i));
			else
				++i;
		}
	}
}

const BufValidSpan *FindCoveringSpan(const DynBufReplayInfo &info, uint64_t reqStart, uint64_t reqEnd)
{
	if (reqEnd <= reqStart || reqEnd > info.shadowCpu.size()) return nullptr;
	for (const auto &sp : info.validSpans) {
		if (reqStart >= sp.start && reqEnd <= sp.end)
			return &sp;
	}
	return nullptr;
}

} // namespace

bool D3D11Executor::IsBufShadowRangeValid(const DynBufReplayInfo &info, uint64_t reqStart, uint64_t reqEnd)
{
	return FindCoveringSpan(info, reqStart, reqEnd) != nullptr;
}

void D3D11Executor::HandleUploadBuffer(const FrameCmdBuffer &buf, const CmdUploadBuffer &c,
                                       bool isReplay, bool keepReplay, bool profExec,
                                       uint64_t &qUpBuf, uint32_t &cUpBuf)
{
	if (!c.buf) return;
	if (keepReplay) {
		for (auto &e : m_dynBufStats) {
			if (e.buf == c.buf) {
				if (e.hasUnpromotedReplayDraw || !e.everPromoted) {
					e.unsafe = true;
					InvalidateReplayCl();
				}
				break;
			}
		}
	} else if (!isReplay) {
		DynBufReplayInfo *info = nullptr;
		for (auto &e : m_dynBufStats) {
			if (e.buf == c.buf) { info = &e; break; }
		}
		if (!info) {
			DynBufReplayInfo fresh{};
			fresh.buf = c.buf;
			if (!m_shadowCpuPool.empty()) {
				fresh.shadowCpu = std::move(m_shadowCpuPool.back());
				m_shadowCpuPool.pop_back();
				fresh.shadowCpu.clear();
			}
			m_dynBufStats.push_back(std::move(fresh));
			info = &m_dynBufStats.back();
		}
		++info->uploadCount;
		info->lastArenaOff = c.arenaOff;
		info->lastDstOff   = c.dstOff;
		info->lastSize     = c.size;
		if (c.isDynamic) {
			info->isDynamic = true;
			if (c.discard) ++info->discardCount;
			else if (info->discardCount == 0u) info->unsafe = true;
		}
		const uint8_t *src = buf.ArenaPtr(c.arenaOff);
		const bool wantShadow = info->needsReplaySnapshot || info->skipSimUpload ||
		                        (info->isDynamic && !m_isVirtualGpu && m_world2d.HasActiveAnchors());
		if (wantShadow && src)
			UpdateBufShadow(*info, c.dstOff, src, c.size, (c.isDynamic != 0u) && (c.discard != 0u));
		if (info->skipSimUpload && m_upCacheValid) {
			info->simUploadSkipped = true;
			return;
		}
		if (info->simUploadSkipped) {
			FlushSkippedSimVbUpload(*info, buf);
			return;
		}
	} else {
		bool canSkip = !c.isDynamic;
		for (const auto &e : m_dynBufStats) {
			if (e.buf == c.buf) {
				const bool allCovered = !e.hasUnpromotedReplayDraw && (!e.everPromoted || m_upCacheValid);
				canSkip = allCovered || (c.isDynamic
					? (e.discardCount <= 1u && !e.unsafe && !e.simUploadSkipped)
					: (e.uploadCount <= 1u));
				break;
			}
		}
		if (canSkip) return;
	}

	if (m_recordingReplayCl) { AbortReplayCl("upBuf"); return; }
	const uint8_t *src = buf.ArenaPtr(c.arenaOff);
	if (!src || c.size == 0u) return;
	LARGE_INTEGER q0{};
	if (profExec) QueryPerformanceCounter(&q0);
	if (c.isDynamic) {
		const D3D11_MAP mt = c.discard ? D3D11_MAP_WRITE_DISCARD : D3D11_MAP_WRITE_NO_OVERWRITE;
		if (SafeMapWriteBuf(m_ctx, c.buf, mt, c.dstOff, src, c.size, "HandleUploadBuffer") && isReplay)
			++m_curRepMapCnt;
		if (NvMapFaultTripped() && m_driverCmdLists) { m_driverCmdLists = false; InvalidateReplayCl(); }
	} else {
		D3D11_BUFFER_DESC bd{};
		c.buf->GetDesc(&bd);
		if (c.dstOff == 0u && c.size == bd.ByteWidth) {
			m_ctx->UpdateSubresource(c.buf, 0, nullptr, src, 0, 0);
		} else {
			D3D11_BOX box{ c.dstOff, 0u, 0u, c.dstOff + c.size, 1u, 1u };
			m_ctx->UpdateSubresource(c.buf, 0, &box, src, 0, 0);
		}
	}
	if (profExec) {
		LARGE_INTEGER q1{};
		QueryPerformanceCounter(&q1);
		qUpBuf += static_cast<uint64_t>(q1.QuadPart - q0.QuadPart);
		++cUpBuf;
	}
}

void D3D11Executor::FlushSkippedSimVbUpload(DynBufReplayInfo &info, const FrameCmdBuffer &buf)
{
	if (!info.simUploadSkipped || !info.buf) {
		info.skipSimUpload = false;
		return;
	}
	D3D11_MAPPED_SUBRESOURCE ms{};
	if (SUCCEEDED(m_ctx->Map(info.buf, 0, D3D11_MAP_WRITE_DISCARD, 0, &ms))) {
		bool faulted = false; uintptr_t fa = 0u;
		if (ms.pData && !info.validSpans.empty() && !info.shadowCpu.empty()) {
			for (const auto &sp : info.validSpans) {
				if (sp.end > sp.start && sp.end <= info.shadowCpu.size()) {
					if (!TryMemcpySeh(static_cast<uint8_t *>(ms.pData) + sp.start, info.shadowCpu.data() + sp.start, sp.end - sp.start, fa)) { faulted = true; break; }
				}
			}
		} else if (ms.pData) {
			if (const uint8_t *vsrc = buf.ArenaPtr(info.lastArenaOff); vsrc && info.lastSize > 0u)
				if (!TryMemcpySeh(static_cast<uint8_t *>(ms.pData) + info.lastDstOff, vsrc, info.lastSize, fa)) faulted = true;
		}
		m_ctx->Unmap(info.buf, 0);
		if (faulted) {
			LogWarn("NV_MAP_FAULT[FlushSkippedSimVb]: fault=%p -> disabling DriverCL", reinterpret_cast<void *>(fa));
			g_nvMapFaultTripped.store(true, std::memory_order_relaxed);
			m_ctx->Flush();
			if (m_driverCmdLists) { m_driverCmdLists = false; InvalidateReplayCl(); }
		}
	}
	info.simUploadSkipped = false;
	info.skipSimUpload    = false;
}

bool D3D11Executor::EnsureBufSnapshotSlice(DynBufReplayInfo &info, bool isIb,
                                           uint32_t reqStart, uint32_t reqEnd,
                                           uint32_t alignBytes, DXGI_FORMAT ibFmt,
                                           uint32_t &outUnitOff)
{
	if (!m_upCacheValid || alignBytes == 0u || reqEnd <= reqStart) return false;
	const BufValidSpan *sp = FindCoveringSpan(info, reqStart, reqEnd);
	if (!sp) return false;

	for (const auto &sl : info.cachedSlices) {
		if (sl.gen == info.gen && sl.stride == alignBytes &&
		    reqStart >= sl.srcStart && reqEnd <= sl.srcEnd &&
		    ((reqStart - sl.srcStart) % alignBytes) == 0u &&
		    (sl.upByteOff % alignBytes) == 0u) {
			outUnitOff = (sl.upByteOff + (reqStart - sl.srcStart)) / alignBytes;
			return true;
		}
	}

	const uint32_t reqBytes = reqEnd - reqStart;
	const uint32_t maxSingle = isIb ? (512u * 1024u) : (2u * 1024u * 1024u);
	if (reqBytes > maxSingle) return false;

	// Upload the aligned containing valid span when compact so sibling ImGui draws deduplicate to 1 upload.
	// Clamp start past any already-uploaded slice of the same gen to prevent O(N^2) prefix re-uploads!
	uint32_t upStart = reqStart;
	uint32_t upEnd   = reqEnd;
	uint32_t minNewStart = sp->start;
	for (const auto &sl : info.cachedSlices) {
		if (sl.gen == info.gen && sl.srcEnd <= reqStart && sl.srcEnd > minNewStart)
			minNewStart = sl.srcEnd;
	}
	const uint32_t spanBytes = (sp->end > minNewStart) ? (sp->end - minNewStart) : reqBytes;
	const uint32_t maxCoalesce = isIb ? (256u * 1024u) : (512u * 1024u);
	if (spanBytes <= maxCoalesce && (spanBytes <= 64u * 1024u || spanBytes <= reqBytes * 4u)) {
		const uint32_t phase = reqStart % alignBytes;
		uint32_t aStart = minNewStart;
		const uint32_t rem = aStart % alignBytes;
		if (rem != phase) aStart += (phase >= rem) ? (phase - rem) : (alignBytes - rem + phase);
		uint32_t aEnd = sp->end;
		if (aEnd > aStart) aEnd = aStart + ((aEnd - aStart) / alignBytes) * alignBytes;
		if (aStart <= reqStart && aEnd >= reqEnd && (aEnd - aStart) <= maxCoalesce) {
			upStart = aStart;
			upEnd   = aEnd;
		}
	}

	const uint32_t upBytes = upEnd - upStart;
	uint32_t baseUnit = 0u;
	if (isIb) UploadUpIndices(info.shadowCpu.data() + upStart, upBytes, ibFmt, baseUnit);
	else      UploadUpVerts(info.shadowCpu.data() + upStart, upBytes, alignBytes, baseUnit);
	if (!m_upCacheValid) return false;

	const uint32_t upByteOff = baseUnit * alignBytes;
	if (info.cachedSlices.size() < 64u)
		info.cachedSlices.push_back({ info.gen, upStart, upEnd, upByteOff, alignBytes });
	info.everPromoted = true;
	outUnitOff = baseUnit + (reqStart - upStart) / alignBytes;
	return true;
}

void D3D11Executor::MarkStreamsNotPromoted(const FrameCmdBuffer &buf, bool replayExecutes)
{
	for (int s = 0; s < 4; ++s) {
		if (!m_streams[s]) continue;
		for (auto &e : m_dynBufStats) {
			if (e.buf == m_streams[s]) {
				if (replayExecutes) e.hasUnpromotedReplayDraw = true;
				if (e.simUploadSkipped) FlushSkippedSimVbUpload(e, buf);
				break;
			}
		}
	}
}

void D3D11Executor::MarkIndexedBuffersNotPromoted(const FrameCmdBuffer &buf, const CmdDrawIndexed &c, bool replayExecutes)
{
	MarkStreamsNotPromoted(buf, replayExecutes);
	if (m_ib && !(c.primType == D3DPT_TRIANGLEFAN && c.fanArenaOff != FrameCmdBuffer::kInvalidArenaOff && c.fanIdxBytes > 0u)) {
		for (auto &e : m_dynBufStats) {
			if (e.buf == m_ib) {
				if (replayExecutes) e.hasUnpromotedReplayDraw = true;
				if (e.simUploadSkipped) FlushSkippedSimVbUpload(e, buf);
				break;
			}
		}
	}
}

bool D3D11Executor::TryPromoteDynIndexedDraw(const FrameCmdBuffer &buf, uint32_t cmdOff, const CmdDrawIndexed &c,
                                             bool replayExecutes, DynIdxSpan &outSpan)
{
	DynBufReplayInfo *infoV = nullptr;
	DynBufReplayInfo *infoI = nullptr;
	for (auto &e : m_dynBufStats) {
		if (m_streams[0] && e.buf == m_streams[0]) infoV = &e;
		if (m_ib && e.buf == m_ib)                 infoI = &e;
	}
	if (m_streams[1] || m_streams[2] || m_streams[3]) {
		for (int s = 1; s < 4; ++s) if (m_streams[s]) {
			for (auto &e : m_dynBufStats) if (e.buf == m_streams[s]) {
				if (replayExecutes) e.hasUnpromotedReplayDraw = true;
				if (e.simUploadSkipped) FlushSkippedSimVbUpload(e, buf);
				break;
			}
		}
	}
	if (!infoV && !infoI) return false;

	const bool onlyStream0 = !m_vdecl || m_vdecl->UsesOnlyStream0();
	const bool canPromBase = (c.primType != D3DPT_TRIANGLEFAN) && m_upCacheValid && replayExecutes;

	uint8_t useUpVb = 0u, useUpIb = 0u;
	const uint8_t *promVData = nullptr, *promIData = nullptr;
	uint32_t promVBytes = 0u, promIBytes = 0u;
	outSpan = DynIdxSpan{};
	outSpan.cmdOff    = cmdOff;
	outSpan.drawBaseV = c.baseVertex;
	outSpan.startIdx  = c.startIndex;
	outSpan.stride    = m_streamStr[0];
	outSpan.ibFmt     = m_ibFmt;

	const bool wantPromV = infoV && (infoV->needsReplaySnapshot || infoV->skipSimUpload ||
	                                 (!m_isVirtualGpu && infoV->isDynamic && m_world2d.HasActiveAnchors()));
	if (canPromBase && wantPromV && onlyStream0 && m_streamStr[0] > 0u && c.numVertices > 0u &&
	    (!m_isVirtualGpu || (c.minVertex == 0u && c.baseVertex >= 0))) {
		const int64_t loV = static_cast<int64_t>(c.baseVertex) + static_cast<int64_t>(c.minVertex);
		if (loV >= 0) {
			const uint64_t vOff   = static_cast<uint64_t>(m_streamOff[0]) + static_cast<uint64_t>(loV) * m_streamStr[0];
			const uint64_t vBytes = static_cast<uint64_t>(c.numVertices) * m_streamStr[0];
			uint32_t upBaseV = 0u;
			if (vBytes > 0u && vOff + vBytes <= kMaxShadowBufBytes &&
			    EnsureBufSnapshotSlice(*infoV, false, static_cast<uint32_t>(vOff),
			                           static_cast<uint32_t>(vOff + vBytes), m_streamStr[0],
			                           DXGI_FORMAT_UNKNOWN, upBaseV)) {
				promVData         = infoV->shadowCpu.data() + static_cast<size_t>(vOff);
				promVBytes        = static_cast<uint32_t>(vBytes);
				outSpan.drawBaseV = static_cast<INT>(upBaseV) - static_cast<INT>(c.minVertex);
				useUpVb           = 1u;
			}
		}
	}
	if (!useUpVb && infoV) {
		if (replayExecutes) infoV->hasUnpromotedReplayDraw = true;
		if (infoV->simUploadSkipped) FlushSkippedSimVbUpload(*infoV, buf);
	}

	const bool wantPromI = infoI && (infoI->needsReplaySnapshot || infoI->skipSimUpload);
	if (canPromBase && wantPromI && m_upCacheValid) {
		const uint32_t idxCnt = PrimToVertCountHelper(c.primType, c.primCount);
		const uint32_t elemSz = (m_ibFmt == DXGI_FORMAT_R32_UINT) ? 4u : 2u;
		const uint64_t iOff   = static_cast<uint64_t>(c.startIndex) * elemSz;
		const uint64_t iBytes = static_cast<uint64_t>(idxCnt) * elemSz;
		uint32_t upStartI = 0u;
		if (iBytes > 0u && iOff + iBytes <= kMaxShadowBufBytes &&
		    EnsureBufSnapshotSlice(*infoI, true, static_cast<uint32_t>(iOff),
		                           static_cast<uint32_t>(iOff + iBytes), elemSz, m_ibFmt, upStartI)) {
			promIData        = infoI->shadowCpu.data() + static_cast<size_t>(iOff);
			promIBytes       = static_cast<uint32_t>(iBytes);
			outSpan.startIdx = upStartI;
			useUpIb          = 1u;
		}
	}
	if (!useUpIb && infoI) {
		if (replayExecutes) infoI->hasUnpromotedReplayDraw = true;
		if (infoI->simUploadSkipped) FlushSkippedSimVbUpload(*infoI, buf);
	}

	if (useUpVb || useUpIb) {
		outSpan.useUpVb  = useUpVb;
		outSpan.useUpIb  = useUpIb;
		outSpan.tileMask = (useUpVb && m_hasHudSpans)
			? ComputeRhwIndexedTileMask(promVData, promVBytes, m_streamStr[0], c.minVertex, c.numVertices,
			                            promIData, promIBytes, m_ibFmt, c.primType, c.primCount,
			                            IsRhwPosAtZero(m_vdecl, m_fvf), m_curRtW, m_curRtH)
			: 0xFFFFFFFFu;
		if (useUpVb && promVData && m_world2d.HasActiveAnchors()) {
			if (promIData)
				TryTagW2dIndexed(promVData, promVBytes, m_streamStr[0], promIData, promIBytes, m_ibFmt, c.primType, c.primCount, 0, c.minVertex, c.numVertices, 0u, outSpan.tagBaseIdx);
			else
				TryTagW2dVertsOnly(promVData, promVBytes, m_streamStr[0], c.numVertices, c.primCount, outSpan.tagBaseIdx);
		}
		if (m_hudCapturing) m_hudLayers[m_hudCaptureIdx].tileMask |= outSpan.tileMask;
		if (m_upCacheValid) m_dynIdxCache.push_back(outSpan);
		return true;
	}
	return false;
}

bool D3D11Executor::TryPromoteSimDrawPrimGeneral(const FrameCmdBuffer &, uint32_t cmdOff, const CmdDrawPrim &c,
                                                 bool replayExecutes, bool dumping, uint32_t &passDrawCnt)
{
	DynBufReplayInfo *info = nullptr;
	for (auto &e : m_dynBufStats) {
		if (e.buf == m_streams[0]) { info = &e; break; }
	}
	if (!info || (!info->needsReplaySnapshot && !info->skipSimUpload)) return false;
	const bool onlyStream0 = !m_vdecl || m_vdecl->UsesOnlyStream0();
	const uint32_t srcVerts = PrimToVertCountHelper(c.primType, c.primCount);
	const uint32_t stride   = m_streamStr[0];
	if (!replayExecutes || !onlyStream0 || !m_upCacheValid || stride == 0u || srcVerts == 0u)
		return false;
	if (c.primType == D3DPT_TRIANGLEFAN && (!m_fanIb || c.primCount > kMaxFanTris))
		return false;
	const uint64_t byteOff  = static_cast<uint64_t>(m_streamOff[0]) + static_cast<uint64_t>(c.startVertex) * stride;
	const uint64_t srcBytes = static_cast<uint64_t>(srcVerts) * stride;
	uint32_t upBaseV = 0u;
	if (byteOff + srcBytes > kMaxShadowBufBytes ||
	    !EnsureBufSnapshotSlice(*info, false, static_cast<uint32_t>(byteOff),
	                            static_cast<uint32_t>(byteOff + srcBytes), stride,
	                            DXGI_FORMAT_UNKNOWN, upBaseV)) {
		return false;
	}
	const uint8_t *primSrc = info->shadowCpu.data() + static_cast<size_t>(byteOff);
	const uint32_t drawMask = ComputeRhwTileMask(
		primSrc, srcVerts, stride, c.primType, IsRhwPosAtZero(m_vdecl, m_fvf), m_curRtW, m_curRtH);
	if (m_hudCapturing) m_hudLayers[m_hudCaptureIdx].tileMask |= drawMask;
	if (m_upCacheValid) {
		m_dynPrimCache.push_back({ cmdOff, upBaseV, srcVerts, stride, drawMask, UINT32_MAX,
		                           static_cast<uint16_t>(c.primType), static_cast<uint16_t>(c.primCount) });
	}
	++passDrawCnt;
	BindPipelineForDraw(false, cmdOff);
	if (dumping) DumpDrawState("DrawPrimProm", c.primType, c.primCount, static_cast<int32_t>(upBaseV), 0u, false);
	if (m_prepSkipDraw && m_curRtv == m_execMainRtv) return true;
	const UINT str = stride, off = 0u;
	if (c.primType == D3DPT_TRIANGLEFAN) {
		BindIaDrawState(&m_upVb, &str, &off, 1u, m_fanIb, DXGI_FORMAT_R16_UINT, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
		m_ctx->DrawIndexed(c.primCount * 3u, 0u, static_cast<INT>(upBaseV));
	} else {
		BindIaDrawState(&m_upVb, &str, &off, 1u, nullptr, DXGI_FORMAT_UNKNOWN, MapTopology(c.primType));
		m_ctx->Draw(srcVerts, upBaseV);
	}
	return true;
}

bool D3D11Executor::TryPromoteIndexedFanVb(const FrameCmdBuffer &buf, const CmdDrawIndexed &c,
                                           bool replayExecutes, uint32_t &outBaseV, uint32_t &outStride)
{
	outBaseV = 0u; outStride = 0u;
	DynBufReplayInfo *infoV = nullptr;
	for (auto &e : m_dynBufStats) {
		if (m_streams[0] && e.buf == m_streams[0]) { infoV = &e; break; }
	}
	const bool onlyStream0 = !m_vdecl || m_vdecl->UsesOnlyStream0();
	if (infoV && (infoV->needsReplaySnapshot || infoV->skipSimUpload) &&
	    replayExecutes && onlyStream0 && m_upCacheValid && m_streamStr[0] > 0u && c.numVertices > 0u) {
		const int64_t loV = static_cast<int64_t>(c.baseVertex) + static_cast<int64_t>(c.minVertex);
		if (loV >= 0) {
			const uint64_t vOff   = static_cast<uint64_t>(m_streamOff[0]) + static_cast<uint64_t>(loV) * m_streamStr[0];
			const uint64_t vBytes = static_cast<uint64_t>(c.numVertices) * m_streamStr[0];
			uint32_t upBaseV = 0u;
			if (vBytes > 0u && vOff + vBytes <= kMaxShadowBufBytes &&
			    EnsureBufSnapshotSlice(*infoV, false, static_cast<uint32_t>(vOff),
			                           static_cast<uint32_t>(vOff + vBytes), m_streamStr[0],
			                           DXGI_FORMAT_UNKNOWN, upBaseV)) {
				outBaseV  = static_cast<uint32_t>(static_cast<INT>(upBaseV) - static_cast<INT>(c.minVertex));
				outStride = m_streamStr[0];
				return true;
			}
		}
	}
	MarkStreamsNotPromoted(buf, replayExecutes);
	return false;
}

void D3D11Executor::PreUploadUnsafeSingleGenBufs(const FrameCmdBuffer &buf)
{
	bool any = false;
	for (const auto &e : m_dynBufStats) {
		if (e.hasUnpromotedReplayDraw && e.isDynamic && e.discardCount <= 1u &&
		    e.unsafe && e.buf) {
			any = true;
			break;
		}
	}
	if (!any) return;
	const uint8_t *p = buf.CmdData(), *end = p + buf.CmdBytes();
	while (p + sizeof(CmdHeader) <= end) {
		const auto *hdr = reinterpret_cast<const CmdHeader *>(p);
		if (hdr->size < sizeof(CmdHeader) || p + hdr->size > end) break;
		if (hdr->op == CmdOp::UploadBuffer) {
			const auto &c = *static_cast<const CmdUploadBuffer *>(static_cast<const void *>(hdr + 1));
			for (auto &e : m_dynBufStats) {
				if (e.buf == c.buf && e.hasUnpromotedReplayDraw && e.isDynamic &&
				    e.discardCount <= 1u && e.unsafe) {
					if (const uint8_t *src = buf.ArenaPtr(c.arenaOff); src && c.size > 0u) {
						const D3D11_MAP mt = c.discard ? D3D11_MAP_WRITE_DISCARD : D3D11_MAP_WRITE_NO_OVERWRITE;
						SafeMapWriteBuf(m_ctx, c.buf, mt, c.dstOff, src, c.size, "PreUploadUnsafe");
					}
					break;
				}
			}
		}
		p += hdr->size;
	}
	for (auto &e : m_dynBufStats) {
		if (e.hasUnpromotedReplayDraw && e.isDynamic && e.discardCount <= 1u &&
		    e.unsafe) {
			e.unsafe = false;
		}
	}
}

ID3D11Buffer *D3D11Executor::GetStretchBlitCb(const CmdStretchRect &c)
{
	const RECT sr = c.hasSrcRect ? c.srcRect : RECT{ 0, 0, static_cast<LONG>(c.srcW), static_cast<LONG>(c.srcH) };
	const bool isFull = (sr.left == 0 && sr.top == 0 &&
	                     sr.right == static_cast<LONG>(c.srcW) && sr.bottom == static_cast<LONG>(c.srcH));
	if (isFull && m_cbBlitFullUv) return m_cbBlitFullUv;
	if (!m_dev || c.srcW == 0u || c.srcH == 0u) return nullptr;

	const float invW = 1.0f / static_cast<float>(c.srcW);
	const float invH = 1.0f / static_cast<float>(c.srcH);
	float uv[8] = {
		static_cast<float>(sr.left) * invW,
		static_cast<float>(sr.top)  * invH,
		static_cast<float>(sr.right  - sr.left) * invW,
		static_cast<float>(sr.bottom - sr.top)  * invH,
		0.0f, 0.0f, 0.0f, 0.0f
	};
	uint64_t key = 14695981039346656037ull;
	const auto *kb = reinterpret_cast<const uint8_t *>(uv);
	for (size_t i = 0; i < 16u; ++i) { key ^= kb[i]; key *= 1099511628211ull; }
	auto it = m_stretchCbCache.find(key);
	if (it != m_stretchCbCache.end()) return it->second;
	if (m_stretchCbCache.size() >= 128u) return nullptr;
	D3D11_BUFFER_DESC bd{ 32u, D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0 };
	D3D11_SUBRESOURCE_DATA sd{ uv, 0, 0 };
	ID3D11Buffer *cb = nullptr;
	if (FAILED(m_dev->CreateBuffer(&bd, &sd, &cb)) || !cb) return nullptr;
	m_stretchCbCache[key] = cb;
	return cb;
}

void D3D11Executor::BindPromotedIndexedIa(const DynIdxSpan &span, D3D11_PRIMITIVE_TOPOLOGY topo)
{
	if (span.useUpVb) {
		const UINT str = span.stride;
		const UINT off = 0u;
		BindIaDrawState(&m_upVb, &str, &off, 1u,
		                span.useUpIb ? m_upIb : m_ib,
		                span.useUpIb ? span.ibFmt : m_ibFmt, topo);
	} else {
		BindIaDrawState(m_streams, m_streamStr, m_streamOff, 4u,
		                m_upIb, span.ibFmt, topo);
	}
}

} // namespace mc::gfx
