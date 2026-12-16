// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_resources.h"
#include "d3d11_cmd_stream.h"
#include "d3d11_device9.h"
#include "../core/debug_diag.h"

#include <algorithm>
#include <string.h>

namespace mc::gfx {

// -----------------------------------------------------------------------------
// D11VertexBuffer9 & D11IndexBuffer9
// -----------------------------------------------------------------------------

D11VertexBuffer9::D11VertexBuffer9(ProxyD3D11Device9 *dev, ID3D11Buffer *buf, UINT len, DWORD usage, DWORD fvf, D3DPOOL pool)
	: m_dev(dev), m_buf(buf)
{
	m_desc.Format = D3DFMT_VERTEXDATA;
	m_desc.Type   = D3DRTYPE_VERTEXBUFFER;
	m_desc.Usage  = usage;
	m_desc.Pool   = pool;
	m_desc.Size   = len;
	m_desc.FVF    = fvf;
	if (m_dev) m_dev->AddRef();
	if (m_buf) m_buf->AddRef();
}

D11VertexBuffer9::~D11VertexBuffer9()
{
	if (m_dev) {
		m_dev->DeferRelease(m_buf);
		m_dev->Release();
	} else if (m_buf) {
		m_buf->Release();
	}
}

HRESULT STDMETHODCALLTYPE D11VertexBuffer9::QueryInterface(REFIID riid, void **ppv)
{
	if (!ppv) return E_POINTER;
	if (riid == IID_IUnknown || riid == IID_IDirect3DResource9 || riid == IID_IDirect3DVertexBuffer9) {
		*ppv = static_cast<IDirect3DVertexBuffer9 *>(this);
		AddRef();
		return S_OK;
	}
	*ppv = nullptr;
	return E_NOINTERFACE;
}

ULONG STDMETHODCALLTYPE D11VertexBuffer9::AddRef() { return m_refs.AddRefPublic(); }
ULONG STDMETHODCALLTYPE D11VertexBuffer9::Release()
{
	bool del = false;
	const ULONG r = m_refs.ReleasePublic(del);
	if (del) delete this;
	return r;
}
void D11VertexBuffer9::AddRefPrivate()  { m_refs.AddRefPrivate(); }
void D11VertexBuffer9::ReleasePrivate() { if (m_refs.ReleasePrivate()) delete this; }

HRESULT STDMETHODCALLTYPE D11VertexBuffer9::GetDevice(IDirect3DDevice9 **pp)
{
	if (!pp) return D3DERR_INVALIDCALL;
	*pp = m_dev;
	if (m_dev) m_dev->AddRef();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE D11VertexBuffer9::Lock(UINT Offset, UINT SizeToLock, void **ppbData, DWORD Flags)
{
	if (!ppbData || m_desc.Size == 0 || Offset >= m_desc.Size) return D3DERR_INVALIDCALL;
	const UINT span = (SizeToLock == 0 || Offset + SizeToLock > m_desc.Size)
		? (m_desc.Size - Offset) : SizeToLock;
	if (m_cpuBuf.size() < m_desc.Size) {
		const bool overlaps = m_everUploaded && (Offset < m_writtenHi) && (Offset + span > m_writtenLo);
		const bool needPreserve = !IsDynamic() && m_dev && m_buf &&
		                          (((Flags & D3DLOCK_READONLY) != 0 && m_everUploaded) ||
		                           (overlaps && (Flags & D3DLOCK_DISCARD) == 0));
		if (needPreserve) {
			if (m_dev->ReadbackBufferToCpu(m_buf, m_desc.Size, &m_mainCmdWriteFrame, m_cpuBuf))
				m_keepCpuShadow = true;
		} else {
			m_cpuBuf.resize(m_desc.Size, 0);
		}
	}
	m_lockOff   = Offset;
	m_lockSize  = span;
	m_lockFlags = Flags;
	*ppbData    = m_cpuBuf.data() + Offset;
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE D11VertexBuffer9::Unlock()
{
	const UINT  lOff   = m_lockOff;
	const UINT  lSz    = m_lockSize;
	const DWORD lFlags = m_lockFlags;
	m_lockSize         = 0;
	if ((lFlags & D3DLOCK_READONLY) || !m_dev || !m_buf || lSz == 0) {
		if (!IsDynamic() && !m_keepCpuShadow) std::vector<uint8_t>().swap(m_cpuBuf);
		return D3D_OK;
	}
	if (IsDynamic()) {
		m_cpuDirty = true;
		const bool isDisc = (lFlags & D3DLOCK_DISCARD) != 0;
		const bool isNoOw = (lFlags & D3DLOCK_NOOVERWRITE) != 0;
		const UINT lEnd   = lOff + lSz;
		if (isDisc) {
			m_pendingDiscard = true;
			m_hasOverwrite   = false;
			m_gpuStart       = 0;
			m_gpuEnd         = 0;
		} else if (!isNoOw && m_gpuEnd > m_gpuStart) {
			const UINT ovS = (std::max)(lOff, m_gpuStart);
			const UINT ovE = (std::min)(lEnd, m_gpuEnd);
			if (ovE > ovS) {
				if (!m_hasOverwrite) {
					m_overStart    = ovS;
					m_overEnd      = ovE;
					m_hasOverwrite = true;
				} else {
					if (ovS < m_overStart) m_overStart = ovS;
					if (ovE > m_overEnd)   m_overEnd   = ovE;
				}
			}
		}
	} else {
		m_dev->RecordUploadBuffer(this, m_buf, lOff, m_cpuBuf.data() + lOff, lSz, false, false);
		m_everUploaded = true;
		if (lOff < m_writtenLo) m_writtenLo = lOff;
		if (lOff + lSz > m_writtenHi) m_writtenHi = lOff + lSz;
		if (!m_keepCpuShadow) std::vector<uint8_t>().swap(m_cpuBuf);
	}
	return D3D_OK;
}

void D11VertexBuffer9::FlushForDraw(FrameCmdBuffer &cmd, uint64_t fid, uint32_t needStart, uint32_t needEnd)
{
	if (!IsDynamic() || !m_buf || m_cpuBuf.empty())
		return;
	if (needEnd == 0 || needEnd > m_desc.Size)
		needEnd = m_desc.Size;
	if (needStart >= needEnd)
		needStart = 0;

	auto emitUpload = [&](uint32_t dstOff, uint32_t size, bool discard) -> bool {
		if (size == 0) return true;
		const uint32_t aOff = cmd.AllocArena(m_cpuBuf.data() + dstOff, size);
		if (aOff == FrameCmdBuffer::kInvalidArenaOff) return false;
		cmd.Retain(this);
		cmd.Emit(CmdOp::UploadBuffer, CmdUploadBuffer{ m_buf, dstOff, aOff, size, 1u, discard ? 1u : 0u });
		return true;
	};

	if (!m_cpuDirty && !m_pendingDiscard && !m_hasOverwrite &&
	    m_gpuEnd > m_gpuStart && needStart >= m_gpuStart && needEnd <= m_gpuEnd) {
		return;
	}

	const bool overwriteHit = m_hasOverwrite && (needEnd > m_overStart) && (needStart < m_overEnd);
	if (m_pendingDiscard || m_lastDiscardFrame != fid || m_gpuEnd <= m_gpuStart || overwriteHit) {
		Diag().dynFullUploads.fetch_add(1u, std::memory_order_relaxed);
		if (emitUpload(needStart, needEnd - needStart, true)) {
			m_lastDiscardFrame = fid;
			m_pendingDiscard   = false;
			m_hasOverwrite     = false;
			m_cpuDirty         = false;
			m_gpuStart         = needStart;
			m_gpuEnd           = needEnd;
		}
		return;
	}

	if (needStart >= m_gpuStart && needEnd <= m_gpuEnd) {
		m_cpuDirty = false;
		return;
	}

	constexpr uint32_t kMaxGapFill = 4096u;
	if (needStart >= m_gpuEnd) {
		if (needStart - m_gpuEnd <= kMaxGapFill) {
			Diag().dynNoOverwrite.fetch_add(1u, std::memory_order_relaxed);
			if (emitUpload(m_gpuEnd, needEnd - m_gpuEnd, false)) {
				m_gpuEnd   = needEnd;
				m_cpuDirty = false;
			}
		} else {
			Diag().dynFullUploads.fetch_add(1u, std::memory_order_relaxed);
			if (emitUpload(needStart, needEnd - needStart, true)) {
				m_hasOverwrite = false;
				m_cpuDirty     = false;
				m_gpuStart     = needStart;
				m_gpuEnd       = needEnd;
			}
		}
		return;
	}
	if (needEnd <= m_gpuStart) {
		if (m_gpuStart - needEnd <= kMaxGapFill) {
			Diag().dynNoOverwrite.fetch_add(1u, std::memory_order_relaxed);
			if (emitUpload(needStart, m_gpuStart - needStart, false)) {
				m_gpuStart = needStart;
				m_cpuDirty = false;
			}
		} else {
			Diag().dynFullUploads.fetch_add(1u, std::memory_order_relaxed);
			if (emitUpload(needStart, needEnd - needStart, true)) {
				m_hasOverwrite = false;
				m_cpuDirty     = false;
				m_gpuStart     = needStart;
				m_gpuEnd       = needEnd;
			}
		}
		return;
	}

	if (needStart < m_gpuStart) {
		Diag().dynNoOverwrite.fetch_add(1u, std::memory_order_relaxed);
		if (emitUpload(needStart, m_gpuStart - needStart, false))
			m_gpuStart = needStart;
	}
	if (needEnd > m_gpuEnd) {
		Diag().dynNoOverwrite.fetch_add(1u, std::memory_order_relaxed);
		if (emitUpload(m_gpuEnd, needEnd - m_gpuEnd, false))
			m_gpuEnd = needEnd;
	}
	m_cpuDirty = false;
}

HRESULT STDMETHODCALLTYPE D11VertexBuffer9::GetDesc(D3DVERTEXBUFFER_DESC *pDesc)
{
	if (!pDesc) return D3DERR_INVALIDCALL;
	*pDesc = m_desc;
	return D3D_OK;
}

D11IndexBuffer9::D11IndexBuffer9(ProxyD3D11Device9 *dev, ID3D11Buffer *buf, UINT len, DWORD usage, D3DFORMAT fmt, D3DPOOL pool)
	: m_dev(dev), m_buf(buf)
{
	m_desc.Format = fmt;
	m_desc.Type   = D3DRTYPE_INDEXBUFFER;
	m_desc.Usage  = usage;
	m_desc.Pool   = pool;
	m_desc.Size   = len;
	if (m_dev) m_dev->AddRef();
	if (m_buf) m_buf->AddRef();
}

D11IndexBuffer9::~D11IndexBuffer9()
{
	if (m_dev) {
		m_dev->DeferRelease(m_buf);
		m_dev->Release();
	} else if (m_buf) {
		m_buf->Release();
	}
}

HRESULT STDMETHODCALLTYPE D11IndexBuffer9::QueryInterface(REFIID riid, void **ppv)
{
	if (!ppv) return E_POINTER;
	if (riid == IID_IUnknown || riid == IID_IDirect3DResource9 || riid == IID_IDirect3DIndexBuffer9) {
		*ppv = static_cast<IDirect3DIndexBuffer9 *>(this);
		AddRef();
		return S_OK;
	}
	*ppv = nullptr;
	return E_NOINTERFACE;
}

ULONG STDMETHODCALLTYPE D11IndexBuffer9::AddRef() { return m_refs.AddRefPublic(); }
ULONG STDMETHODCALLTYPE D11IndexBuffer9::Release()
{
	bool del = false;
	const ULONG r = m_refs.ReleasePublic(del);
	if (del) delete this;
	return r;
}
void D11IndexBuffer9::AddRefPrivate()  { m_refs.AddRefPrivate(); }
void D11IndexBuffer9::ReleasePrivate() { if (m_refs.ReleasePrivate()) delete this; }

HRESULT STDMETHODCALLTYPE D11IndexBuffer9::GetDevice(IDirect3DDevice9 **pp)
{
	if (!pp) return D3DERR_INVALIDCALL;
	*pp = m_dev;
	if (m_dev) m_dev->AddRef();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE D11IndexBuffer9::Lock(UINT Offset, UINT SizeToLock, void **ppbData, DWORD Flags)
{
	if (!ppbData || m_desc.Size == 0 || Offset >= m_desc.Size) return D3DERR_INVALIDCALL;
	const UINT span = (SizeToLock == 0 || Offset + SizeToLock > m_desc.Size)
		? (m_desc.Size - Offset) : SizeToLock;
	if (m_cpuBuf.size() < m_desc.Size) {
		const bool overlaps = m_everUploaded && (Offset < m_writtenHi) && (Offset + span > m_writtenLo);
		const bool needPreserve = !IsDynamic() && m_dev && m_buf &&
		                          (((Flags & D3DLOCK_READONLY) != 0 && m_everUploaded) ||
		                           (overlaps && (Flags & D3DLOCK_DISCARD) == 0));
		if (needPreserve) {
			if (m_dev->ReadbackBufferToCpu(m_buf, m_desc.Size, &m_mainCmdWriteFrame, m_cpuBuf))
				m_keepCpuShadow = true;
		} else {
			m_cpuBuf.resize(m_desc.Size, 0);
		}
	}
	m_lockOff   = Offset;
	m_lockSize  = span;
	m_lockFlags = Flags;
	*ppbData    = m_cpuBuf.data() + Offset;
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE D11IndexBuffer9::Unlock()
{
	const UINT  lOff   = m_lockOff;
	const UINT  lSz    = m_lockSize;
	const DWORD lFlags = m_lockFlags;
	m_lockSize         = 0;
	if ((lFlags & D3DLOCK_READONLY) || !m_dev || !m_buf || lSz == 0) {
		if (!IsDynamic() && !m_keepCpuShadow && m_desc.Size > 128u * 1024u)
			std::vector<uint8_t>().swap(m_cpuBuf);
		return D3D_OK;
	}
	if (IsDynamic()) {
		m_cpuDirty = true;
		const bool isDisc = (lFlags & D3DLOCK_DISCARD) != 0;
		const bool isNoOw = (lFlags & D3DLOCK_NOOVERWRITE) != 0;
		const UINT lEnd   = lOff + lSz;
		if (isDisc) {
			m_pendingDiscard = true;
			m_hasOverwrite   = false;
			m_gpuStart       = 0;
			m_gpuEnd         = 0;
		} else if (!isNoOw && m_gpuEnd > m_gpuStart) {
			const UINT ovS = (std::max)(lOff, m_gpuStart);
			const UINT ovE = (std::min)(lEnd, m_gpuEnd);
			if (ovE > ovS) {
				if (!m_hasOverwrite) {
					m_overStart    = ovS;
					m_overEnd      = ovE;
					m_hasOverwrite = true;
				} else {
					if (ovS < m_overStart) m_overStart = ovS;
					if (ovE > m_overEnd)   m_overEnd   = ovE;
				}
			}
		}
	} else {
		m_dev->RecordUploadBuffer(this, m_buf, lOff, m_cpuBuf.data() + lOff, lSz, false, false);
		m_everUploaded = true;
		if (lOff < m_writtenLo) m_writtenLo = lOff;
		if (lOff + lSz > m_writtenHi) m_writtenHi = lOff + lSz;
		// Retain small static IB shadow (<= 128 KB) so D3DPT_TRIANGLEFAN DrawIndexedPrimitive can expand indices.
		if (!m_keepCpuShadow && m_desc.Size > 128u * 1024u)
			std::vector<uint8_t>().swap(m_cpuBuf);
	}
	return D3D_OK;
}

void D11IndexBuffer9::FlushForDraw(FrameCmdBuffer &cmd, uint64_t fid, uint32_t needStart, uint32_t needEnd)
{
	if (!IsDynamic() || !m_buf || m_cpuBuf.empty())
		return;
	if (needEnd == 0 || needEnd > m_desc.Size)
		needEnd = m_desc.Size;
	if (needStart >= needEnd)
		needStart = 0;

	auto emitUpload = [&](uint32_t dstOff, uint32_t size, bool discard) -> bool {
		if (size == 0) return true;
		const uint32_t aOff = cmd.AllocArena(m_cpuBuf.data() + dstOff, size);
		if (aOff == FrameCmdBuffer::kInvalidArenaOff) return false;
		cmd.Retain(this);
		cmd.Emit(CmdOp::UploadBuffer, CmdUploadBuffer{ m_buf, dstOff, aOff, size, 1u, discard ? 1u : 0u });
		return true;
	};

	if (!m_cpuDirty && !m_pendingDiscard && !m_hasOverwrite &&
	    m_gpuEnd > m_gpuStart && needStart >= m_gpuStart && needEnd <= m_gpuEnd) {
		return;
	}

	const bool overwriteHit = m_hasOverwrite && (needEnd > m_overStart) && (needStart < m_overEnd);
	if (m_pendingDiscard || m_lastDiscardFrame != fid || m_gpuEnd <= m_gpuStart || overwriteHit) {
		Diag().dynFullUploads.fetch_add(1u, std::memory_order_relaxed);
		if (emitUpload(needStart, needEnd - needStart, true)) {
			m_lastDiscardFrame = fid;
			m_pendingDiscard   = false;
			m_hasOverwrite     = false;
			m_cpuDirty         = false;
			m_gpuStart         = needStart;
			m_gpuEnd           = needEnd;
		}
		return;
	}

	if (needStart >= m_gpuStart && needEnd <= m_gpuEnd) {
		m_cpuDirty = false;
		return;
	}

	constexpr uint32_t kMaxGapFill = 4096u;
	if (needStart >= m_gpuEnd) {
		if (needStart - m_gpuEnd <= kMaxGapFill) {
			Diag().dynNoOverwrite.fetch_add(1u, std::memory_order_relaxed);
			if (emitUpload(m_gpuEnd, needEnd - m_gpuEnd, false)) {
				m_gpuEnd   = needEnd;
				m_cpuDirty = false;
			}
		} else {
			Diag().dynFullUploads.fetch_add(1u, std::memory_order_relaxed);
			if (emitUpload(needStart, needEnd - needStart, true)) {
				m_hasOverwrite = false;
				m_cpuDirty     = false;
				m_gpuStart     = needStart;
				m_gpuEnd       = needEnd;
			}
		}
		return;
	}
	if (needEnd <= m_gpuStart) {
		if (m_gpuStart - needEnd <= kMaxGapFill) {
			Diag().dynNoOverwrite.fetch_add(1u, std::memory_order_relaxed);
			if (emitUpload(needStart, m_gpuStart - needStart, false)) {
				m_gpuStart = needStart;
				m_cpuDirty = false;
			}
		} else {
			Diag().dynFullUploads.fetch_add(1u, std::memory_order_relaxed);
			if (emitUpload(needStart, needEnd - needStart, true)) {
				m_hasOverwrite = false;
				m_cpuDirty     = false;
				m_gpuStart     = needStart;
				m_gpuEnd       = needEnd;
			}
		}
		return;
	}

	if (needStart < m_gpuStart) {
		Diag().dynNoOverwrite.fetch_add(1u, std::memory_order_relaxed);
		if (emitUpload(needStart, m_gpuStart - needStart, false))
			m_gpuStart = needStart;
	}
	if (needEnd > m_gpuEnd) {
		Diag().dynNoOverwrite.fetch_add(1u, std::memory_order_relaxed);
		if (emitUpload(m_gpuEnd, needEnd - m_gpuEnd, false))
			m_gpuEnd = needEnd;
	}
	m_cpuDirty = false;
}

HRESULT STDMETHODCALLTYPE D11IndexBuffer9::GetDesc(D3DINDEXBUFFER_DESC *pDesc)
{
	if (!pDesc) return D3DERR_INVALIDCALL;
	*pDesc = m_desc;
	return D3D_OK;
}

// -----------------------------------------------------------------------------
// D11VertexDecl9, D11VertexShader9, D11PixelShader9, D11Query9
// -----------------------------------------------------------------------------

D11VertexDecl9::D11VertexDecl9(ProxyD3D11Device9 *dev, const D3DVERTEXELEMENT9 *elems, DWORD fvf, bool addRefDev)
	: m_dev(dev), m_fvf(fvf), m_ownsDevRef(addRefDev)
{
	if (m_dev && m_ownsDevRef) m_dev->AddRef();
	uint64_t h = 14695981039346656037ull;
	if (elems) {
		for (int i = 0; i < 64; ++i) {
			m_elems.push_back(elems[i]);
			const auto *b = reinterpret_cast<const uint8_t *>(&elems[i]);
			for (size_t k = 0; k < sizeof(D3DVERTEXELEMENT9); ++k)
				h = (h ^ b[k]) * 1099511628211ull;
			if (elems[i].Stream == 0xFF)
				break;
			if (elems[i].Stream != 0) m_usesOnlyStream0 = false;
			if (elems[i].Usage == D3DDECLUSAGE_POSITIONT) m_hasPosT = true;
			if (elems[i].Usage == D3DDECLUSAGE_NORMAL)    m_attrMask |= (1u << 0);
			if (elems[i].Usage == D3DDECLUSAGE_COLOR && elems[i].UsageIndex == 0) m_attrMask |= (1u << 1);
			if (elems[i].Usage == D3DDECLUSAGE_COLOR && elems[i].UsageIndex == 1) m_attrMask |= (1u << 2);
			if (elems[i].Usage == D3DDECLUSAGE_TEXCOORD && elems[i].UsageIndex < 4)
				m_attrMask |= (1u << (3u + elems[i].UsageIndex));
		}
		if (m_fvf == 0) {
			DWORD derived = 0;
			bool fvfOk = true;
			uint32_t texCount = 0;
			for (const auto &e : m_elems) {
				if (e.Stream == 0xFF) break;
				if (e.Stream != 0 || e.Method != D3DDECLMETHOD_DEFAULT) { fvfOk = false; break; }
				switch (e.Usage) {
				case D3DDECLUSAGE_POSITION:
					if (e.UsageIndex == 0 && e.Type == D3DDECLTYPE_FLOAT3) derived |= D3DFVF_XYZ;
					else fvfOk = false;
					break;
				case D3DDECLUSAGE_POSITIONT:
					if (e.UsageIndex == 0 && e.Type == D3DDECLTYPE_FLOAT4) derived |= D3DFVF_XYZRHW;
					else fvfOk = false;
					break;
				case D3DDECLUSAGE_NORMAL:
					if (e.UsageIndex == 0 && e.Type == D3DDECLTYPE_FLOAT3) derived |= D3DFVF_NORMAL;
					else fvfOk = false;
					break;
				case D3DDECLUSAGE_COLOR:
					if (e.Type == D3DDECLTYPE_D3DCOLOR && e.UsageIndex == 0) derived |= D3DFVF_DIFFUSE;
					else if (e.Type == D3DDECLTYPE_D3DCOLOR && e.UsageIndex == 1) derived |= D3DFVF_SPECULAR;
					else fvfOk = false;
					break;
				case D3DDECLUSAGE_TEXCOORD:
					if (e.UsageIndex < 8) {
						const uint32_t idx = e.UsageIndex;
						if (idx + 1u > texCount) texCount = idx + 1u;
						if (e.Type == D3DDECLTYPE_FLOAT1)      derived |= D3DFVF_TEXCOORDSIZE1(idx);
						else if (e.Type == D3DDECLTYPE_FLOAT2) derived |= D3DFVF_TEXCOORDSIZE2(idx);
						else if (e.Type == D3DDECLTYPE_FLOAT3) derived |= D3DFVF_TEXCOORDSIZE3(idx);
						else if (e.Type == D3DDECLTYPE_FLOAT4) derived |= D3DFVF_TEXCOORDSIZE4(idx);
						else fvfOk = false;
					} else {
						fvfOk = false;
					}
					break;
				default:
					fvfOk = false;
					break;
				}
				if (!fvfOk) break;
			}
			const DWORD posMask = derived & D3DFVF_POSITION_MASK;
			if (fvfOk && (posMask == D3DFVF_XYZ || posMask == D3DFVF_XYZRHW))
				m_fvf = derived | (texCount << D3DFVF_TEXCOUNT_SHIFT);
		}
	}
	m_hash = h;
}

D11VertexDecl9::~D11VertexDecl9()
{
	if (m_dev && m_ownsDevRef) m_dev->Release();
}

HRESULT STDMETHODCALLTYPE D11VertexDecl9::QueryInterface(REFIID riid, void **ppv)
{
	if (!ppv) return E_POINTER;
	if (riid == IID_IUnknown || riid == IID_IDirect3DVertexDeclaration9) {
		*ppv = static_cast<IDirect3DVertexDeclaration9 *>(this);
		AddRef();
		return S_OK;
	}
	*ppv = nullptr;
	return E_NOINTERFACE;
}

ULONG STDMETHODCALLTYPE D11VertexDecl9::AddRef() { return m_refs.AddRefPublic(); }
ULONG STDMETHODCALLTYPE D11VertexDecl9::Release()
{
	bool del = false;
	const ULONG r = m_refs.ReleasePublic(del);
	if (del) delete this;
	return r;
}
void D11VertexDecl9::AddRefPrivate()  { m_refs.AddRefPrivate(); }
void D11VertexDecl9::ReleasePrivate() { if (m_refs.ReleasePrivate()) delete this; }

HRESULT STDMETHODCALLTYPE D11VertexDecl9::GetDevice(IDirect3DDevice9 **pp)
{
	if (!pp) return D3DERR_INVALIDCALL;
	*pp = m_dev;
	if (m_dev) m_dev->AddRef();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE D11VertexDecl9::GetDeclaration(D3DVERTEXELEMENT9 *pElement, UINT *pNumElements)
{
	if (pNumElements) *pNumElements = static_cast<UINT>(m_elems.size());
	if (pElement && !m_elems.empty())
		memcpy(pElement, m_elems.data(), m_elems.size() * sizeof(D3DVERTEXELEMENT9));
	return D3D_OK;
}

D11VertexShader9::D11VertexShader9(ProxyD3D11Device9 *dev, const DWORD *func, size_t dwords, TranspiledShader &&compiled)
	: m_dev(dev), m_compiled(std::move(compiled))
{
	if (m_dev) m_dev->AddRef();
	if (func && dwords) m_bytecode.assign(func, func + dwords);
}

D11VertexShader9::~D11VertexShader9()
{
	if (m_dev) {
		m_dev->DeferRelease(m_compiled.vs);
		m_dev->Release();
	} else if (m_compiled.vs) {
		m_compiled.vs->Release();
	}
}

HRESULT STDMETHODCALLTYPE D11VertexShader9::QueryInterface(REFIID riid, void **ppv)
{
	if (!ppv) return E_POINTER;
	if (riid == IID_IUnknown || riid == IID_IDirect3DVertexShader9) {
		*ppv = static_cast<IDirect3DVertexShader9 *>(this);
		AddRef();
		return S_OK;
	}
	*ppv = nullptr;
	return E_NOINTERFACE;
}

ULONG STDMETHODCALLTYPE D11VertexShader9::AddRef() { return m_refs.AddRefPublic(); }
ULONG STDMETHODCALLTYPE D11VertexShader9::Release()
{
	bool del = false;
	const ULONG r = m_refs.ReleasePublic(del);
	if (del) delete this;
	return r;
}
void D11VertexShader9::AddRefPrivate()  { m_refs.AddRefPrivate(); }
void D11VertexShader9::ReleasePrivate() { if (m_refs.ReleasePrivate()) delete this; }

HRESULT STDMETHODCALLTYPE D11VertexShader9::GetDevice(IDirect3DDevice9 **pp)
{
	if (!pp) return D3DERR_INVALIDCALL;
	*pp = m_dev;
	if (m_dev) m_dev->AddRef();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE D11VertexShader9::GetFunction(void *pData, UINT *pSizeOfData)
{
	const UINT bytes = static_cast<UINT>(m_bytecode.size() * sizeof(DWORD));
	if (pSizeOfData) *pSizeOfData = bytes;
	if (pData && bytes) memcpy(pData, m_bytecode.data(), bytes);
	return D3D_OK;
}

D11PixelShader9::D11PixelShader9(ProxyD3D11Device9 *dev, const DWORD *func, size_t dwords, TranspiledShader &&compiled)
	: m_dev(dev), m_compiled(std::move(compiled))
{
	if (m_dev) m_dev->AddRef();
	if (func && dwords) m_bytecode.assign(func, func + dwords);
}

D11PixelShader9::~D11PixelShader9()
{
	if (m_dev) {
		m_dev->DeferRelease(m_compiled.ps);
		m_dev->DeferRelease(m_compiled.psAlphaTest);
		m_dev->Release();
	} else {
		if (m_compiled.ps) m_compiled.ps->Release();
		if (m_compiled.psAlphaTest) m_compiled.psAlphaTest->Release();
	}
}

HRESULT STDMETHODCALLTYPE D11PixelShader9::QueryInterface(REFIID riid, void **ppv)
{
	if (!ppv) return E_POINTER;
	if (riid == IID_IUnknown || riid == IID_IDirect3DPixelShader9) {
		*ppv = static_cast<IDirect3DPixelShader9 *>(this);
		AddRef();
		return S_OK;
	}
	*ppv = nullptr;
	return E_NOINTERFACE;
}

ULONG STDMETHODCALLTYPE D11PixelShader9::AddRef() { return m_refs.AddRefPublic(); }
ULONG STDMETHODCALLTYPE D11PixelShader9::Release()
{
	bool del = false;
	const ULONG r = m_refs.ReleasePublic(del);
	if (del) delete this;
	return r;
}
void D11PixelShader9::AddRefPrivate()  { m_refs.AddRefPrivate(); }
void D11PixelShader9::ReleasePrivate() { if (m_refs.ReleasePrivate()) delete this; }

HRESULT STDMETHODCALLTYPE D11PixelShader9::GetDevice(IDirect3DDevice9 **pp)
{
	if (!pp) return D3DERR_INVALIDCALL;
	*pp = m_dev;
	if (m_dev) m_dev->AddRef();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE D11PixelShader9::GetFunction(void *pData, UINT *pSizeOfData)
{
	const UINT bytes = static_cast<UINT>(m_bytecode.size() * sizeof(DWORD));
	if (pSizeOfData) *pSizeOfData = bytes;
	if (pData && bytes) memcpy(pData, m_bytecode.data(), bytes);
	return D3D_OK;
}

D11Query9::D11Query9(ProxyD3D11Device9 *dev, D3DQUERYTYPE type) : m_dev(dev), m_type(type)
{
	if (m_dev) m_dev->AddRef();
}

D11Query9::~D11Query9()
{
	if (m_dev) m_dev->Release();
}

HRESULT STDMETHODCALLTYPE D11Query9::QueryInterface(REFIID riid, void **ppv)
{
	if (!ppv) return E_POINTER;
	if (riid == IID_IUnknown || riid == IID_IDirect3DQuery9) {
		*ppv = static_cast<IDirect3DQuery9 *>(this);
		AddRef();
		return S_OK;
	}
	*ppv = nullptr;
	return E_NOINTERFACE;
}

ULONG STDMETHODCALLTYPE D11Query9::Release()
{
	const ULONG r = static_cast<ULONG>(InterlockedDecrement(&m_ref));
	if (r == 0) delete this;
	return r;
}

HRESULT STDMETHODCALLTYPE D11Query9::GetDevice(IDirect3DDevice9 **pp)
{
	if (!pp) return D3DERR_INVALIDCALL;
	*pp = m_dev;
	if (m_dev) m_dev->AddRef();
	return D3D_OK;
}

HRESULT STDMETHODCALLTYPE D11Query9::GetData(void *pData, DWORD dwSize, DWORD)
{
	if (pData && dwSize > 0) {
		if (m_type == D3DQUERYTYPE_EVENT && dwSize >= sizeof(BOOL))
			*reinterpret_cast<BOOL *>(pData) = TRUE;
		else
			memset(pData, 0, dwSize);
	}
	return S_OK;
}

} // namespace mc::gfx
