// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "d3d11_device9.h"
#include "../core/sentinel.h"

namespace mc::gfx {

bool ProxyD3D11Device9::OnSetRenderTargetOffscreen(D11Surface9 *newRt)
{
	const uint64_t fid = m_frameId.load(std::memory_order_relaxed);
	if (newRt && newRt != m_mainColor) {
		const bool noIso = newRt->m_noOffscreenIso ||
		                   (newRt->OwnerTex() && newRt->OwnerTex()->m_noOffscreenIso);
		const bool haz = noIso || (newRt->m_mainCmdWriteFrame == fid) ||
		                 (newRt->OwnerTex() && (newRt->OwnerTex()->m_mainCmdWriteFrame == fid ||
		                                        newRt->OwnerTex()->m_mainCmdReadFrame == fid));
		if (!m_savedMainCmd) {
			if (!haz && m_curCmd && m_mainColorDirtyThisFrame) {
				m_savedMainCmd = m_curCmd;
				m_curCmd       = &m_offscreenCmd;
				if (!m_offscreenDirty)
					m_offscreenCmd.Reset(0x80000000u | (++m_offscreenSeq));
				EmitTargets();
				m_needPodSync = true;
				ReplayAllStateToCmd();
				return true;
			}
			return false;
		}
		if (haz) {
			AbortOffscreenIsoToMain();
			return true;
		}
		return false;
	}
	if (m_savedMainCmd) {
		ExitOffscreenIso();
		return true;
	}
	return false;
}

void ProxyD3D11Device9::ExitOffscreenIso()
{
	if (!m_savedMainCmd)
		return;
	if (m_offscreenCmd.CmdBytes() > 0u)
		m_offscreenDirty = true;
	m_curCmd       = m_savedMainCmd;
	m_savedMainCmd = nullptr;
	EmitTargets();
	m_needPodSync = true;
	ReplayAllStateToCmd();
}

void ProxyD3D11Device9::FlushOffscreenCmdIfDirty()
{
	if (m_savedMainCmd)
		ExitOffscreenIso();
	if (!m_offscreenDirty)
		return;
	if (m_offscreenCmd.CmdBytes() > 0u)
		m_presenter.ExecuteOffscreenCmdSync(m_offscreenCmd, m_mainColor ? m_mainColor->Rtv() : nullptr);
	m_offscreenCmd.Reset(0u);
	m_offscreenDirty = false;
}

void ProxyD3D11Device9::AbortOffscreenIsoToMain()
{
	if (!m_savedMainCmd)
		return;
	if (m_curRT && m_curRT != m_mainColor) {
		m_curRT->m_noOffscreenIso = true;
		if (m_curRT->OwnerTex()) m_curRT->OwnerTex()->m_noOffscreenIso = true;
	}
	m_curCmd       = m_savedMainCmd;
	m_savedMainCmd = nullptr;
	FlushRetainedIfPending();
	if (m_curCmd && m_curCmd->CmdBytes() > 0u && m_curSlot >= 0) {
		SyncHeldDeviceRefs();
		m_presenter.BeginSubmitSlotWithSync(
			m_curSlot, m_mainColor ? m_mainColor->Rtv() : nullptr, &m_deferQueue,
			m_frameId.load(std::memory_order_relaxed), false,
			[](void *, ID3D11Device *, ID3D11DeviceContext *) {}, nullptr);
		m_curCmd = &m_presenter.AcquireWriteSlot(m_curSlot);
		m_suppressReplayThisFrame = true;
		m_presenter.WaitSyncDone();
	}
	if (m_offscreenCmd.CmdBytes() > 0u)
		m_presenter.ExecuteOffscreenCmdSync(m_offscreenCmd, m_mainColor ? m_mainColor->Rtv() : nullptr);
	m_offscreenCmd.Reset(0u);
	m_offscreenDirty = false;
	EmitTargets();
	m_needPodSync = true;
	ReplayAllStateToCmd();
}

void ProxyD3D11Device9::CheckOffscreenDrawHazard(bool usesVb, bool usesIb)
{
	if (!m_savedMainCmd)
		return;
	const uint64_t fid = m_frameId.load(std::memory_order_relaxed);
	const void *const tex2dVt = D11Texture9::StaticVtbl();
	for (int i = 0; i < 8; ++i) {
		if (!m_tex[i]) continue;
		if (tex2dVt && *reinterpret_cast<const void * const *>(m_tex[i]) == tex2dVt) {
			if (static_cast<D11Texture9 *>(m_tex[i])->m_mainCmdWriteFrame == fid) {
				AbortOffscreenIsoToMain();
				return;
			}
		}
	}
	if (usesVb) {
		for (int i = 0; i < 4; ++i) {
			if (m_vb[i] && m_vb[i]->m_mainCmdWriteFrame == fid) {
				AbortOffscreenIsoToMain();
				return;
			}
		}
	}
	if (usesIb && m_ib && m_ib->m_mainCmdWriteFrame == fid)
		AbortOffscreenIsoToMain();
}

bool ProxyD3D11Device9::CheckOffscreenStretchRect(D11Surface9 *src, D11Surface9 *dst, FrameCmdBuffer *&outCmd)
{
	const uint64_t fid = m_frameId.load(std::memory_order_relaxed);
	if (src == m_mainColor) {
		m_mainColorCopied = true;
		if (m_savedMainCmd)
			AbortOffscreenIsoToMain();
		outCmd = &Cmd();
		return false;
	}
	if (!m_savedMainCmd && m_offscreenDirty && src && src->m_offCmdWriteFrame == fid && dst != m_mainColor) {
		if (dst) {
			dst->MarkGpuWritten();
			dst->m_offCmdWriteFrame = fid;
		}
		outCmd = &m_offscreenCmd;
		return true;
	}
	if (m_savedMainCmd && src &&
	    (src->m_mainCmdWriteFrame == fid || (src->OwnerTex() && src->OwnerTex()->m_mainCmdWriteFrame == fid))) {
		AbortOffscreenIsoToMain();
	}
	outCmd = &Cmd();
	return false;
}

bool ProxyD3D11Device9::TryReadbackFromOffscreenIso(D11Surface9 *surf, uint32_t w, uint32_t h,
                                                    uint32_t rbPitch, uint8_t *rbDst, bool &outOk)
{
	const uint64_t fid = m_frameId.load(std::memory_order_relaxed);
	if (!surf || surf == m_mainColor || surf->m_offCmdWriteFrame != fid)
		return false;
	if (!m_savedMainCmd && !m_offscreenDirty)
		return false;
	struct OffRbCtx {
		D3D11Presenter  *pres;
		ID3D11Texture2D *tex;
		uint32_t         subres, w, h, dstPitch;
		uint8_t         *dst;
		bool             ok;
	} rctx{ &m_presenter, surf->D3DTex(), surf->Subresource(), w, h, rbPitch, rbDst, false };
	m_presenter.ExecuteOffscreenCmdSync(
		m_offscreenCmd, m_mainColor ? m_mainColor->Rtv() : nullptr,
		[](void *u, ID3D11Device *dev, ID3D11DeviceContext *dctx) {
			auto *c = static_cast<OffRbCtx *>(u);
			c->ok = c->pres->ExecuteReadbackNow(dev, dctx, c->tex, c->subres, c->w, c->h, c->dst, c->dstPitch);
		}, &rctx);
	m_offscreenCmd.Reset(0x80000000u | (++m_offscreenSeq));
	m_offscreenDirty = false;
	if (m_savedMainCmd) {
		EmitTargets();
		m_needPodSync = true;
		ReplayAllStateToCmd();
	}
	outOk = rctx.ok;
	return true;
}

} // namespace mc::gfx
