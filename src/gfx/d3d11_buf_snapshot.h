// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <d3d9.h>
#include <d3d11.h>
#include <stdint.h>
#include <vector>

namespace mc::gfx {

struct BufValidSpan {
	uint32_t start = 0;
	uint32_t end   = 0;
};

struct BufCachedSlice {
	uint32_t gen       = 0;
	uint32_t srcStart  = 0;
	uint32_t srcEnd    = 0;
	uint32_t upByteOff = 0;
	uint32_t stride    = 0;
};

// Per-Sim-frame replay buffer state & CPU shadow for zero-Map ReplayCL promotion.
struct DynBufReplayInfo {
	ID3D11Buffer               *buf                     = nullptr;
	uint32_t                    uploadCount             = 0;
	uint32_t                    discardCount            = 0;
	uint32_t                    gen                     = 0;
	uint32_t                    lastArenaOff            = 0xFFFFFFFFu;
	uint32_t                    lastDstOff              = 0;
	uint32_t                    lastSize                = 0;
	bool                        isDynamic               = false;
	bool                        unsafe                  = false;
	bool                        needsReplaySnapshot     = false;
	bool                        skipSimUpload           = false;
	bool                        simUploadSkipped        = false;
	bool                        everPromoted            = false;
	bool                        hasUnpromotedReplayDraw = false;
	std::vector<uint8_t>        shadowCpu;
	std::vector<BufValidSpan>   validSpans;
	std::vector<BufCachedSlice> cachedSlices;
};

struct UpDrawSpan {
	uint32_t cmdOff     = 0;
	uint32_t baseVert   = 0;
	uint32_t startIdx   = 0;
	uint32_t tileMask   = 0xFFFFFFFFu;
	uint32_t tagBaseIdx = UINT32_MAX;
	uint32_t vbStride   = 0;
	uint8_t  useUpVb    = 0;
	uint8_t  pad[3]     = {};
};

struct DynPrimSpan {
	uint32_t cmdOff     = 0;
	uint32_t baseVert   = 0;
	uint32_t vertCount  = 0;
	uint32_t stride     = 0;
	uint32_t tileMask   = 0xFFFFFFFFu;
	uint32_t tagBaseIdx = UINT32_MAX;
	uint16_t primType   = 4u; // D3DPT_TRIANGLELIST
	uint16_t primCount  = 0u; // non-zero only for uncoalesced TRIANGLEFAN/general draws
};

struct DynIdxSpan {
	uint32_t    cmdOff     = 0;
	uint32_t    startIdx   = 0;
	uint32_t    stride     = 0;
	uint32_t    tileMask   = 0xFFFFFFFFu;
	uint32_t    tagBaseIdx = UINT32_MAX;
	INT         drawBaseV  = 0;
	DXGI_FORMAT ibFmt      = DXGI_FORMAT_R16_UINT;
	uint8_t     useUpVb    = 0;
	uint8_t     useUpIb    = 0;
	uint8_t     pad[2]     = {};
};

} // namespace mc::gfx
