// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <d3d11.h>
#include <stdint.h>
#include <vector>

namespace mc::gfx {

struct TexArrayHandle {
	static constexpr uint16_t kInvalidBucket = 0xFFFFu;
	uint16_t bucketId = kInvalidBucket;
	uint16_t sliceIdx = 0;

	bool Valid() const { return bucketId != kInvalidBucket; }
};

// [RenderThread] Texture2DArray pool bucketing power-of-2 BC1/BC2/BC3/BGRA8 textures
// by (DXGI_FORMAT, width, height, mipCount), up to 2048 slices per D3D11 array.
class TexArrayPool {
public:
	static constexpr uint32_t kMaxBuckets        = 256u;
	static constexpr uint32_t kMaxBucketsCompact = 128u;
	static constexpr uint32_t kMaxSlices         = 512u;

	void Init(ID3D11Device *dev, ID3D11DeviceContext *ctx, bool compact = false);
	void SetMipGenPipeline(ID3D11VertexShader *vs, ID3D11PixelShader *ps, ID3D11SamplerState *smp,
	                       ID3D11BlendState *bs, ID3D11DepthStencilState *ds, ID3D11RasterizerState *rs);
	void Shutdown();
	void TrimUnused();
	void BeginFrame();

	// Copies valid uploaded texture mips GPU-side into a matching Texture2DArray bucket (or returns invalid if non-arrayable).
	TexArrayHandle ResolveOrUpload(ID3D11Texture2D *srcTex, uint64_t uniqueKey, uint32_t contentRev, uint32_t validMips = 0);
	void           Evict(uint64_t uniqueKey);

	uint32_t                  BucketCount() const { return static_cast<uint32_t>(m_buckets.size()); }
	ID3D11ShaderResourceView *BucketSrv(uint32_t bucketId) const;
	uint32_t                  TotalSlicesUsed() const;
	uint32_t                  Epoch() const { return m_epoch; }

private:
	struct BucketKey {
		DXGI_FORMAT fmt;
		uint16_t    w;
		uint16_t    h;
		uint16_t    mips;
		uint16_t    pad;

		bool operator==(const BucketKey &o) const
		{
			return fmt == o.fmt && w == o.w && h == o.h && mips == o.mips;
		}
	};

	struct Bucket {
		BucketKey                 key{};
		ID3D11Texture2D          *tex = nullptr;
		ID3D11ShaderResourceView *srv = nullptr;
		uint32_t                  capacity        = 0;
		uint32_t                  used            = 0;
		uint32_t                  emptySinceFrame = 0;
		std::vector<uint16_t>     freeSlices;
	};

	struct Entry {
		TexArrayHandle handle{};
		uint32_t       rev = 0;
		uint16_t       texMips = 0;
		uint16_t       pad = 0;
	};

	struct EntrySlot {
		uint64_t key   = 0;
		Entry    val{};
		uint8_t  state = 0; // 0=empty, 1=occupied, 2=tombstone
	};

	static size_t HashKey(uint64_t k)
	{
		k ^= k >> 30; k *= 0xBF58476D1CE4E5B9ull;
		k ^= k >> 27; k *= 0x94D049BB133111EBull;
		k ^= k >> 31;
		return static_cast<size_t>(k);
	}
	EntrySlot  *FindSlot(uint64_t key);
	void        InsertEntry(uint64_t key, const Entry &e);
	void        EraseSlot(EntrySlot *s);
	void        RehashEntries(size_t newCap);

	static bool IsBucketable(const D3D11_TEXTURE2D_DESC &d);
	bool        AllocBucket(Bucket &b);
	void        CopyMipsToSlice(const Bucket &b, uint16_t slice, ID3D11Texture2D *srcTex);
	bool        CopyWithGpuMipGen(const Bucket &b, uint16_t slice, ID3D11Texture2D *srcTex, DXGI_FORMAT srcFmt);
	void        ReleaseMipScratch();

	ID3D11Device                          *m_dev = nullptr;
	ID3D11DeviceContext                   *m_ctx = nullptr;
	ID3D11VertexShader                    *m_mipVs   = nullptr;
	ID3D11PixelShader                     *m_mipPs   = nullptr;
	ID3D11SamplerState                    *m_mipSmp  = nullptr;
	ID3D11BlendState                      *m_mipBs   = nullptr;
	ID3D11DepthStencilState               *m_mipDs   = nullptr;
	ID3D11RasterizerState                 *m_mipRs   = nullptr;
	ID3D11Texture2D                       *m_mipTex  = nullptr;
	ID3D11RenderTargetView                *m_mipRtv  = nullptr;
	ID3D11ShaderResourceView              *m_mipSrv  = nullptr;
	uint16_t                               m_mipW = 0, m_mipH = 0, m_mipLvls = 0;
	std::vector<Bucket>                    m_buckets;
	std::vector<EntrySlot>                 m_entrySlots;
	uint32_t                               m_entryUsed       = 0;
	uint32_t                               m_entryTombs      = 0;
	uint32_t                               m_epoch           = 1;
	uint32_t                               m_frameNum        = 0;
	uint32_t                               m_framePromotions = 0;
	uint32_t                               m_frameGrows      = 0;
	bool                                   m_compact         = false;
	uint64_t                               m_lastKey         = 0;
	uint32_t                               m_lastRev         = 0;
	uint32_t                               m_lastValidMips   = 0xFFFFFFFFu;
	TexArrayHandle                         m_lastHandle{};
};

} // namespace mc::gfx
