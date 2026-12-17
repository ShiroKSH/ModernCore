// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "renderer_opt.h"

#include "../core/log.h"
#include "../core/patch.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

namespace mc::sim {

namespace {

struct AlphaLink {
	uint32_t   data0;
	uint32_t   data1;
	float      dist;
	AlphaLink *prev;
	AlphaLink *next;
};
static_assert(sizeof(AlphaLink) == 20, "GTA CLink<AlphaObjectInfo> must be 20 bytes");

struct AlphaLinkListPre {
	AlphaLink usedHead; // +0x00
	AlphaLink usedTail; // +0x14
	AlphaLink freeHead; // +0x28
	AlphaLink freeTail; // +0x3C
};

constexpr uint32_t kAlphaGrowSlabNodes = 256u;
constexpr uint32_t kAlphaGrowMaxSlabs  = 16u;
constexpr uint32_t kAlphaGrowMaxLists  = 8u;
struct AlphaGrowSlot {
	void      *list      = nullptr;
	uint32_t   slabCount = 0u;
	AlphaLink *slabs[kAlphaGrowMaxSlabs]{};
};
AlphaGrowSlot g_alphaGrow[kAlphaGrowMaxLists]{};

using ModelAsAtomicFn = uint8_t *(__fastcall *)(uint8_t *mi, void *edx);
using ModelGetTypeFn  = uint8_t(__fastcall *)(uint8_t *mi, void *edx);
using InsertSortedFn  = void *(__fastcall *)(void *list, void *edx, const void *item);
using InsertEntOrigFn = bool(__cdecl *)(uint8_t *ent, float dist);
using DnUpdateFn      = void(__cdecl *)(void *atomic, int force);

uintptr_t      g_miPtrsPre       = 0x00A9B0C8u;
uint32_t       g_miCountPre      = 20000u;
bool           g_unsignedIdPre   = false;
uintptr_t      g_preArrs[4]      = { 0x00B748F8u, 0x00B75898u, 0x00B74830u, 0x00B745D8u };
InsertSortedFn g_fnInsertSorted  = nullptr;

inline int32_t Rel32(const void *from, const void *to)
{
	return static_cast<int32_t>(reinterpret_cast<intptr_t>(to) - (reinterpret_cast<intptr_t>(from) + 5));
}

inline bool SafeMatch(uintptr_t addr, const uint8_t *expect, size_t len)
{
	return IsReadableRange(reinterpret_cast<const void *>(addr), len) &&
	       memcmp(reinterpret_cast<const void *>(addr), expect, len) == 0;
}

__forceinline void PreRenderEntityFiltered(uint8_t *ent, uint8_t *const *miPtrs, int32_t uvOff) noexcept
{
	const auto *vt = *reinterpret_cast<const uintptr_t *const *>(ent);
	const uintptr_t fn = vt[17];
	if (fn == 0x00535FA0u && (*reinterpret_cast<const uint32_t *>(ent + 0x1Cu) & 0x200000u) == 0u) {
		const int32_t id = g_unsignedIdPre
			? static_cast<int32_t>(*reinterpret_cast<const uint16_t *>(ent + 0x22u))
			: static_cast<int32_t>(*reinterpret_cast<const int16_t *>(ent + 0x22u));
		uint8_t *mi = (id >= 0 && static_cast<uint32_t>(id) < g_miCountPre) ? miPtrs[id] : nullptr;
		if (reinterpret_cast<uintptr_t>(mi) >= 0x10000u && *reinterpret_cast<const uint8_t *>(mi + 0x0Du) == 0u) {
			const auto *miVt = *reinterpret_cast<const uintptr_t *const *>(mi);
			const uint16_t mFlags = *reinterpret_cast<const uint16_t *>(mi + 0x12u);
			if ((mFlags & 1u) != 0u) {
				if (reinterpret_cast<ModelGetTypeFn>(miVt[4])(mi, nullptr) != 5u)
					return;
			} else if (uint8_t *atomMi = reinterpret_cast<ModelAsAtomicFn>(miVt[1])(mi, nullptr)) {
				uint8_t *atomic = *reinterpret_cast<uint8_t **>(atomMi + 0x1Cu);
				const bool hasUvAnim = (atomic != nullptr && uvOff > 0 &&
				                        *reinterpret_cast<const int32_t *>(atomic + uvOff) != 0);
				if (!hasUvAnim) {
					// Bit-exact inline of CEntity::PreRender (0x535FDC..0x536033) for static atomic buildings/LODs,
					// avoiding trampoline-less SMC memcpy/memset overhead on 0x535FA0.
					*reinterpret_cast<uint16_t *>(mi + 0x12u) = static_cast<uint16_t>(mFlags | 1u);
					uint8_t &alpha = *reinterpret_cast<uint8_t *>(mi + 0x0Cu);
					alpha = (alpha < 0xEFu) ? static_cast<uint8_t>(alpha + 0x10u) : 0xFFu;
					if (atomic)
						reinterpret_cast<DnUpdateFn>(0x005D7200u)(atomic, 0);
					return;
				}
			}
		}
	}
	reinterpret_cast<void(__fastcall *)(uint8_t *, void *)>(fn)(ent, nullptr);
}

void __cdecl FastPreRenderAll()
{
	static constexpr uintptr_t kCntAddrs[4] = { 0x00B76840u, 0x00B76844u, 0x00B76838u, 0x00B7683Cu };
	const auto *pGet = reinterpret_cast<const uint8_t *>(0x00403DA4u);
	if (pGet[0] == 0x8Bu && pGet[1] == 0x04u && pGet[2] == 0x85u) {
		uintptr_t liveArr = 0; memcpy(&liveArr, pGet + 3, 4);
		if (liveArr >= 0x10000u) g_miPtrsPre = liveArr;
	}
	uint8_t *const *const miPtrs = reinterpret_cast<uint8_t *const *>(g_miPtrsPre);
	const int32_t uvOff = *reinterpret_cast<const int32_t *>(0x00C9AB84u);

	for (int k = 0; k < 4; ++k) {
		const int32_t cnt = *reinterpret_cast<const int32_t *>(kCntAddrs[k]);
		auto *const *arr  = reinterpret_cast<uint8_t *const *>(g_preArrs[k]);
		for (int32_t i = 0; i < cnt; ++i) {
			if (uint8_t *ent = arr[i])
				PreRenderEntityFiltered(ent, miPtrs, uvOff);
		}
	}

	auto preRenderAlphaList = [&](uintptr_t headNextAddr, uintptr_t tailAddr) {
		auto *n = *reinterpret_cast<AlphaLink *const *>(headNextAddr);
		auto *const tail = reinterpret_cast<AlphaLink *>(tailAddr);
		while (n != tail) {
			if (n->data1 == 0x00732B40u && n->data0 != 0u) {
				auto *ent = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(n->data0));
				*reinterpret_cast<uint32_t *>(ent + 0x1Cu) &= 0xFFFDFFFFu;
				PreRenderEntityFiltered(ent, miPtrs, uvOff);
			}
			n = n->next;
		}
	};
	preRenderAlphaList(0x00C88130u, 0x00C88134u);
	preRenderAlphaList(0x00C88188u, 0x00C8818Cu);

	reinterpret_cast<void(__cdecl *)()>(0x006C4750u)();
	reinterpret_cast<void(__cdecl *)()>(0x00707FA0u)();
}

bool __cdecl HkInsertEntityIntoSortedListFast(uint8_t *ent, float dist)
{
	// Forward CObjects ((m_nType & 7) == 4) to 0x734570 so third-party CObject hooks run identically.
	if (!ent || ((ent[0x36] & 7u) == 4u) || !g_fnInsertSorted)
		return reinterpret_cast<InsertEntOrigFn>(0x00734570u)(ent, dist);

	const int32_t id = g_unsignedIdPre
		? static_cast<int32_t>(*reinterpret_cast<const uint16_t *>(ent + 0x22u))
		: static_cast<int32_t>(*reinterpret_cast<const int16_t *>(ent + 0x22u));
	const int32_t specialId = static_cast<int32_t>(*reinterpret_cast<const uint16_t *>(0x008CD6F4u));

	AlphaLink item{};
	item.data0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(ent));
	item.data1 = 0x00732B40u;
	item.dist  = dist;
	if (id == specialId && g_fnInsertSorted(reinterpret_cast<void *>(0x00C881D0u), nullptr, &item) != nullptr)
		return true;

	void *list = ((*reinterpret_cast<const uint32_t *>(ent + 0x1Cu) & 0x100000u) != 0u)
		? reinterpret_cast<void *>(0x00C88178u)
		: reinterpret_cast<void *>(0x00C88120u);
	return g_fnInsertSorted(list, nullptr, &item) != nullptr;
}

} // namespace

int InstallRendererPreAndInsertOpt(uintptr_t modelInfoPtrs, bool unsignedId, void *insertSortedFn)
{
	const ModelInfoTable probed = ProbeModelInfoTable();
	g_miPtrsPre     = modelInfoPtrs;
	g_unsignedIdPre = unsignedId;
	if (g_miPtrsPre == 0x00A9B0C8u && probed.ptrs &&
	    reinterpret_cast<uintptr_t>(probed.ptrs) != 0x00A9B0C8u) {
		g_miPtrsPre     = reinterpret_cast<uintptr_t>(probed.ptrs);
		g_unsignedIdPre = probed.uint16Index;
	}
	if (g_miPtrsPre == 0x00A9B0C8u) {
		g_miCountPre = 20000u;
	} else {
		g_miCountPre = (probed.count > 0) ? static_cast<uint32_t>(probed.count) : 20000u;
	}
	g_fnInsertSorted = reinterpret_cast<InsertSortedFn>(insertSortedFn);

	int done = 0;

	// 1. Full CRenderer::PreRender (0x553910) replacement covering all 4 arrays + both alpha lists.
	static constexpr uint8_t kSigPreRnd[14]  = { 0xA1, 0x40, 0x68, 0xB7, 0x00, 0x53, 0x56, 0x33, 0xF6, 0x85, 0xC0, 0x57, 0x7E, 0x18 };
	static constexpr uint8_t kSigArrOp[3]    = { 0x8B, 0x0C, 0xB5 };
	static constexpr uint8_t kSigPreTail[6]  = { 0x8B, 0x35, 0x30, 0x81, 0xC8, 0x00 };
	static constexpr uint8_t kSigPreEnd[10]  = { 0xE8, 0x4F, 0x0D, 0x17, 0x00, 0x5F, 0x5E, 0x5B, 0xE9, 0x97 };
	if (SafeMatch(0x00553910u, kSigPreRnd, sizeof(kSigPreRnd)) &&
	    SafeMatch(0x00553999u, kSigPreTail, sizeof(kSigPreTail)) &&
	    SafeMatch(0x005539FCu, kSigPreEnd, sizeof(kSigPreEnd)) &&
	    SafeMatch(0x00553920u, kSigArrOp, 3) && SafeMatch(0x00553941u, kSigArrOp, 3) &&
	    SafeMatch(0x00553962u, kSigArrOp, 3) && SafeMatch(0x00553983u, kSigArrOp, 3)) {
		static constexpr uintptr_t kArrOps[4] = { 0x00553923u, 0x00553944u, 0x00553965u, 0x00553986u };
		for (int k = 0; k < 4; ++k)
			memcpy(&g_preArrs[k], reinterpret_cast<const void *>(kArrOps[k]), 4);
		uint8_t jmp[5] = { 0xE9u, 0, 0, 0, 0 };
		const int32_t rel = Rel32(reinterpret_cast<const void *>(0x00553910u), reinterpret_cast<const void *>(&FastPreRenderAll));
		memcpy(jmp + 1, &rel, 4);
		if (PatchBytes(0x00553910u, nullptr, jmp, 5))
			done |= 1;
	}

	// 2. Patch the 4 GTA call sites to CVisibilityPlugins::InsertEntityIntoSortedList (0x734570)
	//    so non-CObjects bypass third-party 7B SMC hooks while CObjects forward identically.
	int insSites = 0;
	if (g_fnInsertSorted) {
		static constexpr uintptr_t kCallSites[4] = { 0x005534D1u, 0x0055350Cu, 0x0055455Au, 0x00553C45u };
		for (uintptr_t at : kCallSites) {
			uint8_t before[5] = { 0xE8u, 0, 0, 0, 0 };
			const int32_t r0 = Rel32(reinterpret_cast<const void *>(at), reinterpret_cast<const void *>(0x00734570u));
			memcpy(before + 1, &r0, 4);
			if (!SafeMatch(at, before, 5)) continue;
			uint8_t after[5] = { 0xE8u, 0, 0, 0, 0 };
			const int32_t r1 = Rel32(reinterpret_cast<const void *>(at), reinterpret_cast<const void *>(&HkInsertEntityIntoSortedListFast));
			memcpy(after + 1, &r1, 4);
			if (PatchBytes(at, before, after, 5)) ++insSites;
		}
	}
	if (insSites > 0) done |= (insSites << 4);
	LogInfo("RendererOpt [Pre/Ins]: PreRndFull=%d InsertFastSites=%d/4", (done & 1), insSites);
	return done;
}

void *GrowAlphaLinkFreeList(void *listVoid)
{
	if (!listVoid) return nullptr;
	AlphaGrowSlot *slot = nullptr;
	for (uint32_t i = 0; i < kAlphaGrowMaxLists; ++i) {
		if (g_alphaGrow[i].list == listVoid) { slot = &g_alphaGrow[i]; break; }
	}
	if (!slot) {
		for (uint32_t i = 0; i < kAlphaGrowMaxLists; ++i) {
			if (!g_alphaGrow[i].list) { g_alphaGrow[i].list = listVoid; slot = &g_alphaGrow[i]; break; }
		}
	}
	if (!slot || slot->slabCount >= kAlphaGrowMaxSlabs) return nullptr;
	auto *nodes = static_cast<AlphaLink *>(calloc(kAlphaGrowSlabNodes, sizeof(AlphaLink)));
	if (!nodes) return nullptr;
	// Splice 256 new intrusive nodes into freeHead <-> freeTail without touching list->links (+0x50),
	// preserving CLinkList::Clear (0x733F40) and CVisibilityPlugins::Shutdown delete[] (0x732EB0).
	auto *al = static_cast<AlphaLinkListPre *>(listVoid);
	AlphaLink *head = &al->freeHead;
	AlphaLink *tail = head->next;
	nodes[0].prev = head;
	head->next    = &nodes[0];
	for (uint32_t i = 0; i + 1u < kAlphaGrowSlabNodes; ++i) {
		nodes[i].next     = &nodes[i + 1u];
		nodes[i + 1u].prev = &nodes[i];
	}
	nodes[kAlphaGrowSlabNodes - 1u].next = tail;
	if (tail) tail->prev = &nodes[kAlphaGrowSlabNodes - 1u];
	slot->slabs[slot->slabCount++] = nodes;
	if (slot->slabCount == 1u)
		LogInfo("AlphaListGrow: list=%p +%u nodes (dynamic slab expansion)", listVoid, kAlphaGrowSlabNodes);
	return &nodes[0];
}

} // namespace mc::sim
