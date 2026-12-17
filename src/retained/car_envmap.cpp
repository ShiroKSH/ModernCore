// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "car_envmap.h"
#include "../core/gta_addrs.h"
#include "../core/log.h"
#include "../core/patch.h"
#include "../core/sentinel.h"
#include "../gfx/d3d11_device9.h"

#include <algorithm>
#include <math.h>
#include <string.h>

namespace mc::retained {

namespace {

using FrameGetLtmFn = rw::RwMatrix *(__cdecl *)(rw::RwFrame *frame);

// Verified GTA:SA 1.0 US CCustomCarEnvMapPipeline material plugin structs (gta_sa.exe 0x005D9900).
struct CustomEnvMapPipeMaterialData {
	int8_t         scaleX;
	int8_t         scaleY;
	int8_t         transSclX;
	int8_t         transSclY;
	uint8_t        shininess; // movzx * (1/255.0f)
	uint8_t        pad;
	uint16_t       renderFrame;
	rw::RwTexture *texture;
};
static_assert(sizeof(CustomEnvMapPipeMaterialData) == 0x0C, "CustomEnvMapPipeMaterialData size mismatch");

struct CustomSpecMapPipeMaterialData {
	float          specularity;
	rw::RwTexture *texture;
};
static_assert(sizeof(CustomSpecMapPipeMaterialData) == 0x08, "CustomSpecMapPipeMaterialData size mismatch");

uint16_t FloatToHalf(float f)
{
	uint32_t x = 0;
	memcpy(&x, &f, 4);
	const uint32_t sign = (x >> 16u) & 0x8000u;
	int32_t  exp  = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127;
	uint32_t mant = x & 0x007FFFFFu;
	if (exp == 128 && mant != 0u) return 0u; // NaN -> 0
	if (exp < -14) return static_cast<uint16_t>(sign);
	// Round-to-nearest with carry into exponent before overflow clamp.
	mant += 0x00001000u;
	if (mant & 0x00800000u) { mant = 0u; ++exp; }
	if (exp > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
	return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 15) << 10u) | (mant >> 13u));
}

uint32_t PackHalf2(float a, float b)
{
	return static_cast<uint32_t>(FloatToHalf(a)) | (static_cast<uint32_t>(FloatToHalf(b)) << 16u);
}

int32_t ReadCachedOffset(uintptr_t addr, int32_t &slot)
{
	if (slot < 0) {
		int32_t v = 0;
		if (SafeReadBytes(reinterpret_cast<const void *>(addr), &v, 4) && v > 0)
			slot = v;
		else
			slot = 0;
	}
	return slot;
}

mc::gfx::D11Texture9 *ExtractEnvProxyTexture(mc::gfx::ProxyD3D11Device9 *dev, const rw::RwTexture *rwTex)
{
	if (!dev || reinterpret_cast<uintptr_t>(rwTex) < 0x10000u || !rwTex->raster)
		return nullptr;
	static int32_t s_extOff = -1;
	const int32_t extOff = ReadCachedOffset(gta::kRwD3D9RasterExtOffset, s_extOff);
	if (extOff <= 0 || reinterpret_cast<uintptr_t>(rwTex->raster) < 0x10000u)
		return nullptr;
	const auto *ext = reinterpret_cast<const rw::RwD3D9RasterExt *>(
		reinterpret_cast<const uint8_t *>(rwTex->raster) + extOff);
	if (!ext->texture)
		return nullptr;
	auto *d3dTex = static_cast<IDirect3DTexture9 *>(ext->texture);
	IDirect3DDevice9 *rwDev = *reinterpret_cast<IDirect3DDevice9 *const *>(gta::kRwD3D9Device);
	bool swapped = false;
	return dev->ResolveExternalTexture(d3dTex, rwDev, swapped, true);
}

// Per-atomic EnvMap2 scroll tracker matching GTA:SA CalcEnvMapUV2 (0x005D8590..0x005D8862) without touching GTA pools.
struct EnvMap2ScrollSlot {
	uintptr_t key     = 0;
	uint64_t  frameId = UINT64_MAX;
	float     curMapX = 0.0f;
	float     prevX   = 0.0f;
	float     prevY   = 0.0f;
};
constexpr uint32_t kEnv2Slots = 512u;
EnvMap2ScrollSlot g_env2Slots[kEnv2Slots]{};

float EvalTriWave(float val, float scl)
{
	const float inv = 1.0f / scl;
	const float q   = val * inv;
	if (!isfinite(q) || fabsf(q) >= 8388608.0f) return 0.0f;
	const int32_t k = static_cast<int32_t>(q);
	float f = fabsf((static_cast<float>(k) * scl - val) * inv);
	if ((k & 1) == 0) f = 1.0f - f;
	return f;
}

void CalcEnvMapUV2Exact(const CarAtomicEnvCtx &ctx, const CustomEnvMapPipeMaterialData &env,
                        uint64_t frameId, float &outU2, float &outV2)
{
	// Track accumulated horizontal reflection scroll curMapX per atomic (updated at most once per Sim frame).
	const uintptr_t key = reinterpret_cast<uintptr_t>(ctx.atomic);
	uint32_t h = static_cast<uint32_t>((key >> 4u) ^ (key >> 13u)) & (kEnv2Slots - 1u);
	EnvMap2ScrollSlot *slot = nullptr;
	uint32_t oldestIdx = h;
	uint64_t oldestFid = UINT64_MAX;
	for (uint32_t p = 0; p < 16u; ++p) {
		const uint32_t idx = (h + p) & (kEnv2Slots - 1u);
		if (g_env2Slots[idx].key == key) { slot = &g_env2Slots[idx]; break; }
		if (g_env2Slots[idx].key == 0u)  { slot = &g_env2Slots[idx]; slot->key = key; slot->frameId = UINT64_MAX; break; }
		if (g_env2Slots[idx].frameId < oldestFid) { oldestFid = g_env2Slots[idx].frameId; oldestIdx = idx; }
	}
	if (!slot) {
		slot = &g_env2Slots[oldestIdx];
		slot->key = key;
		slot->frameId = UINT64_MAX;
	}
	if (slot->frameId == UINT64_MAX) {
		slot->curMapX = 0.0f;
		slot->prevX   = ctx.envPos[0];
		slot->prevY   = ctx.envPos[1];
		slot->frameId = frameId;
	} else if (slot->frameId != frameId) {
		const float sclX = static_cast<float>(env.transSclX) * 6.25f;
		const float sclY = static_cast<float>(env.transSclY) * 6.25f;
		if (fabsf(sclX) > 1e-4f && fabsf(sclY) > 1e-4f) {
			const float curSum  = EvalTriWave(ctx.envPos[0], sclX) + EvalTriWave(ctx.envPos[1], sclY);
			const float prevSum = EvalTriWave(slot->prevX,   sclX) + EvalTriWave(slot->prevY,   sclY);
			const float delta   = fabsf(curSum - prevSum);
			const float mx = ctx.envPos[0] - slot->prevX;
			const float my = ctx.envPos[1] - slot->prevY;
			const float m2 = mx * mx + my * my;
			bool reverse = false;
			if (m2 > 0.0f) {
				const float upLenSq = ctx.envUp[0] * ctx.envUp[0] + ctx.envUp[1] * ctx.envUp[1] + ctx.envUp[2] * ctx.envUp[2];
				if (upLenSq > 1e-8f)
					reverse = ((mx * ctx.envUp[0] + my * ctx.envUp[1]) < 0.0f);
			}
			if (reverse) {
				slot->curMapX -= delta;
				if (slot->curMapX < 0.0f) slot->curMapX += 1.0f;
			} else {
				slot->curMapX += delta;
				if (slot->curMapX >= 1.0f) slot->curMapX -= 1.0f;
			}
		}
		slot->prevX   = ctx.envPos[0];
		slot->prevY   = ctx.envPos[1];
		slot->frameId = frameId;
	}
	outU2 = -slot->curMapX;

	// Exact gta_sa.exe 0x005D87EA..0x005D885A: vertical reflection tilt from refLtm->at (0 on flat road).
	float v2 = ctx.envAt[0] + ctx.envAt[1];
	if (v2 > 0.1f) v2 = 0.1f;
	else if (v2 < 0.0f) v2 = 0.0f;
	if (ctx.envAt[1] < 0.0f) v2 = 1.0f - v2;
	outV2 = v2;
}

} // namespace

uint32_t PackSurfPropsHalf2(float diffuse, float ambient)
{
	const float d = isfinite(diffuse) ? (std::max)(0.0f, (std::min)(4.0f, diffuse)) : 1.0f;
	const float a = isfinite(ambient) ? (std::max)(0.0f, (std::min)(4.0f, ambient)) : 1.0f;
	return PackHalf2(d, a);
}

void BeginCarAtomicEnv(const rw::RpAtomic *atomic, const rw::RwMatrix *ltm, CarAtomicEnvCtx &out)
{
	out = CarAtomicEnvCtx{};
	if (!atomic || !ltm)
		return;

	const float envMult = *reinterpret_cast<const float *>(gta::kCarEnvMapLightMult);
	out.specIntensity   = envMult * 1.85f;
	out.fxQuality       = *reinterpret_cast<const int32_t *>(gta::kFxQualityAddr);

	static int32_t s_visAtmOff = -1;
	const int32_t visOff = ReadCachedOffset(gta::kVisAtomicPluginOff, s_visAtmOff);
	if (visOff > 0) {
		const uint16_t atomicId = *reinterpret_cast<const uint16_t *>(
			reinterpret_cast<const uint8_t *>(atomic) + visOff + 2);
		out.noReflections = (atomicId & 0x6000u) != 0u;
	}

	// Match CalcEnvMapUV1 (0x005D84D7): use clump root frame LTM position when attached to a clump.
	const rw::RwMatrix *refLtm = ltm;
	if (atomic->clump && reinterpret_cast<uintptr_t>(atomic->clump) >= 0x10000u) {
		const auto *clumpObj = static_cast<const rw::RwObject *>(atomic->clump);
		if (clumpObj->parent && reinterpret_cast<uintptr_t>(clumpObj->parent) >= 0x10000u) {
			auto fnGetLtm = reinterpret_cast<FrameGetLtmFn>(gta::kRwFrameGetLtm);
			if (const rw::RwMatrix *cLtm = fnGetLtm(static_cast<rw::RwFrame *>(clumpObj->parent)))
				refLtm = cLtm;
		}
	}
	out.atomic    = atomic;
	out.envPos[0] = refLtm->pos.x;
	out.envPos[1] = refLtm->pos.y;
	out.envPos[2] = refLtm->pos.z;
	out.envUp[0]  = refLtm->up.x;
	out.envUp[1]  = refLtm->up.y;
	out.envUp[2]  = refLtm->up.z;
	out.envAt[0]  = refLtm->at.x;
	out.envAt[1]  = refLtm->at.y;
	out.envAt[2]  = refLtm->at.z;
	out.valid     = true;
}

bool IsCarMaterialRetainedSupported(const rw::RpMaterial *mat, uint32_t /*geomFlags*/)
{
	if (!mat) return true;
	if (reinterpret_cast<uintptr_t>(mat) < 0x10000u || mat->pipeline != nullptr) return false;
	return true;
}

bool FillCarMaterialRetained(mc::gfx::ProxyD3D11Device9 *dev, const CarAtomicEnvCtx &ctx,
                             const rw::RpMaterial *mat, uint32_t geomFlags, bool useLighting,
                             rw::RwRGBA &ioMatCol, uint32_t &ioFlags,
                             mc::gfx::RetainedDrawSubmit &ioItem)
{
	if (!mat || !ctx.valid)
		return true;

	// GTA:SA CustomPipeRenderCB (0x005D9E43..0x005D9EB5): zero out 8 un-remapped paint/headlight placeholder colors.
	if (useLighting) {
		const uint32_t bgr = static_cast<uint32_t>(ioMatCol.r) |
		                     (static_cast<uint32_t>(ioMatCol.g) << 8u) |
		                     (static_cast<uint32_t>(ioMatCol.b) << 16u);
		if (bgr == 0xAF00FFu || bgr == 0x00FFB9u || bgr == 0x00FF3Cu || bgr == 0x003CFFu ||
		    bgr == 0x00AFFFu || bgr == 0xC8FF00u || bgr == 0xFF00FFu || bgr == 0xFFFF00u) {
			ioMatCol.r = 0u;
			ioMatCol.g = 0u;
			ioMatCol.b = 0u;
		}
		const float dProp = isfinite(mat->surfaceProps.diffuse)
			? (std::max)(0.0f, (std::min)(4.0f, mat->surfaceProps.diffuse)) : 1.0f;
		const float aProp = isfinite(mat->surfaceProps.ambient)
			? (std::max)(0.0f, (std::min)(4.0f, mat->surfaceProps.ambient)) : 1.0f;
		ioItem.surfPropPack = PackHalf2(dProp, aProp);
		ioFlags |= 512u; // kFlagCarSurfProps
	}

	uint32_t passMask = 0;
	memcpy(&passMask, &mat->surfaceProps.specular, sizeof(passMask));

	uint32_t envFactor8 = 0u;
	uint32_t specCol8   = 0u;
	uint16_t specPowF16 = 0u;

	const bool isEnv1 = (passMask & 0x1u) != 0u;
	const bool isEnv2 = !isEnv1 && ((passMask & 0x2u) != 0u) && ((geomFlags & rw::kRpGeomTextured2) != 0u);
	if ((isEnv1 || isEnv2) && !ctx.noReflections) {
		static int32_t s_envOff = -1;
		const int32_t envOff = ReadCachedOffset(gta::kCarEnvMapPluginOff, s_envOff);
		if (envOff > 0) {
			const auto *env = *reinterpret_cast<const CustomEnvMapPipeMaterialData *const *>(
				reinterpret_cast<const uint8_t *>(mat) + envOff);
			if (env && reinterpret_cast<uintptr_t>(env) >= 0x10000u && env->texture) {
				mc::gfx::D11Texture9 *envTex = ExtractEnvProxyTexture(dev, env->texture);
				if (!envTex || !envTex->Srv())
					return false;
				dev->RetainTextureInCmd(envTex);
				ioItem.envSrv = envTex->Srv();

				if (isEnv1) {
					const float sx = static_cast<float>(env->scaleX) * 0.125f;
					const float sy = static_cast<float>(env->scaleY) * 0.125f;
					auto fastNegFrac = [](float pos, int8_t rawScale) -> float {
						if (rawScale == 0 || !isfinite(pos)) return 0.0f;
						const float q = pos / (static_cast<float>(rawScale) * 6.25f);
						if (fabsf(q) >= 8388608.0f) return 0.0f;
						return static_cast<float>(static_cast<int32_t>(q)) - q;
					};
					const float u = fastNegFrac(ctx.envPos[0], env->transSclX);
					const float v = fastNegFrac(ctx.envPos[1], env->transSclY);
					const float ef = static_cast<float>(env->shininess) * (1.0f / 255.0f) * ctx.specIntensity * 254.0f;
					envFactor8 = (ef > 0.0f) ? (std::min)(255u, static_cast<uint32_t>(ef)) : 0u;
					ioItem.envScaleUv = PackHalf2(sx, sy);
					ioItem.envOffUv   = PackHalf2(u, v);
					ioFlags |= 128u; // kFlagCarEnvMap1 (camera-space normal + additive)
				} else {
					float u2 = 0.0f, v2 = 0.0f;
					CalcEnvMapUV2Exact(ctx, *env, dev->CurrentFrameId(), u2, v2);
					const float ef = ctx.specIntensity * 24.0f; // gta_sa.exe 0x005D9D6E (0x0085F114 = 24.0f)
					envFactor8 = (ef > 0.0f) ? (std::min)(255u, static_cast<uint32_t>(ef)) : 0u;
					ioItem.envScaleUv = PackHalf2(1.0f, 1.0f);
					ioItem.envOffUv   = PackHalf2(u2, v2);
					ioFlags |= 65536u; // kFlagCarEnvMap2 (UV1 + D3DTOP_BLENDFACTORALPHA lerp)
				}
			}
		}
	}

	if (useLighting && (passMask & 0x4u) != 0u && (ctx.fxQuality >= 2 || !ctx.noReflections)) {
		static int32_t s_specOff = -1;
		const int32_t specOff = ReadCachedOffset(gta::kCarSpecMapPluginOff, s_specOff);
		if (specOff > 0) {
			const auto *spec = *reinterpret_cast<const CustomSpecMapPipeMaterialData *const *>(
				reinterpret_cast<const uint8_t *>(mat) + specOff);
			if (spec && reinterpret_cast<uintptr_t>(spec) >= 0x10000u && spec->specularity > 0.0f) {
				const float sf = (std::min)(1.0f, (std::max)(0.0f, ctx.specIntensity * spec->specularity * 2.0f));
				const float pw = (std::min)(256.0f, (std::max)(0.0f, spec->specularity * 100.0f));
				specCol8   = (std::min)(255u, static_cast<uint32_t>(sf * 255.0f + 0.5f));
				specPowF16 = FloatToHalf(pw);
				ioFlags |= 256u; // kFlagCarSpecular
			}
		}
	}

	ioItem.envSpecPack = envFactor8 | (specCol8 << 8u) | (static_cast<uint32_t>(specPowF16) << 16u);
	return true;
}

bool IsMatFxMaterialRetainedSupported(const rw::RpMaterial *mat, uint32_t geomFlags)
{
	if (!mat) return true;
	if (reinterpret_cast<uintptr_t>(mat) < 0x10000u || mat->pipeline != nullptr) return false;
	static int32_t s_mfxOff = -1;
	const int32_t mfxOff = ReadCachedOffset(gta::kMatFxMaterialPluginOff, s_mfxOff);
	if (mfxOff <= 0) return false;
	const auto *mfx = *reinterpret_cast<const uint8_t *const *>(reinterpret_cast<const uint8_t *>(mat) + mfxOff);
	if (!mfx) return true;
	if (reinterpret_cast<uintptr_t>(mfx) < 0x10000u) return false;
	const uint32_t eff = *reinterpret_cast<const uint32_t *>(mfx + 0x30u);
	if (eff == 0u) return true;
	if (eff != 2u) return false;
	const void *frame = *reinterpret_cast<const void *const *>(mfx + 0x00u);
	const auto *envTex = *reinterpret_cast<const rw::RwTexture *const *>(mfx + 0x04u);
	const float coef = *reinterpret_cast<const float *>(mfx + 0x08u);
	const int32_t useFbAlpha = *reinterpret_cast<const int32_t *>(mfx + 0x0Cu);
	if (!envTex || reinterpret_cast<uintptr_t>(envTex) < 0x10000u || !envTex->raster || !(coef > (0.5f / 255.0f)))
		return true; // RW skips envmap pass when coef*255 == 0 or envTex/raster == null
	return (frame == nullptr && useFbAlpha == 0 && (geomFlags & rw::kRpGeomNormals) != 0u);
}

bool FillMatFxMaterialRetained(mc::gfx::ProxyD3D11Device9 *dev, const rw::RpMaterial *mat,
                               bool useLighting, uint32_t &ioFlags,
                               mc::gfx::RetainedDrawSubmit &ioItem)
{
	if (!mat || reinterpret_cast<uintptr_t>(mat) < 0x10000u) return true;
	if (useLighting) {
		const float dProp = isfinite(mat->surfaceProps.diffuse)
			? (std::max)(0.0f, (std::min)(4.0f, mat->surfaceProps.diffuse)) : 1.0f;
		const float aProp = isfinite(mat->surfaceProps.ambient)
			? (std::max)(0.0f, (std::min)(4.0f, mat->surfaceProps.ambient)) : 1.0f;
		ioItem.surfPropPack = PackHalf2(dProp, aProp);
		ioFlags |= 512u; // kFlagCarSurfProps
	}
	static int32_t s_mfxOff = -1;
	const int32_t mfxOff = ReadCachedOffset(gta::kMatFxMaterialPluginOff, s_mfxOff);
	if (mfxOff <= 0) return false;
	const auto *mfx = *reinterpret_cast<const uint8_t *const *>(reinterpret_cast<const uint8_t *>(mat) + mfxOff);
	if (!mfx) return true;
	if (reinterpret_cast<uintptr_t>(mfx) < 0x10000u) return false;
	if (*reinterpret_cast<const uint32_t *>(mfx + 0x30u) != 2u) return true;
	const auto *envTex = *reinterpret_cast<const rw::RwTexture *const *>(mfx + 0x04u);
	const float coef = *reinterpret_cast<const float *>(mfx + 0x08u);
	if (!envTex || reinterpret_cast<uintptr_t>(envTex) < 0x10000u || !envTex->raster || !(coef > (0.5f / 255.0f)))
		return true;
	mc::gfx::D11Texture9 *envProxy = ExtractEnvProxyTexture(dev, envTex);
	if (!envProxy || !envProxy->Srv())
		return false;
	dev->RetainTextureInCmd(envProxy);
	ioItem.envSrv      = envProxy->Srv();
	ioItem.envScaleUv  = PackHalf2(0.5f, -0.5f);
	ioItem.envOffUv    = PackHalf2(0.5f,  0.5f);
	const uint32_t ef8 = (std::min)(255u, static_cast<uint32_t>(coef * 255.0f + 0.5f));
	ioItem.envSpecPack = ef8;
	ioFlags |= 131072u; // kFlagMatFxEnvMap (RW D3D9 2D camera-space spherical envmap, MULTIPLYADD)
	return true;
}

namespace {

bool IsGtaMainImageAddr(uintptr_t addr)
{
	static uintptr_t s_exeBase = 0u, s_exeEnd = 0u;
	if (s_exeBase == 0u) {
		HMODULE hExe = GetModuleHandleA(nullptr);
		s_exeBase = reinterpret_cast<uintptr_t>(hExe);
		s_exeEnd  = s_exeBase + 0x01000000u;
		if (hExe) {
			const auto *dos = reinterpret_cast<const IMAGE_DOS_HEADER *>(hExe);
			if (dos->e_magic == IMAGE_DOS_SIGNATURE) {
				const auto *nt = reinterpret_cast<const IMAGE_NT_HEADERS *>(reinterpret_cast<const uint8_t *>(hExe) + dos->e_lfanew);
				if (nt->Signature == IMAGE_NT_SIGNATURE)
					s_exeEnd = s_exeBase + nt->OptionalHeader.SizeOfImage;
			}
		}
	}
	return addr >= s_exeBase && addr < s_exeEnd;
}

bool IsExternalCarHookTarget(uintptr_t target, uintptr_t selfBase, uintptr_t selfEnd, char (&modBuf)[64], uintptr_t &modOff, bool *outWhitelisted = nullptr)
{
	modBuf[0] = '\0'; modOff = 0u;
	if (outWhitelisted) *outWhitelisted = false;
	if (target < 0x10000u || (target >= 0x00401000u && target < 0x00857000u)) {
		if (outWhitelisted && target >= 0x00401000u && target < 0x00857000u) *outWhitelisted = true;
		return false;
	}
	if (IsGtaMainImageAddr(target)) return false;
	if (target >= selfBase && target < selfEnd) { if (outWhitelisted) *outWhitelisted = true; return false; }
	MEMORY_BASIC_INFORMATION mbi{};
	if (!VirtualQuery(reinterpret_cast<const void *>(target), &mbi, sizeof(mbi)) || mbi.State != MEM_COMMIT) return false;
	const DWORD p = mbi.Protect & 0xFFu;
	if (p != PAGE_EXECUTE && p != PAGE_EXECUTE_READ && p != PAGE_EXECUTE_READWRITE && p != PAGE_EXECUTE_WRITECOPY) return false;
	HMODULE hm = nullptr;
	if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
	                       reinterpret_cast<LPCSTR>(target), &hm) && hm) {
		char path[MAX_PATH]{};
		if (GetModuleFileNameA(hm, path, MAX_PATH) > 0u) {
			const char *base = path;
			for (const char *c = path; *c; ++c) if (*c == '\\' || *c == '/') base = c + 1;
			if (_stricmp(base, "gta_sa.exe") == 0 || _stricmp(base, "d3d9.dll") == 0 ||
			    _stricmp(base, "SilentPatchSA.asi") == 0 || _stricmp(base, "samp.dll") == 0 ||
			    _stricmp(base, "crashes.asi") == 0 || _stricmp(base, "SAMPGraphicRestore.asi") == 0) {
				if (outWhitelisted) *outWhitelisted = true;
				return false;
			}
			strncpy_s(modBuf, base, _TRUNCATE);
			modOff = target - reinterpret_cast<uintptr_t>(hm);
			return true;
		}
	}
	// Dynamically allocated trampoline / MinHook relay stub in executable heap memory.
	strncpy_s(modBuf, "dyn_stub", _TRUNCATE);
	modOff = target;
	return true;
}

bool CheckPrologueHooked(uintptr_t fnAddr, uintptr_t selfBase, uintptr_t selfEnd, uintptr_t &outTarget, char (&modBuf)[64], uintptr_t &modOff)
{
	const auto *p = reinterpret_cast<const uint8_t *>(fnAddr);
	uintptr_t tgt = 0u;
	if (p[0] == 0xE9u || p[0] == 0xE8u) {
		int32_t rel = 0; memcpy(&rel, p + 1, 4);
		tgt = static_cast<uintptr_t>(static_cast<intptr_t>(fnAddr + 5u) + rel);
	} else if (p[0] == 0x68u && p[5] == 0xC3u) {
		uint32_t dst = 0u; memcpy(&dst, p + 1, 4); tgt = dst;
	} else if (p[0] == 0xFFu && p[1] == 0x25u) {
		uint32_t ptrAddr = 0u; memcpy(&ptrAddr, p + 2, 4);
		if (ptrAddr >= 0x10000u) SafeReadBytes(reinterpret_cast<const void *>(ptrAddr), &tgt, 4);
	}
	if (tgt != 0u && IsExternalCarHookTarget(tgt, selfBase, selfEnd, modBuf, modOff)) {
		outTarget = tgt;
		return true;
	}
	return false;
}

enum class ExtCarHookKind : uint8_t { None = 0, DirectCarPipe = 1, GenericDevice = 2 };

ExtCarHookKind ProbeExternalCarPipeSeh(uintptr_t expectedCarCbTarget, uintptr_t selfBase, uintptr_t selfEnd,
                                       uintptr_t &outSite, char (&modBuf)[64], uintptr_t &modOff)
{
	__try {
		uintptr_t tgt = 0u;
		// 1) Direct hook on CustomPipeRenderCB (0x005D9900) entry trampoline.
		if (expectedCarCbTarget != 0u) {
			const auto *p = reinterpret_cast<const uint8_t *>(gta::kCarEnvMapRenderCB);
			if (p[0] == 0xE9u) {
				int32_t rel = 0; memcpy(&rel, p + 1, 4);
				tgt = static_cast<uintptr_t>(static_cast<intptr_t>(gta::kCarEnvMapRenderCB + 5u) + rel);
				if (tgt != expectedCarCbTarget && IsExternalCarHookTarget(tgt, selfBase, selfEnd, modBuf, modOff)) {
					outSite = gta::kCarEnvMapRenderCB; return ExtCarHookKind::DirectCarPipe;
				}
			} else if (CheckPrologueHooked(gta::kCarEnvMapRenderCB, selfBase, selfEnd, tgt, modBuf, modOff)) {
				outSite = gta::kCarEnvMapRenderCB; return ExtCarHookKind::DirectCarPipe;
			}
		}
		// 2) Direct car-only CustomPipeRenderCB callees (e.g. SkyGfx, VehFuncs, ImVehFt, aggmain.asi).
		static constexpr uintptr_t kCarWatchFns[] = {
			0x005DA640u, 0x005DA6A0u, 0x005DA790u, 0x005DAAC0u,
			0x005D84C0u, 0x005D8590u, 0x005D9260u
		};
		for (uintptr_t fn : kCarWatchFns) {
			if (CheckPrologueHooked(fn, selfBase, selfEnd, tgt, modBuf, modOff)) {
				outSite = fn; return ExtCarHookKind::DirectCarPipe;
			}
		}
		// 3) Mid-function patches inside CustomPipeRenderCB body (0x005D9909..0x005DA038).
		// Skip the 4-byte rel32 operand of valid calls/jmps so operand bytes (0xE8/0xE9) are never misread as hooks.
		const auto *body = reinterpret_cast<const uint8_t *>(gta::kCarEnvMapRenderCB);
		for (uintptr_t off = 9u; off + 5u <= 0x740u; ++off) {
			const uint8_t op = body[off];
			if (op != 0xE8u && op != 0xE9u) continue;
			int32_t rel = 0; memcpy(&rel, body + off + 1u, 4);
			const uintptr_t site = gta::kCarEnvMapRenderCB + off;
			const uintptr_t dst  = static_cast<uintptr_t>(static_cast<intptr_t>(site + 5u) + rel);
			bool whitelisted = false;
			if (IsExternalCarHookTarget(dst, selfBase, selfEnd, modBuf, modOff, &whitelisted)) {
				outSite = site; return ExtCarHookKind::DirectCarPipe;
			}
			if (whitelisted) off += 4u;
		}
		// 4) Generic RW D3D9 material/texture/draw helpers and D3D9 device vtable slots.
		static constexpr uintptr_t kGenericRwFns[] = { 0x007FDE70u, 0x007FE0A0u, 0x007FA1C0u };
		for (uintptr_t fn : kGenericRwFns) {
			if (CheckPrologueHooked(fn, selfBase, selfEnd, tgt, modBuf, modOff)) {
				outSite = fn; return ExtCarHookKind::GenericDevice;
			}
		}
		void *rwDev = *reinterpret_cast<void *const *>(gta::kRwD3D9Device);
		if (rwDev && reinterpret_cast<uintptr_t>(rwDev) >= 0x10000u) {
			const auto *vt = *reinterpret_cast<const uintptr_t *const *>(rwDev);
			if (vt && reinterpret_cast<uintptr_t>(vt) >= 0x10000u) {
				static constexpr uint32_t kSlots[] = { 49u, 65u, 82u, 92u, 107u };
				for (uint32_t sl : kSlots) {
					const uintptr_t entry = vt[sl];
					if (IsExternalCarHookTarget(entry, selfBase, selfEnd, modBuf, modOff)) {
						outSite = entry; return ExtCarHookKind::GenericDevice;
					}
					if (entry >= 0x10000u && CheckPrologueHooked(entry, selfBase, selfEnd, tgt, modBuf, modOff)) {
						outSite = entry; return ExtCarHookKind::GenericDevice;
					}
				}
			}
		}
	} __except (EXCEPTION_EXECUTE_HANDLER) {}
	return ExtCarHookKind::None;
}

ExtCarHookKind DetectExternalCarPipeHook(uint64_t frameId, uintptr_t expectedCarCbTarget)
{
	static ExtCarHookKind s_kind = ExtCarHookKind::None;
	static uint64_t s_lastCheckFrame = 0xFFFFFFFFFFFFFFFFull;
	static uintptr_t s_selfBase = 0u, s_selfEnd = 0u;
	if (s_kind == ExtCarHookKind::DirectCarPipe) return s_kind;
	if (s_lastCheckFrame != 0xFFFFFFFFFFFFFFFFull && (frameId == s_lastCheckFrame || (frameId & 31u) != 0u))
		return s_kind;
	s_lastCheckFrame = frameId;
	if (s_selfBase == 0u) {
		HMODULE hm = nullptr;
		if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
		                       reinterpret_cast<LPCSTR>(&HasExternalCarPipeHook), &hm) && hm) {
			s_selfBase = reinterpret_cast<uintptr_t>(hm);
			const auto *dos = reinterpret_cast<const IMAGE_DOS_HEADER *>(hm);
			const auto *nt  = reinterpret_cast<const IMAGE_NT_HEADERS *>(reinterpret_cast<const uint8_t *>(hm) + dos->e_lfanew);
			s_selfEnd = s_selfBase + nt->OptionalHeader.SizeOfImage;
		}
	}
	uintptr_t site = 0u, modOff = 0u; char modBuf[64]{};
	const ExtCarHookKind k = ProbeExternalCarPipeSeh(expectedCarCbTarget, s_selfBase, s_selfEnd, site, modBuf, modOff);
	if (k != ExtCarHookKind::None && k != s_kind) {
		s_kind = k;
		LogInfo("LeafCapture: external %s car-pipe hook at 0x%08X -> %s+0x%X -> %s",
		        (k == ExtCarHookKind::DirectCarPipe) ? "direct" : "device",
		        static_cast<unsigned>(site), modBuf, static_cast<unsigned>(modOff),
		        (k == ExtCarHookKind::DirectCarPipe) ? "full car passthrough active" : "per-vehicle shader probe active");
	}
	return s_kind;
}

} // namespace

bool HasExternalCarPipeHook(uint64_t frameId, uintptr_t expectedCarCbTarget)
{
	return DetectExternalCarPipeHook(frameId, expectedCarCbTarget) != ExtCarHookKind::None;
}

namespace {
struct CarCustProbeSlot {
	uintptr_t clump;
	uint64_t  lastProbeFrame;
	bool      usesCust;
};
constexpr uint32_t kCarProbeCap = 512u;
CarCustProbeSlot g_carProbe[kCarProbeCap]{};
int              g_vehCarScopeDepth  = 0;
bool             g_curCarPassthrough = false;

uintptr_t ResolveVehClumpKeySeh(const void *veh)
{
	if (!veh || reinterpret_cast<uintptr_t>(veh) < 0x10000u) return 0u;
	__try {
		const uintptr_t rwObj = *reinterpret_cast<const uintptr_t *>(reinterpret_cast<const uint8_t *>(veh) + 0x18u);
		return (rwObj >= 0x10000u) ? rwObj : reinterpret_cast<uintptr_t>(veh);
	} __except (EXCEPTION_EXECUTE_HANDLER) { return reinterpret_cast<uintptr_t>(veh); }
}

CarCustProbeSlot *FindCarProbeSlot(uintptr_t key, bool create)
{
	if (key == 0u) return nullptr;
	uint32_t h = static_cast<uint32_t>((key >> 4u) ^ (key >> 16u));
	h *= 2654435761u;
	uint32_t idx = h & (kCarProbeCap - 1u);
	CarCustProbeSlot *oldest = nullptr;
	for (uint32_t i = 0; i < 16u; ++i) {
		CarCustProbeSlot &s = g_carProbe[(idx + i) & (kCarProbeCap - 1u)];
		if (s.clump == key) return &s;
		if (s.clump == 0u) { if (create) { s.clump = key; s.lastProbeFrame = 0ull; s.usesCust = false; return &s; } return nullptr; }
		if (!oldest || s.lastProbeFrame < oldest->lastProbeFrame) oldest = &s;
	}
	if (create && oldest) { oldest->clump = key; oldest->lastProbeFrame = 0ull; oldest->usesCust = false; return oldest; }
	return nullptr;
}
bool     g_carHookFfpOnly  = false;
uint32_t g_carZeroProbeCnt = 0u;
} // namespace

bool ShouldRouteCurCarToPassthrough(uint64_t frameId, uintptr_t expectedCarCbTarget, const rw::RpAtomic *atomic)
{
	const ExtCarHookKind kind = DetectExternalCarPipeHook(frameId, expectedCarCbTarget);
	if (kind == ExtCarHookKind::None) return false;
	if (kind == ExtCarHookKind::DirectCarPipe) return true;
	if (g_carHookFfpOnly) return false;
	if (g_vehCarScopeDepth > 0) return g_curCarPassthrough;
	// RenderAlphaAtomics (doors/glass) outside CVehicle::Render: match the exact same clump route so panels never split.
	if (atomic && atomic->clump) {
		if (const CarCustProbeSlot *slot = FindCarProbeSlot(reinterpret_cast<uintptr_t>(atomic->clump), false))
			return slot->usesCust;
	}
	return false;
}

ScopedExternalCarPipeProbe::ScopedExternalCarPipeProbe(mc::gfx::ProxyD3D11Device9 *d, void *v, uintptr_t expectedCarCbTarget)
	: dev(d), clumpKey(0u), frameId(d ? d->CurrentFrameId() : 0ull), startCustSeq(0u), prevRoute(g_curCarPassthrough), probing(false)
{
	++g_vehCarScopeDepth;
	const ExtCarHookKind kind = (dev && v) ? DetectExternalCarPipeHook(frameId, expectedCarCbTarget) : ExtCarHookKind::None;
	if (kind != ExtCarHookKind::GenericDevice) {
		g_curCarPassthrough = (kind == ExtCarHookKind::DirectCarPipe);
		return;
	}
	if (g_carHookFfpOnly) {
		if (dev->HasCustomShadersBound()) { g_carHookFfpOnly = false; g_carZeroProbeCnt = 0u; }
		else { g_curCarPassthrough = false; return; }
	}
	clumpKey = ResolveVehClumpKeySeh(v);
	CarCustProbeSlot *slot = FindCarProbeSlot(clumpKey, false);
	const bool mainRt = dev->IsRenderingToMainTarget();
	const uint64_t stagger = static_cast<uint64_t>((clumpKey >> 4u) & 255u);
	const bool dueReprobe = !slot || (frameId >= slot->lastProbeFrame + 600ull && ((frameId + stagger) & 255ull) == 0ull);
	if (mainRt && dueReprobe) {
		probing             = true;
		startCustSeq        = dev->CustomShaderBindSeq();
		g_curCarPassthrough = true;
	} else {
		g_curCarPassthrough = slot ? slot->usesCust : true;
	}
}

ScopedExternalCarPipeProbe::~ScopedExternalCarPipeProbe()
{
	if (probing && dev && clumpKey != 0u) {
		const bool used = (dev->CustomShaderBindSeq() != startCustSeq) || dev->HasCustomShadersBound();
		if (used) { g_carHookFfpOnly = false; g_carZeroProbeCnt = 0u; }
		else if (++g_carZeroProbeCnt >= 16u) { g_carHookFfpOnly = true; }
		if (CarCustProbeSlot *slot = FindCarProbeSlot(clumpKey, true)) {
			slot->usesCust       = used;
			slot->lastProbeFrame = frameId;
		}
	}
	g_curCarPassthrough = prevRoute;
	--g_vehCarScopeDepth;
}

namespace {
const void *g_activeVehRoot = nullptr;
uint32_t    g_activeVehMid  = 0u;

const void *ResolveVehRootSeh(const void *veh)
{
	if (!veh || reinterpret_cast<uintptr_t>(veh) < 0x10000u) return nullptr;
	__try {
		const auto *rwObj = *reinterpret_cast<const rw::RwObject *const *>(reinterpret_cast<const uint8_t *>(veh) + 0x18u);
		if (!rwObj || reinterpret_cast<uintptr_t>(rwObj) < 0x10000u) return nullptr;
		const auto *fr = static_cast<const rw::RwFrame *>(rwObj->parent);
		if (!fr || reinterpret_cast<uintptr_t>(fr) < 0x10000u) return nullptr;
		return (fr->root && reinterpret_cast<uintptr_t>(fr->root) >= 0x10000u) ? static_cast<const void *>(fr->root) : static_cast<const void *>(fr);
	} __except (EXCEPTION_EXECUTE_HANDLER) { return nullptr; }
}

const void *ResolveRwObjRootSeh(const void *rwObjPtr)
{
	if (!rwObjPtr || reinterpret_cast<uintptr_t>(rwObjPtr) < 0x10000u) return nullptr;
	__try {
		const auto *rwObj = static_cast<const rw::RwObject *>(rwObjPtr);
		const auto *fr = static_cast<const rw::RwFrame *>(rwObj->parent);
		if (!fr || reinterpret_cast<uintptr_t>(fr) < 0x10000u) return nullptr;
		return (fr->root && reinterpret_cast<uintptr_t>(fr->root) >= 0x10000u) ? static_cast<const void *>(fr->root) : static_cast<const void *>(fr);
	} __except (EXCEPTION_EXECUTE_HANDLER) { return nullptr; }
}
} // namespace

void LogExtAllInOneCallbacksOnce(uintptr_t icb, uintptr_t ricb, uintptr_t lcb, uintptr_t rcb)
{
	auto isGta = [](uintptr_t p) -> bool { return p == 0u || (p >= 0x00401000u && p < 0x00857000u); };
	static uint32_t  s_loggedCnt = 0u;
	static uintptr_t s_seenRcb[4]{};
	if (s_loggedCnt >= 4u || (isGta(icb) && isGta(ricb) && isGta(lcb) && isGta(rcb))) return;
	for (uint32_t i = 0; i < s_loggedCnt; ++i) if (s_seenRcb[i] == rcb) return;
	s_seenRcb[s_loggedCnt++] = rcb;
	auto fmtMod = [](uintptr_t addr, char (&buf)[64]) {
		buf[0] = '\0';
		if (addr == 0u) { strcpy_s(buf, "null"); return; }
		if (addr >= 0x00401000u && addr < 0x00857000u) { snprintf(buf, sizeof(buf), "gta+0x%X", static_cast<unsigned>(addr)); return; }
		HMODULE hm = nullptr;
		if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
		                       reinterpret_cast<LPCSTR>(addr), &hm) && hm) {
			char path[MAX_PATH]{};
			if (GetModuleFileNameA(hm, path, MAX_PATH) > 0u) {
				const char *b = path;
				for (const char *c = path; *c; ++c) if (*c == '\\' || *c == '/') b = c + 1;
				snprintf(buf, sizeof(buf), "%s+0x%X", b, static_cast<unsigned>(addr - reinterpret_cast<uintptr_t>(hm)));
				return;
			}
		}
		snprintf(buf, sizeof(buf), "0x%08X", static_cast<unsigned>(addr));
	};
	char bI[64], bRi[64], bL[64], bR[64];
	fmtMod(icb, bI); fmtMod(ricb, bRi); fmtMod(lcb, bL); fmtMod(rcb, bR);
	LogInfo("LeafCapture: external AllInOne pipe cbs icb=%s ricb=%s lcb=%s rcb=%s", bI, bRi, bL, bR);
}

bool HasGlobalGraphicOverhaulMod(uint64_t frameId)
{
	if (SentinelEnv().hasLocalD3D9) return true;
	static bool     s_hasOverhaul  = false;
	static uint64_t s_lastCheckFrm = 0xFFFFFFFFFFFFFFFFull;
	if (s_hasOverhaul) return true;
	if (s_lastCheckFrm != 0xFFFFFFFFFFFFFFFFull && (frameId == s_lastCheckFrm || (frameId & 255ull) != 0ull))
		return false;
	s_lastCheckFrm = frameId;
	static constexpr const char *kOverhaulMods[] = {
		"skygfx.asi", "skygfx_extended.asi", "SkyGfxExtended.asi",
		"ps2reflections.asi", "enbseries.asi", "d3d9_enb.dll",
		"sa_directx.asi", "RenderHook.asi",
	};
	for (const char *mod : kOverhaulMods) {
		if (GetModuleHandleA(mod) != nullptr) {
			s_hasOverhaul = true;
			LogInfo("LeafCapture: graphic overhaul mod (%s) detected -> external AllInOne leaf delegation disabled", mod);
			return true;
		}
	}
	return false;
}

bool ResolveBuildingAtomicIsDnSeh(const rw::RpAtomic *atomic)
{
	if (!atomic) return true;
	__try {
		if (!atomic->pipeline || atomic->pipeline->pluginId == rw::kCustomBuildingDnPipeId) return true;
		if (atomic->pipeline->pluginId == rw::kCustomBuildingPipeId) return false;
		// Vanilla GTA:SA 1.0 US GetPipelineID (0x0072FC40) reads plugin offset from 0x008D6080.
		static int32_t s_pipeIdOff = -1;
		if (s_pipeIdOff < 0) {
			int32_t off = 0;
			s_pipeIdOff = (SafeReadBytes(reinterpret_cast<const void *>(0x008D6080u), &off, 4) && off > 0) ? off : 0;
		}
		if (s_pipeIdOff <= 0) return true;
		const uint32_t origPid = *reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(atomic) + s_pipeIdOff);
		return origPid == rw::kCustomBuildingDnPipeId;
	} __except (EXCEPTION_EXECUTE_HANDLER) { return true; }
}

ScopedActiveVehMotion::ScopedActiveVehMotion(const void *veh, uint32_t mid)
	: prevRoot(g_activeVehRoot), prevMid(g_activeVehMid)
{
	if (veh && mid != 0u) {
		g_activeVehRoot = ResolveVehRootSeh(veh);
		g_activeVehMid  = g_activeVehRoot ? mid : 0u;
	}
}

ScopedActiveVehMotion::~ScopedActiveVehMotion()
{
	g_activeVehRoot = prevRoot;
	g_activeVehMid  = prevMid;
}

uint32_t ResolveForeignVehChildMid(const void *rwObjPtr)
{
	if (g_activeVehMid == 0u || !g_activeVehRoot || !rwObjPtr) return 0u;
	const void *root = ResolveRwObjRootSeh(rwObjPtr);
	return (root && root != g_activeVehRoot) ? g_activeVehMid : 0u;
}

} // namespace mc::retained
