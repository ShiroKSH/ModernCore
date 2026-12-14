// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "car_envmap.h"
#include "../core/gta_addrs.h"
#include "../core/patch.h"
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

} // namespace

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
	out.envPos[0] = refLtm->pos.x;
	out.envPos[1] = refLtm->pos.y;
	out.envPos[2] = refLtm->pos.z;
	out.valid     = true;
}

bool IsCarMaterialRetainedSupported(const rw::RpMaterial *mat, uint32_t /*geomFlags*/)
{
	if (!mat) return true;
	if (mat->pipeline != nullptr) return false;
	return true;
}

bool FillCarMaterialRetained(mc::gfx::ProxyD3D11Device9 *dev, const CarAtomicEnvCtx &ctx,
                             const rw::RpMaterial *mat, bool useLighting,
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

	if ((passMask & (0x1u | 0x2u)) != 0u && !ctx.noReflections) {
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
				ioFlags |= ((passMask & 0x1u) != 0u) ? 128u : 65536u; // kFlagCarEnvMap1 / kFlagCarEnvMap2 (UV1)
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

} // namespace mc::retained
