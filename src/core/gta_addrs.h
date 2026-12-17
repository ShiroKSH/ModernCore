// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <stdint.h>

namespace mc::gta {

// GTA:SA 1.0 US verified addresses (gtasa-pc-matching)
constexpr uintptr_t kExeCheckA                 = 0x0082457Cu;
constexpr uintptr_t kExeCheckB                 = 0x008245BCu;
constexpr uint16_t  kExeCheckVal               = 0x94BFu;

// Main loop & timing
constexpr uintptr_t kIdle                      = 0x0053E920u;
constexpr uintptr_t kIdleLastTickTime          = 0x00B72CA8u;
constexpr uintptr_t kIdleGameProcessCall       = 0x0053E981u;
constexpr uintptr_t kIdleMouseSetPosCall       = 0x0053E9F1u;
constexpr uintptr_t kIdleConstructRenderCall   = 0x0053E9F9u;
constexpr uintptr_t kIdleProcessPedsAfterPreRenderCall = 0x0053EA03u;
constexpr uintptr_t kIdleRenderEffectsCall     = 0x0053EAD3u;
constexpr uintptr_t kRsGlobalMaxFps            = 0x00C1704Cu;

constexpr uintptr_t kTimerUpdate               = 0x00561B10u;
constexpr uintptr_t kTimerFrameCounter         = 0x00B7CB4Cu;
constexpr uintptr_t kTimerGameFps              = 0x00B7CB50u;
constexpr uintptr_t kTimerTimeStepNonClipped   = 0x00B7CB58u;
constexpr uintptr_t kTimerTimeStep             = 0x00B7CB5Cu;
constexpr uintptr_t kTimerTimeMs               = 0x00B7CB84u;
constexpr uintptr_t kPrefsFrameLimiter         = 0x00BA6794u;
constexpr uintptr_t kFrontEndMenuActive        = 0x00BA67A4u;

// Model info & FLA-relocatable probes
constexpr uintptr_t kModelInfoPtrsDefault      = 0x00A9B0C8u;
constexpr uintptr_t kModelInfoMovzxOp          = 0x005343F7u; // 0xB7 = uint16 (FLA), 0xBF = int16
constexpr uintptr_t kModelInfoPtrLoadImm       = 0x005343FDu; // imm32 pointer to CBaseModelInfo**
constexpr uintptr_t kModelInfoCountCmpOp       = 0x004C5956u; // 81 F9 <imm32>
constexpr uintptr_t kModelInfoCountImm         = 0x004C5958u;

// Renderer & visibility
constexpr uintptr_t kVisibleSuperLodsCount     = 0x00B76838u;
constexpr uintptr_t kInVisibleEntitiesCount    = 0x00B7683Cu;
constexpr uintptr_t kVisibleLodsCount          = 0x00B76840u;
constexpr uintptr_t kVisibleEntitiesCount      = 0x00B76844u;
constexpr uintptr_t kVisibleEntitiesArray      = 0x00B75898u;
constexpr uintptr_t kAddEntityToRenderList     = 0x005534B0u;
constexpr uintptr_t kPedPoolPtr                = 0x00B74490u;
constexpr uintptr_t kObjectPoolPtr             = 0x00B7449Cu;

// Camera, clamps, weapons & input
constexpr uintptr_t kTheCamera                 = 0x00B6F028u;
constexpr uintptr_t kCamClampRot               = 0x008CCC78u;
constexpr uintptr_t kCamClampTrans             = 0x008CCC7Cu;
constexpr uintptr_t kMouseAccelVert            = 0x00B6EC18u;
constexpr uintptr_t kMouseAccelHorz            = 0x00B6EC1Cu;
constexpr uintptr_t kMousePointerXInvert       = 0x00BA6744u;
constexpr uintptr_t kMousePointerYInvert       = 0x00BA6745u;
constexpr uintptr_t kPadUpdateMouse            = 0x0053F3C0u;
constexpr uintptr_t kNewMouseState             = 0x00B73418u;
constexpr uintptr_t kWeaponFireInstantHit      = 0x0073FB10u;

// RenderWare global lighting (gtasa-pc-matching: src/Game/RwStuff/lights.cpp, verified in exe)
constexpr uintptr_t kLightAmbient              = 0x00C886E8u; // RpLight *pAmbient
constexpr uintptr_t kLightDirect               = 0x00C886ECu; // RpLight *pDirect

// RenderWare leaf pipelines & geometry lifecycle
constexpr uintptr_t kEntityCreateRwObject      = 0x00533D30u;
constexpr uintptr_t kEntityAttachToRwObject    = 0x00533ED0u;
constexpr uintptr_t kEntityDetachFromRwObject  = 0x00533FB0u;
constexpr uintptr_t kEntityDeleteRwObject      = 0x00534030u;
constexpr uintptr_t kRpGeometryDestroy         = 0x0074CCC0u;
constexpr uintptr_t kRpClumpRender             = 0x00749B20u;
constexpr uintptr_t kCVehicleRender            = 0x006D0E60u;
constexpr uintptr_t kCObjectRender             = 0x0059F180u;
constexpr uintptr_t kCPedRenderWeapon          = 0x005E6320u;
constexpr uintptr_t kCPedRender                = 0x005E7680u;
constexpr uintptr_t kRwResEntryDestroy         = 0x004C9990u;
constexpr uintptr_t kRwFrameGetLtm             = 0x007F0990u;
constexpr uintptr_t kRwD3D9RenderStateFlush    = 0x007FC200u;
constexpr uintptr_t kRwD3D9DirtyRsCount        = 0x00C9A5ECu;
constexpr uintptr_t kRwD3D9DirtyTssCount       = 0x00C9A5F0u;
constexpr uintptr_t kRwD3D9GetRasterStage      = 0x007FDE50u; // _rwD3D9RWGetRasterStage(RwUInt32 stage)
constexpr uintptr_t kRwD3D9LastFvf             = 0x008E2440u; // LastFVF cache (0xFFFFFFFF = invalidated)
constexpr uintptr_t kRwD3D9LastVertexDecl      = 0x008E2444u; // LastVertexDeclaration cache (0xFFFFFFFF = invalidated)
constexpr uintptr_t kRwD3D9RasterExtOffset     = 0x00B4E9E0u;
constexpr uintptr_t kRwD3D9Device              = 0x00C97C28u;
constexpr uintptr_t kRwEngineInstance          = 0x00C97B24u;
constexpr uintptr_t kRxPipelineGlobalsOffset   = 0x00C9BC60u;
constexpr uintptr_t kRxPipelineCreate          = 0x008057B0u;
constexpr uintptr_t kRxPipelineCreateResume    = 0x008057B5u;
constexpr uintptr_t kExtraVertColPluginOff     = 0x008D12BCu;
constexpr uintptr_t kDnBalanceParam            = 0x008D12C0u;
constexpr uintptr_t kCarEnvMapPluginOff        = 0x008D12C4u; // CCustomCarEnvMapPipeline::ms_envMapPluginOffset
constexpr uintptr_t kCarSpecMapPluginOff       = 0x008D12CCu; // CCustomCarEnvMapPipeline::ms_specularMapPluginOffset
constexpr uintptr_t kCarEnvMapLightMult        = 0x008D12D0u; // CCustomCarEnvMapPipeline::m_EnvMapLightingMult
constexpr uintptr_t kVisAtomicPluginOff        = 0x008D608Cu; // CVisibilityPlugins::ms_atomicPluginOffset
constexpr uintptr_t kFxQualityAddr             = 0x00A9AE54u; // g_fx.m_nFxQuality (0=Low..3=VeryHigh)

constexpr uintptr_t kDefaultRenderCB           = 0x00756DF0u;
constexpr uintptr_t kD3D9AtomicAllInOne        = 0x007575F0u;
constexpr uintptr_t kSkinD3D9AtomicAllInOne    = 0x007C7B90u;
constexpr uintptr_t kSkinGlobalsAtomicOff      = 0x00C978A4u;
constexpr uintptr_t kSkinGlobalsGeomOff        = 0x00C978A8u;
constexpr uintptr_t kBuildingDnRenderCB        = 0x005D6480u;
constexpr uintptr_t kBuildingRenderCB          = 0x005D77D0u;
constexpr uintptr_t kCarEnvMapRenderCB         = 0x005D9900u;
constexpr uintptr_t kMatFxRenderCB             = 0x00815C20u; // _rpMatFXD3D9AtomicMatFXDefaultRender
constexpr uintptr_t kMatFxMaterialPluginOff    = 0x00C9AB74u; // rpMatFXMaterialDataOffset

// World collision sectors (gtasa-pc-matching: CWorld::ms_aSectors / ms_aRepeatSectors)
constexpr uintptr_t kWorldSectors              = 0x00B7D0B8u; // 120 x 120 CSector (8B each)
constexpr uintptr_t kWorldRepeatSectors        = 0x00B992B8u; // 16 x 16 CRepeatSector (12B each)
constexpr uintptr_t kWorldGetIsLineOfSightClear = 0x0056A490u; // CWorld::GetIsLineOfSightClear (FLA-patched)

// World-space RwIm3D entry points
constexpr uintptr_t kRwIm3DTransform           = 0x007EF450u;
constexpr uintptr_t kRwIm3DEnd                 = 0x007EF520u;
constexpr uintptr_t kRwIm3DRenderIndexedPrim   = 0x007EF550u;
constexpr uintptr_t kRwIm3DRenderPrim          = 0x007EF6B0u;
constexpr uintptr_t kRwIm3DRenderTriangle      = 0x007EF810u;
constexpr uintptr_t kRwIm3DRenderLine          = 0x007EF900u;

// Vehicle headlights, shadows, coronas & HUD radar (verified in GTA:SA 1.0 US exe)
constexpr uintptr_t kVehDoHeadLightBeam        = 0x006E0E20u;
constexpr uintptr_t kVehDoHeadLightReflSingle  = 0x006E1600u;
constexpr uintptr_t kVehDoHeadLightReflTwin    = 0x006E1720u;
constexpr uintptr_t kShadowsStoreForVehicle    = 0x0070BDA0u;
constexpr uintptr_t kShadowsRenderStored       = 0x0070A960u;
constexpr uintptr_t kShadowsStoredCount        = 0x00C403DCu; // uint16_t CShadows::ShadowsStoredToBeRendered
constexpr uintptr_t kShadowsStoredArray        = 0x00C40430u; // CRegisteredShadow[48], stride 0x34
constexpr uintptr_t kCoronasArray              = 0x00C3E058u; // CRegisteredCorona[64], stride 0x3C
constexpr uintptr_t kCoronasCallCalcRawCoors   = 0x006FB009u; // E8 call CSprite::CalcScreenCoors #1 (un-pulled world pos)
constexpr uintptr_t kCoronasCallCalcCoors      = 0x006FB24Eu; // E8 call CSprite::CalcScreenCoors #2 (after m_fNearClip pull)
constexpr uintptr_t kCoronasCallDrawSprite     = 0x006FB2E6u; // E8 call CSprite::RenderBufferedOneXLUSprite inside CCoronas::Render
constexpr uintptr_t kRadarDrawMap              = 0x00586880u;
constexpr uintptr_t kRadarDrawBlips            = 0x00588050u;
constexpr uintptr_t kHudDrawRadarJmpBlips      = 0x0058AA2Du; // E9 tail-jmp CRadar::DrawBlips inside CHud::DrawRadar
constexpr uintptr_t kHudDraw                   = 0x0058FAE0u;
constexpr uintptr_t kRadarTransformToScreen    = 0x00583480u;
constexpr uintptr_t kMenuDrawRadarOrMap        = 0x00BA67A1u;

} // namespace mc::gta
