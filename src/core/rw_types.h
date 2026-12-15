// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace mc::rw {

// Verified RenderWare 3.6 PC ABI for GTA:SA 1.0 US (gtasa-pc-matching + binary verification).

struct RwV2d {
	float u, v;
};

struct RwV3d {
	float x, y, z;
};

struct RwRGBA {
	uint8_t r, g, b, a;
};

struct RwRGBAReal {
	float r, g, b, a;
};

struct RwSphere {
	RwV3d center;
	float radius;
};

struct RwLLLink {
	RwLLLink *next;
	RwLLLink *prev;
};

struct RwObject {
	uint8_t  type;
	uint8_t  subType;
	uint8_t  flags;
	uint8_t  privateFlags;
	void    *parent;
};

struct RwObjectHasFrame {
	RwObject  object;
	RwLLLink  lFrame;
	void     *sync;
};

struct RpLight {
	RwObjectHasFrame object;
	float            radius;
	RwRGBAReal       color;
	float            minusCosAngle;
};
static_assert(offsetof(RpLight, color) == 0x18, "RpLight::color offset mismatch");

constexpr uint8_t kRpLightAtomicsFlag = 0x01u;

struct RwMatrix {
	RwV3d    right;
	uint32_t flags;
	RwV3d    up;
	uint32_t pad1;
	RwV3d    at;
	uint32_t pad2;
	RwV3d    pos;
	uint32_t pad3;
};

struct RwFrame {
	RwObject  object;
	RwLLLink  inDirtyListLink;
	RwMatrix  modelling;
	RwMatrix  ltm;
	RwLLLink  objectList;
	RwFrame  *child;
	RwFrame  *next;
	RwFrame  *root;
};
static_assert(offsetof(RwFrame, ltm) == 0x50, "RwFrame::ltm offset mismatch");
static_assert(offsetof(RwFrame, root) == 0xA0, "RwFrame::root offset mismatch");

struct RwRaster {
	RwRaster *parent;
	uint8_t  *cpPixels;
	uint8_t  *palette;
	int32_t   width;
	int32_t   height;
	int32_t   depth;
	int32_t   stride;
	int16_t   nOffsetX;
	int16_t   nOffsetY;
	uint8_t   cType;
	uint8_t   cFlags;
	uint8_t   privateFlags;
	uint8_t   cFormat;
	uint8_t  *originalPixels;
	int32_t   originalWidth;
	int32_t   originalHeight;
	int32_t   originalStride;
};

struct RwD3D9RasterExt {
	void    *texture; // IDirect3DTexture9*
	void    *palette;
	uint8_t  alpha;
	uint8_t  cubeFace;
	uint8_t  autoMipCompressed;
	uint8_t  lockedMipLevel;
};

struct RwTexture {
	RwRaster *raster;
	void     *dict;
	RwLLLink  lInDictionary;
	char      name[32];
	char      mask[32];
	uint32_t  filterAddressing;
	int32_t   refCount;
};
static_assert(offsetof(RwTexture, filterAddressing) == 0x50, "RwTexture::filterAddressing mismatch");

struct RpSurfaceProperties {
	float ambient;
	float specular;
	float diffuse;
};

struct RpMaterial {
	RwTexture          *texture;
	RwRGBA              color;
	void               *pipeline;
	RpSurfaceProperties surfaceProps;
	int16_t             refCount;
	int16_t             pad;
};
static_assert(sizeof(RpMaterial) == 0x1C, "RpMaterial size mismatch");

struct RpMaterialList {
	RpMaterial **materials;
	int32_t      numMaterials;
	int32_t      space;
};

struct RpMesh {
	uint16_t   *indices;
	uint32_t    numIndices;
	RpMaterial *material;
};

struct RpMeshHeader {
	uint32_t flags;
	uint16_t numMeshes;
	uint16_t serialNum;
	uint32_t totalIndicesInMesh;
	uint32_t firstMeshOffset;
};

struct RpGeometry;

struct RpMorphTarget {
	RpGeometry *parentGeom;
	RwSphere    boundingSphere;
	RwV3d      *verts;
	RwV3d      *normals;
};

struct RpGeometry {
	RwObject        object;
	uint32_t        flags;
	uint16_t        lockedSinceLastInst;
	int16_t         refCount;
	int32_t         numTriangles;
	int32_t         numVertices;
	int32_t         numMorphTargets;
	int32_t         numTexCoordSets;
	RpMaterialList  matList;
	void           *triangles;
	RwRGBA         *preLitLum;
	RwV2d          *texCoords[8];
	RpMeshHeader   *mesh;
	void           *repEntry;
	RpMorphTarget  *morphTarget;
};
static_assert(offsetof(RpGeometry, refCount) == 0x0E, "RpGeometry::refCount mismatch");
static_assert(offsetof(RpGeometry, mesh) == 0x54, "RpGeometry::mesh mismatch");
static_assert(sizeof(RpGeometry) == 0x60, "RpGeometry size mismatch");

struct RxPipeline {
	uint32_t locked;
	uint32_t numNodes;
	void    *nodes;
	uint32_t packetNumClusterSlots;
	uint32_t embeddedPacketState;
	void    *embeddedPacket;
	uint32_t inputRequirementsNumClusters;
	void    *inputRequirements;
	void    *superBlock;
	uint32_t superBlockSize;
	uint32_t entryPoint;
	uint32_t pluginId;
	uint32_t pluginData;
};
static_assert(offsetof(RxPipeline, pluginId) == 0x2C, "RxPipeline::pluginId mismatch");

struct RpInterpolator {
	int32_t flags;
	int16_t startMorphTarget;
	int16_t endMorphTarget;
	float   time;
	float   recipTime;
	float   position;
};

struct RpAtomic {
	RwObjectHasFrame  object;
	void             *repEntry;
	RpGeometry       *geometry;
	RwSphere          boundingSphere;
	RwSphere          worldBoundingSphere;
	void             *clump;
	RwLLLink          inClumpLink;
	void             *renderCallBack;
	RpInterpolator    interpolator;
	uint16_t          renderFrame;
	uint16_t          pad;
	RwLLLink          llWorldSectorsInAtomic;
	RxPipeline       *pipeline;
};
static_assert(offsetof(RpAtomic, geometry) == 0x18, "RpAtomic::geometry mismatch");
static_assert(offsetof(RpAtomic, pipeline) == 0x6C, "RpAtomic::pipeline mismatch");

struct CDNGeomExtension {
	RwRGBA *nightColTable;
	RwRGBA *dayColTable;
	float   currentDNValue;
};

struct RpHAnimNodeInfo {
	int32_t  nodeID;
	int32_t  nodeIndex;
	int32_t  flags;
	RwFrame *pFrame;
};
static_assert(sizeof(RpHAnimNodeInfo) == 16, "RpHAnimNodeInfo size mismatch");

struct RpHAnimHierarchy {
	int32_t          flags;
	int32_t          numNodes;
	RwMatrix        *pMatrixArray;
	void            *pMatrixArrayUnaligned;
	RpHAnimNodeInfo *pNodeInfo;
};
static_assert(offsetof(RpHAnimHierarchy, pMatrixArray) == 0x08, "RpHAnimHierarchy::pMatrixArray mismatch");
static_assert(offsetof(RpHAnimHierarchy, pNodeInfo) == 0x10, "RpHAnimHierarchy::pNodeInfo mismatch");

struct RpSkinBoneData {
	uint32_t  numBones;
	uint32_t  numUsedBones;
	uint8_t  *usedBoneList;
	RwMatrix *invBoneToSkinMat;
};

struct RpSkinVertexMaps {
	uint32_t  maxWeights;
	uint32_t *matrixIndices;
	float    *matrixWeights; // 4 floats per vertex (RwMatrixWeights)
};

struct RpSkinPlatformData {
	uint32_t numShaderBones;
	int32_t  useVertexShader;
};
static_assert(sizeof(RpSkinPlatformData) == 8, "RpSkinPlatformData size mismatch");

struct RpSkinSplitData {
	uint32_t  boneLimit;
	uint32_t  numMeshes;
	uint32_t  numRLE;
	uint8_t  *matrixRemapIndices;
	uint8_t  *meshRLECount;
	uint8_t  *meshRLE;
};

struct RpSkin {
	RpSkinBoneData     boneData;
	RpSkinVertexMaps   vertexMaps;
	RpSkinPlatformData platformData;
	RpSkinSplitData    skinSplitData;
	void              *unaligned;
};
static_assert(offsetof(RpSkin, vertexMaps) == 0x10, "RpSkin::vertexMaps mismatch");
static_assert(offsetof(RpSkin, skinSplitData) == 0x24, "RpSkin::skinSplitData mismatch");
static_assert(sizeof(RpSkin) == 0x40, "RpSkin size mismatch");

struct RxPipelineNodeParam {
	void *dataParam;
	void *heap;
};

struct RwIm3DVertex {
	float    x, y, z;
	float    nx, ny, nz;
	uint32_t color; // D3DCOLOR BGRA
	float    u, v;
};
static_assert(sizeof(RwIm3DVertex) == 36, "RwIm3DVertex size mismatch");

constexpr int32_t  kHAnimNoMatrices        = 0x00000002;
constexpr int32_t  kHAnimLocalSpaceMat     = 0x00004000;
constexpr uint32_t kIm3DVertexUv           = 0x00000001u;
constexpr uint32_t kIm3DAllOpaque          = 0x00000002u;
constexpr uint32_t kIm3DVertexXyz          = 0x00000008u;

constexpr uint32_t kRpGeomTristrip       = 0x00000001u;
constexpr uint32_t kRpGeomTextured       = 0x00000004u;
constexpr uint32_t kRpGeomPrelit         = 0x00000008u;
constexpr uint32_t kRpGeomNormals        = 0x00000010u;
constexpr uint32_t kRpGeomLight          = 0x00000020u;
constexpr uint32_t kRpGeomModulateMatCol = 0x00000040u;
constexpr uint32_t kRpGeomTextured2      = 0x00000080u;

constexpr uint32_t kRpMeshHeaderTristrip = 0x00000001u;
constexpr uint32_t kRpMeshHeaderTrifan   = 0x00000002u;
constexpr uint32_t kRpMeshHeaderLinelist = 0x00000004u;

constexpr uint32_t kCustomBuildingDnPipeId = 0x53F20098u;
constexpr uint32_t kCustomCarEnvMapPipeId  = 0x53F2009Au;
constexpr uint32_t kCustomBuildingPipeId   = 0x53F2009Cu;

inline const RpMesh *FirstMesh(const RpMeshHeader *hdr)
{
	return reinterpret_cast<const RpMesh *>(
		reinterpret_cast<const uint8_t *>(hdr + 1) + hdr->firstMeshOffset);
}

} // namespace mc::rw
