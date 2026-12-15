// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "math_sse2.h"

#include "../core/log.h"
#include "../core/patch.h"

#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <windows.h>

namespace mc::sim {

namespace {

struct Vec3 { float x, y, z; };
struct CSimpleTransformGta { float x, y, z, heading; };
struct CMatrixGta {
	float rx, ry, rz; DWORD pad0;
	float ux, uy, uz; DWORD pad1;
	float ax, ay, az; DWORD pad2;
	float px, py, pz; DWORD pad3;
	void *attach;
	DWORD ownsAttach;
};

constexpr uintptr_t kSlerpAddr       = 0x59C300u;
constexpr uintptr_t kHAnimIDGetIndex = 0x7C51A0u;
constexpr uintptr_t kTransformPoint  = 0x54ECE0u;
constexpr uintptr_t kTransformPoints = 0x54ED20u;

uintptr_t g_slerpOrig          = 0;

struct HAnimIdxSlot {
	uint8_t *h;
	int      id;
	int      idx;
};
HAnimIdxSlot g_hanimIdx[2048]{};

inline int32_t Rel32(const void *from, const void *to)
{
	return static_cast<int32_t>(reinterpret_cast<intptr_t>(to) - (reinterpret_cast<intptr_t>(from) + 5));
}

inline bool SafeMatch(uintptr_t addr, const uint8_t *expect, size_t len)
{
	return IsReadableRange(reinterpret_cast<const void *>(addr), len) &&
	       memcmp(reinterpret_cast<const void *>(addr), expect, len) == 0;
}

inline void StoreVec3(float *dst, __m128 v)
{
	_mm_storel_pi(reinterpret_cast<__m64 *>(dst), v);
	_mm_store_ss(dst + 2, _mm_movehl_ps(v, v));
}

inline void FastSinCos(float a, float &s, float &c)
{
	if (a == 0.0f) { s = 0.0f; c = 1.0f; return; }
	static constexpr float kTwoOverPi  = 0.63661977236758134308f;
	static constexpr float kPiOver2Hi  = 1.5707962512969970703125f;
	static constexpr float kPiOver2Lo  = 7.54978941586159635335207e-8f;
	static constexpr float kPiOver2Lo2 = 5.39030252995776476554468e-15f;

	const float kf = floorf(a * kTwoOverPi + 0.5f);
	const int k = static_cast<int>(kf);
	const float r = ((a - kf * kPiOver2Hi) - kf * kPiOver2Lo) - kf * kPiOver2Lo2;
	const float r2 = r * r;
	const float sr = r + r * r2 * (-0.16666667163372039795f + r2 * (0.00833333102054893970f - r2 * 0.00019839523980044760f));
	const float cr = 1.0f + r2 * (-0.5f + r2 * (0.04166666418313980103f - r2 * 0.00138883973018452525f));
	switch (k & 3) {
	case 0: s = sr;  c = cr;  break;
	case 1: s = cr;  c = -sr; break;
	case 2: s = -sr; c = -cr; break;
	case 3: s = -cr; c = sr;  break;
	}
}

void __fastcall HkSetRotateXOnly(CMatrixGta *m, void *, float a)
{
	float s = 0.0f, c = 1.0f; FastSinCos(a, s, c);
	m->rx = 1.0f; m->ry = 0.0f; m->rz = 0.0f;
	m->ux = 0.0f; m->uy = c;    m->uz = s;
	m->ax = 0.0f; m->ay = -s;   m->az = c;
}

void __fastcall HkSetRotateYOnly(CMatrixGta *m, void *, float a)
{
	float s = 0.0f, c = 1.0f; FastSinCos(a, s, c);
	m->rx = c;    m->ry = 0.0f; m->rz = -s;
	m->ux = 0.0f; m->uy = 1.0f; m->uz = 0.0f;
	m->ax = s;    m->ay = 0.0f; m->az = c;
}

void __fastcall HkSetRotateZOnly(CMatrixGta *m, void *, float a)
{
	float s = 0.0f, c = 1.0f; FastSinCos(a, s, c);
	m->rx = c;    m->ry = s;    m->rz = 0.0f;
	m->ux = -s;   m->uy = c;    m->uz = 0.0f;
	m->ax = 0.0f; m->ay = 0.0f; m->az = 1.0f;
}

void __fastcall HkSetRotateX(CMatrixGta *m, void *, float a)
{
	HkSetRotateXOnly(m, nullptr, a);
	m->px = 0.0f; m->py = 0.0f; m->pz = 0.0f;
}

void __fastcall HkSetRotateY(CMatrixGta *m, void *, float a)
{
	HkSetRotateYOnly(m, nullptr, a);
	m->px = 0.0f; m->py = 0.0f; m->pz = 0.0f;
}

void __fastcall HkSetRotateZ(CMatrixGta *m, void *, float a)
{
	HkSetRotateZOnly(m, nullptr, a);
	m->px = 0.0f; m->py = 0.0f; m->pz = 0.0f;
}

CMatrixGta *__cdecl HkMatrixMul(CMatrixGta *out, const CMatrixGta *a, const CMatrixGta *b)
{
	const __m128 a0 = _mm_loadu_ps(&a->rx);
	const __m128 a1 = _mm_loadu_ps(&a->ux);
	const __m128 a2 = _mm_loadu_ps(&a->ax);
	const __m128 a3 = _mm_loadu_ps(&a->px);

	auto mulRow = [&](const float *r) {
		return _mm_add_ps(
			_mm_add_ps(_mm_mul_ps(_mm_set1_ps(r[0]), a0), _mm_mul_ps(_mm_set1_ps(r[1]), a1)),
			_mm_mul_ps(_mm_set1_ps(r[2]), a2));
	};

	const __m128 r0 = mulRow(&b->rx);
	const __m128 r1 = mulRow(&b->ux);
	const __m128 r2 = mulRow(&b->ax);
	const __m128 r3 = _mm_add_ps(mulRow(&b->px), a3);

	StoreVec3(&out->rx, r0);
	StoreVec3(&out->ux, r1);
	StoreVec3(&out->ax, r2);
	StoreVec3(&out->px, r3);
	out->attach     = nullptr;
	out->ownsAttach = 0;
	return out;
}

Vec3 *__cdecl HkMulMatrixVec(Vec3 *out, const CMatrixGta *m, const Vec3 *v)
{
	const __m128 r = _mm_add_ps(
		_mm_add_ps(_mm_mul_ps(_mm_set1_ps(v->x), _mm_loadu_ps(&m->rx)),
		           _mm_mul_ps(_mm_set1_ps(v->y), _mm_loadu_ps(&m->ux))),
		_mm_add_ps(_mm_mul_ps(_mm_set1_ps(v->z), _mm_loadu_ps(&m->ax)),
		           _mm_loadu_ps(&m->px)));
	StoreVec3(&out->x, r);
	return out;
}

CMatrixGta *__cdecl HkMatrixInvert(const CMatrixGta *in, CMatrixGta *out)
{
	const __m128 r0 = _mm_set_ps(0.0f, in->ax, in->ux, in->rx);
	const __m128 r1 = _mm_set_ps(0.0f, in->ay, in->uy, in->ry);
	const __m128 r2 = _mm_set_ps(0.0f, in->az, in->uz, in->rz);
	const __m128 p  = _mm_add_ps(
		_mm_add_ps(_mm_mul_ps(_mm_set1_ps(in->px), r0), _mm_mul_ps(_mm_set1_ps(in->py), r1)),
		_mm_mul_ps(_mm_set1_ps(in->pz), r2));
	const __m128 negP = _mm_xor_ps(p, _mm_set1_ps(-0.0f));

	StoreVec3(&out->rx, r0);
	StoreVec3(&out->ux, r1);
	StoreVec3(&out->ax, r2);
	StoreVec3(&out->px, negP);
	return out;
}

Vec3 *__cdecl HkCrossProduct(Vec3 *out, const Vec3 *a, const Vec3 *b)
{
	const __m128 va = _mm_set_ps(0.0f, a->z, a->y, a->x);
	const __m128 vb = _mm_set_ps(0.0f, b->z, b->y, b->x);
	const __m128 aYzx = _mm_shuffle_ps(va, va, _MM_SHUFFLE(3, 0, 2, 1));
	const __m128 bYzx = _mm_shuffle_ps(vb, vb, _MM_SHUFFLE(3, 0, 2, 1));
	const __m128 c = _mm_sub_ps(_mm_mul_ps(va, bYzx), _mm_mul_ps(aYzx, vb));
	StoreVec3(&out->x, _mm_shuffle_ps(c, c, _MM_SHUFFLE(3, 0, 2, 1)));
	return out;
}

inline float SinPoly(float x)
{
	const float x2 = x * x;
	return x * (0.9999999765893699f + x2 * (-0.16666647634365314f + x2 * (0.008332899819376866f + x2 * (-0.00019800897549276573f + x2 * 2.5904881178100494e-06f))));
}

void __fastcall HkSlerp(float *self, void *, const float *from, const float *to, float halftheta, float sinInv, float t)
{
	if (halftheta == 0.0f) {
		self[0] = to[0]; self[1] = to[1]; self[2] = to[2]; self[3] = to[3];
		return;
	}
	if (!(halftheta > 0.0f && halftheta <= 3.14159274f && t >= 0.0f && t <= 1.0f)) {
		reinterpret_cast<void(__thiscall *)(float *, const float *, const float *, float, float, float)>(g_slerpOrig)(
			self, from, to, halftheta, sinInv, t);
		return;
	}
	float a = 0.0f, b = 0.0f;
	if (halftheta > 1.57079637f) {
		const float th = 3.14159274f - halftheta;
		a = SinPoly((1.0f - t) * th) * sinInv;
		b = -(SinPoly(th * t) * sinInv);
	} else {
		a = SinPoly((1.0f - t) * halftheta) * sinInv;
		b = SinPoly(halftheta * t) * sinInv;
	}
	self[0] = a * from[0] + b * to[0];
	self[1] = b * to[1] + a * from[1];
	self[2] = b * to[2] + a * from[2];
	self[3] = b * to[3] + a * from[3];
}

void __cdecl HkTransformPoint(Vec3 *out, const CSimpleTransformGta *t, const Vec3 *in)
{
	float s = 0.0f, c = 1.0f;
	FastSinCos(t->heading, s, c);
	const float ix = in->x, iy = in->y, iz = in->z;
	out->x = c * ix - s * iy + t->x;
	out->y = c * iy + s * ix + t->y;
	out->z = iz + t->z;
}

void __cdecl HkTransformPoints(Vec3 *out, int count, const CSimpleTransformGta *t, const Vec3 *in)
{
	if (count <= 0) return;
	float s = 0.0f, c = 1.0f;
	FastSinCos(t->heading, s, c);
	const float tx = t->x, ty = t->y, tz = t->z;
	for (int i = 0; i < count; ++i) {
		const float ix = in[i].x, iy = in[i].y, iz = in[i].z;
		out[i].x = c * ix - s * iy + tx;
		out[i].y = c * iy + s * ix + ty;
		out[i].z = iz + tz;
	}
}

int __cdecl HkHAnimIDGetIndex(uint8_t *h, int id)
{
	const int n = *reinterpret_cast<const int *>(h + 4);
	const auto *info = *reinterpret_cast<const uint8_t *const *>(h + 0x10);
	const uint32_t idx = ((static_cast<uint32_t>(reinterpret_cast<uintptr_t>(h)) >> 4) ^
	                      ((static_cast<uint32_t>(id) * 2654435761u) >> 21)) & 2047u;
	HAnimIdxSlot &s = g_hanimIdx[idx];
	if (s.h == h && s.id == id && s.idx < n && *reinterpret_cast<const int *>(info + 16 * s.idx) == id)
		return s.idx;
	for (int i = 0; i < n; ++i) {
		if (*reinterpret_cast<const int *>(info + 16 * i) == id) {
			s = { h, id, i };
			return i;
		}
	}
	return -1;
}

using NextKeyFrameFn = bool(__thiscall *)(void *node);
constexpr uintptr_t kAnimNodeUpdateAddr  = 0x004D06C0u;
constexpr uintptr_t kAnimNodeNextKfAddr  = 0x004D04A0u;

bool __fastcall HkAnimNodeUpdate(uint8_t *node, void *, Vec3 *outTrans, float *outRot, float weight)
{
	outTrans->x = 0.0f; outTrans->y = 0.0f; outTrans->z = 0.0f;
	_mm_storeu_ps(outRot, _mm_setzero_ps());
	bool ended = false;
	auto *assoc = *reinterpret_cast<uint8_t *const *>(node + 0x14u);
	if ((*reinterpret_cast<const uint8_t *>(assoc + 0x2Eu) & 1u) != 0u) {
		float rem = *reinterpret_cast<const float *>(node + 0x0Cu) - *reinterpret_cast<const float *>(assoc + 0x28u);
		*reinterpret_cast<float *>(node + 0x0Cu) = rem;
		if (rem <= 0.0f)
			ended = reinterpret_cast<NextKeyFrameFn>(kAnimNodeNextKfAddr)(node);
	}
	assoc = *reinterpret_cast<uint8_t *const *>(node + 0x14u);
	float w = *reinterpret_cast<const float *>(assoc + 0x18u);
	if ((*reinterpret_cast<const uint8_t *>(assoc + 0x2Eu) & 0x10u) == 0u)
		w *= weight;
	if (!(w > 0.0f))
		return ended;

	const auto *seq = *reinterpret_cast<const uint8_t *const *>(node + 0x10u);
	const uint8_t seqFlags = *reinterpret_cast<const uint8_t *>(seq + 0x04u);
	const bool hasTrans = (seqFlags & 2u) != 0u;
	const uint32_t stride = hasTrans ? 32u : 20u;
	const auto *frames = *reinterpret_cast<const uint8_t *const *>(seq + 0x08u);
	const int32_t idxB = *reinterpret_cast<const int16_t *>(node + 0x0Au);
	const int32_t idxA = *reinterpret_cast<const int16_t *>(node + 0x08u);
	const uint8_t *fB = frames + static_cast<intptr_t>(idxB) * static_cast<intptr_t>(stride);
	const uint8_t *fA = frames + static_cast<intptr_t>(idxA) * static_cast<intptr_t>(stride);

	const float dt = *reinterpret_cast<const float *>(fA + 0x10u);
	const float t  = (dt != 0.0f) ? ((dt - *reinterpret_cast<const float *>(node + 0x0Cu)) / dt) : 0.0f;

	if (hasTrans) {
		const auto *tB = reinterpret_cast<const float *>(fB + 0x14u);
		const auto *tA = reinterpret_cast<const float *>(fA + 0x14u);
		outTrans->x = (tB[0] + (tA[0] - tB[0]) * t) * w;
		outTrans->y = (tB[1] + (tA[1] - tB[1]) * t) * w;
		outTrans->z = (tB[2] + (tA[2] - tB[2]) * t) * w;
	}
	if ((seqFlags & 1u) != 0u) {
		const auto *qB = reinterpret_cast<const float *>(fB);
		const auto *qA = reinterpret_cast<const float *>(fA);
		const float ht = *reinterpret_cast<const float *>(node + 0x00u);
		const float si = *reinterpret_cast<const float *>(node + 0x04u);
		__m128 qRes;
		if (ht == 0.0f) {
			qRes = _mm_loadu_ps(qA);
		} else if (ht > 0.0f && ht <= 3.14159274f && t >= 0.0f && t <= 1.0f) {
			float a, b;
			if (ht > 1.57079637f) {
				const float th = 3.14159274f - ht;
				a = SinPoly((1.0f - t) * th) * si;
				b = -(SinPoly(th * t) * si);
			} else {
				a = SinPoly((1.0f - t) * ht) * si;
				b = SinPoly(ht * t) * si;
			}
			qRes = _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(qB), _mm_set1_ps(a)),
			                  _mm_mul_ps(_mm_loadu_ps(qA), _mm_set1_ps(b)));
		} else {
			HkSlerp(outRot, nullptr, qB, qA, ht, si, t);
			qRes = _mm_loadu_ps(outRot);
		}
		_mm_storeu_ps(outRot, _mm_mul_ps(qRes, _mm_set1_ps(w)));
	}
	return ended;
}

void __fastcall HkUpdateRwMatrix(const CMatrixGta *self, void *, CMatrixGta *rwMat)
{
	const __m128i mClearW = _mm_set_epi32(0, -1, -1, -1);
	const __m128  mMask   = _mm_castsi128_ps(mClearW);
	const uint32_t newFlags = rwMat->pad0 & ~0x00020003u;
	const __m128 r0 = _mm_castsi128_ps(_mm_or_si128(_mm_and_si128(_mm_castps_si128(_mm_loadu_ps(&self->rx)), mClearW),
	                                                _mm_set_epi32(static_cast<int>(newFlags), 0, 0, 0)));
	_mm_storeu_ps(&rwMat->rx, r0);
	_mm_storeu_ps(&rwMat->ux, _mm_and_ps(_mm_loadu_ps(&self->ux), mMask));
	_mm_storeu_ps(&rwMat->ax, _mm_and_ps(_mm_loadu_ps(&self->ax), mMask));
	_mm_storeu_ps(&rwMat->px, _mm_and_ps(_mm_loadu_ps(&self->px), mMask));
}

void __cdecl HkHAnimStdKeyFrameToMatrix(CMatrixGta *dst, const uint8_t *kf)
{
	const float *q = reinterpret_cast<const float *>(kf + 0x08u);
	const float *t = reinterpret_cast<const float *>(kf + 0x18u);
	const float qx = q[0], qy = q[1], qz = q[2], qw = q[3];
	const float x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
	const float xx = qx * x2, yy = qy * y2, zz = qz * z2;
	const float xy = qx * y2, xz = qx * z2, yz = qy * z2;
	const float wx = qw * x2, wy = qw * y2, wz = qw * z2;
	// Full 16B stores avoid STLF stalls when RpHAnimHierarchyUpdateMatrices immediately multiplies parent*child.
	const __m128 r0 = _mm_set_ps(0.0f, xz - wy, xy + wz, 1.0f - (yy + zz));
	const __m128i r0i = _mm_or_si128(_mm_castps_si128(r0), _mm_set_epi32(3, 0, 0, 0));
	_mm_storeu_ps(&dst->rx, _mm_castsi128_ps(r0i));
	_mm_storeu_ps(&dst->ux, _mm_set_ps(0.0f, yz + wx, 1.0f - (xx + zz), xy - wz));
	_mm_storeu_ps(&dst->ax, _mm_set_ps(0.0f, 1.0f - (xx + yy), yz - wx, xz + wy));
	_mm_storeu_ps(&dst->px, _mm_set_ps(0.0f, t[2], t[1], t[0]));
}

} // namespace

void InstallMatAnimSse2()
{
	struct PatchDesc { uintptr_t addr; const uint8_t *expect; size_t len; const void *hook; };
	static constexpr uint8_t kExRXO[] = { 0xD9, 0x44, 0x24, 0x04, 0x33, 0xC0, 0xD9, 0xFF, 0xC7, 0x01 };
	static constexpr uint8_t kExRYO[] = { 0xD9, 0x44, 0x24, 0x04, 0x33, 0xC0, 0xD9, 0xFF, 0x89, 0x41, 0x04 };
	static constexpr uint8_t kExRZO[] = { 0xD9, 0x44, 0x24, 0x04, 0x33, 0xC0, 0xD9, 0xFF, 0x89, 0x41, 0x08 };
	static constexpr uint8_t kExMul[] = { 0x83, 0xEC, 0x4C, 0x8B, 0x44, 0x24, 0x54, 0x8B, 0x4C, 0x24, 0x58 };
	static constexpr uint8_t kExMV[]  = { 0x83, 0xEC, 0x0C, 0x8B, 0x44, 0x24, 0x14, 0x8B, 0x4C, 0x24, 0x18 };
	static constexpr uint8_t kExInv[] = { 0x8B, 0x44, 0x24, 0x08, 0x33, 0xC9, 0x89, 0x48, 0x30 };
	static constexpr uint8_t kExCr[]  = { 0x83, 0xEC, 0x0C, 0x8B, 0x4C, 0x24, 0x18, 0x8B, 0x44, 0x24, 0x14 };

	static constexpr uint8_t kExTp[]  = { 0x8B, 0x44, 0x24, 0x08, 0xD9, 0x40, 0x0C, 0x8B, 0x4C, 0x24, 0x0C, 0xD9, 0xFF };
	static constexpr uint8_t kExTps[] = { 0x51, 0x8B, 0x54, 0x24, 0x10, 0xD9, 0x42, 0x0C, 0x56, 0xD9, 0xFF };

	const PatchDesc patches[] = {
		{ 0x59AFA0u,        kExRXO,  sizeof(kExRXO),  reinterpret_cast<const void *>(&HkSetRotateXOnly) },
		{ 0x59AFE0u,        kExRYO,  sizeof(kExRYO),  reinterpret_cast<const void *>(&HkSetRotateYOnly) },
		{ 0x59B020u,        kExRZO,  sizeof(kExRZO),  reinterpret_cast<const void *>(&HkSetRotateZOnly) },
		{ 0x59B060u,        kExRXO,  sizeof(kExRXO),  reinterpret_cast<const void *>(&HkSetRotateX) },
		{ 0x59B0A0u,        kExRYO,  sizeof(kExRYO),  reinterpret_cast<const void *>(&HkSetRotateY) },
		{ 0x59B0E0u,        kExRZO,  sizeof(kExRZO),  reinterpret_cast<const void *>(&HkSetRotateZ) },
		{ 0x59BE30u,        kExMul,  sizeof(kExMul),  reinterpret_cast<const void *>(&HkMatrixMul) },
		{ 0x59C890u,        kExMV,   sizeof(kExMV),   reinterpret_cast<const void *>(&HkMulMatrixVec) },
		{ 0x59B920u,        kExInv,  sizeof(kExInv),  reinterpret_cast<const void *>(&HkMatrixInvert) },
		{ 0x59C730u,        kExCr,   sizeof(kExCr),   reinterpret_cast<const void *>(&HkCrossProduct) },
		{ kTransformPoint,  kExTp,   sizeof(kExTp),   reinterpret_cast<const void *>(&HkTransformPoint) },
		{ kTransformPoints, kExTps,  sizeof(kExTps),  reinterpret_cast<const void *>(&HkTransformPoints) },
	};

	int matDone = 0;
	for (const PatchDesc &p : patches) {
		if (!SafeMatch(p.addr, p.expect, p.len)) continue;
		uint8_t jmp[5] = { 0xE9u, 0, 0, 0, 0 };
		const int32_t rel = Rel32(reinterpret_cast<const void *>(p.addr), p.hook);
		memcpy(jmp + 1, &rel, 4);
		if (PatchBytes(p.addr, nullptr, jmp, 5)) ++matDone;
	}

	static constexpr uint8_t kSlerpEx[] = { 0xD9, 0x44, 0x24, 0x0C, 0xD8, 0x1D, 0x50, 0x8B, 0x85, 0x00 };
	static constexpr uint8_t kIdxEx[]   = { 0x8B, 0x54, 0x24, 0x04, 0x56, 0x83, 0xC8, 0xFF };
	int animDone = 0;
	if (SafeMatch(kSlerpAddr, kSlerpEx, sizeof(kSlerpEx))) {
		auto *tr = static_cast<uint8_t *>(VirtualAlloc(nullptr, 32, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
		if (tr) {
			memcpy(tr, kSlerpEx, sizeof(kSlerpEx));
			tr[10] = 0xE9u;
			const int32_t back = Rel32(tr + 10, reinterpret_cast<const void *>(kSlerpAddr + sizeof(kSlerpEx)));
			memcpy(tr + 11, &back, 4);
			FlushInstructionCache(GetCurrentProcess(), tr, 32);
			g_slerpOrig = reinterpret_cast<uintptr_t>(tr);
			uint8_t jmp[5] = { 0xE9u, 0, 0, 0, 0 };
			const int32_t rel = Rel32(reinterpret_cast<const void *>(kSlerpAddr), reinterpret_cast<const void *>(&HkSlerp));
			memcpy(jmp + 1, &rel, 4);
			if (PatchBytes(kSlerpAddr, nullptr, jmp, 5)) ++animDone;
		}
	}
	if (SafeMatch(kHAnimIDGetIndex, kIdxEx, sizeof(kIdxEx))) {
		uint8_t jmp[5] = { 0xE9u, 0, 0, 0, 0 };
		const int32_t rel = Rel32(reinterpret_cast<const void *>(kHAnimIDGetIndex), reinterpret_cast<const void *>(&HkHAnimIDGetIndex));
		memcpy(jmp + 1, &rel, 4);
		if (PatchBytes(kHAnimIDGetIndex, nullptr, jmp, 5)) ++animDone;
	}
	static constexpr uint8_t kAnimUpdEx[] = { 0x83, 0xEC, 0x24, 0x33, 0xC0, 0x55, 0x8B, 0x6C, 0x24, 0x2C };
	if (SafeMatch(kAnimNodeUpdateAddr, kAnimUpdEx, sizeof(kAnimUpdEx))) {
		uint8_t jmp[5] = { 0xE9u, 0, 0, 0, 0 };
		const int32_t rel = Rel32(reinterpret_cast<const void *>(kAnimNodeUpdateAddr), reinterpret_cast<const void *>(&HkAnimNodeUpdate));
		memcpy(jmp + 1, &rel, 4);
		if (PatchBytes(kAnimNodeUpdateAddr, nullptr, jmp, 5)) ++animDone;
	}
	static constexpr uint8_t kKfMatEx[] = { 0x83, 0xEC, 0x28, 0x8B, 0x4C, 0x24, 0x30, 0xD9, 0x41, 0x08 };
	if (SafeMatch(0x007C5B80u, kKfMatEx, sizeof(kKfMatEx))) {
		uint8_t jmp[5] = { 0xE9u, 0, 0, 0, 0 };
		const int32_t rel = Rel32(reinterpret_cast<const void *>(0x007C5B80u), reinterpret_cast<const void *>(&HkHAnimStdKeyFrameToMatrix));
		memcpy(jmp + 1, &rel, 4);
		if (PatchBytes(0x007C5B80u, nullptr, jmp, 5)) ++animDone;
	}
	static constexpr uint8_t kUpdRwEx[] = { 0x8B, 0x11, 0x8B, 0x44, 0x24, 0x04, 0x89, 0x10, 0x8B, 0x51, 0x04 };
	if (SafeMatch(0x0059AD70u, kUpdRwEx, sizeof(kUpdRwEx))) {
		uint8_t jmp[5] = { 0xE9u, 0, 0, 0, 0 };
		const int32_t rel = Rel32(reinterpret_cast<const void *>(0x0059AD70u), reinterpret_cast<const void *>(&HkUpdateRwMatrix));
		memcpy(jmp + 1, &rel, 4);
		if (PatchBytes(0x0059AD70u, nullptr, jmp, 5)) ++matDone;
	}

	LogInfo("MathSse2 [Mat/Anim]: CMatrix+Trig=%d/13 Anim=%d/4", matDone, animDone);
}

} // namespace mc::sim
