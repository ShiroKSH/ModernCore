// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary. No copy/mod/redistribution/bundling/AI training (see LICENSE).
#include "shader_cache.h"
#include "../core/log.h"

#include <stdio.h>
#include <string.h>
#include <unordered_map>
#include <windows.h>

namespace mc::gfx {

namespace {

constexpr uint32_t kCacheMagic     = 0x5844434Du; // 'MCDX'
constexpr uint32_t kCacheVersion   = 5u;
constexpr uint32_t kMaxEntries     = 2048u;
constexpr uint32_t kMaxBlobBytes   = 512u * 1024u;
constexpr size_t   kMaxTotalBytes  = 24u * 1024u * 1024u;

struct CacheKey {
	uint64_t lo = 0;
	uint64_t hi = 0;
	bool operator==(const CacheKey &o) const { return lo == o.lo && hi == o.hi; }
};

struct CacheKeyHash {
	size_t operator()(const CacheKey &k) const { return static_cast<size_t>(k.lo ^ (k.hi * 0x9E3779B97F4A7C15ull)); }
};

struct FileHeader {
	uint32_t magic;
	uint32_t version;
	uint32_t entryCount;
	uint32_t reserved;
};

struct EntryHeader {
	uint64_t hashLo;
	uint64_t hashHi;
	uint32_t byteSize;
	uint32_t checksum;
};

SRWLOCK g_lock        = SRWLOCK_INIT;
bool    g_loaded      = false;
bool    g_dirty       = false;
size_t  g_totalBytes  = sizeof(FileHeader);
wchar_t g_cachePath[MAX_PATH]{};
std::unordered_map<CacheKey, std::vector<uint8_t>, CacheKeyHash> g_map;

uint32_t SimpleCrc32(const uint8_t *data, size_t len)
{
	uint32_t crc = 0xFFFFFFFFu;
	for (size_t i = 0; i < len; ++i) {
		crc ^= data[i];
		for (int b = 0; b < 8; ++b)
			crc = (crc >> 1u) ^ (0xEDB88320u & (0u - (crc & 1u)));
	}
	return ~crc;
}

CacheKey HashShaderKey(const char *src, size_t len, const char *entry, const char *profile)
{
	uint64_t h1 = 14695981039346656037ull;
	uint64_t h2 = 0x84222325CBF29CE4ull;
	auto feed = [&](const uint8_t *p, size_t n) {
		for (size_t i = 0; i < n; ++i) {
			h1 = (h1 ^ p[i]) * 1099511628211ull;
			h2 = (h2 ^ static_cast<uint64_t>(p[i] + 0x9Du)) * 0x100000001B3ull;
			h2 = (h2 << 7u) | (h2 >> 57u);
		}
		h1 ^= 0xFFu; h2 ^= 0xA5u;
	};
	if (entry)   feed(reinterpret_cast<const uint8_t *>(entry), strlen(entry));
	if (profile) feed(reinterpret_cast<const uint8_t *>(profile), strlen(profile));
	if (src && len > 0) feed(reinterpret_cast<const uint8_t *>(src), len);
	return { h1, h2 };
}

void BuildCachePath()
{
	if (g_cachePath[0] != L'\0') return;
	wchar_t base[MAX_PATH]{};
	const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", base, MAX_PATH - 64);
	if (n > 0 && n < MAX_PATH - 64) {
		wchar_t dir[MAX_PATH]{};
		swprintf_s(dir, _countof(dir), L"%s\\ModernCore", base);
		CreateDirectoryW(dir, nullptr);
		swprintf_s(g_cachePath, _countof(g_cachePath), L"%s\\dxbc_cache_v1.bin", dir);
	}
}

void EnsureLoadedLocked()
{
	if (g_loaded) return;
	g_loaded = true;
	BuildCachePath();
	if (g_cachePath[0] == L'\0') return;

	HANDLE hf = CreateFileW(g_cachePath, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
	                        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
	if (hf == INVALID_HANDLE_VALUE) return;

	LARGE_INTEGER fsz{};
	if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart < static_cast<LONGLONG>(sizeof(FileHeader)) ||
	    fsz.QuadPart > 32LL * 1024LL * 1024LL) {
		CloseHandle(hf);
		return;
	}

	std::vector<uint8_t> raw(static_cast<size_t>(fsz.QuadPart));
	DWORD got = 0;
	const bool okRead = ReadFile(hf, raw.data(), static_cast<DWORD>(raw.size()), &got, nullptr) &&
	                    got == static_cast<DWORD>(raw.size());
	CloseHandle(hf);
	if (!okRead) return;

	FileHeader hdr{};
	memcpy(&hdr, raw.data(), sizeof(hdr));
	if (hdr.magic != kCacheMagic || hdr.version != kCacheVersion || hdr.entryCount > kMaxEntries)
		return;

	size_t off = sizeof(FileHeader);
	uint32_t loaded = 0;
	for (uint32_t i = 0; i < hdr.entryCount; ++i) {
		if (off + sizeof(EntryHeader) > raw.size()) break;
		EntryHeader eh{};
		memcpy(&eh, raw.data() + off, sizeof(eh));
		off += sizeof(EntryHeader);
		if (eh.byteSize == 0 || eh.byteSize > kMaxBlobBytes || off + eh.byteSize > raw.size()) break;
		if (SimpleCrc32(raw.data() + off, eh.byteSize) != eh.checksum) {
			off += eh.byteSize;
			continue;
		}
		if (g_totalBytes + sizeof(EntryHeader) + eh.byteSize > kMaxTotalBytes) break;
		std::vector<uint8_t> blob(raw.data() + off, raw.data() + off + eh.byteSize);
		auto res = g_map.emplace(CacheKey{ eh.hashLo, eh.hashHi }, std::move(blob));
		if (res.second) g_totalBytes += sizeof(EntryHeader) + eh.byteSize;
		off += eh.byteSize;
		++loaded;
	}
	if (loaded > 0)
		LogInfo("ShaderCache: loaded %u cached DXBC shaders from disk", loaded);
}

} // namespace

bool ShaderCacheLookup(const char *src, size_t len, const char *entry, const char *profile,
                       std::vector<uint8_t> &outDxbc)
{
	const CacheKey key = HashShaderKey(src, len, entry, profile);
	AcquireSRWLockExclusive(&g_lock);
	EnsureLoadedLocked();
	auto it = g_map.find(key);
	const bool found = (it != g_map.end() && !it->second.empty());
	if (found)
		outDxbc = it->second;
	ReleaseSRWLockExclusive(&g_lock);
	return found;
}

void ShaderCacheStore(const char *src, size_t len, const char *entry, const char *profile,
                      const std::vector<uint8_t> &dxbc)
{
	if (dxbc.empty() || dxbc.size() > kMaxBlobBytes) return;
	const CacheKey key = HashShaderKey(src, len, entry, profile);
	AcquireSRWLockExclusive(&g_lock);
	EnsureLoadedLocked();
	auto it = g_map.find(key);
	if (it != g_map.end()) {
		if (it->second != dxbc) {
			g_totalBytes = g_totalBytes - it->second.size() + dxbc.size();
			it->second = dxbc;
			g_dirty = true;
		}
	} else if (g_map.size() < kMaxEntries && g_totalBytes + sizeof(EntryHeader) + dxbc.size() <= kMaxTotalBytes) {
		g_map[key] = dxbc;
		g_totalBytes += sizeof(EntryHeader) + dxbc.size();
		g_dirty = true;
	}
	ReleaseSRWLockExclusive(&g_lock);
}

void ShaderCacheFlush()
{
	std::vector<uint8_t> out;
	wchar_t targetPath[MAX_PATH]{};
	uint32_t count = 0;

	AcquireSRWLockExclusive(&g_lock);
	EnsureLoadedLocked();
	if (!g_dirty || g_cachePath[0] == L'\0' || g_map.empty()) {
		ReleaseSRWLockExclusive(&g_lock);
		return;
	}
	g_dirty = false;
	memcpy(targetPath, g_cachePath, sizeof(targetPath));

	count = static_cast<uint32_t>(g_map.size());
	size_t totalBytes = sizeof(FileHeader);
	for (const auto &kv : g_map)
		totalBytes += sizeof(EntryHeader) + kv.second.size();
	out.resize(totalBytes);
	size_t wOff = 0;
	FileHeader hdr{ kCacheMagic, kCacheVersion, count, 0u };
	memcpy(out.data() + wOff, &hdr, sizeof(hdr));
	wOff += sizeof(hdr);
	for (const auto &kv : g_map) {
		EntryHeader eh{
			kv.first.lo, kv.first.hi,
			static_cast<uint32_t>(kv.second.size()),
			SimpleCrc32(kv.second.data(), kv.second.size())
		};
		memcpy(out.data() + wOff, &eh, sizeof(eh));
		wOff += sizeof(eh);
		memcpy(out.data() + wOff, kv.second.data(), kv.second.size());
		wOff += kv.second.size();
	}
	ReleaseSRWLockExclusive(&g_lock);

	wchar_t tmpPath[MAX_PATH]{};
	swprintf_s(tmpPath, _countof(tmpPath), L"%s.%lu.%lu.tmp", targetPath,
	           static_cast<unsigned long>(GetCurrentProcessId()),
	           static_cast<unsigned long>(GetCurrentThreadId()));
	HANDLE hf = CreateFileW(tmpPath, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
	bool saved = false;
	if (hf != INVALID_HANDLE_VALUE) {
		DWORD written = 0;
		const bool ok = WriteFile(hf, out.data(), static_cast<DWORD>(out.size()), &written, nullptr) &&
		                written == static_cast<DWORD>(out.size());
		CloseHandle(hf);
		if (ok && MoveFileExW(tmpPath, targetPath, MOVEFILE_REPLACE_EXISTING)) {
			saved = true;
			LogInfo("ShaderCache: saved %u DXBC shaders (%u KB)", count, static_cast<unsigned>(out.size() / 1024u));
		} else {
			DeleteFileW(tmpPath);
		}
	}
	if (!saved) {
		AcquireSRWLockExclusive(&g_lock);
		g_dirty = true;
		ReleaseSRWLockExclusive(&g_lock);
	}
}

} // namespace mc::gfx
