// Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved.
// Build-time HLSL -> DXBC precompiler for ModernCore built-in shaders.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3dcompiler.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#pragma comment(lib, "d3dcompiler.lib")

namespace {

std::string ReadFile(const char *path)
{
	std::ifstream f(path, std::ios::binary);
	if (!f) return {};
	std::ostringstream ss;
	ss << f.rdbuf();
	return ss.str();
}

std::string ExtractRaw(const std::string &src, const char *marker, const char *delim)
{
	size_t p = src.find(marker);
	if (p == std::string::npos) return {};
	std::string open = std::string("R\"") + delim + "(";
	std::string close = std::string(")") + delim + "\"";
	size_t s = src.find(open, p);
	if (s == std::string::npos) return {};
	s += open.size();
	size_t e = src.find(close, s);
	if (e == std::string::npos) return {};
	return src.substr(s, e - s);
}

struct Job {
	const char *entry;
	const char *profile;
	const std::string *src;
	std::vector<uint8_t> dxbc;
	std::string errMsg;
	bool ok = false;
};

} // namespace

int main(int argc, char **argv)
{
	const char *outPath = (argc >= 2) ? argv[1] : "build\\precompiled_shaders.h";

	const std::string ffpFile  = ReadFile("src\\gfx\\d3d11_shaders.cpp");
	const std::string retFile  = ReadFile("src\\gfx\\retained_shaders.cpp");
	const std::string hbaoFile = ReadFile("src\\gfx\\hbao_pass.cpp");
	const std::string wtFile   = ReadFile("src\\gfx\\world_text_gpu.cpp");
	const std::string ovFile   = ReadFile("src\\ui\\overlay_renderer.cpp");

	const std::string ffpVs  = ExtractRaw(ffpFile,  "kFfpVsHlsl",          "HLSL");
	const std::string ffpPs  = ExtractRaw(ffpFile,  "kFfpPsHlsl",          "HLSL");
	const std::string ret1A  = ExtractRaw(retFile,  "kRetainedHlslPart1A", "HLSL");
	const std::string ret1B  = ExtractRaw(retFile,  "kRetainedHlslPart1B", "HLSL");
	const std::string ret2   = ExtractRaw(retFile,  "kRetainedHlslPart2",  "HLSL");
	const std::string retAll = ret1A + "\n" + ret1B + "\n" + ret2;
	const std::string hbao   = ExtractRaw(hbaoFile, "kHbaoHlsl",           "HLSL");
	const std::string hbaoMs = ExtractRaw(hbaoFile, "kHbaoMsHlsl",         "HLSL");
	const std::string wtSrc  = ExtractRaw(wtFile,   "kWorldTextShaderSrc", "");
	const std::string ovSrc  = ExtractRaw(ovFile,   "kUiSdfShaderSrc",     "");

	if (ffpVs.empty() || ffpPs.empty() || ret1A.empty() || ret1B.empty() || ret2.empty() ||
	    hbao.empty() || hbaoMs.empty() || wtSrc.empty() || ovSrc.empty()) {
		fprintf(stderr, "gen_shaders: failed to extract one or more HLSL blocks\n");
		return 1;
	}

	std::vector<Job> jobs = {
		{ "VsFfp3D",                     "vs_5_0", &ffpVs },
		{ "VsFfpRHW",                    "vs_5_0", &ffpVs },
		{ "PsFfp",                       "ps_5_0", &ffpPs },
		{ "PsFfpATMsaa",                 "ps_5_0", &ffpPs },
		{ "PsFfpTexModNoAT",             "ps_5_0", &ffpPs },
		{ "PsFfpTexModAT",               "ps_5_0", &ffpPs },
		{ "PsFfpTexModATMsaa",           "ps_5_0", &ffpPs },
		{ "PsFfpTexOnlyNoAT",            "ps_5_0", &ffpPs },
		{ "PsFfpColorNoAT",              "ps_5_0", &ffpPs },
		{ "PsFfpColorAT",                "ps_5_0", &ffpPs },
		{ "PsFfpTfacNoAT",               "ps_5_0", &ffpPs },
		{ "PsFfpTfacTexAlphaAT",         "ps_5_0", &ffpPs },
		{ "PsFfpConstTexAlpha",          "ps_5_0", &ffpPs },
		{ "PsFfpCarEnvNoAT",             "ps_5_0", &ffpPs },
		{ "PsFfpCarEnvAT",               "ps_5_0", &ffpPs },
		{ "VsBlit",                      "vs_5_0", &ffpPs },
		{ "VsBlitRect",                  "vs_5_0", &ffpPs },
		{ "VsHudTile",                   "vs_5_0", &ffpPs },
		{ "PsBlit",                      "ps_5_0", &ffpPs },
		{ "PsBlitGamma",                 "ps_5_0", &ffpPs },
		{ "PsSolid",                     "ps_5_0", &ffpPs },
		{ "PsHudComp",                   "ps_5_0", &ffpPs },
		{ "VsRetainedRigid",             "vs_5_0", &retAll },
		{ "VsRetainedMerged",            "vs_5_0", &retAll },
		{ "VsRetainedMergedOpaque",      "vs_5_0", &retAll },
		{ "VsRetainedMergedCutout",      "vs_5_0", &retAll },
		{ "VsRetainedSkinned",           "vs_5_0", &retAll },
		{ "VsRetainedIm3D",              "vs_5_0", &retAll },
		{ "PsRetainedArray",             "ps_5_0", &retAll },
		{ "PsRetainedArrayMsaa",         "ps_5_0", &retAll },
		{ "PsRetainedSingle",            "ps_5_0", &retAll },
		{ "PsRetainedSingleMsaa",        "ps_5_0", &retAll },
		{ "PsRetainedArrayOpaque",       "ps_5_0", &retAll },
		{ "PsRetainedArrayMergedOpaque", "ps_5_0", &retAll },
		{ "PsRetainedArrayMergedCutout", "ps_5_0", &retAll },
		{ "PsRetainedArrayMergedCutoutMsaa", "ps_5_0", &retAll },
		{ "PsRetainedSingleOpaque",      "ps_5_0", &retAll },
		{ "PsRetainedArrayCar",          "ps_5_0", &retAll },
		{ "PsRetainedSingleCar",         "ps_5_0", &retAll },
		{ "PsRetainedIm3D",              "ps_5_0", &retAll },
		{ "PsRetainedIm3DOpaque",        "ps_5_0", &retAll },
		{ "CsHiZInit4Mips",              "cs_5_0", &retAll },
		{ "CsHiZDown3Mips",              "cs_5_0", &retAll },
		{ "CsCullDraws",                 "cs_5_0", &retAll },
		{ "CsCullSuperBuckets",          "cs_5_0", &retAll },
		{ "CsPackMergedRefs",            "cs_5_0", &retAll },
		{ "CsPackStaticRefs",            "cs_5_0", &retAll },
		{ "VsFull",                      "vs_4_0", &hbao },
		{ "PsLinZ",                      "ps_4_0", &hbao },
		{ "PsDownZ",                     "ps_4_0", &hbao },
		{ "PsHbaoMed",                   "ps_4_0", &hbao },
		{ "PsHbaoHi",                    "ps_4_0", &hbao },
		{ "PsBlur",                      "ps_4_0", &hbao },
		{ "PsApply",                     "ps_4_0", &hbao },
		{ "PsLinZMs",                    "ps_4_1", &hbaoMs },
		{ "PsApplyMs",                   "ps_4_1", &hbaoMs },
		{ "WtVSMain",                    "vs_4_0", &wtSrc },
		{ "WtPSOutline",                 "ps_4_0", &wtSrc },
		{ "WtPSMain",                    "ps_4_0", &wtSrc },
		{ "OvVSMain",                    "vs_4_0", &ovSrc },
		{ "OvPSMain",                    "ps_4_0", &ovSrc },
	};

	std::atomic<size_t> nextIdx{ 0 };
	unsigned numThreads = std::thread::hardware_concurrency();
	if (numThreads < 2u) numThreads = 2u;
	if (numThreads > 16u) numThreads = 16u;
	std::vector<std::thread> workers;
	for (unsigned t = 0; t < numThreads; ++t) {
		workers.emplace_back([&]() {
			for (;;) {
				size_t i = nextIdx.fetch_add(1, std::memory_order_relaxed);
				if (i >= jobs.size()) break;
				Job &j = jobs[i];
				ID3DBlob *code = nullptr, *err = nullptr;
				HRESULT hr = D3DCompile(j.src->data(), j.src->size(), j.entry, nullptr, nullptr,
				                        j.entry, j.profile, D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &err);
				if (SUCCEEDED(hr) && code) {
					const auto *p = static_cast<const uint8_t *>(code->GetBufferPointer());
					j.dxbc.assign(p, p + code->GetBufferSize());
					j.ok = true;
				} else {
					if (err) j.errMsg.assign(static_cast<const char *>(err->GetBufferPointer()), err->GetBufferSize());
					else j.errMsg = "D3DCompile failed";
				}
				if (code) code->Release();
				if (err) err->Release();
			}
		});
	}
	for (auto &w : workers) w.join();

	size_t totalBytes = 0;
	for (const auto &j : jobs) {
		if (!j.ok) {
			fprintf(stderr, "gen_shaders: FAILED %s (%s): %s\n", j.entry, j.profile, j.errMsg.c_str());
			return 1;
		}
		totalBytes += j.dxbc.size();
	}

	std::ofstream out(outPath, std::ios::binary);
	if (!out) { fprintf(stderr, "gen_shaders: cannot open %s\n", outPath); return 1; }
	out << "// Auto-generated by tools/gen_shaders.cpp - DO NOT EDIT.\n#pragma once\n#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n\nnamespace mc::gfx {\n\n";
	for (size_t i = 0; i < jobs.size(); ++i) {
		const auto &j = jobs[i];
		out << "static const uint8_t kPreDxbc_" << i << "[" << j.dxbc.size() << "] = {\n";
		char buf[16];
		for (size_t b = 0; b < j.dxbc.size(); ++b) {
			if ((b % 24u) == 0u) out << "\t";
			snprintf(buf, sizeof(buf), "0x%02X,", j.dxbc[b]);
			out << buf;
			if (((b + 1u) % 24u) == 0u || b + 1u == j.dxbc.size()) out << "\n";
		}
		out << "};\n";
	}
	out << "\ninline bool LookupPrecompiledDxbc(const char *entry, const char *profile, const uint8_t *&outData, size_t &outSize)\n{\n";
	out << "\tstruct Entry { const char *e; const char *p; const uint8_t *d; size_t s; };\n";
	out << "\tstatic const Entry kTbl[] = {\n";
	for (size_t i = 0; i < jobs.size(); ++i) {
		out << "\t\t{ \"" << jobs[i].entry << "\", \"" << jobs[i].profile << "\", kPreDxbc_" << i << ", sizeof(kPreDxbc_" << i << ") },\n";
	}
	out << "\t};\n\tfor (const auto &it : kTbl) {\n\t\tif (strcmp(it.e, entry) == 0 && strcmp(it.p, profile) == 0) { outData = it.d; outSize = it.s; return true; }\n\t}\n\treturn false;\n}\n\n} // namespace mc::gfx\n";
	out.close();

	printf("gen_shaders: precompiled %zu shaders (%.1f KB DXBC) -> %s\n",
	       jobs.size(), static_cast<double>(totalBytes) / 1024.0, outPath);
	return 0;
}
