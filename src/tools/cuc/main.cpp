/*
 * This file is part of the Visual Computing Library (VCL) release under the
 * MIT license.
 *
 * Copyright (c) 2014 Basil Fierz
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

// VCL configuration
#include <vcl/config/global.h>

// C++ Standard Library
#include <filesystem>
#include <iostream>
#include <sstream>
#include <vector>

VCL_BEGIN_EXTERNAL_HEADERS
// CxxOpts
#include <cxxopts.hpp>
VCL_END_EXTERNAL_HEADERS

// Tools
#include "process.h"

namespace Vcl::Tools::Cuc
{
	//! Append one '<prefix><value>" ' entry for every value given for the option 'key'
	void appendEach(std::ostream& cmd, const cxxopts::ParseResult& parsed_options, const char* key, const char* prefix)
	{
		if (parsed_options.count(key) == 0)
			return;

		for (auto& value : parsed_options[key].as<std::vector<std::string>>())
		{
			cmd << prefix << value << "\" ";
		}
	}

	//! Compile and link the input file for a single compute profile
	//! \returns The profile and the name of the linked file
	std::pair<std::string, std::string> compileProfile(const std::filesystem::path& nvcc_bin_path, const std::string& tmp_file_base, const std::string& p, const cxxopts::ParseResult& parsed_options)
	{
		std::stringstream cmd_compile;
		std::stringstream cmd_link;

		// Verbose compiler output
		//cmd_compile << R"(--verbose )";

		// Force a compiler version
		//cmd_compile << R"(--use-local-env --cl-version 2013 )";

		appendEach(cmd_compile, parsed_options, "include", "-I \"");

		cmd_compile << "-gencode=arch=";
		cmd_link << "-arch ";

		// 'sm_*' profiles compile to device code, 'compute_*' profiles to PTX
		const bool is_cubin = p.find("sm") != p.npos;
		const std::string ext = is_cubin ? ".cubin" : ".ptx";

		// Generate the output filename for intermediate file
		const std::string tmp_file = tmp_file_base + "_" + p + ext;
		const std::string cc_file = tmp_file_base + "_compiled_" + p + ext;

		if (is_cubin)
			cmd_compile << "compute" << p.substr(2, p.npos) << ",code=" << p << " -cubin ";
		else
			cmd_compile << p << ",code=" << p << " -ptx ";

		cmd_link << p << " ";

		// Link against CUDA libraries
		appendEach(cmd_link, parsed_options, "library-path", "-L\"");
		appendEach(cmd_link, parsed_options, "library", "-l\"");
		cmd_compile << "-dc -rdc=true ";

		cmd_compile << "-o \"" << cc_file << "\" \"" << parsed_options["input-file"].as<std::string>() << "\"";
		cmd_link << "-o \"" << tmp_file << "\" \"" << cc_file << "\"";

		// Compile the code
		exec((nvcc_bin_path / "nvcc.exe").string().c_str(), cmd_compile.str().c_str());

		// Link the code
		exec((nvcc_bin_path / "nvlink.exe").string().c_str(), cmd_link.str().c_str());

		return { p, tmp_file };
	}

	//! Bundle the compiled profiles into '<tmp_file_base>.fatbin'
	void createFatBinary(const std::filesystem::path& nvcc_bin_path, const std::string& tmp_file_base, const std::vector<std::pair<std::string, std::string>>& compiled_files, const cxxopts::ParseResult& parsed_options)
	{
		std::stringstream fatbin_cmdbuilder;

		// Create a new fatbin
		fatbin_cmdbuilder << R"(--create=")" << tmp_file_base << R"(.fatbin" )";

		// We want to create an embedded file
		//fatbin_cmdbuilder << R"(--embedded-fatbin=")" << tmp_file_base << R"(.fatbin.c" )";

		// Set the bitness
		fatbin_cmdbuilder << (parsed_options.count("m64") ? "-64 " : "-32 ");

		// We are compiling cuda (not supported since 10.1), doesn't seem to affect the output
		//fatbin_cmdbuilder << R"(--cuda )";

		// Add the orignal filename as identifier
		fatbin_cmdbuilder << R"(--ident=")" << parsed_options["symbol"].as<std::string>() << R"(" )";

		// Add all the created files
		for (auto& profile_file : compiled_files)
		{
			fatbin_cmdbuilder << R"("--image=profile=)" << profile_file.first << R"(,file=)" << profile_file.second << R"(" )";
		}

		exec((nvcc_bin_path / "fatbinary.exe").string().c_str(), fatbin_cmdbuilder.str().c_str());
	}

	//! Translate '<tmp_file_base>.fatbin' into the output source file
	void embedFatBinary(const std::string& tmp_file_base, const cxxopts::ParseResult& parsed_options)
	{
		std::stringstream bin2c_cmdbuilder;
		bin2c_cmdbuilder << "--group 4 ";

		if (parsed_options.count("symbol"))
		{
			bin2c_cmdbuilder << "--symbol " << parsed_options["symbol"].as<std::string>() << " ";
		}

		bin2c_cmdbuilder << "-o " << parsed_options["output-file"].as<std::string>() << " ";
		bin2c_cmdbuilder << tmp_file_base << R"(.fatbin)";

		// Invoke the binary file translator
		exec("bin2c", bin2c_cmdbuilder.str().c_str());
	}
}

int main(int argc, char* argv[])
{
	using namespace Vcl::Tools::Cuc;

	namespace fs = std::filesystem;

	cxxopts::Options options(argv[0], "cuc - command line options");

	try
	{
		// clang-format off
		options.add_options()
			("help", "Print this help information on this tool.")
			("version", "Print version information on this tool.")
			("nvcc", "Specify which nvcc should be used.", cxxopts::value<std::string>())
			("m64", "Specify that this should be compiled in 64bit.")
			("profile", "Target compute architectures (sm_30, sm_35, sm_50, compute_30, compute_35, compute_50)", cxxopts::value<std::vector<std::string>>())
			("I,include", "Additional include directory", cxxopts::value<std::vector<std::string>>())
			("L,library-path", "Additional library directory (passed to nvcc)", cxxopts::value<std::vector<std::string>>())
			("l,library", "Additional library (passed to nvcc)", cxxopts::value<std::vector<std::string>>())
			("symbol", "Name of the symbol used for the compiled module", cxxopts::value<std::string>())
			("o,output-file", "Specify the output file.", cxxopts::value<std::string>())
			("input-file", "Specify the input file.", cxxopts::value<std::string>())
			;
		// clang-format on
		options.parse_positional("input-file");

		cxxopts::ParseResult parsed_options = options.parse(argc, argv);

		if (parsed_options.count("help") > 0)
		{
			std::cout << options.help({ "" }) << std::endl;
			return 1;
		}

		fs::path nvcc_bin_path;
		if (parsed_options.count("nvcc"))
		{
			fs::path exe_path = parsed_options["nvcc"].as<std::string>();
			nvcc_bin_path = exe_path.parent_path();
		} else
		{
			nvcc_bin_path = getenv("CUDA_PATH");
			nvcc_bin_path.append("bin");
		}

		if (parsed_options.count("symbol") == 0 || parsed_options.count("input-file") == 0 || parsed_options.count("output-file") == 0)
		{
			std::cout << options.help({ "" }) << std::endl;
			return -1;
		}

		std::vector<std::string> profiles;
		if (parsed_options.count("profile"))
		{
			profiles = parsed_options["profile"].as<std::vector<std::string>>();
		}

		// Construct the base name for the intermediate files
		std::string tmp_file_base = fs::path(parsed_options["input-file"].as<std::string>()).stem().string();

		// Add the address
		tmp_file_base += parsed_options.count("m64") ? "_m64" : "_m32";

		// Invoke the cuda compiler for each profile
		std::vector<std::pair<std::string, std::string>> compiled_files;
		compiled_files.reserve(profiles.size());
		for (auto& p : profiles)
		{
			compiled_files.emplace_back(compileProfile(nvcc_bin_path, tmp_file_base, p, parsed_options));
		}

		// Create a fat binary from the compiled files
		createFatBinary(nvcc_bin_path, tmp_file_base, compiled_files, parsed_options);

		// Create a source file with the binary
		embedFatBinary(tmp_file_base, parsed_options);
	} catch (const cxxopts::exceptions::exception& e)
	{
		std::cout << "Error parsing options: " << e.what() << std::endl;
		return 1;
	}
	return 0;
}
