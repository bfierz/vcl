/*
 * This file is part of the Visual Computing Library (VCL) release under the
 * MIT license.
 *
 * Copyright (c) 2019 Basil Fierz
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
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

VCL_BEGIN_EXTERNAL_HEADERS
// CxxOpts
#include <cxxopts.hpp>
VCL_END_EXTERNAL_HEADERS

// Local
#include "kernelwrapper.h"

// Copy entire file to container
// Source: http://cpp.indi.frih.net/blog/2014/09/how-to-read-an-entire-file-into-memory-in-cpp/
template<typename Char, typename Traits, typename Allocator = std::allocator<Char>>
static std::basic_string<Char, Traits, Allocator> read_stream_into_string(
	std::basic_istream<Char, Traits>& in,
	Allocator alloc = {})
{
	std::basic_ostringstream<Char, Traits, Allocator> ss(
		std::basic_string<Char, Traits, Allocator>(std::move(alloc)));

	if (!(ss << in.rdbuf()))
		throw std::ios_base::failure{ "error" };

	return ss.str();
}

int main(int argc, char* argv[])
{
	namespace fs = std::filesystem;

	cxxopts::Options options(argv[0], "cui - command line options");

	try
	{
		// clang-format off
		options.add_options()
			("help", "Print this help information on this tool.")
			("version", "Print version information on this tool.")
			("nvcc", "Specify which nvcc should be used.", cxxopts::value<std::string>())
			("I,include", "Additional include directory", cxxopts::value<std::vector<std::string>>())
			("m,module-file", "Specify the module file to pack.", cxxopts::value<std::string>())
			("o,output-file", "Specify the output file.", cxxopts::value<std::string>())
			("header-file", "Specify the output header declaring the kernel wrappers.", cxxopts::value<std::string>())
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

		if (parsed_options.count("input-file") == 0)
		{
			std::cout << options.help({ "" }) << std::endl;
			return -1;
		}
		if (parsed_options.count("module-file") == 0)
		{
			std::cout << options.help({ "" }) << std::endl;
			return -2;
		}
		if (parsed_options.count("output-file") == 0)
		{
			std::cout << options.help({ "" }) << std::endl;
			return -3;
		}

		std::vector<std::string> params;
		if (parsed_options.count("include"))
		{
			for (auto& inc : parsed_options["include"].as<std::vector<std::string>>())
			{
				params.emplace_back("-I");
				params.emplace_back("\"" + inc + "\"");
			}
		}
		params.emplace_back(parsed_options["input-file"].as<std::string>());
		const auto kernels = parseCudaKernels(nvcc_bin_path.parent_path().string(), params);

		// Read the binary module
		std::ifstream fatbin_reader;
		fatbin_reader.open(parsed_options["module-file"].as<std::string>(), std::ios_base::binary);
		if (!fatbin_reader.is_open())
		{
			std::cout << "Couldn't open module file: " << parsed_options["module-file"].as<std::string>() << std::endl;
			return -1;
		}
		std::string module_buffer = read_stream_into_string(fatbin_reader);
		fatbin_reader.close();

		// Open the output file
		std::ofstream ww;
		ww.open(parsed_options["output-file"].as<std::string>(), std::ios_base::binary);
		createWrappers(ww, kernels, module_buffer);
		ww.close();

		// Open the optional header declaring the wrappers
		if (parsed_options.count("header-file"))
		{
			std::ofstream header;
			header.open(parsed_options["header-file"].as<std::string>(), std::ios_base::binary);
			createWrapperPrototypes(header, kernels);
			header.close();
		}
	} catch (const cxxopts::exceptions::exception& e)
	{
		std::cout << "Error parsing options: " << e.what() << std::endl;
		return 1;
	}
	return 0;
}
