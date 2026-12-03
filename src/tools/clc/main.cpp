/*
 * This file is part of the Visual Computing Library (VCL) release under the
 * MIT license.
 *
 * Copyright (c) 2014 - 2015 Basil Fierz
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

// CLC
#include "nvidia.h"

// Tools
#include "process.h"

// Copy entire file to container
// Source: http://cpp.indi.frih.net/blog/2014/09/how-to-read-an-entire-file-into-memory-in-cpp/
template<typename Char, typename Traits, typename Allocator = std::allocator<Char>>
std::basic_string<Char, Traits, Allocator> read_stream_into_string(
	std::basic_istream<Char, Traits>& in,
	Allocator alloc = {})
{
	std::basic_ostringstream<Char, Traits, Allocator> ss(
		std::basic_string<Char, Traits, Allocator>(std::move(alloc)));

	if (!(ss << in.rdbuf()))
		throw std::ios_base::failure{ "error" };

	return ss.str();
}

namespace Vcl::Tools::Clc
{
	enum class Compiler
	{
		Msvc,
		Clang,
		Gcc,
		Intel
	};

	//! Host compiler used to preprocess the OpenCL source
	struct Preprocessor
	{
		std::string compiler{ "cl" };
		char param_tok{ '/' };
		Compiler format{ Compiler::Msvc };
	};

	//! Map the value of '--compiler' to the preprocessor to invoke
	//! \returns false if the name is not supported
	bool selectPreprocessor(const std::string& name, Preprocessor& pp)
	{
		if (name == "msvc")
			pp = { "cl", '/', Compiler::Msvc };
		else if (name == "clang")
			pp = { "clang", '-', Compiler::Clang };
		else if (name == "gcc")
			pp = { "gcc", '-', Compiler::Gcc };
		else
			return false;

		return true;
	}

	//! Run the preprocessor on the input file, writing 'preprocess_file'
	void preprocess(const Preprocessor& pp, const std::string& preprocess_file, const cxxopts::ParseResult& parsed_options)
	{
		std::stringstream cmd;

		if (pp.format == Compiler::Msvc)
		{
			// Remove the logo
			cmd << "/nologo ";

			// Add preprocessing command
			cmd << "/P ";

			// Add the output file
			cmd << "/Fi: " << preprocess_file << " ";
		}

		// Add include directories
		if (parsed_options.count("include"))
		{
			for (auto& inc : parsed_options["include"].as<std::vector<std::string>>())
			{
				cmd << pp.param_tok << "I \"" << inc << "\" ";
			}
		}

		// Add the input file
		cmd << R"(")" << parsed_options["input-file"].as<std::string>() << R"(")";

		// Invoke the preprocessor
		exec(pp.compiler.c_str(), cmd.str().c_str());
	}

	//! Try and load the nvidia compiler and compile the preprocessed source file
	void compileWithNvidia(const std::string& preprocess_file)
	{
		if (!Nvidia::loadCompiler())
			return;

		std::ifstream ifile{ preprocess_file, std::ios_base::binary | std::ios_base::in };
		if (ifile.is_open())
		{
			// Copy the file to a temporary buffer
			std::string source = read_stream_into_string(ifile);
			ifile.close();

			const char* sources[] = { source.data() };
			size_t sizes[] = { source.size() };

			const char* options = "-cl-nv-cstd=CL1.2 -cl-nv-verbose -cl-nv-arch sm_30";

			char* log = nullptr;
			char* binary = nullptr;
			int result = Nvidia::compileProgram(sources, 1, sizes, options, &log, &binary);
			if (result)
			{
				std::cout << log << std::endl;
				Nvidia::freeLog(log);
			} else
			{
				// Append the compiled source to the output
				Nvidia::freeProgramBinary(binary);
			}
		}

		Nvidia::releaseCompiler();
	}

	//! Translate the intermediate file into the output source file
	void embedFile(const std::string& preprocess_file, const cxxopts::ParseResult& parsed_options)
	{
		std::stringstream cmd;
		cmd << "--group 4 ";

		if (parsed_options.count("symbol"))
		{
			cmd << "--symbol " << parsed_options["symbol"].as<std::string>() << " ";
		}

		cmd << "-o " << parsed_options["output-file"].as<std::string>() << " ";
		cmd << preprocess_file;

		// Invoke the binary file translator
		exec("bin2c", cmd.str().c_str());
	}
}

int main(int argc, char* argv[])
{
	using namespace Vcl::Tools::Clc;

	namespace fs = std::filesystem;

	cxxopts::Options options(argv[0], "clc - command line options");

	try
	{
		// clang-format off
		options.add_options()
			("help", "Print this help information on this tool.")
			("version", "Print version information on this tool.")
			("compiler", "Compiler providing the preprocessor. Allowed options are clang, gcc, msvc, intel", cxxopts::value<std::string>())
			("symbol", "Name of the symbol used for the compiled module", cxxopts::value<std::string>())
			("I,include", "Additional include directory", cxxopts::value<std::vector<std::string>>())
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

		if (parsed_options.count("input-file") == 0 || parsed_options.count("output-file") == 0)
		{
			std::cout << options.help({ "" }) << std::endl;
			return -1;
		}

		Preprocessor pp;
		if (parsed_options.count("compiler") > 0 && !selectPreprocessor(parsed_options["compiler"].as<std::string>(), pp))
		{
			std::cerr << "Invalid compiler string" << std::endl;
			std::cout << options.help({ "" }) << std::endl;
			return -1;
		}

		// Generate intermediate file name
		std::string preprocess_file = fs::path{ parsed_options["input-file"].as<std::string>() }.stem().string() + ".i";

		// Preprocess the source file
		preprocess(pp, preprocess_file, parsed_options);

		// Compile the preprocessed source file, if the nvidia compiler is available
		compileWithNvidia(preprocess_file);

		// Load the intermediate file and generate the binary file
		embedFile(preprocess_file, parsed_options);
	} catch (const cxxopts::exceptions::exception& e)
	{
		std::cout << "Error parsing options: " << e.what() << std::endl;
		return 1;
	}
	return 0;
}
