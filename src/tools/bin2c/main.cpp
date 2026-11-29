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
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>
#include <utility>

// CxxOpts
#include <cxxopts.hpp>

// Copy entire file to container
// Source: http://cpp.indi.frih.net/blog/2014/09/how-to-read-an-entire-file-into-memory-in-cpp/
template<typename Char, typename Traits, typename Allocator = std::allocator<Char>>
std::basic_string<Char, Traits, Allocator> read_stream_into_string(
	std::basic_istream<Char, Traits>& in,
	Allocator alloc = {})
{
	std::basic_ostringstream<Char, Traits, Allocator> ss(
		std::basic_string<Char, Traits, Allocator>(std::move(alloc)));

	// Inserting a stream buffer that yields no characters sets failbit, so an
	// empty stream is not an error
	if (Traits::eq_int_type(in.peek(), Traits::eof()))
		return ss.str();

	if (!(ss << in.rdbuf()))
		throw std::ios_base::failure{ "error" };

	return ss.str();
}

namespace Vcl::Tools::Bin2c
{
	//! Settings of a conversion, read from the command line
	struct Settings
	{
		//! Number of bytes written together
		int width = 1;

		//! Name of the exported symbol
		std::string export_symbol{ "BinData" };

		//! File to convert
		std::string input_file;

		//! Source file to write
		std::string output_file;
	};

	//! Read the settings from the parsed command line
	//! \returns 0 when the conversion can run, else the exit code of the tool
	int readSettings(const cxxopts::Options& options, const cxxopts::ParseResult& parsed_options, Settings& settings)
	{
		if (parsed_options.count("help") > 0)
		{
			std::cout << options.help({ "" }) << std::endl;
			return 1;
		}

		if (parsed_options.count("input-file") == 0 || parsed_options.count("output-file") == 0)
		{
			std::cout << options.help({ "" }) << std::endl;
			return 1;
		}

		if (parsed_options.count("group") > 0)
		{
			int group = parsed_options["group"].as<int>();
			if (!(group == 1 || group == 2 || group == 4 || group == 8))
			{
				std::cout << options.help({ "" }) << std::endl;
				return -1;
			}

			settings.width = group;
		}

		if (parsed_options.count("symbol") > 0)
		{
			settings.export_symbol = parsed_options["symbol"].as<std::string>();
		}

		settings.input_file = parsed_options["input-file"].as<std::string>();
		settings.output_file = parsed_options["output-file"].as<std::string>();
		return 0;
	}

	//! C type of an array element holding 'width' bytes
	std::string elementType(int width)
	{
		switch (width)
		{
		case 1:
			return "uint8_t";
		case 2:
			return "uint16_t";
		case 4:
			return "uint32_t";
		case 8:
			return "uint64_t";
		default:
			return {};
		}
	}

	//! Write 'data' as a C array of 'width'-byte elements, followed by its size
	void writeSource(std::ostream& ofile, std::string data, int width, const std::string& export_symbol)
	{
		const std::string element_type = elementType(width);

		// Pad to the requested output width
		for (int i = 0; i < width - 1; i++)
		{
			data.push_back(0);
		}

		// Write header
		ofile << R"(#include <cstddef>)"
			  << "\n";
		ofile << R"(#include <cstdint>)"
			  << "\n";
		ofile << element_type << " " << export_symbol << "[] = \n{\n";

		// Write data
		ofile << "\t";
		for (int e = 0; e + width <= (int)data.size(); e += width)
		{
			ofile << "0x";
			for (int i = width - 1; i >= 0; i--)
			{
				auto content = static_cast<unsigned int>(static_cast<unsigned char>(data[e + i]));
				ofile << std::setfill('0') << std::hex << std::setw(2) << content;
			}

			if (e + 2 * width <= (int)data.size())
			{
				ofile << ", ";

				if ((e + width - 1) % 16 == 15)
					ofile << "\n\t";
			}
		}

		// Write footer
		ofile << "\n};\n";
		ofile << "\nsize_t " << export_symbol << "Size = sizeof(" << export_symbol << ") / sizeof(" << element_type << ");\n";
	}
}

int main(int argc, char* argv[])
{
	using namespace Vcl::Tools::Bin2c;

	cxxopts::Options options(argv[0], "bin2c - command line options");

	Settings settings;

	// Input file
	std::ifstream ifile;

	// Write the temporary buffer to the output
	std::ofstream ofile;

	try
	{
		// clang-format off
		options.add_options()
			("help", "Print this help information on this tool.")
			("version", "Print version information on this tool.")
			("group", "Number of bytes written together. Valid values are 1, 2, 4 and 8.", cxxopts::value<int>())
			("symbol", "Specify the symbol name used for the converted data.", cxxopts::value<std::string>())
			("o,output-file", "Specify the output file.", cxxopts::value<std::string>())
			("input-file", "Specify the input file.", cxxopts::value<std::string>())
			;
		// clang-format on
		options.parse_positional("input-file");

		cxxopts::ParseResult parsed_options = options.parse(argc, argv);
		if (int exit_code = readSettings(options, parsed_options, settings); exit_code != 0)
		{
			return exit_code;
		}

		ifile.open(settings.input_file, std::ios_base::binary | std::ios_base::in);
		ofile.open(settings.output_file);
	} catch (const cxxopts::exceptions::exception& e)
	{
		std::cout << "Error parsing options: " << e.what() << std::endl;
		return 1;
	}

	if (ifile.is_open())
	{
		// Copy the file to a temporary buffer
		std::string data = read_stream_into_string(ifile);
		ifile.close();

		// C++ has no zero-sized arrays, so there is no source to write
		if (data.empty())
		{
			std::cout << "Input file is empty: " << settings.input_file << std::endl;
			return 1;
		}

		if (ofile.is_open())
		{
			writeSource(ofile, std::move(data), settings.width, settings.export_symbol);
		}
	}

	return 0;
}
