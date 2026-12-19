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
#pragma once

// C++ standard library
#include <ostream>
#include <string>
#include <vector>

struct Parameter
{
	std::string Name;
	std::string TypeName;
	//! Header declaring the parameter's type if it is a struct passed by value,
	//! empty otherwise. The generated wrappers include it.
	std::string TypeHeader;
	long long Alignment;
	long long Size;
	bool IsConst;
	bool IsRestricted;
	bool IsPointer;
};

struct Kernel
{
	std::string Name;
	std::vector<Parameter> Parameters;

	Kernel(std::string name, std::vector<Parameter> parameters)
	: Name(std::move(name)), Parameters(std::move(parameters)) {}
};

std::vector<Kernel> parseCudaKernels(std::string cuda_toolkit_root, const std::vector<std::string>& params);

//! Write the module source: the embedded kernel binary and one launch wrapper per kernel
void createWrappers(std::ostream& os, const std::vector<Kernel>& kernels, const std::string& module);

//! Write the header declaring the launch wrappers that createWrappers defines
void createWrapperPrototypes(std::ostream& os, const std::vector<Kernel>& kernels);
