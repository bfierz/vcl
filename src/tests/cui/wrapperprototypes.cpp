/*
 * This file is part of the Visual Computing Library (VCL) release under the
 * MIT license.
 *
 * Copyright (c) 2026 Basil Fierz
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

// C++ standard library
#include <sstream>
#include <string>
#include <vector>

// Google test
#include <gtest/gtest.h>

// cui
#include "kernelwrapper.h"

namespace
{
	// A kernel as libclang reports 'extern "C" __global__ void Scale(unsigned int n, float* __restrict__ data)'
	Kernel scaleKernel()
	{
		Parameter n;
		n.Name = "n";
		n.TypeName = "unsigned int";
		n.Alignment = 4;
		n.Size = 4;
		n.IsConst = false;
		n.IsRestricted = false;
		n.IsPointer = false;

		Parameter data;
		data.Name = "data";
		data.TypeName = "float *__restrict";
		data.Alignment = 8;
		data.Size = 8;
		data.IsConst = false;
		data.IsRestricted = true;
		data.IsPointer = true;

		return { "Scale", { n, data } };
	}

	// A kernel taking a struct declared in a header, as libclang reports
	// 'extern "C" __global__ void Apply(const Ops::Stencil stencil)'
	Kernel applyKernel(const std::string& name)
	{
		Parameter stencil;
		stencil.Name = "stencil";
		stencil.TypeName = "const Ops::Stencil";
		stencil.TypeHeader = "/src/ops/stencil.h";
		stencil.Alignment = 8;
		stencil.Size = 16;
		stencil.IsConst = true;
		stencil.IsRestricted = false;
		stencil.IsPointer = false;

		return { name, { stencil } };
	}

	std::string renderPrototypes(const std::vector<Kernel>& kernels)
	{
		std::stringstream header;
		createWrapperPrototypes(header, kernels);
		return header.str();
	}
}

TEST(CuiWrapperPrototypes, DeclaresTheWrapperOfEachKernel)
{
	const auto header = renderPrototypes({ scaleKernel() });

	EXPECT_NE(header.find("CUresult Scale(dim3 gridDim, dim3 blockDim, unsigned int dynamicSharedMemory, CUstream stream, unsigned int n, float *__restrict data);"), std::string::npos) << header;
}

TEST(CuiWrapperPrototypes, IsAnIncludeOnceHeaderWithTheCudaTypesItUses)
{
	const auto header = renderPrototypes({ scaleKernel() });

	EXPECT_EQ(header.rfind("#pragma once\n", 0), 0u) << header;
	EXPECT_NE(header.find("#include <cuda.h>\n"), std::string::npos) << header;
	EXPECT_NE(header.find("#include <cuda_runtime.h>\n"), std::string::npos) << header;
}

TEST(CuiWrapperPrototypes, MatchTheWrapperDefinitionsInTheModuleSource)
{
	std::stringstream source;
	createWrappers(source, { scaleKernel() }, "");

	EXPECT_NE(source.str().find("\nCUresult Scale(dim3 gridDim, dim3 blockDim, unsigned int dynamicSharedMemory, CUstream stream, unsigned int n, float *__restrict data)\n{"), std::string::npos) << source.str();
}

TEST(CuiWrapperPrototypes, IncludeTheHeaderDeclaringAStructParameterOnce)
{
	const std::vector<Kernel> kernels = { applyKernel("Apply"), scaleKernel(), applyKernel("ApplyAgain") };
	const std::string include = "#include \"/src/ops/stencil.h\"\n";

	const auto header = renderPrototypes(kernels);
	const auto in_header = header.find(include);
	ASSERT_NE(in_header, std::string::npos) << header;
	EXPECT_EQ(header.find(include, in_header + 1), std::string::npos) << header;
	EXPECT_LT(in_header, header.find("CUresult Apply(")) << header;

	std::stringstream source;
	createWrappers(source, kernels, "");
	const auto in_source = source.str().find(include);
	ASSERT_NE(in_source, std::string::npos) << source.str();
	EXPECT_EQ(source.str().find(include, in_source + 1), std::string::npos) << source.str();
	EXPECT_LT(in_source, source.str().find("CUresult Apply(")) << source.str();
}
