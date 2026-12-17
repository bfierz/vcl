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
#include "kernelwrapper.h"

// C++ standard library
#include <iomanip>
#include <set>
#include <sstream>
#include <string>

// Templating library
#include <kainjow/mustache.hpp>

constexpr char module_template[] = R"(
#include <cuda.h>
#include <memory>
#include <cstring>
#include <tuple>
#include <cuda_runtime.h>
{{{type_includes}}}
static unsigned char fatbin_data[] = {
	{{module_binary}}
};

static CUmodule loadModule(const void* data)
{
	static const auto module = [](const void* data)
	{
		CUmodule mod = 0;
		CUresult err = cuModuleLoadData(&mod, data);
		std::unique_ptr<struct CUmod_st, CUresult(*)(CUmodule)> module_ptr(mod, cuModuleUnload);
		return module_ptr;
	}(data);

	return module.get();
}
static CUfunction loadFunction(CUmodule mod, const char* name)
{
	CUfunction func;
	cuModuleGetFunction(&func, mod, name);
	return func;
})";

// Signature of a launch wrapper, shared by its definition and its prototype
constexpr char signature_template[] = "CUresult {{kernel_name}}(dim3 gridDim, dim3 blockDim, unsigned int dynamicSharedMemory, CUstream stream{{#func_params}}, {{{func_param_type}}} {{{func_param_name}}}{{/func_params}})";

constexpr char function_template[] = R"(
{{{signature}}}
{
	static const CUmodule module = loadModule(fatbin_data);
	static const CUfunction func = loadFunction(module, "{{kernel_name}}");
	
	unsigned char param_buffer[{{cu_param_set_size}}];
	long long param_buffer_size = sizeof(param_buffer);
	{{#cu_params}}
	std::memcpy(param_buffer + {{{cu_param_offset}}}, &{{{cu_param_name}}}, {{{cu_param_size}}});
	{{/cu_params}}
	void* params[] =
	{
		CU_LAUNCH_PARAM_BUFFER_POINTER, param_buffer,
		CU_LAUNCH_PARAM_BUFFER_SIZE,    &param_buffer_size,
		CU_LAUNCH_PARAM_END
	};
	return cuLaunchKernel(func, gridDim.x, gridDim.y, gridDim.z, blockDim.x, blockDim.y, blockDim.z, dynamicSharedMemory, stream, nullptr, params);
}
)";

// Include directives for the headers declaring the struct parameters, one per header
static std::string renderTypeIncludes(const std::vector<Kernel>& kernels)
{
	std::set<std::string> headers;
	for (const auto& kernel : kernels)
		for (const auto& param : kernel.Parameters)
			if (!param.TypeHeader.empty())
				headers.insert(param.TypeHeader);

	std::string includes;
	for (const auto& header : headers)
		includes += "#include \"" + header + "\"\n";
	return includes;
}

static std::string renderSignature(const Kernel& kernel)
{
	using namespace kainjow::mustache;

	mustache signature{ signature_template };
	data signature_data;
	signature_data.set("kernel_name", kernel.Name);
	data func_params{ data::type::list };
	for (const auto& param : kernel.Parameters)
	{
		data d;
		d.set("func_param_type", param.TypeName);
		d.set("func_param_name", param.Name);
		func_params << d;
	}
	signature_data.set("func_params", func_params);

	return signature.render(signature_data);
}

void createWrappers(std::ostream& os, const std::vector<Kernel>& kernels, const std::string& module)
{
	using namespace kainjow::mustache;

	mustache mod{ module_template };

	std::stringstream ss;
	int cnt = 0;
	for (const auto byte : module)
	{
		ss << "0x" << std::setfill('0') << std::hex << std::setw(2) << (unsigned int)(unsigned char)byte << ", ";
		if (++cnt % 16 == 0)
			ss << "\n\t";
	}
	data module_data;
	module_data.set("type_includes", renderTypeIncludes(kernels));
	module_data.set("module_binary", ss.str());
	os << mod.render(module_data);

	for (auto& kernel : kernels)
	{
		mustache func{ function_template };
		data func_data;
		func_data.set("kernel_name", kernel.Name);
		func_data.set("signature", renderSignature(kernel));

#define ALIGN_UP(offset, alignment) (offset) = ((offset) + (alignment) - 1) & ~((alignment) - 1)

		// Compute the size of the kernel parameter buffer
		long long param_set_size = 0;

		data cu_params{ data::type::list };
		for (auto& param : kernel.Parameters)
		{
			// Update alignment for current parameter
			param_set_size = ALIGN_UP(param_set_size, param.Alignment);

			// Write the param to the transfer buffer
			data d;
			d.set("cu_param_offset", std::to_string(param_set_size));
			d.set("cu_param_name", param.Name);
			d.set("cu_param_size", std::to_string(param.Size));
			cu_params << d;

			// Increment to next parameter
			param_set_size += param.Size;
		}
		func_data.set("cu_param_set_size", std::to_string(param_set_size));
		func_data.set("cu_params", cu_params);

		os << func.render(func_data);
	}
}

void createWrapperPrototypes(std::ostream& os, const std::vector<Kernel>& kernels)
{
	os << "#pragma once\n"
		  "\n"
		  "#include <cuda.h>\n"
		  "#include <cuda_runtime.h>\n"
	   << renderTypeIncludes(kernels) << "\n";
	for (const auto& kernel : kernels)
		os << renderSignature(kernel) << ";\n";
}
