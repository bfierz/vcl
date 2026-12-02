/*
 * This file is part of the Visual Computing Library (VCL) release under the
 * MIT license.
 *
 * Copyright (c) 2015 Basil Fierz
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

// VCL configuration
#include <vcl/config/global.h>

// C++ standard library
#include <array>
#include <initializer_list>
#include <unordered_map>
#include <memory>
#include <numeric>
#include <string>
#include <tuple>
#include <typeinfo>
#include <vector>
#include <utility>
#include <any>
#include <string_view>

// VCL
#include <vcl/core/container/array.h>
#include <vcl/core/convert.h>
#include <vcl/core/contract.h>
#include <vcl/core/span.h>
#include <vcl/rtti/constructorbase.h>

#define VCL_RTTI_CTOR_TABLE_BEGIN(Object) auto VCL_PP_JOIN(Object, _constructors) = std::make_tuple(
#define VCL_RTTI_CTOR_TABLE_END(Object) ); \
	auto VCL_PP_JOIN(Object, _constructor_bases) = Vcl::Core::make_array_from_tuple<const Vcl::RTTI::ConstructorBase*>(VCL_PP_JOIN(Object, _constructors));
#define VCL_RTTI_REGISTER_CTORS(Object) type->registerConstructors(VCL_PP_JOIN(Object, _constructor_bases));

namespace Vcl::RTTI
{
	template<typename T>
	struct extract
	{
		static T get(const std::any& value)
		{
			return std::any_cast<T>(value);
		}
	};
	template<typename T>
	struct extract<std::shared_ptr<T>>
	{
		static std::shared_ptr<T> get(const std::any& value)
		{
			return std::static_pointer_cast<T>(std::move(std::any_cast<std::shared_ptr<void>>(value)));
		}
	};

	template<typename T, typename... Params>
	class Constructor : public ConstructorBase
	{
		static constexpr int NumParams = sizeof...(Params);

	public:
		Constructor(Parameter<Params>... desc)
		: ConstructorBase(NumParams)
		, _parameters(std::make_tuple(std::forward<Parameter<Params>>(desc)...))
		{
		}

	public:
		T* call(void* location, Params... params) const
		{
			return new (location) T(std::forward<Params>(params)...);
		}

		bool hasParam(const std::string_view name) const override
		{
			return std::apply([name](const auto&... params) { return ((params.data().name() == name) || ...); }, _parameters);
		}

		const ParameterBase& param(int idx) const override
		{
			VclRequire(0 <= idx && idx < NumParams, "Parameter index is in range.");

			const auto params = std::apply([](const auto&... p) { return std::array<const ParameterBase*, NumParams>{ &p... }; }, _parameters);
			return *params[idx];
		}

		const std::type_info* paramType(int idx) const override
		{
			return param(idx).type();
		}

	protected:
		void* callImpl(void* location, stdext::span<std::any> params) const override
		{
			return callImplSeq(location, params, std::make_index_sequence<sizeof...(Params)>());
		}

	private:
		template<size_t... S>
		void* callImplSeq(void* location, stdext::span<std::any> params, std::index_sequence<S...>) const
		{
			return call(location, getParam<Params, S>(params)...);
		}

		template<typename P, int I>
		P getParam(const stdext::span<std::any> params) const
		{
			return extract<P>::get(params.begin()[I]);
		}

	private:
		std::tuple<Parameter<Params>...> _parameters;
	};

	template<typename T>
	class Constructor<T> : public ConstructorBase
	{
		static constexpr int NumParams = 0;

	public:
		Constructor()
		: ConstructorBase(NumParams)
		{
		}

	public:
		T* call(void* location)
		{
			return new (location) T;
		}

		bool hasParam(const std::string_view name) const override
		{
			VCL_UNREFERENCED_PARAMETER(name);
			return false;
		}

		const ParameterBase& param(int idx) const override
		{
			VCL_UNREFERENCED_PARAMETER(idx);
			return _default;
		}

		const std::type_info* paramType(int idx) const override
		{
			VCL_UNREFERENCED_PARAMETER(idx);
			return nullptr;
		}

	protected:
		void* callImpl(void* location, stdext::span<std::any> params) const override
		{
			VclRequire(params.size() == 0, "No parameters supplied.");

			VCL_UNREFERENCED_PARAMETER(params);

			return new (location) T();
		}

		ParameterBase _default{ { "Default" }, nullptr };
	};
}
