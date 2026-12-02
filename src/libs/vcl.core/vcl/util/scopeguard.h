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
#include <exception>
#include <utility>

// VCL
#include <vcl/core/preprocessor.h>

// Scope guard presentation:
// https://github.com/CppCon/CppCon2015/blob/master/Presentations/Declarative%20Control%20Flow/Declarative%20Control%20Flow%20-%20Andrei%20Alexandrescu%20-%20CppCon%202015.pdf

namespace Vcl::Util::Detail
{
	class UncaughtExceptionCounter
	{
	public:
		UncaughtExceptionCounter()
		: _exceptionCount(std::uncaught_exceptions()) {}

		UncaughtExceptionCounter(const UncaughtExceptionCounter& other) = default;

		bool isNewUncaughtException() noexcept
		{
			return std::uncaught_exceptions() > _exceptionCount;
		}

	private:
		int _exceptionCount;
	};

	template<typename FunctionType>
	class ScopeGuard
	{
	public:
		explicit ScopeGuard(const FunctionType& fn)
		: _function(fn)
		{
		}

		explicit ScopeGuard(FunctionType&& fn)
		: _function(std::move(fn))
		{
		}

		ScopeGuard(ScopeGuard&& other)
		: _function(std::move(other._function))
		{
		}

		~ScopeGuard() noexcept
		{
			_function();
		}

		ScopeGuard(const ScopeGuard& other) = delete;
		void* operator new(size_t) = delete;

	private:
		FunctionType _function;
	};

	template<typename FunctionType, bool executeOnException>
	class ScopeGuardForNewException
	{
	public:
		explicit ScopeGuardForNewException(const FunctionType& fn)
		: _function(fn)
		{
		}

		explicit ScopeGuardForNewException(FunctionType&& fn)
		: _function(std::move(fn))
		{
		}

		ScopeGuardForNewException(ScopeGuardForNewException&& other)
		: _function(std::move(other._function))
		, _exceptionCounter(std::move(other._exceptionCounter))
		{
		}

		~ScopeGuardForNewException() noexcept(executeOnException)
		{
			if (executeOnException == _exceptionCounter.isNewUncaughtException())
			{
				_function();
			}
		}

		ScopeGuardForNewException(const ScopeGuardForNewException& other) = delete;
		void* operator new(size_t) = delete;

	private:
		FunctionType _function;
		UncaughtExceptionCounter _exceptionCounter;
	};

	enum class ScopeGuardOnFail
	{
	};

	template<typename FunctionType>
	ScopeGuardForNewException<std::decay_t<FunctionType>, true>
	operator+(ScopeGuardOnFail, FunctionType&& fn)
	{
		return ScopeGuardForNewException<std::decay_t<FunctionType>, true>(
			std::forward<FunctionType>(fn));
	}

	enum class ScopeGuardOnSuccess
	{
	};

	template<typename FunctionType>
	ScopeGuardForNewException<std::decay_t<FunctionType>, false>
	operator+(ScopeGuardOnSuccess, FunctionType&& fn)
	{
		return ScopeGuardForNewException<std::decay_t<FunctionType>, false>(
			std::forward<FunctionType>(fn));
	}

	enum class ScopeGuardOnExit
	{
	};

	template<typename FunctionType>
	ScopeGuard<std::decay_t<FunctionType>>
	operator+(ScopeGuardOnExit, FunctionType&& fn)
	{
		return ScopeGuard<std::decay_t<FunctionType>>(
			std::forward<FunctionType>(fn));
	}
}

#define VCL_SCOPE_EXIT \
	auto VCL_ANONYMOUS_VARIABLE(VCL_SCOPE_EXIT_STATE) = ::Vcl::Util::Detail::ScopeGuardOnExit() + [&]() noexcept

#define VCL_SCOPE_FAIL \
	auto VCL_ANONYMOUS_VARIABLE(VCL_SCOPE_FAIL_STATE) = ::Vcl::Util::Detail::ScopeGuardOnFail() + [&]() noexcept

#define VCL_SCOPE_SUCCESS \
	auto VCL_ANONYMOUS_VARIABLE(VCL_SCOPE_SUCCESS_STATE) = ::Vcl::Util::Detail::ScopeGuardOnSuccess() + [&]()
