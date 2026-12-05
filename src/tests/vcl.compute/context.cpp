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

// VCL configuration
#include <vcl/config/global.h>

// Include the relevant parts from the library
#include <vcl/compute/buffer.h>
#include <vcl/compute/commandqueue.h>
#include <vcl/compute/context.h>
#include <vcl/compute/module.h>

VCL_BEGIN_EXTERNAL_HEADERS
// Google test
#include <gtest/gtest.h>
VCL_END_EXTERNAL_HEADERS

namespace
{
	//! Number of live fake resources, across all fake contexts
	int LiveBuffers = 0;
	int LiveModules = 0;
	int LiveQueues = 0;

	class FakeBuffer : public Vcl::Compute::Buffer
	{
	public:
		FakeBuffer(Vcl::Compute::BufferAccess access, size_t size)
		: Buffer(access, size)
		{
			LiveBuffers++;
		}
		FakeBuffer(const FakeBuffer&) = delete;
		FakeBuffer& operator=(const FakeBuffer&) = delete;
		~FakeBuffer() override { LiveBuffers--; }
	};

	class FakeModule : public Vcl::Compute::Module
	{
	public:
		FakeModule() { LiveModules++; }
		FakeModule(const FakeModule&) = delete;
		FakeModule& operator=(const FakeModule&) = delete;
		~FakeModule() override { LiveModules--; }

		Vcl::Core::ref_ptr<Vcl::Compute::Kernel> kernel(const std::string&) override { return {}; }
	};

	class FakeQueue : public Vcl::Compute::CommandQueue
	{
	public:
		FakeQueue() { LiveQueues++; }
		FakeQueue(const FakeQueue&) = delete;
		FakeQueue& operator=(const FakeQueue&) = delete;
		~FakeQueue() override { LiveQueues--; }

		void sync() override {}
		void copy(Vcl::Compute::BufferView, Vcl::Compute::ConstBufferView) override {}
		void read(void*, Vcl::Compute::ConstBufferView, bool) override {}
		void write(Vcl::Compute::BufferView, const void*, bool) override {}
		void fill(Vcl::Compute::BufferView, const void*, size_t) override {}
	};

	class FakeContext : public Vcl::Compute::Context
	{
	public:
		FakeContext() = default;
		FakeContext(const FakeContext&) = delete;
		FakeContext& operator=(const FakeContext&) = delete;

		//! owner_ptr does not delete, so destroy what the test left alive.
		//! Keeps the live counters independent of test order and repetition.
		~FakeContext() override
		{
			for (auto& p : _buffers)
				delete p.get();
			for (auto& p : _modules)
				delete p.get();
			for (auto& p : _queues)
				delete p.get();
		}

		ref_ptr<Vcl::Compute::Module> createModuleFromSource(const int8_t*, size_t) override
		{
			_modules.emplace_back(Vcl::Core::make_owner<FakeModule>());
			return _modules.back();
		}

		ref_ptr<Vcl::Compute::Buffer> createBuffer(Vcl::Compute::BufferAccess access, size_t size) override
		{
			_buffers.emplace_back(Vcl::Core::make_owner<FakeBuffer>(access, size));
			return _buffers.back();
		}

		ref_ptr<Vcl::Compute::CommandQueue> createCommandQueue() override
		{
			_queues.emplace_back(Vcl::Core::make_owner<FakeQueue>());
			return _queues.back();
		}
	};
}

TEST(ComputeContext, ReleaseFreesBuffer)
{
	FakeContext ctx;
	auto a = ctx.createBuffer(Vcl::Compute::BufferAccess::None, 16);
	auto b = ctx.createBuffer(Vcl::Compute::BufferAccess::None, 32);
	ASSERT_EQ(LiveBuffers, 2);

	ctx.release(a);
	EXPECT_EQ(LiveBuffers, 1);
	EXPECT_EQ(b->size(), 32u);

	ctx.release(b);
	EXPECT_EQ(LiveBuffers, 0);
}

TEST(ComputeContext, RepeatedAllocateReleaseDoesNotGrow)
{
	FakeContext ctx;
	for (int i = 0; i < 100; i++)
	{
		auto buf = ctx.createBuffer(Vcl::Compute::BufferAccess::None, 16);
		ctx.release(buf);
	}
	EXPECT_EQ(LiveBuffers, 0);
}

TEST(ComputeContext, ReleaseNullIsNoOp)
{
	FakeContext ctx;
	auto buf = ctx.createBuffer(Vcl::Compute::BufferAccess::None, 16);

	ctx.release(Vcl::Core::ref_ptr<Vcl::Compute::Buffer>{});
	EXPECT_EQ(LiveBuffers, 1);

	ctx.release(buf);
	EXPECT_EQ(LiveBuffers, 0);
}

TEST(ComputeContext, ReleaseFreesModuleAndQueue)
{
	FakeContext ctx;
	auto default_queue = ctx.createCommandQueue();
	auto queue = ctx.createCommandQueue();
	auto module = ctx.createModuleFromSource(nullptr, 0);
	ASSERT_EQ(LiveQueues, 2);
	ASSERT_EQ(LiveModules, 1);

	ctx.release(module);
	EXPECT_EQ(LiveModules, 0);

	ctx.release(queue);
	EXPECT_EQ(LiveQueues, 1);
	EXPECT_EQ(ctx.defaultQueue().get(), default_queue.get());
}
