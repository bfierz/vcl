/*
 * This file is part of the Visual Computing Library (VCL) release under the
 * MIT license.
 *
 * Copyright (c) 2014-2015 Basil Fierz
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
#include <vcl/compute/context.h>

// C++ standard library
#include <algorithm>

// VCL
#include <vcl/core/contract.h>

namespace Vcl::Compute
{
	namespace
	{
		//! Remove the resource 'h' points to from 'owned' and destroy it
		template<typename T>
		void releaseOwned(std::vector<Core::owner_ptr<T>>& owned, const Core::ref_ptr<T>& h)
		{
			if (!h)
				return;

			auto it = std::find_if(owned.begin(), owned.end(), [&h](const Core::owner_ptr<T>& p) { return p.get() == h.get(); });
			VclRequire(it != owned.end(), "Resource is owned by this context.");
			if (it == owned.end())
				return;

			// owner_ptr does not delete its object, so the context does it
			T* resource = it->get();
			owned.erase(it);
			delete resource;
		}
	}

	Context::ref_ptr<CommandQueue> Context::defaultQueue() const
	{
		VclRequire(_queues.size() > 0, "At least one command queue exists.");

		return _queues[0];
	}

	void Context::release(ref_ptr<Module> h)
	{
		releaseOwned(_modules, h);
	}
	void Context::release(ref_ptr<Buffer> h)
	{
		releaseOwned(_buffers, h);
	}
	void Context::release(ref_ptr<CommandQueue> h)
	{
		VclRequire(_queues.empty() || h.get() != _queues[0].get(), "The default queue is not released.");
		releaseOwned(_queues, h);
	}

}
