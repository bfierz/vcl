/*
 * This file is part of the Visual Computing Library (VCL) release under the
 * MIT license.
 *
 * Copyright (c) 2018 Basil Fierz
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
#include <vcl/core/cuda/common.inc>
#include <vcl/core/cuda/math.inc>

// Included relative to this file, so that the kernel wrapper generator finds the
// stencil type without depending on the include paths
#include "poissonstencil3dview.h"

__device__ void updateStencil(
	unsigned int i,
	unsigned int dim,
	float s,
	float& c,
	float& r,
	float& l)
{
	if (i < (dim - 1))
	{
		c -= s;
		r = s;
	}
	if (i > 0)
	{
		c -= s;
		l = s;
	}
}

// Device version of Vcl::Mathematics::Solver::makePoissonStencil (vcl/math/solver/poisson.h).
// Masked cells get an empty stencil (Ac = 0); the diagonal shift only applies to active cells.
extern "C" __global__ void MakePoissonStencil(
	dim3 dim,
	float h,
	float a,
	float offset,
	const Vcl::Mathematics::Solver::Cuda::PoissonStencil3DView stencil,
	const unsigned char* __restrict__ skip)
{
	const unsigned int X = dim.x;
	const unsigned int Y = dim.y;
	const unsigned int Z = dim.z;
	const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
	const unsigned int z = blockIdx.z * blockDim.z + threadIdx.z;
	const unsigned int index = X * Y * z + X * y + x;

	if (x < X && y < Y && z < Z)
	{
		// Scaling of the stencil
		const float s = a / (h * h);

		// Initialize write-back data
		float a_c = 0;
		float a_x_l = 0;
		float a_x_r = 0;
		float a_y_l = 0;
		float a_y_r = 0;
		float a_z_l = 0;
		float a_z_r = 0;

		if (skip[index] == 0)
		{
			updateStencil(x, X, s, a_c, a_x_r, a_x_l);
			updateStencil(y, Y, s, a_c, a_y_r, a_y_l);
			updateStencil(z, Z, s, a_c, a_z_r, a_z_l);
			a_c += offset;
		}

		stencil.centre[index] = a_c;
		stencil.xLeft[index] = a_x_l;
		stencil.xRight[index] = a_x_r;
		stencil.yLeft[index] = a_y_l;
		stencil.yRight[index] = a_y_r;
		stencil.zLeft[index] = a_z_l;
		stencil.zRight[index] = a_z_r;
	}
}
