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

extern "C" __global__ void PoissonUpdateSolution(
	const unsigned int X,
	const unsigned int Y,
	const unsigned int Z,

	const Vcl::Mathematics::Solver::Cuda::PoissonStencil3DView stencil,
	const float* __restrict__ rhs,

	float* __restrict__ unknowns,
	float* __restrict__ next,
	float* __restrict__ error)
{
	// x^{n+1} = D^-1 (b - R x^{n})
	//                -------------
	//                      q

	const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
	const unsigned int z = blockIdx.z * blockDim.z + threadIdx.z;
	const unsigned int index = X * Y * z + X * y + x;

	// Write every cell, so that copying 'next' back to the unknowns never
	// moves uninitialised memory into the solution
	if (x < X && y < Y && z < Z)
	{
		// A missing neighbour on the grid edge counts as zero. The terms are
		// summed in the same order as in the CPU solver.
		float q = 0;
		if (x > 0)
			q += unknowns[index - 1] * stencil.xLeft[index];
		if (x < X - 1)
			q += unknowns[index + 1] * stencil.xRight[index];
		if (y > 0)
			q += unknowns[index - X] * stencil.yLeft[index];
		if (y < Y - 1)
			q += unknowns[index + X] * stencil.yRight[index];
		if (z > 0)
			q += unknowns[index - X * Y] * stencil.zLeft[index];
		if (z < Z - 1)
			q += unknowns[index + X * Y] * stencil.zRight[index];

		// Masked cells (Ac == 0) keep their current value
		const float c = stencil.centre[index];
		next[index] = (c != 0) ? (rhs[index] - q) / c : unknowns[index];

		// Sum the squares of the per-cell residual terms of the active cells
		if (c != 0)
		{
			const float e = rhs[index] - (c * unknowns[index] + q);
			atomicAdd(error, e * e);
		}
	}
}
