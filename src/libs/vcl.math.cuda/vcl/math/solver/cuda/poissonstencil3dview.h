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
#pragma once

// This header is included by the kernel sources and by the generated kernel
// wrappers, so it must not depend on any other header.

namespace Vcl::Mathematics::Solver::Cuda
{
	/*!
	 * \brief Device pointers to the coefficients of a 3D Poisson stencil
	 *
	 * Each pointer addresses one coefficient per grid cell. The Poisson kernels
	 * take the stencil as this one argument, passed by value.
	 */
	struct PoissonStencil3DView
	{
		//! Centre coefficient (Ac)
		float* centre;

		//! Coefficients of the left and right neighbour along x (Ax_l, Ax_r)
		float* xLeft;
		float* xRight;

		//! Coefficients of the left and right neighbour along y (Ay_l, Ay_r)
		float* yLeft;
		float* yRight;

		//! Coefficients of the left and right neighbour along z (Az_l, Az_r)
		float* zLeft;
		float* zRight;
	};
}
