#
# This file is part of the Visual Computing Library (VCL) release under the
# MIT license.
#
# Copyright (c) 2026 Basil Fierz
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
project(vcl_tools_common)

# Status message
message(STATUS "Configuring 'vcl_tools_common'")

# Source code
set(VCL_TOOLS_COMMON_SRC
	process.cpp
	process.h
)
source_group("" FILES ${VCL_TOOLS_COMMON_SRC})

# Code shared by the command line tools
add_library(vcl_tools_common STATIC ${VCL_TOOLS_COMMON_SRC})
set_target_properties(vcl_tools_common PROPERTIES FOLDER tools)
target_include_directories(vcl_tools_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(vcl_tools_common
	PRIVATE
		vcl_core
)
