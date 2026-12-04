# VCL binary to C translator
SUBDIRS(bin2c)

# VCL CUDA interface compiler
SUBDIRS(cui)

# The compiler drivers launch nvcc and the OpenCL compiler through the Windows process API
# (common/process.cpp), and VCLCompileCUDA.cmake/VCLCompileCL.cmake call them as cuc.exe/clc.exe
if(WIN32)
	# Code shared by the compiler drivers
	SUBDIRS(common)

	# VCL CUDA compiler driver
	SUBDIRS(cuc)

	# VCL OpenCL compiler driver
	SUBDIRS(clc)
endif()
