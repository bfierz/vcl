project(vcl.compute.test)

include(../../cmake/VCLTest.cmake)

set(SOURCE_FILES
	context.cpp
)
vcl_add_test(vcl.compute.test)
vcl_target_sources(vcl.compute.test "" ${SOURCE_FILES})
target_link_libraries(vcl.compute.test
	vcl_compute
)
