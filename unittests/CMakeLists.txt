clad_use_clang_for_tests()

add_custom_target(CladUnitTests)
set_target_properties(CladUnitTests PROPERTIES FOLDER "Clad tests")

if (EMSCRIPTEN)
  enable_testing()
  add_custom_target(check-clad COMMAND ${CMAKE_CTEST_COMMAND} -V
    DEPENDS CladUnitTests WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
  set_target_properties(check-clad PROPERTIES FOLDER "Clad tests")
endif()

# LLVM builds (not installed llvm) provides gtest.
if (NOT TARGET gtest)
  include(CladGoogleTest)
  if(NOT CLAD_BUILT_STANDALONE)
    add_dependencies(googletest clang)
  endif()
endif()

# add_clad_unittest(test_dirname file1.cpp file2.cpp)
#
# Will compile the list of files together and link against clad.
# Produces a binary named 'basename(test_dirname)'.
function(add_clad_unittest test_dirname)

  add_unittest(CladUnitTests ${test_dirname} ${ARGN})

  # Remove the llvm_gtest_* coming from add_unittest.
  get_target_property(GTEST_LINKED_LIBS ${test_dirname} LINK_LIBRARIES)
  list(REMOVE_ITEM GTEST_LINKED_LIBS llvm_gtest_main llvm_gtest)
  set_property(TARGET ${test_dirname} PROPERTY LINK_LIBRARIES ${GTEST_LINKED_LIBS})

  # The test's own sources, as a project compiling only some of its files
  # with clad would name them.
  if (TARGET Clad::clad)
    enable_clad_for_target(${test_dirname} SOURCES ${ARGN})
  endif()
  clad_target_defaults(${test_dirname})

  # Add gtest dependencies.
  set(gtest_libs gtest gtest_main)
  # Clang prior than clang13 (I think) merges both gmock into gtest.
  if (TARGET gmock)
    list(APPEND gtest_libs gmock gmock_main)
  endif()

  if (APPLE AND LLVM_LIBRARY_DIR)
    # Homebrew deploys libc++ along with the llvm package. We must point to it
    # otherwise clang will use the header files of the package and link to
    # system libc++. See llvm/llvm-project#155531 and Homebrew/homebrew-core#235411
    target_link_directories(${test_dirname} PUBLIC ${LLVM_LIBRARY_DIR}/c++)
  endif()

  target_link_libraries(${test_dirname} PUBLIC ${gtest_libs})

  if (EMSCRIPTEN)
    target_compile_options(${test_dirname} PUBLIC "SHELL:${CLAD_EXTRA_WASM_FLAGS}")
    target_link_options(${test_dirname} PUBLIC "SHELL:${CLAD_EXTRA_WASM_FLAGS}")
    add_test(NAME clad-${test_dirname} COMMAND $ENV{EMSDK_NODE} ${test_dirname}.js)
    set_tests_properties(clad-${test_dirname} PROPERTIES TIMEOUT 240)
  endif()
endfunction()

add_subdirectory(Basic)

# Misc and Kokkos compile with -fplugin=clad.so; only Basic is header-only.
if (NOT EMSCRIPTEN)
  find_package(Kokkos)
  if (Kokkos_FOUND)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED TRUE)
    add_subdirectory(Kokkos)
  endif(Kokkos_FOUND)

  add_subdirectory(Misc)
endif()
