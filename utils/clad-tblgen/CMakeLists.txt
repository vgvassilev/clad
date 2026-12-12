# Configurable on its own, not only as part of clad. A cross build cannot run
# a tool it compiled for the target, so it needs one built for the host, and
# building the host one must not drag in everything clad needs -- this tool
# reads a table and writes text, and wants nothing from clang.
if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_minimum_required(VERSION 3.20)
  project(clad-tblgen C CXX)
  # The same standard clad's own build asks for; LLVM's headers need it.
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  find_package(LLVM REQUIRED CONFIG)
  list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
  include(AddLLVM)
  include(HandleLLVMOptions)
  include_directories(SYSTEM ${LLVM_INCLUDE_DIRS})
endif()

# Let LLVM say how it wants to be linked; the answer decides which libraries
# appear and in what order.
#
# With a libLLVM to link against, llvm_config folds every component into it.
# That library carries no TableGenMain, so the one that was looked up has to be
# named as well -- and a shared library ahead of it keeps its symbols
# available whatever the order.
#
# Without one the components are archives, and a linker walking archives only
# looks forward: naming TableGen is enough, because LLVMExports gives it an
# INTERFACE_LINK_LIBRARIES of LLVMSupport and cmake puts Support after it.
if (LLVM_LINK_LLVM_DYLIB)
  # Resolved here rather than wherever clad configures, because this is the
  # only branch that names it: a REQUIRED lookup for a library nothing links
  # stops a configure that would otherwise have worked, which is what it did
  # for a consumer building clad against a multi-config LLVM build tree.
  #
  # Looked up rather than taken from the LLVMTableGen target even where LLVM
  # defines one. A target would know the path for the configuration being
  # built, which a lookup cannot work out on a multi-config build tree -- but
  # naming an imported target broke the macOS row whose LLVM install carries
  # its own libc++, and this branch does not need it: a build tree without a
  # libLLVM takes the other one, where the lookup does not happen at all.
  find_library(CLAD_LLVM_TABLEGEN_LIB NAMES LLVMTableGen REQUIRED
               HINTS ${LLVM_LIBRARY_DIR} ${LLVM_LIBRARY_DIRS})
  set(LLVM_LINK_COMPONENTS Support)
  add_llvm_executable(clad-tblgen TableGen.cpp)
  target_link_libraries(clad-tblgen PRIVATE ${CLAD_LLVM_TABLEGEN_LIB})
else()
  set(LLVM_LINK_COMPONENTS TableGen)
  add_llvm_executable(clad-tblgen TableGen.cpp)
endif()
set_target_properties(clad-tblgen PROPERTIES FOLDER "Clad tools")

if(EMSCRIPTEN)
  set(CLAD_SOURCE_DIR "${PROJECT_SOURCE_DIR}/lib/Differentiator")
  message(STATUS "DEBUG ${CLAD_SOURCE_DIR}")
  message(STATUS "DEBUG 2 ${LLVM_BUILD_MAIN_INCLUDE_DIR}")
  message(STATUS "DEBUG 3 ${CLANG_INCLUDE_DIR}")

  configure_file(
      pre.js
      "${CMAKE_CURRENT_BINARY_DIR}/pre.js"
      @ONLY
  )

  target_link_options(clad-tblgen PRIVATE
    "-sFORCE_FILESYSTEM=1"
    "--pre-js" "${CMAKE_CURRENT_BINARY_DIR}/pre.js"
  )
endif()
