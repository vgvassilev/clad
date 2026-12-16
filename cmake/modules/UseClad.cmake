#-------------------------------------------------------------------------------
# Compiling code with clad, for clad's own tests and benchmarks and for a
# project that finds clad with find_package(Clad) or adds it with
# FetchContent. Clad::clad is the plugin either way.
#
# function ENABLE_CLAD_FOR_TARGET(<target>
#   SOURCES sources...
#     Only these sources of the target. By default, all of them.
# )
#   Compiles the sources with the clad plugin and against clad's headers. A
#   rebuilt plugin rebuilds them, since the derivatives in their objects come
#   from it.
#-------------------------------------------------------------------------------
function(ENABLE_CLAD_FOR_TARGET target)
  cmake_parse_arguments(ARG "" "" "SOURCES" ${ARGN})
  if (NOT TARGET ${target})
    message(FATAL_ERROR "'${target}' is not a valid target.")
  endif()

  get_target_property(plugin Clad::clad CLAD_PLUGIN)
  get_target_property(includes Clad::clad CLAD_INCLUDE_DIRS)
  if (ARG_SOURCES)
    set(sources ${ARG_SOURCES})
  else()
    get_target_property(sources ${target} SOURCES)
  endif()
  # Source properties belong to the directory that defines the target.
  set(scope "")
  if (NOT CMAKE_VERSION VERSION_LESS 3.18)
    set(scope TARGET_DIRECTORY ${target})
  endif()
  set_property(SOURCE ${sources} ${scope} APPEND PROPERTY
    COMPILE_OPTIONS "-fplugin=${plugin}")
  set_property(SOURCE ${sources} ${scope} APPEND PROPERTY
    INCLUDE_DIRECTORIES ${includes})
  set_property(SOURCE ${sources} ${scope} APPEND PROPERTY
    OBJECT_DEPENDS "${plugin}")
  # The plugin stays away from the rest of a unity batch.
  if (ARG_SOURCES)
    set_property(SOURCE ${sources} ${scope} PROPERTY
      SKIP_UNITY_BUILD_INCLUSION ON)
  endif()

  # Built here rather than found: build it first.
  get_target_property(built Clad::clad ALIASED_TARGET)
  if (built)
    add_dependencies(${target} ${built})
  endif()
endfunction(ENABLE_CLAD_FOR_TARGET)
