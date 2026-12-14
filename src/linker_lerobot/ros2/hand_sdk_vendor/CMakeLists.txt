cmake_minimum_required(VERSION 3.8)
project(linker_hand_sdk_vendor VERSION 2.1.8)

find_package(ament_cmake REQUIRED)

set(LH_SDK_DIR "$ENV{LINKER_HAND_SDK_ROOT}" CACHE PATH "Independent copy of the vendor SDK")
if(NOT LH_SDK_DIR OR NOT EXISTS "${LH_SDK_DIR}/LICENSE")
  message(FATAL_ERROR "Set LINKER_HAND_SDK_ROOT to the validated independent SDK snapshot")
endif()
install(FILES "${LH_SDK_DIR}/LICENSE" "${LH_SDK_DIR}/snapshot.json" DESTINATION share/${PROJECT_NAME})

# Select arch variant. SDK ships lib/linux/x86_64 and lib/linux/arm64.
# libcanbus (a hard runtime NEEDED of the x86_64 liblinkerhand_cpp_sdk.so; the
# arm64 build links no libcanbus) lives under third_party/libcanbus/linux/<variant>/.
#
# LINKERHAND_SDK_ARCH (optional cache var) forces the variant — use it when
# cross-compiling with a toolchain file that does not set CMAKE_SYSTEM_PROCESSOR
# (e.g. -DLINKERHAND_SDK_ARCH=arm64). Auto-detect otherwise.
set(LINKERHAND_SDK_ARCH "" CACHE STRING "Force linkerhand SDK arch: x86_64 or arm64")
set(_lh_arch "${LINKERHAND_SDK_ARCH}")
if(NOT _lh_arch)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    set(_lh_arch "x86_64")
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    set(_lh_arch "arm64")
  else()
    message(FATAL_ERROR
      "linker_hand_sdk_vendor: unsupported arch '${CMAKE_SYSTEM_PROCESSOR}' "
      "(expected x86_64 or aarch64/arm64). For cross builds, pass "
      "-DLINKERHAND_SDK_ARCH=x86_64|arm64 or set CMAKE_SYSTEM_PROCESSOR in the "
      "toolchain file.")
  endif()
endif()

if(_lh_arch STREQUAL "x86_64")
  set(LH_LIBDIR       "${LH_SDK_DIR}/lib/linux/x86_64")
  set(LH_LIBCANBUS    "${LH_SDK_DIR}/third_party/libcanbus/linux/ubuntu22/libcanbus.so")
elseif(_lh_arch STREQUAL "arm64")
  set(LH_LIBDIR       "${LH_SDK_DIR}/lib/linux/arm64")
  set(LH_LIBCANBUS    "${LH_SDK_DIR}/third_party/libcanbus/linux/arm64/libcanbus.so")
else()
  message(FATAL_ERROR
    "linker_hand_sdk_vendor: invalid LINKERHAND_SDK_ARCH='${LINKERHAND_SDK_ARCH}' "
    "(expected x86_64 or arm64)")
endif()
message(STATUS "linker_hand_sdk_vendor: selected ${_lh_arch} prebuilt SDK (${LH_LIBDIR})")

# Record the resolved arch so the extras file (re-evaluated in every consumer's
# build) can gate LINKERHAND_USE_CANFD in lockstep with the library chosen here:
# the x86_64 SDK ships the libcanbus-backed linkerhand::communication::CanFD
# class, the arm64 SDK does NOT (SocketCAN CanFDSocket only). Declaring CanFD on
# arm64 compiles but fails to link (undefined reference to ...CanFD::...).
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/sdk-arch" "${_lh_arch}\n")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/sdk-arch"
  DESTINATION share/${PROJECT_NAME})

# NB: the SDK lib is NOT named with the conventional `lib` prefix — it is
# `linkerhand_cpp_sdk.so` (SONAME linkerhand_cpp_sdk.so.2), so find_library
# (which prepends `lib`) cannot locate it; reference it by exact name instead.
if(NOT EXISTS "${LH_LIBDIR}/linkerhand_cpp_sdk.so")
  message(FATAL_ERROR "linker_hand_sdk_vendor: prebuilt SDK lib not found at ${LH_LIBDIR}")
endif()
if(NOT EXISTS "${LH_LIBCANBUS}")
  message(FATAL_ERROR "linker_hand_sdk_vendor: libcanbus runtime lib not found at ${LH_LIBCANBUS}")
endif()

# Prebuilt SDK libs -> merged install/lib (flat). install(DIRECTORY) preserves the
# versioned symlink chain linkerhand_cpp_sdk.so -> .so.2 -> .so.2.0.0.
install(DIRECTORY "${LH_LIBDIR}/"
  DESTINATION lib
  FILES_MATCHING
    PATTERN "*.so*")

# libcanbus.so is a hard runtime NEEDED of liblinkerhand_cpp_sdk.so and is not a
# system lib, so vendor it flat into the same lib/ dir. It carries no SONAME and
# no symlink chain — install the real file as-is.
install(FILES "${LH_LIBCANBUS}"
  DESTINATION lib)

# Headers namespaced under include/linker_hand_sdk_vendor/, keeping the SDK's
# api/core/communication layout. The public headers include each other two ways
# — flat ("LinkerHandApi.h") and rooted ("core/Common.h", "communication/CanFrame.h")
# — so the extras file exposes the top dir plus all three subdirs on the path.
install(DIRECTORY "${LH_SDK_DIR}/include/api/"
  DESTINATION include/linker_hand_sdk_vendor/api
  FILES_MATCHING PATTERN "*.h")
install(DIRECTORY "${LH_SDK_DIR}/include/core/"
  DESTINATION include/linker_hand_sdk_vendor/core
  FILES_MATCHING PATTERN "*.h")
install(DIRECTORY "${LH_SDK_DIR}/include/communication/"
  DESTINATION include/linker_hand_sdk_vendor/communication
  FILES_MATCHING PATTERN "*.h")

# libcanbus public header Hcanbus.h — pulled in transitively by CanFD.h, which
# CommFactory.h includes under LINKERHAND_USE_CANFD. Needed at compile time.
install(DIRECTORY "${LH_SDK_DIR}/third_party/libcanbus/include/linux/"
  DESTINATION include/linker_hand_sdk_vendor/third_party/libcanbus/linux
  FILES_MATCHING PATTERN "*.h")

# Generates share/linker_hand_sdk_vendor/cmake/linker_hand_sdk_vendorConfig.cmake
# (+version) and includes the extras file below, which defines the IMPORTED targets.
ament_package(CONFIG_EXTRAS "cmake/linker_hand_sdk_vendor-extras.cmake")
