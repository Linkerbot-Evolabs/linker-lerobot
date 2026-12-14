# Included by the generated linker_hand_sdk_vendorConfig.cmake after find_package().
# Defines IMPORTED targets:
#   linker_hand_sdk_vendor::linkerhand_sdk (SHARED, linkerhand_cpp_sdk.so — no `lib` prefix)
#   linker_hand_sdk_vendor::libcanbus      (SHARED, libcanbus.so — runtime NEEDED of the SDK lib)
#   linker_hand_sdk_vendor::linkerhand     (INTERFACE aggregate: include dirs + both libs + Threads)
# libusb-1.0 (the SDK's other runtime NEEDED) is resolved from the system, which
# ships it on Ubuntu; it is intentionally not vendored to avoid clashing with the
# system libusb used by the rest of the stack.

include(CMakeFindDependencyMacro)
find_dependency(Threads)

# Resolve merged-install paths relative to this file's directory.
# ${linker_hand_sdk_vendor_DIR} = .../share/linker_hand_sdk_vendor/cmake
#   -> ../../../lib                        = install/lib
#   -> ../../../include/linker_hand_sdk_vendor = install/include/linker_hand_sdk_vendor
get_filename_component(_lh_VENDOR_LIB_DIR
  "${linker_hand_sdk_vendor_DIR}/../../../lib" ABSOLUTE)
get_filename_component(_lh_VENDOR_INC_DIR
  "${linker_hand_sdk_vendor_DIR}/../../../include/linker_hand_sdk_vendor" ABSOLUTE)

# LINKERHAND_USE_CANFD must mirror how the selected prebuilt SDK was compiled:
#   - x86_64 SDK ships linkerhand::communication::CanFD (libcanbus-backed).
#   - arm64 SDK does NOT; it only exposes the kernel SocketCAN CanFDSocket.
# Defining it on arm64 makes CanFD call sites compile but fail to link with
# "undefined reference to linkerhand::communication::CanFD::...". Read the arch
# marker the vendor package installed (single source of truth, honours the
# LINKERHAND_SDK_ARCH override); fall back to the consumer's target processor.
set(_lh_use_canfd 0)
set(_lh_arch_marker "${linker_hand_sdk_vendor_DIR}/../sdk-arch")
if(EXISTS "${_lh_arch_marker}")
  file(READ "${_lh_arch_marker}" _lh_arch_value)
  string(STRIP "${_lh_arch_value}" _lh_arch_value)
  if(_lh_arch_value STREQUAL "x86_64")
    set(_lh_use_canfd 1)
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
  set(_lh_use_canfd 1)
endif()

# The SDK lib has no `lib` prefix (it is linkerhand_cpp_sdk.so, SONAME
# linkerhand_cpp_sdk.so.2), so find_library — which always prepends `lib` on
# UNIX — cannot find it. Reference the exact filenames instead. The dev symlink
# linkerhand_cpp_sdk.so is the stable entry point (-> .so.2 -> .so.2.0.0); the
# linker reads the SONAME from it, so consumers record linkerhand_cpp_sdk.so.2.
set(linker_hand_sdk_vendor_SDK_LIB    "${_lh_VENDOR_LIB_DIR}/linkerhand_cpp_sdk.so")
# libcanbus.so DOES carry the `lib` prefix but no SONAME, so the same direct
# reference is simplest.
set(linker_hand_sdk_vendor_CANBUS_LIB "${_lh_VENDOR_LIB_DIR}/libcanbus.so")

if(NOT EXISTS "${linker_hand_sdk_vendor_SDK_LIB}")
  message(FATAL_ERROR "linker_hand_sdk_vendor: linkerhand_cpp_sdk.so not found in ${_lh_VENDOR_LIB_DIR}")
endif()
if(NOT EXISTS "${linker_hand_sdk_vendor_CANBUS_LIB}")
  message(FATAL_ERROR "linker_hand_sdk_vendor: libcanbus.so not found in ${_lh_VENDOR_LIB_DIR}")
endif()

if(NOT TARGET linker_hand_sdk_vendor::linkerhand_sdk)
  add_library(linker_hand_sdk_vendor::linkerhand_sdk SHARED IMPORTED)
  set_target_properties(linker_hand_sdk_vendor::linkerhand_sdk PROPERTIES
    IMPORTED_LOCATION "${linker_hand_sdk_vendor_SDK_LIB}")
endif()

if(NOT TARGET linker_hand_sdk_vendor::libcanbus)
  add_library(linker_hand_sdk_vendor::libcanbus SHARED IMPORTED)
  set_target_properties(linker_hand_sdk_vendor::libcanbus PROPERTIES
    IMPORTED_LOCATION "${linker_hand_sdk_vendor_CANBUS_LIB}"
    IMPORTED_NO_SONAME TRUE)
endif()

if(NOT TARGET linker_hand_sdk_vendor::linkerhand)
  add_library(linker_hand_sdk_vendor::linkerhand INTERFACE IMPORTED)
  # Top dir covers rooted includes ("core/Common.h", "communication/CanFrame.h");
  # the three subdirs cover flat includes ("LinkerHandApi.h", "CommFactory.h", "Common.h").
  # set_target_properties is strictly alternating prop/value, so the list must be
  # a single quoted semicolon-joined string (like INTERFACE_LINK_LIBRARIES below).
  set_target_properties(linker_hand_sdk_vendor::linkerhand PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${_lh_VENDOR_INC_DIR};${_lh_VENDOR_INC_DIR}/api;${_lh_VENDOR_INC_DIR}/core;${_lh_VENDOR_INC_DIR}/communication;${_lh_VENDOR_INC_DIR}/third_party/libcanbus/linux"
    INTERFACE_LINK_LIBRARIES "linker_hand_sdk_vendor::linkerhand_sdk;linker_hand_sdk_vendor::libcanbus;Threads::Threads"
    INTERFACE_COMPILE_DEFINITIONS "LINKERHAND_USE_CANFD=${_lh_use_canfd}")
endif()

# Exposed for consumers that want to set BUILD_RPATH to the merged lib dir.
set(linker_hand_sdk_vendor_LIB_DIR "${_lh_VENDOR_LIB_DIR}")
