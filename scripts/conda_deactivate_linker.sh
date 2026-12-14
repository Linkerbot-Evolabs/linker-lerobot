#!/usr/bin/env bash
# Sourced by Conda and before repeat activation. Restore only project-injected state.
if [[ ${_LINKER_ENV_SAVED:-0} == 1 ]]; then
  for _linker_var in PYTHONPATH LD_LIBRARY_PATH AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PKG_CONFIG_PATH ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION ROS_AUTOMATIC_DISCOVERY_RANGE ROS_LOCALHOST_ONLY LINKER_REPO_ROOT LINKER_PROFILE LINKER_ROS_WORKSPACE; do
    _linker_set="_LINKER_WAS_SET_${_linker_var}"
    _linker_value="_LINKER_VALUE_${_linker_var}"
    if [[ ${!_linker_set:-0} == 1 ]]; then
      printf -v "$_linker_var" '%s' "${!_linker_value}"
      export "$_linker_var"
    else
      unset "$_linker_var"
    fi
    unset "$_linker_set" "$_linker_value"
  done
  # Conda itself owns the interpreter PATH. Remove only paths added by ROS/overlay.
  _linker_clean_path=()
  if [[ -v _LINKER_ADDED_PATH_VALUE ]]; then
    IFS=: read -r -a _LINKER_ADDED_PATH <<< "$_LINKER_ADDED_PATH_VALUE"
  fi
  # Conda reactivate/switch can re-export the old PATH after this hook. The next
  # project's activate hook removes these entries before recording its baseline.
  _LINKER_REMOVED_PATH_VALUE="$(IFS=:; printf '%s' "${_LINKER_ADDED_PATH[*]}")"
  export _LINKER_REMOVED_PATH_VALUE
  IFS=: read -r -a _linker_path_parts <<< "${PATH:-}"
  for _linker_part in "${_linker_path_parts[@]}"; do
    _linker_keep=1
    for _linker_added in "${_LINKER_ADDED_PATH[@]}"; do
      [[ "$_linker_part" != "$_linker_added" ]] || _linker_keep=0
    done
    [[ "$_linker_keep" != 1 ]] || _linker_clean_path+=("$_linker_part")
  done
  PATH="$(IFS=:; printf '%s' "${_linker_clean_path[*]}")"
  export PATH
  unset _LINKER_ENV_SAVED _LINKER_ADDED_PATH _LINKER_ADDED_PATH_VALUE _LINKER_ACTIVATED_ENV
  unset _LINKER_GENERATED_PROFILE _LINKER_GENERATED_ROS_WORKSPACE
  unset _LINKER_OVERRIDE_PROFILE _LINKER_OVERRIDE_PROFILE_SET
  unset _LINKER_OVERRIDE_ROS_WORKSPACE _LINKER_OVERRIDE_ROS_WORKSPACE_SET
  unset _linker_var _linker_set _linker_value _linker_clean_path _linker_path_parts _linker_part _linker_keep _linker_added
fi
