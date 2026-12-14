#!/usr/bin/env bash
# Source this script; Conda deactivation restores the project-added ROS paths.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  printf 'Use: source %s\n' "$0" >&2
  exit 2
fi
# Record options before entering the function. Command substitution clears errexit.
_linker_saved_options="$(set +o)"
[[ $- != *e* ]] || _linker_saved_options+=$'\nset -e'
_linker_apply_activation() {
  local root env_name ros_setup conda_base py workspace profile config_text activation hook_text hook_dir
  local _LINKER_SKIP_CONDA_HOOK=1
  local var was_set stored path_before path_part key generated override override_set
  local -a config_values current_path
  local -A overrides=() override_flags=()
  root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || return
  if [[ ${_LINKER_CONDA_HOOK:-0} == 1 ]]; then
    env_name="${CONDA_DEFAULT_ENV:-${CONDA_PREFIX##*/}}"
  else
    env_name="${LINKER_CONDA_ENV:-${_LINKER_ACTIVATED_ENV:-linker-lerobot}}"
  fi
  ros_setup="${ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
  # Exported output from the last activation is not a user override. Remember only
  # explicit input, so changing environments or reinstalling reloads its config.
  for key in PROFILE ROS_WORKSPACE; do
    var="LINKER_${key}"; generated="_LINKER_GENERATED_${key}"
    override="_LINKER_OVERRIDE_${key}"; override_set="${override}_SET"
    if [[ -v "$generated" && ${!var-} == "${!generated}" ]]; then
      overrides[$key]="${!override-}"
      override_flags[$key]="${!override_set:-0}"
    elif [[ ${_LINKER_ENV_SAVED:-0} == 1 && ! -v "$generated" ]]; then
      # Upgrade from the original activator, which did not record generated values.
      stored="_LINKER_VALUE_${var}"; was_set="_LINKER_WAS_SET_${var}"
      if [[ ${!override_set:-0} == 1 ]]; then
        overrides[$key]="${!override-}"
        override_flags[$key]=1
      else
        overrides[$key]="${!stored-}"
        override_flags[$key]="${!was_set:-0}"
      fi
    else
      overrides[$key]="${!var-}"
      override_flags[$key]=0
      [[ -z "${!var-}" ]] || override_flags[$key]=1
    fi
  done
  [[ -r "$ros_setup" ]] || { printf '[activate] missing ROS setup: %s\n' "$ros_setup" >&2; return 1; }
  set +u
  if [[ ${_LINKER_CONDA_HOOK:-0} != 1 ]]; then
    command -v conda >/dev/null 2>&1 || { printf '[activate] Conda not found\n' >&2; return 1; }
    # Old activations exported Python 3.12 site-packages, which breaks a Python
    # 3.13 Conda base. Clear Python injection for Conda's command generation only.
    conda_base="$(PYTHONPATH= PYTHONHOME= conda info --base)" || return
    source "$root/scripts/conda_deactivate_linker.sh" || return
    source "$conda_base/etc/profile.d/conda.sh" || return
    activation="$(PYTHONPATH= PYTHONHOME= "$conda_base/bin/conda" shell.bash activate "$env_name")" || return
    eval "$activation" || return
    hash -r
  fi
  # Conda reactivate/switch exports a PATH computed before deactivate.d ran.
  # Remove the old project's additions again before saving the new baseline.
  if [[ -v _LINKER_REMOVED_PATH_VALUE ]]; then
    local -a removed_path clean_path=()
    local remove_path keep_path
    IFS=: read -r -a removed_path <<< "$_LINKER_REMOVED_PATH_VALUE"
    IFS=: read -r -a current_path <<< "$PATH"
    for path_part in "${current_path[@]}"; do
      keep_path=1
      for remove_path in "${removed_path[@]}"; do
        [[ "$path_part" != "$remove_path" ]] || keep_path=0
      done
      [[ "$keep_path" != 1 ]] || clean_path+=("$path_part")
    done
    export PATH="$(IFS=:; printf '%s' "${clean_path[*]}")"
    unset _LINKER_REMOVED_PATH_VALUE
  fi
  py="$CONDA_PREFIX/bin/python"
  "$py" -I -c 'import sys; assert sys.version_info[:2] == (3, 12)' || return
  workspace="${overrides[ROS_WORKSPACE]}"
  profile="${overrides[PROFILE]}"
  if [[ -r "$CONDA_PREFIX/linker-environment.json" ]]; then
    config_text="$("$py" -I - "$CONDA_PREFIX/linker-environment.json" <<'CHECK_COMPLETE'
import json, sys
config = json.load(open(sys.argv[1]))
if config.get("complete") is False:
    raise SystemExit("[activate] project installation is incomplete; resume setup_conda.sh before activation")
print(config["workspace"])
print(config["profile"])
CHECK_COMPLETE
)" || return
    mapfile -t config_values <<< "$config_text"
    workspace="${workspace:-${config_values[0]}}"
    profile="${profile:-${config_values[1]}}"
  fi
  workspace="${workspace:-$root/ros2_ws}"
  profile="${profile:-full}"
  [[ "$profile" == core || "$profile" == full ]] || { printf '[activate] invalid profile: %s\n' "$profile" >&2; return 1; }
  # Restore the caller's explicit configuration before saving the baseline. An
  # override changed while active must survive eventual `conda deactivate` too.
  for key in PROFILE ROS_WORKSPACE; do
    var="LINKER_${key}"
    if [[ ${override_flags[$key]} == 1 ]]; then
      printf -v "$var" '%s' "${overrides[$key]}"
      export "$var"
    else
      unset "$var"
    fi
  done
  for var in PYTHONPATH LD_LIBRARY_PATH AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PKG_CONFIG_PATH ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION ROS_AUTOMATIC_DISCOVERY_RANGE ROS_LOCALHOST_ONLY LINKER_REPO_ROOT LINKER_PROFILE LINKER_ROS_WORKSPACE; do
    was_set="_LINKER_WAS_SET_${var}"; stored="_LINKER_VALUE_${var}"
    if [[ -v "$var" ]]; then
      printf -v "$was_set" '%s' 1
      printf -v "$stored" '%s' "${!var}"
    else
      printf -v "$was_set" '%s' 0
      printf -v "$stored" '%s' ''
    fi
    export "$was_set" "$stored"
  done
  export _LINKER_ENV_SAVED=1
  _LINKER_ADDED_PATH=()
  path_before="$PATH"
  source "$ros_setup" || return
  [[ "${ROS_DISTRO:-}" == jazzy ]] || { printf '[activate] requires ROS Jazzy, found %s\n' "${ROS_DISTRO:-unknown}" >&2; return 1; }
  if [[ -r "$workspace/install/local_setup.bash" ]]; then
    # local_setup avoids reintroducing the parent overlays captured at build time.
    source "$workspace/install/local_setup.bash" || return
  fi
  # The selected interpreter already knows its own site-packages. Exporting them
  # through PYTHONPATH would contaminate Conda base and every other Python process.
  IFS=: read -r -a current_path <<< "$PATH"
  for path_part in "${current_path[@]}"; do
    case ":$path_before:" in
      *":$path_part:"*) ;;
      *) _LINKER_ADDED_PATH+=("$path_part") ;;
    esac
  done
  for key in PROFILE ROS_WORKSPACE; do
    printf -v "_LINKER_OVERRIDE_${key}" '%s' "${overrides[$key]}"
    printf -v "_LINKER_OVERRIDE_${key}_SET" '%s' "${override_flags[$key]}"
  done
  # Arrays are not inherited by child shells (for example Make recipes). Keep a
  # colon-delimited copy so their first source also removes the parent overlay.
  _LINKER_ADDED_PATH_VALUE="$(IFS=:; printf '%s' "${_LINKER_ADDED_PATH[*]}")"
  export _LINKER_ADDED_PATH_VALUE
  export _LINKER_OVERRIDE_PROFILE _LINKER_OVERRIDE_PROFILE_SET
  export _LINKER_OVERRIDE_ROS_WORKSPACE _LINKER_OVERRIDE_ROS_WORKSPACE_SET
  export _LINKER_GENERATED_PROFILE="$profile"
  export _LINKER_GENERATED_ROS_WORKSPACE="$workspace"
  export _LINKER_ACTIVATED_ENV="$env_name"
  export LINKER_REPO_ROOT="$root" LINKER_CONDA_ENV="$env_name"
  export LINKER_ROS_WORKSPACE="$workspace" LINKER_PROFILE="$profile"
  if [[ ${_LINKER_CONDA_HOOK:-0} != 1 ]]; then
    # Upgrade project-owned hooks on source as well as installation, so existing
    # environments recover after `conda install` runs its implicit reactivate.
    # The hook loads ROS/config only; invoking Conda again here would recurse.
    hook_dir="$CONDA_PREFIX/etc/conda"
    mkdir -p "$hook_dir/activate.d" "$hook_dir/deactivate.d" || return
    if ! cmp -s "$root/scripts/conda_deactivate_linker.sh" "$hook_dir/deactivate.d/linker-paths.sh"; then
      cp "$root/scripts/conda_deactivate_linker.sh" "$hook_dir/deactivate.d/linker-paths.sh" || return
    fi
    hook_text="$(printf '#!/usr/bin/env bash\n# Project-owned hook; upgraded by scripts/activate_linker.sh.\nif [[ ${_LINKER_SKIP_CONDA_HOOK:-0} != 1 ]]; then\n  _LINKER_CONDA_HOOK=1 source %q\nfi\n' "$root/scripts/activate_linker.sh")"
    if [[ ! -r "$hook_dir/activate.d/linker-paths.sh" || $(< "$hook_dir/activate.d/linker-paths.sh") != "$hook_text" ]]; then
      printf '%s\n' "$hook_text" > "$hook_dir/activate.d/linker-paths.sh" || return
    fi
    printf '[activate] Conda: %s; ROS: %s; profile: %s\n' "$env_name" "$ROS_DISTRO" "$profile"
  fi
}
_linker_activate() {
  local var declaration snapshot='' functions_snapshot status
  local -A existing=()
  # Conda activation changes more than CONDA_PREFIX/PATH. Restore the complete
  # exported environment and project bookkeeping when any later step fails.
  while IFS= read -r var; do
    existing[$var]=1
    declaration="$(declare -p "$var")" || return
    [[ "$declaration" =~ ^declare\ -[^\ ]*r ]] || snapshot+="${declaration/declare /declare -g }"$'\n'
  done < <({ compgen -e; compgen -A variable _LINKER_; compgen -A variable PS1; } | sort -u)
  functions_snapshot="$(declare -f conda __conda_exe __conda_activate __conda_hashr __conda_reactivate || true)"
  if _linker_apply_activation; then
    return 0
  else
    status=$?
  fi
  while IFS= read -r var; do
    [[ -v "existing[$var]" ]] || unset "$var"
  done < <({ compgen -e; compgen -A variable _LINKER_; compgen -A variable PS1; } | sort -u)
  eval "$snapshot"
  unset -f conda __conda_exe __conda_activate __conda_hashr __conda_reactivate
  eval "$functions_snapshot"
  hash -r
  return "$status"
}
if _linker_activate; then
  _linker_status=0
else
  _linker_status=$?
fi
unset -f _linker_activate _linker_apply_activation
eval "$_linker_saved_options"
unset _linker_saved_options
if [[ $_linker_status == 0 ]]; then
  unset _linker_status
  return 0
else
  unset _linker_status
  return 1
fi
