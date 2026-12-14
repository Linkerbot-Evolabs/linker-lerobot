#pragma once
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <json/json.h>
#include <openssl/sha.h>

namespace linker_pico_servo {
inline bool parse_impedance_external_wrench_stop_enabled(const std::string &value) {
  if (value == "true") return true;
  if (value == "false") return false;
  throw std::invalid_argument("impedance_external_wrench_stop_enabled must be true or false");
}
// A missing hardware parameter inherits the controller setting. Present text must
// be an explicit finite angle; empty/null strings must never bypass validation.
inline std::optional<double> parse_impedance_fc_threshold(const std::optional<std::string> &text) {
  if (!text) return std::nullopt;
  std::size_t used = 0;
  const double value = std::stod(*text, &used);
  constexpr double pi = 3.14159265358979323846;
  if (used != text->size() || !std::isfinite(value) ||
      value < 2.0 * pi / 180.0 || value > 15.0 * pi / 180.0)
    throw std::invalid_argument("SDK force-control joint position threshold must be 2..15 degrees");
  return value;
}
// Startup-only verification. The exact canonical launch payload is hashed, then
// every numeric value is compared with the independently parsed SDK settings.
// This prevents edited XML settings from acknowledging an unrelated profile.
inline bool verify_impedance_profile(const std::string &payload,
    const std::string &fingerprint, const std::array<double, 7> &stiffness,
    const std::array<double, 7> &velocity, double force, double torque,
    std::optional<double> fc_threshold, std::string &detail, bool external_wrench_stop_enabled = true) {
  if (payload.empty() || payload.size() > 4096 || fingerprint.size() != 64 ||
      fingerprint.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos) {
    detail = "Missing or malformed canonical control_profile_payload/fingerprint"; return false;
  }
  unsigned char digest[SHA256_DIGEST_LENGTH];
  if (!SHA256(reinterpret_cast<const unsigned char *>(payload.data()), payload.size(), digest)) {
    detail = "Unable to hash impedance payload"; return false;
  }
  std::ostringstream encoded;
  encoded << std::hex << std::setfill('0');
  for (const auto byte : digest) encoded << std::setw(2) << static_cast<unsigned>(byte);
  auto expected_hash = fingerprint;
  std::transform(expected_hash.begin(), expected_hash.end(), expected_hash.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (encoded.str() != expected_hash) {
    detail = "Impedance payload SHA256 does not match the requested profile"; return false;
  }
  Json::CharReaderBuilder builder;
  builder["allowComments"] = false; builder["allowTrailingCommas"] = false;
  builder["rejectDupKeys"] = true; builder["failIfExtra"] = true;
  builder["allowSpecialFloats"] = false; builder["strictRoot"] = true;
  std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
  Json::Value value;
  if (!reader->parse(payload.data(), payload.data()+payload.size(), &value, &detail) || !value.isObject()) {
    detail = "Invalid canonical impedance JSON: " + detail; return false;
  }
  // Enabled profiles retain the legacy five-field payload and fingerprint.
  // Disabled profiles encode the explicit choice and omit unused wrench limits.
  std::set<std::string> keys{"fc_joint_position_safety_threshold_rad", "joint_stiffness",
      "max_command_velocity"};
  if (external_wrench_stop_enabled) {
    keys.insert("max_external_force_n");
    keys.insert("max_external_torque_nm");
  } else {
    keys.insert("external_wrench_stop_enabled");
  }
  const auto members = value.getMemberNames();
  if (std::set<std::string>(members.begin(), members.end()) != keys) {
    detail = "Canonical impedance payload contains unknown or missing fields"; return false;
  }
  if (!external_wrench_stop_enabled &&
      (!value["external_wrench_stop_enabled"].isBool() ||
       value["external_wrench_stop_enabled"].asBool())) {
    detail = "Canonical impedance payload must explicitly disable the wrench stop"; return false;
  }
  const auto matches = [](const Json::Value &item, double applied) {
    return item.isNumeric() && std::isfinite(item.asDouble()) &&
           std::isfinite(applied) && item.asDouble() == applied;
  };
  if (!value["joint_stiffness"].isArray() || value["joint_stiffness"].size() != 7 ||
      !value["max_command_velocity"].isArray() || value["max_command_velocity"].size() != 7) {
    detail = "Canonical impedance arrays must contain exactly seven settings"; return false;
  }
  for (Json::ArrayIndex i=0; i<7; ++i) {
    if (!matches(value["joint_stiffness"][i], stiffness[i]) ||
        !matches(value["max_command_velocity"][i], velocity[i])) {
      detail = "Applied joint settings do not match the fingerprint payload"; return false;
    }
  }
  if ((external_wrench_stop_enabled &&
       (!matches(value["max_external_force_n"], force) ||
        !matches(value["max_external_torque_nm"], torque))) ||
      (fc_threshold ? !matches(value["fc_joint_position_safety_threshold_rad"], *fc_threshold)
                    : !value["fc_joint_position_safety_threshold_rad"].isNull())) {
    detail = "Applied protection settings do not match the fingerprint payload"; return false;
  }
  detail.clear(); return true;
}
}  // namespace linker_pico_servo
