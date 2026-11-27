#ifndef CLAD_DIFF_MODE_H
#define CLAD_DIFF_MODE_H

namespace clad {
enum class DiffMode {
  unknown = 0,
  forward,
  vector_forward_mode,
  pushforward,
  pullback,
  vector_pushforward,
  reverse,
  hessian,
  hessian_diagonal,
  jacobian,
  reverse_mode_forward_pass,
  /// Not a derivative: the function itself, with each memory access checked
  /// against its access summary (clad::check_access).
  access_check
};

/// Convert enum value to string.
inline const char* DiffModeToString(DiffMode mode) {
  switch (mode) {
  case DiffMode::forward:
    return "forward";
  case DiffMode::vector_forward_mode:
    return "vector_forward_mode";
  case DiffMode::pushforward:
    return "pushforward";
  case DiffMode::pullback:
    return "pullback";
  case DiffMode::vector_pushforward:
    return "vector_pushforward";
  case DiffMode::reverse:
    return "reverse";
  case DiffMode::hessian:
    return "hessian";
  case DiffMode::hessian_diagonal:
    return "hessian_diagonal";
  case DiffMode::jacobian:
    return "jacobian";
  case DiffMode::reverse_mode_forward_pass:
    return "reverse_forw";
  case DiffMode::access_check:
    return "access_check";
  default:
    return "unknown";
  }
}
}

#endif
