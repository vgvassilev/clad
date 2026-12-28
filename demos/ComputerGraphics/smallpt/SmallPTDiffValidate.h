#ifndef SMALLPT_DIFF_VALIDATE_H
#define SMALLPT_DIFF_VALIDATE_H

#include "SmallPTDiffObjectives.h"

#include <cmath>
#include <cstdio>

// Only the light emission gradient is validated here. A path's value is
// constant albedos times a constant emission, so geometry only changes what a
// path hits, and both AD and finite differences give 0 for camera and sphere
// positions. Geometric gradients need next-event estimation and edge sampling
// (Li et al. 2018).

static inline bool smallpt_essentially_equal(double a, double b,
                                             double rel = 5e-2) {
  return std::fabs(a - b) <= rel * std::fmax(std::fabs(a), std::fabs(b));
}

static inline double smallpt_central_fd1(double (*f)(double), double x,
                                         double h = 1e-4) {
  double fp = f(x + h);
  double fm = f(x - h);
  return (fp - fm) / (2 * h);
}

// Compares the custom pullback of the cross product with central differences
// for all six input components.
static inline int smallpt_run_cross_grad_check() {
  const Vec a(0.7, -1.3, 2.1);
  const Vec b(-0.4, 1.9, 0.8);
  const Vec d_out(1.1, -0.6, 1.7);
  Vec d_a, d_b;
  clad::custom_derivatives::class_functions::operator_percent_pullback(
      &a, b, d_out, &d_a, &d_b);

  const double in[6] = {a.x, a.y, a.z, b.x, b.y, b.z};
  const double ad[6] = {d_a.x, d_a.y, d_a.z, d_b.x, d_b.y, d_b.z};
  auto weighted = [&](const double* v) {
    Vec c = Vec(v[0], v[1], v[2]) % Vec(v[3], v[4], v[5]);
    return d_out.x * c.x + d_out.y * c.y + d_out.z * c.z;
  };

  const double h = 1e-5;
  bool pass = true;
  for (int i = 0; i < 6; ++i) {
    double v[6];
    for (int j = 0; j < 6; ++j)
      v[j] = in[j];
    v[i] = in[i] + h;
    double fp = weighted(v);
    v[i] = in[i] - h;
    double fm = weighted(v);
    double fd = (fp - fm) / (2 * h);
    if (!smallpt_essentially_equal(ad[i], fd, 1e-6)) {
      printf("cross[%d]: AD=%.10g FD=%.10g\n", i, ad[i], fd);
      pass = false;
    }
  }

  printf("SMALLPT_CROSS_GRAD_FD_PASS=%d\n", pass ? 1 : 0);
  return pass ? 0 : 1;
}

static inline int smallpt_run_light_e_grad_check() {
  double light_e = kDefaultLightE;
  double g_e = 0;

  auto grad = clad::gradient(diff_objective_light_e, "light_e");
  grad.execute(light_e, &g_e);

  double fd = smallpt_central_fd1(diff_objective_light_e, light_e);
  bool pass = smallpt_essentially_equal(g_e, fd);
  pass &= std::fabs(g_e) > 1e-6;
  if (!pass)
    printf("light_e: AD=%.10g FD=%.10g\n", g_e, fd);

  printf("SMALLPT_LIGHT_E_GRAD_FD_PASS=%d\n", pass ? 1 : 0);
  return pass ? 0 : 1;
}

static inline int smallpt_run_light_e_gd_smoke() {
  constexpr int patch_w = kLightEmitPatchW;
  constexpr int patch_h = kLightEmitPatchH;
  constexpr int samps = 1;
  constexpr int steps = 10;
  const int x0 = kLightEmitPatchX0;
  const int y0 = kLightEmitPatchY0;
  const double gt = kDefaultLightE;
  double light_e = 0.4;

  double targets[patch_w * patch_h];
  for (int py = 0; py < patch_h; ++py) {
    for (int px = 0; px < patch_w; ++px) {
      targets[py * patch_w + px] =
          diff_objective_pixel_aa_samps_light_e(x0 + px, y0 + py, gt, samps);
    }
  }

  auto patch_loss = [&](double le) {
    double loss = 0;
    for (int py = 0; py < patch_h; ++py) {
      for (int px = 0; px < patch_w; ++px) {
        loss += diff_pixel_loss_light_e(le, x0 + px, y0 + py, samps,
                                        targets[py * patch_w + px]);
      }
    }
    return loss / (patch_w * patch_h);
  };

  const double loss0 = patch_loss(light_e);
  const double err0 = std::fabs(light_e - gt);

  auto grad = clad::gradient(diff_pixel_loss_light_e, "light_e");
  double lr = 0.05;
  double m = 0.0;
  double v = 0.0;
  const double beta1 = 0.9;
  const double beta2 = 0.999;
  const double eps = 1e-8;

  for (int step = 1; step <= steps; ++step) {
    double g = 0.0;
    for (int py = 0; py < patch_h; ++py) {
      for (int px = 0; px < patch_w; ++px) {
        double dg = 0.0;
        grad.execute(light_e, x0 + px, y0 + py, samps,
                     targets[py * patch_w + px], &dg);
        g += dg;
      }
    }
    g /= (patch_w * patch_h);
    m = beta1 * m + (1 - beta1) * g;
    v = beta2 * v + (1 - beta2) * g * g;
    double m_hat = m / (1 - std::pow(beta1, step));
    double v_hat = v / (1 - std::pow(beta2, step));
    light_e -= lr * m_hat / (std::sqrt(v_hat) + eps);
    if (light_e < 0.0)
      light_e = 0.0;
    lr *= 0.995;
  }

  const double loss = patch_loss(light_e);
  const double err = std::fabs(light_e - gt);
  bool pass = loss < loss0 && err < err0;
  if (!pass)
    printf("light_e=%.10g loss0=%.10g loss=%.10g\n", light_e, loss0, loss);
  printf("SMALLPT_LIGHT_E_GD_SMOKE_PASS=%d\n", pass ? 1 : 0);
  return pass ? 0 : 1;
}

#endif // SMALLPT_DIFF_VALIDATE_H
