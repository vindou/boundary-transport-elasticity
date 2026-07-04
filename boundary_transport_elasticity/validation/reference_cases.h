#pragma once

#include "boundary_transport_elasticity/validation/benchmark_harness.h"

namespace bte {

KelvinReferenceCase make_kelvin_reference_case(Vec3 x, Vec3 y, Vec3 force);
AffineReferenceCase make_affine_reference_case(Vec3 x, const Mat3& A);
SphericalShellReferenceCase make_spherical_shell_reference_case(
    double inner_radius,
    double outer_radius,
    double inner_pressure,
    double outer_pressure,
    double query_radius);

}  // namespace bte
