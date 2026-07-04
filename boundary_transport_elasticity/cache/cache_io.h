#pragma once

#include <string>
#include <vector>

#include "boundary_transport_elasticity/cache/boundary_cache.h"
#include "boundary_transport_elasticity/core/material.h"
#include "boundary_transport_elasticity/geometry/boundary_geometry.h"
#include "boundary_transport_elasticity/query/field_query.h"

namespace bte {

struct SolutionMetadata {
  std::string geometry_type;
  std::string geometry_path;
  Material material;
  std::vector<FaceDescriptor> face_descriptors;
};

void save_boundary_cache_solution(
    const std::string& path,
    const SolutionMetadata& metadata,
    const BoundaryResponseCache& cache);

void load_boundary_cache_solution(
    const std::string& path,
    SolutionMetadata* metadata,
    BoundaryResponseCache* cache);

void export_query_results_csv(
    const std::string& path,
    const std::vector<Vec3>& points,
    const std::vector<QueryOutput>& outputs);

void export_query_results_ply(
    const std::string& path,
    const std::vector<Vec3>& points,
    const std::vector<QueryOutput>& outputs);

void export_query_results_vtk(
    const std::string& path,
    const std::vector<Vec3>& points,
    const std::vector<QueryOutput>& outputs);

void export_cache_ply(
    const std::string& path,
    const BoundaryResponseCache& cache);

std::vector<Vec3> load_query_points_csv(const std::string& path);

}  // namespace bte
