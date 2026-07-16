#include "boundary_transport_elasticity/cache/cache_io.h"

#include <fstream>
#include <sstream>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

namespace bte {

namespace {

YAML::Node encode_vec2(const Vec2& v) {
  YAML::Node n;
  n.push_back(v.x);
  n.push_back(v.y);
  return n;
}

YAML::Node encode_vec3(const Vec3& v) {
  YAML::Node n;
  n.push_back(v.x);
  n.push_back(v.y);
  n.push_back(v.z);
  return n;
}

Vec2 decode_vec2(const YAML::Node& n) {
  return Vec2(n[0].as<double>(), n[1].as<double>());
}

Vec3 decode_vec3(const YAML::Node& n) {
  return Vec3(n[0].as<double>(), n[1].as<double>(), n[2].as<double>());
}

std::vector<std::string> split_csv_line(const std::string& line) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string cell;
  while (std::getline(ss, cell, ',')) {
    out.push_back(cell);
  }
  return out;
}

}  // namespace

void save_boundary_cache_solution(
    const std::string& path,
    const SolutionMetadata& metadata,
    const BoundaryResponseCache& cache) {
  YAML::Node root;
  root["geometry"]["type"] = metadata.geometry_type;
  root["geometry"]["path"] = metadata.geometry_path;
  root["material"]["E"] = metadata.material.E;
  root["material"]["nu"] = metadata.material.nu;

  for (const auto& face : metadata.face_descriptors) {
    YAML::Node f;
    f["face_id"] = face.face_id;
    f["face_name"] = face.face_name;
    f["bc_type"] = face.bc.bc_type;
    f["prescribed_u"] = encode_vec3(face.bc.prescribed_u);
    f["prescribed_t"] = encode_vec3(face.bc.prescribed_t);
    root["face_conditions"].push_back(f);
  }

  for (const auto& entry : cache.entries()) {
    YAML::Node e;
    e["y"] = encode_vec3(entry.y);
    e["normal"] = encode_vec3(entry.normal);
    e["face_id"] = entry.face_id;
    e["uv"] = encode_vec2(entry.uv);
    e["bc_type"] = entry.bc_type;
    e["weight"] = entry.weight;
    e["q_mean"] = encode_vec3(entry.q_mean);
    e["q_m2"] = encode_vec3(entry.q_m2);
    e["q_var"] = encode_vec3(entry.q_var);
    e["sample_count"] = entry.sample_count;
    e["residual_estimate"] = entry.residual_estimate;
    e["prescribed_u"] = encode_vec3(entry.prescribed_u);
    e["prescribed_t"] = encode_vec3(entry.prescribed_t);
    root["cache_entries"].push_back(e);
  }

  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Failed to open solution output path: " + path);
  }
  out << root;
}

void load_boundary_cache_solution(
    const std::string& path,
    SolutionMetadata* metadata,
    BoundaryResponseCache* cache) {
  if (metadata == nullptr || cache == nullptr) {
    throw std::invalid_argument("Solution metadata and cache pointers must not be null");
  }

  const YAML::Node root = YAML::LoadFile(path);
  metadata->geometry_type = root["geometry"]["type"].as<std::string>();
  metadata->geometry_path = root["geometry"]["path"].as<std::string>();
  metadata->material.E = root["material"]["E"].as<double>();
  metadata->material.nu = root["material"]["nu"].as<double>();
  metadata->face_descriptors.clear();

  if (root["face_conditions"]) {
    for (const auto& face : root["face_conditions"]) {
      FaceDescriptor d;
      d.face_id = face["face_id"].as<int>();
      d.face_name = face["face_name"].as<std::string>();
      d.bc.bc_type = face["bc_type"].as<int>();
      d.bc.prescribed_u = decode_vec3(face["prescribed_u"]);
      d.bc.prescribed_t = decode_vec3(face["prescribed_t"]);
      metadata->face_descriptors.push_back(d);
    }
  }

  std::vector<BoundaryCacheEntry> entries;
  for (const auto& e : root["cache_entries"]) {
    BoundaryCacheEntry entry;
    entry.y = decode_vec3(e["y"]);
    entry.normal = decode_vec3(e["normal"]);
    entry.face_id = e["face_id"].as<int>();
    entry.uv = decode_vec2(e["uv"]);
    entry.bc_type = e["bc_type"].as<int>();
    entry.weight = e["weight"] ? e["weight"].as<double>() : 0.0;
    entry.q_mean = decode_vec3(e["q_mean"]);
    entry.q_m2 = e["q_m2"] ? decode_vec3(e["q_m2"]) : Vec3();
    entry.q_var = decode_vec3(e["q_var"]);
    entry.sample_count = e["sample_count"].as<int>();
    entry.residual_estimate = e["residual_estimate"] ? e["residual_estimate"].as<double>() : 0.0;
    entry.prescribed_u = decode_vec3(e["prescribed_u"]);
    entry.prescribed_t = decode_vec3(e["prescribed_t"]);
    entries.push_back(entry);
  }
  *cache = BoundaryResponseCache(std::move(entries));
}

void export_query_results_csv(
    const std::string& path,
    const std::vector<Vec3>& points,
    const std::vector<QueryOutput>& outputs) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Failed to open query CSV output path: " + path);
  }
  out << "x,y,z,ux,uy,uz,vm,u_ci_lo,u_ci_hi,sample_count,truncated,varx,vary,varz\n";
  for (std::size_t i = 0; i < points.size(); ++i) {
    out << points[i].x << "," << points[i].y << "," << points[i].z << ","
        << outputs[i].u_mean.x << "," << outputs[i].u_mean.y << "," << outputs[i].u_mean.z << ","
        << outputs[i].von_mises_mean << "," << outputs[i].u_ci.lo << ","
        << outputs[i].u_ci.hi << "," << outputs[i].sample_count << ","
        << outputs[i].truncated_sample_count << ","
        << outputs[i].u_var.x << "," << outputs[i].u_var.y << "," << outputs[i].u_var.z << "\n";
  }
}

void export_query_results_ply(
    const std::string& path,
    const std::vector<Vec3>& points,
    const std::vector<QueryOutput>& outputs) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Failed to open query PLY output path: " + path);
  }
  out << "ply\nformat ascii 1.0\n";
  out << "element vertex " << points.size() << "\n";
  out << "property float x\nproperty float y\nproperty float z\n";
  out << "property float ux\nproperty float uy\nproperty float uz\n";
  out << "property float von_mises\nproperty float u_ci_lo\nproperty float u_ci_hi\nend_header\n";
  for (std::size_t i = 0; i < points.size(); ++i) {
    out << points[i].x << " " << points[i].y << " " << points[i].z << " "
        << outputs[i].u_mean.x << " " << outputs[i].u_mean.y << " " << outputs[i].u_mean.z << " "
        << outputs[i].von_mises_mean << " " << outputs[i].u_ci.lo << " "
        << outputs[i].u_ci.hi << "\n";
  }
}

void export_query_results_vtk(
    const std::string& path,
    const std::vector<Vec3>& points,
    const std::vector<QueryOutput>& outputs) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Failed to open query VTK output path: " + path);
  }
  out << "# vtk DataFile Version 3.0\nbte query output\nASCII\nDATASET POLYDATA\n";
  out << "POINTS " << points.size() << " float\n";
  for (const auto& p : points) {
    out << p.x << " " << p.y << " " << p.z << "\n";
  }
  out << "VERTICES " << points.size() << " " << points.size() * 2 << "\n";
  for (std::size_t i = 0; i < points.size(); ++i) {
    out << "1 " << i << "\n";
  }
  out << "POINT_DATA " << points.size() << "\n";
  out << "VECTORS displacement float\n";
  for (const auto& q : outputs) {
    out << q.u_mean.x << " " << q.u_mean.y << " " << q.u_mean.z << "\n";
  }
  out << "SCALARS von_mises float 1\nLOOKUP_TABLE default\n";
  for (const auto& q : outputs) {
    out << q.von_mises_mean << "\n";
  }
}

void export_cache_ply(
    const std::string& path,
    const BoundaryResponseCache& cache) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Failed to open cache PLY output path: " + path);
  }
  out << "ply\nformat ascii 1.0\n";
  out << "element vertex " << cache.size() << "\n";
  out << "property float x\nproperty float y\nproperty float z\n";
  out << "property float qx\nproperty float qy\nproperty float qz\n";
  out << "property int face_id\nend_header\n";
  for (const auto& e : cache.entries()) {
    out << e.y.x << " " << e.y.y << " " << e.y.z << " "
        << e.q_mean.x << " " << e.q_mean.y << " " << e.q_mean.z << " "
        << e.face_id << "\n";
  }
}

std::vector<Vec3> load_query_points_csv(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("Failed to open query-points CSV path: " + path);
  }
  std::vector<Vec3> points;
  std::string line;
  bool first = true;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    const auto cols = split_csv_line(line);
    if (cols.size() < 3) {
      continue;
    }
    if (first) {
      first = false;
      bool header = false;
      for (char c : cols[0]) {
        if ((c < '0' || c > '9') && c != '-' && c != '.') {
          header = true;
          break;
        }
      }
      if (header) {
        continue;
      }
    }
    points.emplace_back(std::stod(cols[0]), std::stod(cols[1]), std::stod(cols[2]));
  }
  return points;
}

}  // namespace bte
