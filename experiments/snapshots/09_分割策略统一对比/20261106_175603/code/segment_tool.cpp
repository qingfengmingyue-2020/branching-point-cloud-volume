#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/features/normal_3d_omp.h>
#include <pcl/search/kdtree.h>
#include <pcl/segmentation/supervoxel_clustering.h>
#include <pcl/segmentation/lccp_segmentation.h>
#include <pcl/segmentation/region_growing.h>
#include <pcl/common/common.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <chrono>

static bool write_labels(const std::string& path, const std::vector<int32_t>& labels) {
  std::ofstream out(path, std::ios::binary);
  if (!out) return false;
  out.write(reinterpret_cast<const char*>(labels.data()), (std::streamsize)labels.size() * sizeof(int32_t));
  return (bool)out;
}

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "usage: segment_tool <input.pcd> <lccp|region> <labels.bin> <summary.txt> [voxel] [seed] [normal_radius] [min_size]\n";
    return 2;
  }
  const std::string input = argv[1], method = argv[2], labels_path = argv[3], summary_path = argv[4];
  float voxel = argc > 5 ? std::stof(argv[5]) : 0.02f;
  float seed = argc > 6 ? std::stof(argv[6]) : 0.10f;
  float normal_radius = argc > 7 ? std::stof(argv[7]) : 0.03f;
  int min_size = argc > 8 ? std::stoi(argv[8]) : 100;

  auto t0 = std::chrono::steady_clock::now();
  pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZRGB>);
  if (pcl::io::loadPCDFile<pcl::PointXYZRGB>(input, *cloud) != 0) {
    std::cerr << "cannot read " << input << "\n";
    return 3;
  }
  const size_t n = cloud->size();
  std::vector<int32_t> labels(n, -1);
  std::string error;

  if (method == "lccp") {
    pcl::SupervoxelClustering<pcl::PointXYZRGB> super(voxel, seed);
    super.setUseSingleCameraTransform(false);
    super.setColorImportance(0.0f);
    super.setSpatialImportance(1.0f);
    super.setNormalImportance(1.0f);
    super.setInputCloud(cloud);
    std::map<uint32_t, pcl::Supervoxel<pcl::PointXYZRGB>::Ptr> clusters;
    super.extract(clusters);
    pcl::PointCloud<pcl::PointXYZL>::Ptr labeled = super.getLabeledCloud();
    if (!labeled || labeled->size() != n) {
      error = "labeled_cloud_size_mismatch";
    } else {
      std::multimap<uint32_t, uint32_t> adjacency;
      super.getSupervoxelAdjacency(adjacency);
      pcl::LCCPSegmentation<pcl::PointXYZRGB> lccp;
      lccp.setInputSupervoxels(clusters, adjacency);
      lccp.setConcavityToleranceThreshold(10.0f);
      lccp.setSmoothnessCheck(true, voxel, seed, 0.1f);
      lccp.setKFactor(1);
      lccp.setMinSegmentSize((uint32_t)min_size);
      lccp.segment();
      lccp.relabelCloud(*labeled);
      for (size_t i = 0; i < n; ++i) labels[i] = (int32_t)labeled->points[i].label;
    }
  } else if (method == "region") {
    pcl::search::KdTree<pcl::PointXYZRGB>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZRGB>);
    tree->setInputCloud(cloud);
    pcl::NormalEstimationOMP<pcl::PointXYZRGB, pcl::Normal> ne;
    ne.setInputCloud(cloud);
    ne.setSearchMethod(tree);
    ne.setRadiusSearch(normal_radius);
    pcl::PointCloud<pcl::Normal>::Ptr normals(new pcl::PointCloud<pcl::Normal>);
    ne.compute(*normals);

    pcl::search::KdTree<pcl::PointXYZRGB>::Ptr rg_tree(new pcl::search::KdTree<pcl::PointXYZRGB>);
    rg_tree->setInputCloud(cloud);
    pcl::RegionGrowing<pcl::PointXYZRGB, pcl::Normal> rg;
    rg.setMinClusterSize(min_size);
    rg.setMaxClusterSize((int)n);
    rg.setSearchMethod(rg_tree);
    rg.setNumberOfNeighbours(30);
    rg.setInputCloud(cloud);
    rg.setInputNormals(normals);
    rg.setSmoothnessThreshold(3.0f * 3.14159265358979323846f / 180.0f);
    rg.setCurvatureThreshold(1.0f);
    std::vector<pcl::PointIndices> clusters;
    rg.extract(clusters);
    for (size_t c = 0; c < clusters.size(); ++c)
      for (int idx : clusters[c].indices) labels[idx] = (int32_t)c;
  } else {
    std::cerr << "unknown method\n";
    return 4;
  }

  size_t unlabeled = 0;
  std::map<int32_t, size_t> counts;
  for (int32_t v : labels) { if (v < 0) ++unlabeled; else ++counts[v]; }
  if (!write_labels(labels_path, labels)) {
    std::cerr << "cannot write labels\n";
    return 5;
  }
  auto t1 = std::chrono::steady_clock::now();
  const double seconds = std::chrono::duration<double>(t1 - t0).count();
  std::ofstream s(summary_path);
  s << "method=" << method << "\n";
  s << "input=" << input << "\n";
  s << "points=" << n << "\n";
  s << "labels=" << counts.size() << "\n";
  s << "unlabeled=" << unlabeled << "\n";
  s << "voxel=" << voxel << "\n";
  s << "seed=" << seed << "\n";
  s << "normal_radius=" << normal_radius << "\n";
  s << "min_size=" << min_size << "\n";
  s << "seconds=" << seconds << "\n";
  s << "error=" << error << "\n";
  std::cout << "OK method=" << method << " points=" << n << " supervoxels=" << (method == "lccp" ? 0 : 0) << " labels=" << counts.size()
            << " unlabeled=" << unlabeled << " seconds=" << seconds << "\n";
  return error.empty() ? 0 : 6;
}
