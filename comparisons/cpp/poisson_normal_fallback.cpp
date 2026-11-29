#include <iostream>
#include <iomanip>
#include <chrono>
#include <cmath>
#include <unordered_map>
#include <array>
#include <pcl/common/centroid.h>
#include <pcl/common/io.h>
#include <pcl/conversions.h>
#include <pcl/io/pcd_io.h>
#include <pcl/io/ply_io.h>
#include <pcl/features/normal_3d_omp.h>
#include <pcl/surface/poisson.h>
#include <vtkPoints.h>
#include <vtkCellArray.h>
#include <vtkPolyData.h>
#include <vtkTriangleFilter.h>
#include <vtkMassProperties.h>
#include <vtkSmartPointer.h>
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double>(b-a).count();}
struct Edge {int count=0,balance=0;};
int main(int argc,char** argv){try{
 if(argc!=3)throw std::runtime_error("input.pcd output.ply required");
 auto load=Clock::now();
 pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
 if(pcl::io::loadPCDFile(argv[1],*cloud)<0||cloud->empty())throw std::runtime_error("read failed");
 auto begin=Clock::now();
 pcl::NormalEstimationOMP<pcl::PointXYZ,pcl::Normal> ne;
 ne.setNumberOfThreads(8);ne.setInputCloud(cloud);ne.setRadiusSearch(.02);
 Eigen::Vector4f center;pcl::compute3DCentroid(*cloud,center);ne.setViewPoint(center[0],center[1],center[2]);
 pcl::PointCloud<pcl::Normal>::Ptr normals(new pcl::PointCloud<pcl::Normal>);ne.compute(*normals);
 std::size_t invalid=0;
 for(auto& n:*normals){n.normal_x*=-1;n.normal_y*=-1;n.normal_z*=-1;
  if(!std::isfinite(n.normal_x)||!std::isfinite(n.normal_y)||!std::isfinite(n.normal_z))++invalid;}
 if(invalid){
  pcl::IndicesPtr bad(new std::vector<int>);
  for(std::size_t i=0;i<normals->size();++i){auto n=(*normals)[i];if(!std::isfinite(n.normal_x)||!std::isfinite(n.normal_y)||!std::isfinite(n.normal_z))bad->push_back(int(i));}
  ne.setIndices(bad);ne.setRadiusSearch(0.0);ne.setKSearch(20);
  pcl::PointCloud<pcl::Normal> repaired;ne.compute(repaired);
  for(std::size_t j=0;j<bad->size();++j){auto n=repaired[j];n.normal_x*=-1;n.normal_y*=-1;n.normal_z*=-1;
   if(!std::isfinite(n.normal_x)||!std::isfinite(n.normal_y)||!std::isfinite(n.normal_z))throw std::runtime_error("nonfinite normals after K20 repair");
   (*normals)[(*bad)[j]]=n;
  }
 }
 std::cout<<"NORMAL_REPAIR_COUNT "<<invalid<<std::endl;
 pcl::PointCloud<pcl::PointNormal>::Ptr pn(new pcl::PointCloud<pcl::PointNormal>);
 pcl::concatenateFields(*cloud,*normals,*pn);
 auto normal_end=Clock::now();std::cout<<"NORMALS_COMPLETE "<<seconds(begin,normal_end)<<std::endl;
 pcl::Poisson<pcl::PointNormal> poisson;poisson.setInputCloud(pn);
 pcl::PolygonMesh mesh;poisson.reconstruct(mesh);
 auto reconstruction_end=Clock::now();std::cout<<"RECONSTRUCTION_COMPLETE"<<std::endl;
 pcl::PointCloud<pcl::PointXYZ> vertices;pcl::fromPCLPointCloud2(mesh.cloud,vertices);
 auto pts=vtkSmartPointer<vtkPoints>::New();pts->SetDataTypeToDouble();
 for(auto p:vertices)pts->InsertNextPoint(p.x,p.y,p.z);
 auto cells=vtkSmartPointer<vtkCellArray>::New();
 for(const auto& poly:mesh.polygons){cells->InsertNextCell(poly.vertices.size());for(auto i:poly.vertices)cells->InsertCellPoint(i);}
 auto pd=vtkSmartPointer<vtkPolyData>::New();pd->SetPoints(pts);pd->SetPolys(cells);
 auto tri=vtkSmartPointer<vtkTriangleFilter>::New();tri->SetInputData(pd);tri->Update();
 auto mass=vtkSmartPointer<vtkMassProperties>::New();mass->SetInputConnection(tri->GetOutputPort());mass->Update();
 double volume=mass->GetVolume();auto end=Clock::now();
 // Closure and orientation diagnostics are outside the primary computation timer.
 std::unordered_map<std::uint64_t,Edge> edges;
 auto output=tri->GetOutput();auto polys=output->GetPolys();polys->InitTraversal();
 vtkIdType num;const vtkIdType* ids;long triangles=0,degenerate=0;double signed_volume=0;
 while(polys->GetNextCell(num,ids)){
  if(num!=3)throw std::runtime_error("non-triangle output");++triangles;
  double a[3],b[3],c[3];output->GetPoint(ids[0],a);output->GetPoint(ids[1],b);output->GetPoint(ids[2],c);
  signed_volume+=(a[0]*(b[1]*c[2]-b[2]*c[1])+a[1]*(b[2]*c[0]-b[0]*c[2])+a[2]*(b[0]*c[1]-b[1]*c[0]))/6.;
  double cr[3];for(int j=0;j<3;++j)cr[j]=(b[(j+1)%3]-a[(j+1)%3])*(c[(j+2)%3]-a[(j+2)%3])-(b[(j+2)%3]-a[(j+2)%3])*(c[(j+1)%3]-a[(j+1)%3]);
  if(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]<=1e-24)++degenerate;
  for(int j=0;j<3;++j){std::uint32_t a=ids[j],b=ids[(j+1)%3];std::uint64_t key=(std::uint64_t(std::min(a,b))<<32)|std::max(a,b);auto& e=edges[key];++e.count;e.balance+=a<b?1:-1;}
 }
 long boundary=0,nonmanifold=0,inconsistent=0;
 for(auto it:edges){boundary+=it.second.count==1;nonmanifold+=it.second.count>2;inconsistent+=it.second.count==2&&it.second.balance!=0;}
 auto write_begin=Clock::now();if(pcl::io::savePLYFile(argv[2],mesh)<0)throw std::runtime_error("mesh save failed");auto write_end=Clock::now();
 std::cout<<std::setprecision(17)<<"RESULT_JSON {\"volume_m3\":"<<volume<<",\"core_seconds\":"<<seconds(begin,end)
 <<",\"read_seconds\":"<<seconds(load,begin)<<",\"normal_seconds\":"<<seconds(begin,normal_end)
 <<",\"reconstruction_seconds\":"<<seconds(normal_end,reconstruction_end)<<",\"write_seconds\":"<<seconds(write_begin,write_end)
 <<",\"point_count\":"<<cloud->size()<<",\"mesh_vertices\":"<<vertices.size()<<",\"triangles\":"<<triangles
 <<",\"boundary_edges\":"<<boundary<<",\"nonmanifold_edges\":"<<nonmanifold<<",\"inconsistent_edges\":"<<inconsistent
 <<",\"degenerate_triangles\":"<<degenerate<<",\"signed_volume_m3\":"<<signed_volume
 <<",\"normal_repaired_count\":"<<invalid<<",\"normal_fallback_k\":20"<<",\"depth\":"<<poisson.getDepth()<<",\"scale\":"<<poisson.getScale()<<",\"samples_per_node\":"<<poisson.getSamplesPerNode()
 <<",\"point_weight\":"<<poisson.getPointWeight()<<"}"<<std::endl;
 return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}
