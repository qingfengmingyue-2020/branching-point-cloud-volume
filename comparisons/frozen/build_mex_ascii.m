cd('D:\segmentation_build\kdtree-master\toolbox');
files={'kdtree_build.cpp','kdtree_delete.cpp','kdtree_ball_query.cpp','kdtree_k_nearest_neighbors.cpp','kdtree_nearest_neighbor.cpp','kdtree_range_query.cpp'};
for i=1:numel(files), mex(files{i}); end
cd('D:\segmentation_build\rosa-48d8283c2e217f741eee3b9894e2512d90d4a817\rosa_utils');
mex pcloud_isoncut.cpp
disp('MEX_DONE')
