function build_mex(rosa_dir,kdtree_dir)
old=pwd; cleanup=onCleanup(@()cd(old));
cd(fullfile(kdtree_dir,'toolbox'));
files={'kdtree_build.cpp','kdtree_delete.cpp','kdtree_ball_query.cpp','kdtree_k_nearest_neighbors.cpp','kdtree_nearest_neighbor.cpp','kdtree_range_query.cpp'};
for i=1:numel(files), mex(files{i}); end
cd(fullfile(rosa_dir,'rosa_utils')); mex pcloud_isoncut.cpp;
end
