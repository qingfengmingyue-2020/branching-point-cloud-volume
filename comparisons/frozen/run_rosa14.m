function run_rosa14(casefile)
addpath('D:\segmentation_build\rosa-48d8283c2e217f741eee3b9894e2512d90d4a817');
addpath('D:\segmentation_build\rosa-48d8283c2e217f741eee3b9894e2512d90d4a817\rosa_utils');
addpath('D:\segmentation_build\rosa-48d8283c2e217f741eee3b9894e2512d90d4a817\imported_utils');
addpath('D:\segmentation_build\kdtree-master\toolbox');
addpath('D:\animal14_rosa');
ts=tic;
run([casefile '.m']);
tr=tic;
P = pcloud_read_off([casefile '.off']);
read_s=toc(tr);
t1=tic;
MAHADJ = pcloud_adj_matrix_mahalanobis(P, radius_mah);
P.neighs = pcloud_compute_neighbors_mahalanobis(MAHADJ, th_mah);
[P,pset,vset,vvar] = rosa_drosa(P, delta, numiter_drosa, k_kNN);
pset = rosa_dcrosa(P, pset, numiter_dcrosa);
P = rosa_lineextract(P, pset, sample_radius, k_kNN);
pre_s=toc(t1);
n=size(P.skelver,1); nanel=sum(~isfinite(P.skelver(:))); nanrow=sum(any(~isfinite(P.skelver),2)); allnan=sum(all(isnan(P.skelver),2));
short=0; empty_proj=0; proj_rows=[]; proj_cols=[];
for i=1:n
 idxs=find(P.corresp==i);
 if numel(idxs)<3
  short=short+1;
 else
  pc=closest_projection_point(P.points(idxs,:),P.normals(idxs,:),'optimization');
  proj_rows(end+1)=size(pc,1); proj_cols(end+1)=size(pc,2);
  if isempty(pc), empty_proj=empty_proj+1; end
 end
end
save([casefile '.pre.mat'],'P','pset','pre_s','read_s');
fid=fopen([casefile '.stage.txt'],'w');
fprintf(fid,'points=%d\nread_seconds=%.6f\npre_seconds=%.6f\nskel_rows=%d\nskel_cols=%d\nnonfinite_elements=%d\nnonfinite_rows=%d\nall_nan_rows=%d\nshort_nodes=%d\nempty_projection=%d\n',size(P.points,1),read_s,pre_s,n,size(P.skelver,2),nanel,nanrow,allnan,short,empty_proj);
fclose(fid);
status='pre_only'; errmsg='';
try
 [P,SK]=rosa_recenter(P,alpha_recenter);
 curve_write_cg(SK,[casefile '.skeleton.cg']);
 total_s=toc(ts);
 fin=size(SK.vertices,1); ne=size(SK.edges,1);
 nanfin=sum(~isfinite(SK.vertices(:))); 
 fid=fopen([casefile '.summary.txt'],'w');
 fprintf(fid,'status=ok\npoints=%d\nnodes=%d\nedges=%d\nread_seconds=%.6f\npre_seconds=%.6f\nmatlab_seconds=%.6f\nnan_final_elements=%d\n',size(P.points,1),fin,ne,read_s,pre_s,total_s,nanfin);
 fclose(fid);
 status='ok';
catch err
 status='failed_recenter'; errmsg=err.message;
 total_s=toc(ts);
 fid=fopen([casefile '.summary.txt'],'w');
 fprintf(fid,'status=failed_recenter\npoints=%d\nread_seconds=%.6f\npre_seconds=%.6f\nmatlab_seconds=%.6f\nerror=%s\n',size(P.points,1),read_s,pre_s,total_s,errmsg);
 fclose(fid);
 fid=fopen([casefile '.error.txt'],'w'); fprintf(fid,'%s\n',getReport(err,'extended','hyperlinks','off')); fclose(fid);
end
save([casefile '.result.mat'],'P','pset','status','errmsg');
disp(['ROSA14_DONE ' casefile ' ' status]);
end
