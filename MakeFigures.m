% MakeFigures
% One-shot script for the final figure panels in this folder:
%   panel b  : reward learning curves
%   panel cdef: multi-mode behavior bar plots
%   panel gh : neural activity of efficient vs non-efficient trials after outlier removal

init_project();
close all;

cfg = project_cfg();
modes = ["normal", "suppressCCK", "suppressDA2CCK"];

fprintf('\n=== Panel cdef: compute behavior metrics for all modes ===\n');
for i = 1:numel(modes)
    save_behavior_metrics(cfg, modes(i));
end

fprintf('\n=== Panel b: reward learning curves ===\n');
Figure_LearningCurves_MultiModes;

fprintf('\n=== Panel cdef: multi-mode behavior plots ===\n');
Figure_Behavior_MultiModes;

fprintf('\n=== Panel gh: neural activity analysis ===\n');
TrialTypeClassification;
save_neural_activity(project_cfg());
Figure_TrialEfficiency_NeuralActivity_NoOutliers;

fprintf('\nMakeFigures finished. Panel b, cdef, and gh figures are open.\n');
